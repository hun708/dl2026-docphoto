"""Train the MLP on raw pixels and log the run to Weights & Biases.

    python -m src.train --config configs/lab3_mlp.yaml

Given: pixel standardisation, the epoch loop with its logging, and the
checkpoint. Yours, each a few lines, each with its contract in the docstring:

    make_optimizer   TASK 3
    train_epoch      TASK 4   the minibatch loop
    predict          TASK 5   model outputs as numpy
    validate         TASK 6   RMSE on the scoreable validation rows

Read the given parts once. There is no framework underneath: this file is the
whole of supervised training.
"""
from __future__ import annotations

import argparse
import time
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import yaml

from src import config, tracking
from src.data.dataset import load_table, pixel_table
from src.data.splits import build_splits
from src.evaluate import rmse
from src.models.mlp import MLP
from src.seed import set_seed


class Standardiser:
    """Zero mean and unit variance over all pixels, fitted on the training rows only.

    One mean and one scale for the whole image, not one per pixel: with a
    thousand training rows a per-pixel estimate is mostly noise. Fitting on
    all rows would leak the validation distribution into training; a small
    leak, but the habit matters. The two numbers go into the checkpoint so
    that prediction uses exactly the same transform.
    """

    def fit(self, X: np.ndarray) -> Standardiser:
        self.mean = float(X.mean())
        self.scale = float(X.std()) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.scale


def to_tensor(a, device: str) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)


# --------------------------------------------------------------- your part

def make_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """TASK 3. The optimiser, using cfg['train']['lr'] and cfg['train']['weight_decay']."""
    tr = cfg["train"]
    return torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])


def train_epoch(model: torch.nn.Module, optimizer: torch.optim.Optimizer, loss_fn: torch.nn.Module,
                X: torch.Tensor, y: torch.Tensor, batch_size: int, generator: torch.Generator) -> float:
    """TASK 4. One pass over the training rows in shuffled minibatches.

    Draw the order with `torch.randperm(len(X), generator=generator)` so the
    run is reproducible, step the optimiser once per minibatch, and return the
    mean training loss over the epoch, weighted by minibatch size.
    """
    model.train()
    total_loss = 0.0
    order = torch.randperm(len(X), generator=generator)
    for indices in order.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(X[indices]), y[indices])
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(indices)
    return total_loss / len(X)


@torch.inference_mode()
def predict(model: torch.nn.Module, X: torch.Tensor, batch_size: int = 1024) -> np.ndarray:
    """TASK 5. The model's outputs for every row of X, as a numpy array of shape (len(X),).

    Evaluation mode, no gradients, and it must give the same answer for a row
    whether that row is predicted alone or inside a batch.
    """
    model.eval()
    if len(X) == 0:
        return np.empty(0, dtype=np.float32)
    return np.concatenate([model(batch).detach().cpu().numpy() for batch in X.split(batch_size)])


def validate(model: torch.nn.Module, X_val: torch.Tensor, y_val: np.ndarray, ok: np.ndarray) -> float:
    """TASK 6. RMSE on the validation rows where `ok` is True (the scoreable ones)."""
    mask = np.asarray(ok, dtype=bool)
    if not mask.any():
        raise ValueError("No scoreable rows in this split")
    return rmse(np.asarray(y_val)[mask], predict(model, X_val)[mask])


# ------------------------------------------------------------------ given

def train_mlp(cfg: dict, X: np.ndarray, df: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray,
              device: str | None = None, tags: list[str] | None = None, log=print) -> dict:
    """Train the MLP and save its weights and preprocessing statistics.

    `X` is the pixel table, one row per row of `df`. The ordinary lab run
    monitors val_idx each epoch. With early stopping, a
    separate set of training groups selects the weights. The outer validation
    rows are scored once, after those weights are restored.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"])
    tr = cfg["train"]
    stopping = tr.get("early_stopping")
    monitor_idx = val_idx
    monitor_metric = "val_rmse"
    if stopping:
        fit_rows, stop_rows = build_splits(df.iloc[train_idx], cfg["split"]["group_column"],
                                           stopping["fraction"], stopping["seed"])
        monitor_idx = train_idx[stop_rows]
        train_idx = train_idx[fit_rows]
        monitor_metric = "stop_rmse"

    scaler = Standardiser().fit(X[train_idx])
    X_tr = to_tensor(scaler.transform(X[train_idx]), device)
    X_monitor = to_tensor(scaler.transform(X[monitor_idx]), device)
    y_tr = to_tensor(df[config.TARGET].to_numpy()[train_idx], device)
    targets = df[config.TARGET].to_numpy()
    scoreable = df["eval_ok"].to_numpy() == 1

    model = MLP(in_dim=X.shape[1], hidden=list(cfg["model"]["hidden"]), dropout=cfg["model"]["dropout"],
                prior=float(y_tr.mean())).to(device)
    optimizer = make_optimizer(model, cfg)
    loss_fn = torch.nn.MSELoss()           # the metric is RMSE; same minimiser
    generator = torch.Generator().manual_seed(cfg["seed"])

    tracking.init_run(cfg, tags=tags)
    history, snapshots = [], {}
    best_state, best_score, best_epoch = None, float("inf"), 0
    log(f"{cfg['name']}: {len(train_idx)} fit / {len(monitor_idx)} monitored rows, {X.shape[1]} inputs, "
        f"{sum(p.numel() for p in model.parameters()):,} parameters, {device}")
    for epoch in range(1, tr["epochs"] + 1):
        t0 = time.time()
        loss = train_epoch(model, optimizer, loss_fn, X_tr, y_tr, tr["batch_size"], generator)
        score = validate(model, X_monitor, targets[monitor_idx], scoreable[monitor_idx])
        train_eval = validate(model, X_tr, targets[train_idx], scoreable[train_idx])
        row = {"epoch": epoch, "train_loss": loss, "train_rmse": train_eval, monitor_metric: score,
               "seconds": time.time() - t0}
        history.append(row)
        tracking.log_metrics({"train_loss": loss, "train_rmse": train_eval, monitor_metric: score}, step=epoch)
        if epoch in (1, tr["epochs"]) or epoch % tr.get("log_every", 10) == 0:
            log(f"epoch {epoch:3d}  train loss {loss:.4f}  train RMSE {train_eval:.4f}  {monitor_metric} {score:.4f}")
        if stopping:
            if score < best_score:
                best_score, best_epoch = score, epoch
                best_state = deepcopy(model.state_dict())
            if epoch - best_epoch >= stopping["patience"]:
                break
        elif epoch in (1, tr["epochs"]):
            snapshots[epoch] = predict(model, X_monitor)

    if stopping:
        if best_state is None:
            raise ValueError("No finite early-stopping score")
        model.load_state_dict(best_state)
        val_pred = predict(model, to_tensor(scaler.transform(X[val_idx]), device))
        selected_epoch = best_epoch
    else:
        val_pred = snapshots[tr["epochs"]]
        selected_epoch = tr["epochs"]
    ok = scoreable[val_idx]
    final_rmse = rmse(targets[val_idx][ok], val_pred[ok])

    ckpt = config.ROOT / "models" / f"{cfg['name']}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg, "in_dim": X.shape[1],
                "scaler_mean": scaler.mean, "scaler_scale": scaler.scale, "epoch": selected_epoch}, ckpt)
    tracking.log_checkpoint(ckpt, cfg["name"], {"val_rmse": final_rmse, "epoch": selected_epoch})
    tracking.log_metrics({"final_val_rmse": final_rmse, "selected_epoch": selected_epoch})
    url = tracking.run_url()
    tracking.finish()
    return {"history": pd.DataFrame(history), "val_pred": val_pred, "snapshots": snapshots,
            "selected_epoch": selected_epoch, "val_rmse": final_rmse,
            "model": model, "checkpoint": ckpt, "url": url, "val_index": val_idx, "ok": ok}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the MLP from a config")
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    df = load_table()
    X = pixel_table(df, cfg["data"]["pixel_size"])
    train_idx, val_idx = build_splits(df, cfg["split"]["group_column"], cfg["split"]["val_fraction"], cfg["split"]["seed"])
    result = train_mlp(cfg, X, df, train_idx, val_idx)
    print(f"final val RMSE {result['val_rmse']:.4f}  checkpoint {result['checkpoint']}  "
          f"run {result['url']}")


if __name__ == "__main__":
    main()
