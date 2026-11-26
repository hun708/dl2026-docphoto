# Lab 3 – Dokumentumfotók OCR-olvashatósága

A modell egy dokumentumfotóból becsüli meg az OCR által helyesen felismert szöveg arányát. A célérték a [0, 1] tartományra korlátozott `1 − CER`, a hibamérték az RMSE. A kisebb érték jobb.

## Helyi indítás

A kurzus Docker-környezete tartalmazza a PyTorchot, a Jupytert és a rögzített Python-függőségeket. A labor CPU-val is fut. Friss klónnál PowerShellben a repó gyökeréből készíts helyi konfigurációt, és csomagold ki a kurzus adatcsomagját. Ha már létezik a `.env` és a `data/raw/train.csv`, közvetlenül a Docker-parancsokkal kezdhetsz.

```powershell
Copy-Item .env.example .env
Expand-Archive "$HOME\Downloads\archive.zip" -DestinationPath data/raw
```

```powershell
docker compose build dev
docker compose up lab
```

Nyisd meg a [helyi JupyterLabot](http://localhost:8888), majd futtasd sorban a [laborfüzet](notebooks/lab3_baseline.ipynb) celláit. Az első adatcella elkészíti a 768 pixeles gyorsítótárat. A leállításhoz nyomj Ctrl+C-t, majd add ki a `docker compose down` parancsot. A W&B alapértelmezésben ki van kapcsolva. Online naplózáshoz a helyi `.env` fájlban állítsd be a `WANDB_API_KEY` értékét és a `WANDB_MODE=online` módot, majd indítsd újra a szolgáltatást.

## Mit mér a labor?

A felosztás egész `group_strict` csoportokat tart egyben, így ugyanaz az oldal, elrendezés vagy fotós csak az egyik oldalra kerül. A kurzusbeállítás szerint a 4-es csoport a külső validáció. A 47 darab `eval_ok = 0` kép szerepelhet a tanításban. A közölt RMSE-k az `eval_ok = 1` sorokra vonatkoznak.

| Kísérlet | Mit hasonlítunk össze? | Saját validációs RMSE |
|---|---|---|
| Konstans becslés | Minden képre a tanítócélok átlagát adja. | — |
| Gradient boosting, 7 jellemző | Élesség, expozíció, kontraszt és lokális képhibák 768 pixelen. | — |
| MLP, 64 × 64 pixel | Szürkeárnyalatos bemenet, 256 és 64 neuronos rejtett réteg, 0,3 dropout, 60 epoch. | — |
| MLP, belső csoportokon kiválasztott epoch | A belső RMSE minimumához tartozó súlyokat értékeljük a külső csoporton. | — |
| Gradient boosting, 8 jellemző | Ugyanaz a modell és felosztás, kiegészítve a helyi tintakontraszttal. | — |

A táblázat a saját mérésre vár. A notebook az eredményeket a `data/work/lab3_results.csv` fájlba is kiírja. A dropout nélküli, a 0,5 dropoutos és a 128 pixeles változat a laborfüzetben külön összehasonlítható.

## A három házi feladat

1. **Early stopping.** A belső felosztás kizárólag a külső tanítócsoportokból indul. A modell és a pixelstandardizálás a belső tanítórészt használja. Tíz javulás nélküli epoch után a program visszaállítja a legjobb súlyokat, majd egyszer értékel a külső validáción. A két futás külön checkpointot kap. [Konfiguráció](configs/lab3_mlp_early.yaml)
2. **Predikció checkpointból.** A parancssori prediktor ugyanazt a 768 pixeles JPEG-lépést, szürkeárnyalatos kicsinyítést és szürke kitöltést használja, mint a tanítás. A standardizálás adatai és a súlyok a checkpointból jönnek. A notebook 20 tanítókép eredeti JPEG-jéből készíttet CSV-t, majd ellenőrzi a képsorrendet és a numerikus egyezést a kötegelt predikcióval. [Predikciós kód](src/predict.py)
3. **Saját képjellemző.** A hipotézis szerint a halvány betűk kevéssé különülnek el a közvetlen papírháttértől, akkor is, ha a lap szélén erős a kontraszt. A nyolcadik jellemző a kép közepén egy 15 × 15-ös morfológiai black-hat szűrő válaszának 95. percentilise. A notebook eredeti felbontásban megmutatja a hétjellemzős modell legnagyobb tanítási hibáit, majd azonos validációs fotókon méri a nyolcadik jellemző hatását. [Képjellemzők](src/features/handcrafted.py)

## Parancssori futtatás

A repó gyökeréből a füzet nélkül is futtathatók a felosztás tesztjei és a két MLP-kísérlet.

```powershell
docker compose run --rm dev pytest
docker compose run --rm dev python -m src.train --config configs/lab3_mlp.yaml
docker compose run --rm dev python -m src.train --config configs/lab3_mlp_early.yaml
```

A későbbi tesztfotókhoz és a hozzájuk tartozó mintafájlhoz a következő parancs készít `image_id,usability` oszlopos CSV-t a minta sorrendjében. A Lab 3 tanítócsomagjához a füzet 20 képes ellenőrzése saját ideiglenes mintafájlt készít.

```powershell
docker compose run --rm dev python -m src.predict --config configs/lab3_mlp.yaml --checkpoint models/lab3_mlp.pt --out submissions/lab3_mlp.csv
```

A kurzusfotók, a notebookban megjelenített fotók, a predikciók, a súlyok és a személyes kulcsok helyi fájlok. Közzététel előtt töröld a fotókat tartalmazó cellakimeneteket.

A projekt a kurzus `7ad38ae` verziójú Lab 3 kezdőcsomagjára épül. [Eredeti laboranyag](https://github.com/BME-SmartLab-Education/dl2026-course/tree/7ad38ae97d0d949154bebb1127814260a3ff791a/lab_3_baseline)
