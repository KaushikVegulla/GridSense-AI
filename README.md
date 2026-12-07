# GridSense-AI

One Spirit's entry for the Odisha Energy Innovation Hackathon 2027:
AI for power distribution — 15-min feeder demand forecasting, AT&C loss
& theft detection, and consumer grievance intelligence on masked TPCODL
data. LightGBM + FastAPI. (Masked datasets are NOT in this repo.)

Solo team **One Spirit** (Kaushik). Working prototype + trained models +
prediction files + final deck + 3-minute demo video. Build order: P3
first, then P6, then P1.

## Stage 2 — layout

```
stage2/
├── README.md            — this file
├── requirements.txt     — fastapi, uvicorn, duckdb, scikit-learn, lightgbm, pandas, numpy, joblib
├── run.sh               — starts the prototype backend on http://127.0.0.1:8000
├── .gitignore           — data NEVER goes into a repo (datasets/, *.parquet, raw *.csv)
├── .venv/               — project virtualenv (created by setup; not committed)
├── common/              — shared code
│   ├── data.py          — DuckDB helpers: read parquet splits in place, list columns, count rows
│   ├── metrics.py       — official metrics: WAPE, MAE, macro-F1, per-class F1/recall, loss-% MAE
│   └── predict.py       — validate a prediction file against test keys, then write it
├── app/                 — prototype web app (FastAPI + one static page)
│   ├── main.py          — endpoints; loads a model artifact if trained, else honest 503
│   ├── features.py      — feature builders that mirror the training scripts exactly
│   └── static/index.html — three tabs (Problem 3 / 6 / 1), plain forms calling the API
├── S3/                  — Problem 3 (AT&C Loss) — MODELS TRAINED, see below
│   ├── train_s3.py      — training script (LightGBM, leakage-safe)
│   ├── models/          — p3a_classifier.pkl, p3a_amount_regressor.pkl, p3b_regressor.pkl
│   ├── predictions/     — OneSpirit_S3_inspections_predictions.csv (10,133 rows)
│   │                      OneSpirit_S3_feeders_predictions.csv (1,514 rows)
│   ├── metrics.json     — validation metrics vs baselines
│   └── report.md        — validation metrics, features used, prediction-file validation
├── S6/                  — Problem 6 (Grievances) — placeholder, see S6/README.md
└── S1/                  — Problem 1 (Demand Forecast) — placeholder, see S1/README.md
```

Raw masked datasets live OUTSIDE this tree in `files/datasets/`
(S1/statement_1, S3/statement_3, S6/statement_6). Nothing here copies
them. Delete all datasets by 31 Jan 2027 (NDA terms).

## How to run

```bash
cd stage2
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash run.sh         # backend on http://127.0.0.1:8000 (bash, since the
                    # file is committed without the executable bit)
```

Open http://127.0.0.1:8000 in a browser, or check health:

```bash
curl http://127.0.0.1:8000/health
# after P6 is trained:
# {"status":"ok","models":{"s3_inspections":true,"s3_amount":true,
#  "s3_feeders":true,"s6":true,"s6_office":true,"s6_office_clf":false,
#  "s6_res":false,"s1":false}}
# (s6_res is true only if the resolution regressor beat its baseline;
# s1 stays false until Problem 1 is trained. An untrained endpoint
# answers 503 "not trained yet" instead of a fake prediction.)
```

## Honesty rules (non-negotiable)

- **No invented numbers.** Every figure in a deck, report or the app is
  computed from the masked data or labelled "to be computed".
- **No fake predictions.** An endpoint with no trained model answers
  HTTP 503 `{"status": "not_trained", ...}` — never a made-up value.
- **No leakage.** A model may ONLY use features that also exist in the
  test split. Anything recorded at/after the outcome (inspection
  results, assessment amounts, billed/collected energy, complaint
  type/office) is withheld in test and must never be a feature.
- **No data in a repo.** `.gitignore` excludes `datasets/`,
  `*.parquet` and raw CSVs. Prediction files are the only CSV outputs,
  and they contain predictions + keys, never raw data.

## Status

### Problem 3 — DONE (models trained, app serving them)
Validation (train on train, evaluate on val), from `S3/metrics.json`
(retrained 7 Dec 2026 after the day-of-month fix):
- **P3a classifier:** val macro-F1 **0.415** vs baseline 0.239
  (per-class F1: DT 0.869, DAE 0.564, UUE 0.536, FSMTR 0.105, NOIRR 0.0).
- **P3a amount regressor:** val WAPE **0.658** vs median baseline 0.727
  (MAE ₹18,239 vs ₹20,150) — included in predictions. FSMTR/NOIRR
  predictions are set to ₹0 (always exactly ₹0 in train).
- **P3b billed energy:** month-mean billed/input ratio, val WAPE **0.207**
  vs baseline 0.215 (loss-% MAE 13.5 vs 14.1 pts) — the simple rule
  beats both LightGBM variants (ratio 0.218, direct 0.215).
- Prediction files validated: 10,133 inspection rows (7 duplicate test
  keys collapsed) and 1,514 feeder rows; keys match test exactly.

### Problem 6 — DONE (models trained, app serving them)
Validation (train on train, evaluate on val), from `S6/metrics.json`
(retrained 7 Dec 2026 after the day-of-month and NaT fixes):
- **P6 complaint type:** val macro-F1 **0.409** vs baseline 0.297
  (per-class F1: No Power Supply-Individual 0.786, Area 0.452,
  Supply Issues 0.048, Meter Management 0.904, Billing Matters 0.307,
  Emergency 0.199, Meter Reading 0.169). Emergency recall 0.133
  (baseline 0.0).
- **P6 resolving office:** type→office mapping, val macro-F1 **0.735**
  vs baseline 0.655 (direct classifier 0.688).
- **P6 resolution hours:** val MAE **109.6 h** vs per-type-median
  baseline 123.7 h — included in predictions.
- Prediction file validated: 122,466 rows; keys match test exactly.

### Problem 1 — last
LightGBM with lag + time + electrical features. Baseline to beat:
28-day-lag WAPE 0.274; 4% of slots need a fallback.

## Upgrade path

1. **P3 (done):** models in `S3/models/` are loaded by the app's
   `/predict/s3/*` endpoints. Next upgrade: beat the P3b baseline by a
   real margin, improve FSMTR/NOIRR recall.
2. **P6:** `S6/train_s6.py` trains the type classifier, saves
   `S6/models/p6_type_classifier.pkl` (+ `p6_office_mapping.pkl` and,
   if it beats the baseline, `p6_resolution_regressor.pkl`), and the
   app's `/predict/s6` serves them via `app/features.s6_features` —
   same pattern as P3. Predictions go to `S6/predictions/`.
3. **P1:** add `S1/train_p1.py`, save `S1/models/forecast_model.pkl`,
   same pattern. Predictions go to `S1/predictions/`.
4. **Finish:** final deck, technical note, 3-minute demo video,
   GitHub repo with code only (never data).
