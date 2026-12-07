# Problem 1 — Energy Demand Forecasting (placeholder)

This folder will hold the Problem 1 Stage 2 work, in this order:

- `train_p1.py` — 15-minute 11 kV feeder demand forecaster
  (LightGBM with lag + time features + electrical readings; LSTM as a
  comparison only). No weather data is supplied — readings + calendar
  only. Baseline to beat: same-slot-28-days-earlier WAPE **0.274**
  on validation (Aug–Sep 2026, 6.0M rows); 4% of slots have no
  28-day-ago reading and need a fallback.
- `models/` — the trained model artifact (`forecast_model.pkl`),
  loaded by the app's `/predict/s1` endpoint.
- `predictions/` — `OneSpirit_S1_predictions.parquet` (3,771,493 test
  rows: pred_kwh_import).
- `report.md` — validation metrics vs the baseline, features used,
  prediction-file validation.

Nothing built here yet — P3 first, then P6, then this (the 400 MB dataset).
The app's `/predict/s1` honestly answers 503 "not trained yet" until
a forecaster is trained. Note: linking P1 load into P3b was tried
7 Dec 2026 via `feeder_master` and rejected — the load feature did not
beat the P3b month-mean rule on validation (see `S3/report.md`).
