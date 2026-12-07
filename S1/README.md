# Problem 1 — Energy Demand Forecasting

15-minute 11 kV feeder demand forecaster (LightGBM, direct target).
**Status: DONE — trained and verified live 7 Dec 2026.**

- `train_s1.py` — phase 1 sweep (log1p-first, 7 configs) + final refit
  fallback. `train_s1_phase2.py` — phase 2 sweep (direct family,
  6 configs, test-pattern selection) + final refit. Both write
  `metrics.json`, `models/forecast_model.pkl`, and
  `predictions/OneSpirit_S1_predictions.csv`.
- `models/forecast_model.pkl` (7.6 MB) — final model:
  `direct_leaves63_lagmask50`, 600 trees, trained on a seeded 50%
  sample of train+val (20,624,997 rows). Served by the app's
  `/predict/s1` endpoint via `app/features.s1_features`.
- `predictions/OneSpirit_S1_predictions.csv` — 3,771,493 test rows
  (`METER_CODE, INTERVAL_END_TIME, pred_kwh_import`), independently
  verified: keys match test exactly, no missing/extra/dupes/NaNs,
  non-negative.
- `report.md` — validation metrics, sweep tables, leakage proof,
  what was tried/rejected, honest weak spots.
- `metrics.json` — merged sweep tables (`sweep_phase1`,
  `sweep_phase2`), best config, training-row note.

**Headline:** test-pattern val WAPE **0.2480** vs 28-day-lag baseline
0.2743 (raw val WAPE 0.2058, masked-val 0.2497). The test-pattern
metric masks lags per October availability (lag28 only Oct 1–3,
lag7 only Oct 1–7, lag1 only Oct 1) — it is the honest October
estimate; expected test WAPE ≈ 0.25.

**Key design point:** lag-masking (50% of lag values replaced by the
slot-profile median during training) is what makes October work —
without it the model collapses when lags are absent (masked-val
WAPE 0.3128). No weather/holidays (none supplied). Multiplying factor
NOT applied (Data Guide). Training rows are a seeded sample (52% /
50%) because a full-matrix LightGBM fit OOM-kills on this ~6 GB VM;
val and test rows were never subsampled.

**Scratch:** `S1/.scratch/` (gitignored, ~500 MB of base parquet:
`base_train`, `base_val`, `base_test`, `hist`) is build-once reuse for
training runs — delete after verification if disk is needed.

Note: linking P1 load into P3b was tried 7 Dec 2026 via
`feeder_master` and rejected — the load feature did not beat the P3b
month-mean rule on validation (see `S3/report.md`).
