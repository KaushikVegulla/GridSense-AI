# Stage 2 — Problem 6 (Consumer Grievance Intelligence): first models

Team One Spirit (solo, Kaushik). Built 7 Dec 2026 — early Stage 2 work (official window 16 Dec 2026–3 Jan 2027). Code: `train_s6.py` in this folder. Metrics: `metrics.json`. Retrained 7 Dec 2026 after fixing the day-of-month feature (`dom` was computed as days-minus-months ≈ 19700; now correctly 1–31) and the resolution-hours NaT overflow (see below).

## Headline results (validation split, train-only models)

| Task | Model | Val metric | Baseline | Verdict |
|---|---|---|---|---|
| P6 complaint type | LightGBM multiclass (no class weights, 31 leaves) | **macro-F1 0.409**, accuracy 0.675 | macro-F1 0.297 | Beats baseline by a wide margin |
| P6 resolving office | Type→office mapping (deterministic) | **macro-F1 0.735** | macro-F1 0.655 | Beats baseline and the direct classifier (0.688) |
| P6 resolution hours | LightGBM log1p regression (+ predicted type) | **MAE 109.6 h** | per-type-median baseline MAE 123.7 h | Beats baseline — included in predictions |

## P6 type classifier — detail

- **Sweep (val macro-F1):** no-weights/leaves-31 **0.409** · sqrt-balanced/leaves-31 0.408 · sqrt-balanced/leaves-63 0.393 · balanced/leaves-31 0.382 · balanced/leaves-63 0.377 · balanced/leaves-15 0.363.
- **Per-class F1 on val:** No Power Supply-Individual 0.786 (54,535 cases), No Power Supply-Area 0.452 (22,094), Supply Issues 0.048 (8,771), Meter Management 0.904 (5,225), Billing Matters 0.307 (736), Emergency 0.199 (225), Meter Reading 0.169 (99). Meter Reading is caught now (was 0.0 under the baseline); Supply Issues remains the weak class (recall 0.026).
- **Emergency:** recall 0.133 (baseline 0.0), precision 0.39. The trade-off is real and is stated here, not hidden: sqrt-balanced/leaves-31 scores macro-F1 0.408 — only 0.002 below the winner — with Emergency recall 0.360. The winner was kept because model selection was fixed in advance as max val macro-F1; the sqrt config is the first upgrade-round candidate if Emergency recall is weighted more heavily.
- **Target encoding tried and rejected:** smoothed per-section/source/division class rates lowered val macro-F1 to 0.381 (from 0.409), so the final model does not use them.

## P6 office — detail

- Office is a deterministic function of complaint type in both train and val (oracle mapping from the *true* type scores macro-F1 1.000), so predicting the office from the *predicted* type (0.735) beats training a direct office classifier (best 0.688). Billing Matters / Meter Reading → Billing Group; Meter Management → Meter Management Group; everything else → Section Office.

## P6 resolution hours — detail (and the NaT bug that was fixed)

- **Target:** hours from complaint to completion. Train median 25.0 h, mean 239.1 h.
- **The bug:** 61 train rows (72 val) have no completion date (NaT). NaT as an int is int64-min; subtracting it overflowed int64 and wrapped to a huge positive, giving a train mean of ~1.8e16 hours and a baseline MAE of ~1.7e17 hours in the first run. Fixed by dropping NaT rows *before* any arithmetic (the function returns NaN for them, and only finite rows enter training/evaluation).
- **Model:** LightGBM on log1p(hours), features = intake fields + the classifier's *predicted* type (never the true type, withheld in test). Val MAE 109.6 h vs per-type-median baseline 123.7 h — an 11% win, so `pred_resolution_hours` is included. Test predictions: median 22.4 h, max 3,227 h (the true max in train is 12,168 h, so the long tail is real).

## Features used (leakage check)

Test files were inspected first — the models use ONLY columns present in test:

- `source`, `circle_name`, `division_name`, `sub_division_name`, `section_name`, `segment_rural_urban`, `category`, plus date/time-derived `days_since_start`, `month`, `year`, `day-of-month`, `day-of-week`, `hour`, `minute`, `is_weekend`. Resolution model adds the classifier's predicted type.
- **Never used:** complaint type/sub-type, status, completion dates/times, resolving office. `complaint_id` is used only as a prediction-file key.
- Train/val rows with NULL type or office were dropped (0 such rows in this data).

## Prediction file (validated)

- `predictions/OneSpirit_S6_predictions.csv` — **122,466 rows**. Columns: `complaint_id, pred_complaint_type, pred_office, pred_resolution_hours`.
- Validation performed in-script and re-checked independently: exact row count, no duplicate ids, prediction keys exactly equal the test-file keys (no missing/extra), no NaNs, labels only from the known type/office sets, resolution hours ≥ 0 and finite, and every row's office equals the deterministic mapping of its predicted type (0 mismatches).
- Test predicted mix: No Power Supply-Individual 89,231 · No Power Supply-Area 27,429 · Meter Management 3,903 · Supply Issues 1,112 · Billing Matters 562 · Emergency 192 · Meter Reading 37. Offices: Section Office 117,964 · Meter Management Group 3,903 · Billing Group 599.

## Files

- `train_s6.py` — full training + prediction pipeline (DuckDB reads, LightGBM).
- `models/p6_type_classifier.pkl`, `models/p6_office_mapping.pkl`, `models/p6_resolution_regressor.pkl`.
- `metrics.json` — all val numbers above.
- `predictions/` — the Stage 2 prediction file, ready to upload in the portal's Stage 2 checkpoint (due 3 Jan 2027, 23:59 IST).

## What to improve next

1. **P6 type:** try the sqrt-balanced/leaves-31 config if Emergency recall matters more than the last 0.002 of macro-F1; try smoothed target encoding again only with a different alpha; Supply Issues (recall 0.026) has no obvious test-available signal — it may be intrinsically hard from intake fields alone.
2. **P6 resolution:** MAE 109.6 h is still large vs a 25 h median — most of the error is the long tail of slow complaints. A per-type model or a quantile approach could help; verify against the Stage 2 uploader first.
3. Re-verify the prediction file against the portal's Stage 2 uploader when it opens (16 Dec 2026).
