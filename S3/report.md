# Stage 2 — Problem 3 (AT&C Loss): first models

Team One Spirit (solo, Kaushik). Built 7 Dec 2026 — early Stage 2 work (official window 16 Dec 2026–3 Jan 2027). Code: `train_s3.py` in this folder. Metrics: `metrics.json`. Retrained 7 Dec 2026 after fixing the day-of-month feature (`dom` was computed as days-minus-months ≈ 19700; now correctly 1–31) and adding the FSMTR/NOIRR zero-amount rule — macro-F1 0.411 → 0.415.

## Headline results (validation split, train-only models)

| Task | Model | Val metric | Baseline | Verdict |
|---|---|---|---|---|
| P3a irregularity type | LightGBM multiclass (sqrt-balanced class weights, 31 leaves) | **macro-F1 0.415**, accuracy 0.793 | macro-F1 0.239 | Beats baseline by a wide margin |
| P3a final bill amount | LightGBM log1p regression (+ predicted class as feature) | **WAPE 0.658**, MAE ₹18,239 | median baseline WAPE 0.727, MAE ₹20,150 | Beats median baseline — included in predictions |
| P3b feeder billed energy | Month-mean billed/input ratio (closed form) | **WAPE 0.207**, loss-% MAE 13.5 pts | input × 0.681: WAPE 0.215, loss MAE 14.1 pts | Beats baseline |

## P3a classifier — detail

- **Sweep (val macro-F1):** sqrt-balanced/leaves-31 **0.415** · balanced/leaves-63 0.384 · no-weights/leaves-31 0.380 (best accuracy 0.815 but lower macro-F1) · balanced/leaves-31 0.377 · balanced/leaves-15 0.366.
- **Per-class F1 on val:** DT 0.869 (7,894 cases), DAE 0.564 (1,937), UUE 0.536 (468), FSMTR 0.105 (7), NOIRR 0.000 (3). The baseline scored 0.0 on FSMTR and NOIRR and 0.08 on UUE; the model lifts DAE and UUE far above baseline and even catches 1 of 7 FSMTR cases. NOIRR (13 train rows) remains uncaught.
- **Why it works:** location is genuinely informative — e.g. Circle II BBSR is 34.8% DAE vs Circle I 6.7%; the section-level rates carry the signal.

## P3a amount regression — detail

- **Target:** `final_net_bill_amoun` (final assessed bill amount, INR) — the Data Guide's optional `pred_final_bill_amount_inr`.
- **Model:** LightGBM on log1p(amount), features = location + date + the classifier's *predicted* class (never the true class, which is withheld in test). Val WAPE 0.658 vs global-median baseline 0.727, MAE ₹18,239 vs ₹20,150 — a clear win, so `pred_final_bill_amount_inr` is included in the predictions file.
- **Zero-amount rule:** FSMTR and NOIRR bills are always exactly ₹0 in train (21 and 13 rows), so any prediction with a predicted class of FSMTR or NOIRR is set to ₹0 — in validation and in the test predictions. The amount refit uses the *final* (train+val) classifier's predicted classes, matching test-time behaviour.
- **Caveat:** amount is hard to predict from location+date alone (WAPE 0.66 is still large); the per-class medians differ (DT ₹16.5k, DAE ₹27.9k, UUE ₹17.8k; FSMTR/NOIRR exactly ₹0 in train), which is most of what the model can use.

## P3b feeder billed energy — detail

- **Tested on val:** flat × 0.681 baseline WAPE 0.2154 · LightGBM ratio model 0.2175 · LightGBM direct (log-billed) model 0.2146 · **month-mean ratio rule 0.2066**.
- **Chosen model:** closed-form month-mean billed/input ratio (computed from train; final model refit on train+val). Billed = input × month-mean-ratio. Loss-% MAE 13.5 pts.
- **Why the simple rule wins:** the split is by feeder, so no per-feeder history exists in train for val/test feeders, and the ratio is nearly flat in input size (0.66–0.70 across deciles). The only real signal is calendar month (train ratio 0.60 in Apr 2026 to 0.73 in Nov 2025). Shrinkage toward the global mean, residual LightGBM on input size, and input-decile adjustments were all tested and did not help. The trees cannot beat the month means because each calendar month appears once in the data (Aug 2025–Jul 2026), so "month" is effectively the year-month.

## Features used (leakage check)

Test files were inspected first (DuckDB DESCRIBE) — the models use ONLY columns present in test:

- **P3a (+ amount):** `circle_name`, `division`, `sub_division`, `section`, plus date-derived `days_since_start`, `month`, `year`, `day-of-month`, `day-of-week`. Amount model adds the classifier's predicted class.
- **P3b:** calendar `month` + `input_energy_kwh` (as multiplier).
- **Never used:** irregularity, all assessment amounts/units, load found, supply status, billing/sanctioned category, purpose of premises, consumer type, billed/collected amounts. `consumer_id` is used only as a prediction-file key (salted hash of unseen consumers — no signal).
- Train/val rows with NULL target were dropped (P3a: 8 train, 4 val).

## Prediction files (validated)

- `predictions/OneSpirit_S3_inspections_predictions.csv` — **10,133 rows** (test has 10,140 rows; 7 duplicate `(consumer_id, inspection_date)` keys collapsed to one row each, per the Data Guide's "10,133 distinct keys"). For the one duplicate pair with conflicting location (`0ffb686c9297`, 2025-10-24), the row *with* location was kept over the all-NULL-location row. Columns: `consumer_id, inspection_date (YYYY-MM-DD), pred_irregularity, pred_final_bill_amount_inr`. Test predicted mix: DT 7,524 · DAE 2,091 · UUE 494 · FSMTR 15 · NOIRR 9. All 15 FSMTR and 9 NOIRR amounts are exactly ₹0 (zero-amount rule).
- `predictions/OneSpirit_S3_feeders_predictions.csv` — **1,514 rows**. Columns: `feeder_mask_id, month (YYYY-MM-DD), pred_billed_energy_kwh`.
- Validation performed in-script: exact row counts, no duplicate keys, prediction keys exactly equal the test-file keys (no missing/extra), no NaNs, labels only from {DT, DAE, UUE, FSMTR, NOIRR}, amounts ≥ 0 and finite, billed energy > 0 and finite.

## Files

- `train_s3.py` — full training + prediction pipeline (DuckDB reads, LightGBM).
- `models/p3a_classifier.pkl`, `models/p3a_amount_regressor.pkl`, `models/p3b_regressor.pkl` (month-mean dict).
- `metrics.json` — all val numbers above.
- `predictions/` — the two Stage 2 prediction files, ready to upload in the portal's Stage 2 checkpoint (due 3 Jan 2027, 23:59 IST).

## What to improve next

1. **P3a:** target-encoded section/division class rates were tried 7 Dec 2026 (smoothed, train-only): val macro-F1 0.4144 vs 0.4149 without — rejected, no improvement. An ensemble of the top-2 configs is untested; FSMTR/NOIRR likely cannot be caught at all (only 34 train rows combined — no more signal in test-available features).
2. **P3b:** the month-mean rule is near the ceiling for test-available features. Linking Problem 1 feeder load was tried 7 Dec 2026 and rejected: via `feeder_master` (feeder_mask_id suffix → METER_CODE), S1-train monthly mean load covers 72.6% of val feeder-months, but a LightGBM ratio model with the load feature scores val WAPE 0.2105 vs the month-mean rule's 0.2044 on the same with-load rows — the load adds no signal beyond calendar month. (A direct last-6-chars string match between P3 feeder ids and S1 METER_CODEs gives 0/185 overlap; the mapping only exists through `feeder_master`.)
3. **P3a amount:** currently location+date only; error is dominated by within-class variance. No obvious test-available feature fixes this — keep as a secondary output.
4. Re-verify the prediction files against the portal's Stage 2 uploader when it opens (16 Dec 2026) — a wrong file is rejected with a message naming the problem.
