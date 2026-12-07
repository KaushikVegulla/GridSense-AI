# Problem 6 — Consumer Grievance Intelligence

`train_s6.py` — tabular classifier for complaint type (+ office) from
intake fields only (source, date/time, location, segment, tariff
category). NO complaint text exists in the data, so no NLP.
Baseline to beat: most-common-type-per-channel macro-F1 **0.297**
on validation (91,685 complaints); Emergency recall is 0 under the
baseline.

- `models/` — `p6_type_classifier.pkl` (LightGBM, dict with `encodings`
  and optional target-encoding maps), `p6_office_mapping.pkl`
  (type→office, because office is a deterministic function of type),
  and `p6_resolution_regressor.pkl` only if it beats the per-type-median
  baseline on validation. Loaded by the app's `/predict/s6` endpoint
  via `app/features.s6_features`.
- `predictions/` — `OneSpirit_S6_predictions.csv` (122,466 test rows:
  pred_complaint_type + pred_office + optional pred_resolution_hours).
- `report.md` — validation metrics vs the baseline, features used,
  prediction-file validation. (Written after the retrain finishes;
  see `metrics.json` for the numbers.)

Status 7 Dec 2026: retraining after two fixes — the day-of-month
feature (`dom` was ~19700, now 1–31) and the resolution-hours NaT
overflow (rows with a missing completion date are dropped before any
arithmetic; the old bug gave a train mean of ~1.8e16 hours). The
previous run's numbers (type macro-F1 0.405, Emergency recall 0.33,
office mapping 0.730) are superseded — do not quote them; the retrain
re-measures everything.
