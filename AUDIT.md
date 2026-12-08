# GridSense-AI Stage 2 — direct file audit (human read-through)
Date: 7 Dec 2026, ~14:10 IST. Auditor: Kaushik, reading every file directly (no PR).
Scope: `stage2/` only — README, .gitignore, requirements, run.sh, common/*,
app/*, S3/*, S6/train_s6.py + live log, S1/S6 READMEs. P6 training was still
running during most of the audit; it stopped mid-run (see Finding 1).
Live test: started the FastAPI app on 127.0.0.1:8001 and called
/health, /predict/s3/inspections, /predict/s3/feeders, /predict/s6.

## Verdict
Do NOT push as-is. P3 classifier + prediction files are solid and leakage-clean.
But the prototype app's P3b endpoint is broken (500 on every call), the P6
resolution experiment is poisoned by a NaT overflow, P6's app wiring does not
match what train_s6.py saves, and the Stage 2 README contradicts metrics.json
on P3b. Fix Findings 1–4 before pushing; 5–8 before the demo.

## Critical

### 1. P6 training stopped mid-run — no models, no predictions, no error in log
- `S6/train_s6.log` ends at `P6-res val baseline (per-type median):
  MAE=173834180942193664.00 h`. No model-MAE line, no `DONE`.
- At 14:10 IST no `train_s6.py` process is running, `S6/models/` and
  `S6/predictions/` are empty, and no `S6/metrics.json` / `S6/report.md` exist.
- It was alive at 14:09 (29 min CPU). It ended silently between 14:09–14:10.
- Action: do not trust a rerun until Finding 2 is fixed; rerun capturing
  stderr to a file (`... 2>&1 | tee`) and check exit code.

### 2. P6 resolution-hours is garbage — NaT int64 overflow (train_s6.py hours_between)
- Log: `resolution hours: train median=25.0 mean=18194898834648740.0`.
  Median is sane (25 h); mean is ~1.8e16 h.
- Root cause, reproduced directly: 61 train rows have `completion_by_date`
  = NaT. `comp_date.astype("datetime64[D]").astype(int)` gives int64-min
  (-9223372036854775808); `(comp_day - start_day)` overflows int64 and
  wraps to a huge positive, ×24 = 2.2e20 h for one row (row 431).
  `np.clip(hrs, 0, None)` keeps the huge positives.
- Consequence: per-type-median baseline MAE is 1.7e17 h, the LightGBM
  regressor trains on `log1p(huge)`, and the include/don't-include test
  (`mae_model < mae_base * 0.97`) is meaningless.
- Fix: drop rows with NaT `completion_by_date` (and NaT complaint date)
  before computing hours, in both train and val; recompute median/MAE.
  DuckDB check confirms true max is 12,168 h, min 0 h.

### 3. /predict/s3/feeders is broken — 500 on every call (live-tested)
- Live: `POST /predict/s3/feeders` → `500 {"detail":{"status":"error",
  "message":"'encodings'"}}`.
- Root cause: the chosen P3b model is the month-mean rule. `train_s3.py`
  saves it as `{"model": {"kind":"month_mean", "month_mean_ratio":...},
  "kind":"month_mean", "feature_order":["month"], "note":...}` — no
  `"encodings"` key, and `"model"` is a dict, not a LightGBM model.
  `app/main.py:predict_s3_feeders` does `feed_features(req.features,
  art["encodings"])` → KeyError before it ever predicts.
- Second, related mismatch: `main.py` checks `art.get("kind") == "ratio"`,
  but `train_s3.py` saves `"ratio_lgbm"` / `"direct_log"` / `"month_mean"`.
  Even a ratio model would fall through to the `direct_log` branch and
  return `expm1(0.68) ≈ 2 kWh` instead of `ratio × input`.
- Fix: teach `main.py` the month-mean case explicitly —
  `billed = input_energy_kwh × month_mean_ratio[month]`, with the global
  mean as fallback — and align the kind strings (`ratio_lgbm`,
  `direct_log`, `month_mean`). Do not let the demo call this endpoint
  until a live call returns 200.
- Note: `/health` still says `s3_feeders: true` — it only checks the file
  exists, not that it loads or predicts. Health is not a serving check.

### 4. P6 app wiring does not match what train_s6.py saves
- `app/main.py` looks for `S6/models/complaints_model.pkl` and its
  `_generic_predict` does `pd.DataFrame([req.features])` then
  `model.predict(X)` — no feature builder, no office mapping, no
  target-encoding handling.
- `train_s6.py` actually saves `p6_type_classifier.pkl`,
  `p6_office_mapping.pkl`, and (if included) `p6_resolution_regressor.pkl`
  — a different filename, a dict artifact with `encodings` /
  `feature_order` / `use_target_encoding`, and office via a type→office
  mapping, not a direct classifier.
- So even after P6 finishes, `/predict/s6` will still answer 503
  ("not trained yet") because `complaints_model.pkl` will never exist.
- Same pattern for P1: `app/main.py` expects `forecast_model.pkl`, no
  feature builder exists yet — fine for now, but do not demo S6/S1
  through the app until a real `s6_features` builder exists, mirroring
  `app/features.py` for P3.
- Also: `_load_artifact` caches `None` for a missing model forever, so a
  model trained after the server starts will still 503 until restart.
  Fix: don't cache the miss, or clear the cache on /health.

## High

### 5. `dom` (day-of-month) is wrong everywhere — same bug in 3 files
- `train_s3.py`, `train_s6.py`, `app/features.py` all compute
  `dom = days - int(dt.astype("datetime64[M]").astype(int)) + 1`.
  That subtracts *months* since epoch (~600) from *days* since epoch
  (~20,000). Verified: 2025-10-15 → `dom` = 19708, real day = 15;
  2025-04-01 → 19517, real day = 1.
- Impact is limited, not fatal: train and serve use the *same* wrong
  formula, so there is no train/serve skew, and the feature is almost a
  copy of `days_since_start`. But the model has no real day-of-month
  signal, and any jury/reader checking the code will spot it.
- Fix (all three files, identically): compute day-of-month from the
  date, e.g. `dt.astype("datetime64[D]") - dt.astype("datetime64[M]")`
  as days + 1. Retrain P3/P6 after fixing, or drop `dom` and say so.

### 6. Frontend field names do not match the backend (app/static/index.html)
- P3a tab sends `circle`, backend `insp_features` reads `circle_name` →
  circle is always treated as missing/unknown.
- P3b tab sends `feeder_mask_id`, backend `feed_features` reads
  `feeder_name` → feeder is always unknown (and P3b is broken anyway, #3).
- P6 tab sends `channel/date/time/circle/division/.../segment/
  tariff_category`; training columns are `source/complaint_date/
  complaint_time/circle_name/division_name/.../segment_rural_urban/
  category`. P1 tab sends `meter_code/interval_end_time`, which no
  feature builder understands.
- Fix: rename the frontend keys to exactly the backend/training names,
  or add a translation layer in `main.py`. Test each tab with a real
  click after fixing — a form that silently sends unknown categories
  is worse than a form that errors.

### 7. Stage 2 README contradicts metrics.json on P3b
- `README.md` (Status → Problem 3): "P3b billed energy: val WAPE
  **0.2146** vs baseline 0.2154 — barely beats the baseline; honest
  note, needs improvement (month-mean-ratio rule was close behind)."
- `S3/metrics.json` + `S3/report.md`: month-mean rule WAPE **0.2066**,
  direct LightGBM 0.2146, baseline 0.2154. The README quotes the
  *direct* model's number as if it were the chosen model.
- Also stale in README: S3/report.md is listed as "(to be written by
  the training run)" — it exists and is good; the upgrade path says
  "add `S6/train_p6.py`" but the file is `train_s6.py`; the S6 section
  still says the app loads `complaints_model.pkl` (see #4).
- Fix: update the README numbers to 0.2066 / loss-MAE 13.5, and fix the
  stale lines. A jury will read the README first.

## Medium

### 8. `common/predict.py` would reject the real P3 prediction file
- `validate_predictions` requires `len(pred) == len(test)`. P3
  inspections legitimately dedupe 10,140 test rows → 10,133 distinct
  keys, so this helper would raise on the file `train_s3.py` actually
  produced. `train_s3.py` correctly does *not* use it (it has its own
  `validate_csv`), so the helper is dead code that contradicts the
  pipeline. Fix: allow an explicit expected-row count / distinct-key
  count, or delete it and say validation lives in the training scripts.

### 9. P6 baseline helper has a latent length bug
- `train_s6.py: mode_per_channel(tr, ytr[keep_tr], va)` zips the full
  `tr["source"]` (742,132) against the filtered `ytr[keep_tr]`. It only
  works today because NULL targets are 0 in train/val (log confirms).
  If any NULL ever appears, the channel→type mapping silently misaligns.
  Fix: filter the dataframe first, then zip.

### 10. P3a amount refit uses the old classifier's predictions
- In the refit, `A_tr`/`A_va` were built with `best_clf` (train-only)
  predictions, while test-time amounts use `final_clf` (train+val)
  predictions. Small skew, not leakage (predicted class only, never
  true class — that part is correct). Fix by rebuilding amount features
  with `final_clf` before refitting the amount regressor, or note it
  as a known approximation in the report.

## Low / hygiene

- **No secrets found.** Grep for api-key/password/secret/token/private-key
  across all `.py/.md/.txt/.html/.sh` (excluding `.venv`) returned nothing.
- **No raw data in stage2/.** `find` shows no `.parquet`, no dataset CSVs.
  `.gitignore` correctly excludes `datasets/`, `*.parquet`, `.venv/`,
  `__pycache__/`, `*.log`. But it does *not* exclude `*.pkl` — the three
  P3 models (9.9 MB total) *will* be committed. That is probably intended
  (the app loads them), but say so explicitly in the README/.gitignore
  comment; the current comment "models are rebuilt from training scripts"
  sits above `*.log` only and reads as if models are excluded.
- **Prediction CSVs are committable** (not excluded by `.gitignore`) —
  intended, per README. Their contents are keys + predictions only;
  spot-checked headers/rows look right (10,134 lines incl. header for
  inspections, 1,515 for feeders).
- **Unpinned versions** in `requirements.txt` (`fastapi`, `lightgbm`,
  etc. with no `==`). A fresh install may not load the pickled
  LightGBM/sklearn models. Pin the versions from the working `.venv`
  before pushing.
- **No tests, no docstrings on some helpers, dead code:** `train_s3.py`
  has `_, _, leaves_b, lr_b, n_b = None, ...` (unused); `common/data.py`
  `query()` is documented "read-only" but runs arbitrary SQL on a
  read-write DuckDB connection — internal use only, but rename it or
  open the connection `read_only=True` if it ever takes outside input.
- **Pickle loading:** `app/main.py` uses `joblib.load` on local `.pkl`
  files. Fine locally; never load a pickle you did not train.
- **Stale placeholder READMEs:** `S6/README.md` and `S1/README.md` still
  say "Nothing here yet" — S6 now has a (broken, #1–2) training script
  and a running log. Update them when P6 lands.
- **P6 Meter Reading is uncaught** (F1 0.0, 99 val rows) and Emergency
  precision is only 0.19 (recall 0.33) — the report should say so
  plainly; the type classifier's headline 0.4046 macro-F1 is real
  (baseline 0.297, Emergency recall 0 → 0.33), but the two rarest
  classes are still effectively missed.
- **P3 report claim verified:** "Circle II BBSR is 34.8% DAE vs Circle
  I 6.7%" — checked against train data: Circle II 3,142/9,035 = 34.8%,
  Circle I 652/9,664 = 6.7%. Correct.
- **P3 numbers verified:** classifier macro-F1 0.411, amount WAPE
  0.658 vs median 0.727, P3b month-mean WAPE 0.2066 — all match
  `metrics.json`; the prediction files' row counts and key checks in
  `train_s3.py` are sound, and the dedup note (7 duplicate keys,
  `0ffb686c9297`/2025-10-24 kept the row with location) is in the code.

## What passed (worth keeping)
- Leakage discipline in P3 and P6 type/office: only test-available
  columns are features; withheld outcome/post-inspection fields are
  never used; `consumer_id`/`complaint_id` are keys only. The P3a
  amount model correctly uses the *predicted* class, never the true class.
- P3 prediction files: exact key match to test, no dupes/NaNs, labels
  valid, amounts ≥ 0 — validated in-script, and the counts check out.
- P6 office insight is real: office is a deterministic function of type
  (oracle mapping macro-F1 1.0000 on val), so the type→office mapping
  (0.7303) beating the direct classifier (0.7065) is expected, not a bug.
- P6 target-encoding experiment was done honestly: it *lowered* val
  macro-F1 (0.4046 → 0.3848) and was correctly rejected.
- Live P3a works: `POST /predict/s3/inspections` → 200, DT,
  ₹18,123.64. P6/S1 honestly return 503 "not trained yet".

## Fix order (my recommendation)
1. Fix P6 `hours_between` NaT handling; rerun P6 with stderr captured.
2. Fix `main.py` P3b month-mean handling + kind strings; live-test
   `/predict/s3/feeders` to 200.
3. Fix `dom` in train_s3/train_s6/features.py; retrain P3 (and P6).
4. Wire P6 in the app (real feature builder + `p6_type_classifier.pkl`
   + office mapping) and fix frontend field names; click-test every tab.
5. Fix README P3b number + stale lines; pin requirements; update
   S6/S1 READMEs; then push.

---

# Audit Part 2 — prediction files + GitHub repo (continued, 7 Dec 2026 ~14:15 IST)

## New findings

### 11. Amount model predicts non-zero bills for classes that are always ₹0 (High)
- Train data, checked directly: FSMTR final bill amount median = ₹0,
  max = ₹0 (21 rows); NOIRR median = ₹0, max = ₹0 (13 rows).
- Predictions: FSMTR mean ₹2,879 (median ₹1,103, max ₹8,522, n=15);
  NOIRR mean ₹2,913 (median ₹765, max ₹7,009, n=9).
- The amount regressor has `pred_class` as a feature but still predicts
  >₹0 for these classes. Fix: post-process — if predicted class is
  FSMTR or NOIRR, set `pred_final_bill_amount_inr = 0`. Free WAPE
  improvement, and a jury checking per-class amounts will spot it.
- Related: 66 predictions are exactly ₹0 across DT/DAE/UUE; 2 rows are
  >₹100k (UUE ₹243,925; DAE ₹102,813). Those two are within the train
  range (DAE max ₹4.41M, UUE max ₹1.27M), so not impossible — but no
  cap/clip logic is documented. Keep an eye on them in the final report.

### 12. Feeder prediction file is good — the app, not the file, is broken
- Re-checked by joining predictions to test inputs on
  `(feeder_mask_id, month)`: 0 unmatched rows, 0 nulls, 0 duplicate keys.
- Implied billed/input ratio: mean 0.683, min 0.598, max 0.734 — exactly
  the month-mean rule's range (Apr 2026 0.598 … Nov 2025 0.734).
- Inspection file re-checked too: 10,133 rows, class mix DT 7,537 /
  DAE 2,071 / UUE 501 / FSMTR 15 / NOIRR 9 (matches S3/report.md),
  dates 2025-04-02 to 2026-10-31, no nulls, no duplicate keys.
- So Finding 3 stands as an app bug only; do not regenerate the P3b file.

### 13. GitHub repo README heading still says GridSense-Al (confirmed via API)
- `GET /repos/KaushikVegulla/GridSense-AI/contents/README.md` decodes to
  `# GridSense-Al` on line 1; the body text correctly says GridSense-AI.
- Licence confirmed MIT (`spdx_id: MIT`). The repo's root `.gitignore`
  is the GitHub Python template from creation.
- Fix the heading when the stage2 README is pushed. Also decide the
  push layout before pushing: if stage2's contents go to the repo root,
  stage2/.gitignore becomes the root .gitignore (good — it excludes
  `*.parquet`, `datasets/`, `.venv/`); if stage2/ goes in as a subfolder,
  the root Python .gitignore does *not* exclude `*.pkl`/`*.parquet`
  at the top level, so add those patterns at the root too.

## Part 2 verdict
No new blockers beyond Part 1, except Finding 11 (easy fix, do it in
the P3 retrain after the `dom` fix). The P3 prediction files survive a
second, independent check. The repo itself is clean: public, MIT, no
code pushed yet, no data in it.

---

# Fix verification — 7 Dec 2026, ~15:00 IST (fixes applied after the audit)

Every finding below was fixed and re-verified live. Numbers are from the
retrains and the live app, not from the pre-fix runs. (Auditor remains
Kaushik; the fixes were implemented by the assistant.)

| # | What changed | Live evidence |
|---|---|---|
| 1 | P6 retrained from the fixed script (see #2); run captured to `S6/train_s6.log`, exit code 0, `DONE` | `S6/train_s6.log` ends `DONE`, EXIT=0; `S6/models/` has 3 pkls; `S6/predictions/OneSpirit_S6_predictions.csv` 122,466 rows; `S6/metrics.json` exists |
| 2 | `hours_between` rewritten: rows with NaT `completion_by_date`/`complaint_date` dropped **before** arithmetic (float64 only on valid rows) | Train mean 239.1 h (was 1.8e16), median 25.0 h; val median 25.4 h; baseline MAE **123.65 h** (was 1.7e17); model MAE **109.60 h** — included |
| 3 | `main.py` P3b handles kind `month_mean` explicitly (billed = input × month-mean ratio, global-mean fallback); kind strings aligned `ratio_lgbm`/`direct_log`/`month_mean` | `POST /predict/s3/feeders` → **200**, Oct 2025: 706,751.05 kWh on 1,000,000 in; Apr 2026: 597,818.14 kWh (was 500 `'encodings'`) |
| 4 | P6 wired into the app: `s6_features` in `app/features.py` mirrors `train_s6.py`; loads `p6_type_classifier.pkl` + `p6_office_mapping.pkl` (+ resolution regressor if present); `_load_artifact` no longer caches None misses | `POST /predict/s6` → **200**: `{"pred_complaint_type":"No Power Supply-Individual","pred_office":"Section Office","pred_resolution_hours":3.27}` (real test-row values) |
| 5 | `dom` fixed identically in `S3/train_s3.py`, `S6/train_s6.py`, `app/features.py`: `dom = days - month_start_days + 1` | Verified: 2025-10-15 → 15, 2025-04-01 → 1, 2026-01-31 → 31, 2025-02-28 → 28 (was 19708/19517) |
| 6 | Frontend field names fixed in `app/static/index.html`: P3a `circle_name`, P3b `feeder_name`, P6 `source/complaint_date/complaint_time/circle_name/division_name/sub_division_name/section_name/segment_rural_urban/category` | Live test sends the exact JSON the HTML sends; all endpoints 200 (see #3/#4). P6 select **values** also fixed to real train values (see below) |
| 7 | README P3b corrected to WAPE **0.2066** / loss-MAE 13.5; stale lines fixed (S3 report exists, file is `train_s6.py`, S6 model filename); repo root README now starts `# GridSense-AI` | `README.md` numbers match `S3/metrics.json`; heading verified below at push |
| 8 | `common/predict.py` `validate_predictions` accepts `expected_rows` for distinct-key counts | Re-run on real files: inspections `keys_match: True` (10,133 vs 10,140 test rows), feeders `keys_match: True` (1,514) |
| 9 | `mode_per_channel` filters the dataframe first, then zips; resolution baseline uses finite-hours rows only | Fixed in `train_s6.py`; retrain log shows sane baselines throughout |
| 10 | Amount refit rebuilds features with `final_clf` predictions (not train-only `best_clf`); dead line removed | In `train_s3.py`; retrained amount WAPE 0.6578 |
| 11 | FSMTR/NOIRR amounts post-processed to ₹0 in val and test predictions, and in the app | Prediction file: all 15 FSMTR and 9 NOIRR amounts are exactly 0.0 (was mean ₹2,879 / ₹2,913) |
| 12 | Feeder file unchanged (it was good); the app bug is fixed — see #3 | Live 200 with month-mean ratios 0.707 (Oct) / 0.598 (Apr), matching the file's 0.598–0.734 range |
| 13 | Repo README heading fixed by pushing the stage2 README (starts `# GridSense-AI`) as the repo root README | Verified via GitHub API after push (see below) |

## Additional findings fixed during the fix round

- **P6 select values did not match real training data** (monitor finding, 7 Dec 14:21 IST): Source options were Call Center / Mobile App / Web Portal / Walk-in / Social Media / Other — only Social Media was real. Fixed to the 10 real values (Call Centre, IVRS, Mobile Application, Fuse Call Centre, Customer Care Centre, Website, Chat Bot, Social Media, E-Mail, WhatsApp); segment to RURAL / URBAN; category from free-text to a select with all 25 real codes (DOM_OTH … HTGNPR>110). Verified by parsing the HTML options and comparing against the train parquet distinct values: **exact match 10/10, 2/2, 25/25**.
- **P6 retrain timing risk** (monitor finding, 7 Dec ~14:16 IST): PID 9191 started 14:16:23 IST, 53 s *before* the last `train_s6.py` edit (14:17:16 IST), so it was running pre-fix code. Stopped cleanly; file verified to contain the NaT + dom fixes; restarted 14:20:38 IST (PID 9998) from the current file. That run completed EXIT=0 (see #1).
- **P3a target encoding tried, rejected:** smoothed per-section/division class rates, train-only — val macro-F1 0.4144 vs 0.4149 without. Not adopted. The experiment also independently reproduced the retrained baseline (0.4149), confirming the P3 numbers.
- **P3b via P1 feeder load tried, rejected:** via `feeder_master` (feeder suffix → METER_CODE), S1-train monthly mean load covers 72.6% of val feeder-months, but a LightGBM ratio model with the load feature scores val WAPE 0.2105 vs the month-mean rule's 0.2044 on the same with-load rows. Not adopted; month-mean rule stands.

## Retrained numbers (final, verified)

- **P3:** classifier macro-F1 **0.4149** (was 0.411), accuracy 0.7929, per-class DT 0.869 / DAE 0.564 / UUE 0.536 / FSMTR 0.105 / NOIRR 0.0; amount WAPE **0.6578**, MAE ₹18,239 (median baseline 0.7267/₹20,150); P3b month-mean WAPE **0.2066**, loss-MAE 13.54 (baseline 0.2154/14.11). Prediction files: 10,133 inspections + 1,514 feeders, keys match test, no NaNs, FSMTR/NOIRR amounts 0.
- **P6:** type macro-F1 **0.4094** (was 0.4046 pre-fix), accuracy 0.6746, Emergency recall **0.1333** (baseline 0.0), per-class Meter Reading F1 0.169 (was 0.0), Supply Issues 0.048 (weak — recall 0.026); office mapping macro-F1 **0.7353** (direct 0.6876, baseline 0.655); resolution MAE **109.60 h** (baseline 123.65 h). Prediction file: 122,466 rows, keys match test, no NaNs, office equals the deterministic mapping of the predicted type on every row (0 mismatches).
- **Honest trade-off, stated not hidden:** sqrt-balanced/leaves-31 scores macro-F1 0.4077 — only 0.002 below the winner — with Emergency recall 0.360 (vs 0.133). The winner was kept because selection was fixed in advance as max val macro-F1; the sqrt config is the first upgrade-round candidate.

## Live app test (fresh server, 7 Dec 2026, after both retrains)

`uvicorn app.main:app --host 127.0.0.1 --port 8001`, real values taken from the test files:

- `GET /` → **200** (index.html, contains the real P6 select values)
- `GET /health` → **200** — `s3_inspections: true, s3_amount: true, s3_feeders: true, s6: true, s6_office: true, s6_res: true, s1: false`
- `POST /predict/s3/inspections` → **200**, DT, ₹12,938.79
- `POST /predict/s3/feeders` → **200** (Oct 706,751.05 kWh; Apr 597,818.14 kWh)
- `POST /predict/s6` → **200** (type + office + resolution hours)
- `POST /predict/s1` → **503** `not_trained` (honest — P1 not built yet)

## Push (partial — 23 of 30 files; 7 still to upload)

Stage 2 contents pushed as the repo root to `KaushikVegulla/GridSense-AI`
(main), commit **b6ee56e18328e40ea4cef200e4c12216ce70ee19**
(https://github.com/KaushikVegulla/GridSense-AI/commit/b6ee56e18328e40ea4cef200e4c12216ce70ee19):
README.md, requirements.txt (pinned versions from the working .venv),
run.sh, .gitignore, common/, app/, S3/ (code, metrics, report, 2
prediction CSVs), S6/ (code, metrics, report), S1/README.md, AUDIT.md.
Verified via GitHub API after pushing: the 23 files are on main and the
README renders as `# GridSense-AI`. No `.parquet`, `datasets/`, `.venv/`,
`__pycache__/`, `*.log`, secrets, or raw data CSVs in the push.

**NOT yet on GitHub (7 files) — the app cannot serve models until these
are uploaded, so this is not a complete delivery yet:**
- `S3/models/p3a_classifier.pkl` (8.3 MB), `S3/models/p3a_amount_regressor.pkl` (1.6 MB), `S3/models/p3b_regressor.pkl`
- `S6/models/p6_type_classifier.pkl` (11 MB), `S6/models/p6_resolution_regressor.pkl` (1.4 MB), `S6/models/p6_office_mapping.pkl`
- `S6/predictions/OneSpirit_S6_predictions.csv` (6.6 MB)
- Why they are missing: the stored PAT returns **403 "Resource not
  accessible by personal access token"** on blob creation (read works,
  write does not), and the GitHub App `push_files` route is text-only
  (UTF-8, ≤16 MiB per snapshot) and rejects the 6 binary `.pkl` files;
  the 6.6 MB S6 CSV alone also fails with **HTTP 413 request body too
  large** through that route. These 7 files must be uploaded another
  way — GitHub web upload from the main agent's browser, or a PAT/App
  with contents:write on this repo. Until then the pushed app answers
  503 "not trained yet" for P3/P6 on a fresh clone.
- The local 101 MB `.deps-cache/` and `DEPENDENCIES.md` are excluded
  (now also in `.gitignore`) and were never pushed.

## P1 verification (added 7 Dec 2026, ~13:15 IST — after P1 was built)

- **P1 built and verified:** final config `direct_leaves63_lagmask50`
  (600-tree refit on a seeded 50% train+val sample). Test-pattern val
  WAPE **0.2480** vs 28-day-lag baseline 0.2743; raw val WAPE 0.2058,
  masked-val 0.2497. The test-pattern metric (lags masked per October
  availability) is the honest headline; expected test WAPE ≈ 0.25.
- **Sweep reproduced exactly:** re-running the winning config on
  train-only (400 trees) reproduced the sweep numbers to 4 decimals
  (0.2058 / 0.2497 / 0.2480), confirming determinism. Per-month:
  Aug test-pattern 0.2327, Sep 0.2700, Oct 0.2352 (1,300 rows only).
- **Prediction file independently verified** (DuckDB, separate script):
  3,771,493 rows; 0 duplicate keys; 0 nulls; 0 negatives; keys match
  test exactly (0 missing, 0 extra). Min 0.0, median 0.6288, mean
  1.1022, max 13.3167.
- **App spot-check:** `/predict/s1` for test row XXX100158 /
  2026-10-12 23:45 returned 0.5453, exactly the batch value (diff 0.0).
  Unknown meter returns the global-median fallback (0.6282), no crash.
- **Live test (fresh server, 7 Dec 2026):** `GET /health` 200 with
  `s1: true`; `POST /predict/s1` 200 with and without lags; S3/S6
  endpoints re-tested 200 — no regression. (The 503 line above is now
  historical: P1 is trained.)
- **Two verification mistakes caught and fixed, not hidden:** (1) a
  first per-month eval used a global searchsorted across meters, so all
  lags came back missing and masked == raw — the numbers were discarded
  and the eval was redone with the training script's own per-meter
  `compute_lags`; (2) evaluating the final train+val refit on val gave
  WAPE 0.1655, which is in-sample and is NOT quoted anywhere as a
  validation result — all val metrics quoted are from the train-only
  sweep model.
- **Known limits carried over:** training rows are a seeded sample
  (52%/50%) — full-data refit is the first upgrade candidate; no
  weather/holidays; no automated tests/CI (same gap as P3/P6).

## Still below AIR-1 standard (honest gaps)

- **P1 built — remaining gaps:** expected test WAPE ≈ 0.25 (not 0.21);
  September is the hard month (test-pattern 0.2700); training on a
  seeded 50% sample, not full data; no weather/holidays. Jury demo
  4–5 Jan 2027.
- **P3a NOIRR F1 0.0, FSMTR 0.105:** only 34 train rows combined; no
  test-available feature is known to separate them. Acceptable, stated.
- **P6 Supply Issues recall 0.026, Emergency recall 0.133** (winner
  config): the sqrt config trades 0.002 macro-F1 for 0.360 Emergency
  recall — decide in the upgrade round which the jury values more.
- **No automated tests** for the app (the live test is a script in /tmp,
  not in the repo); no CI. The repo is reproducible (pinned
  requirements + run.sh) but not test-covered.


---

# Continuation — 8 Dec 2026 (fresh-clone verification + tests/CI)

## Fresh clone verified end-to-end (closes the Part 2 delivery concern)

The 7 model/prediction files that were missing at the Part 2 push have
since been uploaded (commits 813c08a–a144494). On 8 Dec 2026 the repo was
cloned fresh, a clean venv was built from the pinned `requirements.txt`,
and the app was live-tested:

- `GET /health` → 200, all trained models `true` (`s6_office_clf: false`
  is expected — office is served via the type→office mapping).
- `POST /predict/s3/inspections` → 200 (DT + amount).
- `POST /predict/s3/feeders` → 200, Oct 2025: **706,751.05** kWh and
  Apr 2026: **597,818.14** kWh on 1,000,000 kWh input — identical to the
  pre-push audit values.
- `POST /predict/s6` → 200 (type + office + resolution hours).
- `POST /predict/s1` → 200; test row XXX100158 / 2026-10-12 23:45 →
  **0.5453**, exactly the verified batch value; unknown meter → **0.6282**
  global-median fallback, no crash.

So a fresh clone now serves every endpoint — the app is a complete
delivery, not code-only.

## Automated tests + CI added (closes the "no tests / no CI" gap)

- `tests/test_app.py` — endpoint tests encoding the checks above as
  regression anchors (health, index page, P3a class/amount, P3b
  month-mean ratios, P6 office == deterministic mapping of predicted
  type, P1 known-meter batch value, P1 unknown-meter fallback, and the
  Finding 5 `dom` regression).
- `tests/test_metrics.py` — unit tests for `common/metrics.py`
  (WAPE / MAE / macro-F1 on known values).
- `requirements-dev.txt` — pytest + httpx (test-only).
- `.github/workflows/ci.yml` — runs the suite on push / pull request.
- Local result: **11 passed** (Python 3.12, pinned requirements).
- README stale lines fixed in the same round: S6 is no longer labelled
  a placeholder, the layout root is the repo root (not `stage2/`), and
  the test instructions are documented.

## Still open (unchanged from the list above)

- P1 full-data refit (needs a bigger machine; datasets are not on this
  VM and must be deleted by 31 Jan 2027 per NDA).
- P6 winner-vs-sqrt config decision (Emergency recall 0.133 vs 0.360
  for −0.002 macro-F1) — jury-value call, left to the upgrade round.
- `S1/predictions/OneSpirit_S1_predictions.csv` (3,771,493 rows) is
  verified on disk but not in this repo (too large for a normal git
  push); it travels with the hackathon submission, not GitHub.
- Final deck, technical note, 3-minute demo video (jury demo 4–5 Jan
  2027).
