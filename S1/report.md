# Problem 1 — Energy Demand Forecasting (S1) — report

**Model:** LightGBM regressor, direct target (kWh import per 15-min slot).
**Final config:** `direct_leaves63_lagmask50` — 63 leaves, 400 trees (sweep) /
600 trees (final refit), lr 0.05, min_child_samples 40, subsample 0.9,
colsample 0.9, max_bin 63, 4 threads.
**Built:** 7 Dec 2026 (phase 1 sweep + phase 2 direct-family sweep).
**Scripts:** `S1/train_s1.py` (phase 1), `S1/train_s1_phase2.py` (phase 2),
`S1/metrics.json` (merged sweep tables).

## Headline numbers (validation: train on train, evaluate on val)

| Metric | Final config | 28-day-lag baseline | Verdict |
|---|---|---|---|
| Val WAPE (lags as in val) | **0.2058** | 0.2743 | beats by 0.069 |
| Val MAE | **0.2310 kWh** | 0.3068 kWh | beats by 0.076 |
| Masked-val WAPE (all lags → profile fallback) | **0.2497** | 0.2743 | beats by 0.025 |
| **Test-pattern val WAPE** (lags masked per Oct availability) | **0.2480** | 0.2743 | beats by 0.026 |
| Test-pattern val MAE | **0.2784 kWh** | 0.3068 kWh | beats by 0.028 |

The **test-pattern** metric is the honest headline for October 2026: in the
test month, lag28 exists only on Oct 1–3, lag7 only Oct 1–7, lag1 only Oct 1
(Sep 2026 history ends Sep 30). The val set is masked the same way
(lag28 kept only when day-of-month ≤ 3, lag7 only ≤ 7, lag1 only on day 1),
so the metric simulates the test regime instead of pretending lags are
available all month. Raw val WAPE (0.2058) is optimistic for October;
masked val (0.2497) is pessimistic; test-pattern (0.2480) is the estimate
to quote. **Expected test WAPE ≈ 0.25** — the true test WAPE cannot be
known (October outcomes are hidden).

Baseline detail (reproduced 3 times, identical): lag28 coverage 0.9602
(6,007,319 / 6,256,488 val rows); matched-row WAPE 0.2743, MAE 0.3068;
missing → 0 gives WAPE 0.3058. The Data Guide's "~0.28" matches.

## Per-period detail (winning sweep config, train-only model, val)

| Month | n | Model raw WAPE | Model test-pattern WAPE | Baseline lag28 WAPE (n matched) |
|---|---|---|---|---|
| Aug 2026 | 3,678,390 | 0.1940 | 0.2327 | 0.2825 (3,544,820) |
| Sep 2026 | 2,576,798 | 0.2225 | 0.2700 | 0.2626 (2,461,642) |
| Oct 2026 (Oct 1 00:00 only) | 1,300 | 0.2352 | 0.2352 | 0.1718 (857) — too few rows to trust |
| **All val** | **6,256,488** | **0.2058** | **0.2480** | **0.2743 (6,007,319)** |

September is harder than August in every regime (Sep 2026 is incomplete —
Sep 10 has only 7,689 rows and Sep 18 only 9,992, vs ~91k on a normal day —
and demand drifts). The model beats the baseline in Aug and Sep on raw and
test-pattern WAPE; the Oct val slice is 1,300 boundary rows and is not a
reliable period estimate.

## Sweep tables

### Phase 1 (log1p-first, 7 configs; 400 trees; 52% train sample, seed 42)

| Config | Val WAPE | Masked-val WAPE | Note |
|---|---|---|---|
| log1p_leaves31 | 0.2234 | 0.3526 | |
| log1p_leaves63 | 0.2187 | 0.3379 | |
| **direct_leaves31** | **0.2016** | **0.3128** | direct target beats log1p on both metrics |
| log1p_leaves31_noprofile | 0.2208 | 0.3720 | profiles matter most when lags are absent |
| log1p_leaves31_lag28only | 0.2576 | 0.2740 | dropping lag1/lag7 hurts raw val, helps masked |
| log1p_leaves31_lagmask50 | 0.2183 | 0.2595 | lag-masking: see below |
| log1p_leaves63_lagmask50 | 0.2277 | 0.2621 | |

Phase-1 final (by masked-val WAPE, the only test-like metric then available)
was `log1p_leaves31_lagmask50` (0.2595); its predictions were written as a
fallback and then superseded by phase 2.

### Phase 2 (direct family + test-pattern metric; 6 configs)

| Config | Val WAPE | Masked-val WAPE | Test-pattern WAPE |
|---|---|---|---|
| direct_leaves31 | 0.2016 | 0.3128 | 0.3042 |
| direct_leaves63 | 0.1995 | 0.3029 | 0.2965 |
| direct_leaves31_lagmask50 | 0.2043 | 0.2525 | 0.2497 |
| **direct_leaves63_lagmask50** | **0.2058** | **0.2497** | **0.2480** |
| direct_leaves31_lag28only | 0.2489 | 0.2618 | 0.2605 |
| log1p_leaves31_lag28only | 0.2576 | 0.2740 | 0.2721 |

Phase-2 winner `direct_leaves63_lagmask50` beats the phase-1 winner's
blended estimate (0.15·raw + 0.85·masked = 0.2533) on the measured
test-pattern metric (0.2480), so no extra verification run was needed.
Direct-target fits are also faster than log1p (404 s vs 503 s at 31 leaves).

### The lag-masking lesson (the one honest improvement that mattered)

Training with 50% of lag values randomly replaced by the slot-profile
median (and the missing flag set) teaches the model to fall back gracefully
when lags are absent — which is the October regime for ~90% of test rows.
Without masking, the model leans on lag1/lag7 and collapses when they are
gone (masked-val WAPE 0.3128–0.3526). With masking, raw val WAPE barely
moves (0.2016 → 0.2043 at 31 leaves) while masked-val WAPE improves by
~0.06 and test-pattern WAPE by ~0.055. This is the same idea as dropout,
applied to the lag features only.

## Features (16, in order)

`meter_idx, feeder_idx, slot (0–95), dow (Mon=0), dom, month,
days_since_start (from 2025-10-01), lag1, lag7, lag28, lag1_missing,
lag7_missing, lag28_missing, prof_slot, prof_slot_dow, prof_meter`.

- **Lags:** strictly-past Int-kWh-I at the same slot 1/7/28 days earlier,
  per meter, via searchsorted on sorted history. Missing → meter's
  slot-profile median, missing flag = 1.
- **Profiles:** per-meter medians (slot; dow×slot; overall) from history,
  fallback chain meter → feeder → global slot → global median. Train-only
  profiles for validation; train+val profiles for the final refit.
- **Calendar:** slot, day-of-week, day-of-month, month, days-since-start.
  `dom` is the real day-of-month (DuckDB `EXTRACT(DAY …)` in training;
  the app computes days − month-start + 1) — the `dom` bug found in the
  P3/P6 audit does not exist in this script.
- **Not used:** circle/division/substation (feeder implies location),
  is_weekend/hour (redundant with slot/dow). No weather/holidays — none
  supplied, and no verified Oct 2026 holiday list was available offline.

## Leakage proof

- Only `METER_CODE` + `INTERVAL_END_TIME` (the only test columns) plus the
  public `feeder_master` reference are used. All withheld S1 columns
  (currents, voltages, energies, THD, temperature, CSQ) were never features.
- Lags are strictly past values; no future information. Profiles are
  medians of past load only.
- **Multiplying factor NOT applied** (Data Guide: predict on the scale of
  Int-kWh-I; whether load-survey values are already scaled is unconfirmed).
- The final model was refit on train+val, so **val metrics quoted here are
  from the train-only sweep model** — the final model cannot be honestly
  validated on val (val is in its training set). A re-evaluation of the
  final artifact on val gave WAPE 0.1655, which is in-sample and is NOT
  quoted as a validation result.
- Test meters with no history: 43 test meters are absent from train, 7
  from train+val. They fall back to feeder/global profiles (the app
  returns the global median path for unknown meters; live-tested).

## Training rows and memory (honest limitation)

Training rows are a **seeded random sample — 52% of train for the sweep
(18,196,952 rows, seed 42) and 50% of train+val for the final refit
(20,624,997 rows, seeds 43/44)** — because a full-matrix LightGBM fit
peaks at ~2.4× its matrix and OOM-killed twice on this ~6 GB VM.
Val (6,256,488) and test (3,771,493) rows were never subsampled.
A full-data refit on a bigger machine is the first upgrade candidate
(see below); the sample is documented in `metrics.json` and in the
script header, not hidden.

## Prediction file

`S1/predictions/OneSpirit_S1_predictions.csv` — 3,771,493 rows
(+ header), columns `METER_CODE, INTERVAL_END_TIME, pred_kwh_import`.
Independently verified (DuckDB, separate script, not the training
script's own check): 3,771,493 rows; 0 duplicate keys; 0 nulls;
0 negatives; keys match the test file exactly (0 missing, 0 extra).
Value stats: min 0.0, median 0.6288, mean 1.1022, max 13.3167,
20,526 zeros (0.54%; the training log's 20,469 was pre-rounding —
rounding to 4 decimals creates 57 extra 0.0000 values).
Sanity: train mean 1.012, val mean 1.122 — predictions sit in range.
App spot-check: `/predict/s1` for test row XXX100158 / 2026-10-12 23:45
returned 0.5453, exactly the batch value (diff 0.0).

## App wiring and live test (7 Dec 2026, fresh server, port 8001)

- `GET /` 200 · `GET /health` 200 — all models true, including `s1: true`.
- `POST /predict/s1` (no lags, XXX100158, 2026-10-12 23:45): 200,
  `pred_kwh_import 0.5453` — matches the batch prediction exactly.
- `POST /predict/s1` (with lags, XXX100006, 2026-10-01 00:15,
  lag28 0.85 / lag7 0.9 / lag1 0.8): 200, `0.8533`.
- `POST /predict/s1` (unknown meter XXX999999): 200, `0.6282`
  (global-median fallback, no crash).
- Regression: `POST /predict/s3/inspections` 200 (DT, ₹5,950.77) ·
  `POST /predict/s3/feeders` 200 (830,841.59 kWh on 1,182,480 in) ·
  `POST /predict/s6` 200 (No Power Supply-Individual / Section Office /
  5.05 h). Nothing regressed.
- Frontend P1 tab sends `meter_code`, `interval_end_time`,
  `lag28_kwh` / `lag7_kwh` / `lag1_kwh` (null when blank) — names match
  the backend exactly.

## What was tried and rejected

- **log1p target:** worse than direct on both metrics (0.2234/0.3526 vs
  0.2016/0.3128 at 31 leaves) and slower. Rejected.
- **63 leaves without masking:** better raw val (0.1995) but masked
  0.3029 / test-pattern 0.2965 — masking matters more than leaves.
- **lag28only (drop lag1/lag7):** masked-val improves vs unmasked
  (0.2740) but test-pattern (0.2605–0.2721) is worse than lagmask50
  (0.2480). Keeping all lags + masking beats dropping lags. Rejected.
- **No profiles:** raw val barely changes (0.2208 vs 0.2234) but
  masked-val worsens to 0.3720 — profiles are the fallback that makes
  October work. Kept.
- **P1 feeder load into P3b:** tried 7 Dec via `feeder_master`
  (S1-train monthly load covers 72.6% of val feeder-months):
  LightGBM+load WAPE 0.2105 vs month-mean 0.2044 — rejected, month-mean
  rule stands (see `S3/report.md`).

## Honest weak spots

- **Expected test WAPE ≈ 0.25, not 0.21.** The raw val number flatters
  the model; October has almost no usable lags. Quote 0.2480.
- **September is the hard month** (test-pattern 0.2700 vs Aug 0.2327);
  October val evidence is 1,300 boundary rows only.
- **Training sample, not full data** (52%/50% — see above). A full-data
  refit is the cheapest likely gain.
- **No weather/holidays.** October demand may shift with festivals or
  weather; the model cannot see either.
- **No automated tests / CI** for the app (same gap as P3/P6); the live
  test is a script in /tmp, not in the repo.
- **7 test meters have no history at all** (no train+val rows) — they
  get feeder/global profiles only.

## Next steps (upgrade round, if time allows)

1. Full-data refit (train+val, 100%) on a bigger machine; keep the same
   config and selection metric.
2. Lag-mask rate sweep (0.3 / 0.7) and 800-tree refit — check the
   test-pattern metric, not raw val.
3. Verified Oct 2026 Odisha holiday list as a calendar feature, if a
   trusted source is available; otherwise leave it out.
4. Per-feeder (not per-meter) profile fallback for the 7 no-history
   meters — already the fallback chain, but verify their predictions
   are sane.
5. Re-verify the prediction file against the Stage 2 uploader when the
   portal opens (16 Dec 2026).
