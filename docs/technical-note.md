# GridSense-AI — Technical Note

**Team One Spirit (solo) · Odisha Energy Innovation Hackathon 2027**
**Live demo:** https://gridsense-ai-gnme.onrender.com

GridSense-AI attacks three linked distribution problems with one
discipline: predict only from information available at decision time,
measure against a stated baseline, and state weak results plainly.
It forecasts 15-minute feeder demand (Problem 1), detects inspection
irregularities and estimates assessed amounts and feeder billed
energy (Problem 3), and routes grievances to a type, office and
expected resolution time (Problem 6). All models are trained on the
masked TPCODL data, validated on a held-out split, served by one
FastAPI application, and reproduced in validated prediction files.
The rule throughout: zero invented numbers.

## 1. Problem understanding *(criterion: 10 marks)*

A DISCOM loses money and consumer trust in three places at once.
First, not all energy entering a feeder is billed or collected:
Aggregate Technical and Commercial (AT&C) loss combines technical
dissipation with theft, metering failures and non-collection. The
Odisha Electricity Regulatory Commission recorded TPCODL's overall
AT&C loss at 17.70% for FY 2025–26 against an approved 18% ([OERC
performance review](https://www.orierc.org/CuteSoft_Client/writereaddata/upload/PerfomanceTPCODLuptoMar2026.pdf)) —
roughly one unit in six still does not become collected revenue, so
better inspection targeting and billed-energy estimates have direct
operational value.

Second, feeder demand varies at a 15-minute grain, and a forecast
depending on yesterday's load fails when recent history is missing —
exactly the October 2026 test regime, where 28-day lags exist only
for 1–3 October, 7-day lags only for 1–7 October, and 1-day lags
only for 1 October. Third, grievances arrive as intake records
before anyone knows the true type or resolving office; misrouting
wastes field time, while a realistic resolution estimate supports
prioritisation and honest consumer expectations.

The masked data shows why localised prediction matters. Circle II
BBSR inspections were 34.8% DAE (3,142 of 9,035) against 6.7% in
Circle I (652 of 9,664): irregularity mix is strongly geographic.
Resolution time has a train median of 25.0 hours but a mean of 239.1
hours, so a slow tail dominates the average. September 2026 was
harder to forecast than August (test-pattern WAPE 0.2700 versus
0.2327): demand patterns drift. GridSense is designed around these
observed structures, not generic model choices.

## 2. Proposed solution *(criterion: 15 marks)*

### Problem 1 — 15-minute demand forecast

A LightGBM regressor (`direct_leaves63_lagmask50`: 63 leaves, direct
kWh target) predicts import energy for one meter and 15-minute slot
from 16 features: meter/feeder identity, calendar fields, strictly
past same-slot loads 1, 7 and 28 days earlier with missingness flags,
and per-meter load-profile medians with a meter → feeder → global
fallback chain. Only `METER_CODE`, `INTERVAL_END_TIME` and the
public feeder-master reference come from the test side; withheld
electrical columns were never features, no future value is used, and
the multiplying factor was not applied, per the Data Guide.

### Problem 3 — AT&C loss and theft

Three outputs share one leakage rule: only test-file columns may be
features. The irregularity classifier (LightGBM multiclass,
square-root-balanced weights, 31 leaves) uses circle, division,
sub-division, section and date fields; consumer identity is only a
key, because test consumers are unseen salted hashes. A LightGBM
regressor on log₁ₚ(amount) estimates the assessed bill from the same
features plus the classifier's *predicted* class. Feeder billed
energy uses a closed-form month-mean billed/input ratio. Withheld
fields — true irregularity, assessment amounts, load found, supply
status, categories, purpose, consumer type, billed/collected
amounts — were never used.

### Problem 6 — Grievance intelligence

A LightGBM classifier (no class weights, 31 leaves) predicts
complaint type from intake fields only: source, location hierarchy,
rural/urban segment, tariff category and date/time fields. Resolving
office comes from a learned type-to-office mapping applied to the
predicted type; a LightGBM regressor on log₁ₚ(hours), using intake
fields plus predicted type, estimates resolution time. True type,
sub-type, status, completion timestamps and office were never
features; complaint identity is only a key.

### Serving

One FastAPI service exposes one endpoint per problem plus `/health`.
Feature builders in `app/features.py` rebuild each training row
exactly, so training and serving cannot drift apart; a missing
artifact returns an honest HTTP 503 `not_trained`, never a fabricated
prediction. The same artifacts generate the batch files, and the two
paths agree: meter XXX100158 at 2026-10-12 23:45 returns 0.5453 kWh
from the API, exactly its batch value.

## 3. Innovation and feasibility *(criterion: 20 marks)*

The innovation is not a novel algorithm; it is three engineering
decisions that fit the actual deployment regime, each defended by an
ablation in Section 4.

**Training for missing history (Problem 1).** A conventional
forecaster leans on yesterday's same-slot load and collapses in
October, when that input is mostly absent. GridSense trains with 50%
of lag values randomly replaced by the slot-profile median, missing
flag set — dropout applied only to lag features — so the model learns
both regimes. Selection used a *test-pattern* validation metric
masking lags as October availability dictates, not the flattering
raw score.

**Chaining on predictions, never on truth (Problems 3 and 6).** The
amount and resolution regressors need the case class, but truth is
withheld at serving time; training on true labels would leak. Both
consume the upstream classifier's predicted class — in validation,
refit and app — so measured error is the error users will see.
FSMTR and NOIRR bills are always exactly ₹0 in training (21 and 13
rows), so those predictions are set to ₹0 rather than letting the
regressor invent a small bill.

**Letting structure beat a model (Problems 3b and 6).** Office is a
deterministic function of complaint type in train and validation
(oracle macro-F1 1.000), so type → office mapping is the correct
structure; a direct classifier only re-learns it noisily. Feeder
billed/input ratio is nearly flat in input size and the split is by
feeder, leaving calendar month as the only real signal. The
closed-form month-mean rule is therefore the model the data
supports — and trivially auditable.

Feasibility is demonstrated: one Python service on free-tier hosting
answers all endpoints live, training is documented DuckDB + LightGBM
scripts, and nothing requires data beyond what was supplied.

## 4. Ablation studies: what was tried and rejected

Every rejected idea was measured on the same validation split; the
chosen designs won against plausible alternatives, not by default.

| Experiment | Result | Decision |
|---|---|---|
| P1 without lag-masking (`direct_leaves31`) | Masked-val WAPE 0.3128; test-pattern 0.3042 | Rejected |
| P1 with 50% lag-masking (winner, 63 leaves) | Masked-val WAPE 0.2497; test-pattern **0.2480** | **Kept** |
| P1 log₁ₚ target (31 leaves) | Val WAPE 0.2234, masked 0.3526 vs direct 0.2016 / 0.3128 | Rejected |
| P1 without load profiles | Masked-val WAPE worsens to 0.3720 | Profiles kept |
| P1 lag-28 only, dropping lag-1/lag-7 | Test-pattern 0.2605 vs 0.2480 with all lags + masking | Rejected |
| P3b flat baseline (input × 0.681) | WAPE 0.2154 | Baseline |
| P3b LightGBM ratio model | WAPE 0.2175 | Rejected |
| P3b LightGBM direct log-billed model | WAPE 0.2146 | Rejected |
| P3b month-mean ratio rule | WAPE **0.2066** | **Kept** |
| P3b + Problem 1 feeder load feature | WAPE 0.2105 vs month-mean 0.2044 on the same covered rows (72.6% coverage) | Rejected |
| P3a target-encoded section/division rates | Macro-F1 0.4144 vs 0.4149 without | Rejected |
| P6 target-encoded section/source/division rates | Macro-F1 0.3805 vs 0.4094 without | Rejected |
| P6 direct office classifier (best) | Macro-F1 0.6876 vs mapping **0.7353** | Mapping kept |
| P6 square-root-balanced config | Macro-F1 0.4077, Emergency recall 0.360 | Trade-off, see below |
| P6 chosen no-weights config | Macro-F1 **0.4094**, Emergency recall 0.1333 | **Kept** |

Two lessons stand out. Target encoding hurt both classifiers that
tried it: section-level training rates generalise worse than the
trees' own splits. And Problem 6 class weighting is a genuine open
decision — square-root balancing sacrifices about 0.002 macro-F1 to
raise Emergency recall from 0.1333 to 0.360. Selection was fixed in
advance as maximum macro-F1, so the no-weights model was submitted;
switching later is a one-line change with a measured cost.

## 5. Results summary

Validation protocol throughout: train on the train split, evaluate on
the validation split, compare with a stated baseline. Final artifacts
were refit on train + validation, so quoted validation metrics come
from train-only models and are not in-sample.

| Problem | Headline metric | GridSense | Baseline |
|---|---|---:|---:|
| P1 demand forecast | Test-pattern WAPE | **0.2480** | 0.2743 (28-day lag) |
| P1 demand forecast | Test-pattern MAE | **0.2784 kWh** | 0.3068 kWh |
| P3a irregularity type | Macro-F1 | **0.4149** | 0.239 |
| P3a assessed amount | WAPE / MAE | **0.6578 / ₹18,239** | 0.7267 / ₹20,150 (median) |
| P3b feeder billed energy | WAPE / loss-% MAE | **0.2066 / 13.54 pts** | 0.2154 / 14.11 pts |
| P6 complaint type | Macro-F1 | **0.4094** | 0.297 |
| P6 resolving office | Macro-F1 | **0.7353** | 0.655 |
| P6 resolution time | MAE | **109.6 h** | 123.7 h (per-type median) |

Per-class detail is reported, not averaged away. Problem 3a reaches
F1 0.8692 (DT), 0.5638 (DAE) and 0.5362 (UUE), but only 0.1053
(FSMTR) and 0.0 (NOIRR). Problem 6 reaches 0.9044 on Meter
Management and 0.786 on No Power Supply–Individual, but only 0.0482
on Supply Issues (recall 0.0262) and 0.1993 on Emergency. These weak
classes are discussed in Section 7.

## 6. Potential impact *(criteria: 20 + 15 marks)*

**Inspection targeting (P3a).** Ranking planned inspections by
predicted type and expected amount lets a circle prioritise visits
most likely to confirm theft or metering irregularity, and schedule
DAE-heavy areas differently from low-yield ones — using only
pre-visit information.

**Billed-energy estimation (P3b).** The month-mean ratio gives an
immediate, explainable billed-energy and loss-percentage expectation
per feeder-month, against which actuals can be flagged. Being
closed-form, any estimate can be audited by hand — important for a
number that may feed regulatory reporting.

**Demand forecasting (P1).** A 15-minute forecast that stays accurate
without recent history supports load management, feeder balancing
and overload warning; the profile fallback also covers meters with
little or no history.

**Grievance routing and triage (P6).** Type and office prediction at
intake removes manual classification and routes complaints correctly
first time; resolution estimates support honest consumer
expectations and escalation of predicted slow cases. Emergency
recall of 0.1333, against a baseline of zero, is a new
safety-relevant signal with a measured way to raise it.

No rupee savings are claimed — the masked data cannot support a
credible monetary estimate. The defensible claim is narrower: each
prediction beats its baseline on held-out data, is available when
the decision is made, and runs in a system anyone can test.

## 7. Honest limits and roadmap

- **Problem 1 training sample.** Sweep models used a seeded 52% of
  train (18,196,952 rows), the final model 50% of train + validation
  (20,624,997 rows); a full-matrix fit ran out of memory on the
  available ~6 GB machine. Validation (6,256,488) and test
  (3,771,493) rows were never subsampled. Full-data refit is the
  first upgrade, then a lag-mask-rate sweep.
- **Expected October performance is WAPE ≈ 0.25, not 0.21.** The raw
  validation figure (0.2058) assumes lags that October mostly lacks;
  the test-pattern figure (0.2480) is the honest headline. September
  was the hardest month, October validation evidence is only 1,300
  boundary rows, and no weather or holiday features were supplied.
- **Rare classes remain hard.** FSMTR and NOIRR have 34 training rows
  combined; NOIRR is not caught at all. Supply Issues recall is
  0.0262 and Emergency recall 0.1333 in the submitted configuration.
  These may be intrinsically hard from intake/location fields alone;
  the measured Emergency-recall trade-off is documented rather than
  hidden.
- **Amount and resolution estimates are triage-grade, not exact.**
  Assessed-amount WAPE is 0.6578 and resolution MAE is 109.6 hours
  against a 25.0-hour median, because within-class variance and the
  slow-complaint tail dominate. Both still beat their baselines.
- **Hosting is free-tier.** The demo sleeps when idle and can take
  about 50 seconds to wake. Production deployment would need an
  always-on instance and integration with the utility's systems,
  which are outside hackathon scope.

## 8. Reproducibility

The repository is the evidence. Runtime versions are pinned because
pickled artifacts are version-sensitive. Thirteen automated tests
encode verified live values as regression anchors — the Problem 1
batch value 0.5453, Problem 3b ratios, the office-equals-mapping
invariant — and CI runs them on every push and pull request.
`AUDIT.md` records a full self-audit (thirteen findings, including a
day-of-month bug and a NaT overflow), their fixes, live
re-verification, and a fresh-clone check reproducing every endpoint
value exactly.

Prediction files were validated for exact key agreement with the
test files, no duplicate keys, no nulls and valid label/value
ranges: Problem 1, 3,771,493 rows; Problem 3, 10,133 inspection rows
(7 duplicate test keys collapsed, as the Data Guide specifies) and
1,514 feeder rows; Problem 6, 122,466 rows with every office equal
to the deterministic mapping of its predicted type. The masked
datasets are not in the repository and are deleted by 31 January
2027 under the NDA terms.

GridSense-AI does not claim to have solved distribution losses,
forecasting or grievances. It claims something checkable: three
leakage-clean models beating stated baselines on held-out data,
design choices defended by ablations, weak spots named openly, and
a live system anyone can interrogate — the standard a utility
should demand before trusting a prediction with operations.
