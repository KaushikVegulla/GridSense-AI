<div align="center">

# ⚡ GridSense-AI

### One grid. Three predictions. Zero invented numbers.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-02569B?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-83%20passing-success?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

**Team One Spirit's entry for the Odisha Energy Innovation Hackathon 2027** —
AI for power distribution, built on masked TPCODL data:
15-minute feeder demand forecasting, AT&C loss & theft detection,
and consumer grievance intelligence.

[🚀 Live Demo](https://gridsense-ai-gnme.onrender.com) •
[🎯 The Three Problems](#-the-three-problems) •
[📸 Screenshots](#-screenshots) •
[📊 Results](#-results) •
[🛠️ Run It Locally](#️-run-it-locally) •
[🧪 Tests](#-tests)

</div>

---

## 🌐 Live Demo

**[gridsense-ai-gnme.onrender.com](https://gridsense-ai-gnme.onrender.com)** — the working
prototype, deployed from this repo (`main`). All three models are live
behind a dark energy dashboard (React, vendored locally — no CDN, so the
demo never depends on venue Wi-Fi): result cards, a 96-slot day-curve
chart for P1, a 12-month seasonal chart for P3b, and a schematic of the
theft signal by circle. The verified sample values are pre-filled in
every form — or press **Run Full Prediction** to run all three problems
at once and export the results as CSV or PDF. Fully responsive: the same
page works on phone and desktop.
*(Free-tier hosting: the first load after idle can take ~50 seconds.)*

Health check: [`/health`](https://gridsense-ai-gnme.onrender.com/health)
returns every model flag `true`.

---

## 📚 Documentation

Project documentation for the 4–5 Jan 2027 final demo, in `docs/`:

- **[Technical note](docs/technical-note.md)** — problem, solution,
  innovation, ablation studies (including why the month-mean rule beat
  LightGBM), impact, and honest limits, mapped to the evaluation criteria.
- **[Project report (PDF)](docs/project-report.pdf)** — 3-page summary with
  charts; every number generated from `metrics.json` by
  `scripts/make_report.py`, never typed by hand.
- **[3-minute demo script](docs/demo-video-script.md)** — timed segments,
  exact on-screen actions with the verified sample values, full
  voiceover text, and a recording checklist.

---

## 🎯 The Three Problems

| # | Problem | What GridSense predicts | Headline result (validation) |
|---|---------|------------------------|------------------------------|
| **P1** | Demand forecasting | Next 15-minute load (kWh) for an 11 kV feeder meter | WAPE **0.2480** vs 0.2743 baseline |
| **P3** | AT&C loss & theft | Inspection irregularity type + assessed bill amount; feeder billed energy | Macro-F1 **0.415** vs 0.239 baseline |
| **P6** | Grievance intelligence | Complaint type, resolving office, and resolution time | Macro-F1 **0.409** vs 0.297 baseline |

Every figure above is computed from the masked data — see
[Results](#-results) for the full tables, including the classes the
models are honestly weak on.

---

## 📸 Screenshots

All screenshots are from the live app, using the same sample inputs
verified against the batch prediction files (see `AUDIT.md`).

### Problem 3 — AT&C Loss: inspection outcome + feeder billed energy

<img src="docs/screenshots/problem3-atc-loss.png" alt="Problem 3 tab: inspection prediction and feeder billed-energy prediction with results" width="900">

Two tools in one tab. **Top (P3a):** an inspection in Circle I BBSR on
2025-10-15 is classified **DT** with an assessed bill of **₹18,078** —
the model first predicts the irregularity type, then a second model
chained on that prediction estimates the amount. **Bottom (P3b):** a
feeder that took in 1,000,000 kWh in October 2025 is predicted to bill
**706,751.05 kWh** — a month-mean billed/input ratio learned from the
data, which beat both LightGBM variants tried for this target. The chart
below the cards holds the input constant across 12 months, exposing the
learned seasonal pattern: the billed share peaks in late autumn and dips
in April — the AT&C loss signal a DISCOM can plan inspections around.

### Problem 6 — Grievances: type, office, and resolution time in one call

<img src="docs/screenshots/problem6-grievances.png" alt="Problem 6 tab: complaint type, resolving office and resolution hours prediction" width="900">

A Call Centre complaint (URBAN, domestic category) is routed end-to-end:
predicted type **No Power Supply-Individual**, resolving office
**Section Office**, expected resolution **46.25 hours**. The office is
not a second guess — in the data it is a deterministic function of the
complaint type, so the app maps type → office (validation macro-F1
0.735) instead of training a weaker direct classifier.

### Problem 1 — Demand Forecast: one meter, one 15-minute slot

<img src="docs/screenshots/problem1-demand-forecast.png" alt="Problem 1 tab: 15-minute demand forecast for meter XXX100158" width="900">

Meter **XXX100158**, interval ending **2026-10-12 23:45** → **0.5453
kWh**. This exact value appears in the independently verified batch
prediction file (3,771,493 test rows), so the app and the file agree to
the last decimal. Leave the lag fields blank — as here — and the model
falls back to the meter's typical load for that time slot, which is
what makes October forecasts possible when recent history is missing.
The chart shows the full day — all 96 intervals from one batched call —
with the predicted interval highlighted on the curve.

---

## 📊 Results

Validation protocol for all three: train on the train split, evaluate
on the validation split, compare against a stated baseline. Full
detail in `S1/report.md`, `S3/report.md`, `S6/report.md` and the
`metrics.json` beside each model.

### P1 — Demand forecast (`direct_leaves63_lagmask50`)

| Metric | GridSense | 28-day-lag baseline |
|--------|-----------|---------------------|
| Test-pattern val WAPE | **0.2480** | 0.2743 |
| Raw val WAPE | 0.2058 | — |
| MAE | **0.2784 kWh** | 0.3068 kWh |

The test-pattern metric masks lag features the way October test data
actually arrives (lag-28 exists only Oct 1–3, lag-7 only Oct 1–7,
lag-1 only Oct 1). Training with 50% lag-masking is what makes this
work: without it, masked WAPE degrades to 0.3128. Prediction file
independently verified: 3,771,493 rows, keys match test exactly,
no duplicates, nulls, or negatives.

### P3 — AT&C loss & theft

| Model | GridSense | Baseline |
|-------|-----------|----------|
| P3a irregularity classifier (macro-F1) | **0.415** | 0.239 |
| P3a assessed amount (WAPE) | **0.658** | 0.727 (median) |
| P3b feeder billed energy (WAPE) | **0.207** | 0.215 |

Per-class F1 (P3a): DT 0.869, DAE 0.564, UUE 0.536, FSMTR 0.105,
NOIRR 0.0 — stated plainly: the two rarest classes have only 34 train
rows combined, and no test-available feature separates them yet.
Prediction files: 10,133 inspection rows + 1,514 feeder rows,
keys match test exactly.

### P6 — Grievance intelligence

| Model | GridSense | Baseline |
|-------|-----------|----------|
| Complaint type (macro-F1) | **0.409** | 0.297 |
| Resolving office via type→office map (macro-F1) | **0.735** | 0.655 |
| Resolution time (MAE) | **109.6 h** | 123.7 h (per-type median) |

Emergency complaints: recall 0.133 where the baseline catches none —
still the weakest class, and an alternate configuration that trades
0.002 macro-F1 for 0.360 Emergency recall is documented in `AUDIT.md`
as the first upgrade-round decision. Prediction file: 122,466 rows,
keys match test exactly.

---

## 🧠 How It Works

```
masked TPCODL data (kept OUTSIDE this repo, always)
        │
        ▼
S1/ S3/ S6 training scripts ── leakage-safe features only:
        │                      nothing recorded at/after the outcome
        ▼                      is ever a feature
model artifacts (.pkl) + metrics.json + report.md
        │
        ▼
FastAPI app ── app/features.py rebuilds each training feature row
        │      exactly, so train and serve can never drift apart
        ▼
energy dashboard: three tabs, result cards, live charts
```

Three design decisions worth knowing:

- **Lag-masking (P1).** October test rows arrive with most lag history
  missing, so the forecaster is *trained* with half its lag values
  randomly replaced by slot-profile medians — it learns to forecast
  with or without history.
- **Chained amount model (P3a).** The bill-amount regressor consumes
  the classifier's *predicted* class, never the true one — the same
  information available at serving time. Classes that are always ₹0
  in train (FSMTR, NOIRR) are post-processed to exactly ₹0.
- **Mapping beats a model (P6).** Resolving office is a deterministic
  function of complaint type in the data (oracle macro-F1 1.0000), so
  a learned type→office mapping outperforms a direct office
  classifier. The simpler, truer structure wins.

---

## 🗂️ Project Layout

```
.
├── README.md            — this file
├── AUDIT.md             — full self-audit: findings, fixes, live verification
├── requirements.txt     — pinned runtime versions (models are version-sensitive)
├── requirements-dev.txt — pytest + httpx (tests only)
├── run.sh               — starts the app on http://127.0.0.1:8000
├── common/              — shared helpers
│   ├── data.py          — DuckDB readers for the masked parquet splits
│   ├── metrics.py       — official metrics: WAPE, MAE, macro-F1, loss-% MAE
│   └── predict.py       — prediction-file validation against test keys
├── app/                 — the prototype web app
│   ├── main.py          — one endpoint per problem; honest 503 if untrained
│   ├── features.py      — feature builders mirroring the training scripts
│   └── static/           — React dashboard (index.html + vendored React/Chart.js)
├── S1/                  — Problem 1: training scripts, model, metrics, report
├── S3/                  — Problem 3: training script, models, predictions, report
├── S6/                  — Problem 6: training script, models, predictions, report
├── tests/               — pytest suite (endpoints + metric helpers)
├── scripts/              — report generator (reads metrics.json)
└── docs/                 — technical note, project report PDF, demo script,
                            screenshots/ (from the live app)
```

---

## 🛠️ Run It Locally

**Requirements:** Python 3.12. Versions are pinned in
`requirements.txt` on purpose — pickled LightGBM / scikit-learn
models may not load under other versions.

```bash
git clone https://github.com/KaushikVegulla/GridSense-AI.git
cd GridSense-AI
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash run.sh
```

Open http://127.0.0.1:8000, or check health:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","models":{"s3_inspections":true,"s3_amount":true,
#  "s3_feeders":true,"s6":true,"s6_office":true,"s6_office_clf":false,
#  "s6_res":true,"s1":true}}
```

`s6_office_clf: false` is expected — office comes from the
type→office mapping, not a direct classifier. An endpoint whose
model is missing answers `503 {"status": "not_trained", ...}` —
never a made-up prediction.

---

## 🧪 Tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -q     # 14 passed
```

The endpoint tests encode the verified live values as regression
anchors — the P1 batch-file value (0.5453), the P3b month-mean
ratios, the P6 office-equals-mapping invariant, and the day-of-month
regression from the audit. CI runs the same suite on every push and
pull request (`.github/workflows/ci.yml`).

---

## 🔒 Honesty Rules (non-negotiable)

- **No invented numbers.** Every figure in this README, the reports,
  or the app is computed from the masked data or labelled
  "to be computed".
- **No fake predictions.** An untrained endpoint answers HTTP 503 —
  never a plausible-looking guess.
- **No leakage.** A model may only use features that also exist in
  the test split. Anything recorded at or after the outcome
  (inspection results, assessment amounts, billed energy, complaint
  type/office) is withheld in test and is never a feature.
- **No data in this repo.** `.gitignore` excludes `datasets/`,
  `*.parquet`, and raw CSVs. Prediction files are the only CSV
  outputs, and they contain predictions + keys, never raw data.
  The masked datasets are deleted by **31 Jan 2027** (NDA terms).

---

## 🚧 Known Limits & Upgrade Path

- **P1** trains on a seeded 50% sample (a full-matrix fit runs out of
  memory on a small VM) — a full-data refit on a bigger machine is
  the first upgrade candidate, followed by a lag-mask-rate sweep and
  weather/holiday features (none were supplied).
- **P3a** cannot yet separate FSMTR / NOIRR (34 train rows combined).
  Next: beat the P3b month-mean rule by a real margin, not just match
  it.
- **P6** Emergency recall (0.133) vs macro-F1 is an open trade-off —
  the alternate configuration is documented in `AUDIT.md`.
- **P1's prediction file** (3,771,493 rows) is verified on disk but
  travels with the hackathon submission rather than this repo — it is
  too large for a normal git push.

---

<div align="center">

**GridSense-AI** · Team **One Spirit** (solo — Kaushik) ·
Odisha Energy Innovation Hackathon 2027 · MIT License

</div>
