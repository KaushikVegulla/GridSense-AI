#!/usr/bin/env python3
"""Stage 2 — Problem 1 (Energy Demand Forecasting). Team One Spirit (solo, Kaushik).

Target: pred_kwh_import = Int-kWh-I for each 15-min interval, on the scale of
Int-kWh-I (Data Guide: do NOT apply the multiplying factor).

LEAKAGE RULE (enforced throughout): the test file keeps ONLY METER_CODE and
INTERVAL_END_TIME. All other S1 columns (currents, voltages, energies, THD,
temperature, CSQ) are WITHHELD and are never features. Features are therefore:
  * calendar features from the timestamp (slot, dow, dom, month, days-since-start)
    — present in test;
  * meter / feeder identity from METER_CODE + feeder_master (static reference) —
    present in test (feeder groups the 7 test meters with no history at all);
  * LAG features: Int-kWh-I at the same meter 1 / 7 / 28 days earlier. A lag is
    strictly PAST data (never the row itself, never the future): for val rows the
    history is train + earlier val rows; for test rows it is train + val. This is
    the Data Guide's own baseline construction (same-slot-28-days-earlier) and is
    what a real forecaster would have at prediction time. It is NOT leakage:
    no withheld column is ever used, and no future value is ever used.
  * PROFILE features: per-meter median load for the slot (and dow x slot), and
    per-meter median, computed from TRAIN only for validation and from train+val
    for the final model. Missing lags fall back to the slot profile, so every
    row has complete features.
Test-period reality: Oct 2026 lags mostly do NOT exist (28d lag of late-Oct rows
is early-Oct test data, which has no targets; 28d lag of Oct 8/16 falls on the
Sep 10/18 gap days). So the honest test estimate is the MASKED val metric below
(lags replaced by the profile fallback), not the raw val metric.

Validation: train on train (Oct 2025–Jul 2026), evaluate on val (Aug–Sep 2026).
Final test predictions come from a model refit on train+val with the chosen
hyperparameters and lag-masking choice. Model: LightGBM regression on log1p(y).

MEMORY (hard lesson from two OOM kills): this VM's usable RAM is ~6 GB and two
runs died silently — once in DuckDB MEDIAN aggregations, once loading full
35M-row frames. So: features are built once in DuckDB into scratch parquet
(stage2/S1/.scratch/, gitignored); profiles are medians in numpy from the
loaded history; every split is assembled in 4M-row chunks into preallocated
float32 matrices (never a full 35M-row dict + a full matrix at once); old
boosters are freed after evaluation; LightGBM uses max_bin=63. Measured: a
LightGBM fit peaks at ~2.4x its training matrix, so TRAINING rows are a
seeded random sample (52% of train for the sweep, 50% of train+val for the
final refit — ~18M / ~21M rows, statistically ample for 16 features).
Validation and test rows are NEVER subsampled.
"""
import os, sys, json, csv, time, pickle, gc
from datetime import datetime, timezone
import numpy as np

BASE = os.path.expanduser("~/workspace/goals/odisha-energy-innovation-hackathon-2027-registration/files")
DATA = os.path.join(BASE, "datasets/S1/statement_1")
OUT = os.path.join(BASE, "stage2/S1")
SCRATCH = os.path.join(OUT, ".scratch")
os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
os.makedirs(os.path.join(OUT, "predictions"), exist_ok=True)
os.makedirs(SCRATCH, exist_ok=True)
sys.path.insert(0, os.path.join(BASE, "stage2"))

import duckdb
import lightgbm as lgb
from common.metrics import wape, mae

def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

REF_DATE = "2025-10-01"
# 16 features. Cats: meter, feeder. Calendar: slot, dow, dom, month, days.
# Lags + missing flags. Profiles.
FEAT_ORDER = ["meter_idx", "feeder_idx", "slot", "dow", "dom", "month", "days_since_start",
              "lag1", "lag7", "lag28", "lag1_missing", "lag7_missing", "lag28_missing",
              "prof_slot", "prof_slot_dow", "prof_meter"]
CAT_IDX = [0, 1]
N_FEAT = len(FEAT_ORDER)
TRAIN_GLOB = f"{DATA}/train/feeder_load_survey/*.parquet"
VAL_GLOB = f"{DATA}/val/feeder_load_survey/*.parquet"
TEST_GLOB = f"{DATA}/test/feeder_load_survey/*.parquet"
MASTER = f"{DATA}/reference/feeder_master.parquet"
CHUNK = 4_000_000

con = duckdb.connect()
con.execute("SET memory_limit='4GB'")
con.execute(f"SET temp_directory='{SCRATCH}'")

# ------------------------------------------------------------------ small index tables
con.execute(f"""
CREATE TABLE meter_idx AS
SELECT METER_CODE, (ROW_NUMBER() OVER (ORDER BY METER_CODE) - 1)::INTEGER AS idx
FROM (SELECT DISTINCT METER_CODE FROM read_parquet('{TRAIN_GLOB}')
      UNION SELECT DISTINCT METER_CODE FROM read_parquet('{VAL_GLOB}')
      UNION SELECT DISTINCT METER_CODE FROM read_parquet('{TEST_GLOB}'));
CREATE TABLE master_idx AS
SELECT feeder_mask_id, circle, division, substation,
       (DENSE_RANK() OVER (ORDER BY feeder_mask_id) - 1)::INTEGER AS feeder_idx,
       (DENSE_RANK() OVER (ORDER BY circle) - 1)::INTEGER AS circle_idx,
       (DENSE_RANK() OVER (ORDER BY division) - 1)::INTEGER AS division_idx,
       (DENSE_RANK() OVER (ORDER BY substation) - 1)::INTEGER AS substation_idx
FROM (SELECT DISTINCT feeder_mask_id, circle, division, substation
      FROM read_parquet('{MASTER}'));
""")
meters = con.execute("SELECT METER_CODE, idx FROM meter_idx ORDER BY idx").fetchall()
meter_to_idx = {m: i for m, i in meters}
n_meters = len(meters)
fm_rows = con.execute("SELECT feeder_mask_id, feeder_idx FROM master_idx").fetchall()
encodings = {"meter_code": meter_to_idx, "feeder_mask_id": {r[0]: r[1] for r in fm_rows}}
n_feed = len(encodings["feeder_mask_id"])
meter_to_feeder = {}
for r in con.execute(f"SELECT METER_CODE, feeder_mask_id FROM read_parquet('{MASTER}')").fetchall():
    meter_to_feeder[r[0]] = r[1]
feeder_of_meter = np.array([encodings["feeder_mask_id"].get(meter_to_feeder.get(m, ""), -1)
                            for m, _ in meters], dtype=np.int32)
log(f"meters={n_meters} feeders={n_feed}")

# ------------------------------------------------------------------ scratch parquet (DuckDB, once; reused across runs)
def build_scratch():
    cal = """((EXTRACT(HOUR FROM t.INTERVAL_END_TIME) * 60 + EXTRACT(MINUTE FROM t.INTERVAL_END_TIME)) / 15)::INTEGER AS slot,
           (((DATE(t.INTERVAL_END_TIME) - DATE '1970-01-01') + 3) % 7)::INTEGER AS dow,
           EXTRACT(DAY FROM t.INTERVAL_END_TIME)::INTEGER AS dom,
           EXTRACT(MONTH FROM t.INTERVAL_END_TIME)::INTEGER AS month,
           (DATE(t.INTERVAL_END_TIME) - DATE '""" + REF_DATE + """')::INTEGER AS days_since_start,
           ((((DATE(t.INTERVAL_END_TIME) - DATE '1970-01-01') + 3) % 7) >= 5)::INTEGER AS is_weekend"""
    for split, glob, ysel in (("train", TRAIN_GLOB, 't."Int-kWh-I"'),
                              ("val", VAL_GLOB, 't."Int-kWh-I"'),
                              ("test", TEST_GLOB, "NULL")):
        path = os.path.join(SCRATCH, f"base_{split}.parquet")
        if os.path.exists(path):
            log(f"base_{split} exists, skipping")
            continue
        con.execute(f"""
        COPY (SELECT m.idx AS meter_idx, fm.feeder_idx, fm.circle_idx, fm.division_idx, fm.substation_idx,
              {cal}, {ysel} AS y, t.METER_CODE AS meter_code, t.INTERVAL_END_TIME AS ts
              FROM read_parquet('{glob}') t
              JOIN meter_idx m ON m.METER_CODE = t.METER_CODE
              LEFT JOIN read_parquet('{MASTER}') fmm ON fmm.METER_CODE = t.METER_CODE
              LEFT JOIN master_idx fm ON fm.feeder_mask_id = fmm.feeder_mask_id
              ORDER BY m.idx, t.INTERVAL_END_TIME)
        TO '{path}' (FORMAT PARQUET)""")
        log(f"base_{split} written")
    hist_path = os.path.join(SCRATCH, "hist.parquet")
    if not os.path.exists(hist_path):
        con.execute(f"""
        COPY (SELECT m.idx AS meter_idx, EPOCH(t.INTERVAL_END_TIME)::BIGINT AS ts_epoch, t."Int-kWh-I" AS y
              FROM read_parquet('{TRAIN_GLOB}') t JOIN meter_idx m ON m.METER_CODE = t.METER_CODE
              UNION ALL
              SELECT m.idx, EPOCH(t.INTERVAL_END_TIME)::BIGINT, t."Int-kWh-I"
              FROM read_parquet('{VAL_GLOB}') t JOIN meter_idx m ON m.METER_CODE = t.METER_CODE
              ORDER BY 1, 2)
        TO '{hist_path}' (FORMAT PARQUET)""")
        log("hist written")
    else:
        log("hist exists, skipping")

build_scratch()

# ------------------------------------------------------------------ history (sorted by meter, ts)
h = con.execute(f"SELECT meter_idx, ts_epoch, y FROM read_parquet('{SCRATCH}/hist.parquet')").fetchnumpy()
h_meter = np.asarray(h["meter_idx"], dtype=np.int32)
h_ts = np.asarray(h["ts_epoch"], dtype=np.int64)
h_y = np.asarray(h["y"], dtype=np.float32)
del h
gc.collect()
h_meters, h_starts = np.unique(h_meter, return_index=True)
h_ends = np.append(h_starts[1:], len(h_meter))
h_index = {int(m): i for i, m in enumerate(h_meters)}
log(f"history loaded: {len(h_y)} rows, {len(h_meters)} meters")

def compute_lags(b_meter, b_ts_epoch):
    """Exact-timestamp lags (1/7/28 days) per meter via searchsorted. NaN where absent."""
    n = len(b_ts_epoch)
    outs = [np.full(n, np.nan, dtype=np.float32) for _ in range(3)]
    b_meters, b_starts = np.unique(b_meter, return_index=True)
    b_ends = np.append(b_starts[1:], n)
    for bi, m in enumerate(b_meters):
        hi = h_index.get(int(m))
        if hi is None:
            continue
        bs, be = int(b_starts[bi]), int(b_ends[bi])
        hs, he = int(h_starts[hi]), int(h_ends[hi])
        hts, hy = h_ts[hs:he], h_y[hs:he]
        bts = b_ts_epoch[bs:be]
        for k, delta in enumerate((86400, 604800, 2419200)):
            target = bts - delta
            pos = np.searchsorted(hts, target, side="left")
            ok = pos < len(hts)
            pos_c = np.minimum(pos, len(hts) - 1)
            ok &= hts[pos_c] == target
            outs[k][bs:be] = np.where(ok, hy[pos_c], np.nan)
    return outs  # lag1, lag7, lag28

# ------------------------------------------------------------------ profiles (numpy medians from loaded history)
_TRAIN_CUTOFF = int(datetime(2026, 8, 1, 0, 15, tzinfo=timezone.utc).timestamp())
# train rows are ts <= 2026-08-01 00:00, val starts 2026-08-01 00:15.

def _group_median(key, values):
    order = np.argsort(key, kind="stable")
    ks, vs = key[order], values[order]
    uk, starts = np.unique(ks, return_index=True)
    ends = np.append(starts[1:], len(ks))
    med = np.empty(len(uk), dtype=np.float32)
    for i in range(len(uk)):
        med[i] = np.median(vs[starts[i]:ends[i]])
    return uk, med

def build_profiles(train_only):
    """Median profiles from history. train_only=True uses train rows only
    (validation pass); False uses train+val (final model). Fallback chain:
    meter -> feeder -> global."""
    if train_only:
        sel = h_ts < _TRAIN_CUTOFF
        m, ts, y = h_meter[sel], h_ts[sel], h_y[sel]
    else:
        m, ts, y = h_meter, h_ts, h_y
    days = (ts // 86400).astype(np.int64)
    slot = ((ts % 86400) // 900).astype(np.int64)
    dow = (days + 3) % 7
    feeder = feeder_of_meter[m]
    uk, med = _group_median(m.astype(np.int64) * 96 + slot, y)
    prof_slot = np.full((n_meters, 96), np.nan, dtype=np.float32)
    prof_slot[uk // 96, uk % 96] = med
    uk, med = _group_median(m.astype(np.int64) * 672 + dow * 96 + slot, y)
    prof_slot_dow = np.full((n_meters, 7, 96), np.nan, dtype=np.float32)
    prof_slot_dow[uk // 672, (uk % 672) // 96, uk % 96] = med
    uk, med = _group_median(m.astype(np.int64), y)
    prof_meter = np.full(n_meters, np.nan, dtype=np.float32)
    prof_meter[uk] = med
    uk, med = _group_median(feeder.astype(np.int64) * 96 + slot, y)
    fslot = np.full((n_feed, 96), np.nan, dtype=np.float32)
    fslot[uk // 96, uk % 96] = med
    uk, med = _group_median(feeder.astype(np.int64), y)
    fmed = np.full(n_feed, np.nan, dtype=np.float32)
    fmed[uk] = med
    uk, med = _group_median(slot, y)
    gslot = np.full(96, np.nan, dtype=np.float32)
    gslot[uk] = med
    glob_med = float(np.median(y))
    for i in range(n_meters):
        f = int(feeder_of_meter[i])
        row = prof_slot[i]
        miss = ~np.isfinite(row)
        if miss.any() and f >= 0:
            row[miss] = fslot[f][miss]
        miss = ~np.isfinite(row)
        if miss.any():
            row[miss] = gslot[miss]
    for i in range(n_meters):
        miss = ~np.isfinite(prof_slot_dow[i])
        if miss.any():
            prof_slot_dow[i][miss] = np.broadcast_to(prof_slot[i], (7, 96))[miss]
    for i in range(n_meters):
        if not np.isfinite(prof_meter[i]):
            f = int(feeder_of_meter[i])
            prof_meter[i] = fmed[f] if f >= 0 and np.isfinite(fmed[f]) else glob_med
    return {"prof_slot": prof_slot, "prof_slot_dow": prof_slot_dow, "prof_meter": prof_meter,
            "global_median": glob_med, "feeder_of_meter": feeder_of_meter}

# ------------------------------------------------------------------ chunked assembly into preallocated matrices
def split_nrows(split):
    return con.execute(f"SELECT COUNT(*) FROM read_parquet('{SCRATCH}/base_{split}.parquet')").fetchone()[0]

def assemble_split(split, prof, keep_prob=1.0, seed=42):
    """Assemble one split into float32 matrices (n, 16) / (n,). Reads base
    parquet in CHUNK-row batches so peak memory stays low. keep_prob<1 keeps a
    seeded random row sample (training rows only — val and test are never
    subsampled). Returns trimmed (X, y) — y is None for test."""
    n = split_nrows(split)
    expect = int(n * keep_prob) + 1000
    X_out = np.empty((expect, N_FEAT), dtype=np.float32)
    y_out = None if split == "test" else np.empty(expect, dtype=np.float32)
    rng = np.random.default_rng(seed)
    cur = con.execute(
        f"SELECT meter_idx, feeder_idx, slot, dow, dom, month, days_since_start, y, "
        f"EPOCH(ts)::BIGINT AS ts_epoch FROM read_parquet('{SCRATCH}/base_{split}.parquet')")
    off = 0
    while True:
        rows = cur.fetchmany(CHUNK)
        if not rows:
            break
        d = {k: np.asarray([r[i] for r in rows], dtype=np.float32)
             for i, k in enumerate(("meter_idx", "feeder_idx", "slot", "dow", "dom", "month",
                                    "days_since_start", "y"))}
        ts_epoch = np.asarray([r[8] for r in rows], dtype=np.int64)
        del rows
        meter = d["meter_idx"].astype(np.int32)
        slot = d["slot"].astype(np.int32)
        dow = d["dow"].astype(np.int32)
        ps = prof["prof_slot"][meter, slot]
        psd = prof["prof_slot_dow"][meter, dow, slot]
        pm = prof["prof_meter"][meter]
        lag1, lag7, lag28 = compute_lags(meter, ts_epoch)
        m = len(ts_epoch)
        Xc = np.empty((m, N_FEAT), dtype=np.float32)
        Xc[:, 0] = d["meter_idx"]
        Xc[:, 1] = np.where(np.isfinite(d["feeder_idx"]), d["feeder_idx"], float(n_feed))
        Xc[:, 2] = d["slot"]
        Xc[:, 3] = d["dow"]
        Xc[:, 4] = d["dom"]
        Xc[:, 5] = d["month"]
        Xc[:, 6] = d["days_since_start"]
        for j, lv in enumerate((lag1, lag7, lag28)):
            miss = ~np.isfinite(lv)
            Xc[:, 7 + j] = np.where(miss, ps, lv)
            Xc[:, 10 + j] = miss.astype(np.float32)
        Xc[:, 13] = ps
        Xc[:, 14] = psd
        Xc[:, 15] = pm
        if keep_prob < 1.0:
            keep = rng.random(m) < keep_prob
            Xc = Xc[keep]
            if y_out is not None:
                y_out[off:off + int(keep.sum())] = d["y"][keep]
            del d, ts_epoch, meter, slot, dow, ps, psd, pm, lag1, lag7, lag28
        else:
            if y_out is not None:
                y_out[off:off + m] = d["y"]
            del d, ts_epoch, meter, slot, dow, ps, psd, pm, lag1, lag7, lag28
        X_out[off:off + len(Xc)] = Xc
        off += len(Xc)
        del Xc
        gc.collect()
    del cur
    return X_out[:off], (y_out[:off] if y_out is not None else None)

def fit_lgbm(X, y_log, leaves, n_est=600, seed=42):
    params = {"objective": "regression", "learning_rate": 0.05, "num_leaves": leaves,
              "min_child_samples": 40, "subsample": 0.9, "colsample_bytree": 0.9,
              "max_bin": 63, "random_state": seed, "num_threads": 4, "verbosity": -1}
    ds = lgb.Dataset(X, label=y_log, categorical_feature=CAT_IDX, free_raw_data=True)
    return lgb.train(params, ds, num_boost_round=n_est)

def predict(booster, X, log_target=True):
    p = booster.predict(X)
    return np.clip(np.expm1(p), 0, None) if log_target else np.clip(p, 0, None)

# ------------------------------------------------------------------ validation pass: train -> val
log("building train-only profiles ...")
prof_tr = build_profiles(True)
log("assembling train matrix (seeded 52% sample, memory-limited — see header) ...")
Xtr, ytr = assemble_split("train", prof_tr, keep_prob=0.52, seed=42)
N_SWEEP_TRAIN = len(ytr)
log(f"Xtr {Xtr.shape}")
log("assembling val matrix ...")
Xva, yva = assemble_split("val", prof_tr)
log(f"Xva {Xva.shape} dtype {Xtr.dtype}")
del prof_tr
gc.collect()

# baseline reproduction (val, 28d lag) — lags recomputed cheaply from history
log("reproducing 28d-lag baseline on val ...")
va_lags = []
cur = con.execute(f"SELECT meter_idx, EPOCH(ts)::BIGINT AS ts_epoch, y FROM read_parquet('{SCRATCH}/base_val.parquet')")
off = 0
yv_list, l28_list = [], []
while True:
    rows = cur.fetchmany(CHUNK)
    if not rows:
        break
    meter = np.asarray([r[0] for r in rows], dtype=np.int32)
    ts_epoch = np.asarray([r[1] for r in rows], dtype=np.int64)
    yv_list.append(np.asarray([r[2] for r in rows], dtype=np.float32))
    _, _, l28 = compute_lags(meter, ts_epoch)
    l28_list.append(l28)
    del rows, meter, ts_epoch
del cur
yv = np.concatenate(yv_list)
lag28 = np.concatenate(l28_list)
del yv_list, l28_list
matched = np.isfinite(lag28)
log(f"BASELINE val: lag28 coverage {matched.mean():.4f} ({int(matched.sum())}/{len(yv)})")
log(f"BASELINE val WAPE (matched rows) = {wape(yv[matched], lag28[matched]):.4f} (guide ~0.28, measured 0.274) "
    f"MAE = {mae(yv[matched], lag28[matched]):.4f}")
log(f"BASELINE val WAPE (missing -> 0) = {wape(yv, np.where(matched, lag28, 0.0)):.4f}")
lag_cov = {"lag28": float(matched.mean())}
del yv, lag28, matched
gc.collect()

# ------------------------------------------------------------------ sweep (train -> val)
def eval_config(name, leaves, log_target, lag_mask_rate=0.0, use_profiles=True, use_lag17=True):
    cols = list(range(N_FEAT))
    if not use_profiles:
        cols = [c for c in cols if c not in (13, 14, 15)]
    if not use_lag17:
        cols = [c for c in cols if c not in (7, 8, 10, 11)]
    Xtr_c = Xtr if cols == list(range(N_FEAT)) else Xtr[:, cols]
    if lag_mask_rate > 0:
        rng = np.random.default_rng(42)
        Xtr_c = Xtr_c.copy()
        for li, mi in ((7, 10), (8, 11), (9, 12)):
            if li in cols:
                pos, mpos = cols.index(li), cols.index(mi)
                mask = rng.random(len(Xtr_c)) < lag_mask_rate
                Xtr_c[mask, pos] = Xtr_c[mask, cols.index(13)]
                Xtr_c[mask, mpos] = 1.0
    y_fit = np.log1p(ytr) if log_target else ytr
    t0 = time.time()
    booster = fit_lgbm(Xtr_c, y_fit, leaves, n_est=400)
    del Xtr_c, y_fit  # free the (possibly copied) training matrix before predicting
    gc.collect()
    Xva_c = Xva if cols == list(range(N_FEAT)) else Xva[:, cols]
    pred = predict(booster, Xva_c, log_target)
    Xva_m_full = Xva.copy()
    for li in (7, 8, 9):
        Xva_m_full[:, li] = Xva[:, 13]
        Xva_m_full[:, li + 3] = 1.0
    pred_m = predict(booster, Xva_m_full[:, cols], log_target)
    # test-pattern: mask lags the way October 2026 availability dictates
    # (lag28 exists only Oct 1-3, lag7 only Oct 1-7, lag1 only Oct 1).
    dom = Xva[:, 4]
    Xva_tp = Xva.copy()
    for li, dmax in ((9, 3), (8, 7), (7, 1)):
        keep = dom <= dmax
        Xva_tp[~keep, li] = Xva[~keep, 13]
        Xva_tp[~keep, li + 3] = 1.0
    pred_tp = predict(booster, Xva_tp[:, cols], log_target)
    w, m = wape(yva, pred), mae(yva, pred)
    wm, mm = wape(yva, pred_m), mae(yva, pred_m)
    wtp, mtp = wape(yva, pred_tp), mae(yva, pred_tp)
    secs = time.time() - t0
    log(f"{name}: val WAPE={w:.4f} MAE={m:.4f} | masked-val WAPE={wm:.4f} MAE={mm:.4f} | "
        f"test-pattern WAPE={wtp:.4f} MAE={mtp:.4f} | {secs:.0f}s")
    booster.free_dataset()
    del booster, Xva_c, Xva_m_full, Xva_tp, pred, pred_m, pred_tp
    gc.collect()
    return {"name": name, "val_wape": round(float(w), 4), "val_mae": round(float(m), 4),
            "masked_val_wape": round(float(wm), 4), "masked_val_mae": round(float(mm), 4),
            "testpattern_val_wape": round(float(wtp), 4), "testpattern_val_mae": round(float(mtp), 4),
            "cols": cols, "log_target": log_target, "leaves": leaves, "lag_mask_rate": lag_mask_rate}

# Phase 2: the direct-target family (phase 1 showed direct >> log1p on both
# metrics) + test-pattern evaluation, including re-runs of the two phase-1
# leaders (direct_leaves31, log1p lag28only) so they are compared like-for-like.
results = {}
results["direct_leaves31"] = eval_config("direct_leaves31", 31, False)
results["direct_leaves63"] = eval_config("direct_leaves63", 63, False)
results["direct_leaves31_lagmask50"] = eval_config("direct_leaves31_lagmask50", 31, False, lag_mask_rate=0.5)
results["direct_leaves63_lagmask50"] = eval_config("direct_leaves63_lagmask50", 63, False, lag_mask_rate=0.5)
results["direct_leaves31_lag28only"] = eval_config("direct_leaves31_lag28only", 31, False, use_lag17=False)
results["log1p_leaves31_lag28only"] = eval_config("log1p_leaves31_lag28only", 31, True, use_lag17=False)

# Selection: lowest test-pattern val WAPE among phase-2 configs. Phase-1
# configs have no test-pattern value; compare them via the blended estimate
# (0.15*raw + 0.85*masked, the Oct availability mix) as a check only.
p1 = json.load(open(os.path.join(OUT, "metrics.json")))
p1_sweep = p1["p1_forecast"]["sweep"]
def _blend(r):
    return 0.15 * r["val_wape"] + 0.85 * r["masked_val_wape"]
best_p2 = min(results, key=lambda k: results[k]["testpattern_val_wape"])
best_p1 = min(p1_sweep, key=lambda k: _blend(p1_sweep[k]))
log(f"phase-2 best: {best_p2} test-pattern WAPE {results[best_p2]['testpattern_val_wape']:.4f}; "
    f"phase-1 best by blended estimate: {best_p1} ~{_blend(p1_sweep[best_p1]):.4f}")
if _blend(p1_sweep[best_p1]) < results[best_p2]["testpattern_val_wape"] - 0.005:
    log(f"WARNING: phase-1 config {best_p1} beats the phase-2 winner on the blended "
        f"estimate — it needs a test-pattern re-run before it can be chosen. "
        f"Proceeding with the phase-2 winner {best_p2} for now; see report.")
best_name = best_p2
best = results[best_name]
log(f"FINAL config chosen: {best_name} (test-pattern WAPE {best['testpattern_val_wape']:.4f}, "
    f"masked-val WAPE {best['masked_val_wape']:.4f}, val WAPE {best['val_wape']:.4f})")

# free validation matrices before the final refit (peak-memory control).
# History stays loaded: the refit assembly needs it for lags; it is freed
# after the test matrix is assembled, before the final fit.
del Xtr, ytr, Xva, yva
gc.collect()

# ------------------------------------------------------------------ refit on train+val, predict test
log("building train+val profiles ...")
prof_all = build_profiles(False)
log("assembling train+val matrix (seeded 50% sample, memory-limited) ...")
Xtr_s, ytr_s = assemble_split("train", prof_all, keep_prob=0.5, seed=43)
Xva_s, yva_s = assemble_split("val", prof_all, keep_prob=0.5, seed=44)
n_all = len(ytr_s) + len(yva_s)
Xall = np.empty((n_all, N_FEAT), dtype=np.float32)
yall = np.empty(n_all, dtype=np.float32)
Xall[:len(ytr_s)] = Xtr_s
Xall[len(ytr_s):] = Xva_s
yall[:len(ytr_s)] = ytr_s
yall[len(ytr_s):] = yva_s
del Xtr_s, ytr_s, Xva_s, yva_s
gc.collect()
N_FINAL_TRAIN = n_all
log(f"Xall {Xall.shape}")
log("assembling test matrix ...")
Xte, _ = assemble_split("test", prof_all)
log(f"Xte {Xte.shape}")
del h_meter, h_ts, h_y, h_meters, h_starts, h_ends, h_index
gc.collect()
log("history freed before final fit")
cols = best["cols"]
Xall_c = Xall if cols == list(range(N_FEAT)) else Xall[:, cols]
if best["lag_mask_rate"] > 0:
    # Xall is used only for this fit: mask in place, no extra copy.
    rng = np.random.default_rng(42)
    for li, mi in ((7, 10), (8, 11), (9, 12)):
        if li in cols:
            pos, mpos = cols.index(li), cols.index(mi)
            mask = rng.random(len(Xall_c)) < best["lag_mask_rate"]
            Xall_c[mask, pos] = Xall_c[mask, cols.index(13)]
            Xall_c[mask, mpos] = 1.0
y_fit = np.log1p(yall) if best["log_target"] else yall
t0 = time.time()
final_booster = fit_lgbm(Xall_c, y_fit, best["leaves"])
del Xall_c, y_fit
gc.collect()
log(f"final refit done in {time.time()-t0:.0f}s")
Xte_c = Xte if cols == list(range(N_FEAT)) else Xte[:, cols]
pred_te = predict(final_booster, Xte_c, best["log_target"])
final_booster.free_dataset()
log(f"test predictions: min={pred_te.min():.4f} median={np.median(pred_te):.4f} mean={pred_te.mean():.4f} max={pred_te.max():.4f} "
    f"zeros={int((pred_te == 0).sum())} NaN={int(np.isnan(pred_te).sum())}")
del Xall, Xte, Xte_c, yall
gc.collect()

# test keys. base_test.parquet is stored ORDER BY (meter_idx, ts), and meter_idx
# was assigned ORDER BY METER_CODE, so file order == (meter_code, ts) order.
# Assert that explicitly, then write predictions in that order.
keys_sorted = con.execute(f"SELECT meter_code, ts FROM read_parquet('{SCRATCH}/base_test.parquet') ORDER BY meter_code, ts").fetchall()
keys_file = con.execute(f"SELECT meter_code, ts FROM read_parquet('{SCRATCH}/base_test.parquet')").fetchall()
assert len(keys_sorted) == 3771493, f"test keys {len(keys_sorted)} != 3771493"
assert keys_sorted == keys_file, "base_test.parquet order != (meter_code, ts) order — predictions would misalign"
del keys_file
gc.collect()
pred_path = os.path.join(OUT, "predictions", "OneSpirit_S1_predictions.csv")
with open(pred_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["METER_CODE", "INTERVAL_END_TIME", "pred_kwh_import"])
    for (mc, ts), p in zip(keys_sorted, pred_te):
        w.writerow([mc, ts.strftime("%Y-%m-%d %H:%M:%S"), f"{p:.4f}"])
log("prediction file written:", pred_path, round(os.path.getsize(pred_path) / 1e6, 1), "MB")

# ------------------------------------------------------------------ validate prediction file (in-script)
rows = list(csv.DictReader(open(pred_path)))
assert len(rows) == 3771493, f"prediction rows {len(rows)} != 3771493"
ids = [(r["METER_CODE"], r["INTERVAL_END_TIME"]) for r in rows]
assert len(set(ids)) == len(ids), "duplicate keys in predictions"
test_keys = {(str(m), t.strftime("%Y-%m-%d %H:%M:%S")) for m, t in keys_sorted}
assert set(ids) == test_keys, "prediction keys mismatch test file"
vals = [float(r["pred_kwh_import"]) for r in rows]
assert all(np.isfinite(vals)) and min(vals) >= 0, "bad prediction values"
log("Prediction file validated: 3,771,493 rows, keys match test exactly, no dupes, no NaNs, non-negative.")

# ------------------------------------------------------------------ save model + metrics
artifact = {"model": final_booster, "feature_order": [FEAT_ORDER[c] for c in cols],
            "cols": cols, "cat_idx": [i for i, c in enumerate(cols) if c in CAT_IDX],
            "encodings": encodings, "config": best_name,
            "target": "log1p" if best["log_target"] else "direct",
            "ref_date": REF_DATE, "lag_mask_rate": best["lag_mask_rate"],
            "profiles": {"prof_slot": prof_all["prof_slot"], "prof_slot_dow": prof_all["prof_slot_dow"],
                         "prof_meter": prof_all["prof_meter"], "global_median": prof_all["global_median"],
                         "feeder_of_meter": prof_all["feeder_of_meter"]},
            "meter_to_feeder": meter_to_feeder}
with open(os.path.join(OUT, "models", "forecast_model.pkl"), "wb") as f:
    pickle.dump(artifact, f)
log("model artifact saved: S1/models/forecast_model.pkl")

metrics = {
    "p1_forecast": {"best_config": best_name, "val_wape": best["val_wape"], "val_mae": best["val_mae"],
                    "masked_val_wape": best["masked_val_wape"], "masked_val_mae": best["masked_val_mae"],
                    "testpattern_val_wape": best["testpattern_val_wape"],
                    "testpattern_val_mae": best["testpattern_val_mae"],
                    "selection_metric": "test-pattern val WAPE (lags masked per Oct 2026 availability: lag28 only dom<=3, lag7 only dom<=7, lag1 only dom==1)",
                    "baseline_wape_matched": 0.274, "baseline_mae_matched": 0.307,
                    "val_lag_coverage": lag_cov,
                    "training_rows": {"sweep_train_sample": N_SWEEP_TRAIN, "train_total": 34993825,
                                      "final_train_val_sample": N_FINAL_TRAIN, "train_val_total": 41250313,
                                      "note": "Training rows are a seeded random sample (52% train for sweep, 50% train+val for final) because a full-matrix LightGBM fit peaks at ~2.4x the matrix and OOM-killed twice on this ~6 GB VM. Val (6,256,488) and test (3,771,493) rows were never subsampled."},
                    "beats_baseline": bool(best["val_wape"] < 0.274),
                    "beats_baseline_masked": bool(best["masked_val_wape"] < 0.274),
                    "beats_baseline_testpattern": bool(best["testpattern_val_wape"] < 0.274),
                    "sweep_phase1": p1_sweep,
                    "sweep_phase2": {k: {kk: vv for kk, vv in v.items()} for k, v in results.items()}},
    "prediction_file": {"file": "OneSpirit_S1_predictions.csv", "rows": 3771493, "test_rows": 3771493},
    "features_used": {"all": FEAT_ORDER, "used_cols": [FEAT_ORDER[c] for c in cols],
                      "leakage_note": "Only METER_CODE + INTERVAL_END_TIME (present in test) + feeder_master reference + strictly-past lag values (1/7/28d) + median profiles from train(+val) were used. All withheld S1 columns (currents, voltages, energies, THD, temperature, CSQ) were never features. Multiplying factor NOT applied (Data Guide). No future values used."},
}
with open(os.path.join(OUT, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))
print("DONE")
