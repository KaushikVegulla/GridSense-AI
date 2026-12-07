#!/usr/bin/env python3
"""Stage 2 — Problem 3 (AT&C Loss) first models. Team One Spirit (solo, Kaushik).

LEAKAGE RULE (enforced throughout): only features present in the test files may be
used. Inspections test keeps ONLY consumer_id, inspection_date, division,
sub_division, section, circle_name. Feeders test keeps ONLY month, feeder_mask_id,
feeder_name, input_energy_kwh. Everything recorded at/after inspection (irregularity,
all assessment amounts/units, load, supply status, billing/sanctioned category,
purpose, consumer type) and feeder billed/collected amounts are WITHHELD and are
never used as features. consumer_id is a salted hash of unseen consumers in test,
so it is used only as a prediction-file key, never as a feature.

Models:
  P3a — irregularity-type classifier (DT/DAE/UUE/FSMTR/NOIRR), LightGBM.
  P3a-reg — final bill amount (final_net_bill_amoun) regression, LightGBM on log1p.
  P3b — feeder billed-energy regression via billed/input ratio, LightGBM.

Validation: train on train split, evaluate on val split. Final test predictions come
from models refit on train+val with the chosen hyperparameters.
"""
import os, json, pickle
import numpy as np
import duckdb
import lightgbm as lgb
from sklearn.metrics import f1_score, accuracy_score, classification_report

BASE = os.path.expanduser("~/workspace/goals/odisha-energy-innovation-hackathon-2027-registration/files")
DATA = os.path.join(BASE, "datasets/S3/statement_3")
OUT = os.path.join(BASE, "stage2/S3")
CLASSES = ["DT", "DAE", "UUE", "FSMTR", "NOIRR"]
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}

con = duckdb.connect()

# ---------------------------------------------------------------- helpers
def q(sql):
    d = con.execute(sql).fetchnumpy()
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ma.MaskedArray):
            if v.dtype == object:
                out[k] = np.array([None if m else x for x, m in zip(v.data, np.ma.getmaskarray(v))], dtype=object)
            else:
                out[k] = v.filled(np.nan)
        else:
            out[k] = v
    return out

def encode_fit(values):
    """Factorize strings -> int codes; returns (codes, mapping). None -> code for 'MISSING'."""
    cats = {}
    codes = np.empty(len(values), dtype=np.int32)
    for i, v in enumerate(values):
        v = "__MISSING__" if v is None else str(v)
        if v not in cats:
            cats[v] = len(cats)
        codes[i] = cats[v]
    return codes, cats

def encode_apply(values, cats):
    unk = len(cats)  # unseen category code
    return np.array([cats.get("__MISSING__" if v is None else str(v), unk) for v in values], dtype=np.int32)

def wape(y, p):
    return float(np.sum(np.abs(y - p)) / np.sum(np.abs(y)))

def loss_mae(input_kwh, y, p):
    return float(np.mean(np.abs(100 * (1 - y / input_kwh) - 100 * (1 - p / input_kwh))))

# ---------------------------------------------------------------- P3a data
INSP_COLS = "consumer_id, inspection_date, division, sub_division, section, circle_name, irregularity_found, final_net_bill_amoun"
def load_insp(split):
    d = q(f"SELECT {INSP_COLS} FROM read_parquet('{DATA}/{split}/enforcement_inspections.parquet')")
    return d

tr = load_insp("train")
va = load_insp("val")
te = q(f"SELECT consumer_id, inspection_date, division, sub_division, section, circle_name "
       f"FROM read_parquet('{DATA}/test/enforcement_inspections.parquet')")

def insp_features(d, enc=None, fit=False):
    """Date + location features only. Returns (X dict, enc)."""
    dates = d["inspection_date"].astype("datetime64[D]").astype(int)  # days since epoch
    ref = np.datetime64("2025-04-01").astype("datetime64[D]").astype(int)
    dt = d["inspection_date"].astype("datetime64[D]")
    months = (dt.astype("datetime64[M]").astype(int) % 12) + 1
    years = dt.astype("datetime64[Y]").astype(int) + 1970
    # day of month / weekday via python-free arithmetic on days
    days = dt.astype(int)
    # dom = days since the first day of this month + 1. (The old formula
    # subtracted *months* since epoch from *days* since epoch and gave
    # ~19700 instead of 1-31.)
    month_start_days = dt.astype("datetime64[M]").astype("datetime64[D]").astype(int)
    dom = days - month_start_days + 1
    dow = (days + 3) % 7  # 1970-01-01 was Thursday; (days+3)%7 -> Mon=0
    feats = {
        "days_since_start": (dates - ref).astype(np.float64),
        "month": months.astype(np.float64),
        "year": years.astype(np.float64),
        "dom": dom.astype(np.float64),
        "dow": dow.astype(np.float64),
    }
    cats = {}
    if fit:
        for c in ["circle_name", "division", "sub_division", "section"]:
            codes, mapping = encode_fit(d[c])
            feats[c] = codes
            cats[c] = mapping
        return feats, cats
    for c in ["circle_name", "division", "sub_division", "section"]:
        feats[c] = encode_apply(d[c], enc[c])
    return feats, enc

Xtr, enc = insp_features(tr, fit=True)
Xva, _ = insp_features(va, enc=enc)
Xte, _ = insp_features(te, enc=enc)
FEAT_ORDER = ["circle_name", "division", "sub_division", "section",
              "days_since_start", "month", "year", "dom", "dow"]
CAT_IDX = [0, 1, 2, 3]

def stack(feats):
    return np.column_stack([feats[k] for k in FEAT_ORDER])

Xtr_m, Xva_m, Xte_m = stack(Xtr), stack(Xva), stack(Xte)
ytr = np.array([CLS2IDX.get(v, -1) for v in tr["irregularity_found"]])
yva = np.array([CLS2IDX.get(v, -1) for v in va["irregularity_found"]])
keep_tr = ytr >= 0
keep_va = yva >= 0
print(f"P3a train rows kept: {keep_tr.sum()} / {len(ytr)} (dropped {len(ytr)-keep_tr.sum()} NULL-target rows)")
print(f"P3a val rows kept: {keep_va.sum()} / {len(yva)}")

# ---------------------------------------------------------------- P3a classifier: small sweep
def macro_f1(y, p):
    return float(f1_score(y, p, average="macro", zero_division=0))

results = {}
for name, cw, leaves, lr, n_est in [
    ("balanced_leaves31", "balanced", 31, 0.05, 500),
    ("balanced_leaves63", "balanced", 63, 0.05, 500),
    ("balanced_leaves15", "balanced", 15, 0.05, 500),
    ("none_leaves31", None, 31, 0.05, 500),
    ("sqrt_leaves31", "sqrt_balanced", 31, 0.05, 500),
]:
    if cw == "sqrt_balanced":
        counts = np.bincount(ytr[keep_tr], minlength=5).astype(float)
        w = 1.0 / np.sqrt(counts)
        sample_weight = w[ytr[keep_tr]]
        cw_arg = None
    else:
        sample_weight = None
        cw_arg = cw
    clf = lgb.LGBMClassifier(objective="multiclass", num_class=5, n_estimators=n_est,
                             learning_rate=lr, num_leaves=leaves, class_weight=cw_arg,
                             min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                             random_state=42, n_jobs=2, verbose=-1)
    clf.fit(Xtr_m[keep_tr], ytr[keep_tr], sample_weight=sample_weight,
            categorical_feature=CAT_IDX)
    pred = clf.predict(Xva_m[keep_va])
    mf1 = macro_f1(yva[keep_va], pred)
    acc = float(accuracy_score(yva[keep_va], pred))
    results[name] = (mf1, acc, clf)
    print(f"P3a {name}: val macro-F1={mf1:.4f} acc={acc:.4f}  (baseline macro-F1 0.239)")

best_name = max(results, key=lambda k: results[k][0])
best_mf1, best_acc, best_clf = results[best_name]
print(f"P3a BEST: {best_name} macro-F1={best_mf1:.4f} acc={best_acc:.4f}")
print(classification_report(yva[keep_va], best_clf.predict(Xva_m[keep_va]),
                            target_names=CLASSES, zero_division=0))
per_class_f1 = f1_score(yva[keep_va], best_clf.predict(Xva_m[keep_va]),
                        average=None, zero_division=0)

# ---------------------------------------------------------------- P3a regression: final bill amount
# Target: final_net_bill_amoun ("Final assessed bill amount", INR) — the Data Guide's
# optional pred_final_bill_amount_inr. Features: same test-available ones + the
# classifier's PREDICTED class (never the true class — that is withheld in test).
amt_tr = tr["final_net_bill_amoun"].astype(float)
amt_va = va["final_net_bill_amoun"].astype(float)
ok_tr = keep_tr & np.isfinite(amt_tr)
ok_va = keep_va & np.isfinite(amt_va)
pred_cls_tr = best_clf.predict(Xtr_m[ok_tr])
pred_cls_va = best_clf.predict(Xva_m[ok_va])

def amt_features(feats_m, pred_cls):
    return np.column_stack([feats_m, pred_cls.astype(np.float64)])

A_tr, A_va = amt_features(Xtr_m[ok_tr], pred_cls_tr), amt_features(Xva_m[ok_va], pred_cls_va)
y_amt_tr = np.log1p(np.clip(amt_tr[ok_tr], 0, None))
y_amt_va = amt_va[ok_va]
reg_amt = lgb.LGBMRegressor(objective="regression", n_estimators=500, learning_rate=0.05,
                            num_leaves=31, min_child_samples=40, subsample=0.9,
                            colsample_bytree=0.9, random_state=42, n_jobs=2, verbose=-1)
reg_amt.fit(A_tr, y_amt_tr, categorical_feature=CAT_IDX)
pred_amt_va = np.clip(np.expm1(reg_amt.predict(A_va)), 0, None)
# FSMTR / NOIRR bills are always exactly 0 in train — a predicted class
# of either means the amount must be 0, not whatever the regressor says.
_zero_cls = np.isin(pred_cls_va, [CLS2IDX["FSMTR"], CLS2IDX["NOIRR"]])
pred_amt_va = np.where(_zero_cls, 0.0, pred_amt_va)
# baselines on val: global median and global mean of train amounts
med_tr, mean_tr = float(np.median(amt_tr[ok_tr])), float(np.mean(amt_tr[ok_tr]))
wape_model = wape(y_amt_va, pred_amt_va)
wape_med = wape(y_amt_va, np.full_like(y_amt_va, med_tr))
wape_mean = wape(y_amt_va, np.full_like(y_amt_va, mean_tr))
mae_model = float(np.mean(np.abs(y_amt_va - pred_amt_va)))
mae_med = float(np.mean(np.abs(y_amt_va - med_tr)))
print(f"P3a-reg val: model WAPE={wape_model:.4f} MAE={mae_model:.0f} | median-baseline WAPE={wape_med:.4f} MAE={mae_med:.0f} | mean-baseline WAPE={wape_mean:.4f}")
include_amount = wape_model < wape_med * 0.97  # include only if clearly better than median
print(f"P3a-reg include in predictions: {include_amount}")

# ---------------------------------------------------------------- P3b data
def load_feed(split):
    return q(f"SELECT month, feeder_mask_id, feeder_name, input_energy_kwh, "
             f"billed_energy_kwh FROM read_parquet('{DATA}/{split}/feeder_energy_monthly.parquet')")

ftr = load_feed("train")
fva = load_feed("val")
fte = q(f"SELECT month, feeder_mask_id, feeder_name, input_energy_kwh "
        f"FROM read_parquet('{DATA}/test/feeder_energy_monthly.parquet')")

def feed_features(d, enc=None, fit=False):
    dt = d["month"].astype("datetime64[M]")
    months = (dt.astype(int) % 12) + 1
    years = dt.astype("datetime64[Y]").astype(int) + 1970
    inp = d["input_energy_kwh"].astype(float)
    feats = {"log_input": np.log(np.clip(inp, 1, None)), "input": inp,
             "month": months.astype(np.float64), "year": years.astype(np.float64)}
    if fit:
        codes, mapping = encode_fit(d["feeder_name"])
        feats["feeder_name"] = codes
        return feats, {"feeder_name": mapping}
    feats["feeder_name"] = encode_apply(d["feeder_name"], enc["feeder_name"])
    return feats, enc

Ftr, fenc = feed_features(ftr, fit=True)
Fva, _ = feed_features(fva, enc=fenc)
Fte, _ = feed_features(fte, enc=fenc)
F_ORDER = ["log_input", "input", "month", "year", "feeder_name"]
F_CAT = [2, 4]
def fstack(f):
    return np.column_stack([f[k] for k in F_ORDER])

Ftr_m, Fva_m, Fte_m = fstack(Ftr), fstack(Fva), fstack(Fte)
ratio_tr = (ftr["billed_energy_kwh"] / ftr["input_energy_kwh"]).astype(float)
ratio_va = (fva["billed_energy_kwh"] / fva["input_energy_kwh"]).astype(float)
okf_tr = np.isfinite(ratio_tr) & (ftr["input_energy_kwh"] > 0)
okf_va = np.isfinite(ratio_va) & (fva["input_energy_kwh"] > 0)

# baseline: flat 0.681
base_pred_va = 0.681 * fva["input_energy_kwh"][okf_va]
base_wape = wape(fva["billed_energy_kwh"][okf_va], base_pred_va)
base_lmae = loss_mae(fva["input_energy_kwh"][okf_va], fva["billed_energy_kwh"][okf_va], base_pred_va)
print(f"P3b val baseline (x0.681): WAPE={base_wape:.4f} loss-MAE={base_lmae:.2f} pts (guide ~0.18 / ~13)")

# model A: predict ratio; model B: predict billed directly (log target)
reg_ratio = lgb.LGBMRegressor(objective="regression", n_estimators=400, learning_rate=0.05,
                              num_leaves=31, min_child_samples=40, subsample=0.9,
                              colsample_bytree=0.9, random_state=42, n_jobs=2, verbose=-1)
reg_ratio.fit(Ftr_m[okf_tr], ratio_tr[okf_tr], categorical_feature=F_CAT)
ratio_va_pred = np.clip(reg_ratio.predict(Fva_m[okf_va]), 0.05, 1.0)
billed_va_pred = ratio_va_pred * fva["input_energy_kwh"][okf_va]
wape_ratio = wape(fva["billed_energy_kwh"][okf_va], billed_va_pred)
lmae_ratio = loss_mae(fva["input_energy_kwh"][okf_va], fva["billed_energy_kwh"][okf_va], billed_va_pred)

reg_direct = lgb.LGBMRegressor(objective="regression", n_estimators=400, learning_rate=0.05,
                               num_leaves=31, min_child_samples=40, subsample=0.9,
                               colsample_bytree=0.9, random_state=42, n_jobs=2, verbose=-1)
reg_direct.fit(Ftr_m[okf_tr], np.log(np.clip(ftr["billed_energy_kwh"][okf_tr], 1, None)),
               categorical_feature=F_CAT)
billed_va_pred2 = np.expm1(reg_direct.predict(Fva_m[okf_va]))
wape_direct = wape(fva["billed_energy_kwh"][okf_va], billed_va_pred2)
lmae_direct = loss_mae(fva["input_energy_kwh"][okf_va], fva["billed_energy_kwh"][okf_va], billed_va_pred2)
print(f"P3b val ratio-model: WAPE={wape_ratio:.4f} loss-MAE={lmae_ratio:.2f} pts")
print(f"P3b val direct-model: WAPE={wape_direct:.4f} loss-MAE={lmae_direct:.2f} pts")

# model C: closed-form month-mean ratio (billed/input averaged per calendar month,
# from train only). Month is the main signal (train ratio 0.60-0.73 by month);
# feeder split means no per-feeder history is available, and the ratio is nearly
# flat in input size, so a per-month mean beats the trees. Shrinkage toward the
# global mean and residual/input adjustments were tested and did not help.
def month_of(d):
    return ((d["month"].astype("datetime64[M]").astype(int) % 12) + 1).astype(int)

def month_mean_ratios(months, ratios):
    out, gmean = {}, float(np.mean(ratios))
    for mo in range(1, 13):
        vals = ratios[months == mo]
        out[mo] = float(np.mean(vals)) if len(vals) else gmean
    return out, gmean

mm_tr, gmean_tr = month_mean_ratios(month_of(ftr)[okf_tr], ratio_tr[okf_tr])
mm_va_pred = np.array([mm_tr[int(m)] for m in month_of(fva)[okf_va]])
billed_va_pred3 = mm_va_pred * fva["input_energy_kwh"][okf_va]
wape_mm = wape(fva["billed_energy_kwh"][okf_va], billed_va_pred3)
lmae_mm = loss_mae(fva["input_energy_kwh"][okf_va], fva["billed_energy_kwh"][okf_va], billed_va_pred3)
print(f"P3b val month-mean-ratio rule: WAPE={wape_mm:.4f} loss-MAE={lmae_mm:.2f} pts")

_cands = {"ratio_lgbm": wape_ratio, "direct_lgbm": wape_direct, "month_mean": wape_mm}
p3b_kind = min(_cands, key=_cands.get)
print(f"P3b chosen model: {p3b_kind} (val WAPE {min(_cands.values()):.4f} vs baseline {base_wape:.4f})")
p3b_use_ratio = (p3b_kind == "ratio_lgbm")

# ---------------------------------------------------------------- Refit on train+val, predict test
print("Refitting final models on train+val...")
# P3a classifier refit (same config as best)
Xall = np.vstack([Xtr_m[keep_tr], Xva_m[keep_va]])
yall = np.concatenate([ytr[keep_tr], yva[keep_va]])
# recover best config
_cfg = {"balanced_leaves31": ("balanced", 31), "balanced_leaves63": ("balanced", 63),
        "balanced_leaves15": ("balanced", 15), "none_leaves31": (None, 31),
        "sqrt_leaves31": ("sqrt_balanced", 31)}[best_name]
cw_b, leaves_b = _cfg
if cw_b == "sqrt_balanced":
    counts = np.bincount(yall, minlength=5).astype(float)
    sw_all = (1.0 / np.sqrt(counts))[yall]
    cw_arg = None
else:
    sw_all, cw_arg = None, cw_b
final_clf = lgb.LGBMClassifier(objective="multiclass", num_class=5, n_estimators=500,
                               learning_rate=0.05, num_leaves=leaves_b, class_weight=cw_arg,
                               min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                               random_state=42, n_jobs=2, verbose=-1)
final_clf.fit(Xall, yall, sample_weight=sw_all, categorical_feature=CAT_IDX)

# P3a amount refit on train+val (only if included)
final_reg_amt = None
if include_amount:
    # Rebuild amount features with FINAL classifier predictions (train+val
    # model), not the train-only best_clf used for the val experiment —
    # test-time amounts use final_clf predictions.
    pred_cls_tr_f = final_clf.predict(Xtr_m[ok_tr])
    pred_cls_va_f = final_clf.predict(Xva_m[ok_va])
    Aall = np.vstack([amt_features(Xtr_m[ok_tr], pred_cls_tr_f),
                      amt_features(Xva_m[ok_va], pred_cls_va_f)])
    yall_amt = np.concatenate([y_amt_tr, np.log1p(np.clip(y_amt_va, 0, None))])
    final_reg_amt = lgb.LGBMRegressor(objective="regression", n_estimators=500,
                                      learning_rate=0.05, num_leaves=31, min_child_samples=40,
                                      subsample=0.9, colsample_bytree=0.9,
                                      random_state=42, n_jobs=2, verbose=-1)
    final_reg_amt.fit(Aall, yall_amt, categorical_feature=CAT_IDX)

# P3b refit on train+val
Fall = np.vstack([Ftr_m[okf_tr], Fva_m[okf_va]])
if p3b_kind == "ratio_lgbm":
    rall = np.concatenate([ratio_tr[okf_tr], ratio_va[okf_va]])
    final_p3b = lgb.LGBMRegressor(objective="regression", n_estimators=400, learning_rate=0.05,
                                  num_leaves=31, min_child_samples=40, subsample=0.9,
                                  colsample_bytree=0.9, random_state=42, n_jobs=2, verbose=-1)
    final_p3b.fit(Fall, rall, categorical_feature=F_CAT)
elif p3b_kind == "direct_lgbm":
    ball = np.concatenate([np.log(np.clip(ftr["billed_energy_kwh"][okf_tr], 1, None)),
                           np.log(np.clip(fva["billed_energy_kwh"][okf_va], 1, None))])
    final_p3b = lgb.LGBMRegressor(objective="regression", n_estimators=400, learning_rate=0.05,
                                  num_leaves=31, min_child_samples=40, subsample=0.9,
                                  colsample_bytree=0.9, random_state=42, n_jobs=2, verbose=-1)
    final_p3b.fit(Fall, ball, categorical_feature=F_CAT)
else:  # month_mean: recompute month means on train+val combined
    _mo_all = np.concatenate([month_of(ftr)[okf_tr], month_of(fva)[okf_va]])
    _r_all = np.concatenate([ratio_tr[okf_tr], ratio_va[okf_va]])
    mm_all, gmean_all = month_mean_ratios(_mo_all, _r_all)
    final_p3b = {"kind": "month_mean", "month_mean_ratio": mm_all, "global_mean_ratio": gmean_all}

# ---------------------------------------------------------------- Predictions
# Inspections: dedupe to distinct (consumer_id, inspection_date) keys, keeping the
# row WITH location when a duplicate pair has one NULL-location row.
import csv
from datetime import date as _date
te_dates = te["inspection_date"].astype("datetime64[D]")
seen = {}
order = []
for i in range(len(te["consumer_id"])):
    key = (str(te["consumer_id"][i]), str(te_dates[i]))
    if key not in seen:
        seen[key] = i
        order.append(key)
    else:
        # keep the row that has a division (non-null location) if current lacks it
        j = seen[key]
        if te["division"][j] is None and te["division"][i] is not None:
            seen[key] = i
print(f"Test inspections: {len(te['consumer_id'])} rows -> {len(order)} distinct keys (guide: 10,133)")
idx = np.array([seen[k] for k in order])
Xte_dedup = Xte_m[idx]
pred_cls_te = final_clf.predict(Xte_dedup)
pred_labels = [CLASSES[int(c)] for c in pred_cls_te]
pred_amounts = None
if include_amount and final_reg_amt is not None:
    A_te = amt_features(Xte_dedup, pred_cls_te)
    pred_amounts = np.clip(np.expm1(final_reg_amt.predict(A_te)), 0, None)
    # FSMTR / NOIRR bills are always exactly 0 in train (see val rule above).
    pred_amounts = np.where(
        np.isin(pred_cls_te, [CLS2IDX["FSMTR"], CLS2IDX["NOIRR"]]), 0.0, pred_amounts)

insp_path = os.path.join(OUT, "predictions", "OneSpirit_S3_inspections_predictions.csv")
with open(insp_path, "w", newline="") as f:
    w = csv.writer(f)
    hdr = ["consumer_id", "inspection_date", "pred_irregularity"]
    if include_amount:
        hdr.append("pred_final_bill_amount_inr")
    w.writerow(hdr)
    for n, (cid, dstr) in enumerate(order):
        row = [cid, dstr, pred_labels[n]]
        if include_amount:
            row.append(f"{pred_amounts[n]:.2f}")
        w.writerow(row)

# Feeders: 1,514 rows, keys feeder_mask_id + month (first day, YYYY-MM-DD)
if p3b_kind == "month_mean":
    _mm = final_p3b["month_mean_ratio"]
    _gm = final_p3b["global_mean_ratio"]
    billed_te = np.array([_mm.get(int(m), _gm) for m in month_of(fte)]) * fte["input_energy_kwh"].astype(float)
elif p3b_kind == "ratio_lgbm":
    ratio_te = np.clip(final_p3b.predict(Fte_m), 0.05, 1.0)
    billed_te = ratio_te * fte["input_energy_kwh"].astype(float)
else:
    billed_te = np.expm1(final_p3b.predict(Fte_m))
billed_te = np.clip(billed_te, 0, None)
feed_path = os.path.join(OUT, "predictions", "OneSpirit_S3_feeders_predictions.csv")
fe_months = fte["month"].astype("datetime64[D]").astype(str)
with open(feed_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["feeder_mask_id", "month", "pred_billed_energy_kwh"])
    for i in range(len(fte["feeder_mask_id"])):
        w.writerow([str(fte["feeder_mask_id"][i]), str(fe_months[i]), f"{billed_te[i]:.2f}"])

# ---------------------------------------------------------------- Validate prediction files
def validate_csv(path, key_cols, n_expected):
    rows = list(csv.DictReader(open(path)))
    keys = [tuple(r[c] for c in key_cols) for r in rows]
    assert len(rows) == n_expected, f"{path}: {len(rows)} rows, expected {n_expected}"
    assert len(set(keys)) == len(keys), f"{path}: duplicate keys"
    return rows

insp_rows = validate_csv(insp_path, ["consumer_id", "inspection_date"], 10133)
assert all(r["pred_irregularity"] in CLASSES for r in insp_rows), "bad class label"
if include_amount:
    vals = [float(r["pred_final_bill_amount_inr"]) for r in insp_rows]
    assert all(np.isfinite(vals)) and min(vals) >= 0, "bad amount values"
feed_rows = validate_csv(feed_path, ["feeder_mask_id", "month"], 1514)
fvals = [float(r["pred_billed_energy_kwh"]) for r in feed_rows]
assert all(np.isfinite(fvals)) and min(fvals) > 0, "bad billed values"
# cross-check keys match test exactly
te_keys = set((str(te["consumer_id"][i]), str(te_dates[i])) for i in range(len(te["consumer_id"])))
file_keys = set((r["consumer_id"], r["inspection_date"]) for r in insp_rows)
assert te_keys == file_keys, "inspection keys mismatch test file"
fte_keys = set((str(fte["feeder_mask_id"][i]), str(fe_months[i])) for i in range(len(fte["feeder_mask_id"])))
ffile_keys = set((r["feeder_mask_id"], r["month"]) for r in feed_rows)
assert fte_keys == ffile_keys, "feeder keys mismatch test file"
print("Prediction files validated: keys match test exactly, no dupes, no NaNs, labels valid.")

# predicted class distribution (test)
from collections import Counter
print("Test predicted class distribution:", Counter(pred_labels))
print(f"Test billed predictions: min={min(fvals):.0f} median={float(np.median(fvals)):.0f} max={max(fvals):.0f}")
if include_amount:
    print(f"Test amount predictions: min={min(vals):.0f} median={float(np.median(vals)):.0f} max={max(vals):.0f}")

# ---------------------------------------------------------------- Save models + metrics
with open(os.path.join(OUT, "models", "p3a_classifier.pkl"), "wb") as f:
    pickle.dump({"model": final_clf, "classes": CLASSES, "feature_order": FEAT_ORDER,
                 "cat_idx": CAT_IDX, "encodings": enc, "config": best_name}, f)
if include_amount and final_reg_amt is not None:
    with open(os.path.join(OUT, "models", "p3a_amount_regressor.pkl"), "wb") as f:
        pickle.dump({"model": final_reg_amt, "target": "final_net_bill_amoun",
                     "feature_order": FEAT_ORDER + ["pred_class"], "cat_idx": CAT_IDX,
                     "encodings": enc}, f)
with open(os.path.join(OUT, "models", "p3b_regressor.pkl"), "wb") as f:
    if p3b_kind == "month_mean":
        pickle.dump({"model": final_p3b, "kind": "month_mean",
                     "feature_order": ["month"], "note": "billed = input * month-mean billed/input ratio"}, f)
    else:
        pickle.dump({"model": final_p3b, "kind": "ratio_lgbm" if p3b_kind == "ratio_lgbm" else "direct_log",
                     "feature_order": F_ORDER, "cat_idx": F_CAT,
                     "encodings": fenc}, f)

metrics = {
    "p3a_classifier": {"best_config": best_name, "val_macro_f1": round(best_mf1, 4),
                       "val_accuracy": round(best_acc, 4),
                       "val_per_class_f1": {c: round(float(v), 4) for c, v in zip(CLASSES, per_class_f1)},
                       "baseline_macro_f1": 0.239, "beats_baseline": bool(best_mf1 > 0.239)},
    "p3a_amount": {"included": bool(include_amount), "target": "final_net_bill_amoun",
                   "val_wape_model": round(wape_model, 4), "val_mae_model": round(mae_model, 1),
                   "val_wape_median_baseline": round(wape_med, 4), "val_mae_median_baseline": round(mae_med, 1),
                   "zero_amount_rule": "FSMTR/NOIRR predictions set to 0 (always exactly 0 in train)"},
    "p3b": {"model": p3b_kind,
            "val_wape_ratio_lgbm": round(wape_ratio, 4), "val_loss_mae_ratio_lgbm": round(lmae_ratio, 2),
            "val_wape_direct_lgbm": round(wape_direct, 4), "val_loss_mae_direct_lgbm": round(lmae_direct, 2),
            "val_wape_month_mean": round(wape_mm, 4), "val_loss_mae_month_mean": round(lmae_mm, 2),
            "val_wape_baseline_x0.681": round(base_wape, 4), "val_loss_mae_baseline": round(base_lmae, 2),
            "beats_baseline_wape": bool(min(wape_ratio, wape_direct, wape_mm) < base_wape)},
    "prediction_files": {
        "inspections": {"file": "OneSpirit_S3_inspections_predictions.csv", "rows": 10133,
                        "test_rows": 10140, "dedup_note": "7 duplicate (consumer_id, inspection_date) keys collapsed; for key 0ffb686c9297/2025-10-24 the row with location was kept over the all-NULL-location row",
                        "amount_included": bool(include_amount)},
        "feeders": {"file": "OneSpirit_S3_feeders_predictions.csv", "rows": 1514}},
    "features_used": {
        "p3a": FEAT_ORDER,
        "p3b": (["month (calendar month)", "input_energy_kwh (as multiplier)"] if p3b_kind == "month_mean"
                else F_ORDER),
        "leakage_note": "Only columns present in the test files were used as features. Withheld columns (irregularity, assessment amounts/units, load, supply status, categories, purpose, consumer type, billed/collected amounts) were never features. consumer_id used only as a key."},
}
with open(os.path.join(OUT, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))
print("DONE")

