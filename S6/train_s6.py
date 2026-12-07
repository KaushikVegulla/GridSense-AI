#!/usr/bin/env python3
"""Stage 2 — Problem 6 (Consumer Grievance Intelligence) first models. Team One Spirit (solo, Kaushik).

LEAKAGE RULE (enforced throughout): only features present in the test files may be
used. Test keeps ONLY complaint_id, complaint_date, complaint_time, source,
circle_name, division_name, sub_division_name, section_name, segment_rural_urban,
category. Type, sub-type, status, completion date/time and resolving office are
WITHHELD and are never used as features. complaint_id is used only as a
prediction-file key (surrogate ordered by date/time — no signal), never as a feature.

Models:
  P6-type — complaint-type classifier (7 classes), LightGBM.
  P6-office — resolving-office classifier (3 classes). Office is a deterministic
    function of type in train AND val (Billing Matters/Meter Reading -> Billing
    Group; Meter Management -> Meter Management Group; rest -> Section Office),
    so the office prediction is the mapping of the predicted type; a direct
    classifier is also trained for comparison.
  P6-res — resolution-hours regression (optional pred_resolution_hours), LightGBM
    on log1p(hours), with the classifier's PREDICTED type as a feature.

Validation: train on train split, evaluate on val split. Final test predictions
come from models refit on train+val with the chosen hyperparameters.
"""
import os, json, pickle, csv
import numpy as np
import duckdb
import lightgbm as lgb
from sklearn.metrics import f1_score, accuracy_score, classification_report, recall_score

BASE = os.path.expanduser("~/workspace/goals/odisha-energy-innovation-hackathon-2027-registration/files")
DATA = os.path.join(BASE, "datasets/S6/statement_6")
OUT = os.path.join(BASE, "stage2/S6")
os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
os.makedirs(os.path.join(OUT, "predictions"), exist_ok=True)

TYPE_CLASSES = ["No Power Supply-Individual", "No Power Supply-Area", "Supply Issues",
                "Meter Management", "Billing Matters", "Emergency", "Meter Reading"]
TYPE2IDX = {c: i for i, c in enumerate(TYPE_CLASSES)}
OFFICE_CLASSES = ["Section Office", "Meter Management Group", "Billing Group"]
OFF2IDX = {c: i for i, c in enumerate(OFFICE_CLASSES)}
TYPE_TO_OFFICE = {
    "No Power Supply-Individual": "Section Office",
    "No Power Supply-Area": "Section Office",
    "Supply Issues": "Section Office",
    "Meter Management": "Meter Management Group",
    "Billing Matters": "Billing Group",
    "Emergency": "Section Office",
    "Meter Reading": "Billing Group",
}
OFFICE_FROM_TYPE_IDX = np.array([OFF2IDX[TYPE_TO_OFFICE[c]] for c in TYPE_CLASSES])

con = duckdb.connect()

# ---------------------------------------------------------------- helpers
def q(sql):
    d = con.execute(sql).fetchnumpy()
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ma.MaskedArray):
            if v.dtype == object:
                out[k] = np.array([None if m else x for x, m in zip(v.data, np.ma.getmaskarray(v))], dtype=object)
            elif np.issubdtype(v.dtype, np.datetime64):
                out[k] = v.filled(np.datetime64("NaT"))
            else:
                out[k] = v.filled(np.nan)
        else:
            out[k] = v
    return out

def encode_fit(values):
    cats = {}
    codes = np.empty(len(values), dtype=np.int32)
    for i, v in enumerate(values):
        v = "__MISSING__" if v is None else str(v)
        if v not in cats:
            cats[v] = len(cats)
        codes[i] = cats[v]
    return codes, cats

def encode_apply(values, cats):
    unk = len(cats)
    return np.array([cats.get("__MISSING__" if v is None else str(v), unk) for v in values], dtype=np.int32)

# ---------------------------------------------------------------- load
COLS = ("complaint_id, complaint_date, complaint_time, source, circle_name, "
        "division_name, sub_division_name, section_name, segment_rural_urban, category, "
        "complaint_type, office_that_resolved_it, completion_by_date, completion_time")

def load(split):
    return q(f"SELECT {COLS} FROM read_parquet('{DATA}/{split}/complaints.parquet')")

tr = load("train")
va = load("val")
te = q("SELECT complaint_id, complaint_date, complaint_time, source, circle_name, "
       "division_name, sub_division_name, section_name, segment_rural_urban, category "
       f"FROM read_parquet('{DATA}/test/complaints.parquet')")
print(f"rows: train {len(tr['complaint_id'])} val {len(va['complaint_id'])} test {len(te['complaint_id'])}")
print(f"test complaint_id unique: {len(set(te['complaint_id']))}")

# ---------------------------------------------------------------- features
CAT_COLS = ["source", "circle_name", "division_name", "sub_division_name",
            "section_name", "segment_rural_urban", "category"]

def time_feats(d):
    dt = d["complaint_date"].astype("datetime64[D]")
    dates = dt.astype(int)
    ref = np.datetime64("2025-04-01").astype("datetime64[D]").astype(int)
    months = (dt.astype("datetime64[M]").astype(int) % 12) + 1
    years = dt.astype("datetime64[Y]").astype(int) + 1970
    days = dt.astype(int)
    # dom = days since the first day of this month + 1. (The old formula
    # subtracted *months* since epoch from *days* since epoch and gave
    # ~19700 instead of 1-31.)
    month_start_days = dt.astype("datetime64[M]").astype("datetime64[D]").astype(int)
    dom = days - month_start_days + 1
    dow = (days + 3) % 7  # 1970-01-01 was Thursday; (days+3)%7 -> Mon=0
    tstr = np.array([str(x) if x is not None else "00:00:00" for x in d["complaint_time"]])
    hour = np.array([int(s[0:2]) for s in tstr], dtype=np.float64)
    minute = np.array([int(s[3:5]) for s in tstr], dtype=np.float64)
    return {
        "days_since_start": (dates - ref).astype(np.float64),
        "month": months.astype(np.float64),
        "year": years.astype(np.float64),
        "dom": dom.astype(np.float64),
        "dow": dow.astype(np.float64),
        "hour": hour,
        "minute": minute,
        "is_weekend": (dow >= 5).astype(np.float64),
    }

def build_features(d, enc=None, fit=False):
    feats = time_feats(d)
    cats = {}
    if fit:
        for c in CAT_COLS:
            codes, mapping = encode_fit(d[c])
            feats[c] = codes
            cats[c] = mapping
        return feats, cats
    for c in CAT_COLS:
        feats[c] = encode_apply(d[c], enc[c])
    return feats, enc

Ftr, enc = build_features(tr, fit=True)
Fva, _ = build_features(va, enc=enc)
Fte, _ = build_features(te, enc=enc)
FEAT_ORDER = CAT_COLS + ["days_since_start", "month", "year", "dom", "dow",
                         "hour", "minute", "is_weekend"]
CAT_IDX = list(range(len(CAT_COLS)))

def stack(feats):
    return np.column_stack([feats[k] for k in FEAT_ORDER])

Xtr_m, Xva_m, Xte_m = stack(Ftr), stack(Fva), stack(Fte)
ytr = np.array([TYPE2IDX.get(v, -1) for v in tr["complaint_type"]])
yva = np.array([TYPE2IDX.get(v, -1) for v in va["complaint_type"]])
otr = np.array([OFF2IDX.get(v, -1) for v in tr["office_that_resolved_it"]])
ova = np.array([OFF2IDX.get(v, -1) for v in va["office_that_resolved_it"]])
print(f"targets: train NULL type {(ytr < 0).sum()}, val NULL type {(yva < 0).sum()}; "
      f"train NULL office {(otr < 0).sum()}, val NULL office {(ova < 0).sum()}")
keep_tr = (ytr >= 0) & (otr >= 0)
keep_va = (yva >= 0) & (ova >= 0)

def macro_f1(y, p):
    return float(f1_score(y, p, average="macro", zero_division=0))

# ---------------------------------------------------------------- baselines (reproduce on val, train-derived rules)
def mode_per_channel(train_d, train_y, eval_d):
    from collections import Counter, defaultdict
    best = {}
    groups = defaultdict(Counter)
    for ch, y in zip(train_d["source"], train_y):
        groups[ch][y] += 1
    for ch, cnt in groups.items():
        best[ch] = cnt.most_common(1)[0][0]
    global_mode = Counter(train_y).most_common(1)[0][0]
    return np.array([best.get(ch, global_mode) for ch in eval_d["source"]])

# Filter the dataframe FIRST, then zip: zipping the full frame against
# filtered targets silently misaligns if any target is NULL.
tr_f = {k: v[keep_tr] for k, v in tr.items()}
base_type_va = mode_per_channel(tr_f, ytr[keep_tr], va)
base_off_va = mode_per_channel(tr_f, otr[keep_tr], va)
print(f"BASELINE val: type macro-F1={macro_f1(yva[keep_va], base_type_va):.4f} "
      f"(guide ~0.29) | office macro-F1={macro_f1(ova[keep_va], base_off_va):.4f} "
      f"(guide ~0.63) | Emergency recall={recall_score(yva[keep_va], base_type_va, labels=[TYPE2IDX['Emergency']], average='macro', zero_division=0):.4f}")

# ---------------------------------------------------------------- P6-type classifier sweep
results = {}
for name, cw, leaves in [
    ("balanced_leaves31", "balanced", 31),
    ("balanced_leaves63", "balanced", 63),
    ("balanced_leaves15", "balanced", 15),
    ("none_leaves31", None, 31),
    ("sqrt_leaves31", "sqrt_balanced", 31),
    ("sqrt_leaves63", "sqrt_balanced", 63),
]:
    if cw == "sqrt_balanced":
        counts = np.bincount(ytr[keep_tr], minlength=7).astype(float)
        w = 1.0 / np.sqrt(counts)
        sample_weight = w[ytr[keep_tr]]
        cw_arg = None
    else:
        sample_weight, cw_arg = None, cw
    clf = lgb.LGBMClassifier(objective="multiclass", num_class=7, n_estimators=400,
                             learning_rate=0.05, num_leaves=leaves, class_weight=cw_arg,
                             min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                             random_state=42, n_jobs=2, verbose=-1)
    clf.fit(Xtr_m[keep_tr], ytr[keep_tr], sample_weight=sample_weight,
            categorical_feature=CAT_IDX)
    pred = clf.predict(Xva_m[keep_va])
    mf1 = macro_f1(yva[keep_va], pred)
    acc = float(accuracy_score(yva[keep_va], pred))
    em_rec = float(recall_score(yva[keep_va], pred, labels=[TYPE2IDX["Emergency"]],
                                average="macro", zero_division=0))
    results[name] = (mf1, acc, em_rec, clf)
    print(f"P6-type {name}: val macro-F1={mf1:.4f} acc={acc:.4f} Emergency recall={em_rec:.4f} (baseline macro-F1 0.297)")

best_name = max(results, key=lambda k: results[k][0])
best_mf1, best_acc, best_em, best_clf = results[best_name]
print(f"P6-type BEST: {best_name} macro-F1={best_mf1:.4f} acc={best_acc:.4f} Emergency recall={best_em:.4f}")
pred_best_va = best_clf.predict(Xva_m[keep_va])
print(classification_report(yva[keep_va], pred_best_va, target_names=TYPE_CLASSES, zero_division=0))
per_class_f1 = f1_score(yva[keep_va], pred_best_va, average=None, zero_division=0)
per_class_rec = recall_score(yva[keep_va], pred_best_va, average=None, zero_division=0)

# ---------------------------------------------------------------- P6-office: direct classifier vs type->office mapping
off_results = {}
for name, cw, leaves in [("balanced_leaves31", "balanced", 31), ("sqrt_leaves31", "sqrt_balanced", 31)]:
    if cw == "sqrt_balanced":
        counts = np.bincount(otr[keep_tr], minlength=3).astype(float)
        sw = (1.0 / np.sqrt(counts))[otr[keep_tr]]
        cw_arg = None
    else:
        sw, cw_arg = None, cw
    oclf = lgb.LGBMClassifier(objective="multiclass", num_class=3, n_estimators=400,
                              learning_rate=0.05, num_leaves=leaves, class_weight=cw_arg,
                              min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                              random_state=42, n_jobs=2, verbose=-1)
    oclf.fit(Xtr_m[keep_tr], otr[keep_tr], sample_weight=sw, categorical_feature=CAT_IDX)
    opred = oclf.predict(Xva_m[keep_va])
    mf1 = macro_f1(ova[keep_va], opred)
    off_results[name] = (mf1, oclf)
    print(f"P6-office direct {name}: val macro-F1={mf1:.4f}")

# office via predicted type (deterministic mapping, verified on train AND val)
mapped_off_va = OFFICE_FROM_TYPE_IDX[pred_best_va]
mf1_mapped = macro_f1(ova[keep_va], mapped_off_va)
print(f"P6-office via predicted type: val macro-F1={mf1_mapped:.4f}")
# oracle check: mapping from TRUE type (upper bound of the mapping route)
oracle_off_va = OFFICE_FROM_TYPE_IDX[yva[keep_va]]
print(f"P6-office mapping from TRUE type (oracle): val macro-F1={macro_f1(ova[keep_va], oracle_off_va):.4f}")
best_off_name = max(off_results, key=lambda k: off_results[k][0])
office_use_mapping = mf1_mapped >= off_results[best_off_name][0]
print(f"P6-office chosen route: {'type->office mapping' if office_use_mapping else 'direct ' + best_off_name}")

# ---------------------------------------------------------------- upgrade experiment: smoothed target encoding
# Per-section / per-channel / per-division class-rate features, computed on TRAIN only
# for validation. If val macro-F1 improves, the final model uses the same encoding
# refit on train+val.
def te_rates(values, y, n_classes, alpha, prior):
    """Smoothed class rates per category value. Returns dict value -> rate vector."""
    from collections import defaultdict
    counts = defaultdict(lambda: np.zeros(n_classes))
    totals = defaultdict(int)
    for v, yi in zip(values, y):
        counts[v][yi] += 1
        totals[v] += 1
    out = {}
    for v, c in counts.items():
        out[v] = (c + alpha * prior) / (totals[v] + alpha)
    return out

def te_apply(values, rates, prior):
    return np.array([rates.get(v, prior) for v in values], dtype=np.float64)

prior_type = np.bincount(ytr[keep_tr], minlength=7) / keep_tr.sum()
te_cols = ["section_name", "source", "division_name"]
te_maps = {}
te_feats_tr, te_feats_va = {}, {}
for col in te_cols:
    m = te_rates(tr[col][keep_tr], ytr[keep_tr], 7, alpha=50.0, prior=prior_type)
    te_maps[col] = m
    te_feats_tr[col] = te_apply(tr[col], m, prior_type)
    te_feats_va[col] = te_apply(va[col], m, prior_type)

Xtr_te = np.hstack([Xtr_m] + [te_feats_tr[c] for c in te_cols])
Xva_te = np.hstack([Xva_m] + [te_feats_va[c] for c in te_cols])
cw_b, leaves_b = {"balanced_leaves31": ("balanced", 31), "balanced_leaves63": ("balanced", 63),
                  "balanced_leaves15": ("balanced", 15), "none_leaves31": (None, 31),
                  "sqrt_leaves31": ("sqrt_balanced", 31),
                  "sqrt_leaves63": ("sqrt_balanced", 63)}[best_name]
if cw_b == "sqrt_balanced":
    counts = np.bincount(ytr[keep_tr], minlength=7).astype(float)
    sw_te = (1.0 / np.sqrt(counts))[ytr[keep_tr]]
    cw_te = None
else:
    sw_te, cw_te = None, cw_b
clf_te = lgb.LGBMClassifier(objective="multiclass", num_class=7, n_estimators=400,
                            learning_rate=0.05, num_leaves=leaves_b, class_weight=cw_te,
                            min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                            random_state=42, n_jobs=2, verbose=-1)
clf_te.fit(Xtr_te[keep_tr], ytr[keep_tr], sample_weight=sw_te, categorical_feature=CAT_IDX)
pred_te_va = clf_te.predict(Xva_te[keep_va])
mf1_te = macro_f1(yva[keep_va], pred_te_va)
em_te = float(recall_score(yva[keep_va], pred_te_va, labels=[TYPE2IDX["Emergency"]],
                           average="macro", zero_division=0))
print(f"P6-type +target-encoding ({best_name} config): val macro-F1={mf1_te:.4f} Emergency recall={em_te:.4f}")
use_te = mf1_te > best_mf1 + 0.002
print(f"P6-type use target encoding in final model: {use_te} (improvement {mf1_te - best_mf1:+.4f})")

# ---------------------------------------------------------------- P6-res: resolution-hours regression (optional)
def hours_between(d):
    """(completion datetime - complaint datetime) in hours.

    Rows whose completion date (or complaint date) is NaT are dropped
    BEFORE any arithmetic: NaT as an int is int64-min, and subtracting
    it overflows int64 and wraps to a huge positive number (that bug
    once gave a train mean of ~1.8e16 hours). Returns NaN for dropped
    rows so the result stays aligned with the input rows; callers use
    np.isfinite() to keep only the valid ones.
    """
    comp_date = d["completion_by_date"].astype("datetime64[D]")
    start_date = d["complaint_date"].astype("datetime64[D]")
    valid = ~np.isnat(comp_date) & ~np.isnat(start_date)
    hours = np.full(len(comp_date), np.nan, dtype=np.float64)
    if valid.any():
        comp_day = comp_date[valid].astype(np.float64)
        start_day = start_date[valid].astype(np.float64)
        comp_time = np.array([str(x) if x is not None else "00:00:00"
                              for x in d["completion_time"]])[valid]
        start_time = np.array([str(x) if x is not None else "00:00:00"
                               for x in d["complaint_time"]])[valid]
        # parse HH:MM:SS -> fractional hours
        comp_h = np.array([int(s[0:2]) + int(s[3:5]) / 60.0 + int(s[6:8]) / 3600.0
                           for s in comp_time])
        start_h = np.array([int(s[0:2]) + int(s[3:5]) / 60.0 + int(s[6:8]) / 3600.0
                            for s in start_time])
        hours[valid] = (comp_day - start_day) * 24.0 + (comp_h - start_h)
    return hours

hrs_tr = hours_between(tr)
hrs_va = hours_between(va)
print(f"resolution hours: train median={float(np.nanmedian(hrs_tr)):.1f} mean={float(np.nanmean(hrs_tr)):.1f} "
      f"neg={(hrs_tr < 0).sum()} missing={int(np.isnan(hrs_tr).sum())} | "
      f"val median={float(np.nanmedian(hrs_va)):.1f} neg={(hrs_va < 0).sum()} missing={int(np.isnan(hrs_va).sum())}")
hrs_tr_c = np.clip(hrs_tr, 0, None)
hrs_va_c = np.clip(hrs_va, 0, None)
ok_r_tr = keep_tr & np.isfinite(hrs_tr_c)
ok_r_va = keep_va & np.isfinite(hrs_va_c)

# baseline: per-type median from train
from collections import defaultdict
med_by_type = {}
for ci in range(7):
    med_by_type[ci] = float(np.median(hrs_tr_c[ok_r_tr & (ytr == ci)]))
# baseline uses only rows with a finite resolution time, matching
# the rows the model is evaluated on (ok_r_va, not all kept rows).
base_res_va = np.array([med_by_type[int(y)] for y in yva[ok_r_va]])
mae_base = float(np.mean(np.abs(hrs_va_c[ok_r_va] - base_res_va)))
print(f"P6-res val baseline (per-type median): MAE={mae_base:.2f} h")

# model: same features + PREDICTED type (never true type — withheld in test)
pred_cls_tr = best_clf.predict(Xtr_m[ok_r_tr])
pred_cls_va = best_clf.predict(Xva_m[ok_r_va])
R_tr = np.hstack([Xtr_m[ok_r_tr], pred_cls_tr.reshape(-1, 1).astype(np.float64)])
R_va = np.hstack([Xva_m[ok_r_va], pred_cls_va.reshape(-1, 1).astype(np.float64)])
reg_res = lgb.LGBMRegressor(objective="regression", n_estimators=400, learning_rate=0.05,
                            num_leaves=31, min_child_samples=40, subsample=0.9,
                            colsample_bytree=0.9, random_state=42, n_jobs=2, verbose=-1)
reg_res.fit(R_tr, np.log1p(hrs_tr_c[ok_r_tr]), categorical_feature=CAT_IDX)
pred_res_va = np.clip(np.expm1(reg_res.predict(R_va)), 0, None)
mae_model = float(np.mean(np.abs(hrs_va_c[ok_r_va] - pred_res_va)))
print(f"P6-res val model: MAE={mae_model:.2f} h (baseline {mae_base:.2f} h)")
include_res = mae_model < mae_base * 0.97
print(f"P6-res include pred_resolution_hours: {include_res}")

# ---------------------------------------------------------------- Refit on train+val, predict test
print("Refitting final models on train+val...")
yall = np.concatenate([ytr[keep_tr], yva[keep_va]])
oall = np.concatenate([otr[keep_tr], ova[keep_va]])
Xall = np.vstack([Xtr_m[keep_tr], Xva_m[keep_va]])
if cw_b == "sqrt_balanced":
    counts = np.bincount(yall, minlength=7).astype(float)
    sw_all = (1.0 / np.sqrt(counts))[yall]
    cw_all = None
else:
    sw_all, cw_all = None, cw_b

if use_te:
    # refit target-encoding maps on train+val, rebuild combined features
    yall_full = np.concatenate([ytr, yva])
    dall = {c: np.concatenate([tr[c], va[c]]) for c in CAT_COLS}
    keep_all = np.concatenate([keep_tr, keep_va])
    te_maps_all = {}
    te_all = {}
    for col in te_cols:
        m = te_rates(dall[col][keep_all], yall_full[keep_all], 7, alpha=50.0, prior=prior_type)
        te_maps_all[col] = m
        te_all[col] = te_apply(dall[col], m, prior_type)
    Xall_te = np.hstack([Xall] + [te_all[c][keep_all] for c in te_cols])
    Xte_te = np.hstack([Xte_m] + [te_apply(te[c], te_maps_all[c], prior_type) for c in te_cols])
    final_clf = lgb.LGBMClassifier(objective="multiclass", num_class=7, n_estimators=400,
                                   learning_rate=0.05, num_leaves=leaves_b, class_weight=cw_all,
                                   min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                                   random_state=42, n_jobs=2, verbose=-1)
    final_clf.fit(Xall_te, yall, sample_weight=sw_all, categorical_feature=CAT_IDX)
    Xte_final = Xte_te
else:
    final_clf = lgb.LGBMClassifier(objective="multiclass", num_class=7, n_estimators=400,
                                   learning_rate=0.05, num_leaves=leaves_b, class_weight=cw_all,
                                   min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                                   random_state=42, n_jobs=2, verbose=-1)
    final_clf.fit(Xall, yall, sample_weight=sw_all, categorical_feature=CAT_IDX)
    Xte_final = Xte_m

# direct office classifier refit (only used if the mapping route loses)
final_off_clf = None
if not office_use_mapping:
    ocw, oleaves = {"balanced_leaves31": ("balanced", 31),
                    "sqrt_leaves31": ("sqrt_balanced", 31)}[best_off_name]
    if ocw == "sqrt_balanced":
        oc = np.bincount(oall, minlength=3).astype(float)
        osw = (1.0 / np.sqrt(oc))[oall]
        ocw_arg = None
    else:
        osw, ocw_arg = None, ocw
    final_off_clf = lgb.LGBMClassifier(objective="multiclass", num_class=3, n_estimators=400,
                                       learning_rate=0.05, num_leaves=oleaves, class_weight=ocw_arg,
                                       min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                                       random_state=42, n_jobs=2, verbose=-1)
    final_off_clf.fit(Xall, oall, sample_weight=osw, categorical_feature=CAT_IDX)

# resolution regressor refit on train+val (only if included).
# NOTE: the regressor is trained on BASE features + predicted type only (the same
# layout as the val experiment), even if the type classifier uses target encoding.
final_reg_res = None
if include_res:
    idx_tr = np.where(ok_r_tr)[0]
    idx_va = np.where(ok_r_va)[0]
    base_rows = np.vstack([Xtr_m[idx_tr], Xva_m[idx_va]])
    hall = np.concatenate([hrs_tr_c[ok_r_tr], hrs_va_c[ok_r_va]])
    pred_cls_all = final_clf.predict(
        np.hstack([base_rows] + [te_all[c][np.concatenate([idx_tr, len(tr["complaint_id"]) + idx_va])]
                                 for c in te_cols]) if use_te else base_rows)
    Rall = np.hstack([base_rows, pred_cls_all.reshape(-1, 1).astype(np.float64)])
    final_reg_res = lgb.LGBMRegressor(objective="regression", n_estimators=400, learning_rate=0.05,
                                      num_leaves=31, min_child_samples=40, subsample=0.9,
                                      colsample_bytree=0.9, random_state=42, n_jobs=2, verbose=-1)
    final_reg_res.fit(Rall, np.log1p(hall), categorical_feature=CAT_IDX)

# ---------------------------------------------------------------- Predictions on test
pred_type_te = final_clf.predict(Xte_final)
pred_labels = [TYPE_CLASSES[int(c)] for c in pred_type_te]
if office_use_mapping:
    pred_off_te = OFFICE_FROM_TYPE_IDX[pred_type_te]
else:
    pred_off_te = final_off_clf.predict(Xte_m)
pred_off_labels = [OFFICE_CLASSES[int(c)] for c in pred_off_te]
pred_res_te = None
if include_res and final_reg_res is not None:
    # regressor was trained on BASE features + predicted type (see refit note above)
    Rte = np.hstack([Xte_m, pred_type_te.reshape(-1, 1).astype(np.float64)])
    pred_res_te = np.clip(np.expm1(final_reg_res.predict(Rte)), 0, None)

pred_path = os.path.join(OUT, "predictions", "OneSpirit_S6_predictions.csv")
with open(pred_path, "w", newline="") as f:
    w = csv.writer(f)
    hdr = ["complaint_id", "pred_complaint_type", "pred_office"]
    if include_res:
        hdr.append("pred_resolution_hours")
    w.writerow(hdr)
    for i in range(len(te["complaint_id"])):
        row = [str(te["complaint_id"][i]), pred_labels[i], pred_off_labels[i]]
        if include_res:
            row.append(f"{pred_res_te[i]:.2f}")
        w.writerow(row)

# ---------------------------------------------------------------- Validate prediction file
rows = list(csv.DictReader(open(pred_path)))
assert len(rows) == 122466, f"{pred_path}: {len(rows)} rows, expected 122466"
ids = [r["complaint_id"] for r in rows]
assert len(set(ids)) == len(ids), "duplicate complaint_ids in predictions"
assert set(ids) == set(str(x) for x in te["complaint_id"]), "prediction keys mismatch test file"
assert all(r["pred_complaint_type"] in TYPE_CLASSES for r in rows), "bad type label"
assert all(r["pred_office"] in OFFICE_CLASSES for r in rows), "bad office label"
assert all(r["pred_complaint_type"] and r["pred_office"] for r in rows), "empty prediction"
if include_res:
    vals = [float(r["pred_resolution_hours"]) for r in rows]
    assert all(np.isfinite(vals)) and min(vals) >= 0, "bad resolution values"
print("Prediction file validated: 122,466 rows, keys match test exactly, no dupes, no NaNs, labels valid.")
from collections import Counter
print("Test predicted type distribution:", Counter(pred_labels))
print("Test predicted office distribution:", Counter(pred_off_labels))
if include_res:
    print(f"Test resolution predictions: min={min(vals):.1f} median={float(np.median(vals)):.1f} max={max(vals):.1f}")

# ---------------------------------------------------------------- Save models + metrics
with open(os.path.join(OUT, "models", "p6_type_classifier.pkl"), "wb") as f:
    pickle.dump({"model": final_clf, "classes": TYPE_CLASSES, "feature_order": FEAT_ORDER,
                 "cat_idx": CAT_IDX, "encodings": enc, "config": best_name,
                 "use_target_encoding": bool(use_te),
                 "te_columns": te_cols if use_te else [],
                 "te_maps": te_maps_all if use_te else None,
                 "te_prior": prior_type if use_te else None}, f)
if not office_use_mapping and final_off_clf is not None:
    with open(os.path.join(OUT, "models", "p6_office_classifier.pkl"), "wb") as f:
        pickle.dump({"model": final_off_clf, "classes": OFFICE_CLASSES,
                     "feature_order": FEAT_ORDER, "cat_idx": CAT_IDX,
                     "encodings": enc, "config": best_off_name}, f)
with open(os.path.join(OUT, "models", "p6_office_mapping.pkl"), "wb") as f:
    pickle.dump({"mapping": TYPE_TO_OFFICE, "route": "type->office mapping" if office_use_mapping else "direct classifier",
                 "val_macro_f1_mapping": round(mf1_mapped, 4),
                 "val_macro_f1_direct_best": round(off_results[best_off_name][0], 4)}, f)
if include_res and final_reg_res is not None:
    with open(os.path.join(OUT, "models", "p6_resolution_regressor.pkl"), "wb") as f:
        pickle.dump({"model": final_reg_res, "target": "resolution_hours",
                     "feature_order": FEAT_ORDER + ["pred_type"], "cat_idx": CAT_IDX,
                     "encodings": enc, "per_type_median_hours": med_by_type}, f)

metrics = {
    "p6_type_classifier": {"best_config": best_name, "val_macro_f1": round(best_mf1, 4),
                           "val_accuracy": round(best_acc, 4),
                           "val_emergency_recall": round(best_em, 4),
                           "val_per_class_f1": {c: round(float(v), 4) for c, v in zip(TYPE_CLASSES, per_class_f1)},
                           "val_per_class_recall": {c: round(float(v), 4) for c, v in zip(TYPE_CLASSES, per_class_rec)},
                           "baseline_macro_f1": 0.297, "baseline_emergency_recall": 0.0,
                           "beats_baseline": bool(best_mf1 > 0.297),
                           "target_encoding": {"tried": True, "val_macro_f1": round(mf1_te, 4),
                                               "val_emergency_recall": round(em_te, 4),
                                               "used_in_final": bool(use_te)}},
    "p6_office": {"route": "type->office mapping" if office_use_mapping else "direct " + best_off_name,
                  "val_macro_f1_mapping": round(mf1_mapped, 4),
                  "val_macro_f1_direct_best": round(off_results[best_off_name][0], 4),
                  "val_macro_f1_direct_all": {k: round(v[0], 4) for k, v in off_results.items()},
                  "baseline_macro_f1": 0.655,
                  "beats_baseline": bool(max(mf1_mapped, off_results[best_off_name][0]) > 0.655),
                  "deterministic_note": "Office is a deterministic function of type in both train and val."},
    "p6_resolution": {"included": bool(include_res), "target": "resolution_hours",
                      "val_mae_model": round(mae_model, 2), "val_mae_per_type_median_baseline": round(mae_base, 2)},
    "prediction_file": {"file": "OneSpirit_S6_predictions.csv", "rows": 122466,
                        "test_rows": 122466, "resolution_included": bool(include_res)},
    "features_used": {"all": FEAT_ORDER,
                      "target_encoding_columns": te_cols if use_te else [],
                      "leakage_note": "Only columns present in the test file were used as features. Withheld columns (complaint_type, complaint_sub_type, complaint_status, completion dates/times, office_that_resolved_it) were never features. complaint_id used only as a key. Target-encoding maps were computed from train only for validation and from train+val for the final model."},
}
with open(os.path.join(OUT, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))
print("DONE")
