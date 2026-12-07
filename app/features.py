"""Feature builders for the trained P3 models.

These mirror the engineering in S3/train_s3.py EXACTLY (same date math,
same categorical encodings from the saved artifacts). A model only ever
sees features that exist in the test files — date + location for
inspections, month + feeder + input energy for feeders.

Raw input is the plain JSON the frontend sends; the encodings come from
the saved model artifact (artifact["encodings"]).
"""
import numpy as np

REF_DATE = np.datetime64("2025-04-01")


def _parse_date(value):
    """'YYYY-MM-DD' (or datetime) -> numpy datetime64[D]."""
    return np.datetime64(str(value)[:10], "D")


def _encode(values, cats):
    unk = len(cats)
    return np.array(
        [cats.get("__MISSING__" if v is None else str(v), unk) for v in values],
        dtype=np.int32,
    )


def insp_features(raw, encodings):
    """One inspection (raw dict) -> feature row in FEAT_ORDER.

    FEAT_ORDER: circle_name, division, sub_division, section,
    days_since_start, month, year, dom, dow.
    """
    dt = _parse_date(raw.get("inspection_date"))
    days = int(dt.astype(int))
    days_since_start = float(days - int(REF_DATE.astype(int)))
    month = int(dt.astype("datetime64[M]").astype(int) % 12) + 1
    year = int(dt.astype("datetime64[Y]").astype(int)) + 1970
    month_start_days = int(dt.astype("datetime64[M]").astype("datetime64[D]").astype(int))
    dom = days - month_start_days + 1  # day of month, 1-31
    dow = (days + 3) % 7  # 1970-01-01 was a Thursday; (days+3)%7 -> Mon=0
    row = [
        float(_encode([raw.get("circle_name")], encodings["circle_name"])[0]),
        float(_encode([raw.get("division")], encodings["division"])[0]),
        float(_encode([raw.get("sub_division")], encodings["sub_division"])[0]),
        float(_encode([raw.get("section")], encodings["section"])[0]),
        days_since_start,
        float(month),
        float(year),
        float(dom),
        float(dow),
    ]
    return np.array([row], dtype=np.float64)


def feed_features(raw, encodings):
    """One feeder-month (raw dict) -> feature row in F_ORDER.

    F_ORDER: log_input, input, month, year, feeder_name.
    """
    month_raw = str(raw.get("month"))[:7]  # 'YYYY-MM'
    dt = np.datetime64(month_raw, "M")
    month = int(dt.astype(int) % 12) + 1
    year = int(dt.astype("datetime64[Y]").astype(int)) + 1970
    inp = float(raw.get("input_energy_kwh"))
    row = [
        float(np.log(max(inp, 1.0))),
        inp,
        float(month),
        float(year),
        float(_encode([raw.get("feeder_name")], encodings["feeder_name"])[0]),
    ]
    return np.array([row], dtype=np.float64)


# ---------------------------------------------------------------- Problem 6
S6_CAT_COLS = ["source", "circle_name", "division_name", "sub_division_name",
               "section_name", "segment_rural_urban", "category"]
S6_FEAT_ORDER = S6_CAT_COLS + ["days_since_start", "month", "year", "dom", "dow",
                               "hour", "minute", "is_weekend"]
S6_TE_COLS = ["section_name", "source", "division_name"]


def _time_parts(value):
    """'HH:MM:SS' (or 'HH:MM' from an HTML time input) -> (hour, minute)."""
    s = str(value or "00:00:00")
    parts = s.split(":")
    while len(parts) < 3:
        parts.append("00")
    return int(parts[0]), int(parts[1])


def s6_features(raw, art):
    """One complaint (raw dict) -> (X_base, X_model) feature rows.

    X_base follows FEAT_ORDER in S6/train_s6.py exactly (categorical
    encodings from the artifact + time features). X_model is X_base
    plus the smoothed target-encoding columns when the artifact was
    trained with them (art["use_target_encoding"]). The resolution
    regressor is trained on X_base + predicted type only, so callers
    that need it must use X_base.
    """
    dt = _parse_date(raw.get("complaint_date"))
    days = int(dt.astype(int))
    days_since_start = float(days - int(REF_DATE.astype(int)))
    month = int(dt.astype("datetime64[M]").astype(int) % 12) + 1
    year = int(dt.astype("datetime64[Y]").astype(int)) + 1970
    month_start_days = int(dt.astype("datetime64[M]").astype("datetime64[D]").astype(int))
    dom = days - month_start_days + 1  # day of month, 1-31
    dow = (days + 3) % 7  # 1970-01-01 was a Thursday; (days+3)%7 -> Mon=0
    hour, minute = _time_parts(raw.get("complaint_time"))
    encodings = art["encodings"]
    row = [float(_encode([raw.get(c)], encodings[c])[0]) for c in S6_CAT_COLS]
    row += [days_since_start, float(month), float(year), float(dom), float(dow),
            float(hour), float(minute), 1.0 if dow >= 5 else 0.0]
    X_base = np.array([row], dtype=np.float64)
    if not art.get("use_target_encoding"):
        return X_base, X_base
    te_maps = art.get("te_maps") or {}
    prior = np.asarray(art.get("te_prior"), dtype=np.float64)
    te_parts = []
    for col in art.get("te_columns", S6_TE_COLS):
        rates = te_maps.get(col, {})
        v = raw.get(col)
        te_parts.append(np.asarray(rates.get(v, prior), dtype=np.float64).reshape(1, -1))
    X_model = np.hstack([X_base] + te_parts) if te_parts else X_base
    return X_base, X_model


# ---------------------------------------------------------------- Problem 1
S1_REF_DATE = np.datetime64("2025-10-01")
S1_FEAT_ORDER = ["meter_idx", "feeder_idx", "slot", "dow", "dom", "month", "days_since_start",
                 "lag1", "lag7", "lag28", "lag1_missing", "lag7_missing", "lag28_missing",
                 "prof_slot", "prof_slot_dow", "prof_meter"]


def _parse_dt(value):
    """'YYYY-MM-DDTHH:MM' (HTML datetime-local) or 'YYYY-MM-DD HH:MM:SS' -> datetime64[s]."""
    return np.datetime64(str(value).replace("T", " ")[:19], "s")


def s1_features(raw, art):
    """One 15-min interval (raw dict) -> feature row in art["feature_order"].

    Mirrors S1/train_s1.py assemble() exactly: calendar from the timestamp,
    meter/feeder categoricals from the artifact encodings, lag values from the
    request when provided (lag1_kwh / lag7_kwh / lag28_kwh) else the meter's
    slot-profile median, and profile features from the artifact's profile
    tables (computed from train+val). Unknown meters fall back to the global
    median for all profile features.
    """
    dt = _parse_dt(raw.get("interval_end_time"))
    day = dt.astype("datetime64[D]")
    days = int(day.astype(int))
    secs = int((dt - day).astype("timedelta64[s]").astype(int))
    slot = (secs // 900) % 96
    dow = (days + 3) % 7  # 1970-01-01 was a Thursday; (days+3)%7 -> Mon=0
    month_start_days = int(day.astype("datetime64[M]").astype("datetime64[D]").astype(int))
    dom = days - month_start_days + 1
    month = int(day.astype("datetime64[M]").astype(int) % 12) + 1
    days_since_start = float(days - int(S1_REF_DATE.astype(int)))
    enc = art["encodings"]
    meter_code = raw.get("meter_code")
    meter_idx = enc["meter_code"].get(str(meter_code), len(enc["meter_code"]))
    feeder_id = art.get("meter_to_feeder", {}).get(str(meter_code))
    feeder_idx = enc["feeder_mask_id"].get(feeder_id, len(enc["feeder_mask_id"])) \
        if feeder_id is not None else len(enc["feeder_mask_id"])
    prof = art["profiles"]
    if meter_idx < len(prof["prof_slot"]):
        ps = float(prof["prof_slot"][meter_idx, slot])
        psd = float(prof["prof_slot_dow"][meter_idx, dow, slot])
        pm = float(prof["prof_meter"][meter_idx])
    else:
        g = float(prof["global_median"])
        ps, psd, pm = g, g, g
    lags, miss = [], []
    for key in ("lag1_kwh", "lag7_kwh", "lag28_kwh"):
        v = raw.get(key)
        try:
            fv = float(v) if v not in (None, "") else None
        except (TypeError, ValueError):
            fv = None
        if fv is None or not np.isfinite(fv):
            lags.append(ps)
            miss.append(1.0)
        else:
            lags.append(fv)
            miss.append(0.0)
    row = [float(meter_idx), float(feeder_idx), float(slot), float(dow), float(dom),
           float(month), days_since_start] + lags + miss + [ps, psd, pm]
    X = np.array([row], dtype=np.float64)
    return X[:, art["cols"]]
