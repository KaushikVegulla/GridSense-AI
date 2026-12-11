"""Prototype web app for the Odisha Energy Innovation Hackathon 2027 Stage 2.

One endpoint per problem. Each endpoint loads its model artifact from
stage2/<problem>/models/ IF it exists; if not, it returns an honest
"model not trained yet" response (HTTP 503) — never a fake prediction,
never a crash.

Trained artifacts and their formats (see S3/train_s3.py):
  S3/models/p3a_classifier.pkl        — dict {"model", "classes",
      "feature_order", "cat_idx", "encodings", "config"}; LightGBM
      multiclass on date + location features (built by app/features.py).
  S3/models/p3a_amount_regressor.pkl  — dict {"model", ...}; LightGBM on
      log1p(final bill amount), chained after the classifier's predicted
      class. Only used when it validated better than the median baseline.
  S3/models/p3b_regressor.pkl         — dict {"model", "kind",
      "feature_order", ...}; kind "direct_log" predicts log(billed
      energy), kind "ratio_lgbm" predicts billed/input ratio,
      kind "month_mean" holds {"month_mean_ratio", "global_mean_ratio"}
      and billed = input * month-mean ratio (no LightGBM, no encodings).
  S6/models/p6_type_classifier.pkl    — dict {"model", "classes",
      "feature_order", "cat_idx", "encodings", "config",
      "use_target_encoding", "te_columns", "te_maps", "te_prior"}.
  S6/models/p6_office_mapping.pkl     — dict {"mapping": type->office}.
  S6/models/p6_resolution_regressor.pkl — dict {"model", ...} on base
      features + predicted type; present only if it beat the
      per-type-median baseline on validation.
  S1/models/forecast_model.pkl        — dict {"model", "feature_order", "cols",
      "cat_idx", "encodings", "config", "target", "lag_mask_rate", "profiles",
      "meter_to_feeder"}; LightGBM regression on log1p(Int-kWh-I) with
      calendar + meter/feeder + lag (1/7/28d, fallback = slot profile) +
      profile features (built by app/features.s1_features, mirroring
      S1/train_s1.py). Lags come from the request when provided, else the
      meter's slot-profile median is used.
"""
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.features import feed_features, insp_features, s1_features, s6_features

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS = {
    "s3_inspections": BASE_DIR / "S3" / "models" / "p3a_classifier.pkl",
    "s3_amount": BASE_DIR / "S3" / "models" / "p3a_amount_regressor.pkl",
    "s3_feeders": BASE_DIR / "S3" / "models" / "p3b_regressor.pkl",
    "s6": BASE_DIR / "S6" / "models" / "p6_type_classifier.pkl",
    "s6_office": BASE_DIR / "S6" / "models" / "p6_office_mapping.pkl",
    "s6_office_clf": BASE_DIR / "S6" / "models" / "p6_office_classifier.pkl",
    "s6_res": BASE_DIR / "S6" / "models" / "p6_resolution_regressor.pkl",
    "s1": BASE_DIR / "S1" / "models" / "forecast_model.pkl",
}

app = FastAPI(title="One Spirit — Odisha Energy Hackathon Stage 2 (prototype)")

_artifact_cache = {}


def _load_artifact(key):
    """Load a model artifact once and cache it. A missing file is NOT
    cached: a model trained after the server started must load on the
    next call instead of 503-ing forever."""
    if key in _artifact_cache:
        return _artifact_cache[key]
    path = MODELS[key]
    if not path.exists():
        return None
    _artifact_cache[key] = joblib.load(path)
    return _artifact_cache[key]


def _not_trained(problem):
    return HTTPException(
        status_code=503,
        detail={
            "status": "not_trained",
            "problem": problem,
            "message": "Model not trained yet — the skeleton is ready, the model plugs in here once training finishes.",
        },
    )


class PredictRequest(BaseModel):
    # Plain feature values as the frontend sends them (dates, names, kWh).
    # app/features.py turns them into the model's numeric feature row.
    # Typed as Any so malformed bodies reach our validators and get a
    # short HTTP 400 instead of a framework 422 or a downstream 500.
    features: Any = None


@app.exception_handler(RequestValidationError)
async def _request_validation_error(request: Request,
                                    exc: RequestValidationError):
    """Missing/malformed JSON body -> short 400, never 422/500."""
    return JSONResponse(
        status_code=400,
        content={"detail": {"status": "error",
                            "message": "request body must be JSON with a "
                                       "features object"}})


# ---------------------------------------------------------------- validation
# Every predict endpoint validates BEFORE float()/datetime parsing or any
# model call. Missing or invalid required fields are HTTP 400 with a short
# JSON error. Unknown categories are allowed through (the encodings have
# an unknown bucket); missing required fields are not.

def _bad(message):
    return HTTPException(status_code=400,
                         detail={"status": "error", "message": message})


def _features(req):
    if not isinstance(req.features, dict):
        raise _bad("features object is required")
    return req.features


def _text(features, field):
    value = features.get(field)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise _bad(f"{field} is required")
    return str(value).strip()


def _date(features, field):
    value = _text(features, field)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise _bad(f"{field} must be a date (YYYY-MM-DD)")
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        raise _bad(f"{field} must be a valid date (YYYY-MM-DD)")
    return value


def _time(features, field):
    value = _text(features, field)
    if not re.fullmatch(r"\d{2}:\d{2}(:\d{2})?", value):
        raise _bad(f"{field} must be a time (HH:MM)")
    parts = [int(p) for p in value.split(":")]
    if parts[0] > 23 or parts[1] > 59 or (len(parts) > 2 and parts[2] > 59):
        raise _bad(f"{field} must be a valid time (HH:MM)")
    return value


def _month(features, field):
    value = _text(features, field)
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", value):
        raise _bad(f"{field} must be a month (YYYY-MM)")
    return value


def _positive_number(features, field):
    value = features.get(field)
    if isinstance(value, bool) or value is None or \
            (isinstance(value, str) and not value.strip()):
        raise _bad(f"{field} is required")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise _bad(f"{field} must be a number")
    if not math.isfinite(number):
        raise _bad(f"{field} must be a finite number")
    if number <= 0:
        raise _bad(f"{field} must be greater than zero")
    return number


def _optional_lag(features, field):
    """Blank lags are valid (slot-profile fallback); present lags must be
    finite numbers >= 0."""
    value = features.get(field)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise _bad(f"{field} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise _bad(f"{field} must be a number")
    if not math.isfinite(number) or number < 0:
        raise _bad(f"{field} must be zero or more")
    return number


def _datetime(features, field):
    value = _text(features, field)
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
                "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            datetime.strptime(value, fmt)
            return value
        except ValueError:
            continue
    raise _bad(f"{field} must be a valid datetime")


def _validate_inspections(req):
    features = _features(req)
    _date(features, "inspection_date")
    for field in ("circle_name", "division", "sub_division", "section"):
        _text(features, field)
    return features


def _validate_feeders(req, month_field="month"):
    features = _features(req)
    _month(features, month_field)
    _positive_number(features, "input_energy_kwh")
    return features


def _validate_s6(req):
    features = _features(req)
    _date(features, "complaint_date")
    _time(features, "complaint_time")
    for field in ("source", "circle_name", "division_name",
                  "sub_division_name", "section_name",
                  "segment_rural_urban", "category"):
        _text(features, field)
    return features


def _validate_s1(req):
    features = _features(req)
    _text(features, "meter_code")
    _datetime(features, "interval_end_time")
    for field in ("lag28_kwh", "lag7_kwh", "lag1_kwh"):
        _optional_lag(features, field)
    return features


def _validate_s1_day(req):
    features = _features(req)
    _text(features, "meter_code")
    _date(features, "date")
    return features


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "one-spirit-stage2-prototype",
        "models": {k: MODELS[k].exists() for k in MODELS},
    }


@app.post("/predict/s3/inspections")
def predict_s3_inspections(req: PredictRequest):
    """P3a: predict irregularity type (DT/DAE/UUE/FSMTR/NOIRR) and,
    when the amount model exists, the final assessed bill amount (INR)."""
    features = _validate_inspections(req)
    art = _load_artifact("s3_inspections")
    if art is None:
        raise _not_trained("s3_inspections")
    try:
        X = insp_features(features, art["encodings"])
        pred_idx = int(art["model"].predict(X)[0])
        result = {
            "status": "ok",
            "problem": "s3_inspections",
            "pred_irregularity": art["classes"][pred_idx],
        }
        amt_art = _load_artifact("s3_amount")
        if amt_art is not None:
            X_amt = np.column_stack([X, np.array([[float(pred_idx)]])])
            amount = float(np.clip(np.expm1(amt_art["model"].predict(X_amt)[0]), 0, None))
            # FSMTR / NOIRR bills are always exactly 0 in train.
            if art["classes"][pred_idx] in ("FSMTR", "NOIRR"):
                amount = 0.0
            result["pred_final_bill_amount_inr"] = round(amount, 2)
        return result
    except HTTPException:
        raise
    except Exception as exc:  # honest failure, never a made-up number
        raise HTTPException(status_code=500, detail={"status": "error", "message": str(exc)})


def _feeder_billed(art, features):
    """One feeder-month -> (billed_kwh, billed/input ratio or None).

    Shared by the single-month and 12-month endpoints so both always
    apply exactly the same model logic.
    """
    inp = float(features["input_energy_kwh"])
    kind = art.get("kind")
    if kind == "month_mean":
        # Closed-form rule: billed = input * month-mean billed/input
        # ratio. There is no LightGBM model and no encodings for it.
        month_raw = str(features.get("month"))[:7]  # 'YYYY-MM'
        dt = np.datetime64(month_raw, "M")
        mo = int(dt.astype(int) % 12) + 1
        ratios = art["model"]["month_mean_ratio"]
        ratio = float(ratios.get(mo, art["model"].get("global_mean_ratio")))
        billed = ratio * inp
    elif kind == "ratio_lgbm":
        X = feed_features(features, art["encodings"])
        ratio = float(np.clip(art["model"].predict(X)[0], 0.05, 1.0))
        billed = ratio * inp
    elif kind == "direct_log":
        X = feed_features(features, art["encodings"])
        billed = float(np.expm1(art["model"].predict(X)[0]))
        ratio = billed / inp if inp else None
    else:
        raise ValueError(f"Unknown P3b model kind: {kind!r}")
    return max(billed, 0.0), ratio


@app.post("/predict/s3/feeders")
def predict_s3_feeders(req: PredictRequest):
    """P3b: predict billed energy (kWh) for a feeder-month."""
    features = _validate_feeders(req)
    art = _load_artifact("s3_feeders")
    if art is None:
        raise _not_trained("s3_feeders")
    try:
        billed, _ = _feeder_billed(art, features)
        return {"status": "ok", "problem": "s3_feeders", "pred_billed_energy_kwh": round(billed, 2)}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"status": "error", "message": str(exc)})


@app.post("/predict/s3/feeders/year")
def predict_s3_feeders_year(req: PredictRequest):
    """P3b seasonal view: billed energy for 12 consecutive months at a
    fixed monthly input energy.

    Holding the input constant isolates the learned seasonal pattern:
    the billed/input ratio the model applies to each calendar month.
    Features: start_month ('YYYY-MM'), input_energy_kwh, feeder_name.
    """
    features = _validate_feeders(req, month_field="start_month")
    art = _load_artifact("s3_feeders")
    if art is None:
        raise _not_trained("s3_feeders")
    try:
        inp = float(features["input_energy_kwh"])
        start = np.datetime64(str(features.get("start_month"))[:7], "M")
        months = []
        for k in range(12):
            month_raw = str(start + np.timedelta64(k, "M"))
            billed, ratio = _feeder_billed(art, {
                "month": month_raw,
                "input_energy_kwh": inp,
                "feeder_name": features.get("feeder_name"),
            })
            months.append({
                "month": month_raw,
                "ratio": round(ratio, 4) if ratio is not None else None,
                "pred_billed_energy_kwh": round(billed, 2),
            })
        return {"status": "ok", "problem": "s3_feeders_year",
                "input_energy_kwh": inp, "months": months}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"status": "error", "message": str(exc)})


def _generic_predict(key, problem, req: PredictRequest):
    """Fallback for problems whose models are not trained yet (S1)."""
    art = _load_artifact(key)
    if art is None:
        raise _not_trained(problem)
    try:
        import pandas as pd

        X = pd.DataFrame([req.features])
        pred = art["model"].predict(X) if isinstance(art, dict) else art.predict(X)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"status": "error", "message": str(exc)})
    return {"status": "ok", "problem": problem, "prediction": pred.tolist()}


@app.post("/predict/s6")
def predict_s6(req: PredictRequest):
    """P6: predict complaint type and resolving office from intake fields.

    Type comes from S6/models/p6_type_classifier.pkl (features built by
    app/features.s6_features, mirroring S6/train_s6.py). Office comes
    from the type->office mapping (p6_office_mapping.pkl), falling back
    to the direct office classifier if the mapping file is absent.
    Resolution hours are included only when the resolution regressor
    artifact exists (it is saved only if it beat the per-type-median
    baseline on validation).
    """
    features = _validate_s6(req)
    art = _load_artifact("s6")
    if art is None:
        raise _not_trained("s6")
    try:
        X_base, X = s6_features(features, art)
        pred_idx = int(art["model"].predict(X)[0])
        type_name = art["classes"][pred_idx]
        result = {"status": "ok", "problem": "s6", "pred_complaint_type": type_name}
        off_art = _load_artifact("s6_office")
        if off_art is not None:
            result["pred_office"] = off_art["mapping"][type_name]
        else:
            off_clf = _load_artifact("s6_office_clf")
            if off_clf is None:
                raise ValueError("No P6 office mapping or classifier artifact found")
            result["pred_office"] = off_clf["classes"][int(off_clf["model"].predict(X_base)[0])]
        res_art = _load_artifact("s6_res")
        if res_art is not None:
            R = np.column_stack([X_base, np.array([[float(pred_idx)]])])
            hours = float(np.clip(np.expm1(res_art["model"].predict(R)[0]), 0, None))
            result["pred_resolution_hours"] = round(hours, 2)
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"status": "error", "message": str(exc)})


@app.post("/predict/s1")
def predict_s1(req: PredictRequest):
    """P1: predict 15-min feeder demand (kWh import) for one meter + interval.

    Features are built by app/features.s1_features, mirroring S1/train_s1.py.
    Lag values (lag1_kwh / lag7_kwh / lag28_kwh) are optional in the request:
    when absent they fall back to the meter's slot-profile median, exactly as
    in training.
    """
    features = _validate_s1(req)
    art = _load_artifact("s1")
    if art is None:
        raise _not_trained("s1")
    try:
        X = s1_features(features, art)
        pred = float(art["model"].predict(X)[0])
        if art.get("target") == "log1p":
            pred = float(np.expm1(pred))
        pred = max(pred, 0.0)
        return {"status": "ok", "problem": "s1", "pred_kwh_import": round(pred, 4)}
    except HTTPException:
        raise
    except Exception as exc:  # honest failure, never a made-up number
        raise HTTPException(status_code=500, detail={"status": "error", "message": str(exc)})


@app.post("/predict/s1/day")
def predict_s1_day(req: PredictRequest):
    """P1 full-day curve: all 96 interval-end predictions for one meter + date.

    The same model and feature builder as /predict/s1, evaluated for every
    15-minute interval ending 00:15 .. 00:00 (next day) in one batched
    predict call. Per-slot lags are not supplied, so each slot uses the
    meter's slot-profile median fallback exactly as in training — the
    curve is therefore directly comparable to the single-interval answer
    (e.g. meter XXX100158 on 2026-10-12 has 0.5453 kWh at 23:45 in both).
    Features: meter_code, date ('YYYY-MM-DD').
    """
    features = _validate_s1_day(req)
    art = _load_artifact("s1")
    if art is None:
        raise _not_trained("s1")
    try:
        date_raw = str(features.get("date"))[:10]
        day = np.datetime64(date_raw, "D")
        meter_code = features.get("meter_code")
        rows, labels = [], []
        for i in range(1, 97):
            dt = day.astype("datetime64[s]") + np.timedelta64(i * 900, "s")
            ts = str(dt).replace("T", " ")
            rows.append(s1_features(
                {"meter_code": meter_code, "interval_end_time": ts}, art)[0])
            labels.append(ts[11:16])
        preds = np.asarray(art["model"].predict(np.vstack(rows)), dtype=float)
        if art.get("target") == "log1p":
            preds = np.expm1(preds)
        preds = np.clip(preds, 0, None)
        peak = int(np.argmax(preds))
        return {
            "status": "ok",
            "problem": "s1_day",
            "meter_code": meter_code,
            "date": date_raw,
            "slots": [{"time": t, "pred_kwh_import": round(float(p), 4)}
                      for t, p in zip(labels, preds)],
            "total_kwh": round(float(preds.sum()), 4),
            "peak": {"time": labels[peak],
                     "pred_kwh_import": round(float(preds[peak]), 4)},
        }
    except HTTPException:
        raise
    except Exception as exc:  # honest failure, never a made-up number
        raise HTTPException(status_code=500, detail={"status": "error", "message": str(exc)})


app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")


@app.middleware("http")
async def no_cache_dashboard(request, call_next):
    """Dashboard HTML/JS must revalidate so a deploy is never masked by
    a browser-cached old page (stale exports after an update)."""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or (path.startswith("/static/")
                       and path.endswith((".js", ".html"))):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "app" / "static" / "index.html")


@app.get("/report.pdf")
def report_pdf():
    """Project report PDF (generated from metrics.json by
    scripts/make_report.py and committed under docs/)."""
    path = BASE_DIR / "docs" / "project-report.pdf"
    if not path.exists():
        raise HTTPException(status_code=404,
                            detail={"status": "error",
                                    "message": "report not generated yet"})
    return FileResponse(path, media_type="application/pdf",
                        filename="gridsense-project-report.pdf")
