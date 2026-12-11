"""Automated tests for the GridSense-AI Stage 2 prototype app.

These encode the live checks that were previously done by hand (see
AUDIT.md): a fresh clone must serve every trained model, the P3b
month-mean rule must reproduce its known ratios, the P1 endpoint must
reproduce the independently verified batch prediction for a known test
row, and unknown meters must fall back to the global median instead of
crashing. Expected values below are taken from the trained artifacts and
the verified prediction files — not invented.

Run:  .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pytest -q
"""
import joblib
import pytest
from fastapi.testclient import TestClient

from app.main import BASE_DIR, app
from app.features import insp_features

client = TestClient(app)

S3_CLASSES = {"DT", "DAE", "UUE", "FSMTR", "NOIRR"}

INSP_PAYLOAD = {
    "features": {
        "inspection_date": "2025-10-15",
        "circle_name": "Circle I BBSR",
        "division": "BCDD I",
        "sub_division": "BBSR",
        "section": "BBSR",
    }
}

S6_PAYLOAD = {
    "features": {
        "source": "Call Centre",
        "complaint_date": "2025-10-15",
        "complaint_time": "10:30:00",
        "circle_name": "Circle I BBSR",
        "division_name": "BCDD I",
        "sub_division_name": "BBSR",
        "section_name": "BBSR",
        "segment_rural_urban": "URBAN",
        "category": "DOM_OTH",
    }
}


def test_health_all_trained_models_present():
    r = client.get("/health")
    assert r.status_code == 200
    models = r.json()["models"]
    for key in ("s3_inspections", "s3_amount", "s3_feeders",
                "s6", "s6_office", "s6_res", "s1"):
        assert models[key] is True, f"{key} artifact missing"
    # Office is served via the type->office mapping artifact, so the
    # optional direct office classifier is expected to be absent.
    assert models["s6_office_clf"] is False


def test_index_page_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "/predict/s3/inspections" in r.text
    assert "/predict/s6" in r.text
    assert "/predict/s1" in r.text


def test_s3_inspections_predicts_valid_class_and_amount():
    r = client.post("/predict/s3/inspections", json=INSP_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["pred_irregularity"] in S3_CLASSES
    assert body["pred_final_bill_amount_inr"] >= 0


def test_s3_feeders_month_mean_ratios():
    # Month-mean rule ratios verified against the prediction file in
    # AUDIT.md Finding 12: Oct 2025 -> 0.70675105, Apr 2026 -> 0.59781814
    # of input energy.
    for month, expected in (("2025-10", 706751.05), ("2026-04", 597818.14)):
        r = client.post("/predict/s3/feeders", json={
            "features": {"month": month, "input_energy_kwh": 1_000_000,
                         "feeder_name": "X"}})
        assert r.status_code == 200
        assert r.json()["pred_billed_energy_kwh"] == pytest.approx(expected, abs=0.01)


def test_s6_predicts_type_office_and_hours():
    r = client.post("/predict/s6", json=S6_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    mapping = joblib.load(BASE_DIR / "S6" / "models" / "p6_office_mapping.pkl")["mapping"]
    assert body["pred_complaint_type"] in mapping
    # Office must be exactly the deterministic mapping of the predicted type.
    assert body["pred_office"] == mapping[body["pred_complaint_type"]]
    assert body["pred_resolution_hours"] >= 0


def test_s1_known_meter_matches_verified_batch_prediction():
    # Test row XXX100158 / 2026-10-12 23:45 was spot-checked in AUDIT.md:
    # the app returned exactly the batch prediction file's value, 0.5453.
    r = client.post("/predict/s1", json={
        "features": {"meter_code": "XXX100158",
                     "interval_end_time": "2026-10-12 23:45:00"}})
    assert r.status_code == 200
    assert r.json()["pred_kwh_import"] == pytest.approx(0.5453, abs=1e-4)


def test_s1_unknown_meter_uses_global_median_fallback():
    r = client.post("/predict/s1", json={
        "features": {"meter_code": "UNKNOWN999",
                     "interval_end_time": "2026-10-12 23:45:00"}})
    assert r.status_code == 200
    assert r.json()["pred_kwh_import"] == pytest.approx(0.6282, abs=1e-4)


def test_dom_is_real_day_of_month():
    # Regression test for AUDIT.md Finding 5 (dom subtracted months-since-
    # epoch from days-since-epoch, giving e.g. 19708 for 2025-10-15).
    art = joblib.load(BASE_DIR / "S3" / "models" / "p3a_classifier.pkl")
    row = insp_features({"inspection_date": "2025-10-15"}, art["encodings"])[0]
    # FEAT_ORDER: circle, division, sub_division, section,
    #             days_since_start, month, year, dom, dow
    assert row[5] == 10  # month
    assert row[7] == 15  # dom


def test_s1_day_curve_96_slots_and_anchor_value():
    r = client.post("/predict/s1/day", json={
        "features": {"meter_code": "XXX100158", "date": "2026-10-12"}})
    assert r.status_code == 200
    body = r.json()
    assert len(body["slots"]) == 96
    assert body["slots"][0]["time"] == "00:15"
    assert body["slots"][-1]["time"] == "00:00"
    # The 23:45 slot must reproduce the verified single-interval value.
    slot_2345 = next(s for s in body["slots"] if s["time"] == "23:45")
    assert slot_2345["pred_kwh_import"] == pytest.approx(0.5453, abs=1e-4)
    values = [s["pred_kwh_import"] for s in body["slots"]]
    assert all(v >= 0 for v in values)
    assert body["total_kwh"] == pytest.approx(sum(values), abs=0.01)
    assert body["peak"]["pred_kwh_import"] == pytest.approx(max(values), abs=1e-4)


def test_s3_feeders_year_seasonal_ratios():
    r = client.post("/predict/s3/feeders/year", json={
        "features": {"start_month": "2025-10", "input_energy_kwh": 1_000_000,
                     "feeder_name": "X"}})
    assert r.status_code == 200
    months = r.json()["months"]
    assert len(months) == 12
    assert months[0]["month"] == "2025-10"
    assert months[0]["pred_billed_energy_kwh"] == pytest.approx(706751.05, abs=0.01)
    april = next(m for m in months if m["month"] == "2026-04")
    assert april["pred_billed_energy_kwh"] == pytest.approx(597818.14, abs=0.01)
    # Seasonal pattern is real: October's ratio exceeds April's.
    assert months[0]["ratio"] > april["ratio"]


def test_report_pdf_served():
    r = client.get("/report.pdf")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/pdf")
    assert r.content[:5] == b"%PDF-"


# ------------------------------------------------------------- input validation
# Blank or invalid required fields must return HTTP 400 with a short JSON
# error — never a 500, never a confident prediction from an empty form.
# Unknown categories may still predict; blank P1 lags must still predict
# via the slot-profile fallback.

FEED_PAYLOAD = {"features": {"feeder_name": "X", "month": "2025-10",
                             "input_energy_kwh": 1_000_000}}
S1_PAYLOAD = {"features": {"meter_code": "XXX100158",
                           "interval_end_time": "2026-10-12 23:45:00"}}


def _with(payload, **changes):
    return {"features": {**payload["features"], **changes}}


@pytest.mark.parametrize("path", ["/predict/s3/inspections",
                                  "/predict/s3/feeders",
                                  "/predict/s3/feeders/year",
                                  "/predict/s6", "/predict/s1",
                                  "/predict/s1/day"])
@pytest.mark.parametrize("body", [None, {}, {"features": {}},
                                  {"features": None}, {"features": "x"}])
def test_missing_or_empty_body_returns_400(path, body):
    if body is None:
        r = client.post(path)
    else:
        r = client.post(path, json=body)
    assert r.status_code == 400
    assert r.json()["detail"]["status"] == "error"


@pytest.mark.parametrize("path,payload", [
    ("/predict/s3/inspections", INSP_PAYLOAD),
    ("/predict/s3/feeders", FEED_PAYLOAD),
    ("/predict/s6", S6_PAYLOAD),
    ("/predict/s1", S1_PAYLOAD),
])
def test_empty_strings_on_required_fields_return_400(path, payload):
    blanked = {"features": {k: "" for k in payload["features"]}}
    r = client.post(path, json=blanked)
    assert r.status_code == 400
    assert r.json()["detail"]["status"] == "error"


@pytest.mark.parametrize("changes", [
    {"input_energy_kwh": None},
    {"input_energy_kwh": ""},
    {"input_energy_kwh": -5},
    {"input_energy_kwh": 0},
    {"input_energy_kwh": "abc"},
    {"month": ""},
    {"month": "2025-13"},
    {"month": "Oct 2025"},
])
def test_feeders_invalid_input_returns_400(changes):
    r = client.post("/predict/s3/feeders", json=_with(FEED_PAYLOAD, **changes))
    assert r.status_code == 400


def test_feeders_nan_input_returns_400():
    r = client.post("/predict/s3/feeders",
                    content='{"features": {"feeder_name": "X",'
                            ' "month": "2025-10", "input_energy_kwh": NaN}}',
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 400


@pytest.mark.parametrize("changes", [
    {"meter_code": ""},
    {"interval_end_time": ""},
    {"interval_end_time": "not-a-date"},
    {"lag1_kwh": -1},
    {"lag28_kwh": "abc"},
])
def test_s1_invalid_input_returns_400(changes):
    r = client.post("/predict/s1", json=_with(S1_PAYLOAD, **changes))
    assert r.status_code == 400


def test_s1_blank_lags_still_predict_via_slot_profile():
    r = client.post("/predict/s1", json=_with(
        S1_PAYLOAD, lag28_kwh="", lag7_kwh="", lag1_kwh=""))
    assert r.status_code == 200
    assert r.json()["pred_kwh_import"] == pytest.approx(0.5453, abs=1e-4)


@pytest.mark.parametrize("changes", [
    {"inspection_date": ""},
    {"inspection_date": "15/10/2025"},
    {"circle_name": ""},
])
def test_inspections_invalid_input_returns_400(changes):
    r = client.post("/predict/s3/inspections",
                    json=_with(INSP_PAYLOAD, **changes))
    assert r.status_code == 400


def test_inspections_unknown_circle_may_still_predict():
    r = client.post("/predict/s3/inspections",
                    json=_with(INSP_PAYLOAD, circle_name="Nowhere Circle"))
    assert r.status_code == 200


@pytest.mark.parametrize("changes", [
    {"complaint_date": ""},
    {"complaint_time": ""},
    {"complaint_time": "25:99"},
    {"source": ""},
])
def test_s6_invalid_input_returns_400(changes):
    r = client.post("/predict/s6", json=_with(S6_PAYLOAD, **changes))
    assert r.status_code == 400


def test_s6_unknown_source_may_still_predict():
    r = client.post("/predict/s6", json=_with(S6_PAYLOAD, source="Carrier Pigeon"))
    assert r.status_code == 200


def test_dashboard_assets_revalidate():
    for path in ("/", "/static/report.js", "/static/index.html"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.headers.get("cache-control") == "no-cache", path
