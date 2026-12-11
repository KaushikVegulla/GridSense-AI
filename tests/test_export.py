"""Export + caption tests for the dashboard take-home files.

The CSV/PDF builders live in app/static/report.js (shared with the
browser); these tests run that exact file under Node with a fixture of
the default-form responses, so what is asserted here is what the
Export buttons download. Fixture values are the verified anchors.
"""
import csv
import io
import json
import shutil
import subprocess

import pytest

from app.main import BASE_DIR

REPORT_JS = BASE_DIR / "app" / "static" / "report.js"
INDEX_HTML = BASE_DIR / "app" / "static" / "index.html"

# 96 slots ending 00:15..00:00; 23:45 slot equals the point prediction.
SLOTS = [{"time": f"{(i + 1) * 15 // 60 % 24:02d}:{(i + 1) * 15 % 60:02d}",
          "pred_kwh_import": 0.5} for i in range(96)]
SLOTS[94] = {"time": "23:45", "pred_kwh_import": 0.5453}

FIXTURE = {
    "p3a": {
        "inputs": {"consumer_id": "", "inspection_date": "2025-10-15",
                   "circle_name": "Circle I BBSR", "division": "BCDD I",
                   "sub_division": "BBSR", "section": "BBSR"},
        "pred_irregularity": "DT", "pred_final_bill_amount_inr": 18078.0,
    },
    "p3b": {
        "inputs": {"feeder_name": "", "month": "2025-10",
                   "input_energy_kwh": 1000000},
        "pred_billed_energy_kwh": 706751.05,
        "months": [{"month": "2025-10", "ratio": 0.7068,
                    "pred_billed_energy_kwh": 706751.05},
                   {"month": "2026-04", "ratio": 0.5978,
                    "pred_billed_energy_kwh": 597818.14}],
    },
    "p6": {
        "inputs": {"source": "Call Centre", "complaint_date": "2025-10-15",
                   "complaint_time": "10:30", "segment_rural_urban": "URBAN",
                   "category": "DOM_OTH", "circle_name": "Circle I BBSR",
                   "division_name": "BCDD I", "sub_division_name": "BBSR",
                   "section_name": "BBSR"},
        # Comma inside the value: must stay in one CSV column.
        "pred_complaint_type": "No Power Supply-Individual, urgent",
        "pred_office": "Section Office", "pred_resolution_hours": 46.25,
    },
    "p1": {
        "inputs": {"meter_code": "XXX100158",
                   "interval_end_time": "2026-10-12T23:45",
                   "lag28_kwh": "", "lag7_kwh": "", "lag1_kwh": ""},
        "pred_kwh_import": 0.5453,
        "day": {"date": "2026-10-12", "total_kwh": 48.0453,
                "peak": {"time": "22:45", "pred_kwh_import": 0.5846},
                "slots": SLOTS},
    },
}


def run_report_js(expression, state):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to test app/static/report.js")
    script = (
        f"const report = require({json.dumps(str(REPORT_JS))});"
        f"const state = {json.dumps(state)};"
        f"process.stdout.write({expression});"
    )
    out = subprocess.run([node, "-e", script], capture_output=True,
                         text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return out.stdout


@pytest.fixture(scope="module")
def csv_rows():
    text = run_report_js("report.buildCsv(state)", FIXTURE)
    return list(csv.reader(io.StringIO(text)))


def value_of(rows, section, item):
    matches = [r[2] for r in rows if r[0] == section and r[1] == item]
    assert len(matches) == 1, (section, item, matches)
    return matches[0]


def test_csv_contains_verified_outputs(csv_rows):
    assert value_of(csv_rows, "P3a inspection", "irregularity_type") == "DT"
    assert float(value_of(csv_rows, "P3a inspection",
                          "assessed_amount_inr")) == 18078
    assert float(value_of(csv_rows, "P3b feeder",
                          "pred_billed_energy_kwh")) == 706751.05
    assert value_of(csv_rows, "P6 grievance", "office") == "Section Office"
    assert float(value_of(csv_rows, "P6 grievance",
                          "resolution_hours")) == 46.25
    assert float(value_of(csv_rows, "P1 demand",
                          "pred_kwh_import")) == 0.5453


def test_csv_contains_inputs(csv_rows):
    assert value_of(csv_rows, "P3a inspection input",
                    "inspection_date") == "2025-10-15"
    assert value_of(csv_rows, "P3a inspection input",
                    "circle_name") == "Circle I BBSR"
    assert value_of(csv_rows, "P3a inspection input", "consumer_id") == ""
    assert value_of(csv_rows, "P3b feeder input", "feeder_name") == ""
    assert value_of(csv_rows, "P3b feeder input", "month") == "2025-10"
    assert value_of(csv_rows, "P6 grievance input", "source") == "Call Centre"
    assert value_of(csv_rows, "P6 grievance input", "category") == "DOM_OTH"
    assert value_of(csv_rows, "P1 demand input",
                    "meter_code") == "XXX100158"
    assert value_of(csv_rows, "P1 demand input", "lag28_kwh") == "slot profile"
    assert value_of(csv_rows, "P1 demand input", "lag1_kwh") == "slot profile"


def test_csv_seasonal_ratio_beside_each_month(csv_rows):
    assert float(value_of(csv_rows, "P3b seasonal", "2025-10")) == 706751.05
    assert float(value_of(csv_rows, "P3b seasonal ratio", "2025-10")) == 0.7068
    assert float(value_of(csv_rows, "P3b seasonal ratio", "2026-04")) == 0.5978


def test_csv_day_curve_and_slot_sum(csv_rows):
    slots = [r for r in csv_rows if r[0] == "P1 day curve"]
    assert len(slots) == 96
    slot_2345 = [r[2] for r in slots if r[1] == "23:45"]
    assert float(slot_2345[0]) == 0.5453
    assert float(slot_2345[0]) == float(
        value_of(csv_rows, "P1 demand", "pred_kwh_import"))
    expected_sum = round(sum(s["pred_kwh_import"] for s in SLOTS), 4)
    assert float(value_of(csv_rows, "P1 day",
                          "total_kwh_from_slots")) == expected_sum
    # API day total stays beside the slot sum.
    assert float(value_of(csv_rows, "P1 day", "total_kwh")) == 48.0453


def test_csv_comma_value_stays_in_one_column(csv_rows):
    assert all(len(r) == 3 for r in csv_rows)
    assert value_of(csv_rows, "P6 grievance", "complaint_type") == \
        "No Power Supply-Individual, urgent"


def test_csv_action_rows(csv_rows):
    assert "recovery target" in value_of(csv_rows, "P3a action", "action")
    p3b_action = value_of(csv_rows, "P3b action", "action")
    assert "Unbilled share" in p3b_action
    assert "proven theft" not in p3b_action
    assert value_of(csv_rows, "P6 action", "action").startswith(
        "Route to Section Office at intake.")
    assert "Watch the 22:45 slot" in value_of(csv_rows, "P1 action", "action")


def test_pdf_from_single_prediction_contains_only_that_problem():
    pdf = run_report_js("report.buildPdf(state)", {"p3a": FIXTURE["p3a"]})
    assert pdf.startswith("%PDF-")
    assert "Team One Spirit" in pdf
    assert "DT" in pdf
    assert "Problem 6" not in pdf
    assert "validation split" in pdf
    assert "no invented coordinates" in pdf


def test_dashboard_captions_do_not_overclaim():
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "AT&C loss to hunt down" not in html
    assert "unbilled share of the energy that entered this feeder" in html
    assert "training fact, not this prediction" in html
    assert "Recorded for the export" in html
    assert "month and input energy only" in html
    assert "window.print" not in html
