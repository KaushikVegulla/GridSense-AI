/* GridSense-AI action lines + take-home exports (CSV / PDF).
 *
 * Pure functions over the prediction state, shared by the dashboard and
 * the tests (tests/test_export.py runs this file under Node). Every
 * sentence is derived only from the returned prediction and the inputs
 * that produced it — no invented figures, no confidence scores.
 */
(function (global) {
  "use strict";

  var fmt = function (n, d) {
    return Number(n).toLocaleString("en-IN", {
      minimumFractionDigits: d || 0, maximumFractionDigits: d || 0});
  };

  /* ---------------- action lines ----------------
   * One sentence per problem that an officer can act on. */

  function actionP3a(r) {
    return "Queue this inspection as " + r.pred_irregularity +
      ". The assessed ₹" + fmt(r.pred_final_bill_amount_inr) +
      " is the recovery target for the inspection queue.";
  }

  function actionP3b(r) {
    var input = r.inputs.input_energy_kwh;
    var unbilled = input - r.pred_billed_energy_kwh;
    var pct = (unbilled / input * 100).toFixed(1);
    return "Unbilled share: " + fmt(unbilled, 2) + " kWh (" + pct +
      "%) of the energy that entered this feeder. The low-ratio months " +
      "on the chart are when to plan feeder checks.";
  }

  function actionP6(r) {
    var days = (r.pred_resolution_hours / 24).toFixed(1);
    return "Route to " + r.pred_office + " at intake. Expected close in " +
      fmt(r.pred_resolution_hours, 2) + " hours (" + days + " days).";
  }

  function actionP1(r) {
    if (!r.day) return "This interval is " + fmt(r.pred_kwh_import, 4) + " kWh.";
    return "Watch the " + r.day.peak.time + " slot. This interval is " +
      fmt(r.pred_kwh_import, 4) + " kWh.";
  }

  function actionLines(state) {
    var lines = {};
    if (state.p3a) lines.p3a = actionP3a(state.p3a);
    if (state.p3b) lines.p3b = actionP3b(state.p3b);
    if (state.p6) lines.p6 = actionP6(state.p6);
    if (state.p1) lines.p1 = actionP1(state.p1);
    return lines;
  }

  /* ---------------- CSV export ----------------
   * Inputs and outputs for whatever has been predicted. Every field is
   * quoted, so a value containing a comma stays in one column. */

  function buildCsv(state) {
    var rows = [["section", "item", "value"]];
    var actions = actionLines(state);

    if (state.p3a) {
      var a = state.p3a, ai = a.inputs;
      rows.push(["P3a inspection input", "consumer_id", ai.consumer_id || ""]);
      rows.push(["P3a inspection input", "inspection_date", ai.inspection_date]);
      rows.push(["P3a inspection input", "circle_name", ai.circle_name]);
      rows.push(["P3a inspection input", "division", ai.division]);
      rows.push(["P3a inspection input", "sub_division", ai.sub_division]);
      rows.push(["P3a inspection input", "section", ai.section]);
      rows.push(["P3a inspection", "irregularity_type", a.pred_irregularity]);
      rows.push(["P3a inspection", "assessed_amount_inr",
                 a.pred_final_bill_amount_inr]);
      rows.push(["P3a action", "action", actions.p3a]);
    }

    if (state.p3b) {
      var b = state.p3b, bi = b.inputs;
      rows.push(["P3b feeder input", "feeder_name", bi.feeder_name || ""]);
      rows.push(["P3b feeder input", "month", bi.month]);
      rows.push(["P3b feeder", "input_energy_kwh", bi.input_energy_kwh]);
      rows.push(["P3b feeder", "pred_billed_energy_kwh",
                 b.pred_billed_energy_kwh]);
      rows.push(["P3b feeder", "unbilled_kwh",
                 Math.round((bi.input_energy_kwh -
                             b.pred_billed_energy_kwh) * 100) / 100]);
      if (b.months) b.months.forEach(function (m) {
        rows.push(["P3b seasonal", m.month, m.pred_billed_energy_kwh]);
        rows.push(["P3b seasonal ratio", m.month, m.ratio]);
      });
      rows.push(["P3b action", "action", actions.p3b]);
    }

    if (state.p6) {
      var c = state.p6, ci = c.inputs;
      rows.push(["P6 grievance input", "source", ci.source]);
      rows.push(["P6 grievance input", "complaint_date", ci.complaint_date]);
      rows.push(["P6 grievance input", "complaint_time", ci.complaint_time]);
      rows.push(["P6 grievance input", "segment_rural_urban",
                 ci.segment_rural_urban]);
      rows.push(["P6 grievance input", "category", ci.category]);
      rows.push(["P6 grievance input", "circle_name", ci.circle_name]);
      rows.push(["P6 grievance input", "division_name", ci.division_name]);
      rows.push(["P6 grievance input", "sub_division_name",
                 ci.sub_division_name]);
      rows.push(["P6 grievance input", "section_name", ci.section_name]);
      rows.push(["P6 grievance", "complaint_type", c.pred_complaint_type]);
      rows.push(["P6 grievance", "office", c.pred_office]);
      rows.push(["P6 grievance", "resolution_hours",
                 c.pred_resolution_hours]);
      rows.push(["P6 action", "action", actions.p6]);
    }

    if (state.p1) {
      var e = state.p1, ei = e.inputs;
      var lag = function (v) {
        return (v === "" || v === null || v === undefined)
          ? "slot profile" : v;
      };
      rows.push(["P1 demand input", "meter_code", ei.meter_code]);
      rows.push(["P1 demand input", "interval_end_time",
                 ei.interval_end_time]);
      rows.push(["P1 demand input", "lag28_kwh", lag(ei.lag28_kwh)]);
      rows.push(["P1 demand input", "lag7_kwh", lag(ei.lag7_kwh)]);
      rows.push(["P1 demand input", "lag1_kwh", lag(ei.lag1_kwh)]);
      rows.push(["P1 demand", "pred_kwh_import", e.pred_kwh_import]);
      if (e.day) {
        rows.push(["P1 day", "date", e.day.date]);
        rows.push(["P1 day", "total_kwh", e.day.total_kwh]);
        var slotSum = e.day.slots.reduce(function (sum, s) {
          return sum + s.pred_kwh_import;
        }, 0);
        rows.push(["P1 day", "total_kwh_from_slots",
                   Math.round(slotSum * 10000) / 10000]);
        rows.push(["P1 day", "peak_time", e.day.peak.time]);
        rows.push(["P1 day", "peak_kwh", e.day.peak.pred_kwh_import]);
        e.day.slots.forEach(function (s) {
          rows.push(["P1 day curve", s.time, s.pred_kwh_import]);
        });
      }
      rows.push(["P1 action", "action", actions.p1]);
    }

    return rows.map(function (r) {
      return r.map(function (x) {
        return '"' + String(x).replace(/"/g, '""') + '"';
      }).join(",");
    }).join("\n") + "\n";
  }

  /* ---------------- PDF export ----------------
   * A small hand-built PDF (no library, no browser print dialog) from
   * the same state as the CSV. Only predicted problems appear. */

  function pdfText(s) {
    return String(s)
      .replace(/₹/g, "Rs ")
      .replace(/[—–]/g, "-")
      .replace(/·/g, "|")
      .replace(/[^\x20-\x7E]/g, "")
      .replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)");
  }

  function reportLines(state) {
    var actions = actionLines(state);
    var lines = [
      {text: "GridSense-AI - prediction report", size: 17, bold: true},
      {text: "Team One Spirit | Odisha Energy Innovation Hackathon 2027",
       size: 11},
      {text: "One grid. Three predictions. Zero invented numbers.", size: 11},
      {text: "", size: 11},
    ];
    var head = function (t) {
      lines.push({text: t, size: 13, bold: true});
    };
    var row = function (k, v) {
      lines.push({text: k + ": " + v, size: 11});
    };
    var act = function (t) {
      lines.push({text: "Action: " + t, size: 11, bold: true});
      lines.push({text: "", size: 11});
    };

    if (state.p3a) {
      var a = state.p3a, ai = a.inputs;
      head("Problem 3 - inspection irregularity");
      row("Consumer ID", ai.consumer_id || "(blank)");
      row("Inspection date", ai.inspection_date);
      row("Location", [ai.circle_name, ai.division, ai.sub_division,
                       ai.section].join(" / "));
      row("Predicted irregularity type", a.pred_irregularity);
      row("Assessed amount", "Rs " + fmt(a.pred_final_bill_amount_inr));
      lines.push({text: "Amount model WAPE is about 0.66, so the rupees " +
        "are a queue target, not a bill to serve. FSMTR and NOIRR " +
        "predictions are set to Rs 0 because those classes are Rs 0 " +
        "in training.", size: 11});
      act(actions.p3a);
    }
    if (state.p3b) {
      var b = state.p3b, bi = b.inputs;
      head("Problem 3 - feeder billed energy");
      row("Feeder name", bi.feeder_name || "(blank)");
      row("Month", bi.month);
      row("Input energy", fmt(bi.input_energy_kwh) + " kWh");
      row("Predicted billed energy",
          fmt(b.pred_billed_energy_kwh, 2) + " kWh (" +
          (b.pred_billed_energy_kwh / bi.input_energy_kwh * 100)
            .toFixed(1) + "% of input)");
      if (b.months) {
        var low = b.months.reduce(function (m, x) {
          return x.ratio < m.ratio ? x : m;
        }, b.months[0]);
        row("Lowest-ratio month in the 12-month view",
            low.month + " (" + (low.ratio * 100).toFixed(1) + "%)");
      }
      act(actions.p3b);
    }
    if (state.p6) {
      var c = state.p6, ci = c.inputs;
      head("Problem 6 - complaint routing");
      row("Source", ci.source);
      row("Complaint date and time",
          ci.complaint_date + " " + ci.complaint_time);
      row("Segment / category", ci.segment_rural_urban + " / " + ci.category);
      row("Location", [ci.circle_name, ci.division_name,
                       ci.sub_division_name, ci.section_name].join(" / "));
      row("Predicted complaint type", c.pred_complaint_type);
      row("Resolving office", c.pred_office);
      row("Expected resolution", fmt(c.pred_resolution_hours, 2) + " hours");
      act(actions.p6);
    }
    if (state.p1) {
      var e = state.p1, ei = e.inputs;
      var lag = function (v) {
        return (v === "" || v === null || v === undefined)
          ? "slot profile" : v + " kWh";
      };
      head("Problem 1 - 15-minute demand forecast");
      row("Meter code", ei.meter_code);
      row("Interval end time", ei.interval_end_time);
      row("Lags (28d / 7d / 1d)",
          lag(ei.lag28_kwh) + " / " + lag(ei.lag7_kwh) + " / " +
          lag(ei.lag1_kwh));
      row("Predicted load", fmt(e.pred_kwh_import, 4) + " kWh");
      if (e.day) {
        row("Full-day total", fmt(e.day.total_kwh, 2) + " kWh");
        row("Peak interval", e.day.peak.time + " (" +
            fmt(e.day.peak.pred_kwh_import, 4) + " kWh)");
      }
      act(actions.p1);
    }

    if (state.p3a && state.p3b && state.p6 && state.p1) {
      head("Say this");
      [actions.p3a, actions.p3b, actions.p6, actions.p1].forEach(
        function (t) { lines.push({text: t, size: 11}); });
      lines.push({text: "", size: 11});
    }
    lines.push({text: "Source: measured on the validation split, masked " +
      "TPCODL data, no invented coordinates. Validation: P1 WAPE 0.2480 " +
      "vs 0.2743 baseline; P3 macro-F1 0.415 vs 0.239; P6 macro-F1 " +
      "0.409 vs 0.297, office mapping 0.735.", size: 10});
    return lines;
  }

  function wrapLine(line, maxChars) {
    var words = line.text.split(" ");
    var wrapped = [];
    var current = "";
    words.forEach(function (word) {
      if (current && (current + " " + word).length > maxChars) {
        wrapped.push(current);
        current = word;
      } else {
        current = current ? current + " " + word : word;
      }
    });
    if (current) wrapped.push(current);
    return wrapped.map(function (text) {
      return {text: text, size: line.size, bold: line.bold};
    });
  }

  function buildPdf(state) {
    var lines = [];
    reportLines(state).forEach(function (line) {
      if (line.text) {
        var safe = {text: pdfText(line.text), size: line.size,
                    bold: line.bold};
        lines = lines.concat(wrapLine(safe, 85));
      } else lines.push(line);
    });
    var perPage = 44;
    var pages = [];
    for (var i = 0; i < lines.length; i += perPage)
      pages.push(lines.slice(i, i + perPage));

    var objects = [];
    var add = function (body) { objects.push(body); return objects.length; };

    var fontReg = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    var fontBold = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>");
    var pageIds = [];
    pages.forEach(function (pageLines) {
      var stream = "";
      var y = 800;
      pageLines.forEach(function (line) {
        if (line.text) {
          stream += "BT /" + (line.bold ? "F2" : "F1") + " " + line.size +
            " Tf 48 " + y + " Td (" + line.text + ") Tj ET\n";
        }
        y -= line.size + 7;
      });
      stream += "BT /F1 9 Tf 48 36 Td (Team One Spirit | Odisha Energy " +
        "Innovation Hackathon 2027 | masked TPCODL data | validation " +
        "split) Tj ET\n";
      var contentId = add("<< /Length " + stream.length + " >>\nstream\n" +
                          stream + "endstream");
      pageIds.push(add("<< /Type /Page /Parent PAGES /MediaBox [0 0 595 842] " +
        "/Resources << /Font << /F1 " + fontReg + " 0 R /F2 " + fontBold +
        " 0 R >> >> /Contents " + contentId + " 0 R >>"));
    });
    var pagesId = add("<< /Type /Pages /Kids [" +
      pageIds.map(function (id) { return id + " 0 R"; }).join(" ") +
      "] /Count " + pageIds.length + " >>");
    var catalogId = add("<< /Type /Catalog /Pages " + pagesId + " 0 R >>");

    // Patch the parent reference now that the Pages object exists.
    objects = objects.map(function (body) {
      return body.replace("/Parent PAGES", "/Parent " + pagesId + " 0 R");
    });

    var pdf = "%PDF-1.4\n";
    var offsets = [];
    objects.forEach(function (body, idx) {
      offsets.push(pdf.length);
      pdf += (idx + 1) + " 0 obj\n" + body + "\nendobj\n";
    });
    var xrefAt = pdf.length;
    pdf += "xref\n0 " + (objects.length + 1) + "\n";
    pdf += "0000000000 65535 f \n";
    offsets.forEach(function (off) {
      pdf += ("0000000000" + off).slice(-10) + " 00000 n \n";
    });
    pdf += "trailer\n<< /Size " + (objects.length + 1) + " /Root " +
      catalogId + " 0 R >>\nstartxref\n" + xrefAt + "\n%%EOF\n";
    return pdf;
  }

  var api = {actionLines: actionLines, buildCsv: buildCsv,
             buildPdf: buildPdf, reportLines: reportLines};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  global.GridSenseReport = api;
})(typeof window !== "undefined" ? window : globalThis);
