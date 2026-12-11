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
   * the same state as the CSV. Only predicted problems appear.
   * Layout is paginated by y position: content never enters the
   * footer zone, so text cannot overlap the footer. */

  function pdfText(s) {
    return String(s)
      .replace(/₹/g, "Rs ")
      .replace(/[—–]/g, "-")
      .replace(/·/g, "|")
      .replace(/[^\x20-\x7E]/g, "")
      .replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)");
  }

  function wrapText(text, maxChars) {
    var words = pdfText(text).split(" ");
    var lines = [];
    var current = "";
    words.forEach(function (word) {
      if (current && (current + " " + word).length > maxChars) {
        lines.push(current);
        current = word;
      } else {
        current = current ? current + " " + word : word;
      }
    });
    if (current) lines.push(current);
    return lines;
  }

  /* Structured blocks: heading / row / para / action. */
  function reportBlocks(state) {
    var actions = actionLines(state);
    var blocks = [];
    var head = function (t) { blocks.push({type: "heading", text: t}); };
    var row = function (k, v) { blocks.push({type: "row", k: k, v: v}); };
    var para = function (t) { blocks.push({type: "para", text: t}); };
    var act = function (t) { blocks.push({type: "action", text: t}); };

    if (state.p3a) {
      var a = state.p3a, ai = a.inputs;
      head("Problem 3 - inspection irregularity");
      row("Consumer ID", ai.consumer_id || "(blank)");
      row("Inspection date", ai.inspection_date);
      row("Location", [ai.circle_name, ai.division, ai.sub_division,
                       ai.section].join(" / "));
      row("Predicted irregularity type", a.pred_irregularity);
      row("Assessed amount", "Rs " + fmt(a.pred_final_bill_amount_inr));
      para("Amount model WAPE is about 0.66, so the rupees are a queue " +
        "target, not a bill to serve. FSMTR and NOIRR predictions are " +
        "set to Rs 0 because those classes are Rs 0 in training.");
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
      [actions.p3a, actions.p3b, actions.p6, actions.p1].forEach(para);
    }
    blocks.push({type: "source", text:
      "Source: measured on the validation split, masked TPCODL data, " +
      "no invented coordinates. Validation: P1 WAPE 0.2480 vs 0.2743 " +
      "baseline; P3 macro-F1 0.415 vs 0.239; P6 macro-F1 0.409 vs " +
      "0.297, office mapping 0.735."});
    return blocks;
  }

  /* Flat text lines, kept for tests and simple consumers. */
  function reportLines(state) {
    var lines = [
      {text: "GridSense-AI - prediction report", size: 17, bold: true},
      {text: "Team One Spirit | Odisha Energy Innovation Hackathon 2027",
       size: 11},
      {text: "One grid. Three predictions. Zero invented numbers.", size: 11},
      {text: "", size: 11},
    ];
    reportBlocks(state).forEach(function (block) {
      if (block.type === "heading")
        lines.push({text: block.text, size: 13, bold: true});
      else if (block.type === "row")
        lines.push({text: block.k + ": " + block.v, size: 11});
      else if (block.type === "action") {
        lines.push({text: "Action: " + block.text, size: 11, bold: true});
        lines.push({text: "", size: 11});
      } else lines.push({text: block.text, size: 11});
    });
    return lines;
  }

  function buildPdf(state) {
    var LEFT = 48, RIGHT = 547, WIDTH = RIGHT - LEFT;
    var TOP = 788, BOTTOM = 72;  // content stays above the footer zone
    var NAVY = "0.07 0.11 0.20", GRAY = "0.42 0.46 0.53",
        AMBER = "1 0.69 0.13", BAND = "0.93 0.95 0.98",
        ACTION_BG = "1 0.97 0.90", WHITE = "1 1 1", BLACK = "0.10 0.12 0.16";

    var pages = [[]];       // array of content-stream strings
    var y = TOP;
    var stream = function () { return pages[pages.length - 1]; };
    var put = function (s) { pages[pages.length - 1].push(s); };
    var newPage = function () { pages.push([]); y = TOP; };
    var ensure = function (height) {
      if (y - height < BOTTOM) newPage();
    };
    var text = function (x, yy, str, size, bold, color) {
      put("BT /" + (bold ? "F2" : "F1") + " " + size + " Tf " + color +
          " rg " + x + " " + yy + " Td (" + str + ") Tj ET\n");
    };
    var rect = function (x, yy, w, h, color) {
      put(color + " rg " + x + " " + yy + " " + w + " " + h + " re f\n");
    };

    /* Header */
    text(LEFT, y, "GridSense-AI - prediction report", 19, true, NAVY);
    y -= 24;
    text(LEFT, y, "Team One Spirit | Odisha Energy Innovation Hackathon 2027",
         11, false, GRAY);
    y -= 17;
    text(LEFT, y, "One grid. Three predictions. Zero invented numbers.",
         11, false, GRAY);
    y -= 14;
    rect(LEFT, y, WIDTH, 2.5, AMBER);
    y -= 26;

    reportBlocks(state).forEach(function (block) {
      if (block.type === "heading") {
        ensure(52);  // keep heading with the lines that follow
        rect(LEFT, y - 7, WIDTH, 24, BAND);
        rect(LEFT, y - 7, 3.5, 24, AMBER);
        text(LEFT + 12, y, pdfText(block.text), 12.5, true, NAVY);
        y -= 34;
      } else if (block.type === "row") {
        var valueLines = wrapText(block.v, 52);
        ensure(valueLines.length * 15 + 2);
        text(LEFT + 12, y, pdfText(block.k), 10.5, false, GRAY);
        valueLines.forEach(function (line, i) {
          text(LEFT + 215, y - i * 15, line, 10.5, false, BLACK);
        });
        y -= valueLines.length * 15 + 2;
      } else if (block.type === "para") {
        var paraLines = wrapText(block.text, 88);
        ensure(paraLines.length * 15 + 4);
        paraLines.forEach(function (line, i) {
          text(LEFT + 12, y - i * 15, line, 10.5, false, BLACK);
        });
        y -= paraLines.length * 15 + 6;
      } else if (block.type === "action") {
        var actionLines = wrapText("Action: " + block.text, 84);
        var boxH = actionLines.length * 15 + 14;
        ensure(boxH + 14);
        y -= 4;
        rect(LEFT, y - boxH + 16, WIDTH, boxH, ACTION_BG);
        rect(LEFT, y - boxH + 16, 3.5, boxH, AMBER);
        actionLines.forEach(function (line, i) {
          text(LEFT + 12, y - 2 - i * 15, line, 10.5, true, NAVY);
        });
        y -= boxH + 12;
      } else if (block.type === "source") {
        var sourceLines = wrapText(block.text, 88);
        ensure(sourceLines.length * 13 + 16);
        y -= 6;
        rect(LEFT, y + 8, WIDTH, 0.8, "0.82 0.85 0.89");
        sourceLines.forEach(function (line, i) {
          text(LEFT, y - 8 - i * 13, line, 9.5, false, GRAY);
        });
        y -= sourceLines.length * 13 + 16;
      }
    });

    /* Footer on every page, below the content zone. */
    pages.forEach(function (pageOps, idx) {
      pageOps.push("0.82 0.85 0.89 RG 0.8 w " + LEFT + " 54 m " + RIGHT +
                   " 54 l S\n");
      pageOps.push("BT /F1 8.5 Tf " + GRAY + " rg " + LEFT +
        " 40 Td (Team One Spirit | Odisha Energy Innovation Hackathon " +
        "2027 | masked TPCODL data | validation split) Tj ET\n");
      pageOps.push("BT /F1 8.5 Tf " + GRAY + " rg 500 40 Td (Page " +
        (idx + 1) + " of " + pages.length + ") Tj ET\n");
    });

    var objects = [];
    var add = function (body) { objects.push(body); return objects.length; };
    var fontReg = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    var fontBold = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>");
    var pageIds = [];
    pages.forEach(function (pageOps) {
      var content = pageOps.join("");
      var contentId = add("<< /Length " + content.length + " >>\nstream\n" +
                          content + "endstream");
      pageIds.push(add("<< /Type /Page /Parent PAGES /MediaBox [0 0 595 842] " +
        "/Resources << /Font << /F1 " + fontReg + " 0 R /F2 " + fontBold +
        " 0 R >> >> /Contents " + contentId + " 0 R >>"));
    });
    var pagesId = add("<< /Type /Pages /Kids [" +
      pageIds.map(function (id) { return id + " 0 R"; }).join(" ") +
      "] /Count " + pageIds.length + " >>");
    var catalogId = add("<< /Type /Catalog /Pages " + pagesId + " 0 R >>");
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
