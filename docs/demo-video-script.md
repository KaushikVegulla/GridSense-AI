# GridSense-AI — 3-Minute Demo Video Script & Voiceover Guide

**For:** Odisha Energy Innovation Hackathon 2027 final demo (4–5 Jan 2027)
**Team:** One Spirit (solo — Kaushik)
**App on screen:** https://gridsense-ai-gnme.onrender.com (dark energy-themed
dashboard: Problem 3 AT&C Loss · Problem 6 Grievances · Problem 1 Demand
Forecast, with result cards, the P1 96-slot day curve, and the P3b
12-month billed-energy chart)

> Every value typed on screen below is a verified sample — it reproduces
> exactly on the live app and against the batch prediction files
> (see `AUDIT.md`). Do not substitute other inputs while recording.

**Timing basis:** voiceover written for ~130 words per minute.
Total voiceover ≈ **390 words ≈ 3:00**. Segment times are guideposts —
land the clicks on the words marked **▶ click**.

---

## 1. Timed Segment Table (total exactly 3:00)

| Time | On-screen action (exact) | Voiceover (word-for-word) |
|------|--------------------------|---------------------------|
| **0:00–0:20** Hook — the problem (20s) | Open on the dashboard home / Problem 3 tab, all three tabs visible, nothing typed yet. Slow, steady cursor sweep across the three tab labels as they are implied. Hold 1s on the title before speaking. | "Every day, a distribution grid makes thousands of decisions — how much demand is coming, where energy is being lost, and which office should answer a consumer's complaint. I'm Kaushik, team One Spirit, and this is GridSense-AI: three machine-learning models, one live dashboard." |
| **0:20–1:05** Problem 3 — AT&C Loss (45s) | Stay on **Problem 3** tab. Inspection form pre-filled: date `2025-10-15`, Circle `Circle I BBSR`, Division `BCDD I`, Sub-division `BBSR`, Section `BBSR`. **▶ click** *Predict* on "fifteen October" → result card: **DT · ₹18,078**. Then feeder form pre-filled: month `2025-10`, input energy `1000000`. **▶ click** *Predict* on "one million kilowatt-hours in" → result card **706,751.05 kWh** and the **12-month billed-energy chart** appears; rest the cursor on the October bar during the chart sentence. | "Problem Three is AT&C loss — energy that enters a feeder but is never billed. First, inspections. I enter an inspection from Circle One Bhubaneswar, dated fifteenth October 2025. The model classifies the irregularity as DT, and a second model, chained on that prediction, estimates the assessed bill: eighteen thousand and seventy-eight rupees. Feeder billing. For October 2025, one million kilowatt-hours in — GridSense predicts seven hundred six thousand, seven hundred fifty-one billed. This chart shows the pattern across the year. The classifier scores macro-F1 zero point four one five, against a zero point two three nine baseline." |
| **1:05–1:45** Problem 6 — Grievances (40s) | **▶ click** **Problem 6** tab on "Problem Six". Form pre-filled: Source `Call Centre`, date `2025-10-15`, time `10:30`, Circle `Circle I BBSR`, Division `BCDD I`, Sub-division `BBSR`, Section `BBSR`, Segment `URBAN`, Category `DOM_OTH`. **▶ click** *Predict* on "One click" → three result cards: **No Power Supply-Individual · Section Office · 46.25 hours**. Move the cursor card to card as each is named. | "Problem Six is grievance intelligence. A consumer calls the call centre — urban, domestic category, fifteenth October, ten-thirty in the morning. One click, and GridSense routes the complaint end to end: the type, No Power Supply–Individual; the office, Section Office; and a resolution time of forty-six point two five hours. The office is not a second guess — in the data it is a deterministic function of complaint type, so we map type to office, scoring macro-F1 zero point seven three five, well ahead of the baseline." |
| **1:45–2:30** Problem 1 — Demand Forecast (45s) | **▶ click** **Problem 1** tab on "Problem One". Form pre-filled: Meter code `XXX100158`, interval end `2026-10-12 23:45`, all three lag fields **blank**. **▶ click** *Predict* on "GridSense predicts" → result card **0.5453 kWh** plus the **96-slot day-curve chart**; trace the curve slowly left-to-right with the cursor during "ninety-six fifteen-minute slots". Briefly hover the empty lag fields on "Notice the lag fields are empty." | "Problem One is demand forecasting — the next fifteen minutes of load on a feeder. I pick meter XXX100158 and an interval ending eleven forty-five at night, twelfth October 2026. GridSense predicts zero point five four five three kilowatt-hours — and here is the day: ninety-six slots as one curve. Notice the lag fields are empty. October test data arrives with history missing, so we trained the model with half its lag values masked — it learned to forecast with or without history. Result: WAPE zero point two four eight, beating the zero point two seven four baseline." |
| **2:30–3:00** Closing — honesty + signature (30s) | Zoom/scroll back to the full dashboard (all three tabs visible). No more clicks. End on the title/header; hold the final frame for the last 2 seconds after the voiceover ends. | "Three problems, three models, one dashboard — with tests, CI, and an audit trail. Every number you saw is measured on validation data, including the classes we are weak on, which we state plainly. And every value reproduces exactly from a fresh clone of the repo. No leakage, no fake predictions, no data in the repo. GridSense-AI: one grid, three predictions, zero invented numbers." |

**Segment word counts (at 130 wpm):** 43 + 98 + 87 + 98 + 64 = **390 words ≈ 3:00**.

---

## 2. Full Voiceover Script (continuous — for one take or TTS)

> Every day, a distribution grid makes thousands of decisions — how much demand is coming, where energy is being lost, and which office should answer a consumer's complaint. I'm Kaushik, team One Spirit, and this is GridSense-AI: three machine-learning models, one live dashboard.
>
> Problem Three is AT&C loss — energy that enters a feeder but is never billed. First, inspections. I enter an inspection from Circle One Bhubaneswar, dated fifteenth October 2025. The model classifies the irregularity as DT, and a second model, chained on that prediction, estimates the assessed bill: eighteen thousand and seventy-eight rupees. Feeder billing. For October 2025, one million kilowatt-hours in — GridSense predicts seven hundred six thousand, seven hundred fifty-one billed. This chart shows the pattern across the year. The classifier scores macro-F1 zero point four one five, against a zero point two three nine baseline.
>
> Problem Six is grievance intelligence. A consumer calls the call centre — urban, domestic category, fifteenth October, ten-thirty in the morning. One click, and GridSense routes the complaint end to end: the type, No Power Supply–Individual; the office, Section Office; and a resolution time of forty-six point two five hours. The office is not a second guess — in the data it is a deterministic function of complaint type, so we map type to office, scoring macro-F1 zero point seven three five, well ahead of the baseline.
>
> Problem One is demand forecasting — the next fifteen minutes of load on a feeder. I pick meter XXX100158 and an interval ending eleven forty-five at night, twelfth October 2026. GridSense predicts zero point five four five three kilowatt-hours — and here is the day: ninety-six slots as one curve. Notice the lag fields are empty. October test data arrives with history missing, so we trained the model with half its lag values masked — it learned to forecast with or without history. Result: WAPE zero point two four eight, beating the zero point two seven four baseline.
>
> Three problems, three models, one dashboard — with tests, CI, and an audit trail. Every number you saw is measured on validation data, including the classes we are weak on, which we state plainly. And every value reproduces exactly from a fresh clone of the repo. No leakage, no fake predictions, no data in the repo. GridSense-AI: one grid, three predictions, zero invented numbers.

Numbers are spelled out as they should be **spoken** (e.g. "zero point
five four five three"), while the result cards on screen show the
digits (0.5453). If using TTS, paste the block above exactly as-is.

---

## 3. Recording Checklist

**Before recording**

- [ ] **Wake the app first.** Open https://gridsense-ai-gnme.onrender.com
      at least **2 minutes before** recording and click through all
      three tabs once — the Render free tier spins down when idle and
      the first load can take ~50 seconds. Never record a cold start.
- [ ] Confirm `/health` shows all models `true`, and do one full
      dry run with the exact sample values from the table — every
      result must match (DT · ₹18,078 · 706,751.05 · Section Office ·
      46.25 h · 0.5453) before you press record.
- [ ] Pre-fill every form **before** recording each segment. The
      script's timing assumes clicks, not typing. (If you prefer
      typing live, record the voiceover separately and sync — do not
      stretch the 3:00.)
- [ ] Browser: full-screen, **zoom 110–125%** so result cards and
      chart labels are readable at 1080p; hide the bookmarks bar;
      close every other tab; use a clean profile/window with no
      personal bookmarks, avatars, or extensions visible.
- [ ] Silence notifications: OS Do Not Disturb on, phone on silent
      and face-down, chat apps closed.
- [ ] Record at **1920×1080, 30 fps** minimum. Record the full screen
      (not a cropped region) so tab switches stay in frame.
- [ ] Turn on **cursor highlighting** (recorder's mouse-highlight /
      click-ring option) and use a large cursor. Move the cursor
      slowly and deliberately — point at each result card as it is
      named; never circle or wiggle.
- [ ] Audio: quiet room, mic close to the mouth, one 10-second test
      recording played back on headphones before the real take.

**If the network fails**

- [ ] Local fallback, identical app: from the repo root run
      `bash run.sh`, then record against http://127.0.0.1:8000.
      Same screens, same values — the models are in the repo.
      (Do a dry run locally once, in advance, so this is not a
      first-time setup under pressure.)
- [ ] Keep the three README screenshots (`docs/screenshots/`) open in
      a folder as a last-resort stills backup.

**After recording**

- [ ] **Captions/subtitles:** add them — juries often watch muted.
      Auto-caption, then manually correct the numbers and terms
      (GridSense-AI, AT&C, macro-F1, WAPE, Bhubaneswar, XXX100158,
      0.5453, 706,751.05). Burn captions in *or* upload a subtitle
      track, whichever the submission portal prefers; check the
      caption timing against the clicks.
- [ ] Watch the full export once at 100% volume and once muted.
      Check: no cold-start spinner, no notification popups, every
      result card readable, total runtime ≤ 3:00 (trim only the
      silent head/tail, never the speech).
- [ ] Export MP4 (H.264), keep the project file, and keep a second
      copy of the final video outside the recording machine.

---

## 4. Delivery Guide

**Pacing**

- ~130 wpm is a calm, confident pace — slower than conversation.
  If a take finishes under 2:50, you rushed; over 3:10, tighten the
  pauses, not the words.
- **Pause** (a full breath) at every segment boundary (0:20, 1:05,
  1:45, 2:30) and right after each result lands on screen — give the
  audience one second to read the card before you explain it.
- Click exactly on the **▶ click** words in the table. If a result
  takes a beat to appear, keep talking — the sentence after the click
  is written to cover the wait.

**Numbers to stress** (slightly slower, slightly louder)

- **₹18,078** and **706,751** — the two P3 results.
- **46.25 hours** — the P6 resolution estimate.
- **0.5453** — say every digit: "zero point five four five three."
- The three headline scores with their baselines:
  **0.415 vs 0.239**, **0.735**, **0.248 vs 0.274**. The contrast is
  the point — land both numbers, don't swallow the baseline.
- The final line, slowest of all: *"One grid, three predictions,
  zero invented numbers."*

**Common mistakes to avoid**

- **Don't read JSON or field names aloud.** The result cards are the
  story; the raw response is not. Never say "pred underscore…" or
  spell out keys.
- **Don't claim savings or impact figures that aren't measured.**
  No "this will save TPCODL X crore" or "reduce losses by Y%" —
  we have validation metrics, not deployment outcomes. The honesty
  is the differentiator; protect it.
- **Don't improvise new sample inputs.** Only the verified values in
  the table are guaranteed to reproduce. A different date or circle
  can produce a different class and break the narration.
- **Don't apologise for the prototype UI or the free-tier host.**
  If it loads, it loads — say nothing about cold starts on camera.
- **Don't hide the weak spots if asked afterwards** — FSMTR/NOIRR
  (34 train rows), Emergency recall 0.133, P1's 50% training sample.
  They are in the README and AUDIT.md; naming them first builds
  more trust than any headline metric.
- Keep the cursor still while speaking. A wandering cursor reads as
  nervousness on video.

---

## 5. 30-Second Elevator Version

For Q&A, a corridor introduction, or if the slot is cut.
(~68 words ≈ 31 seconds at the same pace. No screen needed; if a
screen is available, show the dashboard home and click nothing.)

> GridSense-AI is team One Spirit's entry for the Odisha Energy
> Innovation Hackathon. Three LightGBM models on masked TPCODL data:
> fifteen-minute feeder demand forecasting, WAPE zero point two four
> eight; AT&C loss and theft detection, macro-F1 zero point four one
> five; and grievance routing — type, office, and resolution time —
> at zero point four zero nine. All live in one dashboard. One grid,
> three predictions, zero invented numbers.

If you get one follow-up sentence, use the strongest honest proof
point: *"Every value in the demo reproduces exactly from a fresh
clone — the app, the tests, and the audit trail are all public in
the repo."*
