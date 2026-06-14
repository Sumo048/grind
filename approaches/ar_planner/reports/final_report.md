# ar_planner — final report (full-coverage planner + audio termination)

## One paragraph

The brief was redirected once the full 12-pass go/no-go made the force-vibration
roughness label a **well-powered negative** (rises with smoothing, +0.67;
worse after drive-conditioning, +0.77 — reports/03, 03b): there is no
per-patch smoothing label, so a spatially-targeting autoregressive planner is
not buildable on this data (the prior force-AR version is archived under
`archive_force_ar/`). This delivers what the data supports today: a
**full-coverage planner** over the object extent — geometry reused verbatim
from the frozen geometric pipeline, no per-patch roughness mask (rung-1
negative) — plus an **audio-based termination** consumed through a clean
interface. Coverage works on all 12 passes (100 % of occupied cells at the
lane pitch, contract-valid). Termination uses the **canonical, drive-conditioning-validated** audio signal
(reports/03c Part A = GREEN: global 1–10 kHz residual falls −0.64, survives
conditioning), consumed through a clean interface (swap from interim was
automatic) with a contact-coverage gate that removes the near-aborted pass_05.
That fixed the premature-stop failure (trigger now monotone in τ), but the
validated residual is non-monotonic across these 12 passes, so a single
threshold still can't robustly mark the smooth end on **one** run — the honest
end state is *wired, validated signal, gate working, needs repeat runs to
calibrate τ*; operator pass-count is the safe default until then.

## What was built

- `planner.py` — `coverage --pass <id>`, `coverage-all`, `terminate`.
  Full-coverage plan = per-pass adaptive z-band occupancy extent → frozen
  `segment`/`coverage`/`waypoints` → CONTRACT.md JSON; uniform score, no
  roughness mask. Termination = threshold on the audio progress scalar, with a
  pass-count fallback.
- `audio_progress.py` — the single seam to the per-pass audio scalar:
  canonical shared-layer artifact if present, else an interim self-computation
  from the mcaps (reports/03b method + drive-conditioning). Swappable without
  touching the planner.
- `outputs/waypoints_pass_00..11.json` — 12 contract-validated plans.
- `scripts/c_eval.py`, `cache/c_eval.json`, `reports/c_coverage.png`,
  `reports/c_termination.png`, `reports/c1_coverage.md`, `c2_termination.md`.

## What replay showed

1. **Coverage (C1):** all 12 plans cover 100 % of their occupied cells at the
   10 mm lane pitch (≥95 % required), each a single contiguous extent;
   0 contract violations. Areas 1.8–11.8 cm², 5–31 waypoints, paths 2–40 cm.
2. **Termination (C2):** reports/03c Part A landed **GREEN** — the
   drive-conditioned 1–10 kHz audio residual (pooled 4655-chunk model) falls
   with pass at **−0.64** (survives conditioning; raw −0.69). The interface
   picked up the canonical signal with no code change, and a contact-coverage
   gate removes the near-aborted pass_05. With the validated signal + gate the
   trigger is now **monotone in τ** (the spurious pass_05 stop is gone), but
   the residual is non-monotonic (rebounds at pass_06/pass_10) so first-cross
   (pass_04) and sustained (pass_11) diverge: **a single threshold still can't
   robustly mark the smooth end on one run.** End state: *wired, validated
   signal, gate working — needs repeat runs to calibrate τ.* Operator
   pass-count remains the safe default until then.
3. **No fictitious material removal simulated.** Full-coverage human passes
   contain no targeted-grind outcomes; nothing about closed-loop convergence
   is claimed.

## What a spatial label would add, and what would be needed to get one

This planner is **uniform full coverage** — it cannot spend more dwell on
rougher regions, skip already-smooth ones, or converge a targeted loop,
because **no per-patch smoothing label exists on this data**. A spatial label
would turn this from "grind everything every pass" into targeted finishing:
per-waypoint dwell ∝ local roughness, early-out on smooth regions, and a real
autoregressive plan (pass k targets where pass k−1 was still rough).

What it would take to get one (in dependency order):
1. **A per-patch smoothing signal at all.** Force-vibration is out (powered
   negative). Audio is the only modality that trends correctly but is a
   **single global scene mic** — one scalar per pass, not per-waypoint. A
   spatially-resolved version needs a **beam-formed or multi-mic array**, or a
   contact-coupled acoustic sensor on the tool — new hardware, out of this
   data layer. This is the shared layer's open question (per-patch audio
   study); this approach is built to consume it the moment it exists.
2. **Drive-decoupling that survives.** Even the global audio must clear
   drive-conditioning (reports/03c Part A); the interim check already halves
   its trend. A per-patch label inherits the same threat and must be
   conditioned on local feed/force.
3. **Registered sensing for the spatial frame.** Targeting needs the label in
   the object frame; today vision is unregistered and depth is dead
   (reports/01, 03) — see also the color-camera registration negative in
   reports/shared_layer_issues.md.
4. **Repeat runs + the rough-end passes.** One object, one run cannot separate
   surface change from tool-wear/warmup drift; calibration of any threshold
   (spatial or termination) needs repeats.

Until (1)–(3) exist, the honest deliverable is **full coverage with an audio
termination interface ready to switch on** — and the per-patch label is the
shared layer's question to answer, not this approach's to invent (STOP
condition honored: no per-patch label was fabricated).

## Artifacts

- `planner.py`, `audio_progress.py`, `scripts/c_eval.py`
- `outputs/waypoints_pass_00..11.json`
- `cache/c_eval.json`, `cache/audio_progress_interim.json`
- `reports/c1_coverage.md`, `c2_termination.md`, `c_coverage.png`,
  `c_termination.png`, this file
- `archive_force_ar/` — the superseded force-AR planner (provenance only)
