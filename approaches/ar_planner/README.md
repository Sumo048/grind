# ar_planner — full-coverage grinding planner + audio termination

**Redirected approach.** The full 12-pass go/no-go made the force-vibration
roughness label a **well-powered negative** (rises with smoothing, +0.67;
worse drive-conditioned, +0.77 — reports/03, 03b). With no per-patch smoothing
label, a spatially-targeting autoregressive planner is not buildable on this
data. The prior force-AR version is archived under `archive_force_ar/`.

This builds what the data supports: a **full-coverage planner** over the object
extent (no per-patch roughness mask — rung-1 negative) + **audio-based
termination** through a clean interface.

- `planner.py` — entry points:
  - `coverage --pass pass_03` / `coverage-all` — full-coverage waypoint JSON(s)
    over the object extent; reuses the frozen
    `approaches/geometric/pipeline/` verbatim (read-only).
  - `terminate` — audio-progress termination replay (+ pass-count fallback).
- `audio_progress.py` — the single seam to the per-pass audio progress scalar:
  canonical `reports/03c_audio_progress.json` if present, else interim
  self-computation from the `/audio/raw` mcaps (reports/03b method +
  drive-conditioning). Swappable without touching the planner.
- `scripts/c_eval.py` — coverage sanity + termination replay/sensitivity + figs.
- `outputs/waypoints_pass_00..11.json` — 12 contract-validated coverage plans.
- `cache/` — `c_eval.json`, `audio_progress_interim.json`.
- `reports/` — `c1_coverage.md`, `c2_termination.md`, `final_report.md`,
  `c_coverage.png`, `c_termination.png`.
- `archive_force_ar/` — superseded force-AR planner (provenance only).

Status: coverage works on all 12 passes (100 % of occupied cells at the lane
pitch, contract-valid). Audio termination is wired but not yet trustworthy on
this single noisy run (raw trend −0.68; drive-conditioned interim −0.32; the
near-aborted pass_05 makes a single threshold fire prematurely) — default to
the pass-count fallback until reports/03c Part A confirms the signal. See
`reports/final_report.md`.

Object extent: per-pass adaptive canonical-plane z-band + occupancy grid +
closing + largest connected component (`planner.occupied_cells`) — the raw TCP
cloud is a trajectory, not a workpiece scan, and sits at a different height
each pass (reports/shared_layer_issues.md).

CPU-only, ≤4 threads, seeded; no model training, no GPU.
