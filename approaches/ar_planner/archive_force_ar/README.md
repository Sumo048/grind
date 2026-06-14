# ARCHIVED — superseded force-based autoregressive planner

This directory holds the earlier version of `ar_planner`, built when the brief
was a **spatially-targeting autoregressive planner** driven by a per-patch
**force-vibration** roughness label.

**Why superseded.** The full 12-pass go/no-go (reports/03_go_no_go.md,
03b_label_robustness.md, commit dc0b7ed) showed the force-vibration label is a
**well-powered NEGATIVE**: raw 20–200 Hz vibration *rises* with smoothing
(corr +0.67) and drive-conditioning makes it worse (+0.77). There is no
per-patch smoothing label to drive an AR planner. The approach was redirected
to a **full-coverage planner with audio-based termination** (see the parent
dir: `planner.py`, `audio_progress.py`, `reports/c*`).

What remains valid here:
- `reports/p3_persistence_validation.md` — the persistence RED verdict; its
  conclusion (no transferable per-patch force signal) is consistent with and
  predates the well-powered force negative.
- The frozen-pipeline reuse pattern and the `occupied_cells` extent idea were
  carried forward (improved to an adaptive z-band) into the new `planner.py`.

These files are kept for provenance only; they are not maintained and import a
`planner_force_ar.py` API that no longer exists at the package root.
