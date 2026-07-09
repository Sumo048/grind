# P10 — Grading the detector-selected ROI (cleanest confound-controlled test)

Final grading test on the robust pipeline: the matched CNN detector (p7, thr 0.65)
selects ROI=seam blocks per frame inside the plate; **plate-not-ROI** blocks are the
inert baseline (same plate material, same lighting). Frame = independent unit;
within-regime leave-one-pass-out Spearman of mean-feature vs pass (controls the
pass-6 lighting/equipment step). Added a **seam-minus-plate** feature (per-frame
seam mean − plate mean) that cancels shared per-frame lighting/exposure.
`p10_grade_roi.py`.

## Within-regime LOPO Spearman (texture = illumination-robust) — sampling matters

At a low frame cap (≤20/pass) the seam showed a faint within-early edge (+0.24);
with **dense sampling (≤60/pass, n=238 early / 202 late frames)** it **collapses**,
reproducing the Phase-4 small-sample-artifact finding:

| region | early texture @≤20 | **early texture @≤60** | late @≤60 | all-12 @≤60 |
|--------|--------------------|------------------------|-----------|-------------|
| roi_abs (seam)             | +0.24 | **+0.013** | +0.063 | +0.637 |
| plate_not_roi (baseline)   | −0.64 | −0.803 | −0.254 | +0.533 |
| roi_minus_plate (lighting-cancelled) | +0.20 | **−0.061** | −0.087 | +0.721 |

(color within-regime strongly negative everywhere = per-session colour nuisance;
high only all-12. Texture is the meaningful channel.)

## Reading

- The faint within-early seam edge was a **small-sample artifact**: at 238 early
  frames the seam within-regime texture is **+0.01** and the lighting-cancelled
  seam−plate contrast is **−0.06** — i.e. **no within-illumination grinding order**.
- The plate baseline's strong negatives (−0.80) are the leave-one-pass-out
  signature of an inert region with no signal (anti-correlated extrapolation over
  ~6 passes), not evidence of anti-grinding. The seam is not meaningfully above it
  in a monotonic-positive sense; it is simply flat (~0).
- The only **strong** numbers are all-12 (+0.64–0.72) — the pass-6
  lighting/equipment step, a confound the bare plate shares (+0.53).

## Verdict — RED, confirmed via the cleanest setup

Even with the robust CNN ROI detector + same-material plate-not-ROI baseline +
per-frame lighting-cancelled feature + dense sampling, the seam does **not** grade
by pass within constant illumination. This independently reproduces Phase 4. Root
limiter unchanged: **1 session per pass** (pass index confounded with per-session
exposure/WB/lighting) + the neutral→blue lighting & green→blue-glow equipment
change at pass 6. A clean test needs re-collection: several sessions PER grinding
level (break 1-session/pass), locked exposure/WB, constant illumination (no blue
LED), single grinder, grinder-lifted surface frame per pass — then re-run this
exact ROI→grading pipeline.
