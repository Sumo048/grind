# P19 — CNN regressor + EVERY improvement stacked (user: "test with all changes")

Combine all improvements developed across p6–p18 into one CNN-regressor grading test:
WIDE bands (≈ROI width), illum-normalized input, DENSE clean frames (p13 strict gate)
for early 0–5, frames_endsel (clean, 1/pass) for late + all-12, honest leave-one-
pass-out (frame-aggregated), within-regime split, inert plate-not-ROI control + per-
frame light-cancel (roi_minus_plate), 4 seeds + exact permutation p (sampled if >7
passes). `p19_cnn_kitchensink.py`, `outputs/p19_cnn_kitchensink_results.json`.

## Results

| setting | seam CNN ρ | perm p | plate CNN ρ (control) | note |
|---------|-----------|--------|------------------------|------|
| early 0–5 dense clean (n=570 patch, 6 passes) | **+0.486 ±0.202** | **0.21** | −0.357 | roi_minus_plate hand **+0.138** |
| all-12 endsel | +0.841 ±0.035 | 0.00 | +0.670 (p=0.013) | pass-6 STEP, plate rides it |
| late 6–11 endsel | −0.186 ±0.278 | 0.79 | +0.029 | dead |

Ladders (mean pred per pass):
- early: `{0:2.0, 1:1.5, 2:2.0, 3:2.5, 4:1.7, 5:3.9}` — **non-monotone**, +0.49 rides the
  pass-5 spike; passes 1 and 4 dip.
- all-12: `0–5 ≈ −1, 6–11 ≈ +1` — **binary early/late jump**, not a 12-step ladder.
- late: flat/slightly reversed.

## Verdict — RED holds; stacking every improvement does not rescue it

- **Early seam +0.486** is the best single number in the whole series, yet **fails**:
  perm p = 0.21 (n=6 needs ρ≥0.829 for p<0.05), ladder is non-monotone (driven by a
  pass-5 spike), seed std ±0.20 (unstable), and the per-frame light-cancelled feature
  collapses to +0.14 ≈ 0. Not a grinding signal.
- **All-12 +0.841** is significant only because it is the **pass-6 lighting/equipment
  step** (early all negative, late all positive); the **inert plate rides the same step
  to +0.670**. Confound, not grading.
- **Late** dead.
- Method instability is itself diagnostic: the seam-vs-plate margin **flips sign by
  method** — p18 contrastive gave plate ≫ seam (plate |ρ|=1.0), p19 regressor gives
  seam > plate at early — because all methods fit 6 noisy session-points differently.
  No robust grinding axis exists for them to agree on.

Floor unchanged: **1 session per grinding level** → grinding amount ≡ session identity.
Fix = recollect with several independent sessions per grinding level.
