# P16 — Wide patches (≈ ROI width) for grading

User insight: a 12px sliver can't encode the seam's full cross-section (ground-band
width, bead-flush profile); patches should be ~as wide as the ROI. Tested wide
horizontal bands across the seam, widths {12, 41(=ROI), 60, 80}px × 24px tall, tiled
along the seam length; seam vs same-size plate-not-ROI band. `p16_wide_patches.py`
(clean frames_endsel, 1/pass) and `p16b_dense_wide.py` (all clean early frames).

## On 1 clean frame/pass (n=6) — wide helps

| width | seam early hand / cnn | plate early hand / cnn |
|-------|------------------------|-------------------------|
| 12 (sliver) | 0.65 / 0.66 | −0.64 / −0.37 |
| 41 (≈ROI)   | 0.73 / **0.83** | −0.88 / 0.03 |
| 60          | 0.63 / 0.83 | −0.94 / −0.03 |
| 80          | 0.69 / 0.71 | −0.61 / −0.54 |

Wide ≈ROI patches raise the seam early-CNN 0.66 → 0.83; the inert plate stays
negative. The insight has merit at this sample size.

## Decisive: wide patches + DENSE clean sampling (95 clean early frames)

| width | seam hand (perm p) | seam CNN | plate hand | plate CNN |
|-------|--------------------|----------|------------|-----------|
| 41 (ROI) | −0.142 (0.172) | +0.543 | −0.702 | −0.429 |
| 60       | −0.307 (0.225) | +0.714 | −0.720 | +0.600 |

The wide-patch lift is a **small-sample artifact**, same as narrow patches (p14→p13):
- Hand-features collapse +0.73 → **−0.14/−0.31** (n.s.) with dense sampling.
- CNN stays +0.54/+0.71 but the **inert plate also reaches +0.60** (W60) → the CNN is
  reading per-session exposure drift (early passes are time-ordered), present on the
  plate too, not seam grinding. Seam's edge over plate is inconsistent across widths.
- Hand (−0.14) vs CNN (+0.71) disagree on identical data → method-unstable, no robust
  signal.

## Verdict — RED stands; patch width is not the bottleneck

Wider patches were a sound idea and improved the n=6 cut, but the improvement
evaporates under dense sampling + the plate baseline — the same small-sample mirage
seen with clean-frames-only. Root limiter unchanged: 6 early passes = 6 time-ordered
single sessions; exposure drift is the axis every method reads, on seam and plate
alike. Reproduce: `p16_wide_patches.py`, `p16b_dense_wide.py`.
