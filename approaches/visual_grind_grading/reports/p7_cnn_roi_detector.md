# P7 — Robust CNN ROI detector (plate-restricted, context patches, lighting-robust)

Rebuilt the ROI detector per request: (1) relabel with explicit polygons —
ROI = seam, domain = plate; sample **only inside the plate**, positives = blocks
≥60% in ROI, negatives = plate-not-ROI (surroundings excluded by design);
(2) small **CNN** instead of logistic regression; (3) **1.2× context** — a 20×20
label block is classified from a 24×24 window (resized to 32×32); (4) threshold
**tuned last**.

- Samples: `p7_build_samples.py` — 36 288 context patches over ≤20 seam-visible
  frames/pass, 14.9 % positive.
- Model: `p7_cnn_train.py` — TinyNet (3 conv + GAP + linear, **23 873 params** ≪ 5M),
  GPU bf16, class-balanced BCE, **color/brightness-jitter augmentation** (robust to
  the neutral→blue cast), leave-one-pass-out.

## Results (leave-one-pass-out, pooled held-out)

| metric | logreg (whole scene, p6) | **CNN (plate-only, p7)** |
|--------|--------------------------|---------------------------|
| F1 @0.5 | 0.52 | **0.69** |
| precision @0.5 | 0.36 | **0.59** |
| recall @0.5 | 0.91 | 0.84 |
| accuracy @0.5 | 0.87 | **0.89** |
| neutral 0–5 F1 | 0.57 | **0.72** |
| blue 6–11 F1 | 0.48 | **0.67** |

Cross-lighting generalization is the big win (blue F1 0.48→0.67) from
plate-restriction + context + jitter aug. Per-pass held-out F1 spans 0.63–0.78.

## Threshold sweep (tuned last; pooled LOPO)

| thr | P | R | F1 |
|-----|---|---|----|
| 0.50 | 0.593 | 0.835 | 0.694 |
| **0.65** | **0.673** | **0.754** | **0.712** (best F1) |
| 0.80 | 0.766 | 0.613 | 0.681 |
| 0.90 | 0.827 | 0.449 | 0.582 |

Pick by use: **0.65** for balanced detection; **0.80–0.90** for high-precision
seam-only selection (fewer false positives, lower recall). Remaining FPs are
boundary blocks hugging the seam (40–60 % ROI overlap, labeled negative) — a
labeling-edge effect, not scatter (`outputs/roi_cnn/*.png`, neutral + blue).

Weights: `outputs/roi_cnn/roi_cnn.pt`. Detector is robust and plate-restricted →
ready to drive grading block-selection.

## Fix — matched train/inference labeling (12px operating block)

The first version labeled the 20px block but inference (p8) paints 0.6× = 12px
sub-blocks → train/inference mismatch (the detector optimized the wrong target,
recall ~0.56 at f=0.6). Fixed by labeling training on the **12px operating block**
we actually paint, 12px grid, **same 24px decision window** (= 1.2× the 20px
decision scale = 2.0× the 12px block — identical pixels). Now train == inference.

Retrained LOPO (26 784 samples, 14.5% pos):

| metric | mismatched | **matched (12px)** |
|--------|-----------|---------------------|
| recall @0.5 | ~0.56 (deployed, f=0.6) | **0.91** |
| F1 @0.5 | 0.63 | 0.63 |
| best F1 | 0.71 @0.65 | **0.70 @0.80** |
| neutral / blue F1 | 0.72 / 0.67 | 0.70 / 0.58 |

Threshold sweep best F1 **0.703 @ 0.80** (P 0.68 / R 0.72); recall 0.91 @0.5,
0.84 @0.65. Viz (`outputs/roi_cnn/*.png`, thr 0.80): tight dense 12px seam band on
neutral passes; blue passes slightly sparser (blue benefits from a lower
threshold). p8's multiscale sweep was exploratory and is superseded by this
matched native config (12px paint, 24px window). Grading uses this detector.
