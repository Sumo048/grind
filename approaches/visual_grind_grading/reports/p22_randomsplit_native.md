# P22 — Leaky random-within-pass split on native-patch pipeline (vs honest LOPO)

User's original "anchor patches from each pass" idea, run on the p21 native-overlap
pipeline. RANDOM within-pass split: each pass's patches split ~70/30 train/test, so
**every pass (=every session) appears in both train and test**. SupCon builds anchors
for ALL K passes (incl. the test pass) → test patch graded against its own session's
anchor. CNN regressor trained on 70%, predicts 30%. 3 seeds, z-scored.
`p22_randomsplit_native.py`.

## Results — leaky vs honest LOPO (p21)

| setting | seam RANDOM | non-ROI RANDOM | seam LOPO | non-ROI LOPO |
|---------|------------|-----------------|-----------|--------------|
| SupCon early 0–5 | **1.000** | 0.943 | 0.886 | −0.943 |
| CNN early 0–5 | **1.000** | 0.943 | 0.314 | −0.771 |
| CNN all-12 | **1.000** | 0.909 | 0.902 | 0.762 |
| CNN late 6–11 | **0.943** | 0.600 | 0.314 | −0.714 |

## What the leaky graphs show

1. **Leak inflates seam to ≈1.0 in every setting**, including the ones the honest LOPO
   could not order: CNN early 0.31→1.00, CNN late 0.31→0.94. This is **memorization** —
   a test patch's own session is in training, so the model recognizes the session and
   recovers the pass trivially. Red curves hug the diagonal with tiny seed variance.
2. **The non-ROI control also inflates** (0.94 / 0.94 / 0.91 / 0.60). The leak is
   recoverable from the never-target plate region too → what is memorized is **per-
   session appearance**, not seam grinding. If the signal were grinding it could not
   ride the inert plate.

## Verdict

The random-within-pass split measures **memorization of the 6/12 sessions**, not
grinding generalization. The gap between the leaky column (≈1.0) and the honest LOPO
column (0.31 early/late) **is** the leakage magnitude. The user's per-pass-anchor idea
falls in the leaky column: near-perfect, but the identical procedure works on bare
plate, so it grades sessions, not grinding. **LOPO is the only split that keeps the
test session out of training; under it the ROI never beats the non-ROI control.** RED
unchanged. Reproduce: `p22_randomsplit_native.py`, `outputs/p22_results.json`,
`outputs/p22_supcon_grading_randomsplit.png`, `outputs/p22_cnn_grading_randomsplit.png`.
