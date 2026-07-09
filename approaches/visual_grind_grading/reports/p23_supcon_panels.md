# P23 — SupCon (honest LOPO) on all-12 & late, 3-panel (matches CNN regressor figure)

Extends p18/p21 SupCon (which graded only early 0–5) to all-12 and late 6–11, honest
leave-one-pass-out anchor-distance, same native overlap ROI-width patches, z-scored,
seam/ROI vs non-ROI control. 3-panel layout matching `p21_cnn_grading.png`.
`p23_supcon_panels.py`, `outputs/p23_supcon_grading.png`.

## Results (mean over 3 seeds)

| panel | seam/ROI ρ | non-ROI control ρ | read |
|-------|-----------|--------------------|------|
| early 0–5 (dense clean) | +0.886 | **−0.943** | within-regime; **control > seam** |
| all-12 (endsel) | +0.895 | +0.517 | pass-6 STEP (both jump 5→6); seam edges |
| late 6–11 (endsel) | +0.600 | **−0.886** | within-regime; **control > seam** |

## Verdict — same as the CNN regressor

In **both within-regime panels** (early 0–5 and late 6–11, where lighting is constant
so only grinding could distinguish passes) the **inert non-ROI control orders the passes
more cleanly than the seam**: |0.94| > |0.89| early, |0.89| > |0.60| late. SupCon only
"wins" on all-12 (+0.90 vs +0.52), where the curves show a clear cliff at pass 5→6 —
the pass-6 lighting/equipment step — which the plate also rides; within each regime the
curve is flat/jagged.

So SupCon reproduces the CNN-regressor result across all three regimes: the orderable
axis is per-session appearance (exposure/WB + the pass-6 step), not ROI grinding. RED.
Reproduce: `p23_supcon_panels.py`, `outputs/p23_results.json`.
