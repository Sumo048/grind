# P21 — Native (un-reshaped) overlapping ROI-width patches + comparable plots

User-requested fixes, all applied (`p21_native_overlap.py`):
1. **No reshaping.** Earlier scripts resized each band to (64,24), stretching the
   native ~41px ROI width. Now patches fed at native pixel size; `Reg`/`Enc` both end
   in `AdaptiveAvgPool2d(1)` → variable HxW input, no resize anywhere.
2. **ROI-width windows, majority-in-ROI selection.** Window = full ROI width (41px) ×
   20px. A window is a seam/ROI patch if ≥50% of its area lies in the ROI polygon; a
   non-ROI control patch if majorly in the plate and ≤2% in ROI (area via integral
   masks). Window grid precomputed once (plate fixed).
3. **Overlapping windows** (stride 7) → many more patches (seam 55/frame, plate 82).
4. **More training steps** for the endsel settings (all-12, late) — 110 epochs — to
   cure the earlier underfit (they were stuck near init scale).
5. **z-scored predictions** (each seed's per-pass curve standardized) → common
   [-1,1]-ish axis, panels directly comparable; plate relabelled "non-ROI control
   (same session/light)". (Spearman is rank-based, so z-scoring changes only the axis.)

## Results (mean over 3 seeds)

| setting | seam/ROI ρ | non-ROI control ρ | significant (n=6 → |ρ|≥0.829) |
|---------|-----------|--------------------|-------------------------------|
| SupCon early 0–5 | +0.886 | **−0.943** | both; **control > seam** |
| CNN early 0–5 | +0.314 | −0.771 | neither (control closer) |
| CNN all-12 | +0.902 | +0.762 | both — pass-6 STEP |
| CNN late 6–11 | +0.314 | −0.714 | neither |

## Verdict — RED holds, now demonstrated AFTER every fix

The fixes were genuine improvements: native patches + denser overlap lifted the seam
SupCon ordering from +0.27 (p18, reshaped) to **+0.886** (significant, mostly monotone),
and the endsel panels now span the full range (underfit cured).

But the **non-ROI control rose with it and beats the ROI in every within-regime
(controlled) setting**: SupCon early control |0.94| ≥ seam |0.89|; CNN early control
0.77 vs seam 0.31; CNN late control 0.71 vs seam 0.31. The only setting that clears
n=6 significance (SupCon early) is the one where the **non-target control orders the
passes more cleanly than the seam**.

This is the textbook confound signature: improve the method → both ROI and non-ROI
improve together, because both read the same per-session exposure/WB/appearance, not
ROI grinding. The seam never cleanly beats the non-ROI control. all-12 remains the
pass-6 lighting/equipment STEP (both regions ride it).

Root limiter unchanged: 1 session per grinding level → grinding amount ≡ session
identity. Reproduce: `p21_native_overlap.py`, `outputs/p21_results.json`,
`outputs/p21_supcon_grading.png`, `outputs/p21_cnn_grading.png`.
