# Phase 2 — Per-point geometric roughness

Implementation: `pipeline/roughness.py`; runner `scripts/02_roughness.py`
(checkpointed per pass to `outputs/checkpoints/roughness_<pass>.npz`,
resumable). Runtime ≈ seconds per pass on 4 threads — far below the 30 min
checkpoint threshold, checkpointing kept anyway for downstream reuse.

## Features (scales from Phase 1)

1. **Normal variance** — PCA normals at r=3 mm gated on planarity
   (s2/s1 ≥ 0.15, n ≥ 20); feature = 1 − resultant length of valid neighbor
   normals in an r=7.5 mm (u,v) disk; nan where < 10 valid neighbors.
2. **Quadric residual** — RMS height residual to a ridge-regularized
   (λrel = 1e-3) quadric in (u,v) over r=7.5 mm disks; degrades to along-lane
   detrended texture on single-lane stretches instead of blowing up.
3. **Combined score** — nan-aware mean of robust z-scores using **frozen
   pass_00 calibration** (`outputs/checkpoints/calibration.json`:
   qres med=482 µm, scale=388 µm; nvar med=0.081, scale=0.071).
   Per-pass normalization is deliberately avoided — it would erase the
   cross-pass shrinkage Phase 5 measures.

## Results

| | pass_00 | pass_01 | pass_02 |
|---|---|---|---|
| normal valid (PCA well-conditioned) | 39 % | 51 % | 65 % |
| normal-variance defined | 67 % | 85 % | 92 % |
| combined defined | 100 % | 100 % | 100 % |
| quad resid p50 / p90 (µm) | 482 / 1217 | 723 / 5166 | 1101 / 1571 |
| combined z p50 / p90 | −0.10 / 1.33 | 0.85 / 6.72 | 1.00 / 4.99 |

Quad-residual magnitudes (0.2–1.6 mm typical) sit in the same band as the
shared layer's per-patch height std (0.29–0.67 mm) and whole-pass quadric
residual (1.1–2.7 mm) — the feature measures the same physical quantity at an
intermediate scale, as intended.

## Early warning for Phase 5 (recorded now, before thresholds are chosen)

The combined score **rises** with pass index (median z: −0.10 → 0.85 → 1.00).
If the surface were the dominant term this should fall. This reproduces the
go/no-go finding that the TCP-scatter geometric proxy increases across these
three late passes (height std 0.29 → 0.35 → 0.67 mm) — i.e. the proxy tracks
tool-path scatter / drive conditions more than surface state. **Consistent
with reports/03_go_no_go.md, so no STOP condition**; the pipeline continues
and Phase 5 will quantify the failure mode against the force label.

pass_01's p90 quad residual (5.2 mm) is driven by its −13 mm height
excursions (deep lanes relative to the canonical plane) — large-scale
tool-path geometry leaking into the texture feature despite local detrending.
[INFERRED] Treated as genuine "this proxy is contaminated" signal rather than
data to be cleaned away; an outlier gate would amount to tuning the answer.
