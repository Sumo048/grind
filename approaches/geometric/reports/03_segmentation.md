# Phase 3 — Threshold + clustering

Implementation: `pipeline/segment.py`. DBSCAN written directly on a (u,v)
KD-tree — sklearn is absent from the shared venv and installing packages is
off-limits while the other agent trains (resource contract), logged here
rather than in shared_layer_issues.md since it is an environment constraint,
not a shared-layer bug.

## Parameters

| param | value | rationale |
|---|---|---|
| τ (combined-z threshold) | 1.0 default | [INFERRED] one robust σ above pass_00 median; swept 0.5–3.0 here and finely in Phase 5 |
| DBSCAN eps | 7.5 mm | feature support scale; bridges adjacent sweep lanes |
| min_samples | 15 | [INFERRED] well below typical eps-neighborhood occupancy (~10²–10³ pts), so core status is about spatial contiguity, not density noise |
| min cluster size | 50 pts | [INFERRED] rejects single-lane flickers shorter than ~1 s of contact |

Clustering is DBSCAN rather than region-growing: region-growing needs
normal-continuity across neighbors, and 35–61 % of points have no valid PCA
normal (single-lane neighborhoods, Phase 2) — growth would stall on every
lane gap. DBSCAN on (u,v) with eps ≥ lane spacing has no such dependence.

## Results (flagged fraction of points / clusters / flagged area fraction)

| τ | pass_00 | pass_01 | pass_02 |
|---|---|---|---|
| 0.5 | 0.37 / 6 / 0.50 | 0.57 / 6 / 0.49 | 0.64 / 4 / 0.61 |
| 1.0 | 0.28 / 5 / 0.42 | 0.45 / 5 / 0.41 | 0.50 / 4 / 0.50 |
| 2.0 | 0.01 / 1 / 0.05 | 0.34 / 6 / 0.27 | 0.29 / 3 / 0.28 |
| 3.0 | 0.00 / 0 / 0.00 | 0.22 / 6 / 0.21 | 0.26 / 2 / 0.19 |

Clusters are few (≤6) and large — flagged points are spatially coherent, so
the threshold+cluster stage behaves structurally as intended (it produces
clean workable regions, not salt-and-pepper noise).

**But the monotonicity precondition fails at every τ:** flagged fraction
*rises* with pass index (e.g. τ=1.0: 0.28 → 0.45 → 0.50) and is far from
empty on the final pass. Carried forward to Phase 5 for quantification
against the force label; consistent with the go/no-go proxy-contamination
finding, so no STOP.
