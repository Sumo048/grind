# Phase 1 — Input cloud characterization & roughness scale selection

## What the "point cloud scan" actually is

There is no registered depth/scan data (depth stream empty dataset-wide;
stereo-IR fallback non-viable at ~11.74 mm/disparity-step — reports/03_go_no_go.md §b).
The only per-pass geometry is **`tip_xyz`: the grinder-tooltip contact
trajectory** — TCP path scatter at 500 Hz, sub-mm-validated FK, in `ur20_base`.

Consequences (stated once here, inherited by every later phase):

- The cloud is a **bundle of 1-D sweep lanes**, not an area scan. Occupied
  2.5 mm-cell area is 400–1256 mm² vs a ~19,000 mm² bounding box — between
  lanes there is **no data**.
- "Geometric roughness" computed on it = **local height texture of the tool
  path** (surface texture ⊕ tool-path variation ⊕ FK noise), exactly the
  proxy the go/no-go report flags as "not a clean geometric-roughness
  measurement". This approach proceeds anyway by design (the point of the
  exercise); the evaluation in Phase 5 is what decides if the proxy carries
  signal.

## Cloud statistics (object frame, contact samples only)

| pass | session | N pts | (u,v) span mm | occupied mm² | NN dist p50 µm | height range mm |
|---|---|---|---|---|---|---|
| pass_00 | 155816 | 10,644 | 192 × 101 | 913 | 23 | −5.6 … +10.0 |
| pass_01 | 155855 | 19,061 | 158 × 97 | 1256 | 18 | −13.1 … +8.3 |
| pass_02 | 160103 | 10,181 | 101 × 96 | 400 | 16 | −0.2 … +12.2 |

Height ranges of ±5–13 mm are large-scale geometry (residual tilt/curvature of
the contact surface relative to the pass-00 canonical plane, plus tool-path
height variation) — not texture. Roughness features must therefore be
**detrended locally** (residual to a local fit), never raw height.

## Neighborhood structure (the curve problem)

Fraction of neighborhoods that are essentially collinear (PCA s2/s1 < 0.1):

| pass | r=3 mm | r=5 mm | r=7.5 mm | r=10 mm |
|---|---|---|---|---|
| pass_00 | 0.49 | 0.45 | 0.41 | 0.38 |
| pass_01 | 0.42 | 0.39 | 0.34 | 0.34 |
| pass_02 | 0.32 | 0.22 | 0.15 | 0.12 |

⇒ Even at r=10 mm, 12–38 % of points see only one sweep lane. A plain PCA
surface normal is rotationally degenerate there, and an unregularized quadric
h(u,v) fit is rank-deficient. Mitigations adopted:

1. **Quadric residual**: ridge-regularized least squares of height h on
   (1, u, v, u², uv, v²) over the (u,v)-disk neighborhood. In the degenerate
   cross-lane direction the ridge shrinks the fit to the mean, so the residual
   degrades gracefully to *along-lane* height texture instead of exploding.
2. **Normals**: 3-D PCA at r_normal; a normal is *valid* only if planarity
   s2/s1 ≥ 0.15 and n ≥ 20. Invalid normals fall back to the canonical plane
   normal (plate is near-flat; max local slope from height range ≈ 7°)
   and are excluded from the normal-variance feature.

## Noise floor & scale choice

Median RMS residual to a local plane (signal ⊕ noise) by radius:

| pass | r=2 mm | r=3 mm | r=5 mm | r=7.5 mm | r=10 mm | r=15 mm |
|---|---|---|---|---|---|---|
| pass_00 | 29 µm | 44 µm | 60 µm | 67 µm | 103 µm | 284 µm |
| pass_01 | 29 µm | 44 µm | 60 µm | 67 µm | 103 µm | 284 µm |
| pass_02 | 33 µm | 48 µm | 93 µm | 175 µm | 205 µm | 336 µm |

At r=2 mm a neighborhood is almost purely consecutive along-path samples of a
smooth trajectory ⇒ the ~30 µm residual is the best available estimate of the
**FK/sensing jitter floor**. Residual grows ×2–6 by r=7.5–10 mm ⇒ structure
above the noise floor exists at those scales. Go/no-go reference points:
shared-layer per-patch height std 290–670 µm (10 mm patches), whole-pass
quadric residual 1.1–2.7 mm.

**Chosen scales** (calibrated on pass_00 only; pass_01/02 held out):

| parameter | value | rationale |
|---|---|---|
| r_normal | 3 mm | ~500 neighbors; residual 44 µm ≈ floor ⇒ stable normals where 2-D |
| r_var (normal variance) | 7.5 mm | sub-patch; residual 2–5× floor ⇒ texture resolvable |
| r_quad (quadric residual) | 7.5 mm | same; keeps feature support ≤ patch eval unit (10 mm) |
| ridge λ | 1e-3 · n · mean(diag AᵀA) | [INFERRED] standard relative Tikhonov; only active in degenerate directions |
| planarity gate | s2/s1 ≥ 0.15, n ≥ 20 | from the collinearity table above |

[INFERRED] markers:
- [INFERRED] Lane spacing < 7.5 mm "often enough": 51–85 % of r=7.5 mm
  neighborhoods see ≥2 lanes (s2/s1 ≥ 0.1). Accepted; the normal-variance
  feature is simply undefined on single-lane stretches and the combined score
  falls back to the quadric component there.
- [INFERRED] The 30 µm small-scale residual is treated as the noise floor;
  it may still contain real fine texture (unverifiable without an
  independent scan).
- [INFERRED] Per-pass material removal "tens of µm…1 mm" (go/no-go §b) is
  taken as the magnitude of *texture change*; our features target texture
  *level*, which per the shared layer's height_std is 290–670 µm ≫ 30 µm
  floor, so the feature is at least numerically resolvable. Whether it tracks
  surface state is exactly what Phase 5 tests.

## Status vs go/no-go

No contradiction so far: the go/no-go verdict (b) rules out *depth-sensor*
geometry; this pipeline runs on TCP path scatter, which the same report
already characterizes as a confounded proxy. Expectation management: Phase 5
may well reproduce the report's negative monotonicity finding — that outcome
would *confirm*, not contradict, reports/03_go_no_go.md.
