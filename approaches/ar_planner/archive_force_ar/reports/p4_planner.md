# ar_planner Phase 4 — planner build (offline replay, post-RED-verdict)

**Standing context.** Phase 3 (`reports/p3_persistence_validation.md`)
returned **RED**: the cross-pass persistence signal decomposes into the
strip/edge patch-type artifact (the R²) and a spatially persistent
operator-drive pattern (the rank correlation), with independent failures of
controllability (§5) and absolute termination (§6). That report ended with
"no planner, no waypoints, pending human review." This phase was built
**after and under explicit instruction** — the human review decision — as an
offline replay exercise that honors every constraint the validation imposed.
It is not a claim that the planner is justified by the data; Phase 5
evaluates exactly how unjustified it is.

## Constraints honored (verdict → implementation)

| # | p3 source | Constraint | Implementation |
|---|---|---|---|
| C1 | §2b, §3 | De-confound labels against operator drive; the per-sample 2-exponent y_resid model under-corrects (no dwell term) | Per-patch OLS of `log_vib_mean` on **log normal-force, dwell, log feed + strip/edge stratum (iv>0)** — the exact covariate set whose partialing collapsed persistence to r=+0.006. Residuals are the planner's field values. Fit on pass k−1 only; never refit on the target pass. |
| C2 | §4 | Field decorrelates in 10–20 mm along-strip; no interpolation where correlation is gone | Nadaraya–Watson Gaussian kernel, **bandwidth 10 mm** (lag-1 decorrelation). Cells farther than **20 mm** (2 patches) from any measurement carry **no field value**: they are "unknown" and are planned as **grind, not skip**. |
| C3 | §6 | Label-threshold termination infeasible (AUC 0.62, best threshold acc 0.61–0.63) | Termination implemented as **relative improvement** of the predicted field vs the pass-1 field (flagged-fraction ratio at fixed τ). The criterion and its 0.9 threshold are **placeholders**; absolute termination is **uncalibratable on this data** and every artifact says so. |
| C4 | §5 | No evidence grinding effort reduces the subsequent label | No material-removal simulation anywhere; loop convergence is **not** claimed (Phase 5, eval item 4). |
| R1 | force_supervised phase 1 | Pre-contact observations carry no roughness signal | Pass-1 mask is **object-extent only**; no learned or heuristic roughness mask exists before first contact. |

## Pass-1 cold start (workpiece-extent mask)

**The raw TCP contact cloud is not the workpiece.** It conflates three
things (see reports/p6_visualizations.md panel a, colored by height):
the **grind seam** (z≈0, the canonical plane is the fitted mean plane of
this cloud); a **transit arc** where the tool climbs the fixturing clamps
(z up to +10 mm) and drops off the plate edge (z down to −5 mm); and a
**left repositioning blob** (off-plate, spatially disconnected). Building
the mask from the full cloud makes the planner target all three — the
morphological closing even bridges the clamp arc to the seam into one
cluster, so the coverage path oscillates seam↔corner. (This was a real bug,
caught on the image overlay; the fix is below.)

Mask = three steps (`planner.occupied_cells`):
1. **Canonical-plane z-band** |z − median z| ≤ 2.5 mm (~1.4 robust σ):
   keeps the planar seam, cuts the clamp arc, edge drop-off, and the arc's
   near-plane lower tail (at 3 mm that tail re-enters and tilts the seam's
   PCA, collapsing the boustrophedon to one diagonal lane and dropping
   cell-coverage to 52 %; at 2.5 mm the extent is a clean 10 mm-wide seam,
   100 % coverage).
2. **Occupancy grid** at 5 mm (half lane pitch) + **morphological closing**
   with a 5×5-cell structure (fills gaps ≤ 2 cells = one lane pitch). Chosen
   over an alpha shape: anisotropic lane bundle, reuses the occupancy-cell
   paradigm of the frozen `segment.occupied_area_m2`, no new dependency.
3. **Largest connected component**: drops the off-plate blob, which survives
   the z-band but is disconnected from the seam.

Caveat inherited from the data layer: even after this, the observable extent
is only the *contacted grind region* — it underestimates the true plate face
(only the seam was contacted) and the boundary is unknowable without
registered vision (reports/03_go_no_go.md §b; reports/p7_image_overlay.md).

Result: 43 occupancy cells (10.8 cm²), 1 cluster (the seam), 33 waypoints,
flagged_area_fraction = 1.0, uniform score → uniform dwell.

## Pass-k planner

1. Per-patch labels of pass k−1 from the frozen `force_supervised/cache`
   (`phase0_inventory.json` + `samples_<pass>.npz`; drive covariates via
   `effort_features` from our `scripts/p3_validate.py`).
2. C1 residualization (fit R² on pass_00: 0.81; pass_01: 0.76 — i.e. drive +
   stratum explain ~4/5 of patch-label variance, the verdict in regression
   form).
3. C2 kernel field over the extent cells (extent = union of all clouds seen
   up to pass k−1); unknown cells forced to grind with score τ+1e−6 — a
   "must visit because unmeasured" marker, not a roughness magnitude.
4. Threshold τ (default 0.0 = "rougher than the drive model expects") →
   frozen `segment.segment` (KD-tree DBSCAN) → frozen `coverage.cluster_path`
   (boustrophedon) + `coverage.order_clusters` (greedy TSP) → frozen
   `waypoints.build_document`/`write` (contract validation at write time).

Grid-adapted DBSCAN parameters, passed through the frozen functions' existing
arguments (defaults assume raw-cloud density): `eps=7.5 mm` (unchanged),
`min_samples=3` (a chain-interior 5 mm cell sees itself + 2 neighbors within
eps; 4 would erase the 1–2-cell-wide lane chains), `min_cluster_pts=10`
(≥2.5 cm²).

## Reuse and attribution

`segment.py`, `coverage.py`, `waypoints.py`, `cloud.py` are imported
verbatim and read-only from the frozen `approaches/geometric/pipeline/`
(with `sys.dont_write_bytecode` so the frozen tree is never written to).
The only glue is `planner._paths`, needed because the frozen
`build_coverage` assumes scores live on the surface cloud itself, whereas
here scores live on grid cells; it calls the frozen `cluster_path` /
`order_clusters` with identical semantics. Output documents come from the
frozen `build_document` with the `approach` field and the roughness
definition/units overridden (the contract schema's `validate()` constraints
all still apply and are enforced by `write()`).

## Emitted artifacts (all contract-validated, schema 1.0)

| file | source pass | n_wp | clusters | flagged frac | unknown cells |
|---|---|---|---|---|---|
| `outputs/waypoints_pass1_full_coverage.json` | pass_00 (extent only) | 33 | 1 | 1.000 | — |
| `outputs/waypoints_pred_pass_01.json` | pass_00 labels | 19 | 2 | 0.581 | 0.0 % |
| `outputs/waypoints_pred_pass_02.json` | pass_01 labels | 16 | 1 | 0.357 | 1.4 % |

`waypoints.validate()` re-run on all three files post hoc: **0 violations**.

Termination status (relative, C3): pass_01 field vs pass-1 field over the
43 common seam cells: flagged fraction 0.58 → 0.56, relative improvement
**0.04** → do not terminate. The number is reported for completeness; replay
cannot validate it (Phase 5 / final report).

Entry points: `planner.py pass1`, `planner.py passk --prev <pass> [--tau]`,
`planner.py terminate --prev <pass>`. CPU-only, ≤4 threads, ~seconds.
