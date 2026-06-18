# ar_planner C1 — full-coverage planner (12-pass)

Runner: `planner.py coverage-all`; evaluation `scripts/c_eval.py`; numbers
`cache/c_eval.json`; figure `c_coverage.png`. CPU, ≤4 threads.

## What this is

A **full-coverage** spatial planner. There is **no per-patch smoothing label**
to target (force-vibration is a well-powered negative — rises with smoothing,
reports/03/03b; rung 1 already showed pre-contact observations carry no
per-patch signal), so the plan covers the **object extent only**, with a
**uniform** per-waypoint score. Coverage geometry is the frozen
`approaches/geometric/pipeline/{segment,coverage,waypoints}` (cluster →
boustrophedon → greedy TSP → CONTRACT.md JSON), reused verbatim; the only glue
is `planner._paths` (scores live on grid cells here, not the raw cloud).

## Object-extent mask (`planner.occupied_cells`)

The raw TCP contact cloud is a trajectory, not a surface scan, and across the
12 passes it is **heterogeneous**: per-pass median contact height ranges −3 to
+13 mm (re-fixturing / unmeasured TCP offset — the offset does NOT cancel
across these passes; reports/03 note 4) and the contact z-spread (robust σ)
ranges 0–6 mm. Some passes also contain the tool **climbing the fixturing
clamps** (z up to +10 mm above the plane) and off-plate repositioning.

The extent is built as a **SEAM BAND** so the plan covers the broad band the
tool services, not a thin self-crossing strip:
1. **Per-pass adaptive canonical-plane z-band**: |z − median z| ≤
   max(2.5 mm, 1.5 · robust σ). Per-pass median (not a global z=0) because the
   passes sit at different heights; adaptive width because a fixed ±2.5 mm
   over-cuts the wider-z passes (dropped 4/12). Cuts the clamp-climb / edge
   drop-off transients.
2. **5 mm occupancy grid + closing + largest connected component** → the
   contacted **core** (disconnected off-plate excursions removed).
3. **Dilate the core to the contact width**: morphologically grow the core by
   a disk of radius `SEAM_DILATE_M` = 10 mm (band width ≈ 20 mm + core
   thickness). This is the requested "dilate the contacted centreline
   perpendicular to the seam to grinder contact width", but **isotropic
   (shape-following), NOT along a single PCA axis** — several passes' contact
   paths bend ~90° (L-shaped; PCA aspect < 4, see table), and a straight PCA
   band there covers the untouched corner and lets the core poke out. Isotropic
   dilation follows whatever shape was contacted. Contact width is not
   separately measurable, so 10 mm is the [INFERRED] lane-pitch proxy.

Why a band at all: the raw connected-component is a ~1-cell-wide TCP lane
bundle. Fed to the frozen boustrophedon it produced a single degenerate lane
that **self-crossed** (notably pass_08). The dilated band gives a solid 2-D
region → parallel boustrophedon lanes. Verified: **0 path self-intersections
on all 12 passes** (segment-crossing test, endpoints excluded), pass_08
included — pass_00 sweeps 5 clean lanes, the bent passes (08–11) are proper
multi-lane bands whose long PCA-diagonal lanes run along the band without
crossing (`coverage_overlays/`).

DBSCAN on the 5 mm cells: `eps=7.5 mm`, `min_samples=3`, `min_cluster_pts=6`
(≥1.5 cm²; keeps sparse pass_05) — via the frozen functions' existing args.

Honest limitation (reports/shared_layer_issues.md): without registered vision
the extent is only the *contacted+dilated* region — it underestimates the true
plate face. No clean per-pass workpiece segmentation is recoverable from TCP
scatter alone.

## Cross-pass stability of the seam band — NOT stable (a data property)

| pass | core | band cells | area cm² | wp | path cm | cov@10mm | W mm | len mm | seam angle° |
|---|---|---|---|---|---|---|---|---|---|
| pass_00 | 44 | 165 | 41 | 96 | 90 | 1.00 | 20 | 148 | 26 |
| pass_01 | 26 | 102 | 26 | 42 | 23 | 1.00 | 20 | 89 | 28 |
| pass_02 | 41 | 153 | 38 | 90 | 66 | 1.00 | 20 | 134 | 27 |
| pass_03 | 33 | 129 | 32 | 54 | 41 | 1.00 | 20 | 119 | 29 |
| pass_04 | 44 | 158 | 40 | 87 | 94 | 1.00 | 20 | 120 | 37 |
| pass_05 | 7 | 37 | 9 | 16 | 9 | 1.00 | 20 | 22 | −66 |
| pass_06 | 47 | 164 | 41 | 97 | 106 | 1.00 | 20 | 135 | 31 |
| pass_07 | 29 | 106 | 26 | 61 | 49 | 1.00 | 20 | 75 | 0\* |
| pass_08 | 36 | 130 | 32 | 71 | 59 | 1.00 | 20 | 81 | 65\* |
| pass_09 | 40 | 145 | 36 | 80 | 55 | 1.00 | 20 | 99 | −46\* |
| pass_10 | 31 | 109 | 27 | 64 | 41 | 1.00 | 20 | 80 | −57 |
| pass_11 | 19 | 74 | 18 | 38 | 26 | 1.00 | 20 | 50 | −51\* |

(\* PCA aspect < 4 — bent/blob core, the single seam angle is unreliable there.)

The per-pass band is clean. Cross-pass: **location varies, orientation does
not** (object-frame check details + correction in `c3_objframe_checks.md`):
- **Centroid** spans ~175 mm (object frame; ~187 mm in raw base 3D) — far more
  than the table's 25 mm hole pitch. This translation is **real** (transform-
  invariant): the dense contact region sits in different places across passes
  (re-fixturing translation and/or the largest-component picking different
  dense sub-regions on the fragmented passes).
- **Seam orientation is ~stable, NOT split.** The object-frame angle column
  below shows two apparent clusters (+26…+37° vs −46…−66°), but `c3` shows that
  is an **ill-conditioned 2D-PCA artifact** on the low-aspect (blob) passes:
  in raw robot-base 3D coords every pass's seam axis is within 27° of pass-0
  (std 8°, excl. near-aborted pass_05). High-aspect passes agree to 1.8°. The
  `seam_angle_reliable` flag (\* in the table) marks the unreliable ones; do
  not read the −50° group as a real rotation.
- **Length** 22–148 mm, area 9–41 cm² — worked-region size varies ~4×.

So: each band faithfully follows its pass's contact (Check 1: 100% core
containment, no dilation bug); seam direction is consistent across passes; only
the worked *location/size* varies. Without a cross-pass workpiece registration
(shared_issues #4) extents still cannot be placed in one common frame, but the
masks are not direction-flipped by our transform. **Each pass's plan covers
that pass's contacted seam band at 100 %** (next section).

## Results — coverage sanity (≥95% of band cells within the 10 mm lane pitch)

Per-pass band cells / area / waypoints / path / cov@10mm are in the table
above. **All 12 plans cover 100 % of their seam-band cells at the 10 mm lane
pitch (≥95 % required) and pass CONTRACT.md validation (0 violations).** The
band is one contiguous cluster → one boustrophedon sweep (multi-lane now, not
the old degenerate single lane). pass_05 (near-aborted, 7 core cells) is a
genuinely tiny band, covered correctly. Coverage% **held** after the
thin-strip → seam-band change (it was already 100 % on the strips; the band
keeps 100 % while removing the self-cross). Plans:
`outputs/waypoints_pass_<i>.json`, schema 1.0, `approach: ar_planner`.

## Visualizations (`scripts/viz_coverage.py`, reads artifacts only)

1. **Metric overlays** — object/TCP (u,v) frame, fully real:
   `reports/coverage_overlays/pass_<i>.png` (TCP cloud, extent mask, clusters,
   boustrophedon+TSP path with start/numbers, dwell-weighted waypoints),
   `coverage_overlays/all_passes_grid.png`, `coverage_summary.png`
   (coverage % + waypoint/area vs pass).
2. **Illustrative image overlays (qualitative)** —
   `coverage_overlays/image_pass_{08,10,11}.png`: a translucent band shading the
   approximate seam region the plan services, over the representative color
   frame, captioned "planner covers this region (illustrative, non-metric)".
   **No waypoints are projected** — without camera extrinsics waypoint-level
   image placement is unachievable, so none is implied (no homography/PnP; no
   extrinsics exist — shared_issues #4,
   thermal_extrinsics/reports/p3_validation_negative.md). Shown only for the 3
   late passes whose plate scar is clearly visible.
