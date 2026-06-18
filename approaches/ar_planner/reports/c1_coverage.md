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

Mask = three steps, chosen for robustness across that heterogeneity:
1. **Per-pass adaptive canonical-plane z-band**: |z − median z| ≤
   max(2.5 mm, 1.5 · robust σ). Per-pass median (not a global z=0) because the
   passes sit at different heights; adaptive width (not a fixed band) because
   a fixed ±2.5 mm over-cuts the passes whose contact legitimately spans a
   wider z-range (it dropped 4/12 passes below the clustering minimum). The
   band cuts the clamp-climb / edge drop-off transients while staying
   proportional to each pass's real contact thickness.
2. **5 mm occupancy grid + morphological closing** (5×5-cell structure, fills
   gaps ≤ one 10 mm lane pitch). Occupancy grid over an alpha shape: the cloud
   is an anisotropic lane bundle, it reuses the frozen
   `segment.occupied_area_m2` cell paradigm, no new dependency.
3. **Largest connected component**: drops disconnected off-plate excursions.

DBSCAN on the 5 mm cells uses `eps=7.5 mm`, `min_samples=3` (a chain-interior
cell sees itself + 2 neighbours), `min_cluster_pts=6` (≥1.5 cm²; keeps the
sparse passes such as pass_05 instead of demoting them to noise) — all passed
through the frozen functions' existing arguments.

Honest limitation (logged in reports/shared_layer_issues.md): without
registered vision the extent is only the *contacted* region — it
underestimates the true plate face (only the worked region is seen), and on
passes whose contact genuinely spans a wide z-range it may still include
sustained off-object contact. There is no clean per-pass workpiece segmentation
recoverable from TCP scatter alone.

## Results — coverage sanity (≥95% of occupied cells within the 10 mm lane pitch)

| pass | cells | area cm² | waypoints | clusters | path cm | cov@10 mm | z-band ±mm |
|---|---|---|---|---|---|---|---|
| pass_00 | 44 | 11.0 | 29 | 1 | 19.6 | **1.00** | 6.3 |
| pass_01 | 26 | 6.5 | 18 | 1 | 8.7 | **1.00** | 12.1 |
| pass_02 | 41 | 10.2 | 27 | 1 | 14.6 | **1.00** | 9.9 |
| pass_03 | 33 | 8.2 | 24 | 1 | 12.4 | **1.00** | 4.2 |
| pass_04 | 44 | 11.0 | 31 | 1 | 40.0 | **1.00** | 7.4 |
| pass_05 | 7 | 1.8 | 5 | 1 | 2.0 | **1.00** | 2.5 |
| pass_06 | 47 | 11.8 | 29 | 1 | 26.9 | **1.00** | 9.9 |
| pass_07 | 29 | 7.2 | 21 | 1 | 19.8 | **1.00** | 8.1 |
| pass_08 | 36 | 9.0 | 20 | 1 | 26.4 | **1.00** | 9.3 |
| pass_09 | 40 | 10.0 | 28 | 1 | 37.1 | **1.00** | 9.0 |
| pass_10 | 31 | 7.8 | 19 | 1 | 15.5 | **1.00** | 8.3 |
| pass_11 | 19 | 4.8 | 16 | 1 | 10.8 | **1.00** | 7.1 |

**All 12 plans cover 100 % of their occupied cells at the 10 mm lane pitch
(≥95 % required) and pass CONTRACT.md validation (0 violations).** Each extent
is a single contiguous cluster, so one boustrophedon sweep + degenerate TSP
covers it. pass_05 is a near-aborted pass (7 contact segments) — a genuinely
tiny extent, covered correctly. Plans: `outputs/waypoints_pass_<i>.json`,
schema 1.0, `approach: ar_planner`.

## Visualizations (`scripts/viz_coverage.py`, reads artifacts only)

1. **Metric overlays** — object/TCP (u,v) frame, fully real:
   `reports/coverage_overlays/pass_<i>.png` (TCP cloud, extent mask, clusters,
   boustrophedon+TSP path with start/numbers, dwell-weighted waypoints),
   `coverage_overlays/all_passes_grid.png`, `coverage_summary.png`
   (coverage % + waypoint/area vs pass).
2. **Illustrative image overlays** — `coverage_overlays/image_pass_{08,10,11}.png`:
   the plan drawn on the representative color frame, anchored to the visible
   grind scar by a **manual 2D similarity** (scar tips picked by eye; object
   extent mapped onto them). **Not metric** — no camera extrinsics exist
   (shared_issues #4; thermal_extrinsics/reports/p3_validation_negative.md);
   no homography/PnP is computed or implied. The caption states this on every
   figure. Shown only for the 3 late passes whose plate scar is clearly
   visible.
