# Phase 4 — Coverage paths & contract waypoint output

Implementation: `pipeline/coverage.py` (boustrophedon + greedy TSP),
`pipeline/waypoints.py` (JSON emit + contract validator — every guarantee in
CONTRACT.md is machine-checked at write time and the write refuses on
violation). Runner: `scripts/04_waypoints.py` (`TAU` env overrides the
default operating threshold 1.0).

## Method

Per cluster: lanes perpendicular to the cluster's (u,v) PCA minor axis at
10 mm pitch, waypoints every 5 mm along-lane, lanes split where support gaps
exceed 15 mm and clipped to within 6 mm of flagged points — no waypoints over
*unobserved* surface (the cloud is a lane bundle, Phase 1). Lane direction
alternates (boustrophedon). Waypoint height + normal from a 40-NN plane fit
of the full cloud (canonical-normal fallback when degenerate); waypoint
roughness = mean combined score of nearby cluster points; dwell ∝ roughness
floor-clipped at 0.1, normalized to file-mean 1.0 (CONTRACT.md). Cluster
order: greedy nearest-endpoint TSP with free traversal direction per cluster.

[INFERRED] parameters: lane pitch 10 mm (grinder contact width not in
configs/robot.yaml — flagged there as unmeasured; patch size used as proxy);
waypoint pitch 5 mm; TSP start at (u,v)-min corner.

## Output (τ = 1.0)

| pass | waypoints | clusters | flagged area frac | file |
|---|---|---|---|---|
| pass_00 | 23 | 5 | 0.42 | outputs/waypoints_pass_00.json |
| pass_01 | 37 | 5 | 0.41 | outputs/waypoints_pass_01.json |
| pass_02 | 14 | 4 | 0.50 | outputs/waypoints_pass_02.json |

All three files pass the contract validator (ordering dense, clusters
contiguous, unit +z normals, finite values, mean dwell = 1.0).

Waypoint counts look small against "40 % of area flagged" until the occupied
area is recalled: flagged *occupied* surface is only ~160–630 mm² per pass
(stroke bundles, not filled regions), and one waypoint covers a 10×5 mm cell
⇒ counts are the right order.

![pass_00](04_paths_pass_00.png)
![pass_01](04_paths_pass_01.png)
![pass_02](04_paths_pass_02.png)

Observed degeneration, by design: on curve-like clusters (single strokes) the
boustrophedon collapses to stroke-following with one lane — correct behavior
when the observed surface is itself one tool stroke wide. The clusters
concentrate on stroke curves/ends, consistent with the Phase 2 suspicion that
the score partly tracks tool-path geometry (turns) rather than surface state.
Phase 5 quantifies this against the force label.
