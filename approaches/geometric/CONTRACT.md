# Geometric Approach — Waypoint Output Contract

**Status: FROZEN.** Any change after the first commit must be logged in
`approaches/geometric/CONTRACT_CHANGELOG.md`. This file is shared with the
parallel approach; treat it as an interface, not documentation.

## Deliverable

One JSON file per input pass/scan:

```
approaches/geometric/outputs/waypoints_<pass_id>.json
```

## Frames

- **`object` frame** (all positions/normals in this file): the canonical
  surface frame of `data/processed/surface_dataset.zarr` →
  `canonical` group attrs. Axes:
  - `x` = canonical `u_axis`, `y` = canonical `v_axis`, `z` = canonical
    `normal` (unit vectors, right-handed), origin = canonical `origin`.
  - `z = 0` is the fitted mean plane of the pass-00 contact cloud; `+z`
    points away from the plate, toward the tool.
- The JSON header carries the object→`ur20_base` transform so a consumer can
  go back to the robot frame without opening the zarr.
- Caveat inherited from the data layer: absolute base-frame coordinates carry
  the unknown constant flange→tooltip offset (`tcp_offset_provided: false`).
  Within/between passes this cancels (rigid fixturing). Consumers must not
  treat base-frame positions as absolute world truth until a measured TCP
  offset is provided.

## Top-level schema

```jsonc
{
  "schema_version": "1.0",
  "approach": "geometric",
  "source_pass": "pass_01",                  // zarr pass group this was computed from
  "source_session": "grinding_20260605_155855",
  "frame": {
    "name": "object",
    "base_frame": "ur20_base",
    "T_base_object": {                        // object frame expressed in ur20_base
      "origin_m": [x, y, z],                  // = canonical origin
      "x_axis":   [x, y, z],                  // = canonical u_axis (unit)
      "y_axis":   [x, y, z],                  // = canonical v_axis (unit)
      "z_axis":   [x, y, z]                   // = canonical normal (unit)
    }
  },
  "roughness": {
    "definition": "per-point geometric roughness: combined local normal variance + local quadric residual (see approaches/geometric/reports/)",
    "units": "dimensionless (z-scored combination); see report for raw components",
    "threshold_used": 0.0                     // operating threshold that produced these clusters
  },
  "dwell": {
    "definition": "dwell_weight is dimensionless, proportional to local roughness, normalized so the mean over all waypoints in this file is 1.0",
    "usage": "controller multiplies its nominal per-waypoint dwell time by dwell_weight"
  },
  "stats": {
    "n_waypoints": 0,
    "n_clusters": 0,
    "flagged_area_fraction": 0.0              // fraction of visited surface flagged needs-grinding
  },
  "waypoints": [ /* ordered array, see below */ ]
}
```

## Waypoint record

```jsonc
{
  "order": 0,            // int, 0-based. EXECUTION ORDER == array order == this field.
  "position_m": [x, y, z], // object frame, metres. z is height above canonical plane.
  "normal": [nx, ny, nz],  // object frame, unit, points AWAY from surface (+z-ish).
                           // Tool approach direction = -normal.
  "cluster_id": 0,         // int ≥ 0. Contiguous rough region this waypoint serves.
  "roughness": 0.0,        // float ≥ 0, local roughness score at this waypoint
                           // (units as in header `roughness.units`).
  "dwell_weight": 1.0      // float > 0, mean 1.0 over the file.
}
```

## Guarantees

1. `waypoints` is sorted by `order`; `order` is dense `0..n-1`.
2. All waypoints of a cluster are contiguous in the array (clusters are not
   interleaved); cluster visit order is the greedy inter-cluster TSP order.
3. Within a cluster, consecutive waypoints are adjacent lanes of a
   boustrophedon sweep — safe to traverse linearly at surface feed.
4. Normals are unit-length; `dot(normal, [0,0,1]) > 0` in object frame.
5. Empty result (nothing needs grinding) is a valid file: `waypoints: []`,
   `n_clusters: 0`.
6. File is UTF-8 JSON, no NaN/Inf (such waypoints are dropped, not emitted).
