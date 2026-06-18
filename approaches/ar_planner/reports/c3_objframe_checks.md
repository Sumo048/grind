# ar_planner C3 — object-frame diagnostics (no image, no registration)

Two checks to separate a **placement/dilation bug** from **real cross-pass
variation**, both purely in object/robot frames (no camera, no caveats).
Runner: ad-hoc (numbers reproducible from `planner.occupied_cells` + the zarr).

## Check 1 — within-pass containment: NO dilation bug

Fraction of each pass's contact points inside the emitted seam band
(Chebyshev membership in the band's 5 mm cells):

| pass | full cloud % | on-plane % | core % |
|---|---|---|---|
| 00 | 58.0 | 93.0 | **100** |
| 01 | 48.8 | 54.3 | **100** |
| 02 | 65.7 | 75.4 | **100** |
| 03 | 61.1 | 97.2 | **100** |
| 04 | 36.9 | 43.2 | **100** |
| 05 | 94.4 | 94.4 | **100** |
| 06 | 41.2 | 52.8 | **100** |
| 07 | 68.0 | 76.2 | **100** |
| 08 | 35.4 | 41.0 | **100** |
| 09 | 15.9 | 17.4 | **100** |
| 10 | 13.9 | 14.5 | **100** |
| 11 | 54.7 | 50.9 | **100** |

- **Core containment = 100% on every pass → the dilation is correct.** The
  band contains all of the contacted core it is grown from; no placement bug.
- `full` and `on-plane` are lower **by design**, not by bug: the z-band gate
  removes off-plane points (tool climbing clamps / lifting), and the
  largest-connected-component step removes on-plane points that are *not* in
  the main contiguous contact.
- **Caveat surfaced (not a bug, a design tradeoff):** on the looping passes
  (09, 10) only ~15% of on-plane points are in the band — most on-plane
  contact is sparse loops disconnected from the seam, dropped as presumed
  transit. If any of those loops were real workpiece servicing (not transit),
  the band under-covers there. Single-channel TCP scatter cannot separate
  sparse on-plane transit from sparse on-plane grinding, so the
  largest-contiguous choice is the defensible default; flagged here.

## Check 2 — the object-frame "90° angle split" is a 2D-PCA artifact, NOT real

Earlier (c1, now corrected) the object-frame seam angle fell in two
~perpendicular groups (+30° vs −50°). Testing whether that is real
(re-fixture / cross-hatch), a canonical-transform sign flip, or an artifact:

| pass | base 3D axis vs pass-0 (°) | object 2D angle (°) | object PCA aspect |
|---|---|---|---|
| 00 | 0.0 | 26 | 15.8 |
| 01 | 17.3 | 28 | 13.4 |
| 02 | 7.1 | 27 | 15.7 |
| 03 | 18.6 | 29 | 18.2 |
| 04 | 7.3 | 37 | 4.8 |
| 05 | 75.2 | −66 | 4.1 |
| 06 | 3.5 | 31 | 9.3 |
| 07 | 3.7 | 0 | 3.2 |
| 08 | 6.1 | 65 | 1.8 |
| 09 | 8.3 | −46 | 3.5 |
| 10 | 19.6 | −57 | 4.6 |
| 11 | 26.9 | −51 | 3.5 |

**Verdict: the split is an ill-conditioned 2D-PCA artifact on the low-aspect
(blob-like) passes — not a real rotation and not a frame flip.**

1. **In raw robot-base 3D coords (pre-canonicalization) there is NO 90°
   split.** Every pass's seam major axis is within **27° of pass-0 (std 8.1°)**
   excluding the near-aborted pass_05 (75°, 7 cells — junk). The seams are
   essentially **parallel** across passes in the data itself.
2. **The object-frame split tracks PCA aspect, not session/time.** High-aspect
   passes (≥6: 00,01,02,03,06) give a tight 26–31° (std **1.8°**); the
   −50°-cluster passes are exactly the **low-aspect blobs** (08:1.8, 09:3.5,
   10:4.6, 11:3.5) whose 2D major-axis direction is undefined and lands
   anywhere. These are the same passes c1 already flagged `seam_angle_reliable
   = false`.
3. **Not the canonical transform.** It is a *single fixed* rotation applied to
   all 12 passes, so it cannot introduce a per-session flip — and if it did,
   the base-coord axes (item 1) would show it; they do not.

**What IS real across passes: translation, not rotation.** The contact-region
centroid moves a lot — 3D base-coord centroid range ≈ **187 mm** (transform-
invariant, so genuinely in the data). Attributable to re-fixturing translation
and/or the largest-component selecting different dense sub-regions on the
fragmented passes. So the honest cross-pass picture is: **seam orientation is
~stable (parallel, ~8° scatter); seam location is not (≈100–190 mm spread).**
No cross-pass workpiece registration exists (shared_issues #4) to place the
per-pass extents in a common frame, but orientation stability shows the masks
are not direction-flipped by our transform.
