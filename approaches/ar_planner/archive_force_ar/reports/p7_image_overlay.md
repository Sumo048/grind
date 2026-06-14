# ar_planner Phase 7 — planner output on the camera image

Generator: `scripts/p7_image_overlay.py`; registration cached in
`cache/p7_registration.json`. Figures in `reports/`.

**Bottom line.** A *metric* overlay is impossible on this dataset (no camera
extrinsics; depth empty; thermal-extrinsics also unrecoverable — see
reports/01, 03 and the project memory). What is shown is an **illustrative
seam-anchored overlay**: it places the planner output where grinding visibly
happened, clearly labelled as approximate, not calibrated. Building it
surfaced a real planner bug (now fixed) — that is the main value of this
phase.

## What this phase caught (and fixed)

Projecting the pass-1 plan onto the plate showed the planner targeting the
**plate centre seam AND two corners** (an arc + a blob), and the coverage
path oscillating between them. Only the centre seam is the workpiece. Root
cause: the pass-1 extent mask was built from the *entire* TCP contact cloud,
which includes the tool **climbing the fixturing clamps** (z up to +10 mm)
and an **off-plate repositioning move**; morphological closing then bridged
the clamp arc to the seam. Fix: restrict the mask to the canonical-plane
z-band (±2.5 mm) and the largest connected component (planner.occupied_cells;
details in p4_planner.md, picture in p6_visualizations.md panel a/b). After
the fix the plan is the seam only — visible in both overlays.

## Why glow tracking does not give a registration (`p7_registration_qc.png`, left)

The natural idea — detect the grinder's blue LED glow per frame, pair it with
the tooltip (u,v) from the zarr contact stream at the frame's `log_time`
(camera header stamps are +1195 s off) — fails here, and the QC scatter shows
it: **corr(object-u, glow-x) = +0.17**. The tooltip sweeps 178 mm of object-u
but the glow centroid moves only ~49 px and is uncorrelated, because (i) the
seam runs front-to-back, so object-u is ≈along the camera view axis and is
heavily foreshortened, and (ii) the LED flood sits on the tool body, not the
moving contact point. A RANSAC homography / affine fit to those
correspondences collapses the whole seam to a ~16 px blob. Not usable.

## What is shown instead — seam-anchored similarity

The visible **grind scar** in the tool-lifted end frame of session 155816 is
the workpiece seam (= main contact strip, patch row iv=0). Its two endpoints
are **auto-detected** (bright-ridge PCA inside a fixed window), and the
planner's seam-extent endpoints are mapped onto them by a 4-DOF **similarity**
(uniform scale + rotation + translation — no fabricated axis-dependent
scale). Scale ≈ 0.65 px/mm (the foreshortening); the 10 mm strip width maps
to ~6 px, consistent with the thin scar.

Honest limits, restated on every figure:
- not metric — a similarity from one seam segment cannot model the plate's
  perspective; off-seam placement degrades with distance from the seam;
- the along-seam *direction* (which strip end is the image-far end) is not
  independently observable (glow can't fix it); one assignment is chosen;
- valid only for session 155816's fixed camera/plate pose.

## Figures

- `p7_registration_qc.png` — left: the glow-tracking-fails scatter (the
  evidence); right: the planner extent projected onto the plate with the
  auto-detected scar endpoints.
- `p7_overlay_pass1_coverage.png` — pass-1 full-coverage plan (33 waypoints,
  1 cluster): the boustrophedon lane lies along the actual grind scar,
  start (triangle) at the rear, end (square) at the front.
- `p7_overlay_pred_pass_01.png` — predicted pass_01 plan: flagged cells
  (red) and waypoints over the upper seam; the field carries no real signal
  (Phase 5), so this is shown to illustrate placement, not predictive value.
