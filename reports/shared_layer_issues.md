# Shared-layer issues log

Issues found in `src/grind/` / `data/processed/` by downstream approaches.
Shared layer is frozen; nothing here was edited — log only.

## From approaches/force_supervised (2026-06-12)

1. **Session epoch t0 not stored in the zarr.** Per-pass `t` is seconds from
   the session's first `/ur20/joint_states` log_time (see
   `scripts/02_build_dataset.py` → `resample_to_grid(J.log_t, ...)`), but that
   epoch is not written to the pass attrs. Vision `log_t` is absolute ns, so
   aligning vision to contact samples requires re-reading the mcap for the
   first joints message. Suggest adding `joints_t0_ns` to per-pass attrs on the
   next rebuild. Workaround used: read-only mcap peek, cached in
   `approaches/force_supervised/cache/session_t0.json`.

2. **Two t=0 conventions, measured negligible.** Tooltip/feed are resampled on
   a grid starting at joints first log_t; contact mask/force features on a grid
   starting at wrench first log_t; arrays are then index-aligned. Measured
   offset (wrench − joints first log_t): −0.55 / −0.02 / −0.03 ms for
   pass_00/01/02 — well under one 2 ms grid step. No action needed; recorded
   so nobody re-derives it.

3. **"Pre-contact" vision naming is generous.** reports/02_schema.md calls
   `vision/` "sparse pre-/during-contact observations", but grinding contact
   begins 0.02–0.05 s after recording start in all 3 passes — there are no
   true pre-pass frames (pass_02 has 2 thermal frames before first contact;
   all other streams/passes: 0). "Pre-contact" is only meaningful per patch
   (frames before that patch's first touch, i.e. mid-session, while other
   patches are being ground).

## From approaches/ar_planner (2026-06-13)

4. **Color image cannot be registered to the object frame from this data.**
   Confirmed quantitatively while trying to overlay planner output on
   `/cam_watch/color/image_raw`: pairing the per-frame blue-LED glow centroid
   with the tooltip (u,v) from the contact stream gives
   **corr(object-u, glow-x) = +0.17** — the tooltip sweeps 178 mm of object-u
   while the glow centroid moves ~49 px and is uncorrelated. Two causes:
   (i) the grind seam runs front-to-back, so object-u is ≈along the camera
   view axis and is heavily foreshortened (~0.65 px/mm vs the seam scar),
   and (ii) the LED flood sits on the tool body, not the moving contact
   point. A homography/affine on those correspondences collapses the seam to
   a ~16 px blob. With no camera extrinsics, no depth (reports/01), and
   thermal-extrinsics also unrecoverable, **there is no metric image↔robot
   registration available** — overlays can only be illustrative (we anchor to
   the visible grind scar). Needs a calibration target or recorded
   extrinsics; out of scope for this data layer.

   **Update (2026-06-23): color extrinsics now provided externally and
   VALIDATED.** A 4×4 base↔color-camera transform was supplied (T_cam_base =
   inv of the provided "camera-pose-in-base" matrix). With the color intrinsics
   (`/cam_watch/color/camera_info`: fx≈645.9, plumb_bob) it gives a real 3D→2D
   projection: the recorded TCP projects onto the grinder and tracks it across
   frames (ar_planner reports/c4_image_projection.md, scripts/c4_camera_fit.py).
   Caveat that remains: `tip_xyz` is the controller tool-ref, NOT the disc
   contact (the unmeasured flange→tooltip offset, CONTRACT tcp_offset_provided
   =false) — recovered here as a constant base-frame offset (~310 mm) from the
   LED glow, leaving ~64 px (~8 cm) reprojection residual. So image overlays
   are now metric (not the earlier manual 2D fit), just not pixel-exact at the
   contact. The earlier glow-based registration failure (corr 0.17) was the
   absence of extrinsics, not an intrinsic impossibility.

5. **TCP contact cloud conflates workpiece grinding with off-surface tool
   motion.** The per-pass `tip_xyz` includes the tool climbing the fixturing
   clamps (z up to +10 mm above the canonical plane) and off-plate
   repositioning moves, not just grinding the seam (z≈0). Any consumer using
   the raw cloud as "the workpiece" (e.g. for an extent/coverage mask) will
   include those excursions. A canonical-plane z-band (|z−median|≲2.5 mm) plus
   largest-connected-component recovers the contacted seam; documented in
   `approaches/ar_planner/planner.py:occupied_cells`. Not a bug in the shared
   layer, but worth a note: the cloud is a trajectory, not a surface scan
   (already flagged in reports/03_go_no_go.md §b).

## From approaches/ar_planner (2026-06-14, 12-pass store)

6. **Per-pass contact height is NOT constant across passes — the TCP offset
   does not cancel.** On the 12-pass store, the median contact z (object
   frame) ranges from −3.3 mm (pass_05) to +12.6 mm (pass_09), and the
   per-pass robust z-spread ranges 0–6 mm. reports/03 note 4 says the
   unmeasured flange→tooltip offset "cancels across passes (rigid
   fixturing)"; the ~16 mm spread of per-pass medians shows it does **not**
   here — consistent with re-fixturing between sessions and/or FK drift. This
   breaks any cross-pass step that assumes a single global z=0 plane (e.g. a
   fixed-height extent band, or comparing absolute heights pass-to-pass). The
   ar_planner extent works around it with a **per-pass** median-centred,
   spread-adaptive z-band; a downstream consumer wanting absolute or
   cross-pass-comparable heights needs the measured TCP offset AND a
   re-fixturing check, neither available in this data layer.

   **Update (2026-06-15): cross-pass contact LOCATION varies ~190 mm;
   orientation is stable (earlier "rotation" claim retracted).** Building a
   per-pass seam-band extent (ar_planner `occupied_cells`) and checking it in
   raw robot-base coords (ar_planner reports/c3_objframe_checks.md): the
   contacted-region centroid spans ≈187 mm in 3D base coords (transform-
   invariant, so real) — the dense contact sits in different places across
   passes (re-fixturing translation and/or different worked sub-regions). But
   the seam **orientation is consistent**: every pass's contact major axis is
   within 27° of pass-0 (std 8°) in raw base coords, excluding the near-aborted
   pass_05. An object-frame "two ~perpendicular angle clusters" appearance was
   an **ill-conditioned 2D-PCA artifact on low-aspect/blob passes**, not a real
   rotation and not introduced by the (single, fixed) canonical transform.
   Consequence: per-pass contact geometry is sound, but extents/labels are
   **not comparable in a common workpiece frame** across passes (translation
   varies) without a measured per-pass plate pose.

7. **pass_05 is a near-aborted pass (data-quality outlier).** 7 contact
   segments and ~93 contact audio chunks vs 200–770 for other passes; its
   1–10 kHz audio band power (0.03) is ~100× below neighbours. Any per-pass
   aggregate (e.g. the audio progress scalar for termination) should gate on a
   minimum contacted area / sample count before treating a pass as a valid
   measurement, or pass_05 dominates threshold-based logic spuriously.

## From approaches/thermal_extrinsics (2026-06-14)

8. **Session epoch still not in the zarr; `epochs.json` is now the de-facto
   shared source.** Per-pass `joints_t0_ns` is still absent from pass attrs
   (issue 1, unchanged on the 12-pass store). The audio study cached all 12
   sessions' epochs at `data/processed/03c_audio_cache/epochs.json` and the
   thermal study reuses it. Suggest the next zarr rebuild write `joints_t0_ns`
   to each pass's attrs (and/or relocate `epochs.json` out of a per-study
   cache dir) so streams that carry absolute log_time can be aligned without
   reaching into another approach's cache.

9. **PR-note: a `tcp_align` time-alignment + correspondence + PnP/lag module
   is a shared-layer candidate.** `approaches/thermal_extrinsics/tcp_align.py`
   (interface: `reports/tcp_align_interface.md`) depends only on
   `grind.fk`/`grind.io_mcap` and is used by BOTH the thermal extrinsic solve
   and (the attribution half) the audio per-patch study. If the shared layer
   unfreezes, it can move to `src/grind/tcp_align.py` verbatim. Logging here
   rather than editing the frozen layer.

10. **Pooling contact↔image correspondences across passes is frame-valid
    despite re-fixturing (issue 6).** The 3D side is TCP position in the
    robot/mount frame and the camera is static in that frame (thermal Phase 3a,
    ≤0.35 px across 12 sessions), so a (TCP-world, hotspot-pixel) pair is valid
    regardless of where on the re-fixtured workpiece the contact lands. The
    ~16 mm cross-pass z shift (issue 6) is real TCP motion in robot coords and
    validly contributes to the pooled cloud's out-of-plane extent — it does not
    invalidate the pooled PnP (which still fails to validate; see
    reports/p3_validation_negative.md).

## From approaches/visual_grind_grading (2026-06-29)

11. **Color appearance is confounded for cross-pass grinding: the readable
    cross-pass signal is a lighting/equipment step at pass 6, not surface state.**
    The `/cam_watch/color/image_raw` stream is sparse (~1 fps, 6–95 frames/session).
    The workpiece surface IS observable for all 12 passes via the grinder-CLEARING
    **end frame** of each pass (last 1–2 frames; passes 6–11 are blue-tinted under
    the grinder LED but the plate is visible — an initial min-blue-glow frame pick
    wrongly buried these). However: passes 0–5 are neutral-lit with a green
    angle-grinder that lifts/rests, while passes 6–11 are blue-lit (grinder LED on)
    with a different blue-glowing grinder that stays planted and sparks — a
    lighting + equipment change perfectly correlated with pass index. Confound gate
    (`approaches/visual_grind_grading/` p0_confound_v2.py, p0_within_regime.py;
    reports/p0_separability_verdict.md): a bare un-ground steel-table ROI separates
    passes about as well as the plate by colour, and crucially, **within each
    constant-illumination group (0–5, 6–11) the plate texture does NOT order by
    pass** (LOPO Spearman strongly negative, same as bare table). The only positive
    cross-pass correlation comes from the pass-6 step. Net: image appearance does
    not encode cumulative grinding separably from session/process nuisance on this
    data. Not a shared-layer bug; a property of the capture. A visual grading study
    would need re-collected exposure-/white-balance-locked, constant-illumination
    (no blue LED), single-grinder, grinder-lifted frames for all 12 passes.
