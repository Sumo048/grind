# Phase 2 — Extraction + Surface Mapping

Inputs: the **12 usable sessions** (full smoothing progression, pass 0 =
roughest → pass 11 = smoothest; auto-discovered from the audit in start-time
order). Outputs: `data/processed/surface_dataset.zarr` (schema in
reports/02_schema.md), `data/processed/02_build_summary.json`,
`data/processed/02_stereo_probe.json`.

> Updated 2026-06-13: re-run on all 12 passes after the full upload landed
> (was 3 late passes). FK validation below is unchanged (per-session geometry).

## 1. Forward kinematics — VALIDATED

UR20 standard DH (source cited in `src/grind/fk.py`; UR's official table).
Joint order resolved **by name** (the bags list joints alphabetically, elbow
first). Calibration against recorded `/ur20/ee_pose` (n=357 matched samples,
session 155816):

> `/ur20/ee_pose == Rz(π) · FK_flange(q)` to translation residual **std 0.27 mm**,
> rotation residual **max 0.001 rad**.

So our FK is correct, and `/ur20/ee_pose` is the **flange (tool0)** pose — it
does **not** include the grinder. [INFERRED] `/ur20/robot_tcp_pose` is the same
pose in UR axis-angle form.

## 2. Grinder TCP offset — STILL MISSING (parameterized + flagged)

tf keeps `grinder` parented to its storage tray (tool-changer pickup not
reflected in tf), so flange→grinder-tooltip is not in the bags. We apply a
configurable offset (`configs/robot.yaml`), defaulting to the tool-changer
connector (z=0.0406 m) as a documented placeholder. **Impact:** absolute
tooltip coordinates are biased by the unknown constant offset; because the
object is rigidly fixtured the bias is identical across passes and **cancels in
cross-pass patch comparison** (the only thing Phase 3 needs). To remove the
absolute bias, enter a measured offset and re-run `02_build_dataset.py`.

## 3. Contact detection — documented heuristic [INFERRED]

The grinder spindle vibrates continuously and the F/T reading carries tool
gravity, so neither \|F\| alone nor vibration alone isolates contact. The
per-session free-space gravity level (5th-percentile \|F\|) ranges **14–22 N**
across the 12 passes — not identical across passes (grinder orientation/approach
differ), so it is estimated per session rather than assumed constant. We gate on
BOTH:

- **force-above-gravity**: \|F\| > F_g + 8 N, where F_g = 5th-percentile \|F\|.
- **vibration present**: 20–200 Hz force RMS > session-median RMS.

with hysteresis (0.6), min-contact 0.10 s, gap-merge 0.10 s. Result across the
12 passes: contact fraction **0.56–0.74**, **7–59** segments per pass. All
thresholds live in `configs/extract.yaml`.

## 4. Roughness features

- `hf_var`: variance of the >5 Hz force-magnitude residual (window 0.20 s).
- `vib_power`: mean-square of the **20–200 Hz** band-passed force.
  **Band justification:** lower 20 Hz excludes feed/servo motion (~few Hz), arm
  rigid-body dynamics, and slow gravity/orientation drift; upper 200 Hz sits
  below the 250 Hz Nyquist (500 Hz sampling) with margin; hand-fed grinding
  contact texture/chatter falls in tens-to-low-hundreds Hz.
- **roughness** = `vib_power / (feed · normal_force)` — normalizing by drive
  speed and pressing load so the scalar reflects the *surface*, not how hard/
  fast it was driven. Samples with feed < 1 mm/s or normal_force < 5 N are
  flagged `unstable`.

## 5. Canonical surface (TCP-swept) + UV parameterization

No registered depth exists, so the canonical surface is the set of
grinder-tooltip **contact points of pass_00** in the robot base frame. PCA fits
a plane (workpiece is a fixtured near-flat plate); the two in-plane principal
axes are (u, v); patches are 10 mm (u, v) bins. Any pass's contact point is
projected to its (u, v) bin.

**Cross-pass registration check (rigid fixturing):** contact-point centroids
agree to **4–126 mm** pairwise across the 12 passes (median 35 mm) — tighter
between adjacent passes, looser between the extremes, consistent with rigid
fixturing plus genuinely different human coverage per pass (not a registration
drift, since the plate is bolted). Patch coverage: **union 158**; visited by
**≥2 passes: 99**; by **≥3 passes: 71**; by all 12: 0. The **71 patches with ≥3
coverage** are the basis for Phase 3 (vs the thin 8-patch triple-overlap of the
earlier 3-pass run).

## 6. Geometric / depth path (option c) — attempted, NOT viable

`scripts/02_stereo_probe.py` (infra1/infra2, 95 mm baseline):

- IR pair **not hardware-synced** — nearest L/R frames ~**148 ms** apart.
- grinding **sparks saturate** the IR sensors over the work zone.
- depth quantization ≈ **11.7 mm per disparity step at the 0.85 m working
  distance** — orders of magnitude coarser than per-pass material removal.
- camera is **unregistered** to the robot, so any cloud would float.

→ Geometric surface reconstruction is not usable here; the force-roughness
label is the only viable per-pass surface signal. Quantified further in Phase 3.

## Assumptions ([INFERRED] tags)
- Joint order, gravity-magnitude-constant contact model, vibration band,
  roughness normalization, 10 mm patch size, tool-changer placeholder TCP,
  rigid fixturing (now supported by the centroid check).
