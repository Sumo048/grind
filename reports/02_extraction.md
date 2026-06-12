# Phase 2 — Extraction + Surface Mapping

Inputs: the 3 usable sessions (155816, 155855, 160103). Outputs:
`data/processed/surface_dataset.zarr` (schema in reports/02_schema.md),
`data/processed/02_build_summary.json`, `data/processed/02_stereo_probe.json`.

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
gravity, so neither \|F\| alone nor vibration alone isolates contact. Note that
tool **gravity magnitude is ~constant** (only its direction rotates) — confirmed
by the per-session free-space level being stable at **18–19 N** across all three
sessions. We gate on BOTH:

- **force-above-gravity**: \|F\| > F_g + 8 N, where F_g = 5th-percentile \|F\|.
- **vibration present**: 20–200 Hz force RMS > session-median RMS.

with hysteresis (0.6), min-contact 0.10 s, gap-merge 0.10 s. Result: contact
fraction **0.59 / 0.59 / 0.65**, 22 / 34 / 22 segments. All thresholds live in
`configs/extract.yaml`.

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

**Cross-pass registration check (validates rigid fixturing):** contact-point
centroids agree to **7–37 mm** across passes; bbox sizes are comparable
(~0.03 × 0.10–0.19 × 0.09 m). Patches visited by **all 3 passes: 8**; by ≥2: 27;
union: 71. The 8-patch triple-overlap is the (thin) basis for Phase 3.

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
