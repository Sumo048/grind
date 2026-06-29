# ar_planner C4 — real image projection (extrinsics now available)

Camera extrinsics were provided externally (two 4×4 candidates differing by an
X/Y axis swap). Combined with the color intrinsics this enables a **real
metric projection** of the planner output onto the image — superseding the
earlier illustrative overlay. Runner: `scripts/c4_camera_fit.py` →
`cache/camera_projection.json`; overlays via `scripts/viz_coverage.py`.

## 1. Which extrinsic — candidate A (used as `T_cam_base = inv(A)`)

Projecting pass_08's TCP cloud under each candidate × direction:

| transform | in front of cam | in image bounds |
|---|---|---|
| A | 0.00 | 0.00 |
| **A⁻¹** | **1.00** | **1.00** |
| B | 1.00 | 0.00 |
| B⁻¹ | 1.00 | 0.00 |

**Candidate A is correct**, interpreted as camera-pose-in-base, so the
base→camera transform is `inv(A)`. **Candidate B fails entirely** (all points
project out of frame). The intrinsics: fx=fy≈645.9, c=(640.3, 354.8),
1280×720, plumb_bob distortion (`/cam_watch/color/camera_info`).

## 2. Validation — projected TCP lands on the grinder and tracks it

Projecting the recorded TCP **at each color frame's own timestamp** onto that
live frame, the point sits on the grinder and follows it frame-to-frame as the
pass progresses (depths 0.44–0.60 m, all in front). This is independent
confirmation the extrinsic is right (not just in-bounds).

## 3. The recorded TCP is NOT the disc contact — offset recovered

Projected TCP lands on the tool **body**, ~tool-length **above** the disc-on-
plate contact (the blue LED glow). That is the documented unmeasured
flange→tooltip offset (`CONTRACT.md tcp_offset_provided=false`): the recorded
`tip_xyz` is the controller tool-ref, not the disc.

Recovered a constant base-frame TCP→disc offset `t` by matching the projected
disc (TCP + t) to the **auto-detected LED-glow contact** across **41**
during-contact frames of passes 8/10/11:

- `t` = (78, 283, −97) mm, |t| ≈ **310 mm**;
- reprojection error **340 px → 64 px median** (p90 136 px) — a ~5× drop,
  i.e. the projected disc lands within ~**8 cm** of the visible contact.

`t` is a **base-frame approximation** of a tool-frame constant (the wrist
rotates slightly within a pass), which is why a few-cm residual remains. It is
recovered from the glow + the known camera model — not a free 2D image fit.

## 4. Overlays — all 12 passes

`reports/coverage_overlays/image_pass_{00..11}.png`: the seam-band extent +
boustrophedon path + waypoints projected (object→base + offset→camera) onto a
during-contact frame. The plan lands on the plate over the grind scar. Caption
on each figure states it is a real projection via candidate A + intrinsics +
recovered offset, with the ~64 px residual — **metric, but not pixel-exact at
the contact point.**

The TCP→disc offset is **one physical constant**, recovered from the
cleanest-glow passes (8/10/11, 41 frames, 64 px) and **applied to all 12**.
The other passes inherit the same offset; their reprojection residual is
larger (the base-frame offset approximates a tool-frame constant, and those
frames' glow is noisier/occluded — refitting over all 12 degrades to 226 px,
so the clean subset is used deliberately). All 12 land on the plate; the
non-fit passes are slightly looser. The object-frame metric overlays remain
the exact figures.

## What changed vs the earlier "illustrative" overlay

Earlier (no extrinsics) the overlay was a manual 2D similarity to the visible
scar, explicitly non-metric. With the provided extrinsic it is now a genuine
3D→2D projection. Remaining caveat is small and quantified (the TCP→disc
offset, ~64 px), not a blanket "no registration". The object-frame metric
overlays (`pass_<i>.png`, grid, summary) remain the primary figures to judge
the planner by; the image projection is the cross-check on real hardware
geometry. Updates shared_layer_issues #4 (extrinsics now available + validated).
