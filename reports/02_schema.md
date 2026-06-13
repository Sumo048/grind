# Phase 2 — `surface_dataset.zarr` schema

Built by `scripts/02_build_dataset.py` from the **12 usable sessions**. Resumable
(skips already-built passes). Store layout (zarr v3 group tree):

```
surface_dataset.zarr
├── (root attrs) tcp_offset_xyz_m, tcp_offset_provided, surface_frame, patch_m
├── canonical/                 # canonical surface, fit from pass_00 contact points
│   └── (attrs) built_from, origin[3], u_axis[3], v_axis[3], normal[3],
│               patch_m, uv_min[2]
├── pass_00/  (session 154259 — first/roughest)
├── pass_01/  (session 154537)
│   ...
└── pass_11/  (session 160103 — last/smoothest)
```

Pass index is start-time order of the **usable** sessions (12 of 13; 150232 is a
1.7 s aborted recording, dropped). pass_00 = first/roughest grind, pass_11 =
last/smoothest. See reports/01_bag_audit.md.

## Per-pass group

`(attrs)` — `session`, `n_grid`, `contact_fraction`, `gravity_level_n`,
`n_contact_segments`.

### Per-sample contact arrays (one row per in-contact sample on the 500 Hz grid)

| array | shape | unit | meaning |
|---|---|---|---|
| `t` | (Nc,) | s | time from session start (mcap log_time based) |
| `tip_xyz` | (Nc, 3) | m | grinder-tooltip position, UR base frame (`ur20_base`) |
| `fmag` | (Nc,) | N | \|F\| from raw wrench |
| `normal_force` | (Nc,) | N | window-mean contact load (steady pressing force) |
| `feed` | (Nc,) | m/s | \|linear TCP velocity\| from `/ur20/ee_twist` |
| `hf_var` | (Nc,) | N² | variance of >5 Hz force residual (window) |
| `vib_power` | (Nc,) | N² | mean-square 20–200 Hz band force (window) |
| `roughness` | (Nc,) | N²·s/m² | `vib_power / (feed · normal_force)` — the label |
| `unstable` | (Nc,) | bool | feed<min or normal_force<min → roughness unreliable |

### `patches/` (one row per (u,v) surface patch visited in contact)

`iu, iv` (patch grid indices), `n` (samples), `height_mean/std` (m, along
surface normal), and per-feature `*_mean`/`*_median` aggregates
(`roughness`, `vib_power`, `hf_var`, `feed`, `normal_force`, `unstable`).
Patch identity (`iu,iv`) is shared across passes → join on it for Phase 3.

### `vision/` (sparse pre-/during-contact observations, **unregistered**)

`color` (rgb8 720×1280), `infra1`/`infra2` (mono8 720×1280),
`thermal` (mono16 240×320). Each subgroup: `images` (n,…), `log_t` (n,) ns,
attrs `encoding`, `frame_id`, `registered_to_robot=False`. These cameras have
no published transform to the robot (reports/01), so images are time-keyed
observations only — they are **not** projected onto the surface. Align to
contact samples by `log_t`, never by header stamp (camera clock +1195 s off).

## Frames & known biases
- Surface/`tip_xyz` frame: `ur20_base` (UR convention). FK validated sub-mm vs
  `/ur20/ee_pose` (src/grind/fk.py).
- `tip_xyz` carries the **unknown constant** flange→grinder-tooltip offset
  (configs/robot.yaml, currently the tool-changer z=0.0406 m placeholder).
  Rigid fixturing ⇒ the offset is identical every pass ⇒ cancels in cross-pass
  comparison. Re-run after a measured offset is entered to fix absolute coords.
