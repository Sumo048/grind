# Phase 1 — Bag Audit

**Dataset**: 13 grinding sessions recorded 2026-06-05 (UTC evening), rosbag2/mcap,
ROS 2 Jazzy. One human-driven grinding pass per session over the same object.

**Availability**: the Google Drive folder the bags were pulled from contains
metadata.yaml for all 13 sessions but mcap payloads for only **3**
(155816, 155855, 160103) — the source-side upload died partway. Per the user's
decision (2026-06-12), **Phase 2/3 proceed on these 3 sessions**. The audit
below covers all 13: metadata-only sessions are verdicted `unusable (mcap never
uploaded)` and flip to auditable the moment their mcap lands (rerun
`scripts/01_audit_bags.py`; it is resumable).

**Pass-index warning** [INFERRED]: by start-time ordering the 3 usable sessions
are passes #10, #11 and #13 of 13 (the #12 mcap, 160002, is missing). They sit
at the *end* of the smoothing progression where the roughness signal is
smallest. Phase 3's monotonicity check is therefore weakened: 3 points, late,
narrow roughness range. Verdicts will state this.

## Topic identification (evidence from decoded messages, session 155816)

- **Force/torque** = `/ur20/force_torque_sensor_broadcaster/wrench`
  (geometry_msgs/WrenchStamped, ~440–490 Hz, frame `ur20_tool0_controller`).
  `.../wrench_filtered` carries visibly smoothed values at the same stamps —
  low-passed copy, unsuitable for high-frequency roughness features.
  `/ur20/wrench` is numerically identical to the broadcaster stream at equal
  stamps → republication. Roughness features must use the RAW stream.
- **Thermal** = `/thermal/image_raw`: 320x240 `mono16`, frame `thermal_link`,
  ~4.4 Hz. [INFERRED] radiometric 16-bit; absolute calibration unknown.
- **Depth/cloud**: intended source `/cam_watch/depth/image_rect_raw` recorded
  **0 messages in every session** (so the known single-bag issue is actually
  dataset-wide). `/cam_watch/transform_igev_points` (PointCloud2, [INFERRED]
  IGEV-stereo-derived) has 4 messages in the *entire* dataset, none in the 3
  usable sessions. **No usable depth stream exists.** Geometric surface
  reconstruction must come from the sparse stereo IR pairs
  (`infra1`/`infra2` `mono8` 1280x720, rectified, ~0.1–1 Hz) or be dropped.
- **Kinematics**: `/ur20/joint_states` (~440–490 Hz) carries the 6 UR20 joints
  with prefix `ur20_` in ALPHABETICAL order (elbow first) — FK must map by
  name, not index. `/ur20/ee_pose` (PoseStamped, ~180–200 Hz, frame
  `ur20_mount_point`) and `/ur20/robot_tcp_pose` (Float32MultiArray
  `[x,y,z,rx,ry,rz]` axis-angle, ~100 Hz, [INFERRED] UR base frame: x/y signs
  flipped vs `ee_pose`, consistent with the 180°-about-z `ur20_base` vs
  `ur20_base_link` convention) are recorded TCP poses usable to cross-check FK
  and to calibrate the unknown grinder TCP offset (configs/robot.yaml).
- **Aux**: `/audio/raw` foxglove RawAudio, pcm-s16, 44.1 kHz, 4 channels, ~10
  chunks/s — possible secondary roughness signal. `/robot/position_error` /
  `rotation_error` (~94 Hz) = servo tracking error. `/tf` + `/tf_static`
  present; tf_static also contains `panda_*` frames (a Franka mounted in the
  same cell; irrelevant to UR20 chain but present in the tree).

## Known data issues

1. **Depth dead dataset-wide** — see above. Affects Phase 2 canonical surface.
2. **Camera clock unsynced**: cam_watch image `header.stamp` runs ~+1195 s
   ahead of mcap `log_time` (compared in 155816). Alignment of camera frames
   must use `log_time` (receive time), not header stamps. Robot topics'
   header stamps agree with log_time to ~milliseconds.
3. **Sparse vision**: color ~0.7–1.2 Hz, infra1 ~0.1–0.6 Hz, infra2 ~0.3–1 Hz
   — snapshots, not streams ([INFERRED] bandwidth-throttled recording).
4. **High-rate robot streams are clean**: ~440–490 Hz, max gaps ≤ 82 ms,
   no dropouts > 0.25 s in any usable session.
5. metadata.yaml message counts match mcap contents exactly for all 3 complete
   sessions → no truncation in what was uploaded.

## Verdict rules

- `unusable`: no/unreadable mcap, observed duration < 10 s, or a core topic
  (`joint_states`, raw `wrench`) empty.
- `degraded`: an expected topic is empty or a robot stream has a gap > 0.25 s.
  (All 3 complete sessions are `degraded` solely because depth/cloud are
  empty; their force/kinematics layers are clean.)
- `usable`: everything else.

## Session summary

| # | session | mcap | duration (s) | start (UTC) | msgs in mcap | verdict | reasons |
|---|---|---|---|---|---|---|---|
| 1 | grinding_20260605_150232 | NO | 1.673 | - | - | **unusable** | mcap never uploaded to Drive (metadata.yaml only) |
| 2 | grinding_20260605_154259 | NO | 130.185 | - | - | **unusable** | mcap never uploaded to Drive (metadata.yaml only) |
| 3 | grinding_20260605_154537 | NO | 46.075 | - | - | **unusable** | mcap never uploaded to Drive (metadata.yaml only) |
| 4 | grinding_20260605_154637 | NO | 81.564 | - | - | **unusable** | mcap never uploaded to Drive (metadata.yaml only) |
| 5 | grinding_20260605_154810 | NO | 56.572 | - | - | **unusable** | mcap never uploaded to Drive (metadata.yaml only) |
| 6 | grinding_20260605_154911 | NO | 88.127 | - | - | **unusable** | mcap never uploaded to Drive (metadata.yaml only) |
| 7 | grinding_20260605_155106 | NO | 12.425 | - | - | **unusable** | mcap never uploaded to Drive (metadata.yaml only) |
| 8 | grinding_20260605_155454 | NO | 102.696 | - | - | **unusable** | mcap never uploaded to Drive (metadata.yaml only) |
| 9 | grinding_20260605_155649 | NO | 44.296 | - | - | **unusable** | mcap never uploaded to Drive (metadata.yaml only) |
| 10 | grinding_20260605_155816 | yes | 36.967 | 19:58:16 | 173849 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |
| 11 | grinding_20260605_155855 | yes | 64.934 | 19:58:55 | 289079 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |
| 12 | grinding_20260605_160002 | NO | 57.091 | - | - | **unusable** | mcap never uploaded to Drive (metadata.yaml only) |
| 13 | grinding_20260605_160103 | yes | 32.031 | 20:01:03 | 132942 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |

## Key topic rates — complete sessions only (Hz, from mcap message timestamps)

| session | joints | wrench | ee_pose | thermal | color | depth | infra1 | infra2 | cloud | tf |
|---|---|---|---|---|---|---|---|---|---|---|
| 155816 | 491.25 | 491.8 | 198.39 | 4.37 | 0.67 | 0 | 0.09 | 1.03 | 0 | 725.18 |
| 155855 | 470.6 | 471.15 | 191.84 | 4.51 | 1.09 | 0 | 0.26 | 0.7 | 0 | 515.84 |
| 160103 | 436.37 | 437.55 | 178.69 | 4.14 | 1.16 | 0 | 0.62 | 0.32 | 0 | 560.33 |

## Continuity (high-rate robot streams, complete sessions)

| session | topic | rate (Hz) | max gap (s) | gaps >5x median dt |
|---|---|---|---|---|
| 155816 | joint_states | 491.25 | 0.03 | 35 |
| 155816 | wrench | 491.8 | 0.028 | 30 |
| 155855 | joint_states | 470.6 | 0.082 | 203 |
| 155855 | wrench | 471.15 | 0.082 | 193 |
| 160103 | joint_states | 436.37 | 0.054 | 212 |
| 160103 | wrench | 437.55 | 0.054 | 209 |

Gap counts are jitter at 5x a ~2 ms median interval; none reach the
0.25 s dropout threshold.

## metadata.yaml vs mcap message-count mismatches (complete sessions)

None. Every complete mcap contains exactly the message counts its metadata.yaml claims (download integrity confirmed).

## STOP GATE 1 — needs human confirmation

1. Proceed with sessions 155816 (37 s), 155855 (65 s), 160103 (32 s) as passes
   #10/#11/#13? (Confirmed by user 2026-06-12: yes.)
2. Force-roughness label from RAW `/ur20/force_torque_sensor_broadcaster/wrench` — agreed?
3. No depth stream exists: accept sparse stereo-IR (infra1/infra2 snapshots)
   as the only geometric source for the canonical surface, with the option to
   fall back to a force/TCP-contact-derived surface if stereo proves too thin?
4. Grinder TCP offset still unknown — provide measured xyz+rotation for
   configs/robot.yaml, or approve calibration against recorded `/ur20/ee_pose`?
