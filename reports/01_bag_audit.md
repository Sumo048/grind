# Phase 1 — Bag Audit

**Dataset**: 13 grinding sessions recorded 2026-06-05 (UTC evening), rosbag2/mcap,
ROS 2 Jazzy. One human-driven grinding pass per session over the same object.

**Availability** (updated 2026-06-13): the Google Drive upload, initially
partial (3 mcaps), has since completed. **All 13 mcaps are now present.** Twelve
are usable; one (150232, 1.7 s) is an aborted recording. Phase 2/3 now run on the
**full 12-pass smoothing progression** — the decisive monotonicity test that the
earlier 3-pass run (passes #9/#10/#12 only, late/near-smooth) could not power.
The audit below covers all 13; the audit script is resumable.

**Pass index** = start-time order: pass 0 (154259) is the first/roughest grind,
pass 11 (160103) the last/smoothest. See reports/03 for the go/no-go on the full
progression.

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
  IGEV-stereo-derived) has 4 messages in the *entire* dataset, none in any
  usable session. **No usable depth stream exists.** Geometric surface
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
5. metadata.yaml message counts match mcap contents exactly for every complete
   session → no truncation in what was uploaded.

## Verdict rules

- `unusable`: no/unreadable mcap, observed duration < 10 s, or a core topic
  (`joint_states`, raw `wrench`) empty.
- `degraded`: an expected topic is empty or a robot stream has a gap > 0.25 s.
  (The 12 usable sessions are `degraded` solely because depth/cloud are
  empty; their force/kinematics layers are clean.)
- `usable`: everything else.

## Session summary

| # | session | mcap | duration (s) | start (UTC) | msgs in mcap | verdict | reasons |
|---|---|---|---|---|---|---|---|
| 1 | grinding_20260605_150232 | yes | 1.673 | 19:02:32 | 4119 | **unusable** | duration 1.7s < 10.0s -- aborted recording [INFERRED]; expected topic /cam_watch/color/image_raw empty; expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/infra1/image_rect_raw empty; expected topic /cam_watch/infra2/image_rect_raw empty |
| 2 | grinding_20260605_154259 | yes | 130.185 | 19:42:59 | 464183 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |
| 3 | grinding_20260605_154537 | yes | 46.075 | 19:45:37 | 129147 | **degraded** | /ur20/force_torque_sensor_broadcaster/wrench_filtered: dropout, max gap 0.334s; /ur20/wrench: dropout, max gap 0.336s; /ur20/ee_pose: dropout, max gap 0.338s; /ur20/robot_tcp_pose: dropout, max gap 0.34s; expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |
| 4 | grinding_20260605_154637 | yes | 81.564 | 19:46:38 | 389911 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |
| 5 | grinding_20260605_154810 | yes | 56.572 | 19:48:10 | 253299 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |
| 6 | grinding_20260605_154911 | yes | 88.127 | 19:49:11 | 388488 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |
| 7 | grinding_20260605_155106 | yes | 12.425 | 19:51:06 | 51885 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |
| 8 | grinding_20260605_155454 | yes | 102.696 | 19:54:54 | 473007 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty |
| 9 | grinding_20260605_155649 | yes | 44.296 | 19:56:50 | 208421 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |
| 10 | grinding_20260605_155816 | yes | 36.967 | 19:58:16 | 173849 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |
| 11 | grinding_20260605_155855 | yes | 64.934 | 19:58:55 | 289079 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |
| 12 | grinding_20260605_160002 | yes | 57.091 | 20:00:02 | 187813 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |
| 13 | grinding_20260605_160103 | yes | 32.031 | 20:01:03 | 132942 | **degraded** | expected topic /cam_watch/depth/image_rect_raw empty; expected topic /cam_watch/transform_igev_points empty |

## Key topic rates — complete sessions only (Hz, from mcap message timestamps)

| session | joints | wrench | ee_pose | thermal | color | depth | infra1 | infra2 | cloud | tf |
|---|---|---|---|---|---|---|---|---|---|---|
| 150232 | 501.12 | 501.14 | 201.13 | 9.82 | 0 | 0 | 0 | 0 | 1 | 356.32 |
| 154259 | 372.24 | 373.36 | 149.23 | 3.47 | 0.99 | 0 | 0.17 | 0.6 | 0 | 414.9 |
| 154537 | 292.46 | 294.41 | 110.85 | 1.73 | 1.42 | 0 | 0.43 | 0.69 | 0 | 386.38 |
| 154637 | 490.57 | 490.95 | 198.56 | 4.34 | 0.71 | 0 | 0.09 | 1.16 | 0 | 716.74 |
| 154810 | 471.85 | 471.96 | 192.32 | 4.43 | 0.94 | 0 | 0.2 | 0.9 | 0 | 573.11 |
| 154911 | 465.01 | 465.83 | 190.31 | 4.43 | 1.01 | 0 | 0.07 | 0.69 | 0 | 517.63 |
| 155106 | 489.67 | 490.47 | 193.19 | 4.61 | 1.01 | 0 | 1 | 1.42 | 0 | 331.24 |
| 155454 | 480.55 | 480.9 | 195.45 | 4.39 | 0.94 | 0 | 0.11 | 0.65 | 0.36 | 596.6 |
| 155649 | 484.64 | 485.1 | 196.28 | 4.39 | 0.84 | 0 | 0.26 | 1.12 | 0 | 732.74 |
| 155816 | 491.25 | 491.8 | 198.39 | 4.37 | 0.67 | 0 | 0.09 | 1.03 | 0 | 725.18 |
| 155855 | 470.6 | 471.15 | 191.84 | 4.51 | 1.09 | 0 | 0.26 | 0.7 | 0 | 515.84 |
| 160002 | 348.58 | 350.52 | 139.54 | 2.32 | 0.58 | 0 | 0.78 | 1.27 | 0 | 443.63 |
| 160103 | 436.37 | 437.55 | 178.69 | 4.14 | 1.16 | 0 | 0.62 | 0.32 | 0 | 560.33 |

## Continuity (high-rate robot streams, complete sessions)

| session | topic | rate (Hz) | max gap (s) | gaps >5x median dt |
|---|---|---|---|---|
| 150232 | joint_states | 501.12 | 0.008 | 0 |
| 150232 | wrench | 501.14 | 0.008 | 0 |
| 154259 | joint_states | 372.24 | 0.152 | 1505 |
| 154259 | wrench | 373.36 | 0.151 | 1489 |
| 154537 | joint_states | 292.46 | 0.334 | 775 |
| 154537 | wrench | 294.41 | 0.334 | 757 |
| 154637 | joint_states | 490.57 | 0.026 | 73 |
| 154637 | wrench | 490.95 | 0.024 | 65 |
| 154810 | joint_states | 471.85 | 0.055 | 154 |
| 154810 | wrench | 471.96 | 0.051 | 146 |
| 154911 | joint_states | 465.01 | 0.112 | 282 |
| 154911 | wrench | 465.83 | 0.111 | 277 |
| 155106 | joint_states | 489.67 | 0.019 | 12 |
| 155106 | wrench | 490.47 | 0.017 | 11 |
| 155454 | joint_states | 480.55 | 0.132 | 155 |
| 155454 | wrench | 480.9 | 0.131 | 148 |
| 155649 | joint_states | 484.64 | 0.029 | 67 |
| 155649 | wrench | 485.1 | 0.029 | 66 |
| 155816 | joint_states | 491.25 | 0.03 | 35 |
| 155816 | wrench | 491.8 | 0.028 | 30 |
| 155855 | joint_states | 470.6 | 0.082 | 203 |
| 155855 | wrench | 471.15 | 0.082 | 193 |
| 160002 | joint_states | 348.58 | 0.226 | 717 |
| 160002 | wrench | 350.52 | 0.226 | 715 |
| 160103 | joint_states | 436.37 | 0.054 | 212 |
| 160103 | wrench | 437.55 | 0.054 | 209 |

Gap counts are jitter at 5x a ~2 ms median interval; none reach the
0.25 s dropout threshold.

## metadata.yaml vs mcap message-count mismatches (complete sessions)

None. Every complete mcap contains exactly the message counts its metadata.yaml claims (download integrity confirmed).

## STOP GATE 1 — resolved

1. ✅ All 13 mcaps now downloaded; 12 usable (150232 aborted). Phase 2/3 run on
   the full 12-pass progression.
2. ✅ Force-roughness label from RAW `/ur20/force_torque_sensor_broadcaster/wrench`
   (user-confirmed). NB: the full-data go/no-go (reports/03) finds this label
   does **not** track smoothing — see that report and 03b.
3. ✅ Both geometric sources attempted (stereo-IR + TCP-contact surface); stereo
   unusable (depth empty, unregistered, spark-saturated — reports/03).
4. ⏳ Grinder TCP offset still unmeasured; pipeline calibrates against
   `/ur20/ee_pose` (= flange) and flags the residual tool offset in
   configs/robot.yaml. Cross-pass results are invariant to it.
