#!/usr/bin/env python
"""Render reports/01_bag_audit.md from the per-session audit JSONs.

Tables are generated from data/processed/audit/*.json; the narrative sections
(context, topic identification, known issues, gate questions) are maintained
here as static text so the whole report is reproducible with one command.

Usage:
    .venv/bin/python scripts/01_write_report.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
AUDIT_DIR = REPO / "data/processed/audit"
OUT = REPO / "reports/01_bag_audit.md"

KEY_TOPICS = [
    ("/ur20/joint_states", "joints"),
    ("/ur20/force_torque_sensor_broadcaster/wrench", "wrench"),
    ("/ur20/ee_pose", "ee_pose"),
    ("/thermal/image_raw", "thermal"),
    ("/cam_watch/color/image_raw", "color"),
    ("/cam_watch/depth/image_rect_raw", "depth"),
    ("/cam_watch/infra1/image_rect_raw", "infra1"),
    ("/cam_watch/infra2/image_rect_raw", "infra2"),
    ("/cam_watch/transform_igev_points", "cloud"),
    ("/tf", "tf"),
]

PREAMBLE = """\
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
"""

GATE = """\
## STOP GATE 1 — needs human confirmation

1. Proceed with sessions 155816 (37 s), 155855 (65 s), 160103 (32 s) as passes
   #10/#11/#13? (Confirmed by user 2026-06-12: yes.)
2. Force-roughness label from RAW `/ur20/force_torque_sensor_broadcaster/wrench` — agreed?
3. No depth stream exists: accept sparse stereo-IR (infra1/infra2 snapshots)
   as the only geometric source for the canonical surface, with the option to
   fall back to a force/TCP-contact-derived surface if stereo proves too thin?
4. Grinder TCP offset still unknown — provide measured xyz+rotation for
   configs/robot.yaml, or approve calibration against recorded `/ur20/ee_pose`?
"""


def fmt_ts(ns: int | None) -> str:
    if ns is None:
        return "-"
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).strftime("%H:%M:%S")


def main() -> int:
    recs = [json.loads(f.read_text()) for f in sorted(AUDIT_DIR.glob("grinding_*.json"))]
    if not recs:
        print("no audit JSONs found; run scripts/01_audit_bags.py first", file=sys.stderr)
        return 1

    lines: list[str] = [PREAMBLE]
    w = lines.append

    w("## Session summary")
    w("")
    w("| # | session | mcap | duration (s) | start (UTC) | msgs in mcap | verdict | reasons |")
    w("|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(recs, 1):
        has_mcap = bool(r["mcap_files"])
        dur = r.get("observed_duration_s", r.get("meta", {}).get("duration_s", "-"))
        start = fmt_ts(r.get("observed_start_ns"))
        n = sum(t.get("count", 0) for t in r.get("topics", {}).values())
        if has_mcap:
            verdict, reasons = r["verdict"], "; ".join(r.get("verdict_reasons", [])) or "-"
        else:
            verdict = "unusable"
            reasons = "mcap never uploaded to Drive (metadata.yaml only)"
        w(f"| {i} | {r['session']} | {'yes' if has_mcap else 'NO'} | {dur} | {start} "
          f"| {n if has_mcap else '-'} | **{verdict}** | {reasons} |")
    w("")

    w("## Key topic rates — complete sessions only (Hz, from mcap message timestamps)")
    w("")
    w("| session | " + " | ".join(short for _, short in KEY_TOPICS) + " |")
    w("|" + "---|" * (len(KEY_TOPICS) + 1))
    for r in recs:
        if not r["mcap_files"]:
            continue
        cells = []
        for topic, _ in KEY_TOPICS:
            st = r.get("topics", {}).get(topic, {})
            cells.append("0" if st.get("count", 0) == 0 else str(st.get("rate_hz", st["count"])))
        w(f"| {r['session'][-6:]} | " + " | ".join(cells) + " |")
    w("")

    w("## Continuity (high-rate robot streams, complete sessions)")
    w("")
    w("| session | topic | rate (Hz) | max gap (s) | gaps >5x median dt |")
    w("|---|---|---|---|---|")
    for r in recs:
        for topic in ("/ur20/joint_states", "/ur20/force_torque_sensor_broadcaster/wrench"):
            st = r.get("topics", {}).get(topic, {})
            if st.get("count", 0) < 2:
                continue
            w(f"| {r['session'][-6:]} | {topic.split('/')[-1]} | {st.get('rate_hz','-')} "
              f"| {st.get('max_gap_s','-')} | {st.get('n_gaps','-')} |")
    w("")
    w("Gap counts are jitter at 5x a ~2 ms median interval; none reach the")
    w("0.25 s dropout threshold.")
    w("")

    w("## metadata.yaml vs mcap message-count mismatches (complete sessions)")
    w("")
    rows = [
        (r["session"][-6:], t, mm)
        for r in recs if r["mcap_files"]
        for t, mm in r.get("count_mismatches", {}).items()
    ]
    if not rows:
        w("None. Every complete mcap contains exactly the message counts its "
          "metadata.yaml claims (download integrity confirmed).")
    else:
        w("| session | topic | metadata | mcap |")
        w("|---|---|---|---|")
        for sess, t, mm in rows:
            w(f"| {sess} | {t} | {mm['metadata']} | {mm['mcap']} |")
    w("")
    w(GATE)

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
