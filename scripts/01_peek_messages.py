#!/usr/bin/env python
"""Decode the first message(s) of key topics in one session -- identification
evidence for the audit report (frame_ids, image encodings/resolution, joint
names, Float32MultiArray layout, PointCloud2 fields).

Usage:
    .venv/bin/python scripts/01_peek_messages.py rosbags/grinding_20260605_155816
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

PEEK_TOPICS = {
    "/ur20/joint_states": 1,
    "/ur20/force_torque_sensor_broadcaster/wrench": 2,
    "/ur20/force_torque_sensor_broadcaster/wrench_filtered": 1,
    "/ur20/wrench": 1,
    "/ur20/ee_pose": 1,
    "/ur20/ee_twist": 1,
    "/ur20/robot_tcp_pose": 1,
    "/thermal/image_raw": 1,
    "/cam_watch/color/image_raw": 1,
    "/cam_watch/infra1/image_rect_raw": 1,
    "/cam_watch/infra2/image_rect_raw": 1,
    "/cam_watch/color/camera_info": 1,
    "/cam_watch/transform_igev_points": 1,
    "/tf_static": 2,
    "/audio/raw": 1,
    "/robot/position_error": 1,
    "/robot/skill_status": 1,
}


def describe(msg, depth=0) -> str:
    pad = "  " * depth
    out = []
    if hasattr(msg, "__slots__"):
        for s in msg.__slots__:
            v = getattr(msg, s)
            if hasattr(v, "__slots__"):
                out.append(f"{pad}{s}:")
                out.append(describe(v, depth + 1))
            elif isinstance(v, (bytes, bytearray)):
                out.append(f"{pad}{s}: <{len(v)} bytes> {v[:24]!r}...")
            elif isinstance(v, (list, tuple)) and len(v) > 12:
                out.append(f"{pad}{s}: [{len(v)} items] {v[:6]}...")
            elif isinstance(v, list) and v and hasattr(v[0], "__slots__"):
                out.append(f"{pad}{s}: [{len(v)} items]")
                for item in v[:3]:
                    out.append(describe(item, depth + 1))
            else:
                out.append(f"{pad}{s}: {v}")
    else:
        out.append(f"{pad}{msg}")
    return "\n".join(out)


def main() -> int:
    sess = Path(sys.argv[1])
    remaining = dict(PEEK_TOPICS)
    seen = defaultdict(int)
    for mc in sorted(sess.glob("*.mcap")):
        with open(mc, "rb") as f:
            reader = make_reader(f, decoder_factories=[DecoderFactory()])
            for schema, channel, message, decoded in reader.iter_decoded_messages():
                t = channel.topic
                if t not in remaining:
                    continue
                seen[t] += 1
                print(f"\n=== {t}  [{schema.name}]  log_time={message.log_time} ===")
                print(describe(decoded))
                if seen[t] >= remaining[t]:
                    del remaining[t]
                if not remaining:
                    return 0
    if remaining:
        print(f"\n(not found in bag: {sorted(remaining)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
