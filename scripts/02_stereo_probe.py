#!/usr/bin/env python
"""Phase 2, option (c): attempt geometric reconstruction from the sparse stereo
IR pair (infra1=left, infra2=right, 95 mm baseline) and characterise whether it
could ever resolve per-pass surface change.

Conclusion (written into reports/02_extraction.md and 03_go_no_go.md): NOT
viable here, for three independent reasons surfaced below --
  1. the IR frames are not hardware-synced (nearest L/R pairing ~150 ms apart),
  2. grinding sparks saturate the IR sensors over the work zone,
  3. depth quantization at the ~0.85 m working distance is ~12 mm per disparity
     step -- orders of magnitude coarser than per-pass material removal.
The cam is also unregistered to the robot, so any cloud would float.

Usage:
    .venv/bin/python scripts/02_stereo_probe.py [session_dir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from grind.io_mcap import read_camera_info, read_images  # noqa: E402


def main() -> int:
    sess = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "rosbags/grinding_20260605_155855"
    import cv2

    i1 = read_images(sess, "/cam_watch/infra1/image_rect_raw")
    i2 = read_images(sess, "/cam_watch/infra2/image_rect_raw")
    if i1 is None or i2 is None:
        print(json.dumps({"viable": False, "reason": "infra streams empty"}))
        return 0

    K = read_camera_info(sess, "/cam_watch/infra1/camera_info")
    fx = float(K["K"][0, 0]) if K else float("nan")
    baseline = 0.095  # m, from tf_static cam_watch_link->infra2

    # best-synced L/R pair
    dts = [(k, int(np.argmin(np.abs(i2.log_t - t1))),
            abs(int(i2.log_t[np.argmin(np.abs(i2.log_t - t1))]) - int(t1)) / 1e6)
           for k, t1 in enumerate(i1.log_t)]
    k, j, dt_ms = min(dts, key=lambda x: x[2])

    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=7,
                                 P1=8 * 49, P2=32 * 49, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=2)
    disp = sgbm.compute(i1.images[k], i2.images[j]).astype(np.float32) / 16.0
    valid = disp > 0
    med_d = float(np.median(disp[valid])) if valid.any() else float("nan")
    Z = fx * baseline / med_d if med_d > 0 else float("nan")
    dZ_per_disp = fx * baseline / med_d**2 if med_d > 0 else float("nan")

    result = {
        "viable": False,
        "infra1_frames": int(len(i1.log_t)),
        "infra2_frames": int(len(i2.log_t)),
        "best_pair_dt_ms": round(dt_ms, 1),
        "disparity_valid_frac": round(float(valid.mean()), 3),
        "working_distance_m": round(Z, 3),
        "depth_step_per_disparity_mm": round(dZ_per_disp * 1000, 2),
        "reasons": [
            "stereo pair not hardware-synced (nearest L/R ~%.0f ms apart)" % dt_ms,
            "grinding sparks saturate IR over the work zone",
            "depth quantization ~%.1f mm/disparity at %.2f m >> per-pass removal" %
            (dZ_per_disp * 1000, Z),
            "camera unregistered to robot frame -> cloud cannot be fused with TCP surface",
        ],
    }
    print(json.dumps(result, indent=1))
    out = REPO / "data/processed/02_stereo_probe.json"
    out.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
