"""Render passes 6-11 color frames to MP4 so the grinding can be watched.

Native color capture is ~1 fps; we play back at PLAY_FPS to make it watchable.
Each frame is labelled with pass + frame index. Writes one combined video
(passes 6-11 in order) plus one per-pass video.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

OUT = ROOT / "approaches/visual_grind_grading/outputs"
VID = OUT / "videos"
VID.mkdir(parents=True, exist_ok=True)
COLOR_TOPIC = "/cam_watch/color/image_raw"
PLAY_FPS = 4

summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
sess = {r["pass"]: r["session"] for r in summ}
passes = [f"pass_{i:02d}" for i in range(6, 12)]

W, H = 1280, 720
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
combined = cv2.VideoWriter(str(VID / "passes_06-11.mp4"), fourcc, PLAY_FPS, (W, H))


def label(img, txt):
    cv2.putText(img, txt, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
    cv2.putText(img, txt, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)


for p in passes:
    st = read_images(ROOT / "rosbags" / sess[p], COLOR_TOPIC)
    n = len(st.log_t)
    pv = cv2.VideoWriter(str(VID / f"{p}.mp4"), fourcc, PLAY_FPS, (W, H))
    for i in range(n):
        bgr = cv2.cvtColor(st.images[i], cv2.COLOR_RGB2BGR)
        if bgr.shape[1] != W or bgr.shape[0] != H:
            bgr = cv2.resize(bgr, (W, H))
        label(bgr, f"{p}  frame {i+1}/{n}  ({sess[p]})")
        pv.write(bgr)
        combined.write(bgr)
    pv.release()
    print(f"{p}: {n} frames -> videos/{p}.mp4")

combined.release()
print("wrote", VID / "passes_06-11.mp4")
