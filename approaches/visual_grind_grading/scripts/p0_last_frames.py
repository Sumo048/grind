"""Show the last-K frames of passes 6-11 at full res (user: end frames look usable).

Glow-penalizing selection may have buried blue-tinted but surface-visible end
frames. Here we just dump the final frames and let the eye decide.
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
LF = OUT / "last_frames"
LF.mkdir(parents=True, exist_ok=True)
COLOR_TOPIC = "/cam_watch/color/image_raw"
K = 3  # last K frames

summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
sess = {r["pass"]: r["session"] for r in summ}
passes = [f"pass_{i:02d}" for i in range(6, 12)]

rows = []
for p in passes:
    st = read_images(ROOT / "rosbags" / sess[p], COLOR_TOPIC)
    n = len(st.log_t)
    idxs = list(range(max(0, n - K), n))
    tiles = []
    for i in idxs:
        bgr = cv2.cvtColor(st.images[i], cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(LF / f"{p}_f{i}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        t = cv2.resize(bgr, (620, 349))
        cv2.putText(t, f"{p} f{i+1}/{n}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
        cv2.putText(t, f"{p} f{i+1}/{n}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(t)
    while len(tiles) < K:
        tiles.append(np.full((349, 620, 3), 40, np.uint8))
    rows.append(np.hstack(tiles))
    print(f"{p}: last idxs {idxs} (n={n})")

grid = np.vstack(rows)
cv2.imwrite(str(OUT / "p0_last_frames_sheet.png"), grid)
print("wrote", OUT / "p0_last_frames_sheet.png", grid.shape)
