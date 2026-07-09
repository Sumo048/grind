"""Final per-pass best-plate-visible sample, chosen by full-frame scan (p0_filmstrips).

Writes outputs/p0_best_samples_sheet.png: the highest plate_score frame of each
pass (wide plate-area crop), so a human can see the cleanest available view per
pass and judge whether the surface is observable across the ordinal range.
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
WIDE = (360, 300, 770, 525)
COLOR_TOPIC = "/cam_watch/color/image_raw"

best = json.loads((OUT / "p0_filmstrip_best.json").read_text())
x0, y0, x1, y1 = WIDE
tiles = []
for b in best:
    st = read_images(ROOT / "rosbags" / b["session"], COLOR_TOPIC)
    bgr = cv2.cvtColor(st.images[b["best_frame"]], cv2.COLOR_RGB2BGR)
    crop = bgr[y0:y1, x0:x1]
    crop = cv2.resize(crop, None, fx=1.5, fy=1.5)
    lab = f"{b['pass']} f{b['best_frame']}/{b['n']} s={b['best_score']:+.2f}"
    cv2.putText(crop, lab, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(crop, lab, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    tiles.append(crop)
h, w = tiles[0].shape[:2]
grid = np.full((3 * h, 4 * w, 3), 40, np.uint8)
for k, t in enumerate(tiles):
    r, c = divmod(k, 4)
    grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
cv2.imwrite(str(OUT / "p0_best_samples_sheet.png"), grid)
print("wrote", OUT / "p0_best_samples_sheet.png", grid.shape)
