"""Save + sheet the single best (max plate_score) FULL frame per pass.

best_frame indices come from p0_filmstrips.py (scored every frame of every pass).
Writes full-res JPGs to outputs/best_full/ and a 4x3 overview sheet.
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
BF = OUT / "best_full"
BF.mkdir(parents=True, exist_ok=True)
COLOR_TOPIC = "/cam_watch/color/image_raw"

best = json.loads((OUT / "p0_filmstrip_best.json").read_text())
tiles = []
for b in best:
    st = read_images(ROOT / "rosbags" / b["session"], COLOR_TOPIC)
    bgr = cv2.cvtColor(st.images[b["best_frame"]], cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(BF / f"{b['pass']}_f{b['best_frame']}.jpg"), bgr,
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    t = cv2.resize(bgr, (620, 349))
    lab = f"{b['pass']}  frame {b['best_frame']}/{b['n']}  score={b['best_score']:+.2f}"
    cv2.putText(t, lab, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
    cv2.putText(t, lab, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    tiles.append(t)
    print(f"{b['pass']}: frame {b['best_frame']}/{b['n']} -> best_full/{b['pass']}_f{b['best_frame']}.jpg")

h, w = tiles[0].shape[:2]
grid = np.full((3 * h, 4 * w, 3), 40, np.uint8)
for k, t in enumerate(tiles):
    r, c = divmod(k, 4)
    grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
cv2.imwrite(str(OUT / "p0_best_full_sheet.png"), grid)
print("wrote", OUT / "p0_best_full_sheet.png", grid.shape)
