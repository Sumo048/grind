"""Phase 1: perspective-crop the user's hand-picked quad from all 12 end frames.

User points (full-res 1280x720, order TL,TR,BR,BL):
  [[600,409],[623,410],[621,520],[584,515]]
Warp each pass's end frame quad to a fixed rectangle so the same physical region
is normalised across passes. Writes 12 crops + a labelled comparison sheet.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"
CROPS = OUT / "region_crops"
CROPS.mkdir(parents=True, exist_ok=True)

PTS = np.float32([[600, 409], [623, 410], [621, 520], [584, 515]])  # TL,TR,BR,BL
RW, RH = 90, 300        # warped rectangle (px); ~aspect of the quad
DST = np.float32([[0, 0], [RW, 0], [RW, RH], [0, RH]])
M = cv2.getPerspectiveTransform(PTS, DST)

choices = json.loads((OUT / "p0_endframe_choices.json").read_text())
tiles = []
for i in range(12):
    p = f"pass_{i:02d}"
    f = next(SEL.glob(f"{p}_f*.jpg"))
    img = cv2.imread(str(f))
    warp = cv2.warpPerspective(img, M, (RW, RH))
    cv2.imwrite(str(CROPS / f"{p}.png"), warp)
    t = warp.copy()
    cv2.putText(t, p[-2:], (3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(t, p[-2:], (3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tiles.append(t)
    print(f"{p}: {f.name} -> region_crops/{p}.png")

gap = np.full((RH, 6, 3), 60, np.uint8)
strip = tiles[0]
for t in tiles[1:]:
    strip = np.hstack([strip, gap, t])
cv2.imwrite(str(OUT / "p1_region_strip.png"), strip)
# also a 2x zoom for legibility
cv2.imwrite(str(OUT / "p1_region_strip_2x.png"),
            cv2.resize(strip, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
print("wrote", OUT / "p1_region_strip.png", strip.shape)
