"""Collage of just the ground-truth ROI (seam polygon) region, one per pass.

Perspective-warp the ROI quad (seam_poly.json "roi") from each pass's end frame to
a fixed rectangle; place all 12 side by side. Shows the actual seam appearance
across the ordinal range, isolated from the rest of the plate.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"

roi = np.array(json.loads((OUT / "seam_poly.json").read_text())["roi"], np.float32)  # TL,TR,BR,BL
RW, RH = 80, 240
DST = np.float32([[0, 0], [RW, 0], [RW, RH], [0, RH]])
M = cv2.getPerspectiveTransform(roi, DST)

tiles, labels = [], []
for i in range(12):
    p = f"pass_{i:02d}"
    f = next(SEL.glob(f"{p}_f*.jpg"))
    img = cv2.imread(str(f))
    warp = cv2.warpPerspective(img, M, (RW, RH))
    cv2.imwrite(str(OUT / f"roi_only_{p}.png"), warp)
    lab = np.full((26, RW, 3), 30, np.uint8)
    cv2.putText(lab, p[-2:], (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    tiles.append(np.vstack([lab, warp]))

gap = np.full((tiles[0].shape[0], 6, 3), 60, np.uint8)
collage = tiles[0]
for t in tiles[1:]:
    collage = np.hstack([collage, gap, t])
cv2.imwrite(str(OUT / "p10_roi_collage.png"), collage)
cv2.imwrite(str(OUT / "p10_roi_collage_2x.png"),
            cv2.resize(collage, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
print("wrote", OUT / "p10_roi_collage.png", collage.shape)
