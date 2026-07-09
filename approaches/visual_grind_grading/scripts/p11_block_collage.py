"""Collage of actual training blocks across passes.

Pulls the cached context patches (p7_samples.npz) the CNN trains on. Rows = passes
0..11; each row shows K POSITIVE (ROI/seam, green border) then K NEGATIVE
(plate-not-ROI, red border) blocks. Shows what the detector learns from, per pass.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"

K = 8          # blocks per class per pass
UP = 46        # upscaled block px
BORDER = 3
rng = np.random.default_rng(0)

d = np.load(OUT / "p7_samples.npz", allow_pickle=True)
patches, y, pid = d["patches"], d["y"], d["pid"]


def block(img, color):
    t = cv2.resize(img, (UP, UP), interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(t, BORDER, BORDER, BORDER, BORDER, cv2.BORDER_CONSTANT, value=color)


def pick(mask):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    sel = rng.choice(idx, size=min(K, len(idx)), replace=False)
    return [patches[s] for s in sel]


CELL = UP + 2 * BORDER
gap = np.full((CELL, 6, 3), 35, np.uint8)
biggap = np.full((CELL, 16, 3), 90, np.uint8)
rows = []
for i in range(12):
    pos = [block(b, (0, 200, 0)) for b in pick((pid == i) & (y == 1))]
    neg = [block(b, (0, 0, 220)) for b in pick((pid == i) & (y == 0))]
    while len(pos) < K:
        pos.append(np.full((CELL, CELL, 3), 35, np.uint8))
    while len(neg) < K:
        neg.append(np.full((CELL, CELL, 3), 35, np.uint8))
    lab = np.full((CELL, 64, 3), 25, np.uint8)
    cv2.putText(lab, f"p{i:02d}", (6, CELL // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    parts = [lab]
    for b in pos:
        parts += [gap, b]
    parts += [biggap]
    for b in neg:
        parts += [gap, b]
    rows.append(np.hstack(parts))

# header
W = rows[0].shape[1]
hdr = np.full((30, W, 3), 15, np.uint8)
cv2.putText(hdr, "POSITIVE = ROI/seam (green)        |        NEGATIVE = plate-not-ROI (red)",
            (70, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
rowgap = np.full((6, W, 3), 70, np.uint8)
out = hdr
for r in rows:
    out = np.vstack([out, rowgap, r])
cv2.imwrite(str(OUT / "p11_training_blocks_collage.png"), out)
print("wrote", OUT / "p11_training_blocks_collage.png", out.shape,
      f"({int((y==1).sum())} pos / {int((y==0).sum())} neg total)")
