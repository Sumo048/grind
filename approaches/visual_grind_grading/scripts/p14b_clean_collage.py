"""Replace p12_clean_roi_collage.png with the clean end-frame ROI patches.

Same layout as the old p12 collage (rows = passes, K ROI blocks each, green
border) but sourced from p14_endframe_patches.npz -> the grinder-cleared end
frames, not the per-frame cache.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "outputs"

d = np.load(OUT / "p14_endframe_patches.npz", allow_pickle=True)
patches, y, pid = d["patches"], d["y"], d["pid"]

K, UP, B = 10, 46, 3
rng = np.random.default_rng(0)
CELL = UP + 2 * B
gap = np.full((CELL, 5, 3), 35, np.uint8)

rows = []
for i in range(12):
    idx = np.where((pid == i) & (y == 1))[0]
    sel = rng.choice(idx, size=min(K, len(idx)), replace=False) if len(idx) else []
    tiles = []
    for s in sel:
        t = cv2.resize(patches[s], (UP, UP), interpolation=cv2.INTER_NEAREST)
        tiles.append(cv2.copyMakeBorder(t, B, B, B, B, cv2.BORDER_CONSTANT, value=(0, 200, 0)))
    while len(tiles) < K:
        tiles.append(np.full((CELL, CELL, 3), 35, np.uint8))
    lab = np.full((CELL, 60, 3), 25, np.uint8)
    cv2.putText(lab, f"p{i:02d}", (4, CELL // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    parts = [lab]
    for t in tiles:
        parts += [gap, t]
    rows.append(np.hstack(parts))

W = rows[0].shape[1]
rowgap = np.full((6, W, 3), 70, np.uint8)
out = rows[0]
for r in rows[1:]:
    out = np.vstack([out, rowgap, r])
cv2.imwrite(str(OUT / "p12_clean_roi_collage.png"), out)
print("wrote", OUT / "p12_clean_roi_collage.png", out.shape)
print(f"ROI patches/pass = {int((y==1).sum())//12}, plate/pass = {int((y==0).sum())//12}, "
      f"total/pass = {len(patches)//12}")
