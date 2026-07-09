"""Phase 0 step 2: contact sheets of first vs last color frame per pass.

Lets a human (and me) eyeball: (a) which convention gives the cleanest grind-strip
view, (b) whether cumulative grinding is even visible across passes.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
FRAMES = OUT / "frames_raw"


def load(passid: str, which: str) -> np.ndarray:
    meta = json.loads((OUT / "p0_frame_meta.json").read_text())
    row = next(r for r in meta if r["pass"] == passid)
    idx = row["saved_idxs"][0] if which == "first" else row["saved_idxs"][-1]
    p = FRAMES / f"{passid}_f{idx:03d}.jpg"
    return cv2.imread(str(p)), idx


def sheet(which: str, scale: float = 0.5) -> np.ndarray:
    meta = json.loads((OUT / "p0_frame_meta.json").read_text())
    passes = [r["pass"] for r in meta]
    tiles = []
    for p in passes:
        img, idx = load(p, which)
        img = cv2.resize(img, None, fx=scale, fy=scale)
        cv2.putText(img, f"{p} f{idx}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, f"{p} f{idx}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(img)
    h, w = tiles[0].shape[:2]
    cols, rows = 4, 3
    grid = np.zeros((rows * h, cols * w, 3), np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
    return grid


for which in ("first", "last"):
    g = sheet(which)
    outp = OUT / f"p0_sheet_{which}.png"
    cv2.imwrite(str(outp), g)
    print("wrote", outp, g.shape)
