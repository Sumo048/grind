"""Visualize the WIDE grading bands (~ROI width) per pass (clean frames_endsel).

A p17_wide_by_pass.png  : rows = passes, cols = the wide seam bands tiled along the
                          seam (each ~41x24, upscaled) — inspect every band.
B p17_wide_same_spot.png: the wide band at a fixed mid-seam height, pass 0->11.
C p17_wide_mean.png     : per-pass MEAN wide band, raw + illum-norm, 12 side by side.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"

roi = np.array(json.loads((OUT / "seam_poly.json").read_text())["roi"], np.int32)
rx0, ry0, rw, rh = cv2.boundingRect(roi)
SEAM_CX, W = rx0 + rw // 2, rw          # band width = ROI width (~41)
Y0, Y1, H, YS = ry0, ry0 + rh, 24, 14
SX, SY = 4, 4                            # upscale factors


def bands(bgr):
    x0 = SEAM_CX - W // 2; x1 = SEAM_CX + W // 2
    return [bgr[y:y + H, x0:x1] for y in range(Y0, Y1 - H + 1, YS)]


def up(b, fx=SX, fy=SY):
    return cv2.resize(b, None, fx=fx, fy=fy, interpolation=cv2.INTER_NEAREST)


def lab(img, t):
    cv2.putText(img, t, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(img, t, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return img


per_pass = {}
for i in range(12):
    f = next(SEL.glob(f"pass_{i:02d}_f*.jpg"))
    per_pass[i] = bands(cv2.imread(str(f)))
nb = max(len(v) for v in per_pass.values())

# A: rows = passes, cols = bands
gapc = np.full((H * SY, 4, 3), 60, np.uint8)
rows = []
for i in range(12):
    tiles = [up(b) for b in per_pass[i]]
    while len(tiles) < nb:
        tiles.append(np.zeros((H * SY, W * SX, 3), np.uint8))
    head = lab(np.full((H * SY, 56, 3), 30, np.uint8), f"p{i:02d}")
    row = head
    for t in tiles:
        row = np.hstack([row, gapc, t])
    rows.append(row)
cv2.imwrite(str(OUT / "p17_wide_by_pass.png"), np.vstack(rows))

# B: same mid-seam band across passes
ymid_band = (Y0 + int((Y1 - Y0) * 0.5) - H // 2)
same = []
for i in range(12):
    f = next(SEL.glob(f"pass_{i:02d}_f*.jpg")); bgr = cv2.imread(str(f))
    b = bgr[ymid_band:ymid_band + H, SEAM_CX - W // 2:SEAM_CX + W // 2]
    same.append(lab(up(b, 5, 5), f"p{i:02d}"))
cv2.imwrite(str(OUT / "p17_wide_same_spot.png"), np.hstack(same))

# C: mean band per pass, raw + illum-norm
def illum(b):
    b = b.astype(np.float32)
    for c in range(3):
        ch = b[..., c]; b[..., c] = (ch - ch.mean()) / (ch.std() + 1e-4)
    b = (b - b.min()) / (b.max() - b.min() + 1e-9) * 255
    return b.astype(np.uint8)

rawr, normr = [], []
for i in range(12):
    m = np.stack(per_pass[i]).astype(np.float32).mean(0).astype(np.uint8)
    rawr.append(lab(up(m, 5, 5), f"p{i:02d}")); normr.append(lab(up(illum(m), 5, 5), f"p{i:02d}"))
raw = np.hstack(rawr); norm = np.hstack(normr)
ban = lambda t: lab(np.full((22, raw.shape[1], 3), 40, np.uint8), t)
cv2.imwrite(str(OUT / "p17_wide_mean.png"),
            np.vstack([ban("MEAN wide band (raw, ~ROI width) p00..p11"), raw,
                       ban("MEAN wide band (illum-norm = CNN input) p00..p11"), norm]))
print(f"W={W} bands/pass={nb}; wrote p17_wide_by_pass.png, p17_wide_same_spot.png, p17_wide_mean.png")
