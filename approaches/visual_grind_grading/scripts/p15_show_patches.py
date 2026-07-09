"""Visualize the actual grading patches per pass (clean frames_endsel).

Sheets:
  A p15_patches_by_pass.png   : rows = passes, cols = sample detector-selected seam
                                12px blocks (upscaled nearest) — inspect each patch.
  B p15_mean_seam_per_pass.png: per-pass MEAN seam patch (raw) and mean ILLUM-NORM
                                seam patch (what the CNN grades on), 12 passes side by
                                side — inspect cross-pass appearance / progression.
  C p15_same_spot.png         : the seam patch nearest a fixed seam location, pass
                                0->11 in a row — same physical spot across passes.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"
import torch
DEV = "cuda" if torch.cuda.is_available() else "cpu"
THR = 0.65
UP = 64        # upscale patches to this for display


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


p7 = _imp("p7", "p7_cnn_train.py"); bs = _imp("p7bs", "p7_build_samples.py")

meta = json.loads(str(np.load(OUT / "p7_samples.npz", allow_pickle=True)["meta"]))
B, C, NET = meta["BLK"], meta["ctx_px"], meta["NET_IN"]
plate = np.array(json.loads((OUT / "seam_poly.json").read_text())["plate"], np.int32)
bx0, by0, bw, bh = cv2.boundingRect(plate)
cells = [(x, y) for y in range(by0, by0 + bh - B + 1, B) for x in range(bx0, bx0 + bw - B + 1, B)
         if cv2.pointPolygonTest(plate, (float(x + B / 2), float(y + B / 2)), False) >= 0]
net = p7.TinyNet().to(DEV); net.load_state_dict(torch.load(OUT / "roi_cnn/roi_cnn.pt", map_location=DEV)); net.eval()


def up(p, size=UP):
    return cv2.resize(p, (size, size), interpolation=cv2.INTER_NEAREST)


def label(img, txt, color=(0, 255, 255)):
    cv2.putText(img, txt, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(img, txt, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return img


per_pass = {}      # pass -> list of (y, blk12, ctx)
for i in range(12):
    f = next(SEL.glob(f"pass_{i:02d}_f*.jpg")); bgr = cv2.imread(str(f))
    ctx = np.stack([cv2.resize(bs.crop_context(bgr, int(x + B / 2), int(y + B / 2), C), (NET, NET)) for (x, y) in cells])
    prob = p7.predict(net, (ctx.astype(np.float32) / 255).transpose(0, 3, 1, 2).copy())
    sel = []
    for k, (x, y) in enumerate(cells):
        if prob[k] >= THR:
            sel.append((y, bgr[y:y + B, x:x + B].copy()))
    sel.sort(key=lambda t: t[0])
    per_pass[i] = sel

# ---- Sheet A: rows = passes, cols = sample patches ----
NS = 10
rows = []
for i in range(12):
    sel = per_pass[i]
    if len(sel) > NS:
        idx = np.linspace(0, len(sel) - 1, NS).round().astype(int)
        sel = [sel[k] for k in idx]
    tiles = [up(b) for _, b in sel]
    while len(tiles) < NS:
        tiles.append(np.zeros((UP, UP, 3), np.uint8))
    head = label(np.full((UP, 60, 3), 30, np.uint8), f"p{i:02d}")
    rows.append(np.hstack([head] + tiles))
cv2.imwrite(str(OUT / "p15_patches_by_pass.png"), np.vstack(rows))

# ---- Sheet B: mean seam patch (raw) + mean illum-norm, 12 passes ----
def illum_norm_np(p):
    p = p.astype(np.float32)
    for c in range(3):
        ch = p[..., c]; p[..., c] = (ch - ch.mean()) / (ch.std() + 1e-4)
    p = (p - p.min()) / (p.max() - p.min() + 1e-9) * 255
    return p.astype(np.uint8)

raw_row, norm_row = [], []
for i in range(12):
    blks = np.stack([cv2.resize(b, (B, B)) for _, b in per_pass[i]]).astype(np.float32)
    mean = blks.mean(0).astype(np.uint8)
    raw_row.append(label(up(mean, 90), f"p{i:02d}"))
    norm_row.append(label(up(illum_norm_np(mean), 90), f"p{i:02d}"))
gap = np.full((20, 90 * 12, 3), 50, np.uint8)
raw = np.hstack(raw_row); norm = np.hstack(norm_row)
banner = lambda t: label(np.full((22, raw.shape[1], 3), 40, np.uint8), t)
cv2.imwrite(str(OUT / "p15_mean_seam_per_pass.png"),
            np.vstack([banner("MEAN seam patch (raw) p00..p11"), raw, gap,
                       banner("MEAN seam patch (illum-norm = what CNN grades) p00..p11"), norm]))

# ---- Sheet C: same seam spot across passes ----
TARGET_Y = by0 + int(bh * 0.55)     # a fixed mid-seam height
same = []
for i in range(12):
    sel = per_pass[i]
    if not sel:
        same.append(np.zeros((UP, UP, 3), np.uint8)); continue
    best = min(sel, key=lambda t: abs(t[0] - TARGET_Y))
    same.append(label(up(best[1], 96), f"p{i:02d}"))
cv2.imwrite(str(OUT / "p15_same_spot.png"), np.hstack(same))

print("seam patches/pass:", {i: len(per_pass[i]) for i in range(12)})
print("wrote p15_patches_by_pass.png, p15_mean_seam_per_pass.png, p15_same_spot.png")
