"""Build CNN ROI-detector samples: context patches labeled by ROI overlap,
SAMPLED ONLY INSIDE THE PLATE (surroundings excluded by design).

Domain = plate polygon (block kept only if its centre is inside the plate).
Label unit = the 12px OPERATING block we paint at inference (= 0.6 * 20px decision
scale): POSITIVE if >= THRESH of it lies inside the ROI (seam) polygon, else
NEGATIVE (plate-not-ROI). Grid stride = the operating block, so training centres
coincide with inference sub-blocks (train == inference). Detector INPUT = a 24px
CONTEXT window centred on the block (= 1.2x the 20px decision scale = 2.0x the 12px
paint block), resized to NET_IN. Sampled over multiple seam-visible frames per pass.

Reads outputs/seam_poly.json: {"roi": [[x,y]...], "plate": [[x,y]...]}.
Caches outputs/p7_samples.npz: patches uint8 (N,NET_IN,NET_IN,3), y, pid, xy, meta.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


p1bm = _imp("p1bm", "p1_blocks_multiframe.py")

# Operating block = the unit we PAINT at inference (0.6 * 20px decision scale = 12px).
# Train labels on THIS block so train==inference. Decision/context window stays 24px
# (= 1.2x the 20px decision scale = 2.0x the 12px paint block -- same pixels).
BLK, STRIDE, THRESH = 12, 12, 0.60
CONTEXT = 2.0      # ctx = 2.0 * 12 = 24px
NET_IN = 32
MAXF = 20


def crop_context(img, cx, cy, c):
    h, w = img.shape[:2]
    half = c // 2
    x0, y0 = cx - half, cy - half
    patch = np.zeros((c, c, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + c), min(h, y0 + c)
    patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return patch


def main():
    cfg = json.loads((OUT / "seam_poly.json").read_text())
    roi = np.array(cfg["roi"], np.int32); plate = np.array(cfg["plate"], np.int32)
    mask = np.zeros((720, 1280), np.uint8); cv2.fillPoly(mask, [roi], 1)
    x0, y0, ww, hh = cv2.boundingRect(plate)
    tx0, ty0, tx1, ty1 = x0, y0, x0 + ww, y0 + hh
    # blocks whose CENTRE lies inside the plate polygon (restrict domain to plate)
    cells = []
    for yy in range(ty0, ty1 - BLK + 1, STRIDE):
        for xx in range(tx0, tx1 - BLK + 1, STRIDE):
            if cv2.pointPolygonTest(plate, (float(xx + BLK // 2), float(yy + BLK // 2)), False) >= 0:
                cells.append((xx, yy))
    C = round(CONTEXT * BLK)
    print(f"plate bbox=({tx0},{ty0},{tx1},{ty1}) in-plate cells/frame={len(cells)} ctx={C}px")

    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    patches, ys, pids, xys = [], [], [], []
    for i in range(12):
        p = f"pass_{i:02d}"
        st = read_images(ROOT / "rosbags" / sess[p], "/cam_watch/color/image_raw")
        uidx = [j for j in range(len(st.log_t))
                if p1bm.usable(p1bm.warp(cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR), p1bm.SEAM))]
        if len(uidx) > MAXF:
            uidx = [uidx[k] for k in np.linspace(0, len(uidx) - 1, MAXF).round().astype(int)]
        for j in uidx:
            bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
            for (xx, yy) in cells:
                ov = mask[yy:yy + BLK, xx:xx + BLK].mean()
                ctx = crop_context(bgr, xx + BLK // 2, yy + BLK // 2, C)
                patches.append(cv2.resize(ctx, (NET_IN, NET_IN)))
                ys.append(1 if ov >= THRESH else 0); pids.append(i); xys.append((xx, yy))
        print(f"  {p}: {len(uidx)} frames")
    patches = np.stack(patches).astype(np.uint8)
    ys = np.array(ys, np.int8); pids = np.array(pids, np.int8); xys = np.array(xys, np.int16)
    np.savez_compressed(OUT / "p7_samples.npz", patches=patches, y=ys, pid=pids, xy=xys,
                        meta=json.dumps({"BLK": BLK, "STRIDE": STRIDE, "THRESH": THRESH,
                                         "CONTEXT": CONTEXT, "NET_IN": NET_IN,
                                         "tile_box": [tx0, ty0, tx1, ty1], "ctx_px": C}))
    print(f"\n{len(ys)} samples, {int(ys.sum())} positive ({ys.mean()*100:.1f}%) "
          f"-> {OUT/'p7_samples.npz'}")


if __name__ == "__main__":
    main()
