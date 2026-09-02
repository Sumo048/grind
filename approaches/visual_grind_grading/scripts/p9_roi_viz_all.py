"""Visualize the matched ROI detector across all 12 passes.

Per pass end frame: tile the plate into 12px operating blocks, classify each from
its 24px context window, paint green by probability (continuous heatmap) and
outline blocks above thr. Red = ROI polygon, blue = plate. Plate-cropped.
Builds a 4x3 sheet + per-pass PNGs.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"
VIZ = OUT / "roi_cnn"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
THR = 0.65          # outline blocks above this; green fill is continuous prob


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


p7 = _imp("p7", "p7_cnn_train.py")
bs = _imp("p7bs", "p7_build_samples.py")


def load_meta():
    """Block / context geometry. Prefers the p7 sample cache; falls back to the
    metrics JSON, which records the same fields (the cache is not hosted)."""
    npz = OUT / "p7_samples.npz"
    if npz.exists():
        return json.loads(str(np.load(npz, allow_pickle=True)["meta"]))
    return json.loads((OUT / "p7_cnn_results.json").read_text())["meta"]


def main():
    meta = load_meta()
    B, C, NET = meta["BLK"], meta["ctx_px"], meta["NET_IN"]
    cfg = json.loads((OUT / "seam_poly.json").read_text())
    roi = np.array(cfg["roi"], np.int32); plate = np.array(cfg["plate"], np.int32)
    bx0, by0, bw, bh = cv2.boundingRect(plate)
    net = p7.TinyNet().to(DEV)
    net.load_state_dict(torch.load(VIZ / "roi_cnn.pt", map_location=DEV)); net.eval()

    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    end = json.loads((OUT / "p0_endframe_choices.json").read_text())
    cells = [(xx, yy) for yy in range(by0, by0 + bh - B + 1, B)
             for xx in range(bx0, bx0 + bw - B + 1, B)
             if cv2.pointPolygonTest(plate, (float(xx + B / 2), float(yy + B / 2)), False) >= 0]

    tiles = []
    for i in range(12):
        p = f"pass_{i:02d}"
        st = read_images(ROOT / "rosbags" / sess[p], "/cam_watch/color/image_raw")
        bgr = cv2.cvtColor(st.images[end[p]["frame"]], cv2.COLOR_RGB2BGR)
        batch = np.stack([cv2.resize(bs.crop_context(bgr, int(xx + B / 2), int(yy + B / 2), C),
                                     (NET, NET)) for (xx, yy) in cells])
        prob = p7.predict(net, (batch.astype(np.float32) / 255).transpose(0, 3, 1, 2).copy())
        heat = bgr.copy()
        for (xx, yy), pb in zip(cells, prob):
            sub = heat[yy:yy + B, xx:xx + B]
            sub[:] = (sub * (1 - 0.7 * pb) + np.array([0, 255, 0]) * 0.7 * pb).astype(np.uint8)
            if pb >= THR:
                cv2.rectangle(heat, (xx, yy), (xx + B, yy + B), (0, 255, 0), 1)
        cv2.polylines(heat, [roi], True, (0, 0, 255), 2)
        cv2.polylines(heat, [plate], True, (255, 0, 0), 1)
        crop = heat[by0 - 14:by0 + bh + 14, bx0 - 14:bx0 + bw + 14]
        cv2.imwrite(str(VIZ / f"all_{p}.png"), crop)
        crop = cv2.resize(crop, (300, int(crop.shape[0] * 300 / crop.shape[1])))
        cv2.putText(crop, p, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(crop, p, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        tiles.append(crop)
        print(f"{p}: {int((prob >= THR).sum())}/{len(cells)} blocks >= {THR}")

    h = max(t.shape[0] for t in tiles); w = tiles[0].shape[1]
    tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
    grid = np.zeros((3 * h, 4 * w, 3), np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, 4)
        grid[r * h:r * h + t.shape[0], c * w:c * w + w] = t
    cv2.imwrite(str(OUT / "p9_roi_all_passes.png"), grid)
    print("wrote", OUT / "p9_roi_all_passes.png")


if __name__ == "__main__":
    main()
