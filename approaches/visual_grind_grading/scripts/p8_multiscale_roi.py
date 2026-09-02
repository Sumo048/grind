"""Finer-grained ROI selection at multiple sub-block scales.

The detector classifies the native x*x block (x=BLK=20) using its 1.2x context
window (the input it was trained on). Here we keep that decision window but paint
the ROI at a FINER resolution: divide the plate into (f*x)*(f*x) sub-blocks; a
sub-block is ROI if the x-window centred on it fires (prob >= THR). Sweep
f in {0.9,0.8,0.6,0.5}.

Uses the deployed detector outputs/roi_cnn/roi_cnn.pt (trained on all passes in
p7). Metrics vs the ROI annotation are illustrative of segmentation granularity;
cross-pass generalization was established LOPO in p7.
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
VIZ = OUT / "roi_multiscale"; VIZ.mkdir(exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


p7 = _imp("p7", "p7_cnn_train.py")
bs = _imp("p7bs", "p7_build_samples.py")

THR = 0.65
FRACS = [0.9, 0.8, 0.6, 0.5]


def load_model():
    net = p7.TinyNet().to(DEV)
    net.load_state_dict(torch.load(OUT / "roi_cnn/roi_cnn.pt", map_location=DEV))
    net.eval()
    return net


def prf(y, yhat):
    tp = int(((yhat == 1) & (y == 1)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    p = tp / (tp + fp + 1e-9); r = tp / (tp + fn + 1e-9)
    return p, r, 2 * p * r / (p + r + 1e-9)


# Decision geometry this sweep was run at (pre-fix native scale). Used when the
# p7 sample cache is absent -- do NOT fall back to p7_cnn_results.json meta, which
# records the post-fix 12px operating block (a different config, see p7 report).
NATIVE_META = {"BLK": 20, "ctx_px": 24, "NET_IN": 32, "THRESH": 0.60}


def load_meta():
    npz = OUT / "p7_samples.npz"
    if npz.exists():
        return json.loads(str(np.load(npz, allow_pickle=True)["meta"]))
    return NATIVE_META


def main():
    meta = load_meta()
    X, CTX, NET = meta["BLK"], meta["ctx_px"], meta["NET_IN"]
    cfg = json.loads((OUT / "seam_poly.json").read_text())
    roi = np.array(cfg["roi"], np.int32); plate = np.array(cfg["plate"], np.int32)
    roimask = np.zeros((720, 1280), np.uint8); cv2.fillPoly(roimask, [roi], 1)
    bx0, by0, bw, bh = cv2.boundingRect(plate)
    net = load_model()

    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    end = json.loads((OUT / "p0_endframe_choices.json").read_text())
    frames = {}
    for i in range(12):
        p = f"pass_{i:02d}"
        st = read_images(ROOT / "rosbags" / sess[p], "/cam_watch/color/image_raw")
        frames[i] = cv2.cvtColor(st.images[end[p]["frame"]], cv2.COLOR_RGB2BGR)

    results = {}
    panels = {}    # (f) -> {pass: overlay}
    print(f"{'f':>4} {'subblk':>6} {'n_blk':>6} {'n_sel':>6} {'P':>6} {'R':>6} {'F1':>6}")
    for f in FRACS:
        b = max(2, round(f * X))
        ys, yh = [], []
        panels[f] = {}
        for i in range(12):
            bgr = frames[i]
            cells = [(xx, yy) for yy in range(by0, by0 + bh - b + 1, b)
                     for xx in range(bx0, bx0 + bw - b + 1, b)
                     if cv2.pointPolygonTest(plate, (float(xx + b / 2), float(yy + b / 2)), False) >= 0]
            batch = np.stack([cv2.resize(bs.crop_context(bgr, int(xx + b / 2), int(yy + b / 2), CTX),
                                         (NET, NET)) for (xx, yy) in cells])
            prob = p7.predict(net, (batch.astype(np.float32) / 255).transpose(0, 3, 1, 2).copy())
            ov = VIZ  # placeholder
            heat = bgr.copy()
            for (xx, yy), pb in zip(cells, prob):
                gt = 1 if roimask[yy:yy + b, xx:xx + b].mean() >= meta["THRESH"] else 0
                sel = 1 if pb >= THR else 0
                ys.append(gt); yh.append(sel)
                if sel:
                    sub = heat[yy:yy + b, xx:xx + b]
                    sub[:] = (0.45 * sub + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
            cv2.polylines(heat, [roi], True, (0, 0, 255), 1)
            cv2.polylines(heat, [plate], True, (255, 0, 0), 1)
            if i in (0, 11):
                panels[f][i] = heat[by0 - 12:by0 + bh + 12, bx0 - 12:bx0 + bw + 12]
        ys, yh = np.array(ys), np.array(yh)
        P, R, F1 = prf(ys, yh)
        results[f] = {"subblk_px": b, "n_blocks": int(len(ys)), "n_selected": int(yh.sum()),
                      "precision": round(P, 3), "recall": round(R, 3), "f1": round(F1, 3)}
        print(f"{f:>4} {b:>6} {len(ys):>6} {int(yh.sum()):>6} {P:>6.3f} {R:>6.3f} {F1:>6.3f}")

    # comparison sheet: rows = f, cols = pass_00 (neutral), pass_11 (blue)
    H = max(panels[FRACS[0]][0].shape[0], 150)
    rows = []
    for f in FRACS:
        tiles = []
        for i in (0, 11):
            t = panels[f][i].copy()
            t = cv2.resize(t, (int(t.shape[1] * H / t.shape[0]), H))
            cv2.putText(t, f"f={f} ({results[f]['subblk_px']}px) p{i:02d}", (4, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(t, f"f={f} ({results[f]['subblk_px']}px) p{i:02d}", (4, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            tiles.append(t)
        rows.append(np.hstack(tiles))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
    cv2.imwrite(str(VIZ / "p8_multiscale_compare.png"), np.vstack(rows))
    (OUT / "p8_multiscale_results.json").write_text(json.dumps(
        {"x": X, "ctx_px": CTX, "thr": THR, "fracs": results}, indent=2))
    print("wrote", VIZ / "p8_multiscale_compare.png", "and", OUT / "p8_multiscale_results.json")


if __name__ == "__main__":
    main()
