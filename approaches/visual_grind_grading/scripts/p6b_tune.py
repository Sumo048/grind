"""Suggestion 1: tune ROI-classifier precision via block-size / stride / threshold.

Smaller blocks + higher threshold tighten the ROI boundary. Loads the 12 end
frames once (disk cache), then sweeps configs with the same appearance-only,
class-balanced logreg + leave-one-pass-out eval as p6.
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
spec = importlib.util.spec_from_file_location("v2", HERE / "p0_confound_v2.py")
v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2)
spec6 = importlib.util.spec_from_file_location("p6", HERE / "p6_roi_block_classifier.py")
p6 = importlib.util.module_from_spec(spec6); spec6.loader.exec_module(p6)

CACHE = OUT / "endframes_cache.npy"


def load_end_frames():
    if CACHE.exists():
        return np.load(CACHE)
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    end = json.loads((OUT / "p0_endframe_choices.json").read_text())
    frames = []
    for i in range(12):
        p = f"pass_{i:02d}"
        st = read_images(ROOT / "rosbags" / sess[p], "/cam_watch/color/image_raw")
        frames.append(cv2.cvtColor(st.images[end[p]["frame"]], cv2.COLOR_RGB2BGR))
    arr = np.stack(frames)
    np.save(CACHE, arr)
    return arr


def build(frames, blk, stride, thresh):
    mask = p6.roi_mask()
    cells = p6.block_grid(blk, stride)
    X, y, P = [], [], []
    for i in range(12):
        bgr = frames[i]
        for (xx, yy) in cells:
            X.append(v2.patch_features(bgr[yy:yy + blk, xx:xx + blk]))
            y.append(1 if mask[yy:yy + blk, xx:xx + blk].mean() >= thresh else 0)
            P.append(i)
    return np.array(X, float), np.array(y, int), np.array(P, int)


def lopo(X, y, P):
    pred, true = [], []
    for q in range(12):
        tr, te = P != q, P == q
        if y[tr].sum() == 0:
            continue
        Xtr, Xte = p6.standardize(X[tr], X[te])
        w = p6.fit_logreg(Xtr, y[tr])
        prob = 1 / (1 + np.exp(-(Xte @ w)))
        pred += (prob >= 0.5).astype(int).tolist(); true += y[te].tolist()
    true, pred = np.array(true), np.array(pred)
    prec, rec, f1, *_ = p6.prf(true, pred)
    return float((pred == true).mean()), prec, rec, f1


def main():
    frames = load_end_frames()
    grid = [(blk, max(blk // 2, 4), th)
            for blk in (12, 16, 20, 24) for th in (0.6, 0.7, 0.8)]
    print(f"{'blk':>4} {'stride':>6} {'thr':>4} {'npos':>5} {'%pos':>5} "
          f"{'acc':>6} {'prec':>6} {'rec':>6} {'F1':>6}")
    res = []
    for blk, stride, th in grid:
        X, y, P = build(frames, blk, stride, th)
        if y.sum() < 12:
            print(f"{blk:>4} {stride:>6} {th:>4} {int(y.sum()):>5}  (too few positives, skip)")
            continue
        acc, prec, rec, f1 = lopo(X, y, P)
        res.append({"blk": blk, "stride": stride, "thresh": th, "n_pos": int(y.sum()),
                    "pct_pos": round(float(y.mean()), 3), "acc": round(acc, 3),
                    "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)})
        print(f"{blk:>4} {stride:>6} {th:>4} {int(y.sum()):>5} {y.mean()*100:>4.1f}% "
              f"{acc:>6.3f} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f}")
    best = max(res, key=lambda r: r["f1"])
    print(f"\nbest F1: blk={best['blk']} stride={best['stride']} thresh={best['thresh']} "
          f"-> P={best['precision']} R={best['recall']} F1={best['f1']}")
    (OUT / "p6b_tune_results.json").write_text(json.dumps({"grid": res, "best_f1": best}, indent=2))
    print("wrote", OUT / "p6b_tune_results.json")


if __name__ == "__main__":
    main()
