"""ROI-membership block classifier: does a block belong to the seam ROI?

Goal (user): a classifier that says which parts of the plate are the ROI and
which are not, so ROI selection is learned from appearance instead of a fixed
hand quad. Labeling: tile the plate area into blocks; a block is POSITIVE if
>= THRESH (default 0.60) of its area lies inside the seam ROI polygon. THRESH and
block size are CLI-tunable.

Design choices:
  - Features are APPEARANCE ONLY (color + texture, v2.patch_features). No pixel
    position -> the classifier cannot cheat by memorising where the ROI sits; it
    must learn the seam's look.
  - Evaluation is LEAVE-ONE-PASS-OUT: train on 11 passes, test on the held-out
    pass. This asks the real question -- can it localise the ROI in an unseen
    pass / lighting (neutral 0-5 vs blue 6-11)?
  - Class imbalance (ROI is small) handled by class-balanced logistic regression
    (pure numpy, no sklearn).

Run:
  .venv/bin/python approaches/visual_grind_grading/scripts/p6_roi_block_classifier.py [--blk 20 --stride 10 --thresh 0.6]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

OUT = ROOT / "approaches/visual_grind_grading/outputs"
VIZ = OUT / "roi_clf"
VIZ.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("v2", Path(__file__).parent / "p0_confound_v2.py")
v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2)

SEAM = np.array([[600, 409], [623, 410], [621, 520], [584, 515]], np.int32)
PLATE_BOX = (440, 360, 690, 545)        # tile this region of the plate
COLOR_TOPIC = "/cam_watch/color/image_raw"


def roi_mask(h=720, w=1280):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [SEAM], 1)
    return m


def block_grid(blk, stride):
    x0, y0, x1, y1 = PLATE_BOX
    cells = []
    for yy in range(y0, y1 - blk + 1, stride):
        for xx in range(x0, x1 - blk + 1, stride):
            cells.append((xx, yy))
    return cells


def build(blk, stride, thresh):
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    end = json.loads((OUT / "p0_endframe_choices.json").read_text())
    mask = roi_mask()
    cells = block_grid(blk, stride)
    X, y, P, XY = [], [], [], []
    for i in range(12):
        p = f"pass_{i:02d}"
        st = read_images(ROOT / "rosbags" / sess[p], COLOR_TOPIC)
        fi = end[p]["frame"]
        bgr = cv2.cvtColor(st.images[fi], cv2.COLOR_RGB2BGR)
        for (xx, yy) in cells:
            blkimg = bgr[yy:yy + blk, xx:xx + blk]
            ov = float(mask[yy:yy + blk, xx:xx + blk].mean())   # block fraction inside ROI
            X.append(v2.patch_features(blkimg))
            y.append(1 if ov >= thresh else 0)
            P.append(i); XY.append((xx, yy))
    return np.array(X, float), np.array(y, int), np.array(P, int), XY, cells


def fit_logreg(X, y, l2=1.0, iters=400, lr=0.3):
    """Class-balanced logistic regression, numpy. X already standardized + bias col."""
    n, d = X.shape
    w = np.zeros(d)
    pos = y.sum(); neg = n - pos
    wpos = n / (2 * pos + 1e-9); wneg = n / (2 * neg + 1e-9)
    sw = np.where(y == 1, wpos, wneg)
    for _ in range(iters):
        z = X @ w
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (sw * (p - y)) / n + l2 * np.r_[0, w[1:]] / n
        w -= lr * g
    return w


def standardize(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    f = lambda A: np.c_[np.ones(len(A)), (A - mu) / sd]
    return f(Xtr), f(Xte)


def prf(y, yhat):
    tp = int(((yhat == 1) & (y == 1)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    prec = tp / (tp + fp + 1e-9); rec = tp / (tp + fn + 1e-9)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return prec, rec, f1, tp, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blk", type=int, default=20)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--thresh", type=float, default=0.60)
    a = ap.parse_args()

    X, y, P, XY, cells = build(a.blk, a.stride, a.thresh)
    print(f"blk={a.blk} stride={a.stride} thresh={a.thresh}: "
          f"{len(y)} blocks, {int(y.sum())} positive ({y.mean()*100:.1f}%)")

    # leave-one-pass-out: precision/recall/F1 + AUC-ish, pooled across held-out passes
    all_pred, all_prob, all_true, all_pass = [], [], [], []
    for q in range(12):
        tr, te = P != q, P == q
        if y[tr].sum() == 0:
            continue
        Xtr, Xte = standardize(X[tr], X[te])
        w = fit_logreg(Xtr, y[tr])
        prob = 1 / (1 + np.exp(-(Xte @ w)))
        all_prob += prob.tolist(); all_true += y[te].tolist()
        all_pred += (prob >= 0.5).astype(int).tolist(); all_pass += [q] * te.sum()
    all_true = np.array(all_true); all_pred = np.array(all_pred)
    all_prob = np.array(all_prob); all_pass = np.array(all_pass)
    prec, rec, f1, tp, fp, fn = prf(all_true, all_pred)
    acc = float((all_pred == all_true).mean())
    print(f"LOPO  acc={acc:.3f}  precision={prec:.3f}  recall={rec:.3f}  F1={f1:.3f} "
          f"(tp={tp} fp={fp} fn={fn})")
    # neutral (0-5) vs blue (6-11) held-out performance
    for lab, gset in (("neutral 0-5", set(range(6))), ("blue 6-11", set(range(6, 12)))):
        m = np.isin(all_pass, list(gset))
        if m.sum():
            pr, rc, ff, *_ = prf(all_true[m], all_pred[m])
            print(f"  held-out {lab:11s}: precision={pr:.3f} recall={rc:.3f} F1={ff:.3f}")

    # visualize: train on ALL, draw ROI-prob heatmap + GT/pred blocks on sample frames
    Xs, _ = standardize(X, X[:1]); w_all = fit_logreg(Xs, y)
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    end = json.loads((OUT / "p0_endframe_choices.json").read_text())
    mask = roi_mask(); mu, sd = X.mean(0), X.std(0) + 1e-9
    for i in (0, 2, 8, 11):
        p = f"pass_{i:02d}"
        st = read_images(ROOT / "rosbags" / sess[p], COLOR_TOPIC)
        bgr = cv2.cvtColor(st.images[end[p]["frame"]], cv2.COLOR_RGB2BGR)
        heat = bgr.copy()
        for (xx, yy) in cells:
            feat = (np.array(v2.patch_features(bgr[yy:yy + a.blk, xx:xx + a.blk])) - mu) / sd
            prob = 1 / (1 + np.exp(-(np.r_[1, feat] @ w_all)))
            ov = mask[yy:yy + a.blk, xx:xx + a.blk].mean()
            cx, cy = xx + a.blk // 2, yy + a.blk // 2
            if prob >= 0.5:
                cv2.rectangle(heat, (xx, yy), (xx + a.blk, yy + a.blk),
                              (0, int(255 * prob), int(255 * (1 - prob))), 1)
            if ov >= a.thresh:                       # GT positive = white dot
                cv2.circle(heat, (cx, cy), 2, (255, 255, 255), -1)
        cv2.polylines(heat, [SEAM], True, (0, 0, 255), 2)
        x0, y0, x1, y1 = PLATE_BOX
        cv2.rectangle(heat, (x0, y0), (x1, y1), (255, 0, 0), 1)
        cv2.imwrite(str(VIZ / f"{p}_roi_pred.png"), heat[y0 - 20:y1 + 20, x0 - 20:x1 + 20])
    (OUT / "p6_roi_clf_results.json").write_text(json.dumps(
        {"blk": a.blk, "stride": a.stride, "thresh": a.thresh, "n_blocks": len(y),
         "n_pos": int(y.sum()), "lopo": {"acc": acc, "precision": prec, "recall": rec, "f1": f1}},
        indent=2))
    print("wrote", VIZ, "and", OUT / "p6_roi_clf_results.json")


if __name__ == "__main__":
    main()
