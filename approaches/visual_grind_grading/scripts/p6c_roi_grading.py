"""Suggestion 3: wire the ROI detector into grading block-selection.

Instead of the fixed hand quad, the trained ROI classifier picks which blocks are
seam (per frame, in image space) — robust to re-fixturing. We then run the SAME
within-regime grading test (frame as the independent unit, leave-one-pass-out
Spearman of mean-feature vs pass) on:
  - auto_roi  : detector-selected blocks (prob >= 0.5)
  - hand_seam : blocks whose centre is inside the user's SEAM quad (fixed)
  - table     : same-shape inert table region (confound baseline)
Multiple usable (seam-visible) frames per pass, same usable() gate as
p1_blocks_multiframe.

No pass-label leakage: the detector selects by seam APPEARANCE (pass-agnostic);
the rank model is trained leave-one-pass-out separately.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"


def _imp(name, file):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


v2 = _imp("v2", "p0_confound_v2.py")
p6 = _imp("p6", "p6_roi_block_classifier.py")
p6b = _imp("p6b", "p6b_tune.py")
p1bm = _imp("p1bm", "p1_blocks_multiframe.py")

BLK, STRIDE, THRESH = 20, 10, 0.60
MAXF = 20


def train_detector():
    frames = p6b.load_end_frames()
    X, y, P = p6b.build(frames, BLK, STRIDE, THRESH)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = p6.fit_logreg(Xs, y)
    return w, mu, sd


def block_prob(blkimg, w, mu, sd):
    f = (np.array(v2.patch_features(blkimg)) - mu) / sd
    return 1 / (1 + np.exp(-np.clip(np.r_[1, f] @ w, -30, 30)))


def in_quad(cx, cy, quad):
    return cv2.pointPolygonTest(quad.astype(np.int32), (float(cx), float(cy)), False) >= 0


def collect(w, mu, sd):
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    cells = p6.block_grid(BLK, STRIDE)
    table_cells = [(xx + 230, yy) for (xx, yy) in cells]   # same grid shifted onto bare table
    seam_q = p6.SEAM.astype(np.float32)
    rows = []          # (region, pass, frame_uid, feat)
    nsel = defaultdict(list)
    for i in range(12):
        p = f"pass_{i:02d}"
        st = read_images(ROOT / "rosbags" / sess[p], "/cam_watch/color/image_raw")
        uidx = [j for j in range(len(st.log_t))
                if p1bm.usable(p1bm.warp(cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR), p1bm.SEAM))]
        if len(uidx) > MAXF:
            uidx = [uidx[k] for k in np.linspace(0, len(uidx) - 1, MAXF).round().astype(int)]
        for j in uidx:
            bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
            uid = f"{i}_{j}"
            auto, hand, tab = [], [], []
            for (xx, yy) in cells:
                blk = bgr[yy:yy + BLK, xx:xx + BLK]
                feat = v2.patch_features(blk)
                cx, cy = xx + BLK // 2, yy + BLK // 2
                if block_prob(blk, w, mu, sd) >= 0.5:
                    auto.append(feat)
                if in_quad(cx, cy, seam_q):
                    hand.append(feat)
            for (xx, yy) in table_cells:                       # fixed inert-table baseline
                tab.append(v2.patch_features(bgr[yy:yy + BLK, xx:xx + BLK]))
            nsel[i].append(len(auto))
            if auto:
                rows.append(("auto_roi", i, uid, np.mean(auto, 0)))
            if hand:
                rows.append(("hand_seam", i, uid, np.mean(hand, 0)))
            if tab:
                rows.append(("table", i, uid, np.mean(tab, 0)))
    avg_sel = {f"pass_{i:02d}": round(float(np.mean(nsel[i])), 1) for i in range(12)}
    return rows, avg_sel


def lopo(rows, region, gset, idx):
    acc, passof = defaultdict(list), {}
    for rn, pi, uid, f in rows:
        if rn == region and pi in gset:
            acc[uid].append(f); passof[uid] = pi
    uids = list(acc)
    if len(set(passof[u] for u in uids)) < 3:
        return np.nan, len(uids)
    X = np.array([np.mean(acc[u], 0) for u in uids])[:, idx]
    passes = np.array([passof[u] for u in uids])
    preds = np.full(len(uids), np.nan)
    for q in np.unique(passes):
        tr, te = passes != q, passes == q
        m, s = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - m) / s, (X[te] - m) / s
        A = Xtr.T @ Xtr + 10.0 * np.eye(Xtr.shape[1])
        wgt = np.linalg.solve(A, Xtr.T @ (passes[tr] - passes[tr].mean()))
        preds[te] = Xte @ wgt + passes[tr].mean()
    return spearmanr(preds, passes).statistic, len(uids)


def main():
    w, mu, sd = train_detector()
    rows, avg_sel = collect(w, mu, sd)
    print("avg detector-selected blocks/frame per pass:", avg_sel)
    groups = {"all(0-11)": set(range(12)), "early(0-5)": set(range(6)), "late(6-11)": set(range(6, 12))}
    sets = {"color": v2.COLOR_IDX, "texture": v2.TEX_IDX}
    print(f"\n{'region':10s} {'group':11s} {'set':8s} {'rho(frame)':>11s} {'n':>5s}")
    res = {"avg_selected_blocks": avg_sel, "rho": {}}
    for region in ("auto_roi", "hand_seam", "table"):
        for gname, gset in groups.items():
            for sname, idx in sets.items():
                rho, n = lopo(rows, region, gset, idx)
                res["rho"][f"{region}/{gname}/{sname}"] = None if np.isnan(rho) else round(float(rho), 3)
                print(f"{region:10s} {gname:11s} {sname:8s} {rho:>+11.3f} {n:>5d}")
        print()
    (OUT / "p6c_roi_grading_results.json").write_text(json.dumps(res, indent=2))
    print("wrote", OUT / "p6c_roi_grading_results.json")


if __name__ == "__main__":
    main()
