"""Grade the detector-selected ROI: does seam appearance order by pass?

Pipeline: the matched CNN detector (p7) selects ROI (seam) blocks per frame inside
the plate; plate-not-ROI blocks are the inert baseline (same plate, same lighting).
Frame is the independent unit (blocks in a frame share lighting). Within-regime
leave-one-pass-out Spearman of mean-feature vs pass index is the headline (controls
the pass-6 lighting/equipment step). Compare:
  - roi_abs        : seam mean feature (absolute)
  - plate_not_roi  : baseline mean feature (absolute)
  - roi_minus_plate: seam mean - plate mean per frame (cancels shared per-frame
                     lighting/exposure -> the cleanest grinding test)
color vs texture features; groups all / early(0-5,neutral) / late(6-11,blue).

Caveat unfixable here: 1 session per pass -> pass index confounded with session
nuisance. Within-regime + roi_minus_plate remove the big confounds we can remove.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
THR = 0.65
MAXF = 60


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


p7 = _imp("p7", "p7_cnn_train.py")
bs = _imp("p7bs", "p7_build_samples.py")
v2 = _imp("v2", "p0_confound_v2.py")
p1bm = _imp("p1bm", "p1_blocks_multiframe.py")


def collect(net, cells, B, C, NET):
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    rows = []   # (region, pass, uid, feat)
    for i in range(12):
        p = f"pass_{i:02d}"
        st = read_images(ROOT / "rosbags" / sess[p], "/cam_watch/color/image_raw")
        uidx = [j for j in range(len(st.log_t))
                if p1bm.usable(p1bm.warp(cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR), p1bm.SEAM))]
        if len(uidx) > MAXF:
            uidx = [uidx[k] for k in np.linspace(0, len(uidx) - 1, MAXF).round().astype(int)]
        for j in uidx:
            bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
            ctx = np.stack([cv2.resize(bs.crop_context(bgr, int(x + B / 2), int(y + B / 2), C),
                                       (NET, NET)) for (x, y) in cells])
            prob = p7.predict(net, (ctx.astype(np.float32) / 255).transpose(0, 3, 1, 2).copy())
            feats = np.array([v2.patch_features(bgr[y:y + B, x:x + B]) for (x, y) in cells])
            roi = feats[prob >= THR]; plate = feats[prob < THR]
            if len(roi) and len(plate):
                uid = f"{i}_{j}"
                rows.append(("roi_abs", i, uid, roi.mean(0)))
                rows.append(("plate_not_roi", i, uid, plate.mean(0)))
                rows.append(("roi_minus_plate", i, uid, roi.mean(0) - plate.mean(0)))
    return rows


def lopo(rows, region, gset, idx):
    acc, pof = defaultdict(list), {}
    for rn, pi, uid, f in rows:
        if rn == region and pi in gset:
            acc[uid].append(f); pof[uid] = pi
    uids = list(acc)
    if len(set(pof[u] for u in uids)) < 3:
        return np.nan, len(uids)
    X = np.array([acc[u][0] for u in uids])[:, idx]; passes = np.array([pof[u] for u in uids])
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
    meta = json.loads(str(np.load(OUT / "p7_samples.npz", allow_pickle=True)["meta"]))
    B, C, NET = meta["BLK"], meta["ctx_px"], meta["NET_IN"]
    plate = np.array(json.loads((OUT / "seam_poly.json").read_text())["plate"], np.int32)
    bx0, by0, bw, bh = cv2.boundingRect(plate)
    cells = [(x, y) for y in range(by0, by0 + bh - B + 1, B) for x in range(bx0, bx0 + bw - B + 1, B)
             if cv2.pointPolygonTest(plate, (float(x + B / 2), float(y + B / 2)), False) >= 0]
    net = p7.TinyNet().to(DEV)
    net.load_state_dict(torch.load(OUT / "roi_cnn/roi_cnn.pt", map_location=DEV)); net.eval()

    rows = collect(net, cells, B, C, NET)
    groups = {"all(0-11)": set(range(12)), "early(0-5)": set(range(6)), "late(6-11)": set(range(6, 12))}
    sets = {"color": v2.COLOR_IDX, "texture": v2.TEX_IDX}
    print(f"{'region':16s} {'group':11s} {'set':8s} {'rho(frame)':>11s} {'n':>4s}")
    res = {"thr": THR, "rho": {}}
    for region in ("roi_abs", "plate_not_roi", "roi_minus_plate"):
        for gname, gset in groups.items():
            for sname, idx in sets.items():
                rho, n = lopo(rows, region, gset, idx)
                res["rho"][f"{region}/{gname}/{sname}"] = None if np.isnan(rho) else round(float(rho), 3)
                print(f"{region:16s} {gname:11s} {sname:8s} {rho:>+11.3f} {n:>4d}")
        print()
    (OUT / "p10_grade_results.json").write_text(json.dumps(res, indent=2))
    print("wrote", OUT / "p10_grade_results.json")


if __name__ == "__main__":
    main()
