"""Re-grade with WIDE patches that span (nearly) the full ROI width.

User insight: a 12px sliver can't encode the seam's full cross-section (ground-band
width, bead-flush profile) that carries the grinding signal. So sample patches as
wide as the ROI (sweep widths), each a horizontal band across the seam, tiled along
the seam length. Grade seam vs a same-size plate-not-ROI band, hand-features + CNN,
within regime. Clean frames_endsel only (one per pass).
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
HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


v2 = _imp("v2", "p0_confound_v2.py"); p11 = _imp("p11", "p11_grade_early.py")

roi = np.array(json.loads((OUT / "seam_poly.json").read_text())["roi"], np.int32)
rx0, ry0, rw, rh = cv2.boundingRect(roi)
SEAM_CX = rx0 + rw // 2                 # ~606
ROI_W = rw                              # ~40
Y0, Y1 = ry0, ry0 + rh                  # seam length range
H, YSTRIDE = 24, 14                     # band height + tiling stride along seam
PLATE_DX = 110                          # plate-not-ROI band offset (onto bare plate)
WIDTHS = [12, ROI_W, 60, 80]
NETIN = (24, 64)                        # (h, w) for CNN batching


def bands(bgr, cx, W):
    out = []
    x0 = max(0, cx - W // 2); x1 = min(bgr.shape[1], cx + W // 2)
    for y in range(Y0, Y1 - H + 1, YSTRIDE):
        out.append(bgr[y:y + H, x0:x1])
    return out


def lopo_patch(P, X, gset):
    m = np.isin(P, list(gset)); P, X = P[m], X[m]
    if len(np.unique(P)) < 3: return np.nan
    pr = np.full(len(P), np.nan)
    for q in np.unique(P):
        tr, te = P != q, P == q
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = (X[tr] - mu) / sd; Bt = (X[te] - mu) / sd
        w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (P[tr] - P[tr].mean()))
        pr[te] = Bt @ w + P[tr].mean()
    return round(float(spearmanr(pr, P).statistic), 3)


def lopo_cnn(P, X, gset):
    m = np.isin(P, list(gset)); P = P[m]; X = X[m]
    if len(np.unique(P)) < 3: return np.nan
    fp = defaultdict(list)
    for q in np.unique(P):
        tr, te = P != q, P == q
        net = p11.Reg().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        Xt = torch.from_numpy(X[tr]).to(DEV); yt = torch.from_numpy(P[tr].astype(np.float32)).to(DEV)
        for _ in range(25):
            perm = torch.randperm(len(yt), device=DEV); net.train()
            for k in range(0, len(yt), 128):
                idx = perm[k:k + 128]; xb = p11.illum_norm(Xt[idx])
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    loss = ((net(xb) - yt[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            prq = net(p11.illum_norm(torch.from_numpy(X[te]).to(DEV))).float().cpu().numpy()
        for pp, pa in zip(prq, P[te]): fp[pa].append(pp)
    ks = sorted(fp); return round(float(spearmanr([np.mean(fp[k]) for k in ks], ks).statistic), 3)


frames = {}
for i in range(12):
    f = next(SEL.glob(f"pass_{i:02d}_f*.jpg")); frames[i] = cv2.imread(str(f))

groups = {"all": set(range(12)), "early(0-5)": set(range(6)), "late(6-11)": set(range(6, 12))}
res = {}
print(f"seam_cx={SEAM_CX} roi_w={ROI_W} band_h={H}")
for W in WIDTHS:
    rows = {"seam": ([], [], []), "plate": ([], [], [])}  # P, hand, cnnimg
    for i in range(12):
        bgr = frames[i]
        for region, cx in (("seam", SEAM_CX), ("plate", SEAM_CX + PLATE_DX)):
            for b in bands(bgr, cx, W):
                rows[region][0].append(i)
                rows[region][1].append(v2.patch_features(b))
                rows[region][2].append(cv2.resize(b, (NETIN[1], NETIN[0])))
    res[W] = {}
    print(f"\n--- patch width {W}px ({'ROI' if W == ROI_W else ''}) ---")
    print(f"{'region':6s} {'group':11s} {'hand_tex':>9s} {'cnn':>7s}")
    for region in ("seam", "plate"):
        P = np.array(rows[region][0]); Htex = np.array(rows[region][1])[:, v2.TEX_IDX]
        Ximg = (np.stack(rows[region][2]).astype(np.float32) / 255).transpose(0, 3, 1, 2)
        for g, gs in groups.items():
            h = lopo_patch(P, Htex, gs); c = lopo_cnn(P, Ximg, gs)
            res[W][f"{region}/{g}"] = {"hand_tex": None if np.isnan(h) else h,
                                       "cnn": None if np.isnan(c) else c}
            print(f"{region:6s} {g:11s} {str(h):>9s} {str(c):>7s}")
(OUT / "p16_wide_results.json").write_text(json.dumps(res, indent=2))
print("\nwrote", OUT / "p16_wide_results.json")
