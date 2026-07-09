"""Permutation significance for the clean-frame (frames_endsel) early-pass seam signal.

Headline metrics from p14, early(0-5), texture: seam patch-level LOPO Spearman and
roi-minus-plate frame-level Spearman. Permute the 6 pass labels (exact, 720 perms)
and recompute, to get an honest p-value at n=6 sessions.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from itertools import permutations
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
THR = 0.65


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


p7 = _imp("p7", "p7_cnn_train.py"); bs = _imp("p7bs", "p7_build_samples.py")
v2 = _imp("v2", "p0_confound_v2.py")
TEX = v2.TEX_IDX

meta = json.loads(str(np.load(OUT / "p7_samples.npz", allow_pickle=True)["meta"]))
B, C, NET = meta["BLK"], meta["ctx_px"], meta["NET_IN"]
plate = np.array(json.loads((OUT / "seam_poly.json").read_text())["plate"], np.int32)
bx0, by0, bw, bh = cv2.boundingRect(plate)
cells = [(x, y) for y in range(by0, by0 + bh - B + 1, B) for x in range(bx0, bx0 + bw - B + 1, B)
         if cv2.pointPolygonTest(plate, (float(x + B / 2), float(y + B / 2)), False) >= 0]
net = p7.TinyNet().to(DEV); net.load_state_dict(torch.load(OUT / "roi_cnn/roi_cnn.pt", map_location=DEV)); net.eval()

seam_patch_P, seam_patch_X, rmp_frame = [], [], {}
for i in range(6):                       # early passes only
    f = next(SEL.glob(f"pass_{i:02d}_f*.jpg")); bgr = cv2.imread(str(f))
    ctx = np.stack([cv2.resize(bs.crop_context(bgr, int(x + B / 2), int(y + B / 2), C), (NET, NET)) for (x, y) in cells])
    prob = p7.predict(net, (ctx.astype(np.float32) / 255).transpose(0, 3, 1, 2).copy())
    rf, pf = [], []
    for k, (x, y) in enumerate(cells):
        hf = np.array(v2.patch_features(bgr[y:y + B, x:x + B]))[TEX]
        if prob[k] >= THR:
            seam_patch_P.append(i); seam_patch_X.append(hf); rf.append(hf)
        else:
            pf.append(hf)
    rmp_frame[i] = np.mean(rf, 0) - np.mean(pf, 0)
seam_patch_P = np.array(seam_patch_P); seam_patch_X = np.array(seam_patch_X)
RMP = np.array([rmp_frame[i] for i in range(6)])


def lopo_patch(X, P, labelmap):
    P2 = np.array([labelmap[p] for p in P]); pr = np.full(len(P2), np.nan)
    for q in np.unique(P2):
        tr, te = P2 != q, P2 == q
        m, s = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = (X[tr] - m) / s; Bt = (X[te] - m) / s
        w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (P2[tr] - P2[tr].mean()))
        pr[te] = Bt @ w + P2[tr].mean()
    return spearmanr(pr, P2).statistic


def lopo_frame(X, labelmap):
    P2 = np.array([labelmap[i] for i in range(6)]); pr = np.full(6, np.nan)
    for q in np.unique(P2):
        tr, te = P2 != q, P2 == q
        m, s = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = (X[tr] - m) / s; Bt = (X[te] - m) / s
        w = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ (P2[tr] - P2[tr].mean()))
        pr[te] = Bt @ w + P2[tr].mean()
    return spearmanr(pr, P2).statistic


ident = {i: i for i in range(6)}
obs_patch = lopo_patch(seam_patch_X, seam_patch_P, ident)
obs_rmp = lopo_frame(RMP, ident)
perms = list(permutations(range(6)))
null_patch, null_rmp = [], []
for pm in perms:
    lm = {i: pm[i] for i in range(6)}
    null_patch.append(lopo_patch(seam_patch_X, seam_patch_P, lm))
    null_rmp.append(lopo_frame(RMP, lm))
null_patch = np.array(null_patch); null_rmp = np.array(null_rmp)
p_patch = float((null_patch >= obs_patch).mean())
p_rmp = float((null_rmp >= obs_rmp).mean())
res = {"seam_patch_texture_early": {"rho": round(float(obs_patch), 3), "perm_p_onesided": round(p_patch, 3)},
       "roiMinusPlate_frame_texture_early": {"rho": round(float(obs_rmp), 3), "perm_p_onesided": round(p_rmp, 3)},
       "n_passes": 6, "n_perms": len(perms)}
print(json.dumps(res, indent=2))
(OUT / "p14b_perm_results.json").write_text(json.dumps(res, indent=2))
