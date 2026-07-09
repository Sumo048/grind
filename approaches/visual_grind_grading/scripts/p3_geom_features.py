"""Phase 3 feature squeeze: seam geometry + specular features (illumination-robust).

Physical motivation: the seam is a weld bead being ground progressively flatter.
"More ground" should show as (a) a flatter cross-seam intensity profile (bead
shading reduces), (b) shinier ground steel -> stronger/sharper specular highlights,
(c) directional grinding marks -> anisotropic texture. All computed on per-block
z-scored grayscale so they do not read absolute brightness/colour (the lighting
confound). Re-run within-regime LOPO vs same-shape table; permutation-test the
decisive ones.

Uses p2_crops.npz (seam/table 90x90 blocks, multi-frame). Pure numpy/scipy/cv2.
"""
from __future__ import annotations

import json
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
D = np.load(OUT / "p2_crops.npz")
PASS, UID = D["passes"], D["uid"]


def feats(block_bgr):
    g = cv2.cvtColor(block_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    z = (g - g.mean()) / (g.std() + 1e-5)                 # illumination-robust
    # (a) cross-seam profile (avg over rows -> across-x bead shape)
    prof = z.mean(0)
    prof_s = np.convolve(prof, np.ones(5) / 5, "same")
    bead_contrast = float(prof_s.max() - prof_s.min())
    bead_curv = float(np.abs(np.diff(prof_s, 2)).max())
    above = prof_s > (prof_s.max() + prof_s.min()) / 2
    bead_width = float(above.sum())
    row_var = float(z.mean(1).var())                      # along-seam variation
    # (b) specular (relative to per-block stats)
    spec_frac = float((z > 2.0).mean())
    spec_top = float(np.percentile(z, 99))
    bright = z > 1.5
    spec_sharp = float(cv2.Laplacian(z, cv2.CV_32F)[bright].var()) if bright.sum() > 5 else 0.0
    # (c) anisotropy via structure tensor
    gx = cv2.Sobel(z, cv2.CV_32F, 1, 0); gy = cv2.Sobel(z, cv2.CV_32F, 0, 1)
    Jxx, Jyy, Jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    tr, det = Jxx + Jyy, Jxx * Jyy - Jxy * Jxy
    disc = max(tr * tr / 4 - det, 0) ** 0.5
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    coherence = float((l1 - l2) / (l1 + l2 + 1e-9))       # 1=striped, 0=isotropic
    orient = float(0.5 * np.arctan2(2 * Jxy, Jxx - Jyy))
    grad_mag = float(np.hypot(gx, gy).mean())
    return [bead_contrast, bead_curv, bead_width, row_var,
            spec_frac, spec_top, spec_sharp, coherence, orient, grad_mag]


FN = ["bead_contrast", "bead_curv", "bead_width", "row_var",
      "spec_frac", "spec_top", "spec_sharp", "coherence", "orient", "grad_mag"]

# build per-frame mean feature (frame = unit)
from collections import defaultdict
acc = {"seam": defaultdict(list), "table": defaultdict(list)}
passof = {}
for k in range(len(PASS)):
    passof[UID[k]] = PASS[k]
    acc["seam"][UID[k]].append(feats(D["seam"][k]))
    acc["table"][UID[k]].append(feats(D["table"][k]))


def lopo(region, gset, idx):
    uids = [u for u in acc[region] if passof[u] in gset]
    X = np.array([np.mean(acc[region][u], 0) for u in uids])[:, idx]
    y = np.array([passof[u] for u in uids], float)
    uniq = np.unique(y); pred = np.full(len(y), np.nan)
    for q in uniq:
        tr, te = y != q, y == q
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = (X[tr] - mu) / sd; B = (X[te] - mu) / sd
        w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (y[tr] - y[tr].mean()))
        pred[te] = B @ w + y[tr].mean()
    return spearmanr(pred, y).statistic, y, pred


def perm_p(region, gset, idx, obs):
    uids = [u for u in acc[region] if passof[u] in gset]
    X = np.array([np.mean(acc[region][u], 0) for u in uids])[:, idx]
    y = np.array([passof[u] for u in uids], float)
    sess = sorted(set(y.tolist())); null = []
    for perm in permutations(range(len(sess))):
        lm = {s: perm[i] for i, s in enumerate(sess)}
        yp = np.array([lm[v] for v in y], float)
        uniq = np.unique(yp); pred = np.full(len(yp), np.nan)
        for q in uniq:
            tr, te = yp != q, yp == q
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            A = (X[tr] - mu) / sd; B = (X[te] - mu) / sd
            w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (yp[tr] - yp[tr].mean()))
            pred[te] = B @ w + yp[tr].mean()
        null.append(spearmanr(pred, yp).statistic)
    return float((np.array(null) >= obs).mean())


idx = list(range(len(FN)))
groups = {"all(0-11)": set(range(12)), "early(0-5)": set(range(6)), "late(6-11)": set(range(6, 12))}
res = {}
print(f"{'region':6s} {'group':11s} {'rho_frame':>10s} {'perm_p':>8s}")
for region in ("seam", "table"):
    for gname, gset in groups.items():
        rho, _, _ = lopo(region, gset, idx)
        pval = perm_p(region, gset, idx, rho) if gname != "all(0-11)" else None
        res[f"{region}/{gname}"] = {"rho_frame": round(float(rho), 3),
                                    "perm_p": None if pval is None else round(pval, 3)}
        print(f"{region:6s} {gname:11s} {rho:>+10.3f} {('' if pval is None else f'{pval:.3f}'):>8s}")
    print()
# which single feature best within early seam
uids = [u for u in acc["seam"] if passof[u] in set(range(6))]
Xe = np.array([np.mean(acc["seam"][u], 0) for u in uids]); ye = np.array([passof[u] for u in uids])
single = {FN[k]: round(float(spearmanr(Xe[:, k], ye).statistic), 3) for k in range(len(FN))}
res["seam_early_single_feat_rho"] = single
print("seam early single-feature rho:", json.dumps(single))
(OUT / "p3_geom_results.json").write_text(json.dumps(res, indent=2))
print("\nwrote", OUT / "p3_geom_results.json")
