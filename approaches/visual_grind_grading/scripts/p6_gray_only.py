"""Gray-only (passes 0-5) deep-dive, separability lens.

Removes the gray->blue lighting step entirely. Asks, within the 6 neutral-lit
sessions: (1) random-split 6-way classification seam vs table (clear difference?),
(2) PCA coloured by pass, (3) contrast-stretched mean patch per pass — is there a
visible GRINDING progression, or only per-session noise? If seam ~= table and no
monotonic progression, the within-gray difference is still session nuisance
(exposure drift), not grinding.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
D = np.load(OUT / "p4_crops_early.npz")          # dense 0-5
PASS, UID = D["passes"].astype(int), D["uid"]
v2 = importlib.util.module_from_spec(importlib.util.spec_from_file_location(
    "v2", Path(__file__).parent / "p0_confound_v2.py"))
v2.__spec__.loader.exec_module(v2)


def feats(region):
    return np.array([v2.patch_features(D[region][k]) for k in range(len(PASS))])[:, v2.TEX_IDX]


def knn_rand(X, y, folds=5, seed=0):
    rng = np.random.RandomState(seed); idx = rng.permutation(len(y))
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9); accs = []
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        d = ((Xs[te][:, None] - Xs[tr][None]) ** 2).sum(2)
        accs.append((y[tr][d.argmin(1)] == y[te]).mean())
    return float(np.mean(accs))


res = {"chance_6way": round(1 / 6, 3)}
Xs_seam, Xs_table = feats("seam"), feats("table")
res["seam_random6_acc"] = round(knn_rand(Xs_seam, PASS), 3)
res["table_random6_acc"] = round(knn_rand(Xs_table, PASS), 3)
print(f"random-split 6-way (chance {1/6:.3f}): seam={res['seam_random6_acc']}  table={res['table_random6_acc']}")

# per-pass texture-feature Spearman (raw, no model) — is ANY feature monotonic 0-5?
fn = ["meanB", "stdB", "stdG", "stdR", "laplvar", "gradE", "glcm_contrast", "glcm_homog", "entropy"]
# v2.TEX_IDX maps to features 3.. ; recompute single-feature monotonicity on frame means
uids = np.unique(UID)
def frame_means(X):
    return np.array([X[UID == u].mean(0) for u in uids]), np.array([PASS[UID == u][0] for u in uids])
Fm, ym = frame_means(Xs_seam)
mono = {f"tex{idx}": round(float(spearmanr(Fm[:, k], ym).statistic), 3) for k, idx in enumerate(v2.TEX_IDX)}
res["seam_singlefeat_mono_0_5"] = mono
print("seam single-feature Spearman vs pass (0-5):", json.dumps(mono))

# PCA seam vs table coloured by pass
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for a, X, ttl in [(ax[0], Xs_seam, "SEAM (0-5)"), (ax[1], Xs_table, "TABLE (0-5)")]:
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    P = Z @ np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][:2].T
    s = a.scatter(P[:, 0], P[:, 1], c=PASS, cmap="plasma", s=9)
    a.set_title(ttl + " texture PCA, coloured by pass"); a.set_xlabel("PC1"); a.set_ylabel("PC2")
    plt.colorbar(s, ax=a, label="pass")
fig.tight_layout(); fig.savefig(OUT / "p6_gray_pca.png", dpi=110)

# contrast-stretched mean patch per pass (reveal subtle gray differences)
tiles_raw, tiles_cs = [], []
for i in range(6):
    mp = D["seam"][PASS == i].mean(0)
    raw = cv2.resize(mp.astype(np.uint8), (110, 200), interpolation=cv2.INTER_NEAREST)
    g = cv2.cvtColor(mp.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = (g - g.min()) / (g.max() - g.min() + 1e-6) * 255
    cs = cv2.resize(g.astype(np.uint8), (110, 200), interpolation=cv2.INTER_NEAREST)
    cs = cv2.applyColorMap(cs, cv2.COLORMAP_VIRIDIS)
    for im in (raw, cs):
        cv2.putText(im, str(i), (4, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
    tiles_raw.append(raw); tiles_cs.append(cs)
strip = np.vstack([np.hstack(tiles_raw), np.hstack(tiles_cs)])
cv2.imwrite(str(OUT / "p6_gray_meanpatch.png"), strip)
(OUT / "p6_gray_results.json").write_text(json.dumps(res, indent=2))
print("wrote p6_gray_pca.png, p6_gray_meanpatch.png, p6_gray_results.json")
