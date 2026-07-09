"""Is there a 'clear difference between patches'? Yes — quantify it, and show what
KIND of difference it is.

Two classifiers on texture features:
 (1) RANDOM 5-fold split: patches shuffled, so same-session patches land in train
     AND test. This measures 'can CV separate the patches' (it can, easily).
 (2) leave-one-pass-out is IMPOSSIBLE for classification (each pass = one session,
     so a held-out pass has zero training examples) -> that impossibility IS the
     1-session-per-pass problem.

Run the random-split classifier on SEAM and on bare TABLE. If both separate the
passes well, the 'clear difference' is session identity (present on inert table),
not grinding. Plus a PCA scatter coloured by pass, and a mean-patch-per-pass strip.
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

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
D = np.load(OUT / "p2_crops.npz")
PASS, UID = D["passes"].astype(int), D["uid"]
v2 = importlib.util.module_from_spec(importlib.util.spec_from_file_location(
    "v2", Path(__file__).parent / "p0_confound_v2.py"))
v2.__spec__.loader.exec_module(v2)


def features(region):
    return np.array([v2.patch_features(D[region][k]) for k in range(len(PASS))])[:, v2.TEX_IDX]


def knn_random_cv(X, y, k=1, folds=5, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y)); accs = []
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        # 1-NN
        d = ((Xs[te][:, None] - Xs[tr][None]) ** 2).sum(2)
        pred = y[tr][d.argmin(1)]
        accs.append((pred == y[te]).mean())
    return float(np.mean(accs))


res = {}
for region in ("seam", "table"):
    X = features(region)
    acc = knn_random_cv(X, PASS)
    res[region + "_random_split_acc"] = round(acc, 3)
    print(f"{region}: random-split 1-NN pass accuracy = {acc:.3f}  (chance = {1/12:.3f})")
res["chance"] = round(1 / 12, 3)
(OUT / "p5_separability.json").write_text(json.dumps(res, indent=2))

# PCA scatter of seam features coloured by pass
Xs = features("seam"); Xs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-9)
U, S, Vt = np.linalg.svd(Xs - Xs.mean(0), full_matrices=False)
P = Xs @ Vt[:2].T
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sc = ax[0].scatter(P[:, 0], P[:, 1], c=PASS, cmap="viridis", s=8)
ax[0].set_title("Seam texture features, PCA — coloured by pass\n(clusters = per-session identity, NOT a grinding axis)")
ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2"); plt.colorbar(sc, ax=ax[0], label="pass")
Xt = features("table"); Xt = (Xt - Xt.mean(0)) / (Xt.std(0) + 1e-9)
Pt = Xt @ np.linalg.svd(Xt - Xt.mean(0), full_matrices=False)[2][:2].T
sc2 = ax[1].scatter(Pt[:, 0], Pt[:, 1], c=PASS, cmap="viridis", s=8)
ax[1].set_title("BARE TABLE texture features, PCA — coloured by pass\n(also clusters by pass = session nuisance, no grinding)")
ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2"); plt.colorbar(sc2, ax=ax[1], label="pass")
fig.tight_layout(); fig.savefig(OUT / "p5_pca.png", dpi=110)

# mean patch per pass (visual 'clear difference')
tiles = []
for i in range(12):
    m = PASS == i
    mp = D["seam"][m].mean(0).astype(np.uint8)
    mp = cv2.resize(mp, (90, 90), interpolation=cv2.INTER_NEAREST)
    cv2.putText(mp, str(i), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
    tiles.append(mp)
cv2.imwrite(str(OUT / "p5_mean_patch_per_pass.png"),
            cv2.resize(np.hstack(tiles), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
print("wrote p5_separability.json, p5_pca.png, p5_mean_patch_per_pass.png")
