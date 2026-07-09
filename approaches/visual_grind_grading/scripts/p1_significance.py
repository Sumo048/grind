"""Significance of the within-regime seam ordering.

The frame-unit LOPO rho (+0.11 early, +0.20 late) is weak and rests on 6 sessions
per regime. Permutation test: SESSION is the unit, so permute which pass-index is
assigned to the 6 sessions (6! = 720 exhaustive perms), recompute the frame-unit
LOPO rho each time, and locate the observed value in that null. Also plot the
per-pass mean predicted score (monotonicity) for seam vs table.
"""
from __future__ import annotations

import json
import importlib.util
import sys
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402
OUT = ROOT / "approaches/visual_grind_grading/outputs"
mf = importlib.util.spec_from_file_location("mf", Path(__file__).parent / "p1_blocks_multiframe.py")
M = importlib.util.module_from_spec(mf); mf.loader.exec_module(M)
v2 = M.v2

CACHE = OUT / "p1_features_cache.npz"


def build_cache():
    rows, counts = M.collect()
    # collapse blocks -> per-frame mean feature, keep region/pass/uid
    from collections import defaultdict
    acc = defaultdict(list); meta = {}
    for rn, pi, uid, bid, f in rows:
        acc[(rn, uid)].append(f); meta[(rn, uid)] = (rn, pi)
    keys = list(acc)
    X = np.array([np.mean(acc[k], 0) for k in keys])
    region = np.array([meta[k][0] for k in keys])
    passes = np.array([meta[k][1] for k in keys])
    np.savez(CACHE, X=X, region=region, passes=passes, counts=json.dumps(counts))
    return X, region, passes, counts


if CACHE.exists():
    d = np.load(CACHE, allow_pickle=True)
    X, region, passes, counts = d["X"], d["region"], d["passes"], json.loads(str(d["counts"]))
else:
    X, region, passes, counts = build_cache()


def lopo_pred(Xr, pr, idx, label_map=None):
    """Return preds (frame-unit LOPO ridge) and the per-frame true pass used."""
    Xr = Xr[:, idx]
    truth = pr if label_map is None else np.array([label_map[p] for p in pr])
    uniq = np.unique(pr); preds = np.full(len(pr), np.nan)
    for q in uniq:
        tr, te = pr != q, pr == q
        mu, sd = Xr[tr].mean(0), Xr[tr].std(0) + 1e-9
        A = ((Xr[tr] - mu) / sd); B = ((Xr[te] - mu) / sd)
        w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (truth[tr] - truth[tr].mean()))
        preds[te] = B @ w + truth[tr].mean()
    return preds, truth


def perm_test(region_name, gset, idx):
    m = (region == region_name) & np.isin(passes, list(gset))
    Xr, pr = X[m], passes[m]
    sess = sorted(set(pr.tolist()))
    preds, truth = lopo_pred(Xr, pr, idx)
    obs = spearmanr(preds, truth).statistic
    null = []
    for perm in permutations(range(len(sess))):
        lm = {s: perm[k] for k, s in enumerate(sess)}   # assign rank labels to sessions
        p2, t2 = lopo_pred(Xr, pr, idx, lm)
        null.append(spearmanr(p2, t2).statistic)
    null = np.array(null)
    p_val = float((null >= obs).mean())
    return obs, p_val, null


print(f"{'region':6s} {'regime':10s} {'set':8s} {'obs_rho':>8s} {'perm_p':>8s}")
sig = {}
for region_name in ("seam", "table"):
    for gname, gset in (("early", set(range(6))), ("late", set(range(6, 12)))):
        for sname, idx in (("texture", v2.TEX_IDX),):
            obs, pval, _ = perm_test(region_name, gset, idx)
            sig[f"{region_name}/{gname}/{sname}"] = {"rho": round(obs, 3), "perm_p": round(pval, 3)}
            print(f"{region_name:6s} {gname:10s} {sname:8s} {obs:>+8.3f} {pval:>8.3f}")

# monotonicity plot: per-pass mean predicted score (texture), seam vs table, each regime
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (gname, gset) in zip(axes, (("early(0-5)", set(range(6))), ("late(6-11)", set(range(6, 12))))):
    for region_name, style in (("seam", "-o"), ("table", "--s")):
        m = (region == region_name) & np.isin(passes, list(gset))
        preds, truth = lopo_pred(X[m], passes[m], v2.TEX_IDX)
        ps = sorted(set(truth.tolist()))
        means = [preds[truth == p].mean() for p in ps]
        ax.plot(ps, means, style, label=region_name)
    ax.set_title(f"{gname}  (texture LOPO pred)")
    ax.set_xlabel("true pass"); ax.set_ylabel("mean predicted score"); ax.grid(alpha=0.3); ax.legend()
fig.suptitle("Within-regime monotonicity: seam vs same-shape table")
fig.tight_layout(); fig.savefig(OUT / "p1_monotonicity.png", dpi=110)
(OUT / "p1_significance.json").write_text(json.dumps(sig, indent=2))
print("wrote", OUT / "p1_monotonicity.png", "and p1_significance.json")
