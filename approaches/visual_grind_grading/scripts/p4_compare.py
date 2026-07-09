"""Constant-light study: passes 0-5 only. Which approach orders the seam by pass?

LOPO (6-fold, leave-one-pass-out) on the dense early crops. Every approach reports
seam vs same-shape table (confound control) frame-unit Spearman, + permutation p
(720 = 6!) for the ridge approaches, + per-pass monotonicity. Reuses model code
from p3_deep by injecting the early dataset.
"""
from __future__ import annotations

import json
import importlib.util
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
D4 = np.load(OUT / "p4_crops_early.npz")
PASS, UID = D4["passes"].astype(int), D4["uid"]

# texture features
v2 = importlib.util.module_from_spec(importlib.util.spec_from_file_location(
    "v2", Path(__file__).parent / "p0_confound_v2.py"))
v2.__spec__.loader.exec_module(v2)


def geom_feats(block_bgr):
    g = cv2.cvtColor(block_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    z = (g - g.mean()) / (g.std() + 1e-5)
    prof = np.convolve(z.mean(0), np.ones(5) / 5, "same")
    above = prof > (prof.max() + prof.min()) / 2
    gx = cv2.Sobel(z, cv2.CV_32F, 1, 0); gy = cv2.Sobel(z, cv2.CV_32F, 0, 1)
    Jxx, Jyy, Jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    tr = Jxx + Jyy; disc = max(tr * tr / 4 - (Jxx * Jyy - Jxy * Jxy), 0) ** .5
    coh = float((disc * 2) / (tr + 1e-9))
    bright = z > 1.5
    return [float(prof.max() - prof.min()), float(np.abs(np.diff(prof, 2)).max()),
            float(above.sum()), float(z.mean(1).var()), float((z > 2).mean()),
            float(np.percentile(z, 99)),
            float(cv2.Laplacian(z, cv2.CV_32F)[bright].var()) if bright.sum() > 5 else 0.,
            coh, float(np.hypot(gx, gy).mean())]


def frame_agg(pred, y):
    uids = np.unique(UID)
    fp = np.array([pred[UID == u].mean() for u in uids])
    fy = np.array([y[UID == u][0] for u in uids])
    ps = np.unique(fy); sc = np.array([fp[fy == p].mean() for p in ps])
    return float(spearmanr(fp, fy).statistic), sc, ps, fp, fy


def ridge_lopo_pred(X, y):
    pred = np.full(len(y), np.nan)
    for q in np.unique(y):
        tr, te = y != q, y == q
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = (X[tr] - mu) / sd; B = (X[te] - mu) / sd
        w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (y[tr] - y[tr].mean()))
        pred[te] = B @ w + y[tr].mean()
    return pred


def ridge_run(featfn, region):
    feats = np.array([featfn(D4[region][k]) for k in range(len(PASS))])
    if featfn is v2.patch_features:
        feats = feats[:, v2.TEX_IDX]
    y = PASS.astype(float)
    pred = ridge_lopo_pred(feats, y)
    rho, sc, ps, fp, fy = frame_agg(pred, y)
    # permutation p (session-unit)
    sess = sorted(set(y.tolist()))
    # per-frame mean feature for speed
    uids = np.unique(UID)
    Xf = np.array([feats[UID == u].mean(0) for u in uids])
    yf = np.array([y[UID == u][0] for u in uids])
    obs = spearmanr(ridge_lopo_pred(Xf, yf), yf).statistic
    null = []
    for perm in permutations(range(len(sess))):
        lm = {s: perm[i] for i, s in enumerate(sess)}
        yp = np.array([lm[v] for v in yf], float)
        null.append(spearmanr(ridge_lopo_pred(Xf, yp), yp).statistic)
    return round(rho, 3), round(float((np.array(null) >= obs).mean()), 3), sc.tolist(), [int(p) for p in ps]


# CNN/SimCLR via injected p3_deep
src = open(Path(__file__).parent / "p3_deep.py").read().split("ALL, EARLY, LATE = set")[0]
g = {"__file__": str(Path(__file__).parent / "p3_deep.py"), "__name__": "lib"}
exec(compile(src, "p3_deep.py", "exec"), g)
g["D"], g["PASS"], g["UID"] = D4, PASS, UID
ALL6 = set(range(6))


def cnn_run(region, w, epochs):
    rf, rp, sc, ps = g["deep_supervised"](region, ALL6, "norm", epochs=epochs, w=w)
    return rf, sc, ps


def simclr_run(region):
    feats = g["simclr_features"](region, epochs=200, w=32)
    rf, rp, sc, ps = g["probe"](feats, ALL6)
    return rf, sc, ps


results = {}
print(f"{'approach':22s} {'seam ρ':>8s} {'table ρ':>8s} {'margin':>7s} {'seam p':>7s}")


def line(name, seam, table, sp=None, scores=None, passes=None):
    margin = seam - table
    results[name] = {"seam_rho": round(seam, 3), "table_rho": round(table, 3),
                     "margin": round(margin, 3), "seam_perm_p": sp,
                     "scores": scores, "passes": passes}
    print(f"{name:22s} {seam:>+8.3f} {table:>+8.3f} {margin:>+7.3f} {('' if sp is None else f'{sp:.3f}'):>7s}")


# ridge approaches
for nm, fn in [("hand_texture", v2.patch_features), ("hand_geom", geom_feats)]:
    s_rho, s_p, s_sc, s_ps = ridge_run(fn, "seam")
    t_rho, _, _, _ = ridge_run(fn, "table")
    line(nm, s_rho, t_rho, s_p, s_sc, s_ps)
# CNNs
for nm, w, ep in [("small_cnn", 16, 80), ("deep_cnn", 32, 120)]:
    s_rho, s_sc, s_ps = cnn_run("seam", w, ep)
    t_rho, _, _ = cnn_run("table", w, ep)
    line(nm, s_rho, t_rho, None, s_sc, [int(p) for p in s_ps])
# SimCLR
s_rho, s_sc, s_ps = simclr_run("seam")
t_rho, _, _ = simclr_run("table")
line("simclr", s_rho, t_rho, None, s_sc, [int(p) for p in s_ps])

(OUT / "p4_early_results.json").write_text(json.dumps(results, indent=2))

# monotonicity plot
fig, ax = plt.subplots(figsize=(7, 4.3))
for nm in results:
    if results[nm]["scores"]:
        ax.plot(results[nm]["passes"], results[nm]["scores"], "-o", label=f"{nm} (ρ={results[nm]['seam_rho']:+.2f})")
ax.set_title("Passes 0-5 (constant light): seam pred score vs pass, LOPO")
ax.set_xlabel("true pass (0-5)"); ax.set_ylabel("pred score (norm)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "p4_early_monotonicity.png", dpi=110)
print("\nwrote p4_early_results.json + p4_early_monotonicity.png")
