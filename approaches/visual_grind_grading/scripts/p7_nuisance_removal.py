"""Gray-only (0-5) confound-adjusted test: does the seam carry grinding info BEYOND
per-session nuisance?

Same-frame table features T capture that frame's session nuisance (exposure/WB).
Residualize the seam features S on T (remove the part of the seam explainable by
the inert table), then test whether the residual S still orders by pass (LOPO).
If seam_resid ordering > 0 and > the table-only baseline, that is grinding-specific
signal surviving nuisance removal. If ~0/negative, the seam's apparent structure is
session nuisance.

Frame-unit, leave-one-pass-out, ridge. Permutation p (6!=720) on the key one.
"""
from __future__ import annotations

import importlib.util
import json
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
D = np.load(OUT / "p4_crops_early.npz")
PASS, UID = D["passes"].astype(int), D["uid"]
import cv2
v2 = importlib.util.module_from_spec(importlib.util.spec_from_file_location(
    "v2", Path(__file__).parent / "p0_confound_v2.py"))
v2.__spec__.loader.exec_module(v2)


def frame_feats(region):
    X = np.array([v2.patch_features(D[region][k]) for k in range(len(PASS))])[:, v2.TEX_IDX]
    uids = np.unique(UID)
    Xf = np.array([X[UID == u].mean(0) for u in uids])
    yf = np.array([PASS[UID == u][0] for u in uids])
    return Xf, yf


S, y = frame_feats("seam")
T, _ = frame_feats("table")


def zscore_fit(A):
    return A.mean(0), A.std(0) + 1e-9


def ridge_fit(X, t, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ (t - t.mean())), t.mean()


def lopo(featbuilder, lam=10.0, yy=None):
    """featbuilder(tr_mask,te_mask)->(Xtr,Xte). Returns rho over held-out preds."""
    yy = y if yy is None else yy
    pred = np.full(len(yy), np.nan)
    for q in np.unique(yy):
        tr, te = yy != q, yy == q
        Xtr, Xte = featbuilder(tr, te)
        mu, sd = zscore_fit(Xtr); Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        w, b = ridge_fit(Xtr, yy[tr], lam)
        pred[te] = Xte @ w + b
    return spearmanr(pred, yy).statistic


def seam_only(tr, te): return S[tr], S[te]
def table_only(tr, te): return T[tr], T[te]
def combined(tr, te): return np.hstack([S, T])[tr], np.hstack([S, T])[te]


def seam_resid(tr, te):
    # remove table-predictable part of each seam feature, fit on train only
    mu, sd = zscore_fit(T[tr]); Ttr, Tte = (T[tr] - mu) / sd, (T[te] - mu) / sd
    Ttr1 = np.hstack([Ttr, np.ones((Ttr.shape[0], 1))]); Tte1 = np.hstack([Tte, np.ones((Tte.shape[0], 1))])
    B = np.linalg.lstsq(Ttr1, S[tr], rcond=None)[0]
    return S[tr] - Ttr1 @ B, S[te] - Tte1 @ B


res = {
    "table_only": round(float(lopo(table_only)), 3),
    "seam_only": round(float(lopo(seam_only)), 3),
    "seam_plus_table": round(float(lopo(combined)), 3),
    "seam_resid_after_removing_table": round(float(lopo(seam_resid)), 3),
}
# permutation p for the key residual test (session-unit)
obs = lopo(seam_resid)
sess = sorted(set(y.tolist())); null = []
for perm in permutations(range(len(sess))):
    lm = {s: perm[i] for i, s in enumerate(sess)}; yp = np.array([lm[v] for v in y])
    null.append(lopo(seam_resid, yy=yp))
res["seam_resid_perm_p"] = round(float((np.array(null) >= obs).mean()), 3)

print(json.dumps(res, indent=2))
(OUT / "p7_nuisance_results.json").write_text(json.dumps(res, indent=2))
print("wrote p7_nuisance_results.json")
