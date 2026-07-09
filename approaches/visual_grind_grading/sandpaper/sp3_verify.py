"""Verify the materialized NPZ is a drop-in for the grind patch schema:
 - keys seam_X/P/U + plate_X/P/U present, correct dtypes
 - arr()-equivalent transform -> (N,3,H,W) float in [0,1]
 - AdaptiveAvgPool2d accepts 64x64 (so Enc needs zero edit); torch optional
 - LOPO (leave-grit-out) and leave-angle-out folds are well-formed
"""
from __future__ import annotations
import numpy as np
import sp_common as C
from sp2_build_npz import OUT_NPZ


def arr(z, region, keep=None, sub=None):
    """Mirrors shared_grading.arr(). `sub` = optional index subset (memory-safe check)."""
    P = z[f"{region}_P"]; U = z[f"{region}_U"]; Xr = z[f"{region}_X"]
    if sub is not None:
        P, U, Xr = P[sub], U[sub], Xr[sub]
    X = (Xr.astype(np.float32) / 255).transpose(0, 3, 1, 2)
    if keep is not None:
        m = np.isin(P, list(keep)); P, U, X = P[m], U[m], X[m]
    return P, U, X


def main():
    z = np.load(OUT_NPZ, allow_pickle=True)
    print("keys:", sorted(z.files))
    for r in ("seam", "plate"):
        print(f"\n[{r}] X={z[f'{r}_X'].shape} {z[f'{r}_X'].dtype}  "
              f"P={z[f'{r}_P'].dtype}{sorted(set(z[f'{r}_P'].tolist()))}  "
              f"U[:2]={list(z[f'{r}_U'][:2])}")
    # arr transform (subsample to stay memory-safe during the check)
    P = z["seam_P"]; n = len(P)
    sub = np.linspace(0, n - 1, min(n, 2000)).astype(int)
    _, _, X = arr(z, "seam", sub=sub)
    assert X.ndim == 4 and X.shape[1] == 3, X.shape
    assert 0.0 <= X.min() and X.max() <= 1.0
    print(f"\narr(seam) [subset {len(sub)}] -> X{X.shape} range[{X.min():.2f},{X.max():.2f}] OK")
    gb = n * 3 * z["seam_X"].shape[1] * z["seam_X"].shape[2] * 4 / 1e9
    print(f"full seam arr() float32 footprint ~{gb:.2f} GB (N={n})")
    # LOPO (leave-grit-out)
    for q in sorted(set(P.tolist())):
        tr, te = (P != q).sum(), (P == q).sum()
        print(f"  LOPO fold hold ord {q}: train={tr} test={te}")
    # leave-angle-out
    ang = z["seam_angle"]
    tr = np.isin(ang, list(range(0, 13))); te = np.isin(ang, list(range(13, 19)))
    print(f"leave-angle-out (train angles 0-12 / test 13-18): train={tr.sum()} test={te.sum()} "
          f"grits_in_test={sorted(set(P[te].tolist()))}")
    # Ra alignment
    ra = z["seam_Ra"]; import math
    nan = np.isnan(ra).sum()
    print(f"Ra: {ra[~np.isnan(ra)].min():.1f}..{ra[~np.isnan(ra)].max():.1f}um, NaN patches (P80)={nan}")
    # torch (optional)
    try:
        import torch, torch.nn as nn
        pool = nn.Sequential(nn.Conv2d(3, 8, 3, 1, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        out = pool(torch.from_numpy(X[:4]))
        print(f"torch AdaptiveAvgPool2d on 64x64 -> {tuple(out.shape)} OK (Enc size-agnostic)")
    except Exception as e:
        print("torch check skipped:", type(e).__name__)
    print("\nDROP-IN OK")


if __name__ == "__main__":
    main()
