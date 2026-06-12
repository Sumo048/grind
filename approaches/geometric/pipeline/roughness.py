"""Per-point geometric roughness on the contact-trajectory cloud.

Two components, scales frozen in reports/01_cloud_and_scales.md:

- normal variance: dispersion (1 - resultant length) of valid PCA normals in
  an r_var (u,v)-disk. Undefined (nan) where too few valid normals (single
  sweep lane).
- quadric residual: RMS residual of height h to a ridge-regularized quadric
  in (u, v) over an r_quad disk. Ridge keeps degenerate (one-lane)
  neighborhoods finite: there it degrades to along-lane detrended texture.

Combined score: nan-aware mean of the two components after robust z-scoring
with FIXED calibration stats (taken from pass_00 — the design pass), so the
score is comparable across passes; per-pass normalization would erase exactly
the cross-pass shrinkage Phase 5 must measure.

All neighbor queries use a 2-D KD-tree on (u, v): the workpiece is a
near-flat plate and heights carry multi-mm large-scale trend that would bias
3-D ball neighborhoods.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.spatial import cKDTree

WORKERS = 4
R_NORMAL = 0.003     # m
R_VAR = 0.0075       # m
R_QUAD = 0.0075      # m
PLANARITY_MIN = 0.15  # s2/s1 gate for a valid PCA normal
N_MIN_NORMAL = 20
N_MIN_VAR = 10        # valid neighbor normals needed for normal variance
RIDGE_REL = 1e-3
NEIGHBOR_CAP = 300    # subsample huge neighborhoods (500 Hz oversampling)
CANONICAL_NORMAL_OBJ = np.array([0.0, 0.0, 1.0])


@dataclasses.dataclass
class RoughnessField:
    normals: np.ndarray        # (N,3) object frame, unit, +z oriented
    normal_valid: np.ndarray   # (N,) bool — PCA normal well-conditioned
    normal_var: np.ndarray     # (N,) in [0,1], nan where undefined
    quad_resid: np.ndarray     # (N,) m, RMS local detrended height
    combined: np.ndarray | None = None  # set after calibration


def _subsample(idx: list[int], rng: np.random.Generator) -> np.ndarray:
    idx = np.asarray(idx)
    if len(idx) > NEIGHBOR_CAP:
        idx = rng.choice(idx, NEIGHBOR_CAP, replace=False)
    return idx


def compute_components(pts_obj: np.ndarray, seed: int = 0) -> RoughnessField:
    n = len(pts_obj)
    rng = np.random.default_rng(seed)
    uv_tree = cKDTree(pts_obj[:, :2])

    normals = np.tile(CANONICAL_NORMAL_OBJ, (n, 1))
    valid = np.zeros(n, dtype=bool)
    neigh_n = uv_tree.query_ball_point(pts_obj[:, :2], R_NORMAL, workers=WORKERS)
    for i in range(n):
        idx = _subsample(neigh_n[i], rng)
        if len(idx) < N_MIN_NORMAL:
            continue
        q = pts_obj[idx] - pts_obj[idx].mean(axis=0)
        _, s, Vt = np.linalg.svd(q, full_matrices=False)
        if s[0] <= 0 or s[1] / s[0] < PLANARITY_MIN:
            continue
        nrm = Vt[2]
        if nrm[2] < 0:
            nrm = -nrm
        normals[i] = nrm
        valid[i] = True

    nvar = np.full(n, np.nan)
    qres = np.full(n, np.nan)
    neigh_f = uv_tree.query_ball_point(pts_obj[:, :2], R_VAR, workers=WORKERS)
    for i in range(n):
        idx = _subsample(neigh_f[i], rng)
        vid = idx[valid[idx]]
        if len(vid) >= N_MIN_VAR:
            # resultant-length dispersion of unit normals
            nvar[i] = 1.0 - np.linalg.norm(normals[vid].mean(axis=0))
        if len(idx) >= 8:
            uv = pts_obj[idx, :2] - pts_obj[i, :2]
            h = pts_obj[idx, 2]
            u, v = uv[:, 0], uv[:, 1]
            A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)
            AtA = A.T @ A
            lam = RIDGE_REL * len(idx) * float(np.mean(np.diag(AtA)))
            coef = np.linalg.solve(AtA + lam * np.eye(6), A.T @ h)
            qres[i] = float(np.sqrt(np.mean((h - A @ coef) ** 2)))
    return RoughnessField(normals, valid, nvar, qres)


def robust_stats(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826
    return med, max(mad, 1e-12)


def calibrate(field: RoughnessField) -> dict:
    """Fit z-score calibration on a design pass (pass_00)."""
    nm, ns = robust_stats(field.normal_var)
    qm, qs = robust_stats(field.quad_resid)
    return {"nvar_med": nm, "nvar_scale": ns, "qres_med": qm, "qres_scale": qs}


def apply_calibration(field: RoughnessField, cal: dict) -> np.ndarray:
    """Combined score: nan-aware mean of robust z components (fixed stats)."""
    zn = (field.normal_var - cal["nvar_med"]) / cal["nvar_scale"]
    zq = (field.quad_resid - cal["qres_med"]) / cal["qres_scale"]
    both = np.stack([zn, zq])
    with np.errstate(invalid="ignore"):
        combined = np.nanmean(both, axis=0)
    field.combined = combined
    return combined
