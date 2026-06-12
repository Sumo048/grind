"""Canonical object surface + UV parameterization, built from TCP contact points.

No registered depth/cloud exists (see reports/01_bag_audit.md), so the PRIMARY
canonical surface is the set of grinder-tooltip contact positions of the first
usable pass, in the robot base frame. The workpiece is a fixtured near-flat
plate, so we fit a plane by PCA and use its two in-plane principal axes as the
(u, v) surface coordinates. Patches are square (u, v) bins.

Projection of any pass's contact point = assign to its (u, v) bin. Because the
object is rigidly fixtured and the (unknown) flange->tooltip offset is constant,
patch identity is consistent across passes even though absolute coordinates
carry the offset bias.

Per-patch geometry (for the Phase-3 geometric-roughness test): centroid, plane
normal, and the RMS residual of member points to a locally fitted quadric --
note this reflects the TOOL PATH scatter, not an independent surface scan, and
is interpreted accordingly in Phase 3.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass
class CanonicalSurface:
    origin: np.ndarray         # (3,) plane centroid in base frame
    u_axis: np.ndarray         # (3,) in-plane principal axis 1
    v_axis: np.ndarray         # (3,) in-plane principal axis 2
    normal: np.ndarray         # (3,) plane normal
    patch_m: float
    uv_min: np.ndarray         # (2,) min u,v over pass-1 (grid origin)

    def to_uv(self, pts_base: np.ndarray) -> np.ndarray:
        d = pts_base - self.origin
        u = d @ self.u_axis
        v = d @ self.v_axis
        return np.stack([u, v], axis=1)

    def to_height(self, pts_base: np.ndarray) -> np.ndarray:
        return (pts_base - self.origin) @ self.normal

    def patch_ids(self, pts_base: np.ndarray) -> np.ndarray:
        """Integer (iu, iv) patch index per point."""
        uv = self.to_uv(pts_base)
        return np.floor((uv - self.uv_min) / self.patch_m).astype(np.int64)


def fit_canonical(contact_pts_base: np.ndarray, patch_m: float) -> CanonicalSurface:
    origin = contact_pts_base.mean(axis=0)
    d = contact_pts_base - origin
    # PCA: smallest-variance axis = surface normal, top two = in-plane u,v
    _, _, Vt = np.linalg.svd(d, full_matrices=False)
    u_axis, v_axis, normal = Vt[0], Vt[1], Vt[2]
    if normal[2] < 0:                 # orient normal +z-ish
        normal = -normal
    uv = np.stack([d @ u_axis, d @ v_axis], axis=1)
    return CanonicalSurface(origin, u_axis, v_axis, normal, patch_m, uv.min(axis=0))


def aggregate_patches(patch_ids: np.ndarray, heights: np.ndarray,
                      values: dict[str, np.ndarray]) -> dict:
    """Group per-sample arrays by patch id. Returns dict keyed by (iu, iv)."""
    out: dict[tuple[int, int], dict] = {}
    keys = list(values.keys())
    order = np.lexsort((patch_ids[:, 1], patch_ids[:, 0]))
    pid_sorted = patch_ids[order]
    # find run boundaries
    if len(pid_sorted) == 0:
        return out
    change = np.any(np.diff(pid_sorted, axis=0) != 0, axis=1)
    bounds = np.concatenate([[0], np.where(change)[0] + 1, [len(pid_sorted)]])
    for s, e in zip(bounds[:-1], bounds[1:]):
        idx = order[s:e]
        iu, iv = int(patch_ids[idx[0], 0]), int(patch_ids[idx[0], 1])
        rec = {"n": int(len(idx)),
               "height_mean": float(np.mean(heights[idx])),
               "height_std": float(np.std(heights[idx]))}
        for k in keys:
            rec[f"{k}_mean"] = float(np.nanmean(values[k][idx]))
            rec[f"{k}_median"] = float(np.nanmedian(values[k][idx]))
        out[(iu, iv)] = rec
    return out


def quadric_residual(pts_base: np.ndarray, surf: CanonicalSurface) -> float:
    """RMS residual of points to a 2nd-order height surface h(u,v) fit. Geometric
    roughness proxy. Returns nan if too few points."""
    if len(pts_base) < 8:
        return float("nan")
    uv = surf.to_uv(pts_base)
    h = surf.to_height(pts_base)
    u, v = uv[:, 0], uv[:, 1]
    A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)
    coef, *_ = np.linalg.lstsq(A, h, rcond=None)
    resid = h - A @ coef
    return float(np.sqrt(np.mean(resid ** 2)))
