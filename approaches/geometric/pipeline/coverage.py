"""Boustrophedon coverage paths per cluster + greedy inter-cluster ordering.

Per cluster: lanes perpendicular to the cluster's (u,v) PCA minor axis,
spaced LANE_SPACING apart, sampled every WP_SPACING along the lane, clipped
to cluster support (no waypoints over unobserved surface — the cloud is a
lane bundle, Phase 1). Lane direction alternates (boustrophedon).

Waypoint height + normal come from a local plane fit of the FULL cloud (not
just flagged points); roughness from the mean combined score of nearby
cluster points; dwell weight ∝ roughness, mean-normalized to 1.0 per file
(CONTRACT.md).

Inter-cluster order: greedy nearest-endpoint TSP. Each cluster path can be
traversed from either end; from the current tool position pick the unvisited
cluster with the nearest path endpoint and orient the path accordingly.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.spatial import cKDTree

WORKERS = 4
LANE_SPACING = 0.010   # m [INFERRED] grinder contact width unknown (configs/robot.yaml); patch size used
WP_SPACING = 0.005     # m along-lane waypoint pitch [INFERRED]
SUPPORT_R = 0.006      # m — waypoint must have cluster points within this radius
GAP_MAX = 0.015        # m — split a lane where support gaps exceed this
K_SURF = 40            # neighbors for local surface (height+normal) fit
MIN_WP_SCORE = 0.1     # dwell floor before normalization (keeps dwell > 0)


@dataclasses.dataclass
class Waypoint:
    position: np.ndarray   # (3,) object frame
    normal: np.ndarray     # (3,) object frame, unit, +z oriented
    cluster_id: int
    roughness: float


def _surface_at(uv: np.ndarray, pts_obj: np.ndarray,
                tree_all_uv: cKDTree) -> tuple[float, np.ndarray]:
    """Local plane fit of the full cloud at query (u,v) → (height, normal)."""
    _, idx = tree_all_uv.query(uv, k=K_SURF, workers=WORKERS)
    q = pts_obj[idx]
    c = q.mean(axis=0)
    _, s, Vt = np.linalg.svd(q - c, full_matrices=False)
    if s[0] <= 0 or s[1] / s[0] < 0.15:
        nrm = np.array([0.0, 0.0, 1.0])      # canonical fallback (Phase 1)
        h = float(np.median(q[:, 2]))
    else:
        nrm = Vt[2]
        if nrm[2] < 0:
            nrm = -nrm
        # plane: n . (p - c) = 0 → h at (u,v)
        h = float(c[2] - (nrm[0] * (uv[0] - c[0]) + nrm[1] * (uv[1] - c[1])) / nrm[2]) \
            if abs(nrm[2]) > 0.2 else float(np.median(q[:, 2]))
    return h, nrm


def cluster_path(cl_uv: np.ndarray, pts_obj: np.ndarray, combined: np.ndarray,
                 cl_idx: np.ndarray, tree_all_uv: cKDTree,
                 cid: int) -> list[Waypoint]:
    """Boustrophedon waypoints for one cluster. Returned in traversal order."""
    c = cl_uv.mean(axis=0)
    d = cl_uv - c
    _, _, Vt = np.linalg.svd(d, full_matrices=False)
    major, minor = Vt[0], Vt[1]
    a = d @ major
    b = d @ minor
    tree_cl = cKDTree(cl_uv)
    wps: list[Waypoint] = []
    lanes = np.arange(b.min() + LANE_SPACING / 2, b.max() + 1e-9, LANE_SPACING)
    if len(lanes) == 0:
        lanes = np.array([0.5 * (b.min() + b.max())])
    flip = False
    for lb in lanes:
        in_lane = np.abs(b - lb) <= LANE_SPACING / 2
        if in_lane.sum() < 3:
            continue
        av = np.sort(a[in_lane])
        # split lane into supported segments at along-lane gaps
        cuts = np.where(np.diff(av) > GAP_MAX)[0]
        segs = np.split(av, cuts + 1)
        seg_wps: list[Waypoint] = []
        for seg in segs:
            if seg[-1] - seg[0] < WP_SPACING / 2:
                samples = np.array([0.5 * (seg[0] + seg[-1])])
            else:
                samples = np.arange(seg[0], seg[-1] + 1e-9, WP_SPACING)
            for s in samples:
                uv = c + s * major + lb * minor
                near = tree_cl.query_ball_point(uv, SUPPORT_R)
                if not near:
                    continue
                score = float(np.nanmean(combined[cl_idx[near]]))
                h, nrm = _surface_at(uv, pts_obj, tree_all_uv)
                if not (np.isfinite(h) and np.all(np.isfinite(nrm))
                        and np.isfinite(score)):
                    continue
                seg_wps.append(Waypoint(np.array([uv[0], uv[1], h]), nrm,
                                        cid, max(score, 0.0)))
        if flip:
            seg_wps.reverse()
        wps.extend(seg_wps)
        flip = not flip
    return wps


def order_clusters(paths: dict[int, list[Waypoint]],
                   start_uv: np.ndarray) -> list[tuple[int, bool]]:
    """Greedy nearest-endpoint TSP. Returns [(cluster_id, reverse?)...]."""
    remaining = {cid for cid, p in paths.items() if p}
    pos = np.asarray(start_uv, float)
    order: list[tuple[int, bool]] = []
    while remaining:
        best = None
        for cid in remaining:
            p = paths[cid]
            d0 = np.linalg.norm(p[0].position[:2] - pos)
            d1 = np.linalg.norm(p[-1].position[:2] - pos)
            cand = (d0, cid, False) if d0 <= d1 else (d1, cid, True)
            if best is None or cand[0] < best[0]:
                best = cand
        _, cid, rev = best
        order.append((cid, rev))
        p = paths[cid]
        pos = (p[0] if rev else p[-1]).position[:2]
        remaining.discard(cid)
    return order


def build_coverage(pts_obj: np.ndarray, combined: np.ndarray, labels: np.ndarray,
                   n_clusters: int) -> list[Waypoint]:
    tree_all_uv = cKDTree(pts_obj[:, :2])
    paths = {}
    for cid in range(n_clusters):
        idx = np.where(labels == cid)[0]
        paths[cid] = cluster_path(pts_obj[idx, :2], pts_obj, combined, idx,
                                  tree_all_uv, cid)
    start = pts_obj[:, :2].min(axis=0)   # [INFERRED] tool parks at (u,v) min corner
    ordered: list[Waypoint] = []
    for cid, rev in order_clusters(paths, start):
        p = paths[cid]
        ordered.extend(reversed(p) if rev else p)
    return ordered
