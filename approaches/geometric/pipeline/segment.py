"""Threshold + spatial clustering of needs-grinding points.

DBSCAN implemented directly on a (u,v) KD-tree (sklearn not available in the
shared venv and must not be installed — resource contract). Clusters of
flagged points become grinding regions; sub-minimum clusters are demoted to
noise.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.spatial import cKDTree

WORKERS = 4
TAU_DEFAULT = 1.0        # combined-z operating threshold (swept in Phase 5)
EPS = 0.0075             # m — feature support scale, bridges adjacent lanes
MIN_SAMPLES = 15         # core-point neighbor count within eps
MIN_CLUSTER_PTS = 50     # demote smaller clusters to noise


def dbscan(uv: np.ndarray, eps: float = EPS,
           min_samples: int = MIN_SAMPLES) -> np.ndarray:
    """Labels (n,): cluster id >= 0 or -1 for noise."""
    n = len(uv)
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return labels
    tree = cKDTree(uv)
    neigh = tree.query_ball_point(uv, eps, workers=WORKERS)
    core = np.array([len(ix) >= min_samples for ix in neigh])
    cid = 0
    for s in range(n):
        if labels[s] != -1 or not core[s]:
            continue
        labels[s] = cid
        stack = [s]
        while stack:
            p = stack.pop()
            for q in neigh[p]:
                if labels[q] == -1:
                    labels[q] = cid
                    if core[q]:
                        stack.append(q)
        cid += 1
    return labels


@dataclasses.dataclass
class Segmentation:
    mask: np.ndarray          # (N,) flagged needs-grinding
    labels: np.ndarray        # (N,) cluster id on full cloud, -1 = not in a cluster
    n_clusters: int
    tau: float

    def cluster_indices(self, cid: int) -> np.ndarray:
        return np.where(self.labels == cid)[0]


def segment(pts_obj: np.ndarray, combined: np.ndarray, tau: float = TAU_DEFAULT,
            eps: float = EPS, min_samples: int = MIN_SAMPLES,
            min_cluster_pts: int = MIN_CLUSTER_PTS) -> Segmentation:
    mask = np.isfinite(combined) & (combined > tau)
    flagged = np.where(mask)[0]
    sub = dbscan(pts_obj[flagged, :2], eps, min_samples)
    labels = np.full(len(pts_obj), -1, dtype=np.int64)
    # relabel surviving clusters densely 0..k-1
    keep = [c for c in np.unique(sub) if c >= 0
            and np.sum(sub == c) >= min_cluster_pts]
    for new, old in enumerate(sorted(keep)):
        labels[flagged[sub == old]] = new
    return Segmentation(mask=mask, labels=labels, n_clusters=len(keep), tau=tau)


def occupied_area_m2(uv: np.ndarray, cell: float = 0.0025) -> float:
    if len(uv) == 0:
        return 0.0
    return len(np.unique(np.floor(uv / cell).astype(np.int64), axis=0)) * cell * cell
