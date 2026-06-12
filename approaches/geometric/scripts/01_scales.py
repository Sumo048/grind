"""Phase 1 — cloud statistics + noise-informed scale selection.

Chooses the neighborhood radii for the per-point roughness features
(normal estimation / normal variance / quadric residual) from measured
sampling density and the noise analysis in reports/03_go_no_go.md.

Writes approaches/geometric/outputs/01_scales.json.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import json
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pipeline.cloud import PASSES, load_pass  # noqa: E402

WORKERS = 4
CANDIDATE_R_MM = [2.0, 3.0, 5.0, 7.5, 10.0, 15.0]


def plane_residual_stats(pts: np.ndarray, tree: cKDTree, r: float,
                         sample: np.ndarray) -> tuple[float, float, float]:
    """Median neighbor count, median plane-fit RMS residual (m), and fraction
    of sampled points with enough neighbors (>=6) at radius r."""
    counts, resids = [], []
    neigh = tree.query_ball_point(pts[sample], r, workers=WORKERS)
    for idx in neigh:
        counts.append(len(idx))
        if len(idx) < 6:
            continue
        q = pts[idx] - pts[idx].mean(axis=0)
        # smallest singular value^2 / n = variance along normal = plane residual
        s = np.linalg.svd(q, compute_uv=False)
        resids.append(s[-1] / np.sqrt(len(idx)))
    counts = np.asarray(counts)
    return (float(np.median(counts)),
            float(np.median(resids)) if resids else float("nan"),
            float(np.mean(counts >= 6)))


def main() -> None:
    rng = np.random.default_rng(0)
    out = {"workers": WORKERS, "candidate_r_mm": CANDIDATE_R_MM, "passes": {}}
    for pid in PASSES:
        pc = load_pass(pid)
        pts = pc.pts_obj
        uv = pts[:, :2]
        tree = cKDTree(pts)
        nn_d, _ = tree.query(pts, k=2, workers=WORKERS)
        nn = nn_d[:, 1]
        span = uv.max(axis=0) - uv.min(axis=0)
        # convex-hull-free density estimate: occupied 2.5 mm cells
        cell = 0.0025
        occ = len(np.unique(np.floor(uv / cell).astype(np.int64), axis=0))
        area_m2 = occ * cell * cell
        sample = rng.choice(pc.n, size=min(3000, pc.n), replace=False)
        radii = {}
        for r_mm in CANDIDATE_R_MM:
            cnt, resid, frac = plane_residual_stats(pts, tree, r_mm / 1e3, sample)
            radii[str(r_mm)] = {"median_neighbors": cnt,
                                "median_plane_rms_m": resid,
                                "frac_fit_ok": frac}
        out["passes"][pid] = {
            "session": pc.session,
            "n_points": pc.n,
            "uv_span_m": span.tolist(),
            "occupied_area_m2": area_m2,
            "density_pts_per_mm2": pc.n / (area_m2 * 1e6),
            "nn_dist_mm": {"p50": float(np.median(nn) * 1e3),
                           "p90": float(np.quantile(nn, 0.9) * 1e3),
                           "p99": float(np.quantile(nn, 0.99) * 1e3)},
            "height_range_mm": [float(pts[:, 2].min() * 1e3),
                                float(pts[:, 2].max() * 1e3)],
            "radius_sweep": radii,
        }
    path = os.path.join(os.path.dirname(__file__), "..", "outputs", "01_scales.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
