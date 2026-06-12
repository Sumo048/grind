"""Phase 4 — full pipeline run: roughness checkpoints → segmentation →
boustrophedon coverage → greedy TSP → contract waypoint JSON per pass.

Also renders an overview figure per pass for the report.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pipeline.cloud import PASSES, load_pass             # noqa: E402
from pipeline import roughness as rg                     # noqa: E402
from pipeline.segment import TAU_DEFAULT, segment        # noqa: E402
from pipeline.coverage import build_coverage             # noqa: E402
from pipeline import waypoints as wp                     # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
CKPT = os.path.join(BASE, "outputs", "checkpoints")


def main() -> None:
    cal = json.load(open(os.path.join(CKPT, "calibration.json")))
    tau = float(os.environ.get("TAU", TAU_DEFAULT))
    for pid in PASSES:
        pc = load_pass(pid)
        d = np.load(os.path.join(CKPT, f"roughness_{pid}.npz"))
        f = rg.RoughnessField(d["normals"], d["normal_valid"].astype(bool),
                              d["normal_var"], d["quad_resid"])
        c = rg.apply_calibration(f, cal)
        pts = pc.pts_obj
        seg = segment(pts, c, tau=tau)
        wps = build_coverage(pts, c, seg.labels, seg.n_clusters)
        doc = wp.build_document(
            wps, pc.frame, pid, pc.session, tau, seg.n_clusters,
            wp.flagged_area_fraction(pts, seg.labels))
        out = os.path.join(BASE, "outputs", f"waypoints_{pid}.json")
        wp.write(doc, out)
        print(f"{pid}: {len(wps)} waypoints, {seg.n_clusters} clusters, "
              f"area_frac={doc['stats']['flagged_area_fraction']:.2f} -> {out}")

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.scatter(pts[:, 0] * 1e3, pts[:, 1] * 1e3, s=1, c="0.85", label="cloud")
        if seg.n_clusters:
            cm = plt.cm.tab10
            for cid in range(seg.n_clusters):
                m = seg.labels == cid
                ax.scatter(pts[m, 0] * 1e3, pts[m, 1] * 1e3, s=2,
                           color=cm(cid % 10), label=f"cluster {cid}")
        if wps:
            P = np.array([w.position for w in wps])
            ax.plot(P[:, 0] * 1e3, P[:, 1] * 1e3, "k-", lw=0.6, alpha=0.7)
            ax.scatter(P[:, 0] * 1e3, P[:, 1] * 1e3, s=4, c="k")
            ax.scatter(*[[v] for v in P[0, :2] * 1e3], s=60, marker="*",
                       c="red", zorder=5, label="start")
        ax.set_xlabel("u (mm)")
        ax.set_ylabel("v (mm)")
        ax.set_title(f"{pid} — tau={tau}: clusters + boustrophedon/TSP path")
        ax.legend(fontsize=7, markerscale=2, loc="upper right")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(os.path.join(BASE, "reports", f"04_paths_{pid}.png"), dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
