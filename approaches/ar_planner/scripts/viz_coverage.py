#!/usr/bin/env python
"""ar_planner — coverage overlays (visualization only, reads existing artifacts).

Renders the planner's actual output per pass in the OBJECT (u,v) frame, layered:
  1. raw TCP contact cloud (faint grey)        — the lane-bundle reality
  2. occupied-extent mask (light fill)         — what "the object" was taken as
  3. cluster(s) (colour per cluster)
  4. boustrophedon path (line) + TSP order     — start ▲ / end ■, arrows, numbers
  5. waypoints (dots) sized/coloured by dwell weight

No new planning logic: extent via `planner.occupied_cells`, plan read from
`outputs/waypoints_pass_<i>.json`, stats read from `cache/c_eval.json`.

Frame note (burned into captions): these are OBJECT/TCP-frame overlays, NOT
camera-image overlays. Per reports/shared_layer_issues.md #4 there is no metric
image↔robot registration on this data, so no photographic underlay is faked.

Outputs: reports/coverage_overlays/pass_<i>.png (presentation DPI),
reports/coverage_overlays/all_passes_grid.png, reports/coverage_summary.png.
CPU, matplotlib, <=4 threads.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve()
APPROACH = HERE.parents[1]
sys.path.insert(0, str(APPROACH))

from planner import OUT, PASSES, ZARR, cloud, occupied_cells  # noqa: E402

REP = APPROACH / "reports"
OVR = REP / "coverage_overlays"
EVAL = APPROACH / "cache" / "c_eval.json"
MM = 1000.0
DPI = 200
CMAP = plt.get_cmap("tab10")
FRAME_NOTE = ("object/TCP (u,v) frame — NOT a camera image; no metric "
              "image↔robot registration exists (shared_issues #4)")


def load_stats():
    if EVAL.exists():
        return json.loads(EVAL.read_text()).get("coverage", {})
    return {}


def draw_pass(ax, p, stats, legend=True):
    """Render one pass's layered overlay onto ax. Returns the stats dict used."""
    pc = cloud.load_pass(p, ZARR)
    cells, info = occupied_cells(pc.pts_obj)
    doc = json.loads((OUT / f"waypoints_{p}.json").read_text())
    wps = doc["waypoints"]
    uv = pc.pts_obj[:, :2] * MM
    cu = cells * MM
    pos = np.array([w["position_m"][:2] for w in wps]) * MM
    cid = np.array([w["cluster_id"] for w in wps])
    dwell = np.array([w["dwell_weight"] for w in wps])

    # 1. raw TCP contact cloud
    ax.scatter(uv[:, 0], uv[:, 1], s=1.5, c="0.78", lw=0, zorder=1,
               label="TCP contact cloud" if legend else None)
    # 2. occupied-extent mask (light fill squares at 5 mm)
    ax.scatter(cu[:, 0], cu[:, 1], s=64, marker="s", c="#cfe3f5",
               edgecolors="#9cc3e6", lw=0.4, zorder=2,
               label="occupied extent" if legend else None)
    # 3. clusters + 4. boustrophedon path with TSP order
    for k, c in enumerate(np.unique(cid)):
        m = cid == c
        col = CMAP(int(c) % 10)
        ax.plot(pos[m, 0], pos[m, 1], "-", lw=1.3, color=col, zorder=3,
                label=f"cluster {c} path" if legend else None)
    # inter-cluster TSP hops (dashed grey)
    for i in range(1, len(pos)):
        if cid[i] != cid[i - 1]:
            ax.plot(pos[i - 1:i + 1, 0], pos[i - 1:i + 1, 1], "--", lw=0.8,
                    color="0.5", zorder=3)
    # direction arrows along the path (subsample to avoid clutter)
    step = max(1, len(pos) // 12)
    for i in range(0, len(pos) - 1, step):
        d = pos[i + 1] - pos[i]
        if np.hypot(*d) > 1e-6:
            ax.annotate("", xy=pos[i + 1], xytext=pos[i], zorder=4,
                        arrowprops=dict(arrowstyle="->", color="0.25", lw=0.8))
    # 5. waypoints, size/colour by dwell weight (uniform for full coverage)
    sc = ax.scatter(pos[:, 0], pos[:, 1], c=dwell, cmap="viridis",
                    s=18 + 26 * (dwell - dwell.min() + 0.01), zorder=5,
                    edgecolors="k", linewidths=0.3,
                    label="waypoints (dwell wt)" if legend else None)
    # TSP order: start/end + sparse sequential numbers
    if len(pos):
        ax.scatter(*pos[0], marker="^", s=110, facecolor="lime",
                   edgecolor="k", lw=0.8, zorder=6,
                   label="start (order 0)" if legend else None)
        ax.scatter(*pos[-1], marker="s", s=80, facecolor="red",
                   edgecolor="k", lw=0.8, zorder=6,
                   label="end" if legend else None)
        for i in range(0, len(pos), max(1, len(pos) // 6)):
            ax.annotate(str(i), pos[i], fontsize=6, zorder=7,
                        xytext=(2, 2), textcoords="offset points")
    ax.set_aspect("equal")
    ax.set_xlabel("u (mm)", fontsize=8)
    ax.set_ylabel("v (mm)", fontsize=8)
    ax.tick_params(labelsize=7)
    s = stats.get(p, {})
    cov = s.get("cov_at_10mm")
    title = (f"{p}  |  {len(wps)} wp, {doc['stats']['n_clusters']} cluster(s)  |  "
             f"cov@10mm {cov*100:.0f}%" if cov is not None
             else f"{p}  |  {len(wps)} wp")
    title += (f"  |  path {s.get('path_len_cm', float('nan')):.0f} cm  |  "
              f"z-band ±{info['z_band_m']*MM:.1f} mm")
    ax.set_title(title, fontsize=8)
    return sc


def per_pass_figs(stats):
    OVR.mkdir(parents=True, exist_ok=True)
    for p in PASSES:
        fig, ax = plt.subplots(figsize=(7, 5))
        sc = draw_pass(ax, p, stats, legend=True)
        fig.colorbar(sc, ax=ax, shrink=0.8, label="dwell weight")
        ax.legend(fontsize=6, loc="best", framealpha=0.9)
        fig.text(0.5, 0.005, FRAME_NOTE, ha="center", fontsize=6, color="0.4")
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        fig.savefig(OVR / f"{p}.png", dpi=DPI)
        plt.close(fig)
    print(f"wrote {len(PASSES)} per-pass overlays to {OVR}")


def grid_fig(stats):
    fig, axes = plt.subplots(3, 4, figsize=(18, 11))
    for ax, p in zip(axes.ravel(), PASSES):
        draw_pass(ax, p, stats, legend=False)
    handles = [
        plt.Line2D([], [], marker="o", ls="", mfc="0.78", mec="0.78", label="TCP cloud"),
        plt.Line2D([], [], marker="s", ls="", mfc="#cfe3f5", mec="#9cc3e6", label="occupied extent"),
        plt.Line2D([], [], color=CMAP(0), label="cluster path"),
        plt.Line2D([], [], marker="^", ls="", mfc="lime", mec="k", label="start"),
        plt.Line2D([], [], marker="s", ls="", mfc="red", mec="k", label="end"),
        plt.Line2D([], [], marker="o", ls="", mfc="green", mec="k", label="waypoint (dwell wt)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("ar_planner full-coverage plans — all 12 passes  ("
                 + FRAME_NOTE + ")", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(REP / "coverage_overlays" / "all_passes_grid.png", dpi=150)
    plt.close(fig)
    print("wrote all_passes_grid.png")


def summary_fig(stats):
    pi = np.arange(len(PASSES))
    cov = [stats.get(p, {}).get("cov_at_10mm", np.nan) * 100 for p in PASSES]
    nwp = [stats.get(p, {}).get("n_waypoints", np.nan) for p in PASSES]
    area = [stats.get(p, {}).get("area_cm2", np.nan) for p in PASSES]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    a = ax[0]
    a.plot(pi, cov, "o-", color="tab:green")
    a.axhline(95, color="tab:red", ls="--", lw=1, label="95% requirement")
    a.set_ylim(0, 105)
    a.set_xlabel("pass index"); a.set_ylabel("coverage @10 mm lane pitch (%)")
    a.set_title("coverage vs pass (all ≥95%)")
    a.set_xticks(pi); a.grid(alpha=0.3); a.legend(fontsize=8)
    b = ax[1]
    b.bar(pi - 0.2, nwp, width=0.4, color="tab:blue", label="waypoints")
    b.set_xlabel("pass index"); b.set_ylabel("waypoint count", color="tab:blue")
    b.set_xticks(pi)
    b2 = b.twinx()
    b2.plot(pi, area, "s-", color="tab:orange", label="extent area")
    b2.set_ylabel("extent area (cm²)", color="tab:orange")
    b.set_title("waypoint count & extent area vs pass")
    fig.suptitle("ar_planner coverage summary  (" + FRAME_NOTE + ")", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(REP / "coverage_summary.png", dpi=150)
    plt.close(fig)
    print("wrote coverage_summary.png")


def main():
    stats = load_stats()
    if not stats:
        print("WARNING: cache/c_eval.json missing — run scripts/c_eval.py first "
              "for coverage%/path stats; rendering geometry only.")
    per_pass_figs(stats)
    grid_fig(stats)
    summary_fig(stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
