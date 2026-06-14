#!/usr/bin/env python
"""ar_planner Phase 6 — visualizations of what the planner does, on the
real replay data. No new analysis; every quantity shown is produced by the
Phase-4 planner / Phase-5 evaluation code paths.

Figures (written to reports/):
  p6_pass1_coldstart.png   cloud -> occupancy+closing mask -> coverage path
  p6_ar_pipeline_pass_01.png  labels -> de-confounded residual -> kernel
                              field (unknown=grind) -> emitted plan
  p6_ar_pipeline_pass_02.png  same for pass_01 -> pred pass_02
  p6_pred_vs_measured.png  predicted flag mask vs measured GT mask per patch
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve()
APPROACH = HERE.parents[1]
sys.path.insert(0, str(APPROACH))

from planner import (  # noqa: E402
    CLOSE_CELLS, OCC_CELL, SUPPORT_RADIUS, TAU_DEFAULT, ZARR, EPS_GRID, Z_BAND,
    MIN_CLUSTER_CELLS, MIN_SAMPLES_GRID, PASSES, _field_for, cloud,
    fit_deconfound, occupied_cells, patch_centers_uv, patch_table, segment)

REP = APPROACH / "reports"
OUTD = APPROACH / "outputs"
GEO_EVAL = (APPROACH.parents[1] / "approaches" / "geometric" / "outputs"
            / "05_evaluation.json")

MM = 1000.0  # plot in mm


def cell_image(centers, vals, cell):
    """(image, extent) for imshow from cell centers + values."""
    lo = centers.min(axis=0)
    ij = np.rint((centers - lo) / cell).astype(int)
    img = np.full(ij.max(axis=0) + 1, np.nan)
    img[ij[:, 0], ij[:, 1]] = vals
    ext = [(lo[0] - cell / 2) * MM, (lo[0] + (img.shape[0] - 0.5) * cell) * MM,
           (lo[1] - cell / 2) * MM, (lo[1] + (img.shape[1] - 0.5) * cell) * MM]
    return img.T, ext


def style(ax, title):
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.grid(alpha=0.15, lw=0.4)
    ax.tick_params(labelsize=7)


def draw_plan(ax, doc, centers=None, known=None):
    """Waypoint path colored per cluster, drawn in execution order."""
    wps = doc["waypoints"]
    if centers is not None:
        img, ext = cell_image(centers, np.ones(len(centers)), OCC_CELL)
        ax.imshow(img, origin="lower", extent=ext, cmap="Greys",
                  vmin=0, vmax=4, zorder=0)
        if known is not None and (~known).any():
            ku = centers[~known] * MM
            ax.scatter(ku[:, 0], ku[:, 1], marker="x", s=14, c="dimgray",
                       lw=0.8, zorder=1, label="unknown ⇒ grind")
    cmap = plt.get_cmap("tab10")
    pos = np.array([w["position_m"][:2] for w in wps]) * MM
    cid = np.array([w["cluster_id"] for w in wps])
    for c in np.unique(cid):
        m = cid == c
        ax.plot(pos[m, 0], pos[m, 1], "-o", ms=2.5, lw=1.1,
                color=cmap(int(c) % 10), zorder=3,
                label=f"cluster {c} ({m.sum()} wp)")
    # inter-cluster hops, dashed
    for i in range(1, len(wps)):
        if cid[i] != cid[i - 1]:
            ax.plot(pos[i - 1:i + 1, 0], pos[i - 1:i + 1, 1], "--",
                    lw=0.8, color="gray", zorder=2)
    if len(pos):
        ax.scatter(*pos[0], marker="^", s=60, c="k", zorder=4, label="start")
        ax.scatter(*pos[-1], marker="s", s=40, c="k", zorder=4, label="end")
    ax.legend(fontsize=6, loc="upper left", framealpha=0.9)


# ------------------------------------------------------- fig 1: cold start
def fig_pass1():
    pc = cloud.load_pass("pass_00", ZARR)
    uv = pc.pts_obj[:, :2]
    z = pc.pts_obj[:, 2]
    onplane = np.abs(z - np.median(z)) <= Z_BAND

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True, sharey=True)
    ax = axes[0]
    sc = ax.scatter(uv[:, 0] * MM, uv[:, 1] * MM, s=3, c=z * MM,
                    cmap="RdBu_r", vmin=-6, vmax=10, lw=0)
    plt.colorbar(sc, ax=ax, shrink=0.85, label="height z (mm)")
    style(ax, f"a) pass_00 contact cloud, colored by height — the seam is "
              f"z≈0; the up-right arc (clamps, z→+10) and left blob are "
              f"tool transit, NOT workpiece")

    ax = axes[1]
    cells = occupied_cells(pc.pts_obj)               # the ACTUAL mask used
    ax.scatter(uv[~onplane, 0] * MM, uv[~onplane, 1] * MM, s=2, c="0.8", lw=0,
               label="off-plane / disconnected (rejected)")
    ax.scatter(uv[onplane, 0] * MM, uv[onplane, 1] * MM, s=2, c="lightsteelblue",
               lw=0)
    ax.scatter(cells[:, 0] * MM, cells[:, 1] * MM, marker="s", s=22,
               facecolors="none", edgecolors="tab:red",
               label=f"workpiece mask cells ({len(cells)})")
    ax.legend(fontsize=7, loc="upper left")
    style(ax, f"b) workpiece-extent mask: z-band ±{Z_BAND*MM:.1f} mm + "
              f"occupancy grid + closing + largest connected component")

    ax = axes[2]
    doc = json.loads((OUTD / "waypoints_pass1_full_coverage.json").read_text())
    draw_plan(ax, doc, centers=occupied_cells(pc.pts_obj))
    s = doc["stats"]
    style(ax, f"c) pass-1 cold start: full-coverage boustrophedon + greedy "
              f"TSP — {s['n_waypoints']} waypoints, {s['n_clusters']} "
              f"cluster, no roughness mask (rung-1 negative)")
    ax.set_xlabel("u (mm)", fontsize=8)
    for a in axes:
        a.set_ylabel("v (mm)", fontsize=8)
    fig.suptitle("ar_planner pass 1 — cold start from object extent only",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(REP / "p6_pass1_coldstart.png", dpi=150)
    plt.close(fig)
    print("wrote p6_pass1_coldstart.png")


# --------------------------------------------- fig 2/3: AR pipeline stages
def fig_pipeline(prev_pass: str):
    k = PASSES.index(prev_pass) + 1
    pred_name = f"pass_{k:02d}"
    frame = cloud.load_frame(__import__("zarr").open_group(ZARR, mode="r"))
    t = patch_table(prev_pass)
    model = fit_deconfound(t)
    src_uv = patch_centers_uv(frame, t["iu"], t["iv"])

    clouds = [cloud.load_pass(p, ZARR) for p in PASSES[:k]]
    surf = np.concatenate([c.pts_obj for c in clouds])
    centers = occupied_cells(surf)
    val, known, _, _ = _field_for(prev_pass, centers)
    combined = np.where(known, val, TAU_DEFAULT + 1e-6)
    doc = json.loads((OUTD / f"waypoints_pred_{pred_name}.json").read_text())

    fig, axes = plt.subplots(4, 1, figsize=(9, 13), sharex=True, sharey=True)

    ax = axes[0]
    sc = ax.scatter(src_uv[:, 0] * MM, src_uv[:, 1] * MM, marker="s", s=110,
                    c=t["y"], cmap="viridis", edgecolors="k", lw=0.3)
    fig.colorbar(sc, ax=ax, shrink=0.8, label="log vib power")
    style(ax, f"a) {prev_pass} measured per-patch labels "
              f"(n={len(t['y'])} contacted 10 mm patches)")

    ax = axes[1]
    lim = float(np.abs(model["resid"]).max())
    sc = ax.scatter(src_uv[:, 0] * MM, src_uv[:, 1] * MM, marker="s", s=110,
                    c=model["resid"], cmap="RdBu_r", vmin=-lim, vmax=lim,
                    edgecolors="k", lw=0.3)
    fig.colorbar(sc, ax=ax, shrink=0.8, label="residual (log units)")
    style(ax, f"b) de-confounded residual (label − OLS on log nf, dwell, "
              f"log feed, edge stratum; fit R²={model['r2_fit']:.2f} — "
              f"drive explains most of (a))")

    ax = axes[2]
    img, ext = cell_image(centers[known], val[known], OCC_CELL)
    sc = ax.imshow(img, origin="lower", extent=ext, cmap="RdBu_r",
                   vmin=-lim, vmax=lim)
    fig.colorbar(sc, ax=ax, shrink=0.8, label="field (log units)")
    if (~known).any():
        ku = centers[~known] * MM
        ax.scatter(ku[:, 0], ku[:, 1], marker="x", s=16, c="dimgray", lw=0.9)
    ax.scatter(src_uv[:, 0] * MM, src_uv[:, 1] * MM, marker=".", s=8, c="k")
    ax.legend(handles=[
        Line2D([], [], marker="x", ls="", c="dimgray",
               label="no support within 20 mm ⇒ unknown ⇒ grind"),
        Line2D([], [], marker=".", ls="", c="k", label="measurement (patch center)")],
        fontsize=6.5, loc="upper left", framealpha=0.9)
    style(ax, f"c) kernel field on extent cells (Gaussian bw 10 mm = "
              f"lag-1 decorrelation; unknown cells "
              f"{(~known).mean()*100:.0f}%)")

    ax = axes[3]
    flag_img, ext = cell_image(centers, (combined > TAU_DEFAULT).astype(float),
                               OCC_CELL)
    ax.imshow(flag_img, origin="lower", extent=ext, cmap="Reds", vmin=0,
              vmax=2.5, alpha=0.55)
    draw_plan(ax, doc)
    s = doc["stats"]
    style(ax, f"d) emitted plan @ τ={TAU_DEFAULT}: flagged cells (red) → "
              f"DBSCAN clusters → boustrophedon+TSP — {s['n_waypoints']} wp, "
              f"{s['n_clusters']} clusters, flagged area "
              f"{s['flagged_area_fraction']*100:.0f}%")
    ax.set_xlabel("u (mm)", fontsize=8)
    for a in axes:
        a.set_ylabel("v (mm)", fontsize=8)
    fig.suptitle(f"AR pipeline: {prev_pass} labels → predicted {pred_name} "
                 f"plan (offline replay)", fontsize=11)
    fig.tight_layout()
    fig.savefig(REP / f"p6_ar_pipeline_{pred_name}.png", dpi=150)
    plt.close(fig)
    print(f"wrote p6_ar_pipeline_{pred_name}.png")


# ------------------------------------- fig 4: predicted vs measured masks
def fig_pred_vs_measured():
    geo = json.loads(GEO_EVAL.read_text())
    cut = geo["protocol"]["gt_cutoffs_from_pass_00"]["gt_p50"]
    frame = cloud.load_frame(__import__("zarr").open_group(ZARR, mode="r"))
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, sharey=True)
    from planner import apply_deconfound, kernel_field  # noqa: E402

    for ax, (prev, cur) in zip(axes, [("pass_00", "pass_01"),
                                      ("pass_01", "pass_02")]):
        t_prev = patch_table(prev)
        model = fit_deconfound(t_prev)
        pa = cloud.load_patches(cur, ZARR)
        q_uv = patch_centers_uv(frame, pa["iu"], pa["iv"])
        s_uv = patch_centers_uv(frame, t_prev["iu"], t_prev["iv"])
        pred, known = kernel_field(q_uv, s_uv, model["resid"])
        flag = np.where(known, pred > TAU_DEFAULT, True)
        gt = pa["roughness_median"] > cut

        both = flag & gt
        only_pred = flag & ~gt
        only_gt = ~flag & gt
        neither = ~flag & ~gt
        for m, c, lbl in [(both, "tab:red", "flagged ∧ measured rough"),
                          (only_pred, "tab:orange", "flagged, measured smooth"),
                          (only_gt, "tab:blue", "missed (measured rough)"),
                          (neither, "lightgray", "skipped ∧ smooth")]:
            if m.any():
                ax.scatter(q_uv[m, 0] * MM, q_uv[m, 1] * MM, marker="s",
                           s=130, c=c, edgecolors="k", lw=0.3, label=lbl)
        un = ~known
        if un.any():
            ax.scatter(q_uv[un, 0] * MM, q_uv[un, 1] * MM, marker="x", s=20,
                       c="k", lw=0.8, label="unknown ⇒ flagged")
        acc = float((flag == gt).mean())
        style(ax, f"predict {cur} from {prev}: planner mask (τ=0) vs measured GT "
                  f"(roughness_median > pass_00 p50)\n"
                  f"n={len(gt)}, prevalence {gt.mean():.2f}, agreement {acc:.2f}")
        ax.legend(fontsize=6.5, loc="upper left", framealpha=0.9)
        ax.set_ylabel("v (mm)", fontsize=8)
    axes[1].set_xlabel("u (mm)", fontsize=8)
    fig.suptitle("Replay check: predicted grind mask vs next pass's measured "
                 "labels (per 10 mm patch)", fontsize=11)
    fig.tight_layout()
    fig.savefig(REP / "p6_pred_vs_measured.png", dpi=150)
    plt.close(fig)
    print("wrote p6_pred_vs_measured.png")


def main():
    fig_pass1()
    fig_pipeline("pass_00")
    fig_pipeline("pass_01")
    fig_pred_vs_measured()
    return 0


if __name__ == "__main__":
    sys.exit(main())
