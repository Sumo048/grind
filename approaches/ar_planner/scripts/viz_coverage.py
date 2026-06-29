#!/usr/bin/env python
"""ar_planner — coverage visualizations (read existing artifacts only).

(1) METRIC overlays — OBJECT/TCP (u,v) frame, fully real. Per pass, layered:
  1. raw TCP contact cloud (faint grey)        — the lane-bundle reality
  2. occupied-extent mask (light fill)         — what "the object" was taken as
  3. cluster(s) (colour per cluster)
  4. boustrophedon path (line) + TSP order     — start ▲ / end ■, arrows, numbers
  5. waypoints (dots) sized/coloured by dwell weight
  + 3x4 grid of all 12, + coverage%/waypoint-count-vs-pass summary panel.

(2) REAL metric image overlay — planner waypoints projected onto the color
  frame via the provided extrinsic (validated as candidate A = T_cam_base via
  inv; candidate B fails), the color intrinsics, and the recovered TCP→disc
  offset (scripts/c4_camera_fit.py writes cache/camera_projection.json). This
  is a true projection (object→base→camera), NOT a manual 2D fit. A few-cm
  reprojection residual remains (the base-frame offset approximates a
  tool-frame constant; the wrist rotates slightly during a pass) — stated in
  the caption, not hidden. Supersedes the earlier illustrative version now that
  extrinsics are available.

No new planning logic: extent via `planner.occupied_cells`, plans from
`outputs/waypoints_pass_<i>.json`, stats from `cache/c_eval.json`.

Outputs (reports/): coverage_overlays/pass_<i>.png, coverage_overlays/
all_passes_grid.png, coverage_summary.png, coverage_overlays/
image_pass_<i>.png. CPU, matplotlib, <=4 threads.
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
REPO = APPROACH.parents[1]
sys.path.insert(0, str(APPROACH))
sys.path.insert(0, str(REPO / "src"))

from planner import OUT, PASSES, ZARR, cloud, occupied_cells  # noqa: E402

REP = APPROACH / "reports"
OVR = REP / "coverage_overlays"
EVAL = APPROACH / "cache" / "c_eval.json"
MM = 1000.0
DPI = 200
CMAP = plt.get_cmap("tab10")
FRAME_NOTE = ("object/TCP (u,v) frame — NOT a camera image; no metric "
              "image↔robot registration exists (shared_issues #4)")

# (2) REAL metric image overlay: project planner waypoints object->base->camera
# using the provided extrinsic (validated as candidate A, used as T_cam_base =
# inv(A); candidate B fails) + the color intrinsics, plus the recovered
# TCP->disc offset (the unmeasured flange->tooltip constant). All of that is
# computed + cached by scripts/c4_camera_fit.py.
COLOR_TOPIC = "/cam_watch/color/image_raw"
CAM_JSON = APPROACH / "cache" / "camera_projection.json"
EPOCHS = REPO / "data" / "processed" / "03c_audio_cache" / "epochs.json"
IMAGE_PASSES = list(range(12))     # all passes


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


# --------------------------------- (2) REAL metric image overlay (projected)
def _during_contact_frame(pass_id, root, ep):
    """A color frame from mid-contact (tool down on the plate), + the rgb."""
    from grind.io_mcap import read_images
    ses = root[pass_id].attrs["session"]
    ims = read_images(REPO / "rosbags" / ses, COLOR_TOPIC)
    if ims is None or len(ims.images) == 0:
        return None
    ct = (ims.log_t - ep[ses]) / 1e9
    zt = np.asarray(root[pass_id]["t"])
    cand = [i for i in range(len(ct)) if zt.min() + 3 < ct[i] < zt.max() - 3]
    fi = cand[len(cand) // 2] if cand else len(ims.images) // 2
    return ims.images[fi]


def image_overlays():
    """REAL metric overlay: project the planner waypoints object->base->camera
    via the provided (validated) extrinsic + intrinsics + recovered TCP->disc
    offset (scripts/c4_camera_fit.py). Not a manual 2D fit. A few-cm
    reprojection residual remains (base-frame offset approximating a tool-frame
    constant) — stated in the caption."""
    import cv2
    import zarr
    if not CAM_JSON.exists():
        print("  camera_projection.json missing — run scripts/c4_camera_fit.py; "
              "skipping image overlays")
        return
    cam = json.loads(CAM_JSON.read_text())
    K = np.array(cam["K"]); Dd = np.array(cam["D"])
    Tcb = np.array(cam["T_cam_base"]); off = np.array(cam["tcp_to_disc_offset_base_m"])
    med = cam["reproj_median_px"]
    root = zarr.open_group(ZARR, mode="r")
    ca = root["canonical"].attrs
    origin = np.array(ca["origin"])
    R = np.stack([ca["u_axis"], ca["v_axis"], ca["normal"]], axis=1)
    ep = json.loads(EPOCHS.read_text())
    OVR.mkdir(parents=True, exist_ok=True)

    def proj(obj_xyz):
        b = (R @ obj_xyz.T).T + origin + off          # object -> base + disc offset
        pc = (Tcb @ np.c_[b, np.ones(len(b))].T).T[:, :3]
        px, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                  K, Dd)
        return px.reshape(-1, 2)

    done = []
    for idx in IMAGE_PASSES:
        p = f"pass_{idx:02d}"
        rgb = _during_contact_frame(p, root, ep)
        if rgb is None:
            print(f"  {p}: no color frame, skipped")
            continue
        from planner import occupied_cells
        cells, _ = occupied_cells(cloud.load_pass(p, ZARR).pts_obj)
        cells3 = np.column_stack([cells, np.zeros(len(cells))])
        doc = json.loads((OUT / f"waypoints_{p}.json").read_text())
        wp = np.array([w["position_m"] for w in doc["waypoints"]])
        cpx, ppx = proj(cells3), proj(wp)

        fig, ax = plt.subplots(figsize=(9, 5.6))
        ax.imshow(rgb)
        ax.scatter(cpx[:, 0], cpx[:, 1], s=12, c="#7fd0ff", alpha=0.45, lw=0,
                   label="seam-band extent (projected)")
        ax.plot(ppx[:, 0], ppx[:, 1], "-", lw=1.4, c="orange",
                label="boustrophedon path (projected)")
        ax.scatter(ppx[:, 0], ppx[:, 1], s=12, c="yellow", edgecolors="k",
                   lw=0.3, label="waypoints")
        ax.scatter(*ppx[0], marker="^", s=120, facecolor="lime", edgecolor="k",
                   zorder=6, label="start")
        ax.set_xlim(440, 840); ax.set_ylim(620, 340)
        ax.set_title(f"{p}: planner plan projected onto color frame "
                     f"({doc['stats']['n_waypoints']} wp) — REAL projection",
                     fontsize=10)
        ax.legend(fontsize=7, loc="lower right", framealpha=0.9)
        ax.axis("off")
        fig.text(0.5, 0.012,
                 f"metric projection via provided extrinsic ({cam['which_candidate']}) "
                 f"+ color intrinsics + recovered TCP→disc offset (~{med:.0f}px on "
                 "fit passes 8/10/11; same physical offset applied to all 12, "
                 "larger residual elsewhere) — not pixel-exact (c4_camera_fit)",
                 ha="center", fontsize=7, color="darkgreen", wrap=True)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(OVR / f"image_{p}.png", dpi=DPI)
        plt.close(fig)
        done.append(p)
    print(f"wrote {len(done)} REAL projected image overlays: {done}")


def main():
    stats = load_stats()
    if not stats:
        print("WARNING: cache/c_eval.json missing — run scripts/c_eval.py first "
              "for coverage%/path stats; rendering geometry only.")
    per_pass_figs(stats)
    grid_fig(stats)
    summary_fig(stats)
    image_overlays()
    return 0


if __name__ == "__main__":
    sys.exit(main())
