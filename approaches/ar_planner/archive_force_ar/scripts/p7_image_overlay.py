#!/usr/bin/env python
"""ar_planner Phase 7 — project planner outputs onto the color camera image.

There is NO camera->robot extrinsic calibration in this dataset (reports/01,
03: depth empty, vision unregistered; thermal-extrinsics also unrecoverable).
So a metric overlay is impossible. This script does the honest best:

WHY glow tracking fails (shown, not hidden). The obvious idea -- detect the
grinder's blue LED glow per frame and pair it with the tooltip (u,v) from the
zarr contact stream -- does NOT work here, and the QC figure proves it:
  * the seam runs front-to-back, i.e. object-u is ~along the camera view
    axis, so 178 mm of tooltip travel projects to <50 px and is swamped by
    perspective; corr(object_u, glow_x) ~= 0.16 (see cache json).
  * the glow flood sits on the tool body, not the moving contact point.
A homography / affine fit to those correspondences collapses (it maps the
whole seam to a ~16 px blob). Reported, not papered over.

WHAT is shown instead: a seam-anchored SIMILARITY transform (uniform scale +
rotation + translation, 4 DOF -- no fabricated axis-dependent scale). The
visible ground grind-scar in the tool-lifted end frame of session 155816 is
the workpiece seam == the main contact strip (patch row iv=0). Its two
endpoints are auto-detected (bright-ridge PCA) and the planner's seam-extent
endpoints are mapped onto them. This places the plan where grinding visibly
happened; it is an ILLUSTRATION, not calibration. The 10 mm strip width maps
to ~6 px, consistent with the thin scar. Caveats are burned into the figures
and reports/p7_image_overlay.md.

Writes: cache/p7_registration.json, reports/p7_overlay_pass1_coverage.png,
reports/p7_overlay_pred_pass_01.png, reports/p7_registration_qc.png
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.dont_write_bytecode = True

import cv2
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve()
APPROACH = HERE.parents[1]
REPO = APPROACH.parents[1]
sys.path.insert(0, str(APPROACH))
sys.path.insert(0, str(REPO / "src"))

from grind.io_mcap import read_images  # noqa: E402  (frozen src/grind, read-only)
from planner import (  # noqa: E402
    OCC_CELL, TAU_DEFAULT, ZARR, _field_for, cloud, occupied_cells)

SESSIONS = {"pass_00": "grinding_20260605_155816",
            "pass_01": "grinding_20260605_155855",
            "pass_02": "grinding_20260605_160103"}
COLOR_TOPIC = "/cam_watch/color/image_raw"
ROI = (300, 980, 300, 700)        # x0,x1,y0,y1: plate+tool, excludes blue robot
GLOW = dict(h=(85, 135), s=80, v=140, min_area=5000)
# Sub-window of the session-155816 end frame (tool lifted) that contains the
# grind scar; endpoints are auto-detected inside it, not hand-placed.
SCAR_WIN = (410, 515, 565, 615)   # y0,y1,x0,x1
CAVEAT = ("ILLUSTRATIVE seam-anchored overlay - NO camera calibration "
          "exists; placement approximate, not metric")

CACHE = APPROACH / "cache"
REP = APPROACH / "reports"
OUTD = APPROACH / "outputs"


def session_t0():
    return json.loads((REPO / "approaches" / "force_supervised" / "cache"
                       / "session_t0.json").read_text())


# ----------------------------------------------------------- glow (QC only)
def glow_centroid(img_rgb):
    hsv = cv2.cvtColor(img_rgb[:, :, ::-1], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = ((h > GLOW["h"][0]) & (h < GLOW["h"][1])
            & (s > GLOW["s"]) & (v > GLOW["v"]))
    roi = np.zeros_like(mask)
    roi[ROI[2]:ROI[3], ROI[0]:ROI[1]] = True
    mask = (mask & roi).astype(np.uint8)
    n, lab, stats_, cent = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats_[1:, cv2.CC_STAT_AREA]))
    if stats_[big, cv2.CC_STAT_AREA] < GLOW["min_area"]:
        return None
    return cent[big]


def collect_glow():
    """(obj_uv_m, glow_px, tags) + per-session last frame, for the QC that
    demonstrates glow tracking is unusable here."""
    t0 = session_t0()
    obj, px, tags, last = [], [], [], {}
    for pid, ses in SESSIONS.items():
        pc = cloud.load_pass(pid, ZARR)
        ims = read_images(REPO / "rosbags" / ses, COLOR_TOPIC)
        trel = (ims.log_t - t0[ses]["joints_t0_ns"]) / 1e9
        last[pid] = ims.images[-1].copy()
        order = np.argsort(pc.t)
        zt, zuv = pc.t[order], pc.pts_obj[order, :2]
        for i, tf in enumerate(trel):
            j = np.searchsorted(zt, tf)
            if j == 0 or j >= len(zt) or min(tf - zt[j - 1], zt[j] - tf) > 0.2:
                continue
            c = glow_centroid(ims.images[i])
            if c is None:
                continue
            obj.append([np.interp(tf, zt, zuv[:, 0]), np.interp(tf, zt, zuv[:, 1])])
            px.append(list(c))
            tags.append(pid)
    return np.array(obj), np.array(px), tags, last


# --------------------------------------------------------- seam registration
def detect_scar(last_img):
    """Auto-detect the grind-scar endpoints (bright-ridge PCA) in the
    tool-lifted end frame, within SCAR_WIN. Returns (far, near) px, far =
    smaller image-y (rear of plate)."""
    y0, y1, x0, x1 = SCAR_WIN
    sub = last_img[y0:y1, x0:x1][:, :, ::-1]
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY).astype(float)
    ys, xs = np.where(gray > np.percentile(gray, 85))
    pts = np.column_stack([xs + x0, ys + y0]).astype(float)
    c = pts.mean(0)
    _, _, Vt = np.linalg.svd(pts - c)
    t = (pts - c) @ Vt[0]
    far, near = c + Vt[0] * t.min(), c + Vt[0] * t.max()
    return (far, near) if far[1] < near[1] else (near, far)


def seam_endpoints_obj(pc):
    """The planner's seam-extent endpoints in object metres: the min-u and
    max-u occupancy cells, at the strip's mean v."""
    cells = occupied_cells(pc.pts_obj)
    vmean = cells[:, 1].mean()
    return cells, np.array([cells[cells[:, 0].argmin()][:2],
                            cells[cells[:, 0].argmax()][:2]]), vmean


def fit_seam_similarity(obj_ends_mm, scar_px):
    """4-DOF similarity (estimateAffinePartial2D) mapping the two object
    seam endpoints (mm) to the two scar endpoints (px). Two assignments
    possible (the along-seam direction is NOT independently observable here);
    return both, caller picks/labels."""
    M, _ = cv2.estimateAffinePartial2D(
        obj_ends_mm.reshape(-1, 1, 2), scar_px.reshape(-1, 1, 2),
        method=cv2.LMEDS)
    scale = float(np.hypot(M[0, 0], M[0, 1]))
    return M, scale


def project(M, uv_m):
    return cv2.transform((np.asarray(uv_m, np.float64)[None] * 1000), M)[0]


# ------------------------------------------------------------------ drawing
def stamp(img, lines):
    for k, txt in enumerate(lines):
        cv2.putText(img, txt, (12, 26 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, txt, (12, 26 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)


def draw_cells(img, M, centers, color, alpha=0.4):
    over = img.copy()
    half = OCC_CELL / 2
    for c in centers:
        quad = project(M, [[c[0] - half, c[1] - half], [c[0] + half, c[1] - half],
                           [c[0] + half, c[1] + half], [c[0] - half, c[1] + half]])
        cv2.fillConvexPoly(over, quad.astype(np.int32), color)
    return cv2.addWeighted(over, alpha, img, 1 - alpha, 0)


def draw_plan(img, M, doc, lane_color=(60, 220, 60)):
    wps = doc["waypoints"]
    pos = project(M, [w["position_m"][:2] for w in wps]).astype(int)
    cid = [w["cluster_id"] for w in wps]
    for i in range(1, len(pos)):
        col = lane_color if cid[i] == cid[i - 1] else (200, 200, 200)
        cv2.line(img, tuple(pos[i - 1]), tuple(pos[i]), col, 2, cv2.LINE_AA)
    for p in pos:
        cv2.circle(img, tuple(p), 3, (0, 80, 255), -1, cv2.LINE_AA)
    if len(pos):
        cv2.drawMarker(img, tuple(pos[0]), (255, 255, 255),
                       cv2.MARKER_TRIANGLE_UP, 16, 2)
        cv2.drawMarker(img, tuple(pos[-1]), (255, 255, 255),
                       cv2.MARKER_SQUARE, 14, 2)
    return img


def main():
    obj, glow_px, tags, last = collect_glow()
    # QC evidence: glow does not track the contact point
    cu = float(stats.pearsonr(obj[:, 0] * 1000, glow_px[:, 0])[0])
    cv = float(stats.pearsonr(obj[:, 1] * 1000, glow_px[:, 1])[0])
    print(f"glow QC: corr(obj_u,glow_x)={cu:+.3f}  corr(obj_v,glow_y)={cv:+.3f}"
          f"  obj_u span={np.ptp(obj[:, 0])*1000:.0f}mm  glow_x span="
          f"{np.ptp(glow_px[:, 0]):.0f}px  -> glow unusable")

    pc0 = cloud.load_pass("pass_00", ZARR)
    cells, obj_ends, vmean = seam_endpoints_obj(pc0)
    far, near = detect_scar(last["pass_00"])
    # object u_min -> image-far (rear); both labeled approximate in the report
    M, scale = fit_seam_similarity(obj_ends * 1000, np.array([far, near]))
    print(f"seam similarity: scale={scale:.3f} px/mm  scar far={far.round(1)} "
          f"near={near.round(1)}")

    CACHE.mkdir(exist_ok=True)
    (CACHE / "p7_registration.json").write_text(json.dumps({
        "method": "seam-anchored similarity (4 DOF); NOT metric calibration",
        "M_object_mm_to_px": M.tolist(), "scale_px_per_mm": scale,
        "scar_far_px": far.tolist(), "scar_near_px": near.tolist(),
        "obj_seam_endpoints_mm": (obj_ends * 1000).tolist(),
        "glow_corr_u_x": cu, "glow_corr_v_y": cv,
        "glow_obj_u_span_mm": float(np.ptp(obj[:, 0]) * 1000),
        "glow_px_x_span": float(np.ptp(glow_px[:, 0])),
        "caveat": CAVEAT}, indent=1))

    # --- QC figure (2 panels): glow-failure scatter + projected seam
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].scatter(obj[:, 0] * 1000, glow_px[:, 0], s=12, c="tab:red")
    ax[0].set_xlabel("tooltip object-u (mm)")
    ax[0].set_ylabel("detected glow centroid x (px)")
    ax[0].set_title(f"glow tracking FAILS: corr={cu:+.2f}\n"
                    f"178 mm of travel -> {np.ptp(glow_px[:, 0]):.0f}px, uncorrelated\n"
                    "(seam ~along camera axis; LED on tool body)")
    ax[0].grid(alpha=0.3)
    vis = last["pass_00"][:, :, ::-1].copy()
    sp = project(M, cells).astype(int)
    for q in sp:
        cv2.circle(vis, tuple(q), 3, (0, 0, 255), -1)
    cv2.circle(vis, tuple(far.astype(int)), 7, (0, 255, 0), 2)
    cv2.circle(vis, tuple(near.astype(int)), 7, (255, 0, 0), 2)
    ax[1].imshow(vis[300:620, 430:760][:, :, ::-1])
    ax[1].set_title("seam-anchored projection of the planner extent\n"
                    "(red = occupancy cells; green/blue = auto-detected\n"
                    "scar endpoints) -- illustrative")
    ax[1].axis("off")
    fig.tight_layout()
    fig.savefig(REP / "p7_registration_qc.png", dpi=140)
    plt.close(fig)

    # --- overlay 1: pass-1 full coverage on the tool-lifted pass_00 frame
    img = last["pass_00"][:, :, ::-1].copy()
    img = draw_cells(img, M, cells, (180, 140, 40), alpha=0.35)
    doc1 = json.loads((OUTD / "waypoints_pass1_full_coverage.json").read_text())
    img = draw_plan(img, M, doc1)
    stamp(img, [f"pass-1 cold start: full coverage of contacted workpiece "
                f"seam - {doc1['stats']['n_waypoints']} waypoints, "
                f"{doc1['stats']['n_clusters']} cluster(s)",
                "shaded = occupancy extent (z-band + largest component);"
                " line = boustrophedon + TSP (triangle=start, square=end)",
                CAVEAT])
    cv2.imwrite(str(REP / "p7_overlay_pass1_coverage.png"), img)

    # --- overlay 2: predicted pass_01 plan on the pass_00 end frame
    img = last["pass_00"][:, :, ::-1].copy()
    val, known, _, _ = _field_for("pass_00", cells)
    flag = np.where(known, val > TAU_DEFAULT, True)
    img = draw_cells(img, M, cells[~flag], (120, 120, 120), alpha=0.25)
    img = draw_cells(img, M, cells[flag & known], (60, 60, 230), alpha=0.5)
    if (~known).any():
        img = draw_cells(img, M, cells[~known], (200, 60, 200), alpha=0.5)
    doc2 = json.loads((OUTD / "waypoints_pred_pass_01.json").read_text())
    img = draw_plan(img, M, doc2)
    stamp(img, [f"predicted pass_01 plan from pass_00 labels (tau=0): "
                f"{doc2['stats']['n_waypoints']} waypoints, flagged area "
                f"{doc2['stats']['flagged_area_fraction']*100:.0f}%",
                "red = flagged (residual field > tau), magenta = unknown =>"
                " grind, gray = skipped",
                CAVEAT])
    cv2.imwrite(str(REP / "p7_overlay_pred_pass_01.png"), img)
    print("wrote p7_registration_qc.png, p7_overlay_pass1_coverage.png, "
          "p7_overlay_pred_pass_01.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
