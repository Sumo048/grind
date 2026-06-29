#!/usr/bin/env python
"""ar_planner C4 — validate the provided camera extrinsic + recover the missing
TCP->disc offset, so planner output can be projected onto the color image.

Inputs (provided externally + from the frozen layer):
  - color intrinsics K, distortion D  (/cam_watch/color/camera_info)
  - TWO candidate 4x4 extrinsics that differ by an X/Y axis swap; exactly one
    is correct.
  - per-pass TCP cloud (zarr tip_xyz, ur20_base) and color frames.

Steps:
  1. Pick the correct candidate + direction: project each pass's TCP cloud and
     keep the one that lands in front of the camera and in-frame.
  2. The recorded TCP is the controller tool-ref, NOT the disc contact (the
     unmeasured flange->tooltip offset, CONTRACT tcp_offset_provided=false):
     projected TCP lands on the grinder body, ~tool-length above the disc. So
     recover a constant base-frame TCP->disc offset `t` by matching the
     projected disc (TCP + t) to the auto-detected LED-glow contact across all
     during-contact frames of the cleanest-glow passes (8/10/11), applied to all 12.
  3. Write cache/camera_projection.json (K, D, T_cam_base, offset, residual,
     which candidate) for viz_coverage.py.

This is a real projection (no manual 2D image fit). The offset is a base-frame
approximation of a tool-frame constant (the wrist rotates slightly during a
pass), so a few-cm reprojection residual remains; reported, not hidden.
CPU, <=4 threads.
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
import zarr
from scipy.optimize import least_squares

HERE = Path(__file__).resolve()
APPROACH = HERE.parents[1]
REPO = APPROACH.parents[1]
sys.path.insert(0, str(REPO / "src"))
from grind.io_mcap import read_images  # noqa: E402

ZARR = str(REPO / "data" / "processed" / "surface_dataset.zarr")
EPOCHS = REPO / "data" / "processed" / "03c_audio_cache" / "epochs.json"
OUT = APPROACH / "cache" / "camera_projection.json"
COLOR = "/cam_watch/color/image_raw"

K = np.array([[645.881, 0, 640.348], [0, 645.368, 354.805], [0, 0, 1]])
D = np.array([-0.054655518, 0.060662132, 0.000688734, 0.000263121, -0.019999813])
# Two provided candidates (X/Y axes swapped); exactly one is correct.
CAND = {
    "A": np.array([[-0.99226, 0.06481, -0.10595, -0.9323],
                   [0.12354, 0.42673, -0.8959, 0.94904],
                   [-0.01285, -0.90206, -0.43143, 0.42816],
                   [0, 0, 0, 1]]),
    "B": np.array([[-0.10595, 0.99226, -0.06481, -0.9323],
                   [-0.8959, -0.12354, -0.42673, 0.94904],
                   [-0.43143, 0.01285, 0.90206, 0.42816],
                   [0, 0, 0, 1]]),
}
# Offset is ONE physical constant; recover it from the cleanest-glow passes
# (8/10/11: clear during-contact frames) and apply to all 12. Fitting over all
# 12 is noisier (many frames' glow blob is occluded / competes with other blue)
# and degrades the fit (226 px vs 64 px), so the subset is used deliberately.
OFFSET_PASSES = [8, 10, 11]


def project(Tcb, base_xyz):
    pc = (Tcb @ np.c_[base_xyz, np.ones(len(base_xyz))].T).T[:, :3]
    px, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    return px.reshape(-1, 2), pc[:, 2]


def pick_candidate(root):
    base = np.asarray(root["pass_08"]["tip_xyz"])
    best = None
    for name, M in CAND.items():
        for tag, T in [(f"{name}", M), (f"{name}_inv", np.linalg.inv(M))]:
            px, z = project(T, base)
            front = (z > 0.01).mean()
            inb = ((px[:, 0] >= 0) & (px[:, 0] < 1280)
                   & (px[:, 1] >= 0) & (px[:, 1] < 720)).mean()
            print(f"  {tag:6} front={front:.2f} inbounds={inb:.2f}")
            if front > 0.99 and inb > 0.99 and (best is None or inb > best[2]):
                best = (tag, T, inb)
    return best


def glow_bottom(img, near):
    hsv = cv2.cvtColor(img[:, :, ::-1], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = ((h > 90) & (h < 130) & (s > 90) & (v > 110)).astype(np.uint8)
    nn, lab, st, ce = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, nn):
        if st[i, cv2.CC_STAT_AREA] < 400:
            continue
        if np.hypot(*(ce[i] - near)) < 300 and (best is None or st[i, cv2.CC_STAT_AREA] > best[1]):
            ys = np.where(lab == i)[0]
            best = (np.array([ce[i][0], np.percentile(ys, 95)]), st[i, cv2.CC_STAT_AREA])
    return None if best is None else best[0]


def recover_offset(root, Tcb):
    ep = json.loads(EPOCHS.read_text())
    obs = []
    for pi in OFFSET_PASSES:
        p = f"pass_{pi:02d}"
        ses = root[p].attrs["session"]
        jt0 = ep[ses]
        ims = read_images(REPO / "rosbags" / ses, COLOR)
        ct = (ims.log_t - jt0) / 1e9
        zt = np.asarray(root[p]["t"])
        base = np.asarray(root[p]["tip_xyz"])
        for fi in range(len(ct)):
            if not (zt.min() < ct[fi] < zt.max()):
                continue
            j = np.searchsorted(zt, ct[fi])
            if j <= 0 or j >= len(zt) or min(abs(zt[j - 1] - ct[fi]), abs(zt[j] - ct[fi])) > 0.25:
                continue
            tcp = np.array([np.interp(ct[fi], zt, base[:, k]) for k in range(3)])
            g = glow_bottom(ims.images[fi], project(Tcb, tcp[None])[0][0])
            if g is not None:
                obs.append((tcp, g))

    def res(t):
        e = []
        for tcp, g in obs:
            e.extend(project(Tcb, (tcp + t)[None])[0][0] - g)
        return np.array(e)
    sol = least_squares(res, [0, 0, 0], method="lm")
    r = res(sol.x).reshape(-1, 2)
    err = np.hypot(r[:, 0], r[:, 1])
    return sol.x, len(obs), float(np.median(err)), float(np.percentile(err, 90))


def main():
    root = zarr.open_group(ZARR, mode="r")
    print("1. candidate selection (project pass_08 TCP):")
    tag, T, _ = pick_candidate(root)
    print(f"   -> correct: {tag}")
    print("2. recover TCP->disc offset from LED glow:")
    t, n, med, p90 = recover_offset(root, T)
    print(f"   offset(base,mm)={np.round(t*1000,1)} |t|={np.linalg.norm(t)*1000:.0f}mm  "
          f"n={n}  reproj median={med:.1f}px p90={p90:.1f}px")
    OUT.write_text(json.dumps({
        "K": K.tolist(), "D": D.tolist(),
        "which_candidate": tag, "candidate_A_is_correct": tag.startswith("A"),
        "T_cam_base": T.tolist(),
        "tcp_to_disc_offset_base_m": t.tolist(),
        "offset_norm_mm": float(np.linalg.norm(t) * 1000),
        "n_glow_obs": n, "reproj_median_px": med, "reproj_p90_px": p90,
        "note": ("real projection (extrinsic+intrinsic); TCP->disc offset is a "
                 "base-frame approximation of a tool-frame constant, recovered "
                 "from LED-glow contact across frames; few-cm residual remains. "
                 "Candidate B fails entirely (points behind camera / out of "
                 "frame).")}, indent=1))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
