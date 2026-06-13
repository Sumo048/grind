#!/usr/bin/env python
"""Phase 2 entry point: build data/processed/surface_dataset.zarr.

For each usable session (default: the 3 with mcaps):
  1. extract raw streams (wrench, joints, ee_pose/twist, sparse images)
  2. UR20 FK -> grinder-tooltip pose, resampled to the 500 Hz force grid
  3. detect contact segments
  4. per-grid-sample roughness features
  5. project tooltip contact points onto the canonical surface (built from the
     first usable pass) and aggregate per (pass, patch)
  6. write a zarr group per pass + the canonical-surface group + sparse
     pre-contact vision observations

Resumable: a pass whose zarr group already exists is skipped unless --force.
Streaming extraction keeps RAM modest. Schema documented in reports/02_schema.md.

Usage:
    .venv/bin/python scripts/02_build_dataset.py [--sessions a b c] [--force]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml
import zarr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from grind.contact import detect_contact, resample_to_grid  # noqa: E402
from grind.features import compute_features  # noqa: E402
from grind.fk import fk_flange_batch, resample_pose  # noqa: E402
from grind import io_mcap as io  # noqa: E402
from grind.surface import (aggregate_patches, fit_canonical,  # noqa: E402
                           quadric_residual)

def discover_usable(audit_dir: Path = REPO / "data/processed/audit") -> list[str]:
    """All sessions verdicted other than 'unusable', ordered by start time.

    Start-time order == grinding pass index (rough pass #1 -> smooth pass #N).
    Falls back to the original 3 late passes if no audit JSONs are present.
    """
    import json
    recs = []
    for f in sorted(audit_dir.glob("grinding_*.json")):
        r = json.loads(f.read_text())
        if r.get("verdict") != "unusable" and r.get("mcap_files"):
            recs.append((r.get("observed_start_ns", 0), r["session"]))
    return [s for _, s in sorted(recs)] or [
        "grinding_20260605_155816", "grinding_20260605_155855", "grinding_20260605_160103"]


USABLE_DEFAULT = discover_usable()

VISION_TOPICS = {
    "color": "/cam_watch/color/image_raw",
    "infra1": "/cam_watch/infra1/image_rect_raw",
    "infra2": "/cam_watch/infra2/image_rect_raw",
    "thermal": "/thermal/image_raw",
}


def tooltip_points(session_dir: Path, tcp_xyz: np.ndarray, fs: float):
    """FK -> tooltip position (UR base frame) on the force grid, plus feed speed.

    Returns dict with grid time, tooltip xyz (n,3), feed (n,) and the joint grid.
    """
    J = io.read_joints(session_dir)
    T_flange = fk_flange_batch(J.q)              # (m,4,4) base<-flange
    tip_flange = T_flange[:, :3, :3] @ tcp_xyz + T_flange[:, :3, 3]  # (m,3)
    # resample tooltip position onto the force grid by interpolating per axis
    W = io.read_wrench(session_dir)
    t_grid, tip = resample_to_grid(J.log_t, tip_flange, fs)
    # feed speed from ee_twist (already a velocity); fall back to tooltip diff
    Tw = io.read_twist(session_dir)
    feed_src = np.linalg.norm(Tw.linear, axis=1)
    _, feed = resample_to_grid(Tw.log_t, feed_src, fs)
    # align lengths to the wrench grid
    return t_grid, tip, feed, W


def build_pass(session_dir: Path, cfg: dict, tcp_xyz: np.ndarray,
               surf, root: zarr.Group, pass_name: str) -> dict:
    fs = cfg["rate_hz"]
    t_grid, tip, feed, W = tooltip_points(session_dir, tcp_xyz, fs)
    cs = detect_contact(W.log_t, W.wrench, cfg)

    # align all grids to the shortest common length (resampling can differ by 1)
    n = min(len(cs.t_grid), len(tip), len(feed), len(cs.fmag))
    sl = slice(0, n)
    tip, feed = tip[sl], feed[sl]
    _, F = resample_to_grid(W.log_t, W.wrench[:, :3], fs)
    F, fmag = F[sl], cs.fmag[sl]
    mask = cs.mask[sl]

    feats = compute_features(fmag, F, feed, fs, cfg["features"])

    # contact-only samples
    ci = np.where(mask)[0]
    tip_c = tip[ci]
    pid = surf.patch_ids(tip_c)
    height = surf.to_height(tip_c)
    patches = aggregate_patches(
        pid, height,
        {"roughness": feats.roughness[ci], "vib_power": feats.vib_power[ci],
         "hf_var": feats.hf_var[ci], "feed": feats.feed_speed[ci],
         "normal_force": feats.normal_force[ci],
         "unstable": feats.unstable_norm[ci].astype(float)},
    )

    # ---- write per-pass zarr group ----
    g = root.require_group(pass_name)
    g.attrs["session"] = session_dir.name
    g.attrs["n_grid"] = int(n)
    g.attrs["contact_fraction"] = float(mask.mean())
    g.attrs["gravity_level_n"] = float(cs.gravity_level_n)
    g.attrs["n_contact_segments"] = len(cs.segments)

    # per-sample contact arrays (compact: only contact samples)
    for key, arr in [("t", t_grid[sl][ci]), ("tip_xyz", tip_c),
                     ("roughness", feats.roughness[ci]), ("vib_power", feats.vib_power[ci]),
                     ("hf_var", feats.hf_var[ci]), ("feed", feats.feed_speed[ci]),
                     ("normal_force", feats.normal_force[ci]),
                     ("fmag", fmag[ci]), ("unstable", feats.unstable_norm[ci])]:
        g.create_array(key, data=np.asarray(arr), overwrite=True)

    # per-patch table
    if patches:
        keys = sorted(patches)
        iu = np.array([k[0] for k in keys]); iv = np.array([k[1] for k in keys])
        def col(name): return np.array([patches[k][name] for k in keys])
        pg = g.require_group("patches")
        pg.create_array("iu", data=iu, overwrite=True)
        pg.create_array("iv", data=iv, overwrite=True)
        for name in ["n", "height_mean", "height_std", "roughness_mean", "roughness_median",
                     "vib_power_mean", "hf_var_mean", "feed_mean", "normal_force_mean",
                     "unstable_mean"]:
            pg.create_array(name, data=col(name), overwrite=True)

    # ---- sparse pre-contact vision observations ----
    vg = g.require_group("vision")
    for vname, topic in VISION_TOPICS.items():
        ims = io.read_images(session_dir, topic)
        if ims is None:
            continue
        og = vg.require_group(vname)
        og.create_array("log_t", data=ims.log_t, overwrite=True)
        og.create_array("images", data=ims.images, overwrite=True,
                        chunks=(1, *ims.images.shape[1:]))
        og.attrs["encoding"] = ims.encoding
        og.attrs["frame_id"] = ims.frame_id
        og.attrs["registered_to_robot"] = False     # external unregistered sensor

    return {
        "pass": pass_name, "session": session_dir.name,
        "contact_fraction": float(mask.mean()),
        "n_contact_segments": len(cs.segments),
        "n_patches": len(patches),
        "gravity_level_n": float(cs.gravity_level_n),
        "geom_quadric_resid_m": quadric_residual(tip_c, surf),
        "tip_bbox_m": [float(x) for x in (tip_c.max(0) - tip_c.min(0))] if len(tip_c) else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag-root", type=Path, default=REPO / "rosbags")
    ap.add_argument("--sessions", nargs="*", default=USABLE_DEFAULT)
    ap.add_argument("--out", type=Path, default=REPO / "data/processed/surface_dataset.zarr")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(REPO / "logs/02_build.log")])
    log = logging.getLogger("build")

    cfg = yaml.safe_load(open(REPO / "configs/extract.yaml"))
    cfg["rate_hz"] = cfg["resample"]["rate_hz"]
    robot = yaml.safe_load(open(REPO / "configs/robot.yaml"))
    tcp_xyz = np.array(robot["tcp_offset"]["xyz_m"], dtype=float)
    log.info("TCP offset applied (flange->tooltip xyz): %s  provided=%s",
             tcp_xyz, robot["tcp_offset"]["provided"])

    root = zarr.open_group(str(args.out), mode="a")
    root.attrs["tcp_offset_xyz_m"] = tcp_xyz.tolist()
    root.attrs["tcp_offset_provided"] = robot["tcp_offset"]["provided"]
    root.attrs["surface_frame"] = cfg["surface"]["frame"]
    root.attrs["patch_m"] = cfg["surface"]["patch_m"]

    sessions = [args.bag_root / s for s in args.sessions]

    # ---- canonical surface from the FIRST usable pass ----
    first = sessions[0]
    if "canonical" not in root or args.force:
        log.info("fitting canonical surface from %s", first.name)
        _, tip0, _, W0 = tooltip_points(first, tcp_xyz, cfg["rate_hz"])
        cs0 = detect_contact(W0.log_t, W0.wrench, cfg)
        n0 = min(len(tip0), len(cs0.mask))
        contact_pts = tip0[:n0][cs0.mask[:n0]]
        surf = fit_canonical(contact_pts, cfg["surface"]["patch_m"])
        cg = root.require_group("canonical")
        cg.attrs.update({
            "built_from": first.name,
            "origin": surf.origin.tolist(), "u_axis": surf.u_axis.tolist(),
            "v_axis": surf.v_axis.tolist(), "normal": surf.normal.tolist(),
            "patch_m": surf.patch_m, "uv_min": surf.uv_min.tolist(),
        })
    else:
        a = root["canonical"].attrs
        from grind.surface import CanonicalSurface
        surf = CanonicalSurface(np.array(a["origin"]), np.array(a["u_axis"]),
                                np.array(a["v_axis"]), np.array(a["normal"]),
                                a["patch_m"], np.array(a["uv_min"]))

    summaries = []
    for i, sd in enumerate(sessions):
        pass_name = f"pass_{i:02d}"
        if pass_name in root and "patches" in root[pass_name] and not args.force:
            log.info("[skip] %s (%s) already built", pass_name, sd.name)
            summaries.append({"pass": pass_name, "session": sd.name, "skipped": True})
            continue
        t0 = time.time()
        log.info("[build] %s <- %s", pass_name, sd.name)
        s = build_pass(sd, cfg, tcp_xyz, surf, root, pass_name)
        log.info("[done] %s contact=%.2f patches=%d (%.1fs)",
                 pass_name, s["contact_fraction"], s["n_patches"], time.time() - t0)
        summaries.append(s)

    (REPO / "data/processed").mkdir(parents=True, exist_ok=True)
    with open(REPO / "data/processed/02_build_summary.json", "w") as f:
        json.dump(summaries, f, indent=1)
    log.info("wrote build summary; zarr at %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
