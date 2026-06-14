#!/usr/bin/env python
"""ar_planner — full-coverage grinding planner with audio-based termination.

Scope (post-redirect; see archive_force_ar/ for the prior force-AR version and
why it was dropped). The full 12-pass go/no-go made the force-vibration label a
**well-powered negative** (rises with smoothing, +0.67; worse after
drive-conditioning, +0.77 — reports/03_go_no_go.md, 03b). There is **no
per-patch smoothing label** to drive a spatially-targeting planner. So this
builds what the data supports today:

  SPATIAL PLAN  — full coverage over the OBJECT EXTENT ONLY (no learned or
                  heuristic per-patch roughness mask; rung 1 proved
                  pre-contact observations carry no per-patch signal).
  TERMINATION   — the one data-driven part: a per-pass AUDIO progress scalar
                  (1-10 kHz contact-band power, the only modality that falls
                  as the plate smooths, corr -0.68; reports/03b) consumed via
                  a clean interface (audio_progress.py). Stop when it crosses
                  a threshold calibrated on the 12-pass progression. Falls
                  back to an operator pass-count if the shared layer's
                  drive-conditioning check (reports/03c Part A) comes back RED.

Object extent (`occupied_cells`): occupancy grid of the pass's contact cloud +
morphological closing + largest connected component, restricted to a per-pass
**adaptive canonical-plane z-band** (median ± max(2.5 mm, 1.5·robust σ)). The
band is per-pass because the contact sits at a different height each pass
(median z ranges -3 to +13 mm across the 12 — re-fixturing / unmeasured TCP
offset; reports/03 note 4) and spans a different thickness (robust σ 0-6 mm).
The band cuts off-surface transient excursions (the tool climbing the
fixturing clamps to z≈+10 mm) while staying proportional to each pass's real
contact spread; the largest connected component drops disconnected off-plate
moves. Documented limitation: without registered vision the extent is only the
*contacted* region and may still include sustained off-object contact on
passes whose contact genuinely spans a wide z-range (logged in
reports/shared_layer_issues.md).

Coverage geometry is the FROZEN approaches/geometric/pipeline/{segment,
coverage,waypoints} (cluster -> boustrophedon -> greedy TSP -> CONTRACT.md
JSON), imported verbatim read-only; the only glue is `_paths` (scores live on
grid cells here, not the raw cloud). Here the "cluster" is the whole occupied
extent, not thresholded rough regions, and the per-waypoint score is uniform.

Entry points:
  python planner.py coverage --pass pass_03      # one pass -> waypoint JSON
  python planner.py coverage-all                 # all 12 passes
  python planner.py terminate                     # audio termination replay
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.dont_write_bytecode = True  # never write __pycache__ into the frozen tree

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve()
APPROACH = HERE.parent
REPO = HERE.parents[2]
GEO = REPO / "approaches" / "geometric"

sys.path.insert(0, str(GEO))                 # frozen geometric pipeline
sys.path.insert(0, str(APPROACH))

from pipeline import cloud, coverage, segment, waypoints  # noqa: E402
import audio_progress                                     # noqa: E402

ZARR = str(REPO / "data" / "processed" / "surface_dataset.zarr")
OUT = APPROACH / "outputs"
CACHE = APPROACH / "cache"

PASSES = tuple(f"pass_{i:02d}" for i in range(12))

# ---- extent constants (provenance in reports/c1_coverage.md) ---------------
OCC_CELL = 0.005        # m, occupancy cell = half the 10 mm lane pitch
CLOSE_CELLS = 5         # closing structure (cells): fills gaps <= 2 cells (lane pitch)
ZBAND_FLOOR = 0.0025    # m, min half-band (degenerate near-flat passes)
ZBAND_K = 1.5           # x robust sigma; adaptive half-band = max(floor, k*sigma)
# DBSCAN on 5 mm grid cells (frozen segment.py defaults assume raw-cloud
# density; passed via existing args). min_samples=3: a chain-interior cell sees
# itself + 2 neighbours within eps. min_cluster=6 (>=1.5 cm^2): keeps the
# sparse passes (e.g. pass_05, ~7 cells) instead of demoting them to noise.
EPS_GRID = 0.0075
MIN_SAMPLES_GRID = 3
MIN_CLUSTER_CELLS = 6

# termination calibration (provenance in reports/c2_termination.md)
N_CALIB_SMOOTH = 3      # # of smoothest (last) VALID passes defining stop level
TERM_MARGIN = 1.0       # tau = mean(progress over last N_CALIB_SMOOTH) * margin
FALLBACK_PASS_COUNT = 8 # operator default if audio drive-conditioning is RED
# Contact-coverage gate (shared_issues #7): a pass may not trigger / calibrate
# termination unless its audio measurement has enough contact. pass_05 is a
# near-aborted pass (93 contact chunks vs 146-772 for the rest); 0.3*median
# (~108) isolates exactly pass_05 (next lowest is 146) — robust to the value
# anywhere in (93,146].
GATE_CHUNKS_FRAC = 0.3


# ---------------------------------------------------------------- extent mask
def occupied_cells(pts_obj: np.ndarray) -> tuple[np.ndarray, dict]:
    """Workpiece-extent cells (object metres, 2-D centres) + provenance dict.
    Adaptive canonical-plane z-band -> occupancy grid -> closing -> largest
    connected component. See module docstring."""
    z = pts_obj[:, 2]
    med = float(np.median(z))
    rsig = float(np.median(np.abs(z - med)) * 1.4826)
    band = max(ZBAND_FLOOR, ZBAND_K * rsig)
    onplane = np.abs(z - med) <= band
    uv = pts_obj[onplane, :2]
    lo = uv.min(axis=0) - CLOSE_CELLS * OCC_CELL
    ij = np.floor((uv - lo) / OCC_CELL).astype(np.int64)
    grid = np.zeros(ij.max(axis=0) + 1 + CLOSE_CELLS, dtype=bool)
    grid[ij[:, 0], ij[:, 1]] = True
    closed = ndimage.binary_closing(
        grid, structure=np.ones((CLOSE_CELLS, CLOSE_CELLS), bool)) | grid
    lab, n = ndimage.label(closed)
    if n > 1:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
        closed = lab == (1 + int(np.argmax(sizes)))
    cells = lo + (np.argwhere(closed) + 0.5) * OCC_CELL
    info = {"z_band_m": band, "z_median_m": med, "z_robust_sigma_m": rsig,
            "n_onplane_pts": int(onplane.sum()), "n_cells": int(len(cells))}
    return cells, info


# ------------------------------------------------------------ path generation
def _paths(centers: np.ndarray, seg: segment.Segmentation,
           surf_pts: np.ndarray) -> list[coverage.Waypoint]:
    """Glue around the frozen primitives: the frozen build_coverage assumes the
    score lives on the surface cloud itself; here scores live on grid cells, so
    cluster_path/order_clusters are called directly with identical semantics
    (cells carry a uniform score; the real cloud supplies height + normals)."""
    combined = np.ones(len(centers))
    tree_all_uv = cKDTree(surf_pts[:, :2])
    paths = {}
    for cid in range(seg.n_clusters):
        idx = np.where(seg.labels == cid)[0]
        paths[cid] = coverage.cluster_path(centers[idx], surf_pts, combined,
                                           idx, tree_all_uv, cid)
    start = surf_pts[:, :2].min(axis=0)
    ordered: list[coverage.Waypoint] = []
    for cid, rev in coverage.order_clusters(paths, start):
        p = paths[cid]
        ordered.extend(reversed(p) if rev else p)
    return ordered


# ----------------------------------------------------------------- coverage
def plan_coverage(pass_id: str, out_path: Path | None = None) -> dict:
    """Full-coverage waypoint plan over the object extent of `pass_id`.
    Mask = object extent only; uniform score (no roughness mask, per rung 1)."""
    pc = cloud.load_pass(pass_id, ZARR)
    centers, info = occupied_cells(pc.pts_obj)
    cells3 = np.column_stack([centers, np.zeros(len(centers))])
    seg = segment.segment(cells3, np.ones(len(centers)), tau=0.0, eps=EPS_GRID,
                          min_samples=MIN_SAMPLES_GRID,
                          min_cluster_pts=MIN_CLUSTER_CELLS)
    wps = _paths(centers, seg, pc.pts_obj)
    doc = waypoints.build_document(
        wps, pc.frame, pass_id, pc.session, 0.0, seg.n_clusters,
        waypoints.flagged_area_fraction(cells3, seg.labels))
    doc["approach"] = "ar_planner"
    doc["roughness"]["definition"] = (
        "full coverage: uniform score 1.0 over the object extent (per-pass "
        "adaptive z-band occupancy grid + closing + largest connected "
        "component); NO roughness mask — no per-patch smoothing label exists "
        "(force is a well-powered negative; reports/03)")
    doc["roughness"]["units"] = "dimensionless (uniform 1.0)"
    doc["stats"]["extent"] = info
    if out_path:
        waypoints.write(doc, str(out_path))
    return doc


def plan_all() -> list[dict]:
    OUT.mkdir(exist_ok=True)
    docs = []
    for p in PASSES:
        doc = plan_coverage(p, OUT / f"waypoints_{p}.json")
        s = doc["stats"]
        docs.append(doc)
        print(f"{p}: wp={s['n_waypoints']:3d} clusters={s['n_clusters']} "
              f"cells={s['extent']['n_cells']:3d} "
              f"zband=±{s['extent']['z_band_m']*1000:.1f}mm")
    return docs


# --------------------------------------------------------------- termination
def _valid_mask(ap) -> np.ndarray:
    """Contact-coverage gate (shared_issues #7): True where a pass has enough
    contact audio to be a trustworthy measurement. All-valid if no chunk
    counts are exposed."""
    if not ap.n_chunks:
        return np.ones(len(PASSES), bool)
    nc = np.array([ap.n_chunks[p] for p in PASSES], float)
    return nc >= GATE_CHUNKS_FRAC * np.median(nc)


def _trigger(sig, valid, tau):
    """First-crossing and sustained trigger over VALID passes only (invalid
    passes can neither trigger nor break a sustained run)."""
    idx = [int(k) for k in np.where(valid)[0]]
    first = next((k for k in idx if sig[k] <= tau), None)
    sustained = next((k for k in idx
                      if all(sig[j] <= tau for j in idx if j >= k)), None)
    return first, sustained


def termination_replay(tau: float | None = None) -> dict:
    """Replay audio progress across passes 0-11 and report where termination
    would trigger. Consumes the audio scalar via the clean interface; applies
    the contact-coverage gate; if the shared layer's drive-conditioning verdict
    (03c Part A) is RED, falls back to an operator pass-count."""
    ap = audio_progress.load_progress()
    sig = np.array([ap.values[p] for p in PASSES], float)  # lower = smoother
    valid = _valid_mask(ap)
    excluded = [PASSES[k] for k in range(len(PASSES)) if not valid[k]]

    # fallback path: drive-conditioning failed -> pass-count rule
    if not ap.usable:
        return {
            "mode": "fallback_pass_count",
            "reason": ap.note,
            "fallback_pass_count": FALLBACK_PASS_COUNT,
            "trigger_pass_index": FALLBACK_PASS_COUNT,
            "audio_source": ap.source,
            "WARNING": "audio drive-conditioning RED — termination is an "
                       "operator-specified pass count, not data-driven",
        }

    # calibrate stop level on the smoothest (last) VALID passes
    vidx = np.where(valid)[0]
    if tau is None:
        tau = float(np.mean(sig[vidx[-N_CALIB_SMOOTH:]]) * TERM_MARGIN)
    first, sustained = _trigger(sig, valid, tau)
    return {
        "mode": "audio_threshold",
        "audio_source": ap.source,
        "drive_conditioned": ap.drive_conditioned,
        "signal_name": ap.name,
        "lower_is_smoother": True,
        "per_pass_signal": {p: float(v) for p, v in zip(PASSES, sig)},
        "n_chunks": ap.n_chunks,
        "gate_excluded_passes": excluded,
        "gate_min_chunks": float(GATE_CHUNKS_FRAC
                                 * np.median([ap.n_chunks[p] for p in PASSES]))
        if ap.n_chunks else None,
        "trend_corr_with_pass": ap.trend_corr,
        "tau": tau,
        "n_calib_smooth": N_CALIB_SMOOTH,
        "first_trigger_pass_index": first,
        "sustained_trigger_pass_index": sustained,
        "note": ap.note,
    }


def termination_sensitivity() -> dict:
    """Trigger pass vs threshold, over a tau sweep, with the gate applied."""
    ap = audio_progress.load_progress()
    sig = np.array([ap.values[p] for p in PASSES], float)
    valid = _valid_mask(ap)
    lo, hi = float(sig.min()), float(sig.max())
    rows = []
    for frac in np.linspace(0, 1, 21):
        tau = lo + frac * (hi - lo)
        first, sustained = _trigger(sig, valid, tau)
        rows.append({"tau": tau, "first_trigger": first,
                     "sustained_trigger": sustained})
    return {"signal": sig.tolist(), "valid": valid.tolist(),
            "usable": ap.usable, "sweep": rows}


# ----------------------------------------------------------------- entrypoint
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("coverage")
    c.add_argument("--pass", dest="pass_id", required=True, choices=PASSES)
    c.add_argument("--out", default=None)
    sub.add_parser("coverage-all")
    sub.add_parser("terminate")
    a = ap.parse_args()
    if a.cmd == "coverage":
        OUT.mkdir(exist_ok=True)
        out = Path(a.out) if a.out else OUT / f"waypoints_{a.pass_id}.json"
        doc = plan_coverage(a.pass_id, out)
        print(json.dumps(doc["stats"], indent=1))
    elif a.cmd == "coverage-all":
        plan_all()
    else:
        print(json.dumps(termination_replay(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
