#!/usr/bin/env python
"""ar_planner Phase 4 — autoregressive grinding planner (offline replay only).

Context: reports/p3_persistence_validation.md returned verdict RED — the
cross-pass persistence signal decomposes into stationary operator artifacts.
This planner is built AFTER that verdict, as an explicitly instructed offline
replay exercise, honoring every constraint the validation imposed:

  C1 (p3 §2b)  De-confounding: per-patch labels are residualized against the
               drive covariates that explain the persistence — log normal
               force, dwell, log feed — plus the strip/edge stratum (iv>0).
               The §3 finding that the 2-exponent per-sample drive model
               under-corrects (no dwell term) is why dwell is included here.
  C2 (p3 §4)   Field interpolation: Gaussian kernel bandwidth 10 mm (the
               along-strip lag-1 decorrelation scale). NO field is predicted
               beyond 20 mm (2 patches) of a measurement — those cells are
               "unknown" and are treated as GRIND, not skip.
  C3 (p3 §6)   Termination: absolute label thresholds cannot separate first
               from last pass (AUC 0.62, threshold acc 0.61–0.63), so
               termination is implemented as RELATIVE improvement of the
               predicted field vs the pass-1 field, and flagged as
               uncalibratable in absolute terms.
  C4 (p3 §5)   No controllability evidence exists; no material-removal
               simulation is performed anywhere.
  Rung-1       Pass-1 planning uses an object-extent mask ONLY (occupancy
               grid of the pass_00 cloud + morphological closing); no learned
               or heuristic roughness mask — pre-contact observations carry
               no roughness signal (force_supervised phase 1).

Reuse: cluster → boustrophedon → TSP → contract JSON comes VERBATIM from the
frozen approaches/geometric/pipeline/{segment,coverage,waypoints,cloud}.py
(imported read-only, with sys.dont_write_bytecode so the frozen tree is not
touched). Grid-adapted DBSCAN parameters are passed through the existing
function arguments; nothing is reimplemented.

Entry points:
  python planner.py pass1                      # cold-start full coverage
  python planner.py passk --prev pass_00       # plan pass k from pass k-1
  python planner.py terminate --prev pass_01   # relative-improvement status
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
sys.path.insert(0, str(APPROACH / "scripts"))

from pipeline import cloud, coverage, segment, waypoints  # noqa: E402
from p3_validate import effort_features                   # noqa: E402

ZARR = str(REPO / "data" / "processed" / "surface_dataset.zarr")
FS_CACHE = REPO / "approaches" / "force_supervised" / "cache"
OUT = APPROACH / "outputs"

PASSES = ("pass_00", "pass_01", "pass_02")

# ---- constants (provenance in reports/p4_planner.md) -----------------------
OCC_CELL = 0.005        # m, occupancy cell = half the 10 mm lane pitch
KERNEL_BW = 0.010       # m, C2: along-strip lag-1 decorrelation (p3 §4)
SUPPORT_RADIUS = 0.020  # m, C2: no field beyond 2 patches of a measurement
TAU_DEFAULT = 0.0       # residual > 0 = rougher than the drive model expects
TERM_REL_IMPROVE = 0.9  # arbitrary placeholder; C3: not calibratable on this data
# DBSCAN parameters adapted to 5 mm grid-cell inputs (segment.py defaults
# assume raw-cloud density; both are passed via existing arguments). The
# cloud reduces to 1-2 cell wide chains: a chain-interior cell sees itself +
# 2 neighbors within eps, so min_samples=3 keeps chains, 4 would erase them.
EPS_GRID = 0.0075
MIN_SAMPLES_GRID = 3
MIN_CLUSTER_CELLS = 10
CLOSE_CELLS = 5         # closing structure (cells): fills gaps <= 2 cells
                        # (10 mm = one lane pitch, within tool reach)
Z_BAND = 0.0025         # m, |z - canonical plane| kept as workpiece surface
                        # ~1.4 robust sigma. Tight enough that the residual
                        # lower tail of the transit arc is excluded too: at
                        # 3 mm the tail (v up to -7 mm) re-enters the largest
                        # component and tilts the seam's PCA, collapsing the
                        # boustrophedon to one diagonal lane (cov 52%); at
                        # 2.5 mm the extent is a clean 10 mm-wide horizontal
                        # seam, full coverage. (see occupied_cells docstring +
                        # reports/p4_planner.md)


# ---------------------------------------------------------------- extent mask
def occupied_cells(pts_obj: np.ndarray) -> np.ndarray:
    """Workpiece-extent mask from the contact cloud, in three steps:

    1. **Canonical-plane z-band.** The raw TCP contact cloud is NOT the
       workpiece face — it conflates grinding the seam (z~0, the canonical
       plane is the fitted mean plane of this cloud) with tool transit that
       climbs the fixturing clamps (z up to +10 mm) and drops off the plate
       edge (z down to -5 mm). Those off-surface excursions are not grind
       targets, so keep only |z - median z| <= Z_BAND (2.5 mm ~ 1.4 robust
       sigma): keeps the planar seam, cuts the clamp arc, the edge drop-off,
       and the arc's near-plane lower tail (which would otherwise tilt the
       seam PCA and collapse the boustrophedon; see Z_BAND comment).
    2. **Occupancy grid + closing** at OCC_CELL with a CLOSE_CELLS-square
       structure (fills gaps up to 2 cells = one 10 mm lane pitch). Chosen
       over an alpha shape: anisotropic lane bundle, reuses the cell paradigm
       of segment.occupied_area_m2, no new dependency. Grid padded so closing
       cannot clip the boundary.
    3. **Largest connected component.** Off-plate transit (e.g. the left
       repositioning excursion) survives the z-band but is spatially
       disconnected from the seam; keep only the largest 4-connected region.

    Without registered vision this is the best observable proxy for the
    workpiece: it recovers the *contacted grind region*, which still
    underestimates the true plate face (only the seam was contacted). See
    reports/p4_planner.md.
    """
    z = pts_obj[:, 2]
    onplane = np.abs(z - np.median(z)) <= Z_BAND
    uv = pts_obj[onplane, :2]
    lo = uv.min(axis=0) - CLOSE_CELLS * OCC_CELL
    ij = np.floor((uv - lo) / OCC_CELL).astype(np.int64)
    grid = np.zeros(ij.max(axis=0) + 1 + CLOSE_CELLS, dtype=bool)
    grid[ij[:, 0], ij[:, 1]] = True
    closed = ndimage.binary_closing(
        grid, structure=np.ones((CLOSE_CELLS, CLOSE_CELLS), bool))
    closed |= grid
    lab, n = ndimage.label(closed)
    if n > 1:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
        closed = lab == (1 + int(np.argmax(sizes)))
    cells = np.argwhere(closed)
    return lo + (cells + 0.5) * OCC_CELL


# ------------------------------------------------------------- de-confounding
def patch_table(pass_id: str) -> dict:
    """Per-patch label + drive covariates (C1 set: log nf, dwell, log feed)
    from the frozen force_supervised caches. Patches with <3 contact samples
    (effort_features returns None) are dropped and counted."""
    inv = json.loads((FS_CACHE / "phase0_inventory.json").read_text())
    s = np.load(FS_CACHE / f"samples_{pass_id}.npz")
    samples = {k: s[k] for k in s.files}
    rows = inv["patch_rows"][pass_id]
    out = {k: [] for k in ("iu", "iv", "y", "log_nf", "dwell", "log_feed")}
    n_skipped = 0
    for r in rows:
        f = effort_features(samples, r["iu"], r["iv"])
        if f is None:
            n_skipped += 1
            continue
        out["iu"].append(r["iu"])
        out["iv"].append(r["iv"])
        out["y"].append(r["log_vib_mean"])
        out["log_nf"].append(np.log(max(f["mean_nf"], 1e-6)))
        out["dwell"].append(f["dwell_s"])
        out["log_feed"].append(np.log(max(r["feed_mean"], 1e-6)))
    t = {k: np.asarray(v, float) for k, v in out.items()}
    t["n_skipped"] = n_skipped
    return t


def _design(t: dict, edge: bool) -> np.ndarray:
    cols = [t["log_nf"], t["dwell"], t["log_feed"]]
    if edge:
        cols.append((t["iv"] > 0).astype(float))
    cols.append(np.ones(len(t["y"])))
    return np.column_stack(cols)


def fit_deconfound(t: dict) -> dict:
    """OLS of patch label on the C1 covariate set (+ edge stratum dummy when
    both strata are present). Returns coefficients + residuals."""
    edge = bool((t["iv"] > 0).any()) and bool((t["iv"] == 0).any())
    A = _design(t, edge)
    coef, *_ = np.linalg.lstsq(A, t["y"], rcond=None)
    resid = t["y"] - A @ coef
    return {"coef": coef, "edge": edge, "resid": resid,
            "r2_fit": float(1 - np.var(resid) / np.var(t["y"]))}


def apply_deconfound(model: dict, t: dict) -> np.ndarray:
    """Residualize another pass's patch labels with an already-fitted drive
    model (no refitting on the target pass — replay-honest)."""
    return t["y"] - _design(t, model["edge"]) @ model["coef"]


# ---------------------------------------------------------------- field model
def kernel_field(query_uv: np.ndarray, src_uv: np.ndarray, src_val: np.ndarray,
                 bw: float = KERNEL_BW,
                 support: float = SUPPORT_RADIUS) -> tuple[np.ndarray, np.ndarray]:
    """Nadaraya–Watson Gaussian-kernel field (C2). Returns (value, known):
    known=False where the nearest measurement is farther than `support` —
    there the field has no data support (p3 §4) and value is NaN."""
    d2 = ((query_uv[:, None, :] - src_uv[None, :, :]) ** 2).sum(axis=2)
    w = np.exp(-0.5 * d2 / bw ** 2)
    den = w.sum(axis=1)
    val = np.where(den > 0, w @ src_val / np.maximum(den, 1e-300), np.nan)
    known = np.sqrt(d2.min(axis=1)) <= support
    val[~known] = np.nan
    return val, known


def patch_centers_uv(frame: cloud.ObjectFrame, iu: np.ndarray,
                     iv: np.ndarray) -> np.ndarray:
    return frame.uv_min + (np.column_stack([iu, iv]) + 0.5) * frame.patch_m


# ------------------------------------------------------------ path generation
def _paths(centers: np.ndarray, combined: np.ndarray, seg: segment.Segmentation,
           surf_pts: np.ndarray) -> list[coverage.Waypoint]:
    """Glue around the frozen primitives: coverage.build_coverage assumes the
    score lives on the surface cloud itself; here scores live on grid cells,
    so cluster_path/order_clusters are called directly with the same
    semantics (cells carry scores; the real cloud provides height/normals)."""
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


def _document(wps, frame, source_pass, session, tau, n_clusters,
              cells3, labels, definition, units):
    doc = waypoints.build_document(
        wps, frame, source_pass, session, tau, n_clusters,
        waypoints.flagged_area_fraction(cells3, labels))
    doc["approach"] = "ar_planner"
    doc["roughness"]["definition"] = definition
    doc["roughness"]["units"] = units
    return doc


# ----------------------------------------------------------------- entrypoints
def plan_pass1(out_path: Path | None = None) -> dict:
    """Cold start: full coverage of the object extent. Mask = occupancy grid
    of the pass_00 cloud + closing, nothing else (rung-1: pre-contact
    observations carry no roughness signal, so no roughness mask exists)."""
    pc = cloud.load_pass("pass_00", ZARR)
    centers = occupied_cells(pc.pts_obj)
    cells3 = np.column_stack([centers, np.zeros(len(centers))])
    combined = np.ones(len(centers))
    seg = segment.segment(cells3, combined, tau=0.0, eps=EPS_GRID,
                          min_samples=MIN_SAMPLES_GRID,
                          min_cluster_pts=MIN_CLUSTER_CELLS)
    wps = _paths(centers, combined, seg, pc.pts_obj)
    doc = _document(
        wps, pc.frame, "pass_00", pc.session, 0.0, seg.n_clusters, cells3,
        seg.labels,
        definition=("pass-1 cold start: uniform score 1.0 over the object "
                    "extent (occupancy grid of the pass_00 contact cloud, "
                    "3x3 morphological closing); no roughness estimate exists "
                    "before first contact (see ar_planner reports)"),
        units="dimensionless (uniform 1.0)")
    if out_path:
        waypoints.write(doc, str(out_path))
    return doc


def _field_for(prev_pass: str, query_uv: np.ndarray):
    """De-confounded residual field of pass `prev_pass` evaluated at query_uv."""
    t = patch_table(prev_pass)
    model = fit_deconfound(t)
    frame = cloud.load_frame(__import__("zarr").open_group(ZARR, mode="r"))
    src_uv = patch_centers_uv(frame, t["iu"], t["iv"])
    val, known = kernel_field(query_uv, src_uv, model["resid"])
    return val, known, t, model


def plan_passk(prev_pass: str, tau: float = TAU_DEFAULT,
               out_path: Path | None = None) -> dict:
    """Pass k from pass k-1 labels: de-confound (C1) -> kernel field (C2) ->
    threshold tau, unknown cells forced to GRIND -> frozen cluster/coverage/
    contract pipeline. Surface extent = union of all clouds seen so far."""
    k_prev = PASSES.index(prev_pass)
    clouds = [cloud.load_pass(p, ZARR) for p in PASSES[:k_prev + 1]]
    surf_pts = np.concatenate([c.pts_obj for c in clouds])
    frame, session = clouds[-1].frame, clouds[-1].session

    centers = occupied_cells(surf_pts)
    val, known, t, model = _field_for(prev_pass, centers)

    # unknown => grind (C2): minimal flag score just above tau — the planner
    # asserts "must grind because unmeasured", not a roughness magnitude.
    combined = np.where(known, val, tau + 1e-6)
    seg = segment.segment(np.column_stack([centers, np.zeros(len(centers))]),
                          combined, tau=tau, eps=EPS_GRID,
                          min_samples=MIN_SAMPLES_GRID,
                          min_cluster_pts=MIN_CLUSTER_CELLS)
    wps = _paths(centers, combined, seg, surf_pts)
    cells3 = np.column_stack([centers, np.zeros(len(centers))])
    doc = _document(
        wps, frame, prev_pass, session, tau, seg.n_clusters, cells3,
        seg.labels,
        definition=("de-confounded residual force-roughness field predicted "
                    "from the previous pass (label residualized on log "
                    "normal-force, dwell, log feed and strip/edge stratum per "
                    "p3 verdict; Gaussian kernel bw 10 mm, no support beyond "
                    "20 mm — unsupported cells planned as unknown=grind)"),
        units=("log-vibration residual (dimensionless); 0 = as rough as the "
               "drive model expects; unknown cells carry tau+eps"))
    doc["stats"]["unknown_cell_fraction"] = float((~known).mean())
    if out_path:
        waypoints.write(doc, str(out_path))
    return doc


def termination_status(prev_pass: str, tau: float = TAU_DEFAULT) -> dict:
    """C3: RELATIVE improvement of the predicted field vs the pass-1 field
    (field built from the first measured pass, pass_00). Absolute
    label-threshold termination is uncalibratable on this data (p3 §6:
    first-vs-last AUC 0.62, best threshold acc 0.61-0.63) — flagged here and
    in every report."""
    pc0 = cloud.load_pass("pass_00", ZARR)
    centers = occupied_cells(pc0.pts_obj)
    v1, k1, _, _ = _field_for("pass_00", centers)
    vk, kk, _, _ = _field_for(prev_pass, centers)
    both = k1 & kk
    f1 = float((v1[both] > tau).mean())
    fk = float((vk[both] > tau).mean())
    rel = 1.0 - fk / f1 if f1 > 0 else np.nan
    return {
        "baseline_pass": "pass_00",
        "current_pass": prev_pass,
        "tau": tau,
        "n_cells_compared": int(both.sum()),
        "flagged_frac_pass1_field": f1,
        "flagged_frac_current_field": fk,
        "relative_improvement": rel,
        "terminate": bool(np.isfinite(rel) and rel >= TERM_REL_IMPROVE),
        "threshold_rel_improve": TERM_REL_IMPROVE,
        "WARNING": ("absolute termination UNCALIBRATABLE on this data "
                    "(p3 §6: AUC 0.62, threshold acc 0.61-0.63); relative "
                    "criterion and its threshold are placeholders that replay "
                    "cannot validate"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("pass1")
    p1.add_argument("--out", default=str(OUT / "waypoints_pass1_full_coverage.json"))
    pk = sub.add_parser("passk")
    pk.add_argument("--prev", required=True, choices=PASSES)
    pk.add_argument("--tau", type=float, default=TAU_DEFAULT)
    pk.add_argument("--out", default=None)
    tm = sub.add_parser("terminate")
    tm.add_argument("--prev", required=True, choices=PASSES)
    tm.add_argument("--tau", type=float, default=TAU_DEFAULT)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.cmd == "pass1":
        doc = plan_pass1(Path(a.out))
        print(json.dumps(doc["stats"], indent=1))
    elif a.cmd == "passk":
        k = PASSES.index(a.prev) + 1
        out = Path(a.out) if a.out else OUT / f"waypoints_pred_pass_{k:02d}.json"
        doc = plan_passk(a.prev, a.tau, out)
        print(json.dumps(doc["stats"], indent=1))
    else:
        print(json.dumps(termination_status(a.prev, a.tau), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
