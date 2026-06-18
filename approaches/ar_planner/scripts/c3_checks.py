#!/usr/bin/env python
"""ar_planner C3 — object-frame diagnostics (no image, no registration).

Check 1: within-pass containment — fraction of each pass's contact points
         inside the emitted seam band (full / on-plane / core). Core must be
         ~100% (else the dilation has a bug).
Check 2: cross-pass seam orientation in RAW robot-base coords (pre-canonical)
         vs the object-frame 2D angle — is the object-frame "90° split" real,
         a canonical-transform flip, or a 2D-PCA artifact?

Writes cache/c3_checks.json. CPU, <=4 threads. Reproduces reports/
c3_objframe_checks.md.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.dont_write_bytecode = True

import numpy as np
import zarr
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve()
APPROACH = HERE.parents[1]
sys.path.insert(0, str(APPROACH))
from planner import (OCC_CELL, PASSES, ZARR, ZBAND_FLOOR, ZBAND_K, cloud,  # noqa: E402
                     _core_cells, occupied_cells)


def _onplane_mask(pc):
    z = pc.pts_obj[:, 2]
    med = float(np.median(z))
    rsig = float(np.median(np.abs(z - med)) * 1.4826)
    return np.abs(z - med) <= max(ZBAND_FLOOR, ZBAND_K * rsig)


def check1():
    out = {}
    for p in PASSES:
        pc = cloud.load_pass(p, ZARR)
        cells, _ = occupied_cells(pc.pts_obj)
        core, _ = _core_cells(pc.pts_obj)
        tree = cKDTree(cells)

        def frac(pts):
            d, _ = tree.query(pts, p=np.inf)        # Chebyshev = square cell
            return float((d <= OCC_CELL / 2 + 1e-9).mean())

        m = _onplane_mask(pc)
        out[p] = {"full_pct": round(frac(pc.pts_obj[:, :2]) * 100, 1),
                  "onplane_pct": round(frac(pc.pts_obj[m, :2]) * 100, 1),
                  "core_pct": round(frac(core) * 100, 1)}
    return out


def check2():
    root = zarr.open_group(ZARR, mode="r")
    rows, ref = {}, None
    cents = []
    for p in PASSES:
        pc = cloud.load_pass(p, ZARR)
        m = _onplane_mask(pc)
        base = np.asarray(root[p]["tip_xyz"])[m]          # ur20_base, pre-xform
        cb = base.mean(0)
        cents.append(cb)
        _, _, Vt = np.linalg.svd(base - cb, full_matrices=False)
        maj3 = Vt[0]
        if ref is None:
            ref = maj3
        ang_base = float(np.degrees(np.arccos(np.clip(abs(np.dot(maj3, ref)), 0, 1))))
        _, info = occupied_cells(pc.pts_obj)
        rows[p] = {"base_axis_vs_pass0_deg": round(ang_base, 1),
                   "object_angle_deg": round(info["seam_angle_deg"], 1),
                   "object_pca_aspect": round(info["pca_aspect"], 1),
                   "object_angle_reliable": info["seam_angle_reliable"]}
    C = np.array(cents) * 1000
    ex5 = [i for i in range(12) if i != 5]
    ba = np.array([rows[p]["base_axis_vs_pass0_deg"] for p in PASSES])
    return {"per_pass": rows,
            "base_centroid_3d_range_mm": round(float(
                np.linalg.norm(C - C.mean(0), axis=1).max() * 2), 0),
            "base_axis_vs_pass0_std_excl_pass05_deg": round(float(ba[ex5].std()), 1),
            "base_axis_vs_pass0_max_excl_pass05_deg": round(float(ba[ex5].max()), 1)}


def main():
    res = {"check1_containment": check1(), "check2_orientation": check2()}
    (APPROACH / "cache" / "c3_checks.json").write_text(json.dumps(res, indent=1))
    c1 = res["check1_containment"]
    print("Check 1 — core containment (must be ~100):",
          sorted({v["core_pct"] for v in c1.values()}))
    print("Check 1 — on-plane range:",
          min(v["onplane_pct"] for v in c1.values()), "..",
          max(v["onplane_pct"] for v in c1.values()))
    c2 = res["check2_orientation"]
    print(f"Check 2 — base seam axis vs pass0: std "
          f"{c2['base_axis_vs_pass0_std_excl_pass05_deg']}° "
          f"max {c2['base_axis_vs_pass0_max_excl_pass05_deg']}° (excl pass_05)")
    print(f"Check 2 — base centroid 3D range: "
          f"{c2['base_centroid_3d_range_mm']} mm")
    print("wrote cache/c3_checks.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
