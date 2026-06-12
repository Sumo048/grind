"""Phase 2 — compute per-point roughness fields for all passes.

Checkpoints each pass to outputs/checkpoints/roughness_<pass>.npz (resumable;
delete the npz to force recompute). Calibration stats come from pass_00 only
and are stored in outputs/checkpoints/calibration.json.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import json
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pipeline.cloud import PASSES, load_pass            # noqa: E402
from pipeline import roughness as rg                    # noqa: E402

CKPT = os.path.join(os.path.dirname(__file__), "..", "outputs", "checkpoints")


def field_path(pid: str) -> str:
    return os.path.join(CKPT, f"roughness_{pid}.npz")


def compute_or_load(pid: str) -> tuple[rg.RoughnessField, np.ndarray]:
    pc = load_pass(pid)
    p = field_path(pid)
    if os.path.exists(p):
        d = np.load(p)
        f = rg.RoughnessField(d["normals"], d["normal_valid"].astype(bool),
                              d["normal_var"], d["quad_resid"])
        return f, pc.pts_obj
    t0 = time.time()
    f = rg.compute_components(pc.pts_obj)
    np.savez_compressed(p, normals=f.normals, normal_valid=f.normal_valid,
                        normal_var=f.normal_var, quad_resid=f.quad_resid,
                        pts_obj=pc.pts_obj)
    print(f"{pid}: computed {pc.n} pts in {time.time()-t0:.1f}s")
    return f, pc.pts_obj


def main() -> None:
    os.makedirs(CKPT, exist_ok=True)
    fields = {}
    for pid in PASSES:
        fields[pid], _ = compute_or_load(pid)

    cal_path = os.path.join(CKPT, "calibration.json")
    if os.path.exists(cal_path):
        cal = json.load(open(cal_path))
    else:
        cal = rg.calibrate(fields["pass_00"])
        json.dump(cal, open(cal_path, "w"), indent=1)
    print("calibration (pass_00):", cal)

    summary = {"calibration": cal, "passes": {}}
    for pid in PASSES:
        f = fields[pid]
        c = rg.apply_calibration(f, cal)
        fin = np.isfinite
        q = f.quad_resid
        summary["passes"][pid] = {
            "n": int(len(c)),
            "frac_normal_valid": float(np.mean(f.normal_valid)),
            "frac_nvar_defined": float(np.mean(fin(f.normal_var))),
            "frac_combined_defined": float(np.mean(fin(c))),
            "quad_resid_um": {k: float(np.nanquantile(q, p) * 1e6)
                              for k, p in [("p10", .1), ("p50", .5),
                                           ("p90", .9), ("p99", .99)]},
            "normal_var": {k: float(np.nanquantile(f.normal_var, p))
                           for k, p in [("p50", .5), ("p90", .9)]},
            "combined_z": {k: float(np.nanquantile(c, p))
                           for k, p in [("p10", .1), ("p50", .5),
                                        ("p90", .9), ("p99", .99)]},
        }
    out = os.path.join(CKPT, "..", "02_roughness_summary.json")
    json.dump(summary, open(out, "w"), indent=1)
    print(json.dumps(summary["passes"], indent=1))


if __name__ == "__main__":
    main()
