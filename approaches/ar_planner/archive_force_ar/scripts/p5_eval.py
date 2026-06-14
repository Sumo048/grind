#!/usr/bin/env python
"""ar_planner Phase 5 — offline replay evaluation of the AR planner.

1. Field accuracy: predict pass_01 de-confounded field from pass_00 labels
   and pass_02 from pass_01; R2/Spearman at contacted patches (n honesty:
   27/8 co-visited). A raw-label variant replicates the p3 persistence
   numbers as a consistency check — per the mission STOP rule, a STRONG
   de-confounded signal would contradict the p3 verdict and means a bug.
2. Waypoint masks: P/R of the planner's flagged patch mask vs measured
   labels at swept tau, mirroring the geometric phase-5 protocol exactly
   (GT positive = zarr patch roughness_median > frozen pass_00 percentile
   cutoffs), side-by-side with the geometric published curves.
3. Coverage sanity: pass-1 plan must cover >=95% of occupied cells at the
   lane pitch; area / waypoint count / path length reported.
4. Loop simulation: NOT performed — full-coverage human passes contain no
   targeted-grind outcomes; stated in the reports (mission constraint C4).

Writes cache/p5_eval.json + reports/p5_operating_curve.png.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve()
APPROACH = HERE.parents[1]
REPO = APPROACH.parents[1]
sys.path.insert(0, str(APPROACH))

from planner import (  # noqa: E402
    KERNEL_BW, OCC_CELL, SUPPORT_RADIUS, ZARR, apply_deconfound, cloud,
    fit_deconfound, kernel_field, occupied_cells, patch_centers_uv,
    patch_table, termination_status)
from scipy import stats  # noqa: E402

GEO_EVAL = REPO / "approaches" / "geometric" / "outputs" / "05_evaluation.json"
OUT_JSON = APPROACH / "cache" / "p5_eval.json"
FIG = APPROACH / "reports" / "p5_operating_curve.png"
WP_DIR = APPROACH / "outputs"

PAIRS = [("pass_00", "pass_01"), ("pass_01", "pass_02")]
RNG = np.random.default_rng(7)
N_PERM = 10000
N_BOOT = 10000


def r2_persist(y, yhat):
    st = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - yhat) ** 2).sum() / st) if st > 0 else np.nan


def spear(y, yhat):
    if len(np.unique(y)) < 2 or len(np.unique(yhat)) < 2:
        return np.nan
    return float(stats.spearmanr(yhat, y).statistic)


def metric_block(y, yhat):
    """R2/rho + permutation p (shuffle y) + bootstrap 95% CI."""
    out = {"n": int(len(y)), "R2": r2_persist(y, yhat), "rho": spear(y, yhat)}
    if len(y) < 3:
        return out
    cnt_r2 = cnt_rho = 0
    for _ in range(N_PERM):
        yp = RNG.permutation(y)
        if r2_persist(yp, yhat) >= out["R2"]:
            cnt_r2 += 1
        s = spear(yp, yhat)
        if np.isfinite(s) and s >= out["rho"]:
            cnt_rho += 1
    out["perm_p_R2"] = (cnt_r2 + 1) / (N_PERM + 1)
    out["perm_p_rho"] = (cnt_rho + 1) / (N_PERM + 1)
    r2s, rhos = [], []
    for _ in range(N_BOOT):
        i = RNG.choice(len(y), len(y), replace=True)
        v = r2_persist(y[i], yhat[i])
        s = spear(y[i], yhat[i])
        if np.isfinite(v):
            r2s.append(v)
        if np.isfinite(s):
            rhos.append(s)
    out["R2_ci"] = [float(np.percentile(r2s, q)) for q in (2.5, 97.5)]
    out["rho_ci"] = [float(np.percentile(rhos, q)) for q in (2.5, 97.5)]
    return out


# ------------------------------------------------------- 1. field accuracy
def field_accuracy(res):
    print("== 1. field accuracy (predict pass-k field from pass-(k-1) labels)")
    frame = cloud.load_frame(__import__("zarr").open_group(ZARR, mode="r"))
    res["field_accuracy"] = {}
    for prev, cur in PAIRS:
        t_prev, t_cur = patch_table(prev), patch_table(cur)
        model = fit_deconfound(t_prev)
        gt_resid = apply_deconfound(model, t_cur)
        q_uv = patch_centers_uv(frame, t_cur["iu"], t_cur["iv"])
        s_uv = patch_centers_uv(frame, t_prev["iu"], t_prev["iv"])
        pred, known = kernel_field(q_uv, s_uv, model["resid"])
        pred_raw, _ = kernel_field(q_uv, s_uv, t_prev["y"])

        covis = np.array([(u, v) in set(zip(t_prev["iu"], t_prev["iv"]))
                          for u, v in zip(t_cur["iu"], t_cur["iv"])])
        blk = {"n_cur_patches": int(len(t_cur["y"])),
               "n_known": int(known.sum()),
               "n_covisited": int(covis.sum()),
               "n_skipped_prev": int(t_prev["n_skipped"]),
               "n_skipped_cur": int(t_cur["n_skipped"]),
               "deconfound_fit_r2_prev": model["r2_fit"],
               "deconfound_covariates": ["log_nf", "dwell", "log_feed"]
               + (["edge_iv>0"] if model["edge"] else [])}
        m = known & np.isfinite(pred) & np.isfinite(gt_resid)
        blk["deconf_known"] = metric_block(gt_resid[m], pred[m])
        mc = m & covis
        blk["deconf_covisited"] = metric_block(gt_resid[mc], pred[mc])
        mr = known & np.isfinite(pred_raw)
        blk["raw_known_CONSISTENCY_CHECK"] = metric_block(t_cur["y"][mr], pred_raw[mr])
        blk["raw_covisited_CONSISTENCY_CHECK"] = metric_block(
            t_cur["y"][mr & covis], pred_raw[mr & covis])
        res["field_accuracy"][f"{prev}->{cur}"] = blk
        for k in ("deconf_known", "deconf_covisited",
                  "raw_known_CONSISTENCY_CHECK", "raw_covisited_CONSISTENCY_CHECK"):
            b = blk[k]
            print(f"  {prev}->{cur} {k:34s} n={b['n']:2d} "
                  f"R2={b.get('R2', np.nan):+.3f} rho={b.get('rho', np.nan):+.3f} "
                  f"p_rho={b.get('perm_p_rho', np.nan):.4f}")
    # STOP-rule check: de-confounded signal must NOT be strong (p3 verdict)
    strong = [
        (pair, b["deconf_known"])
        for pair, b in res["field_accuracy"].items()
        if b["deconf_known"].get("rho", 0) > 0.45
        and b["deconf_known"].get("perm_p_rho", 1) < 0.01
        and b["deconf_known"].get("R2", -1) > 0.2
    ]
    res["field_accuracy"]["stop_rule_contradiction"] = bool(strong)
    if strong:
        print("  !! STOP: de-confounded field shows strong signal — "
              "contradicts p3 verdict; suspect a bug")


# ------------------------------------------------- 2. waypoint mask P / R
def pr_curves(res):
    print("== 2. waypoint mask P/R vs measured labels (geometric protocol)")
    geo = json.loads(GEO_EVAL.read_text())
    cutoffs = geo["protocol"]["gt_cutoffs_from_pass_00"]
    unstable_max = geo["protocol"]["unstable_max"]
    frame = cloud.load_frame(__import__("zarr").open_group(ZARR, mode="r"))
    res["mask_pr"] = {"protocol": {
        "gt": "zarr patch roughness_median > frozen pass_00 cutoff "
              "(identical to geometric phase-5)",
        "cutoffs": cutoffs, "unstable_max": unstable_max,
        "prediction": "kernel field at patch center > tau; patches without "
                      "20 mm support are UNKNOWN => flagged (grind)"}}
    for prev, cur in PAIRS:
        t_prev = patch_table(prev)
        model = fit_deconfound(t_prev)
        pa = cloud.load_patches(cur, ZARR)
        keep = pa["unstable_mean"] <= unstable_max
        q_uv = patch_centers_uv(frame, pa["iu"][keep], pa["iv"][keep])
        s_uv = patch_centers_uv(frame, t_prev["iu"], t_prev["iv"])
        pred, known = kernel_field(q_uv, s_uv, model["resid"])
        gt_val = pa["roughness_median"][keep]
        lo = float(np.nanmin(pred[known])) if known.any() else 0.0
        hi = float(np.nanmax(pred[known])) if known.any() else 0.0
        taus = np.arange(lo - 0.05, hi + 0.05 + 1e-9, 0.005)
        blk = {"n_patches": int(keep.sum()),
               "n_dropped_unstable": int((~keep).sum()),
               "n_unknown_flagged": int((~known).sum()), "curves": {}}
        for cname, cut in cutoffs.items():
            gt = gt_val > cut
            pts, best = [], {"f1": -1.0}
            for tau in taus:
                flag = np.where(known, pred > tau, True)  # unknown => grind
                tp = int((flag & gt).sum())
                fp = int((flag & ~gt).sum())
                fn = int((~flag & gt).sum())
                prec = tp / (tp + fp) if tp + fp else np.nan
                rec = tp / (tp + fn) if tp + fn else np.nan
                f1 = (2 * prec * rec / (prec + rec)
                      if np.isfinite(prec) and np.isfinite(rec) and prec + rec
                      else np.nan)
                row = {"tau": round(float(tau), 4), "precision": prec,
                       "recall": rec, "f1": f1,
                       "flagged_frac": float(flag.mean())}
                pts.append(row)
                if np.isfinite(f1) and f1 > best["f1"]:
                    best = row
            blk["curves"][cname] = {
                "gt_positive_frac": float(gt.mean()),
                "best_f1": best["f1"], "best_row": best, "points": pts}
            gpass = geo["passes"].get(cur, {})
            gcurve = gpass.get("curves", {}).get(cname, {})
            blk["curves"][cname]["geometric_published"] = {
                "best_f1": gcurve.get("best_f1"),
                "gt_positive_frac": gcurve.get("gt_positive_frac")}
            print(f"  pred {cur} ({cname}): prevalence={gt.mean():.2f} "
                  f"best_f1={best['f1']:.3f} "
                  f"(geometric best_f1={gcurve.get('best_f1', float('nan')):.3f}) "
                  f"always-grind f1={2*gt.mean()/(1+gt.mean()):.3f}")
        res["mask_pr"][f"pred_{cur}"] = blk


# ------------------------------------------------------ 3. coverage sanity
def coverage_sanity(res):
    print("== 3. pass-1 coverage sanity")
    doc = json.loads((WP_DIR / "waypoints_pass1_full_coverage.json").read_text())
    wp_uv = np.array([w["position_m"][:2] for w in doc["waypoints"]])
    pc = cloud.load_pass("pass_00", ZARR)
    cells = occupied_cells(pc.pts_obj)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(wp_uv).query(cells, k=1, workers=4)
    pos = np.array([w["position_m"] for w in doc["waypoints"]])
    path_len = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
    res["coverage_sanity"] = {
        "n_occupied_cells": int(len(cells)),
        "occupied_area_m2": float(len(cells) * OCC_CELL ** 2),
        "n_waypoints": int(len(wp_uv)),
        "path_length_m": path_len,
        "covered_frac_at_lane_pitch_10mm": float((d <= 0.010).mean()),
        "covered_frac_at_half_pitch_diag_5p6mm": float((d <= 0.0056).mean()),
        "criterion_95pct_at_lane_pitch": bool((d <= 0.010).mean() >= 0.95),
    }
    c = res["coverage_sanity"]
    print(f"  cells={c['n_occupied_cells']} area={c['occupied_area_m2']*1e4:.1f} cm^2 "
          f"wps={c['n_waypoints']} path={c['path_length_m']:.2f} m "
          f"cov@10mm={c['covered_frac_at_lane_pitch_10mm']:.3f} "
          f"pass={c['criterion_95pct_at_lane_pitch']}")


# ------------------------------------------------------------------ figure
def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    geo = json.loads(GEO_EVAL.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (prev, cur) in zip(axes, PAIRS):
        blk = res["mask_pr"][f"pred_{cur}"]["curves"]["gt_p50"]
        pts = [p for p in blk["points"]
               if np.isfinite(p["precision"]) and np.isfinite(p["recall"])]
        ax.plot([p["recall"] for p in pts], [p["precision"] for p in pts],
                "o-", ms=3, label="ar_planner (deconf field)")
        gpts = geo["passes"][cur]["curves"]["gt_p50"]["points"]
        gpts = [p for p in gpts if p["precision"] is not None]
        ax.plot([p["recall"] for p in gpts], [p["precision"] for p in gpts],
                "s--", ms=3, label="geometric (published)")
        prev_frac = blk["gt_positive_frac"]
        ax.axhline(prev_frac, color="gray", ls=":",
                   label=f"always-grind precision = prevalence {prev_frac:.2f}")
        ax.set_title(f"predict {cur} from {prev} (gt_p50)")
        ax.set_xlabel("recall")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("precision")
    axes[0].legend(fontsize=8)
    fig.suptitle("ar_planner vs geometric — flagged-mask operating curves")
    fig.tight_layout()
    fig.savefig(FIG, dpi=140)
    print("wrote", FIG)


def main():
    res = {}
    field_accuracy(res)
    pr_curves(res)
    coverage_sanity(res)
    res["termination"] = {p: termination_status(p) for p in ("pass_00", "pass_01")}
    res["loop_simulation"] = (
        "NOT PERFORMED: full-coverage human passes contain no targeted-grind "
        "outcomes; causal loop validation impossible on this data (mission "
        "eval item 4). No fictitious material removal simulated.")
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", OUT_JSON)
    figure(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
