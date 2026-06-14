#!/usr/bin/env python
"""ar_planner evaluation — coverage + audio-termination replay on 12 passes.

1. Coverage: every full-coverage plan must cover >=95% of its pass's occupied
   cells at the 10 mm lane pitch; report area, waypoint count, path length.
2. Termination replay: feed the per-pass audio scalar across passes 0-11; show
   where the threshold triggers and sweep the threshold (sensitivity).
3. Honesty (in the report, not simulated here): global signal -> no
   per-waypoint targeting; full-coverage human data has no targeted-grind
   outcomes -> no material-removal simulation.

Writes cache/c_eval.json, reports/c_coverage.png, reports/c_termination.png.
Contract validation of the emitted JSONs is re-checked here.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.dont_write_bytecode = True

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve()
APPROACH = HERE.parents[1]
sys.path.insert(0, str(APPROACH))

import audio_progress  # noqa: E402
from planner import (  # noqa: E402
    N_CALIB_SMOOTH, OCC_CELL, OUT, PASSES, TERM_MARGIN, ZARR, cloud,
    occupied_cells, termination_replay, termination_sensitivity)
from pipeline import waypoints  # noqa: E402

CACHE = APPROACH / "cache"
REP = APPROACH / "reports"


# ---------------------------------------------------------------- 1. coverage
def coverage_eval(res):
    print("== 1. coverage (>=95% of occupied cells within 10 mm lane pitch)")
    res["coverage"] = {}
    all_pass = True
    for p in PASSES:
        doc = json.loads((OUT / f"waypoints_{p}.json").read_text())
        viol = waypoints.validate(doc)
        pc = cloud.load_pass(p, ZARR)
        cells, info = occupied_cells(pc.pts_obj)
        wp = np.array([w["position_m"][:2] for w in doc["waypoints"]])
        pos = np.array([w["position_m"] for w in doc["waypoints"]])
        d, _ = cKDTree(wp).query(cells, k=1) if len(wp) else (np.full(len(cells), 9), 0)
        cov = float((d <= 0.010).mean())
        plen = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()) if len(pos) > 1 else 0.0
        ok = cov >= 0.95 and not viol
        all_pass &= ok
        res["coverage"][p] = {
            "n_cells": int(len(cells)), "area_cm2": len(cells) * (OCC_CELL * 100) ** 2,
            "n_waypoints": len(wp), "n_clusters": doc["stats"]["n_clusters"],
            "path_len_cm": plen * 100, "cov_at_10mm": cov,
            "z_band_mm": info["z_band_m"] * 1000,
            "contract_violations": viol, "pass": ok}
        print(f"  {p}: cells={len(cells):3d} wp={len(wp):3d} area={len(cells)*(OCC_CELL*100)**2:5.1f}cm2 "
              f"path={plen*100:5.1f}cm cov@10mm={cov:.2f} {'OK' if ok else 'FAIL'}")
    res["coverage_all_pass"] = bool(all_pass)
    print(f"  -> all passes meet >=95% & contract-valid: {all_pass}")


# ------------------------------------------------------------- 2. termination
def termination_eval(res):
    print("\n== 2. audio termination replay")
    rep = termination_replay()
    sweep = termination_sensitivity()
    res["termination"] = rep
    res["termination_sensitivity"] = sweep
    ap = audio_progress.load_progress()
    res["termination"]["raw_signal"] = ap.raw
    print(f"  source={rep['audio_source']} mode={rep['mode']}")
    if rep["mode"] == "audio_threshold":
        print(f"  signal={rep['signal_name']}")
        print(f"  trend_corr={rep['trend_corr_with_pass']:+.2f} tau={rep['tau']:+.3f}")
        print(f"  first_trigger=pass_{rep['first_trigger_pass_index']:02d}"
              if rep['first_trigger_pass_index'] is not None else "  first_trigger=never")
        st = rep['sustained_trigger_pass_index']
        print(f"  sustained_trigger={'pass_%02d'%st if st is not None else 'never'}")
    # sensitivity summary: how many distinct trigger passes across the sweep
    firsts = [r["first_trigger"] for r in sweep["sweep"] if r["first_trigger"] is not None]
    print(f"  sensitivity: first-trigger pass ranges over {sorted(set(firsts))} "
          f"across the tau sweep")


# ----------------------------------------------------------------- figures
def fig_coverage(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    for ax, p in zip(axes.ravel(), PASSES):
        pc = cloud.load_pass(p, ZARR)
        cells, _ = occupied_cells(pc.pts_obj)
        doc = json.loads((OUT / f"waypoints_{p}.json").read_text())
        pos = np.array([w["position_m"][:2] for w in doc["waypoints"]]) * 1000
        ax.scatter(cells[:, 0] * 1000, cells[:, 1] * 1000, s=18, marker="s",
                   facecolors="none", edgecolors="tab:blue", lw=0.5)
        ax.plot(pos[:, 0], pos[:, 1], "-o", c="tab:red", ms=2, lw=0.8)
        if len(pos):
            ax.scatter(*pos[0], marker="^", c="k", s=30, zorder=5)
        c = res["coverage"][p]
        ax.set_title(f"{p}: {c['n_waypoints']}wp cov{c['cov_at_10mm']:.2f} "
                     f"{c['area_cm2']:.0f}cm²", fontsize=8)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
    fig.suptitle("ar_planner full-coverage plans — all 12 passes "
                 "(blue=extent cells, red=boustrophedon+TSP path, ▲=start)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(REP / "c_coverage.png", dpi=130)
    plt.close(fig)
    print("wrote c_coverage.png")


def fig_termination(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rep = res["termination"]
    sig = np.array([rep["per_pass_signal"][p] for p in PASSES])
    raw = (np.array([rep["raw_signal"][p] for p in PASSES])
           if rep.get("raw_signal") else None)
    pi = np.arange(12)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    excl = [int(p.split("_")[1]) for p in rep.get("gate_excluded_passes", [])]
    a = ax[0]
    if raw is not None:
        a.plot(pi, raw, "s-", c="tab:gray", label="raw 1-10kHz band power")
    a2 = a.twinx()
    a2.plot(pi, sig, "o-", c="tab:blue",
            label=f"drive-cond. residual ({rep['trend_corr_with_pass']:+.2f}) [03c]")
    for k in excl:
        a2.scatter(k, sig[k], s=160, facecolors="none", edgecolors="tab:purple",
                   lw=2, zorder=5, label=f"gated out (pass {k}, low contact)")
    a2.axhline(rep["tau"], color="tab:red", ls="--", lw=1, label=f"τ={rep['tau']:+.2f}")
    if rep["first_trigger_pass_index"] is not None:
        a2.axvline(rep["first_trigger_pass_index"], color="tab:green", ls=":",
                   label=f"first trigger pass {rep['first_trigger_pass_index']}")
    if rep["sustained_trigger_pass_index"] is not None:
        a2.axvline(rep["sustained_trigger_pass_index"], color="tab:olive", ls="-.",
                   label=f"sustained pass {rep['sustained_trigger_pass_index']}")
    a.set_xlabel("pass index (0=roughest → 11=smoothest)")
    a.set_ylabel("raw band power", color="tab:gray")
    a2.set_ylabel("drive-cond. residual (log)", color="tab:blue")
    a.set_title("audio progress vs pass + termination threshold")
    lines = a.get_legend_handles_labels()[0] + a2.get_legend_handles_labels()[0]
    labs = a.get_legend_handles_labels()[1] + a2.get_legend_handles_labels()[1]
    a.legend(lines, labs, fontsize=7, loc="upper right")
    a.grid(alpha=0.3)
    b = ax[1]
    sw = res["termination_sensitivity"]["sweep"]
    taus = [r["tau"] for r in sw]
    first = [r["first_trigger"] if r["first_trigger"] is not None else np.nan for r in sw]
    sust = [r["sustained_trigger"] if r["sustained_trigger"] is not None else np.nan for r in sw]
    b.plot(taus, first, "o-", label="first-crossing trigger pass")
    b.plot(taus, sust, "s--", label="sustained-below trigger pass")
    b.set_xlabel("threshold τ (drive-cond. residual)")
    b.set_ylabel("trigger pass index")
    b.set_title("threshold sensitivity (gated; canonical 03c signal)")
    b.legend(fontsize=8)
    b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REP / "c_termination.png", dpi=130)
    plt.close(fig)
    print("wrote c_termination.png")


def main():
    res = {}
    coverage_eval(res)
    termination_eval(res)
    CACHE.mkdir(exist_ok=True)
    (CACHE / "c_eval.json").write_text(json.dumps(res, indent=1, default=float))
    print("\nwrote", CACHE / "c_eval.json")
    fig_coverage(res)
    fig_termination(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
