"""Phase 5 — offline evaluation against the force-roughness ground truth.

Protocol (fixed before looking at held-out numbers):
- Unit: the shared layer's 10 mm surface patch (GT exists per patch).
- Design pass: pass_00 (calibration + operating threshold selection).
  Held-out: pass_01, pass_02 — never used for any tuning.
- GT "needs grinding": patch force-roughness median > frozen cutoff taken
  from the pass_00 patch distribution (absolute, NOT per-pass — a per-pass
  split would force constant positive rates and erase shrinkage).
  Sensitivity: cutoff at p25 / p50 / p75 of pass_00.
- Prediction: mean combined geometric score over a patch's points > tau;
  tau swept for the operating curve, operating tau = best F1 on pass_00.
- Shrinkage criterion (the go/no-go style check): flagged patch fraction
  must decrease with pass index and be ~empty on the final pass.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pipeline.cloud import PASSES, load_pass, load_patches   # noqa: E402
from pipeline import roughness as rg                          # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
CKPT = os.path.join(BASE, "outputs", "checkpoints")
UNSTABLE_MAX = 0.5     # drop patches whose label is mostly unreliable
TAUS = np.linspace(-1.0, 6.0, 141)


def patch_scores(pid: str, cal: dict) -> dict:
    """Per-patch: predicted geometric score + GT force roughness."""
    pc = load_pass(pid)
    d = np.load(os.path.join(CKPT, f"roughness_{pid}.npz"))
    f = rg.RoughnessField(d["normals"], d["normal_valid"].astype(bool),
                          d["normal_var"], d["quad_resid"])
    c = rg.apply_calibration(f, cal)
    pa = load_patches(pid)
    keys = {}
    for i in range(len(pa["iu"])):
        keys[(int(pa["iu"][i]), int(pa["iv"][i]))] = i
    pred, gt, unstable = [], [], []
    for (iu, iv), i in keys.items():
        m = (pc.patch_ids[:, 0] == iu) & (pc.patch_ids[:, 1] == iv)
        if not m.any():
            continue
        s = c[m]
        pred.append(float(np.nanmean(s)))
        gt.append(float(pa["roughness_median"][i]))
        unstable.append(float(pa["unstable_mean"][i]))
    pred, gt, unstable = map(np.asarray, (pred, gt, unstable))
    ok = (unstable <= UNSTABLE_MAX) & np.isfinite(pred) & np.isfinite(gt)
    return {"pred": pred[ok], "gt": gt[ok], "n_dropped": int((~ok).sum())}


def pr_curve(pred: np.ndarray, gt_pos: np.ndarray) -> list[dict]:
    out = []
    for tau in TAUS:
        p = pred > tau
        tp = int(np.sum(p & gt_pos))
        fp = int(np.sum(p & ~gt_pos))
        fn = int(np.sum(~p & gt_pos))
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = (2 * prec * rec / (prec + rec)
              if np.isfinite(prec) and np.isfinite(rec) and prec + rec else 0.0)
        out.append({"tau": float(tau), "precision": prec, "recall": rec,
                    "f1": f1, "flagged_frac": float(np.mean(p))})
    return out


def main() -> None:
    cal = json.load(open(os.path.join(CKPT, "calibration.json")))
    data = {pid: patch_scores(pid, cal) for pid in PASSES}

    gt00 = data["pass_00"]["gt"]
    cutoffs = {f"gt_p{q}": float(np.quantile(gt00, q / 100)) for q in (25, 50, 75)}

    results = {"protocol": {"design_pass": "pass_00",
                            "held_out": ["pass_01", "pass_02"],
                            "unstable_max": UNSTABLE_MAX,
                            "gt_cutoffs_from_pass_00": cutoffs},
               "passes": {}}

    # operating tau: best F1 on pass_00 at the p50 GT cutoff
    c50 = cutoffs["gt_p50"]
    curve00 = pr_curve(data["pass_00"]["pred"], data["pass_00"]["gt"] > c50)
    op = max(curve00, key=lambda r: r["f1"])
    results["operating_tau"] = {"tau": op["tau"], "f1_pass_00": op["f1"]}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for pid in PASSES:
        dd = data[pid]
        rho, rho_p = stats.spearmanr(dd["pred"], dd["gt"])
        entry = {"n_patches": int(len(dd["pred"])),
                 "n_dropped_unstable": dd["n_dropped"],
                 "spearman_pred_vs_force": {"rho": float(rho), "p": float(rho_p)},
                 "curves": {}, "at_operating_tau": {}}
        for cname, cval in cutoffs.items():
            gt_pos = dd["gt"] > cval
            curve = pr_curve(dd["pred"], gt_pos)
            entry["curves"][cname] = {"gt_positive_frac": float(np.mean(gt_pos)),
                                      "best_f1": max(r["f1"] for r in curve),
                                      "points": curve}
            at = min(curve, key=lambda r: abs(r["tau"] - op["tau"]))
            entry["at_operating_tau"][cname] = {k: at[k] for k in
                                                ("precision", "recall", "f1",
                                                 "flagged_frac")}
        results["passes"][pid] = entry

        cv = entry["curves"]["gt_p50"]["points"]
        rec = [r["recall"] for r in cv]
        prc = [r["precision"] for r in cv]
        axes[0].plot(rec, prc, marker=".", ms=3, label=pid)
        axes[1].plot([r["tau"] for r in cv], [r["f1"] for r in cv], label=pid)
        axes[2].plot([r["tau"] for r in cv], [r["flagged_frac"] for r in cv],
                     label=pid)
    axes[0].set_xlabel("recall"); axes[0].set_ylabel("precision")
    axes[0].set_title("PR curve (GT: force-roughness > pass_00 median)")
    axes[1].set_xlabel("tau"); axes[1].set_ylabel("F1"); axes[1].set_title("F1 vs tau")
    axes[2].set_xlabel("tau"); axes[2].set_ylabel("flagged patch frac")
    axes[2].set_title("mask size vs tau (shrinkage check)")
    for ax in axes:
        ax.legend(); ax.grid(alpha=.3)
    axes[1].axvline(op["tau"], color="k", ls="--", lw=0.8)
    axes[2].axvline(op["tau"], color="k", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(BASE, "reports", "05_operating_curve.png"), dpi=130)

    # shrinkage verdict at the operating tau
    fr = [results["passes"][p]["at_operating_tau"]["gt_p50"]["flagged_frac"]
          for p in PASSES]
    results["shrinkage"] = {
        "flagged_patch_frac_by_pass": fr,
        "monotone_decreasing": bool(fr[0] > fr[1] > fr[2]),
        "final_pass_near_empty": bool(fr[-1] < 0.05),
    }
    out = os.path.join(BASE, "outputs", "05_evaluation.json")
    json.dump(results, open(out, "w"), indent=1)
    slim = {k: v for k, v in results.items() if k != "passes"}
    slim["passes"] = {p: {k: v for k, v in e.items() if k != "curves"}
                      for p, e in results["passes"].items()}
    for p, e in results["passes"].items():
        slim["passes"][p]["best_f1_gt_p50"] = e["curves"]["gt_p50"]["best_f1"]
        slim["passes"][p]["gt_pos_frac_p50"] = e["curves"]["gt_p50"]["gt_positive_frac"]
    print(json.dumps(slim, indent=1))


if __name__ == "__main__":
    main()
