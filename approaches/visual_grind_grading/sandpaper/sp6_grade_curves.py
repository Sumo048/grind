"""Predicted grade vs true grit, per method, for TRAIN and EVAL sets separately.

Split = leave-angle-out INTERLEAVED (train = even camera angles, eval = odd) so BOTH
sets contain all 7 grits (a leave-grit-out fold would leave only 1 grit in eval).
Same subsample (K=30/grit-angle, seed 0) and same verbatim train/predict code as sp4.

Grade = per-patch predicted ordinal (image in -> scalar out):
  SupCon/RNC: anchor-distance soft ordinal (readout from shared_grading.train_perpass).
  Regression: Reg CNN scalar output (p21).
Curves: mean predicted grade per true grit +/- 1 std (faint band), vs ideal y=x.

Out: reports/sandpaper_grade_curves_train.png , _eval.png , sp6_grade_curves.json
Run: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 ../../../.venv/bin/python sp6_grade_curves.py
"""
from __future__ import annotations
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sp4_run_methods as S            # verbatim train/predict fns + loaders
import sp_common as C

HERE = Path(__file__).resolve().parent
REPORTS = C.ROOT / "reports"
SEED = 0
METHODS = [("supcon", "SupCon", S.sg.supcon, "#c0392b"),
           ("rnc", "RNC", S.sg.rnc, "#8e44ad"),
           ("reg", "Regression", None, "#2c7fb8")]
TRAIN_ANG = list(range(0, 19, 2))      # even angles
EVAL_ANG = list(range(1, 19, 2))       # odd angles


def per_grit(y_true, pred):
    """mean & std of predicted grade for each true grit ordinal present."""
    d = defaultdict(list)
    for g, v in zip(y_true, pred):
        d[int(g)].append(float(v))
    ks = sorted(d)
    mean = np.array([np.mean(d[k]) for k in ks])
    std = np.array([np.std(d[k]) for k in ks])
    return np.array(ks), mean, std, {k: len(d[k]) for k in ks}


def run():
    data = S.load_subsampled()
    d = data["seam"]; ang = d["angle"]; P = d["P"]; X = d["X"]
    trm = np.isin(ang, TRAIN_ANG); tem = np.isin(ang, EVAL_ANG)
    Xtr, ytr, Xte, yte = X[trm], P[trm], X[tem], P[tem]
    print(f"train patches={trm.sum()}  eval patches={tem.sum()}  grits both sides="
          f"{sorted(set(ytr))}/{sorted(set(yte))}")

    results = {}
    for key, name, loss, _ in METHODS:
        print(f"train {name}…")
        if key == "reg":
            net = S._train_reg(Xtr, ytr, S.EP_REG, SEED)
            ptr = S._reg_pred(net, Xtr); pte = S._reg_pred(net, Xte)
        else:
            net = S._train_enc(Xtr, ytr, loss, S.EP_CON, SEED)
            ptr = S._anchor_pred(net, Xtr, ytr, Xtr)     # train preds (fit)
            pte = S._anchor_pred(net, Xtr, ytr, Xte)     # eval preds (generalization)
        del net; torch.cuda.empty_cache()
        ks_tr, m_tr, s_tr, n_tr = per_grit(ytr, ptr)
        ks_te, m_te, s_te, n_te = per_grit(yte, pte)
        from scipy.stats import spearmanr
        results[key] = dict(
            name=name,
            train=dict(ks=ks_tr.tolist(), mean=m_tr.tolist(), std=s_tr.tolist(),
                       rho=round(float(spearmanr(m_tr, ks_tr).statistic), 3), n=n_tr),
            eval=dict(ks=ks_te.tolist(), mean=m_te.tolist(), std=s_te.tolist(),
                      rho=round(float(spearmanr(m_te, ks_te).statistic), 3), n=n_te))
        print(f"   train ρ={results[key]['train']['rho']}  eval ρ={results[key]['eval']['rho']}")
    return results


def plot(results, split, fname):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (key, name, _, col) in zip(axs, METHODS):
        r = results[key][split]
        ks = np.array(r["ks"]); m = np.array(r["mean"]); s = np.array(r["std"])
        lo, hi = 0, 6
        ax.plot([lo, hi], [lo, hi], "--", color="gray", lw=1.3, label="ideal (pred = true)")
        ax.fill_between(ks, m - s, m + s, color=col, alpha=0.18, label="±1 std (per-patch)")
        ax.plot(ks, m, "o-", color=col, lw=2, label=f"mean predicted grade")
        ax.set_title(f"{name}   (ρ={r['rho']:+.2f})", fontsize=11)
        ax.set_xlabel("true grit ordinal  (0=P40 rough → 6=P240 fine)")
        ax.set_xticks(range(7)); ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="upper left")
    axs[0].set_ylabel("predicted grade")
    fig.suptitle(f"Predicted grade vs true grit — {split.upper()} set "
                 f"(leave-angle-out interleaved; band = ±1 std of per-patch predictions)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = REPORTS / fname
    fig.savefig(p, dpi=130); plt.close(fig)
    print("wrote", p)


def main():
    results = run()
    plot(results, "train", "sandpaper_grade_curves_train.png")
    plot(results, "eval", "sandpaper_grade_curves_eval.png")
    (HERE / "sp6_grade_curves.json").write_text(json.dumps(results, indent=2))
    print("wrote", HERE / "sp6_grade_curves.json")


if __name__ == "__main__":
    main()
