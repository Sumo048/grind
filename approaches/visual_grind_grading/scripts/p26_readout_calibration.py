"""p26 — fix the SCALE COMPRESSION of the anchor-expectation grade readout.

The grade ĝ_i = Σ_c w_ic·c (softmax-weighted anchor pass index) is a convex combination
of training pass indices → it structurally shrinks toward the mean (gain < 1), worse for
RNC than SupCon. This script keeps the LOSS, ENCODER, TRAINING, LOPO folds and seeds
IDENTICAL to shared_grading (imported verbatim) and only swaps the READOUT:

  1. anchor        — the existing readout (τ'=0.1 softmax expectation)   [baseline]
  2. anchor+affine — ĝ_cal = α·ĝ+β, α,β LSQ on training passes (c≠q)
  3. τ'-tuned      — same anchor readout, inference-only τ' sweep
  4. linear-probe  — ridge z→pass fit on training passes only (LOPO-fair), predict q

Diagnostics: per method×region gain (slope of ĝ(q) vs q) + end residuals; anchor–anchor
cosine matrix per method (flatter ⇒ more shrink). SupCon + RNC-pure, seam(ROI) + plate(ctrl).

CAVEAT: this is READOUT CALIBRATION, not signal. It does not change the RED verdict
(|ρ_control| ≥ |ρ_ROI|); scale ≠ grinding validity. See report.

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p26_readout_calibration.py
"""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
_sp = importlib.util.spec_from_file_location("shared_grading", HERE / "shared_grading.py")
sg = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(sg)

OUT = sg.OUT; CACHE = sg.CACHE; DEV = sg.DEV
REPORTS = sg.ROOT / "approaches/visual_grind_grading/reports"
import os
SEEDS = [int(s) for s in os.environ.get("P26_SEEDS", "0,1,2").split(",")]
EP = int(os.environ.get("P26_EP", 50))   # == shared_grading / p25
TAUS = [0.01, 0.03, 0.05, 0.1, 0.3]
LAMBDAS = [1e-2, 1e-1, 1.0, 10.0, 100.0]
METHODS = {"SupCon": sg.supcon, "RNC-pure": sg.rnc}
REGIONS = ["seam", "plate"]


# ---- training recipe: IDENTICAL to shared_grading.train_perpass (verbatim body) ----
def _train(Xtr, ytr, loss_fn, ep):
    net = sg.Enc().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr).to(DEV); yt = torch.from_numpy(ytr).to(DEV); n = len(ytr)
    for _ in range(ep):
        perm = torch.randperm(n, device=DEV); net.train()
        for k in range(0, n, 256):
            idx = perm[k:k + 256]
            if len(idx) < 4: continue
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                z = net(sg.illum_norm(Xt[idx])); loss = loss_fn(z.float(), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return net


def _embed(net, X):
    net.eval()
    with torch.no_grad():
        return F.normalize(net(sg.illum_norm(torch.from_numpy(X).to(DEV))).float(), dim=1).cpu().numpy()


def _anchors(Z, P, trp):
    a = np.stack([Z[P == c].mean(0) for c in trp])
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)


def _anchor_ghat(Zq, anc, trp, tau):
    s = (Zq @ anc.T) / tau
    s = s - s.max(1, keepdims=True)                 # stabilize (τ'→0 = hard nearest anchor)
    w = np.exp(s); w /= w.sum(1, keepdims=True)
    return w @ np.asarray(trp, np.float32)


def _ridge(Ztr, ytr, Zte, lam):
    mu = Ztr.mean(0); my = ytr.mean()
    Zc = Ztr - mu; yc = ytr - my
    beta = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Zc.shape[1]), Zc.T @ yc)
    return (Zte - mu) @ beta + my


def _pick_lambda(Ztr, ytr, trp):
    """LOPO-within-train: leave one TRAIN pass out, pick λ minimising pass-mean MSE."""
    best, bl = 1e18, LAMBDAS[0]
    for lam in LAMBDAS:
        err = 0.0
        for p in trp:
            m = ytr != p
            pr = _ridge(Ztr[m], ytr[m].astype(float), Ztr[ytr == p], lam)
            err += (pr.mean() - p) ** 2
        if err < best: best, bl = err, lam
    return bl


def slope(ks, g):
    ks = np.asarray(ks, float); g = np.asarray(g, float)
    return float(np.polyfit(ks, g, 1)[0])


def run_method_region(P, U, X, loss_fn):
    passes = sorted(set(P.tolist()))
    # accumulate per-seed per-pass ĝ for every readout
    acc = {r: {q: [] for q in passes} for r in
           ["anchor", "affine", "ridge"] + [f"tau_{t}" for t in TAUS]}
    for sd in SEEDS:
        torch.manual_seed(sd); np.random.seed(sd)
        for q in passes:
            tr, te = P != q, P == q
            net = _train(X[tr], P[tr], loss_fn, EP)
            Z = _embed(net, X)
            del net; torch.cuda.empty_cache()
            trp = sorted(set(P[tr].tolist())); anc = _anchors(Z[tr], P[tr], trp)
            # anchor at each tau (inference only)
            g_te, g_tr = {}, {}
            for t in TAUS:
                g_te[t] = _anchor_ghat(Z[te], anc, trp, t)
                g_tr[t] = _anchor_ghat(Z[tr], anc, trp, t)
                acc[f"tau_{t}"][q].append(float(g_te[t].mean()))
            acc["anchor"][q].append(float(g_te[0.1].mean()))
            # affine: LSQ α,β on TRAIN (ĝ@0.1 vs true), apply held-out
            A = np.c_[g_tr[0.1], np.ones(len(g_tr[0.1]))]
            ab, *_ = np.linalg.lstsq(A, P[tr].astype(float), rcond=None)
            acc["affine"][q].append(float((g_te[0.1] * ab[0] + ab[1]).mean()))
            # ridge probe: train-only fit
            lam = _pick_lambda(Z[tr], P[tr].astype(float), trp)
            acc["ridge"][q].append(float(_ridge(Z[tr], P[tr].astype(float), Z[te], lam).mean()))
    # collapse seeds -> per-pass mean curve; metrics
    out = {}
    for r, perpass in acc.items():
        ks = passes; curve = [float(np.mean(perpass[q])) for q in ks]
        out[r] = dict(ks=ks, ghat=[round(c, 4) for c in curve],
                      gain=round(slope(ks, curve), 4),
                      rho=round(float(spearmanr(curve, ks).statistic), 4),
                      end_resid=[round(curve[0] - ks[0], 3), round(curve[-1] - ks[-1], 3)])
    return out


def anchor_cosine(P, X, loss_fn):
    """Full-data (no holdout) anchor–anchor cosine matrix per method (seed 0)."""
    torch.manual_seed(0); np.random.seed(0)
    net = _train(X, P, loss_fn, EP); Z = _embed(net, X); del net; torch.cuda.empty_cache()
    passes = sorted(set(P.tolist())); anc = _anchors(Z, P, passes)
    M = anc @ anc.T
    return passes, [[round(float(M[i, j]), 3) for j in range(len(passes))] for i in range(len(passes))]


def pick_tau_row(rr):
    """τ'-tuned = τ' whose gain is closest to 1 while keeping |ρ| >= anchor|ρ|−0.1."""
    base = abs(rr["anchor"]["rho"]); best, bt = 1e9, 0.1
    for t in TAUS:
        d = rr[f"tau_{t}"]
        if abs(d["rho"]) >= base - 0.1 and abs(d["gain"] - 1) < best:
            best, bt = abs(d["gain"] - 1), t
    return bt


def main():
    early = sg.gather_early(passes=range(6))
    results, cosmats = {}, {}
    for mname, loss in METHODS.items():
        results[mname] = {}
        for region in REGIONS:
            P, U, X = sg.arr(early, region)
            print(f"[{mname} {region}] n={len(P)} …")
            rr = results[mname][region] = run_method_region(P, U, X, loss)
            bt = pick_tau_row(rr); rr["tau_tuned"] = dict(**rr[f"tau_{bt}"], tau=bt)
            a = rr["anchor"]
            print(f"   anchor gain={a['gain']:+.2f} ρ={a['rho']:+.2f} end={a['end_resid']} | "
                  f"affine gain={rr['affine']['gain']:+.2f} ρ={rr['affine']['rho']:+.2f} | "
                  f"ridge gain={rr['ridge']['gain']:+.2f} ρ={rr['ridge']['rho']:+.2f} | "
                  f"τ'={bt} gain={rr['tau_tuned']['gain']:+.2f} ρ={rr['tau_tuned']['rho']:+.2f}")
        pP, pU, pX = sg.arr(early, "seam")
        cosmats[mname] = dict(zip(("passes", "cos"), anchor_cosine(pP, pX, loss)))
        offdiag = np.array(cosmats[mname]["cos"])[~np.eye(6, dtype=bool)].mean()
        print(f"   [{mname}] seam anchor cos off-diag mean={offdiag:.3f} (higher ⇒ flatter ⇒ more shrink)")

    _figure(results)
    _dump(results, cosmats)


def _figure(results):
    readouts = [("anchor", "anchor (old)"), ("affine", "anchor+affine"),
                ("tau_tuned", "τ′-tuned"), ("ridge", "linear-probe (ridge)")]
    cols = [("SupCon", "seam"), ("SupCon", "plate"), ("RNC-pure", "seam"), ("RNC-pure", "plate")]
    fig, axs = plt.subplots(len(readouts), len(cols), figsize=(16, 13), sharex=True)
    for i, (rk, rlabel) in enumerate(readouts):
        for j, (m, reg) in enumerate(cols):
            ax = axs[i][j]; d = results[m][reg][rk]; ks = d["ks"]
            ax.plot([0, 5], [0, 5], "--", color="gray", lw=1.2)
            ax.plot(ks, d["ghat"], "o-", lw=2,
                    color=("#c0392b" if reg == "seam" else "#2c7fb8"))
            ax.set_title(f"{m}/{'ROI' if reg=='seam' else 'ctrl'} · gain={d['gain']:+.2f} ρ={d['rho']:+.2f}",
                         fontsize=9)
            ax.set_xticks(ks); ax.grid(alpha=0.25)
            if j == 0: ax.set_ylabel(rlabel + "\npredicted grade", fontsize=9)
            if i == len(readouts) - 1: ax.set_xlabel("true pass")
    fig.suptitle("Readout scale calibration — predicted grade vs true pass (y=x dashed). "
                 "Rows=readout, cols=method/region. Calibration ≠ signal: control still orders ⇒ RED unchanged.",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = OUT / "p26_readout_calibration.png"; fig.savefig(p, dpi=125); plt.close(fig)
    print("wrote", p)


def _dump(results, cosmats):
    # table
    rows = []
    for m in METHODS:
        for reg in REGIONS:
            for rk in ["anchor", "affine", "tau_tuned", "ridge"]:
                d = results[m][reg][rk]
                rows.append((rk, m, reg, d["gain"], d["rho"]))
    print("\nreadout × method × region → gain, ρ")
    for rk, m, reg, g, r in rows:
        print(f"  {rk:11s} {m:9s} {reg:5s}  gain={g:+.3f}  ρ={r:+.3f}")
    # extend existing rnc_results.json (preserve prior keys)
    jp = CACHE / "rnc_results.json"
    j = json.loads(jp.read_text())
    j["readout_calibration"] = dict(
        note="p26: readout-only scale fix; loss/training/folds/seeds identical to p25. "
             "Calibration NOT signal — RED verdict (|ρ_ctrl|≥|ρ_ROI|) unchanged.",
        taus=TAUS, lambdas=LAMBDAS, seeds=SEEDS, epochs=EP,
        results=results, anchor_cosine=cosmats)
    jp.write_text(json.dumps(j, indent=2))
    print("updated", jp)


if __name__ == "__main__":
    main()
