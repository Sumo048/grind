"""Rank-N-Contrast (RNC, Zha et al. NeurIPS 2023) grading under the SAME confound
control the SupCon work used. Only the training LOSS changes vs p18/p21 — encoder,
init, illum-norm, native-overlap patches, LOPO folds, seeds, batch, optimizer, and
anchor-distance inference are imported VERBATIM from shared_grading.py.

Confound (the whole point): pass ≡ session ≡ grinding level, 1:1. RNC rewards ANY
monotone-with-label embedding direction, so it can satisfy the ordering by tracking
session drift (exposure/WB/warmup) without ever seeing grinding. The ONLY valid
success criterion is the ROI-vs-non-ROI control:
    RNC signal real  ⇔  |ρ_ROI| significant  AND  |ρ_ROI| > |ρ_non-ROI|.
|ρ_ROI| alone means nothing here.

STOP GATE: autonomous run does SupCon-baseline + RNC-pure on ROI + control, then
STOPS. Combined loss (L_SupCon+λ·L_RNC) is an escalation — implemented behind
--combined but NOT run without a human first reading the ROI-vs-control verdict.

Usage:
    python p25_rnc.py                # SupCon + RNC-pure, seam + plate  (default)
    python p25_rnc.py --combined     # ALSO run RNC-combined (escalation, post-review)
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
_sp = importlib.util.spec_from_file_location("shared_grading", HERE / "shared_grading.py")
sg = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(sg)

OUT = sg.OUT
CACHE = sg.CACHE
SEEDS = [0, 1, 2]        # same seed set as p21
EP = 50                  # == p21 EP_SUPCON, held identical for RNC (apples-to-apples)
CSEAM, CPLATE = "#c0392b", "#2c7fb8"


def perm_p(mz, ks):
    """Exact permutation test: p = frac of K! label perms with |ρ| ≥ |ρ_obs|.
    K=6 → 720 perms, exact. Significance of monotone ordering of the 6-pass curve."""
    obs = abs(spearmanr(mz, ks).statistic)
    ks = np.asarray(ks); cnt = tot = 0
    for pm in itertools.permutations(range(len(ks))):
        tot += 1
        if abs(spearmanr(mz, ks[list(pm)]).statistic) >= obs - 1e-12:
            cnt += 1
    return obs, cnt / tot


def run_method(name, loss_fn, early):
    """Run seam(ROI) + plate(non-ROI control) for one loss. Returns full result dict."""
    out = {}
    for region in ("seam", "plate"):
        P, U, X = sg.arr(early, region)
        ks, mz, sd, rho_curve, raw = sg.seeded_z(sg.train_perpass, (P, X, EP, loss_fn), SEEDS)
        # per-seed |ρ| (p18-style headline) + mean-curve ρ (p21-style)
        per_seed_rho = [float(spearmanr([d[int(k)] for k in ks], ks).statistic) for d in raw]
        obs_abs, p = perm_p(mz, ks)
        out[region] = {
            "rho_curve": round(float(rho_curve), 3),          # ρ of seed-averaged z curve (p21 style)
            "abs_rho_curve": round(abs(float(rho_curve)), 3),
            "rho_seeds": [round(r, 3) for r in per_seed_rho],  # per-seed ρ (p18 style)
            "abs_rho_mean": round(float(np.mean(np.abs(per_seed_rho))), 3),
            "perm_p": round(float(p), 4),                      # exact permutation p-value
            "n_patches": int(len(P)),
            "ks": [int(k) for k in ks],
            "mean_z": [round(float(v), 4) for v in mz],
            "std_z": [round(float(v), 4) for v in sd],
            "per_seed_per_pass_ghat": raw,                     # per-fold(=pass) per-seed ĝ(q)
        }
        tag = "ROI/seam" if region == "seam" else "non-ROI control/plate"
        print(f"  [{name} {tag:22s}] |ρ|curve={out[region]['abs_rho_curve']:.3f}  "
              f"|ρ|seedmean={out[region]['abs_rho_mean']:.3f}  perm_p={out[region]['perm_p']:.3f}  "
              f"n={out[region]['n_patches']}")
    return out


def decision(m):
    """Non-negotiable decision rule for one method's {seam,plate} result."""
    roi, ctrl = m["seam"]["abs_rho_curve"], m["plate"]["abs_rho_curve"]
    sig = m["seam"]["perm_p"] < 0.05
    real = bool(sig and roi > ctrl)
    return {"abs_rho_ROI": roi, "abs_rho_nonROI": ctrl, "gap": round(roi - ctrl, 3),
            "ROI_significant": sig, "ROI_perm_p": m["seam"]["perm_p"],
            "signal_real": real,
            "verdict": ("GREEN" if real else "RED"),
            "reason": ("|ρ_ROI| significant and > |ρ_non-ROI|" if real else
                       ("|ρ_ROI| not significant" if not sig else
                        "control orders passes ≥ ROI ⇒ ordering the SESSION, not the grind"))}


def panel(ax, m, title):
    s, p = m["seam"], m["plate"]
    ks = np.array(s["ks"])
    ax.errorbar(ks, s["mean_z"], yerr=s["std_z"], fmt="o-", color=CSEAM, capsize=3, lw=2,
                label=f"seam / ROI (ground)  ρ={m['seam']['rho_curve']:+.2f}")
    ax.errorbar(ks, p["mean_z"], yerr=p["std_z"], fmt="s--", color=CPLATE, capsize=3, lw=2,
                label=f"non-ROI control (same session/light)  ρ={m['plate']['rho_curve']:+.2f}")
    z = (ks - ks.mean()) / (ks.std() + 1e-9)
    ax.plot(ks, z, ":", color="gray", lw=1.2, label="ideal monotone (ref)")
    ax.set_title(title, fontsize=10); ax.set_xlabel("true pass (ground amount →)")
    ax.set_ylabel("predicted grade (z-scored)"); ax.set_xticks(ks)
    ax.legend(fontsize=7); ax.grid(alpha=0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combined", action="store_true",
                    help="ALSO run RNC-combined (escalation; only after human reads verdict)")
    ap.add_argument("--lam", type=float, default=1.0, help="λ for combined loss [INFERRED]")
    args = ap.parse_args()

    early = sg.gather_early(passes=range(6))
    print(f"early seam patches={len(early['seam'][0])}  plate={len(early['plate'][0])}")

    methods = {
        "SupCon":   sg.supcon,
        "RNC-pure": sg.rnc,
    }
    if args.combined:
        methods["RNC-combined"] = sg.combined_loss(args.lam)

    results, dec = {}, {}
    for name, fn in methods.items():
        print(f"\n=== {name} ===")
        results[name] = run_method(name, fn, early)
        dec[name] = decision(results[name])

    # ---- figure ----
    order = [n for n in ("SupCon", "RNC-pure", "RNC-combined") if n in results]
    fig, axs = plt.subplots(1, len(order), figsize=(6.4 * len(order), 4.7), squeeze=False)
    for ax, name in zip(axs[0], order):
        panel(ax, results[name], f"{name} (anchor-ordinal) — early 0–5, native overlap\n"
                                 f"|ρ_ROI|={dec[name]['abs_rho_ROI']:.2f}  "
                                 f"|ρ_ctrl|={dec[name]['abs_rho_nonROI']:.2f}  "
                                 f"→ {dec[name]['verdict']}")
    fig.suptitle("RNC vs SupCon grading — z-scored predicted grade vs true pass "
                 "(seam/ROI vs non-ROI control; mean±std over seeds)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    figp = OUT / "p25_rnc_grading.png"
    fig.savefig(figp, dpi=130); plt.close(fig)
    print(f"\nwrote {figp}")

    # ---- cache json ----
    CACHE.mkdir(parents=True, exist_ok=True)
    blob = {"config": {"seeds": SEEDS, "epochs": EP, "temp": 0.1, "lam": args.lam,
                       "sim": "cosine [INFERRED]", "patch": f"{sg.PW}x{sg.PH} native ROI-width",
                       "stride": [sg.SX, sg.SY], "passes": "0-5 early dense-clean",
                       "combined_run": args.combined},
            "methods": results, "decision": dec}
    outp = CACHE / "rnc_results.json"
    outp.write_text(json.dumps(blob, indent=2))
    print(f"wrote {outp}")

    print("\n===================  DECISION RULE  ===================")
    for name in order:
        d = dec[name]
        print(f"{name:13s} |ρ_ROI|={d['abs_rho_ROI']:.3f} (p={d['ROI_perm_p']:.3f})  "
              f"|ρ_nonROI|={d['abs_rho_nonROI']:.3f}  gap={d['gap']:+.3f}  -> {d['verdict']}")
    print("RNC signal real ⇔ |ρ_ROI| significant AND |ρ_ROI| > |ρ_non-ROI|.")
    if not args.combined:
        print("\n[STOP GATE] SupCon + RNC-pure done on ROI+control. RNC-combined deferred.")
        print("            Read reports/rnc_grading.md before any escalation.")


if __name__ == "__main__":
    main()
