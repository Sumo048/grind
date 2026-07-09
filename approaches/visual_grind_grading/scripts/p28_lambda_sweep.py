"""p28 — λ STRESS-TEST / SWEEP of the multi-session smooth-anchor term (Term 2).

Escalation past p27's STOP GATE (human-approved). p27 left one question open: Term-2's
cross-session alignment gain was REAL but tiny (+0.91→+0.95) and showed NO Term-1 strain —
but only because at λ=1 the anchor loss (~0.02) is ~180× below the ordinal loss (~3.7), so
the pull was gentle and the terminals were already close. This sweep forces the issue:

    L = L_ord + λ·L_anchor ,   λ ∈ {0, 0.1, 1, 10, 100, 1000}

and measures the three trade-off curves vs λ:
  1. within-session ρ(grade, pass) per session   — Term-1 strain (does ordering break?)
  2. cross-session terminal-centroid cosine        — Term-2 alignment (do terminals fuse?)
  3. embedding dispersion mean(1−z·ĉ)              — collapse (does everything run to the pole?)

Reuses p27 VERBATIM (loader / train / readout / diagnostics) and shares its embedding cache
(`p27_emb_L{λ}_ns2_centroid_ep50_seed{sd}.npz`), so p27's already-trained λ=0 and λ=1 seeds
are reused for free; only the new λ values train.

SCOPING UNCHANGED: still grinding⊕sandpaper (two different physical surfaces) → MACHINERY
test only; no cross-session grinding-grading claim. Confounds intact (see p27 report).

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p28_lambda_sweep.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
_sp = importlib.util.spec_from_file_location("p27", HERE / "p27_multisession.py")
p27 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(p27)
sg = p27.sg
OUT, CACHE = p27.OUT, p27.CACHE
CGRIND, CSAND = p27.CGRIND, p27.CSAND


def emb(lam, sd, sessions, epochs, temp, batch, min_terminal, anchor, n_smooth, force):
    """Load cached embeddings for (λ, seed) or train — SAME cache key p27 uses."""
    cpath = CACHE / f"p27_emb_L{lam}_ns{n_smooth}_{anchor}_ep{epochs}_seed{sd}.npz"
    if cpath.exists() and not force:
        d = np.load(cpath, allow_pickle=True)
        Z = [d[f"Z{i}"] for i in range(len(sessions))]
        hist = json.loads(str(d["hist"])); diag = json.loads(str(d["diag"]))
        print(f"[cache] λ={lam} seed={sd} loaded {cpath.name}")
    else:
        print(f"=== train λ={lam} seed={sd} ===")
        _, Z, hist, diag = p27.train(sessions, epochs, lam, temp, batch, min_terminal, anchor, sd)
        np.savez_compressed(cpath, hist=json.dumps(hist), diag=json.dumps(diag),
                            **{f"Z{i}": Z[i] for i in range(len(sessions))})
        print(f"[cache] wrote {cpath.name}")
    return Z, hist, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", type=str, default="0,0.1,1,10,100,1000")
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--n_smooth", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--min_terminal", type=int, default=8)
    ap.add_argument("--anchor", choices=["centroid", "supcon"], default="centroid")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    lams = [float(x) for x in args.lams.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    sessions = p27.load_sessions(args.n_smooth, None, seed=seeds[0])
    print(f"grinding n={sessions[0]['X'].shape[0]} passes={sessions[0]['passes']} | "
          f"sandpaper n={sessions[1]['X'].shape[0]} passes={sessions[1]['passes']}")

    grid = {}          # lam -> per-seed dicts
    for lam in lams:
        rows = []
        for sd in seeds:
            Z, hist, diag = emb(lam, sd, sessions, args.epochs, args.temp, args.batch,
                                args.min_terminal, args.anchor, args.n_smooth, args.force)
            _, per = p27.readout(Z, sessions)
            rows.append(dict(seed=sd,
                             rho_grind=per[0]["rho"], rho_sand=per[1]["rho"],
                             cross_cos=round(p27.cross_terminal_cos(Z, sessions), 4),
                             disp=round(p27.dispersion(Z), 4),
                             term_g=[per[0]["terminal_mean_g"], per[1]["terminal_mean_g"]]))
        grid[lam] = rows
        m = lambda k: (round(float(np.mean([r[k] for r in rows])), 4),
                       round(float(np.std([r[k] for r in rows])), 4))
        print(f"  λ={lam:<7} ρ_grind={m('rho_grind')[0]:+.3f} ρ_sand={m('rho_sand')[0]:+.3f} "
              f"xcos={m('cross_cos')[0]:+.3f} disp={m('disp')[0]:.3f}")

    # ---- aggregate ----
    def agg(lam, k):
        v = [r[k] for r in grid[lam]]
        return float(np.mean(v)), float(np.std(v))
    summary = {str(lam): dict(rho_grind=agg(lam, "rho_grind"), rho_sand=agg(lam, "rho_sand"),
                              cross_cos=agg(lam, "cross_cos"), disp=agg(lam, "disp"))
               for lam in lams}

    # ---- figure: 3 trade-off curves vs λ (categorical x so λ=0 fits) ----
    xs = np.arange(len(lams)); xl = [("0" if l == 0 else f"{l:g}") for l in lams]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))

    def band(ax, key, color, label):
        mu = np.array([agg(l, key)[0] for l in lams]); sd = np.array([agg(l, key)[1] for l in lams])
        ax.errorbar(xs, mu, yerr=sd, fmt="o-", color=color, capsize=3, lw=2, label=label)

    band(axs[0], "rho_grind", CGRIND, "grinding"); band(axs[0], "rho_sand", CSAND, "sandpaper")
    axs[0].set_title("Term-1 strain: within-session ρ(grade,pass) vs λ", fontsize=10)
    axs[0].set_ylabel("Spearman ρ"); axs[0].set_ylim(-0.05, 1.02); axs[0].legend(fontsize=8)

    band(axs[1], "cross_cos", "#8e44ad", "cos(term_grind, term_sand)")
    axs[1].set_title("Term-2 alignment: cross-session terminal cosine vs λ", fontsize=10)
    axs[1].set_ylabel("cosine"); axs[1].set_ylim(0.4, 1.02); axs[1].legend(fontsize=8)

    band(axs[2], "disp", "#16a085", "dispersion")
    axs[2].set_title("collapse: embedding dispersion vs λ  (→0 = collapsed)", fontsize=10)
    axs[2].set_ylabel("mean(1−z·ĉ)"); axs[2].set_ylim(0, None); axs[2].legend(fontsize=8)

    for ax in axs:
        ax.set_xticks(xs); ax.set_xticklabels(xl); ax.set_xlabel("λ (anchor weight)")
        ax.grid(alpha=0.25)
    fig.suptitle("p28 λ stress-test — multi-session smooth-anchor weight sweep (3 seeds). "
                 "MACHINERY TEST ONLY (grinding⊕sandpaper terminals ≠ one goal).", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = OUT / "p28_lambda_sweep.png"; fig.savefig(p, dpi=130); plt.close(fig)
    print("wrote", p)

    # ---- json ----
    blob = dict(
        scoping="MACHINERY TEST ONLY — grinding⊕sandpaper terminals are different surfaces; "
                "λ sweep is a strain/alignment/collapse trade-off probe, not a grinding claim.",
        config=dict(lams=lams, seeds=seeds, epochs=args.epochs, n_smooth=args.n_smooth,
                    anchor=args.anchor, temp=args.temp, batch=args.batch,
                    min_terminal=args.min_terminal),
        summary=summary, per_seed={str(l): grid[l] for l in lams})
    outp = CACHE / "lambda_sweep_results.json"
    outp.write_text(json.dumps(blob, indent=2, default=float)); print("wrote", outp)

    # ---- verdict ----
    print("\n=================  λ SWEEP  =================")
    print(f"{'λ':>7} | {'ρ_grind':>8} {'ρ_sand':>8} | {'xcos':>7} | {'disp':>6}")
    for l in lams:
        print(f"{('0' if l==0 else f'{l:g}'):>7} | {agg(l,'rho_grind')[0]:+8.3f} {agg(l,'rho_sand')[0]:+8.3f} "
              f"| {agg(l,'cross_cos')[0]:+7.3f} | {agg(l,'disp')[0]:6.3f}")
    print("\n[STOP GATE] λ sweep done. STOP for review before further escalation "
          "(SupCon anchor, bigger model, more/real sessions). Machinery-only.")


if __name__ == "__main__":
    main()
