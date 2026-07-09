"""p29 — encoder × anchor-form variants of the p27 multi-session loss (approved escalation).

2×2 grid at the safe default λ=1 (from p28):
    encoder ∈ {shallow Enc (3 conv), deep EncDeep (6 conv)}
    anchor  ∈ {centroid attraction (default), SupCon-form terminal class}

Reuses p27's loader/train/readout verbatim (train now takes an `enc_fn`). Reports the same
in-sample diagnostics as p27 — within-session ρ per session (Term-1), cross-session terminal
cosine (Term-2), dispersion (collapse) — so the four configs are apples-to-apples. Caches
embeddings per (enc, anchor, seed) at `p29_emb_*` for reuse by p31 (correspondence).

SCOPING unchanged: grinding⊕sandpaper = different surfaces → machinery test; no grinding claim.

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p29_variants.py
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

ENCODERS = {"shallow": sg.Enc, "deep": sg.EncDeep}
ANCHORS = ["centroid", "supcon"]


def get(enc, anchor, sd, sessions, ep, temp, batch, mt, n_smooth, lam, force):
    cpath = CACHE / f"p29_emb_{enc}_{anchor}_L{lam}_ns{n_smooth}_ep{ep}_seed{sd}.npz"
    if cpath.exists() and not force:
        d = np.load(cpath, allow_pickle=True)
        Z = [d[f"Z{i}"] for i in range(len(sessions))]
        print(f"[cache] {enc}/{anchor} seed={sd} loaded")
    else:
        print(f"=== train {enc}/{anchor} seed={sd} ===")
        _, Z, hist, diag = p27.train(sessions, ep, lam, temp, batch, mt, anchor, sd,
                                     enc_fn=ENCODERS[enc])
        np.savez_compressed(cpath, hist=json.dumps(hist), diag=json.dumps(diag),
                            **{f"Z{i}": Z[i] for i in range(len(sessions))})
        print(f"[cache] wrote {cpath.name}")
    return Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--n_smooth", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--min_terminal", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    sessions = p27.load_sessions(args.n_smooth, None, seed=seeds[0])
    configs = [(e, a) for e in ENCODERS for a in ANCHORS]
    res = {}
    for enc, anchor in configs:
        rows = []
        for sd in seeds:
            Z = get(enc, anchor, sd, sessions, args.epochs, args.temp, args.batch,
                    args.min_terminal, args.n_smooth, args.lam, args.force)
            _, per = p27.readout(Z, sessions)
            rows.append(dict(rho_grind=per[0]["rho"], rho_sand=per[1]["rho"],
                             cross_cos=round(p27.cross_terminal_cos(Z, sessions), 4),
                             disp=round(p27.dispersion(Z), 4)))
        m = {k: (round(float(np.mean([r[k] for r in rows])), 4),
                 round(float(np.std([r[k] for r in rows])), 4)) for k in rows[0]}
        res[f"{enc}/{anchor}"] = dict(per_seed=rows, mean=m)
        print(f"  [{enc}/{anchor}] ρ_grind={m['rho_grind'][0]:+.3f} ρ_sand={m['rho_sand'][0]:+.3f} "
              f"xcos={m['cross_cos'][0]:+.3f} disp={m['disp'][0]:.3f}")

    # ---- figure: grouped bars over the 4 configs ----
    names = list(res.keys()); x = np.arange(len(names))
    metrics = [("rho_grind", "ρ within-session (grinding)", "#c0392b"),
               ("rho_sand", "ρ within-session (sandpaper)", "#2c7fb8"),
               ("cross_cos", "cross-session terminal cosine", "#8e44ad"),
               ("disp", "embedding dispersion", "#16a085")]
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, (k, title, c) in zip(axs, metrics):
        mu = [res[n]["mean"][k][0] for n in names]; sd = [res[n]["mean"][k][1] for n in names]
        ax.bar(x, mu, yerr=sd, color=c, alpha=0.85, capsize=4)
        for xi, v in zip(x, mu):
            ax.text(xi, v, f"{v:+.2f}" if k != "disp" else f"{v:.3f}", ha="center",
                    va="bottom", fontsize=8)
        ax.set_title(title, fontsize=10); ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8); ax.grid(alpha=0.25, axis="y")
    fig.suptitle("p29 encoder × anchor variants (λ=1, 3 seeds) — in-sample diagnostics. "
                 "MACHINERY TEST ONLY.", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = OUT / "p29_variants.png"; fig.savefig(p, dpi=130); plt.close(fig)
    print("wrote", p)

    outp = CACHE / "variants_results.json"
    outp.write_text(json.dumps(dict(
        scoping="MACHINERY TEST ONLY; in-sample diagnostics; grinding⊕sandpaper ≠ one goal.",
        config=dict(seeds=seeds, epochs=args.epochs, lam=args.lam, n_smooth=args.n_smooth),
        results=res), indent=2, default=float))
    print("wrote", outp)

    print("\n=================  VARIANTS (in-sample)  =================")
    print(f"{'config':>18} | {'ρ_grind':>8} {'ρ_sand':>8} | {'xcos':>7} | {'disp':>6}")
    for n in names:
        m = res[n]["mean"]
        print(f"{n:>18} | {m['rho_grind'][0]:+8.3f} {m['rho_sand'][0]:+8.3f} | "
              f"{m['cross_cos'][0]:+7.3f} | {m['disp'][0]:6.3f}")
    print("\n[note] in-sample ρ is confounded (grinding pass≡recording, sandpaper grit≡image); "
          "held-out grading quality is p30.")


if __name__ == "__main__":
    main()
