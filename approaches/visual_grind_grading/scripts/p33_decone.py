"""p33 — can we fix RNC's cone-collapse? Tests two hypotheses raised in review:
  (a) push negatives apart  → add a within-session UNIFORMITY term (Wang & Isola).
  (b) normalization         → batch MEAN-CENTERING before the loss (kill the common-mode axis).

RNC constrains only the ORDER of similarities, never their spread, so it is invariant to
global contraction → all embeddings collapse into a ~21° cone (dispersion 0.077). This
compresses the grade scale (p26 gain ~1/8) and shrinks the margin between roughness levels,
though it does NOT break ranking (held-out ρ 0.93).

Variants (all: session-masked ordinal Term-1 + centroid anchor λ=1, shallow enc):
  rnc            — baseline (τ=0.1)
  rnc_tau0.5     — soften the temperature
  rnc+unif0.5    — + 0.5·uniformity            (hypothesis a)
  rnc+unif1.0    — + 1.0·uniformity            (hypothesis a, stronger)
  rnc+center     — mean-center z before RNC    (hypothesis b)

Metrics: dispersion + cone-alignment (did the cone open?), held-out sandpaper angle-out
ρ(g,grit) & ρ(g,Ra) (did grading survive?), held-out grade dynamic-range (calibration), and
de-coned nearest-grit ρ (real correspondence). All cached/resumable.

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p33_decone.py
"""
from __future__ import annotations

import argparse, importlib.util, json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).parent
_p27 = importlib.util.spec_from_file_location("p27", HERE / "p27_multisession.py")
p27 = importlib.util.module_from_spec(_p27); _p27.loader.exec_module(p27)
_p32 = importlib.util.spec_from_file_location("p32", HERE / "p32_supcon_vs_rnc.py")
p32 = importlib.util.module_from_spec(_p32); _p32.loader.exec_module(p32)
sg = p27.sg; OUT, CACHE = p27.OUT, p27.CACHE
RA = {0: 87.7, 1: 60.0, 2: np.nan, 3: 52.4, 4: 32.6, 5: 19.0, 6: 19.5}


def make_term1(kind):
    R = sg.rnc_masked; U = sg.uniformity_masked
    if kind == "rnc":
        return lambda z, l, s, t: R(z, l, s, 0.1)
    if kind.startswith("rnc_tau"):                          # generic τ, e.g. rnc_tau0.5
        tau = float(kind[len("rnc_tau"):])
        return lambda z, l, s, t: R(z, l, s, tau)
    if kind.startswith("rnc+unif"):                         # generic uniformity weight
        lu = float(kind[len("rnc+unif"):])
        return lambda z, l, s, t: R(z, l, s, 0.1) + lu * U(z, s)
    if kind == "rnc+center":
        return lambda z, l, s, t: R(z - z.mean(0, keepdim=True), l, s, 0.1)
    raise ValueError(kind)


def cents(Z, P):
    lv = sorted(set(P.tolist())); C = np.stack([Z[P == q].mean(0) for q in lv])
    return lv, C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)


def full_metrics(Z, sessions):
    Zg, Zs = Z; Pg, Ps = sessions[0]["P"], sessions[1]["P"]
    a = p27.a_smooth_from(Z, sessions)
    allz = np.concatenate(Z); nc = allz.mean(0); nc /= np.linalg.norm(nc) + 1e-9
    disp = p27.dispersion(Z)
    gl, Cg = cents(Zg, Pg); sl, Cs = cents(Zs, Ps)
    align = float(np.concatenate([Cg, Cs]) @ nc).mean() if False else \
        float((np.concatenate([Cg, Cs]) @ nc).mean())
    M = Cg @ Cs.T; nn_raw = float(spearmanr(gl, [sl[j] for j in M.argmax(1)]).statistic)
    dc = lambda C: (lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9))(C - (C @ nc)[:, None] * nc)
    M2 = dc(Cg) @ dc(Cs).T; nn_dc = float(spearmanr(gl, [sl[j] for j in M2.argmax(1)]).statistic)
    gg, gs = Zg @ a, Zs @ a
    rng_s = float(max(gs[Ps == q].mean() for q in sl) - min(gs[Ps == q].mean() for q in sl))
    rho_g = float(spearmanr(gg, Pg).statistic); rho_s = float(spearmanr(gs, Ps).statistic)
    return dict(disp=round(disp, 4), align=round(align, 4), nn_raw=round(nn_raw, 4),
                nn_decone=round(nn_dc, 4), grade_range_sand=round(rng_s, 4),
                rho_grind=round(rho_g, 4), rho_sand=round(rho_s, 4))


def angle_out(sessions, angle, term1, seed, cfg):
    masks = [np.ones(len(sessions[0]["P"]), bool), angle <= 12]
    Zf, a = p32.train_eval(sessions, masks, term1, seed, cfg)
    te = angle >= 13; g = Zf[1][te] @ a; grit = sessions[1]["P"][te]
    gl = sorted(set(grit.tolist()))
    pgg = [float(g[grit == q].mean()) for q in gl]
    keep = [i for i, q in enumerate(gl) if not np.isnan(RA[q])]
    return dict(rho=float(spearmanr(g, grit).statistic),
                ra_rho=float(spearmanr([pgg[i] for i in keep], [RA[gl[i]] for i in keep]).statistic),
                grade_range=float(max(pgg) - min(pgg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="rnc,rnc_tau0.5,rnc+unif0.5,rnc+unif1.0,rnc+center")
    ap.add_argument("--seeds_angle", default="0,1")
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    variants = args.variants.split(","); seeds = [int(s) for s in args.seeds_angle.split(",")]
    cfg = dict(ep=args.epochs, lam=1.0, temp=0.1, batch=256, mt=8)

    sessions = p27.load_sessions(2, None, seed=0)
    angle = np.load(p27.SAND_NPZ, allow_pickle=True)["seam_angle"].astype(np.int64)
    cpath = CACHE / "decone_results.json"
    cache = json.loads(cpath.read_text()).get("_raw", {}) if (cpath.exists() and not args.force) else {}
    res = {}
    for v in variants:
        term1 = make_term1(v)
        # full-joint (seed 0)
        fk = f"{v}_full"
        if fk in cache and not args.force:
            fm = cache[fk]
        else:
            print(f"=== full-joint {v} ===")
            _, Z, _, _ = p27.train(sessions, cfg["ep"], 1.0, 0.1, 256, 8, "centroid", 0, term1_fn=term1)
            fm = full_metrics(Z, sessions); cache[fk] = fm
        # held-out angle-out (seeds)
        ao = []
        for sd in seeds:
            ak = f"{v}_ao_s{sd}"
            if ak in cache and not args.force:
                ao.append(cache[ak])
            else:
                print(f"=== angle-out {v} s{sd} ===")
                d = angle_out(sessions, angle, term1, sd, cfg); cache[ak] = d; ao.append(d)
        res[v] = dict(full=fm,
                      ao_rho=round(float(np.mean([a["rho"] for a in ao])), 4),
                      ao_rho_sd=round(float(np.std([a["rho"] for a in ao])), 4),
                      ao_ra=round(float(np.mean([a["ra_rho"] for a in ao])), 4),
                      ao_range=round(float(np.mean([a["grade_range"] for a in ao])), 4))
        print(f"  [{v}] disp={fm['disp']:.3f} align={fm['align']:.3f} | "
              f"angle-out ρ={res[v]['ao_rho']:+.3f} ρ(Ra)={res[v]['ao_ra']:+.3f} "
              f"grade-range={res[v]['ao_range']:.3f} | nn_decone={fm['nn_decone']:+.3f}")

    # ---- figure ----
    x = np.arange(len(variants))
    panels = [("disp", "dispersion (↑ = cone opened)", lambda v: res[v]["full"]["disp"], "#16a085"),
              ("aorho", "held-out angle-out ρ(g,grit) (↑ better)", lambda v: res[v]["ao_rho"], "#2c7fb8"),
              ("range", "held-out grade dynamic-range (↑ = less shrink)", lambda v: res[v]["ao_range"], "#e67e22"),
              ("nndc", "de-coned nearest-grit ρ (real corr., ↑)", lambda v: res[v]["full"]["nn_decone"], "#8e44ad")]
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.6))
    for ax, (k, title, fn, c) in zip(axs, panels):
        vals = [fn(v) for v in variants]
        ax.bar(x, vals, color=c, alpha=0.85)
        for xi, val in zip(x, vals):
            ax.text(xi, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
        ax.axvline(0.5, color="gray", ls=":", lw=1)  # separate baseline
        ax.set_title(title, fontsize=9); ax.set_xticks(x)
        ax.set_xticklabels(variants, rotation=25, ha="right", fontsize=7); ax.grid(alpha=0.25, axis="y")
    fig.suptitle("p33 — fixing RNC cone-collapse: uniformity (push-apart) & mean-centering (norm) vs baseline. "
                 "Goal: open the cone (panel 1) WITHOUT losing grading signal (panels 2-4).", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = OUT / "p33_decone.png"; fig.savefig(p, dpi=130); plt.close(fig); print("wrote", p)

    cpath.write_text(json.dumps(dict(config=cfg, variants=variants, results=res, _raw=cache),
                                indent=2, default=float))
    print("wrote", cpath)
    print("\n=================  DE-CONE  =================")
    print(f"{'variant':>13} | {'disp':>6} {'align':>6} | {'AO ρ':>7} {'AO ρ(Ra)':>9} {'AO range':>9} | {'nn_raw':>7} {'nn_dcone':>9}")
    for v in variants:
        f = res[v]["full"]
        print(f"{v:>13} | {f['disp']:6.3f} {f['align']:6.3f} | {res[v]['ao_rho']:+7.3f} {res[v]['ao_ra']:+9.3f} "
              f"{res[v]['ao_range']:9.3f} | {f['nn_raw']:+7.3f} {f['nn_decone']:+9.3f}")
    print("disp↑ = cone opened; AO ρ ~flat = grading kept; AO range↑ = better-calibrated grade.")


if __name__ == "__main__":
    main()
