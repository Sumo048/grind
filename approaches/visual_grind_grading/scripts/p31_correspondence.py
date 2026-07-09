"""p31 — CROSS-DOMAIN CORRESPONDENCE: does the multi-session model learn a SHARED roughness
axis linking partially-ground and partially-sanded patches, or just two separately-ordered
clusters force-joined at the terminal anchor? (approved escalation)

Uses a trained joint model's embeddings from the p29 cache (default shallow/centroid, seed 0).
No training here — pure analysis of the learned unit-sphere embeddings:

  1. cross-domain centroid cosine matrix (6 grind passes × 7 sand grits) — is there a monotone
     "rough↔coarse … smooth↔fine" diagonal, or is it flat/blocky?
  2. domain separation — mean intra-grind vs intra-sand vs INTER-domain cosine. Are the two
     domains one interleaved manifold or two separate blobs?
  3. roughness-match test — regress cross-domain patch cosine on roughness-distance
     |rank_i − rank_j|. Negative slope ⇒ equally-rough cross-domain patches ARE closer (shared
     axis); ≈0 ⇒ no correspondence beyond the forced terminal.
  4. joint PCA(2D) — colored by domain, by ordinal, and by progress-grade g.

HONEST FRAME: grinding (metal, 20×41) and sandpaper (yellow AlOx, 64×64) are different
materials; strong prior is that colour/material dominates ⇒ domains separate and any
"correspondence" is the forced anchor, not learned physical-roughness matching. This script
just measures which it is.

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p31_correspondence.py --enc shallow --anchor centroid
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
_sp = importlib.util.spec_from_file_location("p27", HERE / "p27_multisession.py")
p27 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(p27)
sg = p27.sg
OUT, CACHE = p27.OUT, p27.CACHE
GRIT = ["P40", "P60", "P80", "P100", "P120", "P180", "P240"]


def centroids(Z, P):
    levels = sorted(set(P.tolist()))
    C = np.stack([Z[P == q].mean(0) for q in levels])
    C /= (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    return levels, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", default="shallow"); ap.add_argument("--anchor", default="centroid")
    ap.add_argument("--lam", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_smooth", type=int, default=2); ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args()

    emb = CACHE / f"p29_emb_{args.enc}_{args.anchor}_L{args.lam}_ns{args.n_smooth}_ep{args.epochs}_seed{args.seed}.npz"
    if not emb.exists():
        raise SystemExit(f"missing {emb.name} — run p29 first")
    d = np.load(emb, allow_pickle=True)
    sessions = p27.load_sessions(args.n_smooth, None, seed=args.seed)
    Zg, Zs = d["Z0"], d["Z1"]; Pg, Ps = sessions[0]["P"], sessions[1]["P"]
    a = p27.a_smooth_from([Zg, Zs], sessions)

    # ---- 1. cross-domain centroid cosine matrix ----
    gl, Cg = centroids(Zg, Pg); sl, Cs = centroids(Zs, Ps)
    M = Cg @ Cs.T                                            # (6 passes, 7 grits)
    gr = (np.array(gl) - min(gl)) / (max(gl) - min(gl))     # grind rank 0..1
    sr = (np.array(sl) - min(sl)) / (max(sl) - min(sl))     # sand  rank 0..1
    # roughness-match on centroids: cos vs |gr_i - sr_j|
    dd, cc = [], []
    for i in range(len(gl)):
        for j in range(len(sl)):
            dd.append(abs(gr[i] - sr[j])); cc.append(M[i, j])
    cent_slope = float(np.polyfit(dd, cc, 1)[0]); cent_r = float(pearsonr(dd, cc)[0])
    # nearest sand grit per grind pass, is the pairing monotone?
    nn_j = M.argmax(1); nn_corr = float(spearmanr(gl, [sl[j] for j in nn_j]).statistic)

    # ---- 2. domain separation ----
    def offmean(C):
        m = C @ C.T; return float(m[~np.eye(len(C), dtype=bool)].mean())
    intra_g, intra_s, inter = offmean(Cg), offmean(Cs), float(M.mean())
    # per-patch global (subsample for speed)
    rng = np.random.RandomState(0)
    gi = rng.choice(len(Zg), min(3000, len(Zg)), replace=False)
    si = rng.choice(len(Zs), min(3000, len(Zs)), replace=False)
    zg, zs = Zg[gi], Zs[si]
    patch_inter = float((zg @ zs.T).mean())
    patch_intra_g = float((zg @ zg.T)[~np.eye(len(zg), dtype=bool)].mean())
    patch_intra_s = float((zs @ zs.T)[~np.eye(len(zs), dtype=bool)].mean())

    # ---- 3. roughness-match at patch level (cross-domain pairs) ----
    grk = {q: r for q, r in zip(gl, gr)}; srk = {q: r for q, r in zip(sl, sr)}
    gr_p = np.array([grk[q] for q in Pg[gi]]); sr_p = np.array([srk[q] for q in Ps[si]])
    D = np.abs(gr_p[:, None] - sr_p[None, :]).ravel()        # roughness distance
    Cpair = (zg @ zs.T).ravel()                              # cosine
    sub = rng.choice(len(D), min(200000, len(D)), replace=False)
    patch_slope = float(np.polyfit(D[sub], Cpair[sub], 1)[0]); patch_r = float(pearsonr(D[sub], Cpair[sub])[0])

    # ---- 4. joint PCA(2D) ----
    Zall = np.concatenate([Zg, Zs]); mu = Zall.mean(0)
    U, S, Vt = np.linalg.svd(Zall - mu, full_matrices=False)
    PC = (Zall - mu) @ Vt[:2].T
    ng = len(Zg); PCg, PCs = PC[:ng], PC[ng:]
    gall = Zall @ a

    # ---------------- figure ----------------
    fig = plt.figure(figsize=(17, 9)); gsp = fig.add_gridspec(2, 3)

    # heatmap
    ax = fig.add_subplot(gsp[0, 0])
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(sl))); ax.set_xticklabels([GRIT[q] for q in sl], fontsize=8)
    ax.set_yticks(range(len(gl))); ax.set_yticklabels([f"pass {q}" for q in gl], fontsize=8)
    ax.set_xlabel("sandpaper grit (coarse→fine)"); ax.set_ylabel("grind pass (rough→smooth)")
    for i in range(len(gl)):
        for j in range(len(sl)):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                    color="w" if M[i, j] < M.max() * 0.7 else "k", fontsize=6)
    ax.set_title(f"cross-domain centroid cosine\nroughness-match slope={cent_slope:+.2f} "
                 f"(r={cent_r:+.2f}); ideal<0", fontsize=9); fig.colorbar(im, ax=ax, fraction=0.046)

    # domain separation bars
    ax = fig.add_subplot(gsp[0, 1])
    labels = ["intra\ngrind", "intra\nsand", "INTER\ndomain"]
    vals = [patch_intra_g, patch_intra_s, patch_inter]
    ax.bar(range(3), vals, color=["#c0392b", "#2c7fb8", "#7f8c8d"], alpha=0.85)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:+.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("mean patch cosine")
    ax.set_title("domain separation (per-patch)\ninter≪intra ⇒ separate blobs", fontsize=9); ax.grid(alpha=0.25, axis="y")

    # roughness-match scatter (patch)
    ax = fig.add_subplot(gsp[0, 2])
    hb = ax.hexbin(D[sub], Cpair[sub], gridsize=30, cmap="Greys", mincnt=1)
    xs = np.linspace(0, 1, 20); ax.plot(xs, np.polyval([patch_slope, np.polyval(np.polyfit(D[sub], Cpair[sub], 1), 0)], xs),
                                        "r-", lw=2)
    ax.set_xlabel("cross-domain roughness distance |rank_g − rank_s|")
    ax.set_ylabel("patch cosine")
    ax.set_title(f"roughness-match (patch pairs)\nslope={patch_slope:+.3f} (r={patch_r:+.2f}); <0 ⇒ shared axis",
                 fontsize=9)

    # PCA by domain+ordinal
    ax = fig.add_subplot(gsp[1, 0])
    ax.scatter(PCg[:, 0], PCg[:, 1], c=Pg, cmap="Reds", s=4, alpha=0.4, label="grinding")
    ax.scatter(PCs[:, 0], PCs[:, 1], c=Ps, cmap="Blues", s=4, alpha=0.4, label="sandpaper")
    ax.set_title("joint PCA(2D) — hue=ordinal within domain\n(red=grind, blue=sand)", fontsize=9)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(fontsize=7)

    # PCA colored by grade g
    ax = fig.add_subplot(gsp[1, 1])
    sc = ax.scatter(PC[:, 0], PC[:, 1], c=gall, cmap="plasma", s=4, alpha=0.5)
    fig.colorbar(sc, ax=ax, fraction=0.046, label="grade g=z·a_smooth")
    ax.set_title("joint PCA(2D) colored by progress-grade g\n(shared axis direction)", fontsize=9)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")

    # centroid trajectories in PCA
    ax = fig.add_subplot(gsp[1, 2])
    PCcg = (Cg - mu) @ Vt[:2].T; PCcs = (Cs - mu) @ Vt[:2].T
    ax.plot(PCcg[:, 0], PCcg[:, 1], "o-", color="#c0392b", lw=2, label="grind passes")
    ax.plot(PCcs[:, 0], PCcs[:, 1], "s-", color="#2c7fb8", lw=2, label="sand grits")
    for i, q in enumerate(gl): ax.annotate(str(q), PCcg[i], fontsize=7, color="#c0392b")
    for j, q in enumerate(sl): ax.annotate(str(q), PCcs[j], fontsize=7, color="#2c7fb8")
    ax.scatter(*((a - mu) @ Vt[:2].T), marker="*", s=250, c="gold", edgecolor="k",
               zorder=5, label="a_smooth")
    ax.set_title("centroid trajectories + shared anchor\n(do terminals meet at ★?)", fontsize=9)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(fontsize=7)

    fig.suptitle(f"p31 cross-domain correspondence — {args.enc}/{args.anchor} model. "
                 f"Does a SHARED roughness axis link ground & sanded patches, or just a forced anchor?",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = OUT / f"p31_correspondence_{args.enc}_{args.anchor}.png"; fig.savefig(p, dpi=125); plt.close(fig)
    print("wrote", p)

    blob = dict(
        config=dict(enc=args.enc, anchor=args.anchor, lam=args.lam, seed=args.seed),
        cross_matrix=dict(grind_passes=gl, sand_grits=sl,
                          cos=[[round(float(M[i, j]), 3) for j in range(len(sl))] for i in range(len(gl))]),
        centroid_roughness_match=dict(slope=round(cent_slope, 4), pearson_r=round(cent_r, 4),
                                      note="cos vs |rank_g-rank_s|; slope<0 ⇒ equally-rough closer"),
        patch_roughness_match=dict(slope=round(patch_slope, 4), pearson_r=round(patch_r, 4)),
        nearest_grit_monotone_rho=round(nn_corr, 4),
        domain_separation=dict(intra_grind_centroid=round(intra_g, 4), intra_sand_centroid=round(intra_s, 4),
                               inter_centroid=round(inter, 4),
                               patch_intra_grind=round(patch_intra_g, 4), patch_intra_sand=round(patch_intra_s, 4),
                               patch_inter=round(patch_inter, 4)),
        terminal_cross_cos=round(float(p27.cross_terminal_cos([Zg, Zs], sessions)), 4),
        pca_var_explained=[round(float(v), 4) for v in (S[:2] ** 2 / (S ** 2).sum())])
    outp = CACHE / f"correspondence_{args.enc}_{args.anchor}.json"
    outp.write_text(json.dumps(blob, indent=2, default=float)); print("wrote", outp)

    print("\n=================  CORRESPONDENCE  =================")
    print(f"config: {args.enc}/{args.anchor}")
    print(f"domain separation (patch cos): intra_grind={patch_intra_g:+.3f} intra_sand={patch_intra_s:+.3f} "
          f"INTER={patch_inter:+.3f}")
    print(f"roughness-match slope (patch)={patch_slope:+.3f} (r={patch_r:+.2f})  centroid={cent_slope:+.3f}")
    print(f"nearest-grit monotone ρ={nn_corr:+.3f} | terminal cross-cos={blob['terminal_cross_cos']:+.3f}")
    print(f"PCA var explained (PC1,PC2)={blob['pca_var_explained']}")
    sep = "separate blobs" if patch_inter < min(patch_intra_g, patch_intra_s) - 0.05 else \
        "NOT cleanly separated (inter ≈/> intra)"
    axis = ("SHARED roughness-ordered axis (equally-rough cross-domain patches closer)"
            if patch_slope < -0.1 else "no shared roughness axis")
    print(f"\nread: domains {sep}; slope={patch_slope:+.2f} ⇒ {axis}. "
          f"(relative-rank co-registration, NOT absolute physical roughness — see report.)")


if __name__ == "__main__":
    main()
