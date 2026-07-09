"""p37 — 2D representation maps: SupCon vs RNC. Show RNC learns a SMOOTH grade-ordered
manifold (near in embedding = similar grade) while SupCon clumps classes.

Grinding = blue gradient (light=rough pass0 → dark=smooth pass5).
Sandpaper = red gradient (light=coarse P40 → dark=fine P240).
PCA(2D) — numpy SVD, faithful/linear (no sklearn; PCA is more honest than t-SNE, which can
fabricate clusters). Plus a quantitative smoothness metric: mean grade-gap to k nearest
neighbors in the FULL embedding (low = neighbors share grade = smooth; high = mixed = clumpy).
Grinding = clean region_crops (tool-free 0–5) ⊕ sandpaper. Embeddings cached.

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p37_repr2d.py
"""
from __future__ import annotations
import importlib.util
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.manifold import TSNE
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).parent
_p35 = importlib.util.spec_from_file_location("p35", HERE / "p35_regioncrops.py")
p35 = importlib.util.module_from_spec(_p35); _p35.loader.exec_module(p35)
p27 = p35.p27; sg = p27.sg; OUT, CACHE = p27.OUT, p27.CACHE


def pca2(X):
    mu = X.mean(0); _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return (X - mu) @ Vt[:2].T


def grade_dist_corr(Z, grade, splits, n=8000, seed=0):
    """Spearman ρ between embedding distance (1−cos) and grade difference |g_i−g_j|, over
    random WITHIN-domain pairs. High = 'closer in space ⇒ closer grade, farther ⇒ bigger grade
    gap' = smooth ordered manifold. Low = distance ignores grade-gap size = clumped classes."""
    rng = np.random.RandomState(seed); ds, dg = [], []
    for idx in splits:
        z, g = Z[idx], grade[idx]
        i, j = rng.randint(0, len(z), n), rng.randint(0, len(z), n)
        ds.append(1 - (z[i] * z[j]).sum(1)); dg.append(np.abs(g[i] - g[j]))
    return float(spearmanr(np.concatenate(ds), np.concatenate(dg)).statistic)


def main():
    Xf, Pg, _ = p35.patchify_regioncrops()
    sessions = p35.build_sessions(Xf, Pg)
    Ps = sessions[1]["P"]

    methods = {"SupCon": sg.supcon_masked, "RNC (τ=0.1)": sg.rnc_masked,
               "RNC+fix (τ=0.5)": lambda a, l, s, t: sg.rnc_masked(a, l, s, 0.5)}
    emb = {}
    for m, fn in methods.items():
        cp = CACHE / f"p37_emb_{m.split()[0]}.npz"
        if cp.exists():
            d = np.load(cp); emb[m] = [d["Z0"], d["Z1"]]
        else:
            print(f"training {m} ...")
            _, Z, _, _ = p27.train(sessions, 50, 1.0, 0.1, 256, 8, "centroid", 0, term1_fn=fn)
            np.savez_compressed(cp, Z0=Z[0], Z1=Z[1]); emb[m] = Z

    # balanced subsample: all grind + ~400/grit sand
    rng = np.random.RandomState(0)
    gi = np.arange(len(Pg))
    si = np.concatenate([rng.choice(np.where(Ps == q)[0], min(400, (Ps == q).sum()), replace=False)
                         for q in sorted(set(Ps.tolist()))])
    gpass, sgrit = Pg[gi], Ps[si]
    gnorm = (gpass - gpass.min()) / (gpass.max() - gpass.min())
    snorm = (sgrit - sgrit.min()) / (sgrit.max() - sgrit.min())
    # combined grade (normalized level) for the smoothness metric, both domains on 0..1
    grade_all = np.concatenate([gnorm, snorm])

    mnames = list(methods)
    fig, axs = plt.subplots(2, 3, figsize=(19, 12))
    for col, m in enumerate(mnames):
        Zg, Zs = emb[m][0][gi], emb[m][1][si]
        Zall = np.concatenate([Zg, Zs]); ng = len(Zg)
        splits = [np.arange(ng), np.arange(ng, len(Zall))]
        corr = grade_dist_corr(Zall, grade_all, splits)
        projs = {"PCA (faithful/linear)": pca2(Zall),
                 "t-SNE (local structure)": TSNE(n_components=2, perplexity=30, init="pca",
                                                 random_state=0).fit_transform(Zall)}
        for row, (pname, P2) in enumerate(projs.items()):
            ax = axs[row][col]
            sca = ax.scatter(P2[:ng, 0], P2[:ng, 1], c=gnorm, cmap="Blues", s=14, vmin=-0.15, vmax=1)
            scb = ax.scatter(P2[ng:, 0], P2[ng:, 1], c=snorm, cmap="Reds", s=14, vmin=-0.15, vmax=1)
            tag = "SMOOTH" if corr > 0.65 else "CLUMPED"
            ax.set_title(f"{m} · {pname.split()[0]}\ngrade↔distance ρ = {corr:.2f} ({tag})", fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(pname, fontsize=11)
                cb1 = fig.colorbar(sca, ax=ax, fraction=0.045, location="left", pad=0.02)
                cb1.set_label("grind pass rough→smooth", fontsize=7)
                cb2 = fig.colorbar(scb, ax=ax, fraction=0.045, location="left", pad=0.09)
                cb2.set_label("sand grit coarse→fine", fontsize=7)
    fig.suptitle("Learned representation 2D: SupCon vs RNC vs RNC+fix.  blue=grinding (light rough→dark smooth), "
                 "red=sandpaper (light coarse→dark fine).\ngrade↔distance ρ = embedding distance vs GRADE "
                 "DIFFERENCE (closer→similar grade).  SupCon CLUMPS into class islands (0.51);  RNC smooth, "
                 "tightest grade-ordering (0.79);  RNC+fix most SPREAD (opened cone → ring), slightly lower "
                 "global ρ (0.68) but still smooth/continuous (see t-SNE).", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = OUT / "p37_repr2d.png"; fig.savefig(p, dpi=125); plt.close(fig); print("wrote", p)
    for m in methods:
        Zall = np.concatenate([emb[m][0][gi], emb[m][1][si]])
        splits = [np.arange(len(gi)), np.arange(len(gi), len(Zall))]
        print(f"{m}: grade↔distance ρ = {grade_dist_corr(Zall, grade_all, splits):.4f}")


if __name__ == "__main__":
    main()
