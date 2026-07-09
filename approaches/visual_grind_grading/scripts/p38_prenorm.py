"""p38 — 2D representation on the RAW encoder output, BEFORE F.normalize (not on the sphere).

p37 showed the "ring/sphere" look is a unit-normalization projection artifact. Here we skip
the normalize and visualize the raw head output `net(illum_norm(x))` directly. Note: the
losses (SupCon/RNC) normalize z internally, so the raw MAGNITUDE is a free, unoptimized
byproduct — this shows whatever the network happens to put there. Distance metric = Euclidean
(magnitude now counts). Grinding = clean region_crops ⊕ sandpaper.

Layout: 2 rows (PCA, t-SNE) × 3 cols (SupCon, RNC τ=0.1, RNC+fix τ=0.5).
blue = grinding (light rough→dark smooth), red = sandpaper (light coarse→dark fine).

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p38_prenorm.py
"""
from __future__ import annotations
import importlib.util
from pathlib import Path
import numpy as np, torch
from scipy.stats import spearmanr
from sklearn.manifold import TSNE
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).parent
_p35 = importlib.util.spec_from_file_location("p35", HERE / "p35_regioncrops.py")
p35 = importlib.util.module_from_spec(_p35); _p35.loader.exec_module(p35)
p27 = p35.p27; sg = p27.sg; OUT, CACHE, DEV = p27.OUT, p27.CACHE, p27.DEV


def raw_embed(net, sessions, chunk=2048):
    """Encoder head output WITHOUT F.normalize (raw, off-sphere)."""
    net.eval(); out = []
    with torch.no_grad():
        for s in sessions:
            zs = []
            for k in range(0, s["X"].shape[0], chunk):
                zs.append(net(sg.illum_norm(s["X"][k:k + chunk])).float().cpu().numpy())
            out.append(np.concatenate(zs))
    return out


def pca2(X):
    mu = X.mean(0); _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return (X - mu) @ Vt[:2].T, (np.linalg.svd(X - mu, compute_uv=False) ** 2)


def grade_dist_corr_euc(Z, grade, splits, n=8000, seed=0):
    rng = np.random.RandomState(seed); ds, dg = [], []
    for idx in splits:
        z, g = Z[idx], grade[idx]
        i, j = rng.randint(0, len(z), n), rng.randint(0, len(z), n)
        ds.append(np.linalg.norm(z[i] - z[j], axis=1)); dg.append(np.abs(g[i] - g[j]))
    return float(spearmanr(np.concatenate(ds), np.concatenate(dg)).statistic)


def main():
    Xf, Pg, _ = p35.patchify_regioncrops()
    sessions = p35.build_sessions(Xf, Pg); Ps = sessions[1]["P"]
    methods = {"SupCon": sg.supcon_masked, "RNC (τ=0.1)": sg.rnc_masked,
               "RNC+fix (τ=0.5)": lambda a, l, s, t: sg.rnc_masked(a, l, s, 0.5)}
    raw = {}
    for m, fn in methods.items():
        cp = CACHE / f"p38_rawemb_{m.split()[0]}.npz"
        if cp.exists():
            d = np.load(cp); raw[m] = [d["Z0"], d["Z1"]]
        else:
            print(f"training {m} ...")
            net, _, _, _ = p27.train(sessions, 50, 1.0, 0.1, 256, 8, "centroid", 0, term1_fn=fn)
            Z = raw_embed(net, sessions); np.savez_compressed(cp, Z0=Z[0], Z1=Z[1]); raw[m] = Z

    rng = np.random.RandomState(0)
    gi = np.arange(len(Pg))
    si = np.concatenate([rng.choice(np.where(Ps == q)[0], min(400, (Ps == q).sum()), replace=False)
                         for q in sorted(set(Ps.tolist()))])
    gnorm = (Pg[gi] - Pg[gi].min()) / (Pg[gi].max() - Pg[gi].min())
    snorm = (Ps[si] - Ps[si].min()) / (Ps[si].max() - Ps[si].min())
    grade_all = np.concatenate([gnorm, snorm])

    mnames = list(methods)
    fig, axs = plt.subplots(2, 3, figsize=(19, 12))
    for col, m in enumerate(mnames):
        Zg, Zs = raw[m][0][gi], raw[m][1][si]
        Zall = np.concatenate([Zg, Zs]); ng = len(Zg)
        norms = np.linalg.norm(Zall, axis=1)
        splits = [np.arange(ng), np.arange(ng, len(Zall))]
        corr = grade_dist_corr_euc(Zall, grade_all, splits)
        P2p, evr = pca2(Zall); pc12 = (evr[:2].sum() / evr.sum())
        projs = {"PCA": P2p,
                 "t-SNE": TSNE(n_components=2, perplexity=30, init="pca",
                               random_state=0).fit_transform(Zall)}
        for row, (pname, P2) in enumerate(projs.items()):
            ax = axs[row][col]
            sca = ax.scatter(P2[:ng, 0], P2[:ng, 1], c=gnorm, cmap="Blues", s=14, vmin=-0.15, vmax=1)
            scb = ax.scatter(P2[ng:, 0], P2[ng:, 1], c=snorm, cmap="Reds", s=14, vmin=-0.15, vmax=1)
            extra = f"  PC1+2={pc12:.2f}" if pname == "PCA" else ""
            ax.set_title(f"{m} · {pname}\ngrade↔dist ρ={corr:.2f}  ‖z‖={norms.mean():.1f}±{norms.std():.1f}{extra}",
                         fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(pname + " (RAW, pre-normalize)", fontsize=11)
                cb1 = fig.colorbar(sca, ax=ax, fraction=0.045, location="left", pad=0.02)
                cb1.set_label("grind pass rough→smooth", fontsize=7)
                cb2 = fig.colorbar(scb, ax=ax, fraction=0.045, location="left", pad=0.09)
                cb2.set_label("sand grit coarse→fine", fontsize=7)
    fig.suptitle("RAW embedding (BEFORE F.normalize, off-sphere): SupCon vs RNC vs RNC+fix.  "
                 "blue=grinding (light rough→dark smooth), red=sandpaper (light coarse→dark fine).\n"
                 "‖z‖ = raw magnitude (unconstrained — loss normalizes internally, so this is a free byproduct). "
                 "Distance = Euclidean.", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = OUT / "p38_prenorm_repr2d.png"; fig.savefig(p, dpi=125); plt.close(fig); print("wrote", p)
    for m in mnames:
        Zall = np.concatenate([raw[m][0][gi], raw[m][1][si]]); n = np.linalg.norm(Zall, axis=1)
        print(f"{m}: ‖z‖raw = {n.mean():.2f}±{n.std():.2f}  (min {n.min():.2f} max {n.max():.2f})")


if __name__ == "__main__":
    main()
