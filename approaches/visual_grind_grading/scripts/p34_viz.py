"""p34 — presentation visuals (user request):
  TASK 1  patch strips: sandpaper row + grinding row, one representative patch per level
          ordered rough→smooth, annotated with true level & PREDICTED grade (best model).
  TASK 2  average predicted grade per level, per method (SupCon, RNC, RNC+fix τ=0.5),
          separate figure for sandpaper and grinding.

Grade = z·a_smooth. Embeddings: SupCon & RNC(τ=0.1) from p32 cache; RNC+fix (τ=0.5) trained
here if absent. Patch images pulled in the SAME order as the embeddings so grades align.

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p34_viz.py
"""
from __future__ import annotations
import importlib.util
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).parent
_sp = importlib.util.spec_from_file_location("p27", HERE / "p27_multisession.py")
p27 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(p27)
sg = p27.sg; OUT, CACHE = p27.OUT, p27.CACHE
GRIT = ["P40", "P60", "P80", "P100", "P120", "P180", "P240"]
RA = {0: 87.7, 1: 60.0, 2: np.nan, 3: 52.4, 4: 32.6, 5: 19.0, 6: 19.5}


def get_emb(name, term1, sessions):
    cp = CACHE / f"{name}.npz"
    if cp.exists():
        d = np.load(cp); return [d["Z0"], d["Z1"]]
    print(f"training {name} ...")
    _, Z, _, _ = p27.train(sessions, 50, 1.0, 0.1, 256, 8, "centroid", 0, term1_fn=term1)
    np.savez_compressed(cp, Z0=Z[0], Z1=Z[1]); return Z


def patches_rgb():
    """Return (grind_imgs, grind_P), (sand_imgs, sand_P) as uint8 RGB, aligned to embeddings."""
    early = sg.gather_early(passes=range(12))
    Pg, Ug, Xg = sg.arr(early, "seam")                       # Xg (N,3,20,41) float BGR-channels
    gimg = (np.clip(Xg, 0, 1) * 255).astype(np.uint8).transpose(0, 2, 3, 1)[..., ::-1]  # →RGB
    z = np.load(p27.SAND_NPZ, allow_pickle=True)
    Ps = z["seam_P"].astype(np.int64); simg = z["seam_X"][..., ::-1]                     # BGR→RGB
    return (gimg, Pg), (simg, Ps)


def main():
    sessions = p27.load_sessions(2, None, seed=0)
    Pg, Ps = sessions[0]["P"], sessions[1]["P"]
    methods = {
        "SupCon":      get_emb("p32_emb_SupCon", sg.supcon_masked, sessions),
        "RNC (τ=0.1)": get_emb("p32_emb_RNC", sg.rnc_masked, sessions),
        "RNC+fix (τ=0.5)": get_emb("p34_emb_RNCfix", lambda z, l, s, t: sg.rnc_masked(z, l, s, 0.5), sessions),
    }
    # per-method grade per patch
    grades = {}
    for m, Z in methods.items():
        a = p27.a_smooth_from(Z, sessions)
        grades[m] = (Z[0] @ a, Z[1] @ a)                     # (grind g, sand g)

    # ---------------- TASK 2: average grade per level per method ----------------
    for di, dom, P, xlabel, ticklab in [
            (1, "sandpaper", Ps, "grit (coarse→fine = rough→smooth)", GRIT),
            (0, "grinding", Pg, "grind pass (rough→smooth)", None)]:
        lv = sorted(set(P.tolist()))
        fig, ax = plt.subplots(figsize=(8.5, 5))
        colors = {"SupCon": "#27ae60", "RNC (τ=0.1)": "#c0392b", "RNC+fix (τ=0.5)": "#e67e22"}
        for m in methods:
            g = grades[m][di]                                # 0=grind, 1=sand
            mu = [g[P == q].mean() for q in lv]; sd = [g[P == q].std() for q in lv]
            ax.errorbar(lv, mu, yerr=sd, fmt="o-", lw=2, capsize=3, color=colors[m], label=m)
        ax.set_xticks(lv)
        if ticklab: ax.set_xticklabels([ticklab[q] for q in lv])
        ax.set_xlabel(xlabel); ax.set_ylabel("average predicted grade  g = z·a_smooth")
        ax.set_title(f"{dom}: average predicted grade per level, by method\n"
                     "(higher = smoother/more-ground; want it to rise left→right)", fontsize=11)
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        p = OUT / f"p34_avg_grade_{dom}.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig)
        print("wrote", p)

    # ---------------- TASK 1: patch strips, predicted vs actual (best model) ----------------
    (gimg, gP), (simg, sP) = patches_rgb()
    best = "RNC+fix (τ=0.5)"; gg, gs = grades[best]
    rows = [("sandpaper", simg, sP, gs, GRIT), ("grinding", gimg, gP, gg, None)]
    ncol = 7
    fig, axs = plt.subplots(2, ncol, figsize=(2.0 * ncol, 5.6))
    for r, (dom, imgs, P, g, lab) in enumerate(rows):
        lv = sorted(set(P.tolist()))
        # normalize predicted grade to 0..1 across levels for a readable "grade"
        mus = np.array([g[P == q].mean() for q in lv]); pn = (mus - mus.min()) / (np.ptp(mus) + 1e-9)
        tn = (np.array(lv) - min(lv)) / (max(lv) - min(lv))     # actual, normalized
        for c in range(ncol):
            ax = axs[r][c]
            if c < len(lv):
                q = lv[c]; idx = np.where(P == q)[0]
                rep = idx[np.argmin(np.abs(g[idx] - mus[c]))]  # patch closest to level mean
                ax.imshow(imgs[rep]); ax.set_xticks([]); ax.set_yticks([])
                name = lab[q] if lab else f"pass {q}"
                extra = f"\nRa {RA[q]:.0f}µm" if (dom == "sandpaper" and not np.isnan(RA[q])) else ""
                ax.set_title(f"{name}{extra}", fontsize=9)
                ax.set_xlabel(f"actual {tn[c]:.2f}\npred {pn[c]:.2f}", fontsize=8.5,
                              color=("#2c7fb8" if r == 0 else "#c0392b"))
            else:
                ax.axis("off")
        axs[r][0].set_ylabel(dom, fontsize=12, rotation=90, labelpad=10)
    fig.suptitle("Predicted grade vs actual, per level — representative patch (model: RNC+fix τ=0.5)\n"
                 "left→right = rough→smooth. 'actual'/'pred' normalized 0(rough)→1(smooth); they should match.",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    p = OUT / "p34_patches_pred_vs_actual.png"; fig.savefig(p, dpi=135); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    main()
