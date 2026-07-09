"""p36 — grinding patches spanning the FULL WIDTH of the region_crops strip.

region_crops strip = 90 wide × 300 tall (seam runs vertically). p35 tiled it into 40×40
sub-patches (loses part of the seam cross-section per patch). Here each patch is the FULL
width (90) × H, sliding vertically only → every patch contains the whole seam cross-section
(both edges + ground surface). Tests whether full-width context grades better than sub-tiles.

Grinding = passes 0–5 (6–11 glow, unusable). Retrains SupCon / RNC / RNC+fix (τ=0.5) on
full-width grinding ⊕ sandpaper, regenerates the two deliverables.
  outputs/p36_patches_pred_vs_actual.png, p36_avg_grade_{sandpaper,grinding}.png

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p36_fullwidth.py
"""
from __future__ import annotations
import importlib.util
from pathlib import Path
import cv2, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).parent
_sp = importlib.util.spec_from_file_location("p27", HERE / "p27_multisession.py")
p27 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(p27)
sg = p27.sg; OUT, CACHE, DEV = p27.OUT, p27.CACHE, p27.DEV
RC = OUT / "region_crops"
GRIT = ["P40", "P60", "P80", "P100", "P120", "P180", "P240"]
RA = {0: 87.7, 1: 60.0, 2: np.nan, 3: 52.4, 4: 32.6, 5: 19.0, 6: 19.5}
PH, ST, PASSES, N_SMOOTH = 40, 8, range(6), 2       # patch = FULL_WIDTH × 40, stride 8 vertical


def patchify_fullwidth():
    imgs, P = [], []
    for p in PASSES:
        im = cv2.imread(str(RC / f"pass_{p:02d}.png"))      # (300,90,3) BGR
        H, W = im.shape[:2]
        ys = list(range(0, H - PH + 1, ST))
        if ys[-1] != H - PH: ys.append(H - PH)              # include last strip
        for y in ys:
            imgs.append(im[y:y + PH, 0:W]); P.append(p)     # FULL width, 40 tall
    X = np.stack(imgs); P = np.array(P, np.int64)
    Xf = (X.astype(np.float32) / 255).transpose(0, 3, 1, 2)  # (N,3,40,90) BGR ch
    print(f"full-width grinding: {len(P)} patches shape {X.shape[1:]}, passes {sorted(set(P.tolist()))}")
    return Xf, P, X[..., ::-1]


def main():
    Xf, Pg, gimg = patchify_fullwidth()
    base = p27.load_sessions(N_SMOOTH, None, seed=0)
    passes = sorted(set(Pg.tolist()))
    term = np.array([p in passes[-N_SMOOTH:] for p in Pg])
    grind = dict(name="grinding", color="#c0392b", X=torch.from_numpy(Xf).to(DEV), P=Pg,
                 terminal=term, passes=passes, label="grind pass (rough→smooth), full-width")
    sessions = [grind, base[1]]; Ps = sessions[1]["P"]
    z = np.load(p27.SAND_NPZ, allow_pickle=True); simg = z["seam_X"][..., ::-1]

    methods = {"SupCon": sg.supcon_masked, "RNC (τ=0.1)": sg.rnc_masked,
               "RNC+fix (τ=0.5)": lambda a, l, s, t: sg.rnc_masked(a, l, s, 0.5)}
    from scipy.stats import spearmanr
    grades, rho = {}, {}
    for m, fn in methods.items():
        print(f"training {m} ...")
        _, Z, _, _ = p27.train(sessions, 50, 1.0, 0.1, 256, 8, "centroid", 0, term1_fn=fn)
        a = p27.a_smooth_from(Z, sessions)
        grades[m] = (Z[0] @ a, Z[1] @ a)
        rho[m] = (float(spearmanr(grades[m][0], Pg).statistic),
                  float(spearmanr(grades[m][1], Ps).statistic))
        print(f"  {m}: in-sample ρ grind={rho[m][0]:+.3f} sand={rho[m][1]:+.3f}")

    col = {"SupCon": "#27ae60", "RNC (τ=0.1)": "#c0392b", "RNC+fix (τ=0.5)": "#e67e22"}
    for di, dom, P, xl, tk in [(1, "sandpaper", Ps, "grit (coarse→fine)", GRIT),
                               (0, "grinding", Pg, "grind pass (rough→smooth)", None)]:
        lv = sorted(set(P.tolist())); fig, ax = plt.subplots(figsize=(8.5, 5))
        for m in methods:
            g = grades[m][di]; mu = [g[P == q].mean() for q in lv]; sd = [g[P == q].std() for q in lv]
            ax.errorbar(lv, mu, yerr=sd, fmt="o-", lw=2, capsize=3, color=col[m],
                        label=f"{m}  ρ={rho[m][di]:+.2f}")
        ax.set_xticks(lv)
        if tk: ax.set_xticklabels([tk[q] for q in lv])
        ax.set_xlabel(xl); ax.set_ylabel("average predicted grade  g = z·a_smooth")
        ax.set_title(f"{dom}: avg predicted grade per level "
                     f"{'(grinding = FULL-WIDTH region_crops)' if dom=='grinding' else ''}", fontsize=10)
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        p = OUT / f"p36_avg_grade_{dom}.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig)
        print("wrote", p)

    # task1 strip
    best = "RNC+fix (τ=0.5)"; gg, gs = grades[best]
    rows = [("sandpaper", simg, Ps, gs, GRIT), ("grinding", gimg, Pg, gg, None)]
    ncol = 7; fig, axs = plt.subplots(2, ncol, figsize=(2.0 * ncol, 5.8))
    for r, (dom, imgs, P, g, lab) in enumerate(rows):
        lv = sorted(set(P.tolist()))
        mus = np.array([g[P == q].mean() for q in lv]); pn = (mus - mus.min()) / (np.ptp(mus) + 1e-9)
        tn = (np.array(lv) - min(lv)) / (max(lv) - min(lv))
        for c in range(ncol):
            ax = axs[r][c]
            if c < len(lv):
                q = lv[c]; idx = np.where(P == q)[0]; rep = idx[np.argmin(np.abs(g[idx] - mus[c]))]
                ax.imshow(imgs[rep]); ax.set_xticks([]); ax.set_yticks([])
                nm = lab[q] if lab else f"pass {q}"
                extra = f"\nRa {RA[q]:.0f}µm" if (dom == "sandpaper" and not np.isnan(RA[q])) else ""
                ax.set_title(f"{nm}{extra}", fontsize=9)
                ax.set_xlabel(f"actual {tn[c]:.2f}\npred {pn[c]:.2f}", fontsize=8.5,
                              color=("#2c7fb8" if r == 0 else "#c0392b"))
            else:
                ax.axis("off")
        axs[r][0].set_ylabel(dom, fontsize=12, labelpad=10)
    fig.suptitle("Predicted grade vs actual — FULL-WIDTH grinding patches (region_crops) + sandpaper\n"
                 "model RNC+fix τ=0.5; grinding patch = whole seam cross-section (90×40).", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    p = OUT / "p36_patches_pred_vs_actual.png"; fig.savefig(p, dpi=135); plt.close(fig); print("wrote", p)


if __name__ == "__main__":
    main()
