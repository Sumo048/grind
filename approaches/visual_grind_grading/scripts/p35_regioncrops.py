"""p35 — rebuild grinding patches from the CLEAN seam crops (region_crops), not gather_early.

Why: gather_early cropped a FIXED seam-ROI polygon over 'clean' (spark/glow-gated) frames —
but that gate does NOT exclude the grinder/clamp/arm, so tool pixels leaked into the grinding
patches (visible in p34). `outputs/region_crops/pass_XX.png` are the correct source:
perspective-warped hand-picked seam quads (90×300), one per pass, tool-free.

Findings on region_crops: passes 0–5 are clean metal seam; passes 6–11 are solid blue/glow
(same glow that killed them before) → grinding usable = passes 0–5 (now tool-free). Each pass
is ONE frame → patchifying gives many correlated patches from a single image (pass≡image
confound total) — fine, grinding grading is already RED/unclaimed; this just makes the patches
honestly show the ground surface.

Regenerates p34's two deliverables with clean grinding patches:
  outputs/p35_patches_pred_vs_actual.png,  p35_avg_grade_{sandpaper,grinding}.png
Also saves cache/grind_regioncrops_patches.npz (grind-schema).

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p35_regioncrops.py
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
PS, ST, PASSES = 40, 10, range(6)              # 40×40 patch, stride 10, clean passes 0–5
N_SMOOTH = 2


def patchify_regioncrops():
    """Tile region_crops passes 0–5 into (N,3,40,40) patches. Returns X(float BGR-ch), P, rgb uint8."""
    imgs, P = [], []
    for p in PASSES:
        im = cv2.imread(str(RC / f"pass_{p:02d}.png"))         # (300,90,3) BGR
        H, W = im.shape[:2]
        for y in range(0, H - PS + 1, ST):
            for x in range(0, W - PS + 1, ST):
                imgs.append(im[y:y + PS, x:x + PS]); P.append(p)
    X = np.stack(imgs)                                          # (N,40,40,3) BGR uint8
    P = np.array(P, np.int64)
    Xf = (X.astype(np.float32) / 255).transpose(0, 3, 1, 2)    # (N,3,40,40) BGR channels
    np.savez_compressed(CACHE / "grind_regioncrops_patches.npz",
                        seam_X=X, seam_P=P, seam_U=np.array([f"{p}_rc" for p in P]))
    print(f"region_crops grinding: {len(P)} patches, passes {sorted(set(P.tolist()))}")
    return Xf, P, X[..., ::-1]                                  # rgb for display


def build_sessions(Xf, Pg):
    base = p27.load_sessions(N_SMOOTH, None, seed=0)            # [grind(old), sand]
    passes = sorted(set(Pg.tolist()))
    term = np.array([p in passes[-N_SMOOTH:] for p in Pg])
    grind = dict(name="grinding", color="#c0392b", X=torch.from_numpy(Xf).to(DEV), P=Pg,
                 terminal=term, passes=passes, label="grind pass (rough→smooth), region_crops")
    return [grind, base[1]]                                     # clean grind ⊕ sand


def main():
    Xf, Pg, gimg = patchify_regioncrops()
    sessions = build_sessions(Xf, Pg)
    Ps = sessions[1]["P"]
    z = np.load(p27.SAND_NPZ, allow_pickle=True); simg = z["seam_X"][..., ::-1]

    methods = {
        "SupCon":         sg.supcon_masked,
        "RNC (τ=0.1)":    sg.rnc_masked,
        "RNC+fix (τ=0.5)": lambda a, l, s, t: sg.rnc_masked(a, l, s, 0.5),
    }
    grades = {}
    for m, fn in methods.items():
        print(f"training {m} on region_crops grinding ⊕ sandpaper ...")
        _, Z, _, _ = p27.train(sessions, 50, 1.0, 0.1, 256, 8, "centroid", 0, term1_fn=fn)
        a = p27.a_smooth_from(Z, sessions)
        grades[m] = (Z[0] @ a, Z[1] @ a)                       # (grind g, sand g)

    # ---- TASK 2: avg grade per level per method ----
    col = {"SupCon": "#27ae60", "RNC (τ=0.1)": "#c0392b", "RNC+fix (τ=0.5)": "#e67e22"}
    for di, dom, P, xl, tk in [(1, "sandpaper", Ps, "grit (coarse→fine)", GRIT),
                               (0, "grinding", Pg, "grind pass (rough→smooth)", None)]:
        lv = sorted(set(P.tolist())); fig, ax = plt.subplots(figsize=(8.5, 5))
        for m in methods:
            g = grades[m][di]
            mu = [g[P == q].mean() for q in lv]; sd = [g[P == q].std() for q in lv]
            ax.errorbar(lv, mu, yerr=sd, fmt="o-", lw=2, capsize=3, color=col[m], label=m)
        ax.set_xticks(lv)
        if tk: ax.set_xticklabels([tk[q] for q in lv])
        ax.set_xlabel(xl); ax.set_ylabel("average predicted grade  g = z·a_smooth")
        ax.set_title(f"{dom}: average predicted grade per level, by method "
                     f"{'(grinding = CLEAN region_crops, tool-free)' if dom=='grinding' else ''}\n"
                     "(higher = smoother; want rise left→right)", fontsize=10)
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        p = OUT / f"p35_avg_grade_{dom}.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig)
        print("wrote", p)

    # ---- TASK 1: patch strips, predicted vs actual (RNC+fix) ----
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
                q = lv[c]; idx = np.where(P == q)[0]
                rep = idx[np.argmin(np.abs(g[idx] - mus[c]))]
                ax.imshow(imgs[rep]); ax.set_xticks([]); ax.set_yticks([])
                nm = lab[q] if lab else f"pass {q}"
                extra = f"\nRa {RA[q]:.0f}µm" if (dom == "sandpaper" and not np.isnan(RA[q])) else ""
                ax.set_title(f"{nm}{extra}", fontsize=9)
                ax.set_xlabel(f"actual {tn[c]:.2f}\npred {pn[c]:.2f}", fontsize=8.5,
                              color=("#2c7fb8" if r == 0 else "#c0392b"))
            else:
                ax.axis("off")
        axs[r][0].set_ylabel(dom, fontsize=12, labelpad=10)
    fig.suptitle("Predicted grade vs actual — CLEAN grinding patches (region_crops, tool-free) + sandpaper\n"
                 "model RNC+fix τ=0.5; left→right rough→smooth; actual/pred normalized 0→1.", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    p = OUT / "p35_patches_pred_vs_actual.png"; fig.savefig(p, dpi=135); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    main()
