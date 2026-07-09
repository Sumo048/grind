"""p32 — SupCon vs RNC (session-masked Term-1), two deliverables:

  FIG 1  grade vs GROUND TRUTH, both losses:
         · sandpaper held-out (leave-angle-out) grade vs REAL HIROX Ra (µm)   [real GT]
         · sandpaper held-out (leave-grit-out)  grade vs grit ordinal          [unseen level]
         · grinding  held-out (leave-pass-out)  grade vs pass  [CONFOUNDED — pass≡recording]
  FIG 2  the SHARED cross-domain roughness axis, both losses:
         · 6×7 grind-pass × sand-grit centroid-cosine heatmap
         · joint PCA(2D) colored by progress-grade g
         · both domains' grade distributions on the common axis (do rough/coarse & smooth/fine overlap?)

Term-1 ∈ {RNC = sg.rnc_masked (ordinal), SupCon = sg.supcon_masked (per-pass clusters, NO
order)}; both with centroid anchor (λ=1), shallow encoder (the better generalizer, p30).
Grade = z·a_smooth, a_smooth from TRAIN terminals. All folds cached (resumable).

SCOPING unchanged: sandpaper GT (Ra) is real; grinding "GT" is pass index = CONFOUNDED.
Machinery/method test; no cross-session grinding claim.

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p32_supcon_vs_rnc.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
_sp = importlib.util.spec_from_file_location("p27", HERE / "p27_multisession.py")
p27 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(p27)
sg = p27.sg
OUT, CACHE, DEV = p27.OUT, p27.CACHE, p27.DEV
TERM1 = {"RNC": sg.rnc_masked, "SupCon": sg.supcon_masked}
COL = {"RNC": "#c0392b", "SupCon": "#27ae60"}
RA = {0: 87.7, 1: 60.0, 2: np.nan, 3: 52.4, 4: 32.6, 5: 19.0, 6: 19.5}
GRIT = ["P40", "P60", "P80", "P100", "P120", "P180", "P240"]


def masked_session(s, mask):
    idx = np.where(mask)[0]; P = s["P"][idx]
    return dict(name=s["name"], X=s["X"][torch.from_numpy(idx).to(DEV)], P=P,
                terminal=s["terminal"][idx], passes=sorted(set(P.tolist())), label=s["label"])


def train_eval(full, train_masks, term1_fn, seed, cfg):
    torch.manual_seed(seed); np.random.seed(seed)
    tr = [masked_session(full[i], train_masks[i]) for i in range(len(full))]
    net = sg.Enc().to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    sampler = sg.SessionStratifiedSampler([dict(P=s["P"], terminal=s["terminal"]) for s in tr],
                                          batch_size=cfg["batch"], min_terminal=cfg["mt"], seed=seed)
    for ep in range(cfg["ep"]):
        net.train()
        for spec in sampler.batches(ep):
            zs, ps, ss, ts = [], [], [], []
            for si, idx in spec:
                it = torch.from_numpy(idx).to(DEV)
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    z = net(sg.illum_norm(tr[si]["X"][it]))
                zs.append(z.float()); ps.append(torch.from_numpy(tr[si]["P"][idx]).to(DEV))
                ss.append(torch.full((len(idx),), si, device=DEV, dtype=torch.long))
                ts.append(torch.from_numpy(tr[si]["terminal"][idx]).to(DEV))
            Z = torch.cat(zs); P = torch.cat(ps); S = torch.cat(ss); T = torch.cat(ts)
            L = term1_fn(Z, P, S, cfg["temp"])
            La, _ = sg.smooth_anchor(Z, T); L = L + cfg["lam"] * La
            opt.zero_grad(); L.backward(); opt.step()
    Zf = p27.embed_all(net, full)
    zt = np.concatenate([Zf[i][train_masks[i] & full[i]["terminal"]] for i in range(len(full))])
    a = zt.mean(0); a /= (np.linalg.norm(a) + 1e-9)
    del net; torch.cuda.empty_cache()
    return Zf, a


# ---------- protocols (cached scalars) ----------
def run_all(full, angle, cfg, cache, force):
    res = {}
    for loss, fn in TERM1.items():
        print(f"\n=== Term-1 = {loss} ===")
        # angle-out (3 seeds): per-grit held-out grade + Ra corr
        ao = []
        for sd in cfg["seeds_angle"]:
            key = f"{loss}_lao_s{sd}"
            if key in cache and not force:
                ao.append(cache[key])
            else:
                masks = [np.ones(len(full[0]["P"]), bool), angle <= 12]
                Zf, a = train_eval(full, masks, fn, sd, cfg)
                te = angle >= 13; g = Zf[1][te] @ a; grit = full[1]["P"][te]
                gl = sorted(set(grit.tolist()))
                d = dict(rho=float(spearmanr(g, grit).statistic),
                         per_grit=[float(g[grit == q].mean()) for q in gl],
                         per_grit_sd=[float(g[grit == q].std()) for q in gl], grits=gl)
                gg = [d["per_grit"][i] for i, q in enumerate(gl) if not np.isnan(RA[q])]
                ra = [RA[q] for q in gl if not np.isnan(RA[q])]
                d["ra_rho"] = float(spearmanr(gg, ra).statistic)
                cache[key] = d; ao.append(d)
                print(f"  [{loss} angle-out s{sd}] rho={d['rho']:+.3f} ra_rho={d['ra_rho']:+.3f}")
        # leave-grit-out (session 1) and leave-pass-out (session 0), 1 seed
        loo = {}
        for si, tag in [(1, "sand_gritout"), (0, "grind_passout")]:
            levels = full[si]["passes"]; gh = []
            for q in levels:
                key = f"{loss}_llo_{tag}_q{q}"
                if key in cache and not force:
                    gh.append(cache[key]); continue
                masks = [np.ones(len(full[i]["P"]), bool) for i in range(len(full))]
                masks[si] = full[si]["P"] != q
                Zf, a = train_eval(full, masks, fn, cfg["seed_folds"], cfg)
                gq = float((Zf[si][full[si]["P"] == q] @ a).mean())
                cache[key] = gq; gh.append(gq)
                print(f"  [{loss} {tag} q{q}] held-out g={gq:+.3f}")
            loo[tag] = dict(levels=levels, ghat=gh, rho=float(spearmanr(gh, levels).statistic))
        res[loss] = dict(angle_out=ao, **loo)
    return res


def full_joint(full, cfg, force):
    """All-patch embeddings per loss for the shared-axis analysis (seed 0)."""
    out = {}
    for loss, fn in TERM1.items():
        cp = CACHE / f"p32_emb_{loss}_seed0.npz"
        if cp.exists() and not force:
            d = np.load(cp); Z = [d["Z0"], d["Z1"]]
        else:
            print(f"=== full-joint {loss} ===")
            masks = [np.ones(len(full[i]["P"]), bool) for i in range(len(full))]
            Z, _ = train_eval(full, masks, fn, 0, cfg)
            np.savez_compressed(cp, Z0=Z[0], Z1=Z[1])
        out[loss] = Z
    return out


def corr_metrics(Z, full):
    Zg, Zs = Z; Pg, Ps = full[0]["P"], full[1]["P"]
    a = p27.a_smooth_from(Z, full)
    gl = sorted(set(Pg.tolist())); sl = sorted(set(Ps.tolist()))
    Cg = np.stack([Zg[Pg == q].mean(0) for q in gl]); Cg /= np.linalg.norm(Cg, axis=1, keepdims=True) + 1e-9
    Cs = np.stack([Zs[Ps == q].mean(0) for q in sl]); Cs /= np.linalg.norm(Cs, axis=1, keepdims=True) + 1e-9
    M = Cg @ Cs.T
    gr = {q: (q - min(gl)) / (max(gl) - min(gl)) for q in gl}
    sr = {q: (q - min(sl)) / (max(sl) - min(sl)) for q in sl}
    rng = np.random.RandomState(0)
    gi = rng.choice(len(Zg), min(3000, len(Zg)), replace=False); si = rng.choice(len(Zs), min(3000, len(Zs)), replace=False)
    D = np.abs(np.array([gr[q] for q in Pg[gi]])[:, None] - np.array([sr[q] for q in Ps[si]])[None, :]).ravel()
    C = (Zg[gi] @ Zs[si].T).ravel(); sub = rng.choice(len(D), min(150000, len(D)), replace=False)
    slope = float(np.polyfit(D[sub], C[sub], 1)[0])
    nn = float(spearmanr(gl, [sl[j] for j in M.argmax(1)]).statistic)
    return dict(M=M, gl=gl, sl=sl, slope=slope, nn=nn, a=a,
                gg=Zg @ a, gs=Zs @ a, Pg=Pg, Ps=Ps)


# ---------------------------------- figures -----------------------------------
def fig1(res, path):
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    # (a) sandpaper angle-out grade vs real Ra
    ax = axs[0]
    for loss in TERM1:
        ao = res[loss]["angle_out"]; gl = ao[0]["grits"]
        pg = np.array([[a["per_grit"][i] for a in ao] for i in range(len(gl))])  # grit×seed
        mu = pg.mean(1); sd = pg.std(1)
        ra = [RA[q] for q in gl]
        keep = [i for i, q in enumerate(gl) if not np.isnan(RA[q])]
        ax.errorbar([ra[i] for i in keep], mu[keep], yerr=sd[keep], fmt="o-", color=COL[loss],
                    capsize=3, lw=2, label=f"{loss}  ρ(g,Ra)={np.mean([a['ra_rho'] for a in ao]):+.2f}")
        for i in keep:
            ax.annotate(GRIT[gl[i]], (ra[i], mu[i]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("real HIROX Ra (µm)  ← smoother"); ax.set_ylabel("held-out grade g")
    ax.set_title("sandpaper (leave-angle-out) — grade vs REAL Ra\n[real ground truth]", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    # (b) sandpaper grit-out grade vs grit ordinal
    ax = axs[1]
    for loss in TERM1:
        d = res[loss]["sand_gritout"]
        ax.plot(d["levels"], d["ghat"], "o-", color=COL[loss], lw=2,
                label=f"{loss}  ρ={d['rho']:+.2f}")
    ax.set_xlabel("grit ordinal (0=P40→6=P240), UNSEEN"); ax.set_ylabel("held-out grade g")
    ax.set_title("sandpaper (leave-grit-out) — grade vs grit\n[unseen roughness level]", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    # (c) grinding pass-out grade vs pass
    ax = axs[2]
    for loss in TERM1:
        d = res[loss]["grind_passout"]
        ax.plot(d["levels"], d["ghat"], "s-", color=COL[loss], lw=2,
                label=f"{loss}  ρ={d['rho']:+.2f}")
    ax.set_xlabel("grind pass (0→5), UNSEEN"); ax.set_ylabel("held-out grade g")
    ax.set_title("grinding (leave-pass-out) — grade vs pass\n[CONFOUNDED: pass≡recording]", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.suptitle("p32 — model grade vs ground truth, SupCon vs RNC (session-masked Term-1, held-out). "
                 "Sandpaper Ra is real GT; grinding pass is confounded.", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(path, dpi=130); plt.close(fig)
    print("wrote", path)


def fig2(cm, full, path):
    losses = list(TERM1)
    fig, axs = plt.subplots(len(losses), 3, figsize=(16, 5 * len(losses)), squeeze=False)
    for r, loss in enumerate(losses):
        c = cm[loss]; M, gl, sl = c["M"], c["gl"], c["sl"]
        # heatmap
        ax = axs[r][0]; im = ax.imshow(M, cmap="viridis", aspect="auto", vmin=-0.2, vmax=1)
        ax.set_xticks(range(len(sl))); ax.set_xticklabels([GRIT[q] for q in sl], fontsize=7)
        ax.set_yticks(range(len(gl))); ax.set_yticklabels([f"p{q}" for q in gl], fontsize=7)
        for i in range(len(gl)):
            for j in range(len(sl)):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=5,
                        color="w" if M[i, j] < 0.6 else "k")
        ax.set_ylabel(f"{loss}\ngrind pass", fontsize=9); ax.set_xlabel("sand grit")
        ax.set_title(f"{loss}: centroid cosine (rough→smooth × coarse→fine)\n"
                     f"nearest-grit monotone ρ={c['nn']:+.2f}, match slope={c['slope']:+.2f}", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
        # joint PCA colored by grade
        ax = axs[r][1]
        Zall = np.concatenate(cm[loss]["_Z"]); mu = Zall.mean(0)
        _, _, Vt = np.linalg.svd(Zall - mu, full_matrices=False); PC = (Zall - mu) @ Vt[:2].T
        gall = np.concatenate([c["gg"], c["gs"]])
        sc = ax.scatter(PC[:, 0], PC[:, 1], c=gall, cmap="plasma", s=4, alpha=0.5)
        fig.colorbar(sc, ax=ax, fraction=0.046, label="grade g")
        ax.set_title(f"{loss}: joint PCA(2D) by grade g\n(one shared arc ⇒ shared axis)", fontsize=9)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        # shared-axis grade distributions per domain, terminals highlighted
        ax = axs[r][2]
        ax.hist(c["gg"], bins=40, color="#c0392b", alpha=0.4, density=True, label="grinding")
        ax.hist(c["gs"], bins=40, color="#2c7fb8", alpha=0.4, density=True, label="sandpaper")
        # mark rough (level 0) and smooth (max) means for each domain
        for P, g, col in [(c["Pg"], c["gg"], "#c0392b"), (c["Ps"], c["gs"], "#2c7fb8")]:
            lv = sorted(set(P.tolist()))
            ax.axvline(g[P == lv[0]].mean(), color=col, ls=":", lw=1.5)
            ax.axvline(g[P == lv[-1]].mean(), color=col, ls="-", lw=1.5)
        ax.set_title(f"{loss}: both domains on shared grade axis\n(:=rough level, —=smooth level)", fontsize=9)
        ax.set_xlabel("grade g = z·a_smooth"); ax.set_ylabel("density"); ax.legend(fontsize=7); ax.grid(alpha=0.25)
    fig.suptitle("p32 — shared cross-domain roughness axis: RNC vs SupCon. Does 'rough-grind↔coarse-sand, "
                 "smooth↔fine' hold, and does it need the ordinal (RNC)?", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(path, dpi=125); plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds_angle", type=str, default="0,1,2")
    ap.add_argument("--seed_folds", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--n_smooth", type=int, default=2); ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--min_terminal", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = dict(seeds_angle=[int(s) for s in args.seeds_angle.split(",")], seed_folds=args.seed_folds,
               ep=args.epochs, lam=args.lam, temp=args.temp, batch=args.batch, mt=args.min_terminal)

    full = p27.load_sessions(args.n_smooth, None, seed=0)
    angle = np.load(p27.SAND_NPZ, allow_pickle=True)["seam_angle"].astype(np.int64)

    cpath = CACHE / "supcon_vs_rnc_results.json"
    cache = json.loads(cpath.read_text()).get("_raw", {}) if (cpath.exists() and not args.force) else {}

    res = run_all(full, angle, cfg, cache, args.force)
    Zj = full_joint(full, cfg, args.force)
    cm = {loss: {**corr_metrics(Zj[loss], full), "_Z": Zj[loss]} for loss in TERM1}

    fig1(res, OUT / "p32_grade_vs_gt.png")
    fig2(cm, full, OUT / "p32_shared_axis.png")

    summary = {loss: dict(
        angle_out_rho=round(float(np.mean([a["rho"] for a in res[loss]["angle_out"]])), 4),
        angle_out_ra_rho=round(float(np.mean([a["ra_rho"] for a in res[loss]["angle_out"]])), 4),
        sand_gritout_rho=round(res[loss]["sand_gritout"]["rho"], 4),
        grind_passout_rho=round(res[loss]["grind_passout"]["rho"], 4),
        corr_slope=round(cm[loss]["slope"], 4), corr_nn_rho=round(cm[loss]["nn"], 4))
        for loss in TERM1}
    cpath.write_text(json.dumps(dict(config=cfg, summary=summary, _raw=cache), indent=2, default=float))
    print("wrote", cpath)

    print("\n=================  SupCon vs RNC  =================")
    print(f"{'loss':>8} | {'sand angle-out ρ':>16} {'ρ(g,Ra)':>8} | {'grit-out ρ':>10} {'pass-out ρ*':>11} | "
          f"{'corr slope':>10} {'nn-grit ρ':>9}")
    for loss in TERM1:
        s = summary[loss]
        print(f"{loss:>8} | {s['angle_out_rho']:+16.3f} {s['angle_out_ra_rho']:+8.3f} | "
              f"{s['sand_gritout_rho']:+10.3f} {s['grind_passout_rho']:+11.3f} | "
              f"{s['corr_slope']:+10.3f} {s['corr_nn_rho']:+9.3f}")
    print("* grinding pass-out CONFOUNDED. sandpaper Ra = real ground truth.")


if __name__ == "__main__":
    main()
