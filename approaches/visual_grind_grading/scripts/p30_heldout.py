"""p30 — HELD-OUT grading quality: how well do the methods ACTUALLY grade, on data not
seen in training? (approved escalation)

p27/p28/p29 report IN-SAMPLE ρ (grade computed on training patches) — confounded and
inflated (grinding pass≡recording appearance, sandpaper grit≡image identity). This script
measures GENERALIZATION with three held-out protocols (grade = z·a_smooth, a_smooth built
from TRAINING terminals only):

  1. sandpaper LEAVE-ANGLE-OUT  (the real invariance test w/ ground truth) — train on camera
     angles 0–12 (+ all grinding), grade sandpaper angles 13–18. Same grits both sides, so a
     grader that only memorised per-grit appearance FAILS; one reading true texture passes.
     Also correlate per-grit predicted grade vs real HIROX Ra (µm). HEADLINE number.
  2. sandpaper LEAVE-GRIT-OUT   — hold out one grit, train on 6, predict its grade; ρ over
     the 7 held-out grits = ordinal generalization to an unseen roughness level.
  3. grinding LEAVE-PASS-OUT    — LOPO over 6 passes. CONFOUNDED (pass≡recording); reported
     for completeness with that caveat, not as grinding-grading evidence.

Encoders: shallow (Enc) + deep (EncDeep), anchor=centroid, λ=1. Reuses sg loss/sampler/
encoders + p27 loader/embed. Per-fold results cached (resumable).

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p30_heldout.py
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
SAND_NPZ = p27.SAND_NPZ
ENC = {"shallow": sg.Enc, "deep": sg.EncDeep}
# per-grit Ra (µm) from the dataset doc; P80 (ord 2) = NaN
RA = {0: 87.7, 1: 60.0, 2: np.nan, 3: 52.4, 4: 32.6, 5: 19.0, 6: 19.5}


# ------------------------------- masked training ------------------------------
def masked_session(s, mask):
    idx = np.where(mask)[0]
    P = s["P"][idx]; passes = sorted(set(P.tolist()))
    return dict(name=s["name"], X=s["X"][torch.from_numpy(idx).to(DEV)], P=P,
                terminal=s["terminal"][idx], passes=passes, label=s["label"])


def train_eval(full, train_masks, enc_fn, lam, anchor, seed, ep, temp, batch, mt):
    """Train on masked patches; return full-session embeddings + a_smooth (TRAIN terminals)."""
    torch.manual_seed(seed); np.random.seed(seed)
    tr = [masked_session(full[i], train_masks[i]) for i in range(len(full))]
    net = enc_fn().to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    sampler = sg.SessionStratifiedSampler(
        [dict(P=s["P"], terminal=s["terminal"]) for s in tr],
        batch_size=batch, min_terminal=mt, seed=seed)
    for _ in range(ep):
        net.train()
        for spec in sampler.batches(_):
            zs, ps, ss, ts = [], [], [], []
            for si, idx in spec:
                it = torch.from_numpy(idx).to(DEV)
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    z = net(sg.illum_norm(tr[si]["X"][it]))
                zs.append(z.float()); ps.append(torch.from_numpy(tr[si]["P"][idx]).to(DEV))
                ss.append(torch.full((len(idx),), si, device=DEV, dtype=torch.long))
                ts.append(torch.from_numpy(tr[si]["terminal"][idx]).to(DEV))
            Z = torch.cat(zs); P = torch.cat(ps); S = torch.cat(ss); T = torch.cat(ts)
            L = sg.rnc_masked(Z, P, S, temp)
            if lam:
                La, _ = (sg.smooth_anchor_supcon(Z, S, T, temp) if anchor == "supcon"
                         else sg.smooth_anchor(Z, T))
                L = L + lam * La
            opt.zero_grad(); L.backward(); opt.step()
    Zf = p27.embed_all(net, full)
    # a_smooth from TRAIN terminals across both sessions
    zt = np.concatenate([Zf[i][train_masks[i] & full[i]["terminal"]] for i in range(len(full))])
    a = zt.mean(0); a /= (np.linalg.norm(a) + 1e-9)
    del net; torch.cuda.empty_cache()
    return Zf, a


# ---------------------------------- protocols ---------------------------------
def leave_level_out(full, sess_i, enc, seed, cfg, cache, force):
    """LOPO over levels of session `sess_i`; return (levels, held-out mean g, ρ)."""
    levels = full[sess_i]["passes"]; g_hat = []
    for q in levels:
        key = f"llo_{full[sess_i]['name']}_{enc}_s{seed}_q{q}"
        if key in cache and not force:
            g_hat.append(cache[key]); continue
        masks = [np.ones(len(full[i]["P"]), bool) for i in range(len(full))]
        masks[sess_i] = full[sess_i]["P"] != q
        Zf, a = train_eval(full, masks, ENC[enc], cfg["lam"], "centroid", seed,
                           cfg["ep"], cfg["temp"], cfg["batch"], cfg["mt"])
        gq = float((Zf[sess_i][full[sess_i]["P"] == q] @ a).mean())
        cache[key] = gq; g_hat.append(gq)
        print(f"   [{full[sess_i]['name']} LOO {enc} s{seed}] q={q} held-out g={gq:+.3f}")
    rho = float(spearmanr(g_hat, levels).statistic)
    return levels, g_hat, rho


def leave_angle_out(full, angle, enc, seed, cfg, cache, force):
    """Train sand angles 0–12 (+all grind), grade sand angles 13–18. ρ(g,grit) + Ra corr."""
    key = f"lao_{enc}_s{seed}"
    if key in cache and not force:
        return cache[key]
    masks = [np.ones(len(full[0]["P"]), bool), angle <= 12]
    Zf, a = train_eval(full, masks, ENC[enc], cfg["lam"], "centroid", seed,
                       cfg["ep"], cfg["temp"], cfg["batch"], cfg["mt"])
    te = angle >= 13
    g = Zf[1][te] @ a; grit = full[1]["P"][te]
    rho = float(spearmanr(g, grit).statistic)
    grits = sorted(set(grit.tolist()))
    per_grit_g = {int(q): float(g[grit == q].mean()) for q in grits}
    # Ra correlation (exclude NaN P80)
    gg = [per_grit_g[q] for q in grits if not np.isnan(RA[q])]
    ra = [RA[q] for q in grits if not np.isnan(RA[q])]
    ra_rho = float(spearmanr(gg, ra).statistic); ra_r = float(pearsonr(gg, ra)[0])
    out = dict(rho=round(rho, 4), per_grit_g={int(k): round(v, 4) for k, v in per_grit_g.items()},
               ra_spearman=round(ra_rho, 4), ra_pearson=round(ra_r, 4),
               n_test=int(te.sum()))
    cache[key] = out
    print(f"   [angle-out {enc} s{seed}] ρ(g,grit)={rho:+.3f} ρ(g,Ra)={ra_rho:+.3f} n_test={int(te.sum())}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", type=str, default="shallow,deep")
    ap.add_argument("--seeds_angle", type=str, default="0,1,2")
    ap.add_argument("--seed_folds", type=int, default=0, help="single seed for LOO protocols")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--n_smooth", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--min_terminal", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    encs = args.encoders.split(","); seeds_a = [int(s) for s in args.seeds_angle.split(",")]
    cfg = dict(lam=args.lam, ep=args.epochs, temp=args.temp, batch=args.batch, mt=args.min_terminal)

    full = p27.load_sessions(args.n_smooth, None, seed=0)
    angle = np.load(SAND_NPZ, allow_pickle=True)["seam_angle"].astype(np.int64)   # aligned to sand P
    assert len(angle) == len(full[1]["P"]), "angle/patch misalign"

    cpath = CACHE / "heldout_results.json"
    cache = json.loads(cpath.read_text())["_raw"] if (cpath.exists() and not args.force) else {}

    results = {}
    for enc in encs:
        print(f"\n=== encoder: {enc} ===")
        # 1) leave-angle-out (headline), multi-seed
        ao = [leave_angle_out(full, angle, enc, sd, cfg, cache, args.force) for sd in seeds_a]
        ao_rho = [r["rho"] for r in ao]; ao_ra = [r["ra_spearman"] for r in ao]
        # 2) sandpaper leave-grit-out (1 seed)
        s_lv, s_g, s_rho = leave_level_out(full, 1, enc, args.seed_folds, cfg, cache, args.force)
        # 3) grinding leave-pass-out (1 seed, confounded)
        g_lv, g_g, g_rho = leave_level_out(full, 0, enc, args.seed_folds, cfg, cache, args.force)
        results[enc] = dict(
            angle_out=dict(rho_grit_mean=round(float(np.mean(ao_rho)), 4),
                           rho_grit_std=round(float(np.std(ao_rho)), 4),
                           ra_spearman_mean=round(float(np.mean(ao_ra)), 4),
                           per_seed=ao, seeds=seeds_a),
            sand_gritout=dict(levels=s_lv, ghat=[round(v, 4) for v in s_g], rho=round(s_rho, 4)),
            grind_passout=dict(levels=g_lv, ghat=[round(v, 4) for v in g_g], rho=round(g_rho, 4)))
        print(f"  [{enc}] angle-out ρ={np.mean(ao_rho):+.3f}±{np.std(ao_rho):.3f} "
              f"Ra-ρ={np.mean(ao_ra):+.3f} | sand grit-out ρ={s_rho:+.3f} | "
              f"grind pass-out ρ={g_rho:+.3f} (confounded)")

    _figure(results, encs)
    cpath.write_text(json.dumps(dict(
        scoping="held-out grading quality. Angle-out = real invariance test (breaks grit≡image). "
                "grind pass-out CONFOUNDED (pass≡recording). Machinery/method test.",
        config=dict(encoders=encs, seeds_angle=seeds_a, seed_folds=args.seed_folds, **cfg),
        results=results, _raw=cache), indent=2, default=float))
    print("wrote", cpath)

    print("\n=================  HELD-OUT GRADING QUALITY  =================")
    print(f"{'enc':>8} | {'angle-out ρ(g,grit)':>20} | {'ρ(g,Ra)':>8} | {'grit-out ρ':>10} | {'pass-out ρ*':>11}")
    for enc in encs:
        r = results[enc]
        print(f"{enc:>8} | {r['angle_out']['rho_grit_mean']:+.3f}±{r['angle_out']['rho_grit_std']:.3f}       "
              f"| {r['angle_out']['ra_spearman_mean']:+8.3f} | {r['sand_gritout']['rho']:+10.3f} | "
              f"{r['grind_passout']['rho']:+11.3f}")
    print("* grinding pass-out is CONFOUNDED (pass≡recording) — not grinding-grading evidence.")
    print("\n[STOP GATE] held-out grading done. Correspondence analysis = p31.")


def _figure(results, encs):
    fig, axs = plt.subplots(len(encs), 3, figsize=(15, 4.6 * len(encs)), squeeze=False)
    for i, enc in enumerate(encs):
        r = results[enc]
        # angle-out: per-grit predicted g vs Ra (seed 0)
        ax = axs[i][0]; pg = r["angle_out"]["per_seed"][0]["per_grit_g"]
        gq = sorted(int(k) for k in pg); gv = [pg[str(k)] if str(k) in pg else pg[k] for k in gq]
        ra = [RA[k] for k in gq]
        ax.scatter(ra, gv, c="#2c7fb8", s=60)
        for k, x0, y0 in zip(gq, ra, gv):
            ax.annotate(f"P{[40,60,80,100,120,180,240][k]}", (x0, y0), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
        ax.set_title(f"{enc}: sandpaper angle-out — per-grit grade vs real Ra\n"
                     f"ρ(g,Ra)={r['angle_out']['ra_spearman_mean']:+.2f}", fontsize=9)
        ax.set_xlabel("real HIROX Ra (µm, ← smoother)"); ax.set_ylabel("held-out grade g"); ax.grid(alpha=0.25)
        # sandpaper grit-out held-out curve
        ax = axs[i][1]
        ax.plot(r["sand_gritout"]["levels"], r["sand_gritout"]["ghat"], "o-", color="#2c7fb8", lw=2)
        ax.set_title(f"{enc}: sandpaper leave-grit-out\nheld-out ρ={r['sand_gritout']['rho']:+.2f}", fontsize=9)
        ax.set_xlabel("held-out grit ordinal (unseen)"); ax.set_ylabel("held-out grade g"); ax.grid(alpha=0.25)
        # grinding pass-out held-out curve
        ax = axs[i][2]
        ax.plot(r["grind_passout"]["levels"], r["grind_passout"]["ghat"], "s-", color="#c0392b", lw=2)
        ax.set_title(f"{enc}: grinding leave-pass-out (CONFOUNDED)\nheld-out ρ={r['grind_passout']['rho']:+.2f}",
                     fontsize=9)
        ax.set_xlabel("held-out grind pass (unseen)"); ax.set_ylabel("held-out grade g"); ax.grid(alpha=0.25)
    fig.suptitle("p30 held-out grading quality — grade computed on UNSEEN patches "
                 "(a_smooth from TRAIN terminals). Angle-out breaks the grit≡image confound.", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p = OUT / "p30_heldout.png"; fig.savefig(p, dpi=125); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    main()
