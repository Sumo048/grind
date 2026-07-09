"""p27 — MULTI-SESSION grading loss: session-masked within-session ordinal (Term 1) +
cross-session pooled smooth-anchor (Term 2).

    L = L_ord + λ·L_anchor
      L_ord    = session-masked RNC   (order passes WITHIN a session only; no cross-session
                 pass pair ever enters — pass indices are not comparable across sessions)
      L_anchor = pull terminal (last N_SMOOTH) patches of EVERY session to one shared
                 centroid a_smooth (register each session's floating scale to a common goal)

Reuses `shared_grading.py` VERBATIM (Enc, illum_norm, seeds, Adam 1e-3/wd 1e-4, bf16). The
only new pieces (also in shared_grading): `rnc_masked`, `smooth_anchor[/_supcon]`,
`SessionStratifiedSampler`. This script adds the two-dataset loader, training loop, the
progress-to-goal readout g_i = z_iᵀ a_smooth, and diagnostics.

=================================  SCOPING (READ)  =================================
This is a MACHINERY / PLUMBING test only. We lack repeated grinding runs, so the two
"sessions" are grinding (passes) ⊕ sandpaper (grits) — two DIFFERENT physical surfaces
whose terminal states are NOT the same goal class (polished steel seam vs fine sandpaper).
So NO number here is evidence that cross-session grinding grading works. It tests only:
does session-masked ordinal + cross-session anchor TRAIN, converge, produce correct
WITHIN-session ordering, and yield a coherent shared grade axis? Real validation needs
>=2 repeated grinding runs with a real shared smooth end. See report.

[DATA] The grinding clean-frame gate (p13) rejects passes 6–11 entirely (glow metric
0.69–0.91 >> 0.03 gate: hot-tooltip glow on every late-pass frame). So the grinding
session is passes 0–5 (6 passes) vs sandpaper 7 grits — different pass counts, still the
point. Grinding's "terminal" (passes 4–5) is MID-process, not a true polished end, which
only reinforces the machinery-only scoping.

STOP GATE: after this first full run (both sessions, both terms, diagnostics) STOP for
human review before any escalation (λ sweep, SupCon-form anchor, more sessions, bigger
model).

Run: .venv/bin/python approaches/visual_grind_grading/scripts/p27_multisession.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
_sp = importlib.util.spec_from_file_location("shared_grading", HERE / "shared_grading.py")
sg = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(sg)

OUT = sg.OUT; CACHE = sg.CACHE; DEV = sg.DEV
ROOT = sg.ROOT
REPORTS = ROOT / "approaches/visual_grind_grading/reports"
SAND_NPZ = ROOT / "approaches/visual_grind_grading/sandpaper/sandpaper_patches_64.npz"
CGRIND, CSAND = "#c0392b", "#2c7fb8"


# ------------------------------------ data ------------------------------------
def load_sessions(n_smooth, sand_cap=None, seed=0):
    """Two sessions as {name,color,X(GPU tensor N,3,H,W),P(within-session pass),terminal}.
    Grinding patches (native 20×41) and sandpaper patches (64×64) keep their NATIVE sizes —
    the encoder ends in AdaptiveAvgPool2d(1), so each session is forwarded on its own size
    (no resize artifact); embeddings are concatenated for the loss.
    """
    sessions = []

    # --- session 0: grinding (seam ROI patches, passes 0–5 = all that pass the clean gate) ---
    early = sg.gather_early(passes=range(12))               # cache has 0–5 populated
    Pg, Ug, Xg = sg.arr(early, "seam")                      # Xg (N,3,20,41) float [0,1]
    passes_g = sorted(set(Pg.tolist()))
    term_g = np.array([p in passes_g[-n_smooth:] for p in Pg])
    sessions.append(dict(name="grinding", color=CGRIND,
                         X=torch.from_numpy(Xg).to(DEV), P=Pg.astype(np.int64),
                         terminal=term_g, passes=passes_g,
                         label="grind pass (0=rough → 5=less-rough)"))

    # --- session 1: sandpaper (7 grits as ordered passes; native 64×64) ---
    z = np.load(SAND_NPZ, allow_pickle=True)
    Ps = z["seam_P"].astype(np.int64)
    Xs = (z["seam_X"].astype(np.float32) / 255).transpose(0, 3, 1, 2)   # (N,3,64,64) BGR
    if sand_cap is not None:                                # optional balanced subsample
        rng = np.random.RandomState(seed); keep = []
        for p in sorted(set(Ps.tolist())):
            idx = np.where(Ps == p)[0]
            keep.append(rng.choice(idx, min(sand_cap, len(idx)), replace=False))
        keep = np.concatenate(keep); Ps, Xs = Ps[keep], Xs[keep]
    passes_s = sorted(set(Ps.tolist()))
    term_s = np.array([p in passes_s[-n_smooth:] for p in Ps])
    sessions.append(dict(name="sandpaper", color=CSAND,
                         X=torch.from_numpy(Xs).to(DEV), P=Ps,
                         terminal=term_s, passes=passes_s,
                         label="grit ordinal (0=P40 coarse → 6=P240 fine)"))
    return sessions


# --------------------------------- embed / read -------------------------------
def embed_all(net, sessions, chunk=2048):
    """Return list of unit-normalized embedding arrays (one per session), chunked."""
    net.eval(); out = []
    with torch.no_grad():
        for s in sessions:
            zs = []
            for k in range(0, s["X"].shape[0], chunk):
                xb = s["X"][k:k + chunk]
                zs.append(F.normalize(net(sg.illum_norm(xb)).float(), dim=1).cpu().numpy())
            out.append(np.concatenate(zs))
    return out


def a_smooth_from(Z, sessions):
    """Shared smooth anchor = normalized mean of ALL terminal embeddings (both sessions)."""
    zt = np.concatenate([Z[i][sessions[i]["terminal"]] for i in range(len(sessions))])
    a = zt.mean(0); return a / (np.linalg.norm(a) + 1e-9)


def cross_terminal_cos(Z, sessions):
    """Cosine between the two sessions' terminal centroids (Term-2 alignment diagnostic)."""
    cents = []
    for i, s in enumerate(sessions):
        c = Z[i][s["terminal"]].mean(0); cents.append(c / (np.linalg.norm(c) + 1e-9))
    return float(cents[0] @ cents[1])


def dispersion(Z):
    """Global embedding dispersion = mean_i (1 − z_i·ĉ), ĉ=normalized global mean. →0=collapse."""
    allz = np.concatenate(Z); c = allz.mean(0); c /= (np.linalg.norm(c) + 1e-9)
    return float((1 - allz @ c).mean())


# ------------------------------------ train -----------------------------------
def train(sessions, epochs, lam, temp, batch, min_terminal, anchor_mode, seed,
          enc_fn=None, term1_fn=None):
    torch.manual_seed(seed); np.random.seed(seed)
    net = (enc_fn or sg.Enc)().to(DEV)
    term1 = term1_fn or sg.rnc_masked
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    sampler = sg.SessionStratifiedSampler(
        [dict(P=s["P"], terminal=s["terminal"]) for s in sessions],
        batch_size=batch, min_terminal=min_terminal, seed=seed)

    # pre-training diagnostic (random init)
    Z0 = embed_all(net, sessions)
    hist = dict(epoch=[], L=[], L_ord=[], L_anchor=[], dispersion=[], cross_term_cos=[])
    cos_before = cross_terminal_cos(Z0, sessions)
    disp_before = dispersion(Z0)

    for ep in range(epochs):
        net.train(); agg = dict(L=0., o=0., a=0., n=0)
        for batch_spec in sampler.batches(ep):
            zs, ps, ss, ts = [], [], [], []
            for si, idx in batch_spec:
                idx_t = torch.from_numpy(idx).to(DEV)
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    z = net(sg.illum_norm(sessions[si]["X"][idx_t]))
                zs.append(z.float())
                ps.append(torch.from_numpy(sessions[si]["P"][idx]).to(DEV))
                ss.append(torch.full((len(idx),), si, device=DEV, dtype=torch.long))
                ts.append(torch.from_numpy(sessions[si]["terminal"][idx]).to(DEV))
            Z = torch.cat(zs); P = torch.cat(ps); S = torch.cat(ss); T = torch.cat(ts)
            L_ord = term1(Z, P, S, temp)
            if anchor_mode == "supcon":
                L_anc, _ = sg.smooth_anchor_supcon(Z, S, T, temp)
            else:
                L_anc, _ = sg.smooth_anchor(Z, T)
            loss = L_ord + lam * L_anc
            opt.zero_grad(); loss.backward(); opt.step()
            agg["L"] += float(loss); agg["o"] += float(L_ord); agg["a"] += float(L_anc); agg["n"] += 1

        Z = embed_all(net, sessions)
        hist["epoch"].append(ep); hist["L"].append(agg["L"] / agg["n"])
        hist["L_ord"].append(agg["o"] / agg["n"]); hist["L_anchor"].append(agg["a"] / agg["n"])
        hist["dispersion"].append(dispersion(Z)); hist["cross_term_cos"].append(cross_terminal_cos(Z, sessions))
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  [seed {seed} ep {ep:02d}] L={hist['L'][-1]:.3f} ord={hist['L_ord'][-1]:.3f} "
                  f"anc={hist['L_anchor'][-1]:.3f} disp={hist['dispersion'][-1]:.3f} "
                  f"xcos={hist['cross_term_cos'][-1]:+.3f}")

    Z = embed_all(net, sessions)
    return net, Z, hist, dict(cos_before=cos_before, disp_before=disp_before)


# ------------------------------- readout / metrics ----------------------------
def readout(Z, sessions):
    """Progress-to-goal grade g_i = z_i·a_smooth; per-session Spearman ρ(g, pass)."""
    a = a_smooth_from(Z, sessions)
    per = []
    for i, s in enumerate(sessions):
        g = Z[i] @ a
        rho = float(spearmanr(g, s["P"]).statistic)
        passes = s["passes"]
        per_pass = {int(p): dict(mean=float(g[s["P"] == p].mean()),
                                 std=float(g[s["P"] == p].std())) for p in passes}
        term_g = float(g[s["terminal"]].mean())
        per.append(dict(name=s["name"], rho=round(rho, 4), passes=passes,
                        per_pass=per_pass, terminal_mean_g=round(term_g, 4),
                        g=g))
    return a, per


# ------------------------------------ figure ----------------------------------
def figure(sessions, full, ablate, cfg, path):
    """`full` / `ablate` = dict(per, hist, diag) for λ=args.lam and λ=0 (seed 0)."""
    per, hist, diag = full["per"], full["hist"], full["diag"]
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])

    # top row: per-session grade-vs-pass panels (full run; overlay ordinal-only ρ)
    for i, (s, pr) in enumerate(zip(sessions, per)):
        ax = fig.add_subplot(gs[0, i])
        ks = pr["passes"]; mu = [pr["per_pass"][k]["mean"] for k in ks]
        sd = [pr["per_pass"][k]["std"] for k in ks]
        ax.errorbar(ks, mu, yerr=sd, fmt="o-", color=s["color"], capsize=3, lw=2,
                    label=f"full (λ={cfg['lam']})  ρ={pr['rho']:+.2f}")
        apr = ablate["per"][i]
        amu = [apr["per_pass"][k]["mean"] for k in ks]
        ax.plot(ks, amu, "s--", color="gray", lw=1.5, alpha=0.8,
                label=f"ordinal-only (λ=0)  ρ={apr['rho']:+.2f}")
        tset = ks[-cfg["n_smooth"]:]
        ax.axvspan(min(tset) - 0.4, max(tset) + 0.4, color=s["color"], alpha=0.08,
                   label=f"terminal (last {cfg['n_smooth']})")
        ax.set_title(f"{s['name']}: grade g=z·a_smooth vs pass", fontsize=10)
        ax.set_xlabel(s["label"]); ax.set_ylabel("progress-to-goal grade g"); ax.set_xticks(ks)
        ax.legend(fontsize=7); ax.grid(alpha=0.25)

    # top-right: shared grade axis — both sessions' g distributions, terminals highlighted
    axs = fig.add_subplot(gs[0, 2])
    for i, (s, pr) in enumerate(zip(sessions, per)):
        g = pr["g"]
        axs.hist(g, bins=40, color=s["color"], alpha=0.30, density=True,
                 label=f"{s['name']} all")
        axs.hist(g[s["terminal"]], bins=20, color=s["color"], alpha=0.85, density=True,
                 histtype="step", lw=2, label=f"{s['name']} terminal")
        axs.axvline(pr["terminal_mean_g"], color=s["color"], ls="--", lw=1.5)
    axs.set_title("shared grade axis g=z·a_smooth (full run)\n(both sessions' terminals should "
                  "pile high)", fontsize=10)
    axs.set_xlabel("progress-to-goal grade g (1 = at shared smooth anchor)")
    axs.set_ylabel("density"); axs.legend(fontsize=7); axs.grid(alpha=0.25)

    # bottom-left: training curves (losses, full run)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(hist["epoch"], hist["L_ord"], color="#333", lw=2, label="L_ord (masked RNC)")
    ax.plot(hist["epoch"], hist["L_anchor"], color="#e67e22", lw=2, label="L_anchor")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title("training losses (full run)", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    # bottom-mid: cross-session terminal cosine — Term-2 ablation (full vs ordinal-only)
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(hist["epoch"], hist["cross_term_cos"], color="#8e44ad", lw=2,
            label=f"full (λ={cfg['lam']})")
    ax.plot(ablate["hist"]["epoch"], ablate["hist"]["cross_term_cos"], color="gray", ls="--",
            lw=2, label="ordinal-only (λ=0)")
    ax.set_ylim(-1.05, 1.05); ax.set_xlabel("epoch")
    ax.set_ylabel("cos(term_grind, term_sand)")
    ax.set_title("Term-2 diagnostic: cross-session terminal\ncosine (full vs λ=0 ablation)",
                 fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    # bottom-right: dispersion (collapse check, full vs ordinal-only)
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(hist["epoch"], hist["dispersion"], color="#16a085", lw=2, label=f"full (λ={cfg['lam']})")
    ax.plot(ablate["hist"]["epoch"], ablate["hist"]["dispersion"], color="gray", ls="--",
            lw=2, label="ordinal-only (λ=0)")
    ax.set_xlabel("epoch"); ax.set_ylabel("dispersion  mean(1−z·ĉ)")
    ax.set_title("collapse check (→0 = collapsed)", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    fig.suptitle("p27 multi-session grading — session-masked ordinal (Term 1) + cross-session "
                 "smooth anchor (Term 2).  MACHINERY TEST ONLY: grinding⊕sandpaper terminals are "
                 "different surfaces, NOT one goal.", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=125); plt.close(fig)
    print("wrote", path)


# ------------------------------------ main ------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lam", type=float, default=1.0, help="λ for L_anchor [INFERRED=1.0]")
    ap.add_argument("--n_smooth", type=int, default=2, help="terminal = last N passes [INFERRED=2]")
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--min_terminal", type=int, default=8, help="forced terminals per session/batch")
    ap.add_argument("--anchor", choices=["centroid", "supcon"], default="centroid",
                    help="Term-2 form; centroid=attraction (default), supcon=[INFERRED] alt")
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--sand_cap", type=int, default=None, help="optional per-grit cap (balance/speed)")
    ap.add_argument("--force", action="store_true", help="ignore cached embeddings")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    cfg = dict(epochs=args.epochs, lam=args.lam, n_smooth=args.n_smooth, temp=args.temp,
               batch=args.batch, min_terminal=args.min_terminal, anchor=args.anchor,
               seeds=seeds, sand_cap=args.sand_cap)

    sessions = load_sessions(args.n_smooth, args.sand_cap, seed=seeds[0])
    print(f"sessions: grinding n={sessions[0]['X'].shape[0]} passes={sessions[0]['passes']} "
          f"term={sessions[0]['passes'][-args.n_smooth:]} | "
          f"sandpaper n={sessions[1]['X'].shape[0]} passes={sessions[1]['passes']} "
          f"term={sessions[1]['passes'][-args.n_smooth:]}")

    # Two conditions per seed: the FULL loss (λ=args.lam) and an ordinal-ONLY ablation
    # (λ=0). The ablation is the honest Term-2 baseline — random-init cross-cosine is
    # meaningless (untrained encoder collapses ⇒ all centroids ≈ parallel), so "did Term 2
    # pull terminals together / strain Term 1" is answered by full-vs-λ0 AFTER training,
    # both spread out. This is a 2-point control, NOT the escalation λ-sweep the gate defers.
    conditions = [("full", args.lam), ("ablate", 0.0)]

    def tag(lam):
        return f"L{lam}_ns{args.n_smooth}_{args.anchor}_ep{args.epochs}"

    def run(cond, lam, sd):
        cpath = CACHE / f"p27_emb_{tag(lam)}_seed{sd}.npz"
        if cpath.exists() and not args.force:
            d = np.load(cpath, allow_pickle=True)
            Z = [d[f"Z{i}"] for i in range(len(sessions))]
            hist = json.loads(str(d["hist"])); diag = json.loads(str(d["diag"]))
            print(f"[cache] {cond} seed {sd} loaded {cpath.name}")
        else:
            print(f"\n=== train {cond} seed {sd} (λ={lam}, N_SMOOTH={args.n_smooth}, "
                  f"anchor={args.anchor}) ===")
            _, Z, hist, diag = train(sessions, args.epochs, lam, args.temp,
                                     args.batch, args.min_terminal, args.anchor, sd)
            CACHE.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cpath, hist=json.dumps(hist), diag=json.dumps(diag),
                                **{f"Z{i}": Z[i] for i in range(len(sessions))})
            print(f"[cache] wrote {cpath.name}")
        a, per = readout(Z, sessions)
        return dict(Z=Z, hist=hist, diag=diag, per=per, a=a,
                    cos_after=cross_terminal_cos(Z, sessions),
                    disp_after=hist["dispersion"][-1])

    per_seed = []; keep = {}
    for sd in seeds:
        res = {c: run(c, lam, sd) for c, lam in conditions}
        row = dict(seed=sd)
        for c, _ in conditions:
            r = res[c]
            row[c] = dict(rho={p["name"]: p["rho"] for p in r["per"]},
                          cos_after=round(r["cos_after"], 4),
                          disp_after=round(r["disp_after"], 4),
                          cos_randinit=round(r["diag"]["cos_before"], 4),
                          disp_randinit=round(r["diag"]["disp_before"], 4))
        per_seed.append(row)
        f, a = res["full"], res["ablate"]
        print(f"  seed {sd}: FULL ρ_grind={f['per'][0]['rho']:+.3f} ρ_sand={f['per'][1]['rho']:+.3f} "
              f"xcos={f['cos_after']:+.3f} disp={f['disp_after']:.3f}  |  "
              f"λ0 ρ_grind={a['per'][0]['rho']:+.3f} ρ_sand={a['per'][1]['rho']:+.3f} "
              f"xcos={a['cos_after']:+.3f} disp={a['disp_after']:.3f}")
        if sd == seeds[0]:
            keep = res

    # ---- aggregate over seeds ----
    def agg(cond, field, name=None):
        v = [ps[cond]["rho"][name] if name else ps[cond][field] for ps in per_seed]
        return [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)]
    summary = dict(
        full=dict(rho_grinding=agg("full", None, "grinding"),
                  rho_sandpaper=agg("full", None, "sandpaper"),
                  cross_term_cos=agg("full", "cos_after"), dispersion=agg("full", "disp_after")),
        ablate_lam0=dict(rho_grinding=agg("ablate", None, "grinding"),
                         rho_sandpaper=agg("ablate", None, "sandpaper"),
                         cross_term_cos=agg("ablate", "cos_after"),
                         dispersion=agg("ablate", "disp_after")),
        cos_randinit=agg("full", "cos_randinit"), disp_randinit=agg("full", "disp_randinit"))
    # Term-2 effect and Term-1 strain (full − ablation)
    summary["term2_cos_gain"] = round(summary["full"]["cross_term_cos"][0]
                                      - summary["ablate_lam0"]["cross_term_cos"][0], 4)
    summary["term1_rho_strain"] = dict(
        grinding=round(summary["full"]["rho_grinding"][0] - summary["ablate_lam0"]["rho_grinding"][0], 4),
        sandpaper=round(summary["full"]["rho_sandpaper"][0] - summary["ablate_lam0"]["rho_sandpaper"][0], 4))

    figure(sessions, keep["full"], keep["ablate"], cfg, OUT / "p27_multisession.png")

    # ---- json ----
    def strip(pr):     # drop the big per-patch g array before dumping
        return {k: v for k, v in pr.items() if k != "g"}
    blob = dict(
        scoping="MACHINERY TEST ONLY — grinding⊕sandpaper terminals are different physical "
                "surfaces, not one goal class; NOT evidence cross-session grinding grading works.",
        data_note="grinding clean-frame gate rejects passes 6–11 (glow) → grinding session = "
                   "passes 0–5 (6) vs sandpaper 7 grits; grinding terminal (4–5) is mid-process.",
        anchor_diag_note="cross_term_cos at random init is ~1 (untrained encoder collapses); the "
                         "meaningful Term-2 baseline is the ablate_lam0 condition after training.",
        config=cfg, summary=summary, per_seed=per_seed,
        seed0_full_readout=[strip(p) for p in keep["full"]["per"]],
        seed0_ablate_readout=[strip(p) for p in keep["ablate"]["per"]],
        seed0_full_history=keep["full"]["hist"],
        seed0_ablate_history=keep["ablate"]["hist"])
    outp = CACHE / "multisession_results.json"
    outp.write_text(json.dumps(blob, indent=2, default=float)); print("wrote", outp)

    # ---- verdict print ----
    F, A = summary["full"], summary["ablate_lam0"]
    print("\n===================  MULTI-SESSION MACHINERY RESULT  ===================")
    print(f"within-session ρ(grade,pass)  FULL:   grind {F['rho_grinding'][0]:+.3f}±{F['rho_grinding'][1]:.3f}"
          f"  sand {F['rho_sandpaper'][0]:+.3f}±{F['rho_sandpaper'][1]:.3f}")
    print(f"within-session ρ(grade,pass)  λ0:     grind {A['rho_grinding'][0]:+.3f}±{A['rho_grinding'][1]:.3f}"
          f"  sand {A['rho_sandpaper'][0]:+.3f}±{A['rho_sandpaper'][1]:.3f}")
    print(f"Term-1 strain (full−λ0):  grind {summary['term1_rho_strain']['grinding']:+.3f}"
          f"  sand {summary['term1_rho_strain']['sandpaper']:+.3f}")
    print(f"cross-session terminal cosine:  λ0={A['cross_term_cos'][0]:+.3f}  →  "
          f"FULL={F['cross_term_cos'][0]:+.3f}   (Term-2 gain {summary['term2_cos_gain']:+.3f}: "
          f"{'pulled TOGETHER' if summary['term2_cos_gain'] > 0.02 else 'no meaningful pull'})")
    print(f"dispersion (collapse check):  FULL={F['dispersion'][0]:.3f}  λ0={A['dispersion'][0]:.3f}  "
          f"({'COLLAPSED' if F['dispersion'][0] < 0.01 else 'not collapsed'})")
    print("\n[STOP GATE] First full run done. STOP for human review before escalation "
          "(λ sweep, SupCon anchor, more sessions, bigger model). Machinery-only — no "
          "cross-session grinding-grading claim.")


if __name__ == "__main__":
    main()
