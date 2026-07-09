"""p31b — adversarial verification of the p31 cross-domain correspondence finding.

p31 found a strong roughness-match slope (deep/centroid −0.92): equally-"rough" grinding and
sandpaper patches sit close on the sphere. Before believing "the model learns cross-domain
roughness correspondence", refute the trivial explanations:

  A. seed robustness            — deep/centroid across 3 seeds (not a seed-0 fluke).
  B. anchor necessity (λ=0)     — does correspondence survive WITHOUT Term 2? (p27 L0.0 cache)
     If slope stays strong at λ=0, it's the ORDINAL structure, not the forced anchor.
  C. untrained control          — random-init encoder (+ illum_norm). If slope≈0, the trained
     correspondence is learned, not an illumination/architecture artifact.
  D. 1-D projection artifact     — recompute the slope on the embedding with the a_smooth
     direction PROJECTED OUT. If the correspondence vanishes, it is purely the shared 1-D
     grade axis (co-registration), not a multi-dim texture match. If it survives, there is
     off-axis cross-domain structure too.

Metrics per condition: patch roughness-match slope + pearson r, nearest-grit monotone ρ,
intra/inter domain cosine. CPU-only (no GPU contention with p30).

Run: CUDA_VISIBLE_DEVICES="" .venv/bin/python approaches/visual_grind_grading/scripts/p31b_verify_corr.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr

HERE = Path(__file__).parent
_sp = importlib.util.spec_from_file_location("p27", HERE / "p27_multisession.py")
p27 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(p27)
sg = p27.sg
CACHE = p27.CACHE
rng = np.random.RandomState(0)


def metrics(Zg, Zs, Pg, Ps, project_out=None):
    """roughness-match slope/r, nearest-grit ρ, intra/inter cosine. project_out: unit vec to remove."""
    if project_out is not None:
        a = project_out / (np.linalg.norm(project_out) + 1e-9)
        Zg = Zg - (Zg @ a)[:, None] * a[None]; Zs = Zs - (Zs @ a)[:, None] * a[None]
        Zg /= (np.linalg.norm(Zg, axis=1, keepdims=True) + 1e-9)
        Zs /= (np.linalg.norm(Zs, axis=1, keepdims=True) + 1e-9)
    gl = sorted(set(Pg.tolist())); sl = sorted(set(Ps.tolist()))
    gr = {q: (q - min(gl)) / (max(gl) - min(gl)) for q in gl}
    sr = {q: (q - min(sl)) / (max(sl) - min(sl)) for q in sl}
    gi = rng.choice(len(Zg), min(3000, len(Zg)), replace=False)
    si = rng.choice(len(Zs), min(3000, len(Zs)), replace=False)
    zg, zs = Zg[gi], Zs[si]
    grp = np.array([gr[q] for q in Pg[gi]]); srp = np.array([sr[q] for q in Ps[si]])
    D = np.abs(grp[:, None] - srp[None, :]).ravel(); C = (zg @ zs.T).ravel()
    sub = rng.choice(len(D), min(150000, len(D)), replace=False)
    slope = float(np.polyfit(D[sub], C[sub], 1)[0]); r = float(pearsonr(D[sub], C[sub])[0])
    # nearest-grit monotone
    Cg = np.stack([Zg[Pg == q].mean(0) for q in gl]); Cg /= np.linalg.norm(Cg, axis=1, keepdims=True) + 1e-9
    Cs = np.stack([Zs[Ps == q].mean(0) for q in sl]); Cs /= np.linalg.norm(Cs, axis=1, keepdims=True) + 1e-9
    M = Cg @ Cs.T; nn = float(spearmanr(gl, [sl[j] for j in M.argmax(1)]).statistic)
    inter = float((zg @ zs.T).mean())
    ig = float((zg @ zg.T)[~np.eye(len(zg), dtype=bool)].mean())
    isd = float((zs @ zs.T)[~np.eye(len(zs), dtype=bool)].mean())
    return dict(slope=round(slope, 3), r=round(r, 3), nn_rho=round(nn, 3),
                intra_g=round(ig, 3), intra_s=round(isd, 3), inter=round(inter, 3))


def load(prefix, sd):
    d = np.load(CACHE / f"{prefix}_seed{sd}.npz", allow_pickle=True)
    return d["Z0"], d["Z1"]


def untrained(enc_fn, sessions):
    torch.manual_seed(123); net = enc_fn()
    net.eval()
    out = []
    with torch.no_grad():
        for s in sessions:
            X = s["X"].cpu() if hasattr(s["X"], "cpu") else s["X"]
            zs = []
            for k in range(0, len(X), 2048):
                zs.append(F.normalize(net(sg.illum_norm(X[k:k + 2048])).float(), dim=1).numpy())
            out.append(np.concatenate(zs))
    return out


def main():
    sessions = p27.load_sessions(2, None, seed=0)   # CPU tensors (CUDA hidden)
    Pg, Ps = sessions[0]["P"], sessions[1]["P"]
    report = {}

    print("A. deep/centroid λ=1 — seed robustness")
    for sd in [0, 1, 2]:
        Zg, Zs = load("p29_emb_deep_centroid_L1.0_ns2_ep50", sd)
        report[f"deep_centroid_L1_s{sd}"] = metrics(Zg, Zs, Pg, Ps)
        print("  ", sd, report[f"deep_centroid_L1_s{sd}"])

    print("B. shallow/centroid λ=0 (NO anchor) vs λ=1 — anchor necessity")
    for lam in ["0.0", "1.0"]:
        for sd in [0, 1, 2]:
            pref = f"p27_emb_L{lam}_ns2_centroid_ep50" if lam == "0.0" else "p29_emb_shallow_centroid_L1.0_ns2_ep50"
            Zg, Zs = load(pref, sd)
            report[f"shallow_L{lam}_s{sd}"] = metrics(Zg, Zs, Pg, Ps)
        agg = {k: round(float(np.mean([report[f'shallow_L{lam}_s{sd}'][k] for sd in [0,1,2]])), 3)
               for k in ["slope", "nn_rho", "inter", "intra_g"]}
        print(f"  λ={lam}: {agg}")

    print("C. untrained control (random init + illum_norm)")
    for name, fn in [("shallow", sg.Enc), ("deep", sg.EncDeep)]:
        Zg, Zs = untrained(fn, sessions)
        report[f"untrained_{name}"] = metrics(Zg, Zs, Pg, Ps)
        print("  ", name, report[f"untrained_{name}"])

    print("D. deep/centroid λ=1 seed0 — a_smooth direction PROJECTED OUT")
    Zg, Zs = load("p29_emb_deep_centroid_L1.0_ns2_ep50", 0)
    a = p27.a_smooth_from([Zg, Zs], sessions)
    report["deep_centroid_L1_s0_full"] = metrics(Zg, Zs, Pg, Ps)
    report["deep_centroid_L1_s0_proj_out"] = metrics(Zg, Zs, Pg, Ps, project_out=a)
    print("   full     :", report["deep_centroid_L1_s0_full"])
    print("   proj-out :", report["deep_centroid_L1_s0_proj_out"])

    (CACHE / "correspondence_verify.json").write_text(json.dumps(report, indent=2, default=float))
    print("\nwrote", CACHE / "correspondence_verify.json")


if __name__ == "__main__":
    main()
