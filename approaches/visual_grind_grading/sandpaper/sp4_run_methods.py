"""Run the EXISTING grind grading methods on the sandpaper npz — full task battery,
one method per process (run sequentially: supcon -> rnc -> reg).

Method internals are NOT reimplemented:
  - SupCon / RNC encoder, losses, illum-norm, anchor-distance readout, per-fold training
    recipe, seeded_z: imported VERBATIM from scripts/shared_grading.py.
  - The regression method (Reg CNN + MSE, cnn_perpass) is COPIED VERBATIM below from
    scripts/p21_native_overlap.py — p21 reads rosbags at module import (import-unsafe),
    so it cannot be imported; the two defs are byte-identical to p21.
Only the *splits* are new (leave-angle-out, foam-by-grit) — those are the tasks the user
defined; the train/eval recipe used for them is identical to shared_grading.train_perpass.

Subsample [INFERRED]: the frozen train_perpass runs full-batch inference on ALL patches at
once; 15 880 @ 64x64 OOMs the 8 GB 4060 (3.9 GB single activation). We stratified-subsample
K=30 per (grit, angle) -> ~3 990 seam patches (570/grit, all 19 angles kept for the
leave-angle-out test), peak 2.7 GB. Closer to grind's scale too. Fixed seed -> identical
patches for every method/task.

Usage:  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        nice -n 10 .venv/bin/python sp4_run_methods.py {supcon|rnc|reg}
"""
from __future__ import annotations
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import json
import time
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "approaches/visual_grind_grading/scripts"))
import shared_grading as sg            # VERBATIM: Enc, supcon, rnc, illum_norm, train_perpass, seeded_z, arr
import sp_common as C

DEV = sg.DEV
NPZ = HERE / "sandpaper_patches_64.npz"
EP_CON = int(os.environ.get("SP4_EP_CON", 50))   # == p25 EP / p21 EP_SUPCON
EP_REG = int(os.environ.get("SP4_EP_REG", 30))   # == p21 EP_EARLY
SEEDS = [int(s) for s in os.environ.get("SP4_SEEDS", "0,1,2").split(",")]  # == p21/p25
K_PER_CELL = int(os.environ.get("SP4_K", 30))    # stratified subsample per (grit, angle)


# ================= VERBATIM from p21_native_overlap.py (import-unsafe) =================
class Reg(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        s.h = nn.Linear(64, 1)

    def forward(s, x):
        return s.h(s.f(x).flatten(1)).squeeze(1)


def cnn_perpass(P, U, X, epochs, bs=256):
    Xt = torch.from_numpy(X).to(DEV); fp = defaultdict(list)
    for q in np.unique(P):
        tr, te = P != q, P == q
        net = Reg().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        yt = torch.from_numpy(P[tr].astype(np.float32)).to(DEV); n = int(tr.sum())
        for _ in range(epochs):
            perm = torch.randperm(n, device=DEV); net.train()
            for k in range(0, n, bs):
                idx = perm[k:k + bs]
                if len(idx) < 2: continue
                xb = sg.illum_norm(Xt[tr][idx])
                if torch.rand(1).item() < 0.5: xb = torch.flip(xb, [3])
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    loss = ((net(xb) - yt[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pr = net(sg.illum_norm(Xt[te])).float().cpu().numpy()
        for u, v in zip(U[te], pr): fp[u].append(v)
    fpass = {u: p for p, u in zip(P, U)}; fv = {u: np.mean(fp[u]) for u in fp}
    byp = defaultdict(list)
    for u, v in fv.items(): byp[fpass[u]].append(v)
    return {int(k): float(np.mean(byp[k])) for k in byp}
# ======================================================================================


# ---- train/eval recipe for the CUSTOM splits (Task 2a). Identical hyperparams to
#      shared_grading.train_perpass / p21.cnn_perpass; only the fold is the caller's mask.
def _train_enc(Xtr, ytr, loss_fn, ep, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xt = torch.from_numpy(Xtr).to(DEV); yt = torch.from_numpy(ytr).to(DEV); n = len(ytr)
    net = sg.Enc().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(ep):
        perm = torch.randperm(n, device=DEV); net.train()
        for k in range(0, n, 256):
            idx = perm[k:k + 256]
            if len(idx) < 4: continue
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                z = net(sg.illum_norm(Xt[idx])); loss = loss_fn(z.float(), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return net


def _anchor_pred(net, Xtr, ytr, Xte):
    """VERBATIM anchor-distance readout (train_perpass tail): soft ordinal per test sample."""
    net.eval()
    with torch.no_grad():
        Ztr = F.normalize(net(sg.illum_norm(torch.from_numpy(Xtr).to(DEV))).float(), 1).cpu().numpy()
        Zte = F.normalize(net(sg.illum_norm(torch.from_numpy(Xte).to(DEV))).float(), 1).cpu().numpy()
    trc = sorted(set(ytr.tolist()))
    anc = np.stack([Ztr[ytr == c].mean(0) for c in trc])
    anc /= (np.linalg.norm(anc, axis=1, keepdims=True) + 1e-9)
    wt = np.exp((Zte @ anc.T) / 0.1); wt /= wt.sum(1, keepdims=True)
    return wt @ np.array(trc, np.float32)


def _train_reg(Xtr, ytr, ep, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xt = torch.from_numpy(Xtr).to(DEV); yt = torch.from_numpy(ytr.astype(np.float32)).to(DEV); n = len(ytr)
    net = Reg().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(ep):
        perm = torch.randperm(n, device=DEV); net.train()
        for k in range(0, n, 256):
            idx = perm[k:k + 256]
            if len(idx) < 2: continue
            xb = sg.illum_norm(Xt[idx])
            if torch.rand(1).item() < 0.5: xb = torch.flip(xb, [3])
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                loss = ((net(xb) - yt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net


def _reg_pred(net, Xte):
    net.eval()
    with torch.no_grad():
        return net(sg.illum_norm(torch.from_numpy(Xte).to(DEV))).float().cpu().numpy()


# ---------------- data ----------------
def load_subsampled():
    z = np.load(NPZ, allow_pickle=True)
    out = {}
    for region in ("seam", "plate"):
        P = z[f"{region}_P"]; ang = z[f"{region}_angle"]
        rng = np.random.RandomState(0); keep = []
        for g in np.unique(P):
            for a in np.unique(ang):
                idx = np.where((P == g) & (ang == a))[0]
                if len(idx):
                    keep.append(rng.choice(idx, min(K_PER_CELL, len(idx)), replace=False))
        keep = np.sort(np.concatenate(keep))
        X = (z[f"{region}_X"][keep].astype(np.float32) / 255).transpose(0, 3, 1, 2)
        out[region] = dict(P=z[f"{region}_P"][keep].astype(np.int64),
                           U=z[f"{region}_U"][keep], X=X,
                           angle=z[f"{region}_angle"][keep].astype(int),
                           Ra=z[f"{region}_Ra"][keep].astype(np.float32))
    return out


def perm_p(pred_curve, ks):
    ks = np.asarray(ks); obs = abs(spearmanr(pred_curve, ks).statistic)
    cnt = tot = 0
    for pm in itertools.permutations(range(len(ks))):
        tot += 1
        if abs(spearmanr(pred_curve, ks[list(pm)]).statistic) >= obs - 1e-12: cnt += 1
    return round(float(obs), 3), round(cnt / tot, 4)


def leave_grit_out(data, region, method, loss_fn):
    """Task 1 (seam) / Task 2b (plate=foam): frozen leave-one-label-out."""
    d = data[region]; P, U, X = d["P"], d["U"], d["X"]
    if method == "reg":
        ks, mz, sd, rho, raw = sg.seeded_z(cnn_perpass, (P, U, X, EP_REG), SEEDS)
    else:
        ks, mz, sd, rho, raw = sg.seeded_z(sg.train_perpass, (P, X, EP_CON, loss_fn), SEEDS)
    # per-grit mean predicted ordinal (across seeds, RAW not z-scored -> for Ra corr)
    perg = {int(k): float(np.mean([r[int(k)] for r in raw])) for k in ks}
    obs, p = perm_p([perg[int(k)] for k in ks], list(ks))
    return dict(rho=round(float(rho), 3), abs_rho=round(abs(float(rho)), 3),
                perm_p=p, ks=[int(k) for k in ks], per_grit_pred=perg,
                mean_z=[round(float(v), 3) for v in mz], n=int(len(P)))


def leave_angle_out(data, method, loss_fn, train_ang, test_ang, seeds=(0, 1, 2)):
    """Task 2a: train on train_ang patches (all grits), predict grit ordinal on test_ang."""
    d = data["seam"]; ang = d["angle"]; P = d["P"]; X = d["X"]
    trm = np.isin(ang, train_ang); tem = np.isin(ang, test_ang)
    Xtr, ytr, Xte, yte = X[trm], P[trm], X[tem], P[tem]
    per_seed_rho = []
    for sd in seeds:
        if method == "reg":
            net = _train_reg(Xtr, ytr, EP_REG, sd); pr = _reg_pred(net, Xte)
        else:
            net = _train_enc(Xtr, ytr, loss_fn, EP_CON, sd); pr = _anchor_pred(net, Xtr, ytr, Xte)
        byg = defaultdict(list)
        for g, v in zip(yte, pr): byg[int(g)].append(v)
        ks = sorted(byg); curve = [np.mean(byg[k]) for k in ks]
        per_seed_rho.append(float(spearmanr(curve, ks).statistic))
        del net; torch.cuda.empty_cache()
    return dict(rho_mean=round(float(np.mean(per_seed_rho)), 3),
                rho_seeds=[round(r, 3) for r in per_seed_rho],
                n_train=int(trm.sum()), n_test=int(tem.sum()),
                grits_test=sorted(set(yte.tolist())))


def _linear_probe(emb, labels, seed=0, iters=400):
    """Standard linear probe (multinomial logistic reg) in torch (no sklearn dep).
    Stratified 70/30 split; standardize features; return held-out accuracy."""
    emb = (emb - emb.mean(0)) / (emb.std(0) + 1e-6)
    rng = np.random.RandomState(0); tr, te = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]; rng.shuffle(idx); k = max(1, int(0.7 * len(idx)))
        tr += list(idx[:k]); te += list(idx[k:])
    Xtr = torch.tensor(emb[tr], dtype=torch.float32, device=DEV)
    ytr = torch.tensor(labels[tr], dtype=torch.long, device=DEV)
    Xte = torch.tensor(emb[te], dtype=torch.float32, device=DEV)
    yte = torch.tensor(labels[te], dtype=torch.long, device=DEV)
    torch.manual_seed(seed)
    lin = nn.Linear(emb.shape[1], int(labels.max()) + 1).to(DEV)
    opt = torch.optim.Adam(lin.parameters(), 1e-2, weight_decay=1e-4)
    for _ in range(iters):
        opt.zero_grad(); F.cross_entropy(lin(Xtr), ytr).backward(); opt.step()
    with torch.no_grad():
        acc = (lin(Xte).argmax(1) == yte).float().mean().item()
    return float(acc)


def angle_decodability(data, method, loss_fn, seed=0):
    """Task 2c: train encoder on all seam (grit labels), linear-probe embedding -> angle."""
    d = data["seam"]; X, y_ord, ang = d["X"], d["P"], d["angle"]
    if method == "reg":
        net = _train_reg(X, y_ord, EP_REG, seed); net.eval()
        with torch.no_grad():
            emb = net.f(sg.illum_norm(torch.from_numpy(X).to(DEV))).flatten(1).float().cpu().numpy()
    else:
        net = _train_enc(X, y_ord, loss_fn, EP_CON, seed); net.eval()
        with torch.no_grad():
            emb = net(sg.illum_norm(torch.from_numpy(X).to(DEV))).float().cpu().numpy()
    del net; torch.cuda.empty_cache()
    acc = _linear_probe(emb, ang.astype(int))
    return dict(angle_acc=round(acc, 3), chance=round(1 / len(np.unique(ang)), 3),
                n_angles=int(len(np.unique(ang))), embed_dim=int(emb.shape[1]))


def ra_sanity(task1_seam, data):
    """Task 3: predicted ordinal per grit vs per-grit Ra, drop P80 (ord 2, NaN Ra)."""
    perg = task1_seam["per_grit_pred"]
    ra_by_ord = {}
    for g in np.unique(data["seam"]["P"]):
        r = data["seam"]["Ra"][data["seam"]["P"] == g]
        ra_by_ord[int(g)] = float(np.nanmean(r)) if np.isfinite(r).any() else float("nan")
    ords = [o for o in sorted(perg) if not np.isnan(ra_by_ord[o])]
    pred = [perg[o] for o in ords]; ra = [ra_by_ord[o] for o in ords]
    # Ra decreases as ordinal rises; predicted ordinal should ANTI-correlate with Ra
    rho = float(spearmanr(pred, ra).statistic)
    return dict(rho_pred_vs_Ra=round(rho, 3), n_grits=len(ords),
                ords_used=ords, note="expect negative (finer=lower Ra=higher ordinal)")


def main():
    method = sys.argv[1] if len(sys.argv) > 1 else "supcon"
    loss_fn = {"supcon": sg.supcon, "rnc": sg.rnc, "reg": None}[method]
    print(f"=== METHOD {method} | subsample K={K_PER_CELL}/cell | EP con={EP_CON} reg={EP_REG} | seeds={SEEDS} ===")
    t0 = time.time()
    data = load_subsampled()
    print(f"seam N={len(data['seam']['P'])}  foam N={len(data['plate']['P'])}")

    R = {"method": method}
    print("[T1] leave-grit-out (seam)…")
    R["task1_seam"] = leave_grit_out(data, "seam", method, loss_fn)
    print("   ", R["task1_seam"]["rho"], "perm_p", R["task1_seam"]["perm_p"])
    torch.cuda.empty_cache()

    print("[T2b] foam-orders-by-grit (plate)…")
    R["task2b_foam"] = leave_grit_out(data, "plate", method, loss_fn)
    print("   foam rho", R["task2b_foam"]["rho"])
    torch.cuda.empty_cache()

    print("[T2a-contig] leave-angle-out 0-12 / 13-18…")
    R["task2a_contig"] = leave_angle_out(data, method, loss_fn, range(0, 13), range(13, 19))
    print("   ", R["task2a_contig"]["rho_mean"])
    print("[T2a-interleaved] even/odd angles…")
    R["task2a_interleaved"] = leave_angle_out(data, method, loss_fn,
                                              list(range(0, 19, 2)), list(range(1, 19, 2)))
    print("   ", R["task2a_interleaved"]["rho_mean"])
    torch.cuda.empty_cache()

    print("[T2c] angle decodability…")
    R["task2c_angle_probe"] = angle_decodability(data, method, loss_fn)
    print("   ", R["task2c_angle_probe"])

    print("[T3] Ra sanity…")
    R["task3_ra"] = ra_sanity(R["task1_seam"], data)
    print("   ", R["task3_ra"])

    R["runtime_s"] = round(time.time() - t0, 1)
    outp = HERE / f"sp4_{method}.json"
    outp.write_text(json.dumps(R, indent=2))
    print(f"\nwrote {outp}  ({R['runtime_s']}s)")


if __name__ == "__main__":
    main()
