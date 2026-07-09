"""Phase 3: deeper/longer supervised CNN + SimCLR contrastive, leakage-safe.

User asks: squeeze harder with bigger/deeper nets, longer training, and a
contrastive approach. Honest guardrail: the verdict is the WITHIN-REGIME,
leave-one-pass-out result vs the same-shape table baseline. All-12 LOPO is
reported but is expected to inflate via the pass-6 lighting/equipment step
(a confound) — bigger nets make that worse, not better.

A) deep supervised ordinal CNN (resnet-ish ~1.3M), normgray input, 120 epochs.
B) SimCLR self-supervised pretrain on RGB crops with STRONG colour/brightness
   jitter + random grayscale (forces illumination invariance, no labels -> no
   leakage), then ridge linear-probe of pass index under LOPO.

Eval: Spearman(per-pass score, true pass), frame as unit. Device auto (cuda/cpu).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

torch.manual_seed(0); np.random.seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
D = np.load(OUT / "p2_crops.npz")
PASS, UID = D["passes"].astype(int), D["uid"]
print("device:", DEV)


def to_rgb(region):
    x = D[region].astype(np.float32)[..., ::-1] / 255.0          # BGR->RGB 0-1
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def to_norm(region):
    g = D[region].astype(np.float32) @ np.float32([0.114, 0.587, 0.299])
    g = (g - g.mean((1, 2), keepdims=True)) / (g.std((1, 2), keepdims=True) + 1e-5)
    return g[:, None]


# ---- models ----
class Res(nn.Module):
    def __init__(s, cin, w=32):
        super().__init__()
        def stage(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.ReLU(),
                                 nn.Conv2d(b, b, 3, 1, 1), nn.BatchNorm2d(b), nn.ReLU())
        s.body = nn.Sequential(stage(cin, w), stage(w, w * 2), stage(w * 2, w * 4),
                               stage(w * 4, w * 4), nn.AdaptiveAvgPool2d(1))
        s.dim = w * 4
    def forward(s, x): return s.body(x).flatten(1)


def aug(x, mode, strong=False):
    if torch.rand(1).item() < .5: x = torch.flip(x, [3])
    p = 8
    x = F.pad(x, [p] * 4, mode="reflect")
    i, j = torch.randint(0, 2 * p, (2,)); x = x[:, :, i:i + 90, j:j + 90]
    if mode == "rgb":
        if strong:
            x = x * (1 + .5 * (torch.rand(1, device=x.device) - .5)) + .4 * (torch.rand(1, device=x.device) - .5)
            x = (x - .5) * (1 + .5 * (torch.rand(1, device=x.device) - .5)) + .5
            if torch.rand(1).item() < .4:                       # random grayscale
                x = x.mean(1, keepdim=True).repeat(1, 3, 1, 1)
        x = (x - .5) / .5
    return x.clamp(-3, 3) if mode == "rgb" else x


def frame_eval(pred, y):
    uids = np.unique(UIDg)
    fp = np.array([pred[UIDg == u].mean() for u in uids])
    fy = np.array([y[UIDg == u][0] for u in uids])
    ps = np.unique(fy); sc = np.array([fp[fy == p].mean() for p in ps])
    return round(float(spearmanr(fp, fy).statistic), 3), round(float(spearmanr(sc, ps).statistic), 3), sc.tolist(), ps.tolist()


# ---- A: deep supervised ----
def deep_supervised(region, gset, mode="norm", epochs=120, w=32):
    global UIDg
    X = (to_norm if mode == "norm" else to_rgb)(region)
    m = np.isin(PASS, list(gset)); Xm = X[m]; ym = PASS[m]; UIDg = UID[m]
    cin = Xm.shape[1]; yn = (ym - ym.mean()) / (ym.max() - ym.min() + 1e-9)
    pred = np.full(len(ym), np.nan)
    for p in np.unique(ym):
        tr, te = ym != p, ym == p
        net = Res(cin, w).to(DEV); head = nn.Linear(net.dim, 1).to(DEV)
        opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), 2e-3, weight_decay=5e-4)
        Xtr = torch.tensor(Xm[tr], device=DEV); ytr = torch.tensor(yn[tr], dtype=torch.float32, device=DEV)
        net.train()
        for ep in range(epochs):
            perm = torch.randperm(len(Xtr), device=DEV)
            for k in range(0, len(perm), 256):
                idx = perm[k:k + 256]; xb = aug(Xtr[idx], mode, strong=(mode == "rgb"))
                opt.zero_grad(); loss = F.mse_loss(head(net(xb)).squeeze(1), ytr[idx])
                loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pred[te] = head(net(torch.tensor(Xm[te], device=DEV))).squeeze(1).cpu().numpy()
    return frame_eval(pred, ym)


# ---- B: SimCLR self-sup pretrain (all crops, no labels) + linear probe ----
def nt_xent(z, temp=.2):
    z = F.normalize(z, dim=1); n = z.shape[0] // 2
    sim = z @ z.t() / temp
    sim.fill_diagonal_(-9e9)
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, tgt)


def simclr_features(region, epochs=200, w=32):
    X = to_rgb(region); Xt = torch.tensor(X, device=DEV)
    net = Res(3, w).to(DEV); proj = nn.Sequential(nn.Linear(net.dim, 128), nn.ReLU(), nn.Linear(128, 64)).to(DEV)
    opt = torch.optim.AdamW(list(net.parameters()) + list(proj.parameters()), 2e-3, weight_decay=1e-4)
    net.train()
    for ep in range(epochs):
        perm = torch.randperm(len(Xt), device=DEV)
        for k in range(0, len(perm), 256):
            idx = perm[k:k + 256]; xb = Xt[idx]
            v1, v2 = aug(xb, "rgb", strong=True), aug(xb, "rgb", strong=True)
            z = proj(net(torch.cat([v1, v2])))
            opt.zero_grad(); nt_xent(z).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(Xt).cpu().numpy()


def probe(feats, gset):
    global UIDg
    m = np.isin(PASS, list(gset)); F_ = feats[m]; ym = PASS[m].astype(float); UIDg = UID[m]
    pred = np.full(len(ym), np.nan)
    for p in np.unique(ym):
        tr, te = ym != p, ym == p
        mu, sd = F_[tr].mean(0), F_[tr].std(0) + 1e-9
        A = (F_[tr] - mu) / sd; B = (F_[te] - mu) / sd
        w = np.linalg.solve(A.T @ A + 30 * np.eye(A.shape[1]), A.T @ (ym[tr] - ym[tr].mean()))
        pred[te] = B @ w + ym[tr].mean()
    return frame_eval(pred, ym.astype(int))


ALL, EARLY, LATE = set(range(12)), set(range(6)), set(range(6, 12))
res = {}
print(f"{'exp':38s} {'rho_frame':>9s} {'rho_pass':>8s}")
# A: deep supervised, normgray (illum-robust) — the honest tracks
for tag, region, gset in [("deepA_seam_norm_all", "seam", ALL), ("deepA_table_norm_all", "table", ALL),
                          ("deepA_seam_norm_early", "seam", EARLY), ("deepA_seam_norm_late", "seam", LATE),
                          ("deepA_table_norm_early", "table", EARLY)]:
    rf, rp, sc, ps = deep_supervised(region, gset, "norm")
    res[tag] = {"rho_frame": rf, "rho_pass": rp, "scores": sc, "passes": ps}
    print(f"{tag:38s} {rf:>+9.3f} {rp:>+8.3f}")
# B: SimCLR features (pretrain once per region) + probe
for region in ("seam", "table"):
    feats = simclr_features(region)
    for gname, gset in (("all", ALL), ("early", EARLY), ("late", LATE)):
        rf, rp, sc, ps = probe(feats, gset)
        tag = f"simclr_{region}_{gname}"
        res[tag] = {"rho_frame": rf, "rho_pass": rp, "scores": sc, "passes": ps}
        print(f"{tag:38s} {rf:>+9.3f} {rp:>+8.3f}")
(OUT / "p3_deep_results.json").write_text(json.dumps(res, indent=2))
print("\nwrote", OUT / "p3_deep_results.json")
