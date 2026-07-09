"""Phase 2: small leakage-safe ordinal CNN on the seam region, vs table baseline.

Headline = Spearman(per-pass predicted score, true pass) under leave-one-PASS-out.
Also within-regime LOPO (early/late) and leave-block-out (spatial). Two input
modes: rgb (color, exposes lighting confound) and normgray (per-block z-scored
grayscale, illumination-robust). The seam must beat the same-shape table baseline
by a clear margin, else the model learned session/lighting, not grinding.

CPU, tiny net (~50k params). Deterministic seeds.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

torch.set_num_threads(4)
torch.manual_seed(0)
np.random.seed(0)

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
D = np.load(OUT / "p2_crops.npz")
PASS, UID, BLK = D["passes"], D["uid"], D["block"]


def prep(region, mode):
    imgs = D[region].astype(np.float32)            # (N,90,90,3) BGR 0-255
    if mode == "rgb":
        x = imgs[..., ::-1] / 255.0                # ->RGB 0-1
        x = (x - 0.5) / 0.5
        return np.ascontiguousarray(x.transpose(0, 3, 1, 2)), 3
    g = imgs @ np.float32([0.114, 0.587, 0.299])   # BGR->gray
    g = (g - g.mean((1, 2), keepdims=True)) / (g.std((1, 2), keepdims=True) + 1e-5)
    return g[:, None], 1                            # (N,1,90,90)


class Net(nn.Module):
    def __init__(self, cin):
        super().__init__()
        def blk(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.ReLU())
        self.f = nn.Sequential(blk(cin, 16), blk(16, 32), blk(32, 64), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.f(x).flatten(1)).squeeze(1)


def augment(xb, mode):
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, [3])
    p = 6
    xb = nn.functional.pad(xb, [p] * 4, mode="reflect")
    i, j = torch.randint(0, 2 * p, (2,))
    xb = xb[:, :, i:i + 90, j:j + 90]
    if mode == "rgb":
        xb = xb * (1 + 0.2 * (torch.rand(1).item() - 0.5)) + 0.2 * (torch.rand(1).item() - 0.5)
    return xb


def train_fold(Xtr, ytr, Xte, cin, mode, epochs=20):
    dev = "cpu"
    net = Net(cin).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xtr = torch.tensor(Xtr); ytr = torch.tensor(ytr, dtype=torch.float32)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr))
        for k in range(0, len(perm), 256):
            idx = perm[k:k + 256]
            xb = augment(Xtr[idx], mode); yb = ytr[idx]
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(xb), yb)
            loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xte)).numpy()


def run(region, mode, passes_set, split="pass", epochs=20):
    X, cin = prep(region, mode)
    m = np.isin(PASS, list(passes_set))
    Xm, ym, uidm, blkm = X[m], PASS[m].astype(np.float32), UID[m], BLK[m]
    yn = (ym - ym.mean()) / (ym.max() - ym.min() + 1e-9)
    preds = np.full(len(ym), np.nan)
    if split == "pass":
        folds = [(np.where(ym != p)[0], np.where(ym == p)[0]) for p in np.unique(ym)]
    else:  # leave-block-out (spatial)
        folds = [(np.where(blkm != b)[0], np.where(blkm == b)[0]) for b in np.unique(blkm)]
    for tr, te in folds:
        preds[te] = train_fold(Xm[tr], yn[tr], Xm[te], cin, mode, epochs)
    # frame-level then per-pass aggregation
    uids = np.unique(uidm)
    fpred = np.array([preds[uidm == u].mean() for u in uids])
    fpass = np.array([ym[uidm == u][0] for u in uids])
    rho_frame = spearmanr(fpred, fpass).statistic
    ps = np.unique(fpass)
    pscore = np.array([fpred[fpass == p].mean() for p in ps])
    rho_pass = spearmanr(pscore, ps).statistic
    return round(float(rho_frame), 3), round(float(rho_pass), 3), pscore.tolist(), ps.tolist()


ALL, EARLY, LATE = set(range(12)), set(range(6)), set(range(6, 12))
results = {}
print(f"{'exp':34s} {'rho_frame':>9s} {'rho_pass':>8s}")
plan = [
    ("seam_rgb_all", "seam", "rgb", ALL, "pass"),
    ("table_rgb_all", "table", "rgb", ALL, "pass"),
    ("seam_norm_all", "seam", "normgray", ALL, "pass"),
    ("table_norm_all", "table", "normgray", ALL, "pass"),
    ("seam_norm_early", "seam", "normgray", EARLY, "pass"),
    ("table_norm_early", "table", "normgray", EARLY, "pass"),
    ("seam_norm_late", "seam", "normgray", LATE, "pass"),
    ("table_norm_late", "table", "normgray", LATE, "pass"),
    ("seam_norm_leaveblock", "seam", "normgray", ALL, "block"),
]
for name, region, mode, pset, split in plan:
    rf, rp, pscore, ps = run(region, mode, pset, split)
    results[name] = {"rho_frame": rf, "rho_pass": rp, "pass_scores": pscore, "passes": ps}
    print(f"{name:34s} {rf:>+9.3f} {rp:>+8.3f}")
(OUT / "p2_results.json").write_text(json.dumps(results, indent=2))
print("\nwrote", OUT / "p2_results.json")
