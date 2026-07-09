"""Supervised contrastive on EARLY passes 0-5 only (user ask), seam vs inert-plate.

User: "clear difference pass 0->5; an NN / contrastive should detect it."
True. The decisive question is GRINDING vs SESSION: with 1 session/pass, a pass-
separator is also a session-classifier. The only internal control is whether the
seam beats the inert PLATE region (same frames, same light, never ground).

Protocol (honest LOPO anchor-distance, exactly the user's earlier idea):
  for held-out pass q in 0..5:
    train SupCon encoder on patches of the OTHER 5 early passes (group by pass),
    embed all patches, build 5 class anchors (mean embedding per training pass),
    predict each held-out patch's ordinal = softmax-similarity-weighted anchor pass.
  Spearman(mean pred per pass, true pass) over the 6 passes. Run for seam AND plate.
Dense clean frames only (p13 gate). Wide bands (~ROI width), like p16b.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


p11 = _imp("p11", "p11_grade_early.py")
p13 = _imp("p13", "p13_clean_grade.py")

roi = np.array(json.loads((OUT / "seam_poly.json").read_text())["roi"], np.int32)
rx0, ry0, rw, rh = cv2.boundingRect(roi)
SEAM_CX, ROI_W = rx0 + rw // 2, rw
Y0, Y1, H, YS, PLATE_DX = ry0, ry0 + rh, 24, 14, 110
W = ROI_W
NETIN = (24, 64)


def bands(bgr, cx):
    x0 = max(0, cx - W // 2); x1 = min(bgr.shape[1], cx + W // 2)
    return [cv2.resize(bgr[y:y + H, x0:x1], (NETIN[1], NETIN[0]))
            for y in range(Y0, Y1 - H + 1, YS)]


def is_clean(bgr):
    s, gl, d = p13.clean_metrics(bgr)
    return s < 0.003 and gl < 0.03 and d < 0.06


class Enc(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(64, dim)

    def forward(self, x):
        return self.head(self.f(x))


def supcon(z, lbl, temp=0.1):
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temp
    N = z.shape[0]
    eye = torch.eye(N, device=z.device)
    logits = sim - sim.max(1, keepdim=True).values.detach()
    exp = torch.exp(logits) * (1 - eye)
    logp = logits - torch.log(exp.sum(1, keepdim=True) + 1e-9)
    pos = (lbl[:, None] == lbl[None, :]).float() * (1 - eye)
    mlpp = (pos * logp).sum(1) / (pos.sum(1) + 1e-9)
    return -mlpp.mean()


def lopo_anchor(P, X):
    """P int pass labels, X (N,3,24,64) float. Returns Spearman over 6 passes."""
    Xt_all = torch.from_numpy(X).to(DEV)
    preds = {}                                   # held-out pass -> mean soft-ordinal
    for q in sorted(set(P)):
        tr = P != q; te = P == q
        net = Enc().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        Xtr = Xt_all[tr]; ytr = torch.from_numpy(P[tr]).to(DEV)
        for _ in range(60):
            perm = torch.randperm(len(ytr), device=DEV); net.train()
            for k in range(0, len(ytr), 256):
                idx = perm[k:k + 256]
                if len(idx) < 4: continue
                xb = p11.illum_norm(Xtr[idx])
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    z = net(xb); loss = supcon(z.float(), ytr[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            Z = F.normalize(net(p11.illum_norm(Xt_all)).float(), dim=1).cpu().numpy()
        trp = sorted(set(P[tr]))
        anchors = np.stack([Z[(P == c)].mean(0) for c in trp])       # (5, dim)
        anchors /= (np.linalg.norm(anchors, axis=1, keepdims=True) + 1e-9)
        zte = Z[te]
        sims = zte @ anchors.T                                       # (n_te, 5)
        wt = np.exp(sims / 0.1); wt /= wt.sum(1, keepdims=True)
        soft = wt @ np.array(trp, np.float32)                       # softmax-weighted anchor pass
        preds[q] = float(soft.mean())
    ks = sorted(preds)
    rho = spearmanr([preds[k] for k in ks], ks).statistic
    return round(float(rho), 3), {int(k): round(preds[k], 3) for k in ks}


# ---- gather dense clean early frames ----
summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
sess = {r["pass"]: r["session"] for r in summ}
rows = {"seam": ([], []), "plate": ([], [])}
for i in range(6):
    st = read_images(ROOT / "rosbags" / sess[f"pass_{i:02d}"], "/cam_watch/color/image_raw")
    nclean = 0
    for j in range(len(st.log_t)):
        bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
        if not is_clean(bgr): continue
        nclean += 1
        for region, cx in (("seam", SEAM_CX), ("plate", SEAM_CX + PLATE_DX)):
            for b in bands(bgr, cx):
                rows[region][0].append(i)
                rows[region][1].append(b)
    print(f"pass_{i:02d}: {nclean} clean frames")

SEEDS = [0, 1, 2, 3]
res = {}
for region in ("seam", "plate"):
    P = np.array(rows[region][0])
    X = (np.stack(rows[region][1]).astype(np.float32) / 255).transpose(0, 3, 1, 2)
    rhos, absrhos, last = [], [], None
    for sd in SEEDS:
        torch.manual_seed(sd); np.random.seed(sd)
        rho, perpass = lopo_anchor(P, X)
        rhos.append(rho); absrhos.append(abs(rho)); last = perpass
        print(f"  [{region} seed {sd}] rho={rho:+.3f}  |rho|={abs(rho):.3f}")
    res[region] = {"rho_seeds": rhos, "rho_mean": round(float(np.mean(rhos)), 3),
                   "absrho_mean": round(float(np.mean(absrhos)), 3),
                   "per_pass_pred_lastseed": last, "n_patches": int(len(P))}
    print(f"=== {region.upper()} SupCon early 0-5 (n_patches={len(P)}) ===")
    print(f"  rho mean {res[region]['rho_mean']:+.3f}   |rho| mean {res[region]['absrho_mean']:.3f}\n")

print(f"\nORDERING POWER (|rho|, higher=separates sessions better):")
print(f"  SEAM  |rho| {res['seam']['absrho_mean']:.3f}   (ground)")
print(f"  PLATE |rho| {res['plate']['absrho_mean']:.3f}   (NEVER ground)")
print(f"  -> if plate >= seam, the 0->5 signal is session appearance, not grinding.")
(OUT / "p18_supcon_early_results.json").write_text(json.dumps(res, indent=2))
print("wrote", OUT / "p18_supcon_early_results.json")
