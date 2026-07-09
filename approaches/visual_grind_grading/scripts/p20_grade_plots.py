"""Graphs: how SupCon (p18) and CNN regressor (p19) GRADE patches, ROI vs non-ROI.

For each approach plot predicted grade (y) vs true pass (x), seam(ROI) vs inert
plate(non-ROI), error bars = std over 4 seeds, dashed identity reference. The story
the graphs tell: the never-ground PLATE grades the passes as well as / better than the
ground SEAM -> the model reads per-session appearance (confound), not grinding.

Fig 1  p20_supcon_grading.png  : SupCon anchor-ordinal, early 0-5, seam vs plate.
Fig 2  p20_cnn_grading.png     : CNN regressor, 3 panels (early 0-5 / all-12 / late).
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [0, 1, 2, 3]


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


p11 = _imp("p11", "p11_grade_early.py")
p13 = _imp("p13", "p13_clean_grade.py")

roi = np.array(json.loads((OUT / "seam_poly.json").read_text())["roi"], np.int32)
rx0, ry0, rw, rh = cv2.boundingRect(roi)
SEAM_CX, W = rx0 + rw // 2, rw
Y0, Y1, H, YS, PLATE_DX = ry0, ry0 + rh, 24, 14, 110
NETIN = (24, 64)


def bands(bgr, cx):
    x0 = max(0, cx - W // 2); x1 = min(bgr.shape[1], cx + W // 2)
    return [bgr[y:y + H, x0:x1] for y in range(Y0, Y1 - H + 1, YS)]


def is_clean(bgr):
    s, gl, d = p13.clean_metrics(bgr)
    return s < 0.003 and gl < 0.03 and d < 0.06


# ---------------- SupCon (copied from p18) ----------------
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
    z = F.normalize(z, dim=1); sim = z @ z.T / temp
    N = z.shape[0]; eye = torch.eye(N, device=z.device)
    logits = sim - sim.max(1, keepdim=True).values.detach()
    exp = torch.exp(logits) * (1 - eye)
    logp = logits - torch.log(exp.sum(1, keepdim=True) + 1e-9)
    pos = (lbl[:, None] == lbl[None, :]).float() * (1 - eye)
    return -((pos * logp).sum(1) / (pos.sum(1) + 1e-9)).mean()


def supcon_perpass(P, X):                     # one seed -> {pass: soft-ordinal pred}
    Xt_all = torch.from_numpy(X).to(DEV); preds = {}
    for q in sorted(set(P)):
        tr, te = P != q, P == q
        net = Enc().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        Xtr = Xt_all[tr]; ytr = torch.from_numpy(P[tr]).to(DEV)
        for _ in range(60):
            perm = torch.randperm(len(ytr), device=DEV); net.train()
            for k in range(0, len(ytr), 256):
                idx = perm[k:k + 256]
                if len(idx) < 4: continue
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    z = net(p11.illum_norm(Xtr[idx])); loss = supcon(z.float(), ytr[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            Z = F.normalize(net(p11.illum_norm(Xt_all)).float(), dim=1).cpu().numpy()
        trp = sorted(set(P[tr]))
        anc = np.stack([Z[P == c].mean(0) for c in trp])
        anc /= (np.linalg.norm(anc, axis=1, keepdims=True) + 1e-9)
        sims = Z[te] @ anc.T; wt = np.exp(sims / 0.1); wt /= wt.sum(1, keepdims=True)
        preds[int(q)] = float((wt @ np.array(trp, np.float32)).mean())
    return preds


# ---------------- CNN regressor (copied from p19) ----------------
def cnn_perpass(P, U, X):                     # one seed -> {pass: mean pred}
    Xt = torch.from_numpy(X).to(DEV); fp = defaultdict(list)
    for q in np.unique(P):
        tr, te = P != q, P == q
        net = p11.Reg().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        yt = torch.from_numpy(P[tr].astype(np.float32)).to(DEV)
        for _ in range(25):
            perm = torch.randperm(len(yt), device=DEV); net.train()
            for k in range(0, len(yt), 128):
                idx = perm[k:k + 128]
                if len(idx) < 2: continue
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    loss = ((net(p11.illum_norm(Xt[tr][idx])) - yt[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pr = net(p11.illum_norm(Xt[te])).float().cpu().numpy()
        for u, v in zip(U[te], pr): fp[u].append(v)
    fpass = {u: p for p, u in zip(P, U)}; fv = {u: np.mean(fp[u]) for u in fp}
    byp = defaultdict(list)
    for u, v in fv.items(): byp[fpass[u]].append(v)
    return {int(k): float(np.mean(byp[k])) for k in byp}


def seeded(fn, *a):
    """run fn under each seed, return passes, mean, std (aligned)."""
    runs = []
    for sd in SEEDS:
        torch.manual_seed(sd); np.random.seed(sd)
        runs.append(fn(*a))
    ks = sorted(runs[0])
    M = np.array([[r[k] for k in ks] for r in runs])
    return np.array(ks), M.mean(0), M.std(0)


# ---------------- gather data ----------------
summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
sess = {r["pass"]: r["session"] for r in summ}
early = {"seam": ([], [], []), "plate": ([], [], [])}
for i in range(6):
    st = read_images(ROOT / "rosbags" / sess[f"pass_{i:02d}"], "/cam_watch/color/image_raw")
    for j in range(len(st.log_t)):
        bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
        if not is_clean(bgr): continue
        uid = f"{i}_{j}"
        for region, cx in (("seam", SEAM_CX), ("plate", SEAM_CX + PLATE_DX)):
            for b in bands(bgr, cx):
                early[region][0].append(i); early[region][1].append(uid)
                early[region][2].append(cv2.resize(b, (NETIN[1], NETIN[0])))
endsel = {"seam": ([], [], []), "plate": ([], [], [])}
for i in range(12):
    f = next(SEL.glob(f"pass_{i:02d}_f*.jpg")); bgr = cv2.imread(str(f)); uid = f"e{i}"
    for region, cx in (("seam", SEAM_CX), ("plate", SEAM_CX + PLATE_DX)):
        for b in bands(bgr, cx):
            endsel[region][0].append(i); endsel[region][1].append(uid)
            endsel[region][2].append(cv2.resize(b, (NETIN[1], NETIN[0])))


def arr(d, region, keep=None):
    P = np.array(d[region][0]); U = np.array(d[region][1])
    X = (np.stack(d[region][2]).astype(np.float32) / 255).transpose(0, 3, 1, 2)
    if keep is not None:
        m = np.isin(P, list(keep)); P, U, X = P[m], U[m], X[m]
    return P, U, X


CSEAM, CPLATE = "#c0392b", "#2c7fb8"


def panel(ax, ks_s, ms_s, sd_s, ks_p, ms_p, sd_p, title, ylab):
    ax.errorbar(ks_s, ms_s, yerr=sd_s, fmt="o-", color=CSEAM, capsize=3, lw=2,
                label=f"seam / ROI (ground)  ρ={spearmanr(ms_s, ks_s).statistic:+.2f}")
    ax.errorbar(ks_p, ms_p, yerr=sd_p, fmt="s--", color=CPLATE, capsize=3, lw=2,
                label=f"plate / non-ROI (never ground)  ρ={spearmanr(ms_p, ks_p).statistic:+.2f}")
    lo, hi = min(ks_s), max(ks_s)
    a = np.array([lo, hi])
    yl = np.concatenate([ms_s, ms_p])
    ax.plot(a, (a - lo) / (hi - lo) * (yl.max() - yl.min()) + yl.min(),
            ":", color="gray", lw=1, label="ideal monotone (ref)")
    ax.set_title(title, fontsize=10); ax.set_xlabel("true pass (ground amount →)")
    ax.set_ylabel(ylab); ax.set_xticks(ks_s); ax.legend(fontsize=7); ax.grid(alpha=0.25)


# ---------------- Fig 1: SupCon ----------------
sP, sU, sX = arr(early, "seam"); pP, pU, pX = arr(early, "plate")
print("supcon seam..."); ks_s, ms_s, sd_s = seeded(supcon_perpass, sP, sX)
print("supcon plate..."); ks_p, ms_p, sd_p = seeded(supcon_perpass, pP, pX)
fig, ax = plt.subplots(figsize=(6.2, 4.6))
panel(ax, ks_s, ms_s, sd_s, ks_p, ms_p, sd_p,
      "SupCon (anchor-distance ordinal) — early passes 0–5, dense clean\n"
      "predicted grade vs true pass  (mean±std, 4 seeds)", "predicted grade (anchor ordinal)")
fig.tight_layout(); fig.savefig(OUT / "p20_supcon_grading.png", dpi=130); plt.close(fig)
print("wrote p20_supcon_grading.png")

# ---------------- Fig 2: CNN regressor, 3 panels ----------------
fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.8))
specs = [("early 0–5 (dense clean)", early, set(range(6))),
         ("all 12 passes (endsel)", endsel, None),
         ("late 6–11 (endsel)", endsel, set(range(6, 12)))]
for ax, (ttl, src, keep) in zip(axs, specs):
    sP, sU, sX = arr(src, "seam", keep); pP, pU, pX = arr(src, "plate", keep)
    print(f"cnn {ttl} seam..."); ks_s, ms_s, sd_s = seeded(cnn_perpass, sP, sU, sX)
    print(f"cnn {ttl} plate..."); ks_p, ms_p, sd_p = seeded(cnn_perpass, pP, pU, pX)
    panel(ax, ks_s, ms_s, sd_s, ks_p, ms_p, sd_p,
          f"CNN regressor — {ttl}", "predicted grade (pass units)")
fig.suptitle("CNN regressor: predicted grade vs true pass  (seam/ROI vs inert plate/non-ROI, mean±std 4 seeds)",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(OUT / "p20_cnn_grading.png", dpi=130); plt.close(fig)
print("wrote p20_cnn_grading.png")
