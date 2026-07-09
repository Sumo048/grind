"""SupCon with RANDOM within-pass split (per-pass anchors, LEAKY) on early / all-12 /
late -> 3-panel plot, same layout as p23 (which used honest LOPO).

NO LOPO. Each pass split ~70/30 train/test, so every pass (=session) is in both. SupCon
builds anchors for ALL K passes from train patches; test patch graded by softmax-
similarity to those anchors (its own session's anchor included -> leak). Numbers
inflate vs LOPO; this is the leak upper-bound. Same native overlap ROI-width patches.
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
SEEDS = [0, 1, 2]
EP_EARLY, EP_ENDSEL = 50, 110
FRAC_TEST = 0.30
IMG_H, IMG_W = 720, 1280

poly = json.loads((OUT / "seam_poly.json").read_text())
roi = np.array(poly["roi"], np.int32); plate = np.array(poly["plate"], np.int32)
rx0, ry0, rw, rh = cv2.boundingRect(roi)
PW, PH, SX, SY = rw, 20, 7, 7

roi_m = np.zeros((IMG_H, IMG_W), np.float64); cv2.fillPoly(roi_m, [roi], 1)
pl_m = np.zeros((IMG_H, IMG_W), np.float64); cv2.fillPoly(pl_m, [plate], 1)
roi_int = cv2.integral(roi_m); pl_int = cv2.integral(pl_m)
bx0, by0, bw, bh = cv2.boundingRect(plate)


def frac(integ, x, y):
    s = integ[y + PH, x + PW] - integ[y, x + PW] - integ[y + PH, x] + integ[y, x]
    return s / (PW * PH)


SEAM_WIN, PLATE_WIN = [], []
for y in range(by0, by0 + bh - PH + 1, SY):
    for x in range(bx0, bx0 + bw - PW + 1, SX):
        fr, fp = frac(roi_int, x, y), frac(pl_int, x, y)
        if fr >= 0.50: SEAM_WIN.append((x, y))
        elif fp >= 0.80 and fr <= 0.02: PLATE_WIN.append((x, y))
cap = max(1, int(1.5 * len(SEAM_WIN)))
if len(PLATE_WIN) > cap:
    sel = np.random.RandomState(0).choice(len(PLATE_WIN), cap, replace=False)
    PLATE_WIN = [PLATE_WIN[k] for k in sorted(sel)]
print(f"patch={PW}x{PH} native stride=({SX},{SY}); windows/frame seam={len(SEAM_WIN)} plate={len(PLATE_WIN)}")


def patches(bgr, wins):
    return [bgr[y:y + PH, x:x + PW] for (x, y) in wins]


class Enc(nn.Module):
    def __init__(s, dim=32):
        super().__init__()
        s.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        s.head = nn.Linear(64, dim)

    def forward(s, x): return s.head(s.f(x))


def illum_norm(x):
    m = x.mean((2, 3), keepdim=True); sd = x.std((2, 3), keepdim=True) + 1e-4
    return (x - m) / sd


def supcon(z, lbl, temp=0.1):
    z = F.normalize(z, dim=1); sim = z @ z.T / temp
    N = z.shape[0]; eye = torch.eye(N, device=z.device)
    logits = sim - sim.max(1, keepdim=True).values.detach()
    exp = torch.exp(logits) * (1 - eye)
    logp = logits - torch.log(exp.sum(1, keepdim=True) + 1e-9)
    pos = (lbl[:, None] == lbl[None, :]).float() * (1 - eye)
    return -((pos * logp).sum(1) / (pos.sum(1) + 1e-9)).mean()


def rnd_split(P):                                  # per-seed via global np.random
    te = np.zeros(len(P), bool)
    for c in np.unique(P):
        idx = np.where(P == c)[0]; np.random.shuffle(idx)
        nt = max(1, int(FRAC_TEST * len(idx))); te[idx[:nt]] = True
    return ~te, te


def supcon_randomsplit(P, X, epochs, bs=256):
    tr, te = rnd_split(P)
    Xt = torch.from_numpy(X).to(DEV)
    net = Enc().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xtr = Xt[tr]; ytr = torch.from_numpy(P[tr]).to(DEV); n = int(tr.sum())
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEV); net.train()
        for k in range(0, n, bs):
            idx = perm[k:k + bs]
            if len(idx) < 4: continue
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                z = net(illum_norm(Xtr[idx])); loss = supcon(z.float(), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        Z = F.normalize(net(illum_norm(Xt)).float(), dim=1).cpu().numpy()
    Ptr = P[tr]; allc = sorted(set(P))             # anchors for ALL passes (leak)
    anc = np.stack([Z[tr][Ptr == c].mean(0) for c in allc])
    anc /= (np.linalg.norm(anc, axis=1, keepdims=True) + 1e-9)
    sims = Z[te] @ anc.T; wt = np.exp(sims / 0.1); wt /= wt.sum(1, keepdims=True)
    soft = wt @ np.array(allc, np.float32)
    byp = defaultdict(list)
    for p, v in zip(P[te], soft): byp[int(p)].append(v)
    return {k: float(np.mean(byp[k])) for k in byp}


def seeded_z(fn, args):
    per = []
    for sd in SEEDS:
        torch.manual_seed(sd); np.random.seed(sd)
        d = fn(*args); ks = sorted(d)
        v = np.array([d[k] for k in ks], float)
        per.append((v - v.mean()) / (v.std() + 1e-9))
    Z = np.array(per); ks = np.array(ks); mz = Z.mean(0)
    return ks, mz, Z.std(0), float(spearmanr(mz, ks).statistic)


p13 = importlib.util.module_from_spec(importlib.util.spec_from_file_location("p13", HERE / "p13_clean_grade.py"))
importlib.util.spec_from_file_location("p13", HERE / "p13_clean_grade.py").loader.exec_module(p13)


def is_clean(bgr):
    s, gl, d = p13.clean_metrics(bgr)
    return s < 0.003 and gl < 0.03 and d < 0.06


summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
sess = {r["pass"]: r["session"] for r in summ}
early = {"seam": ([], []), "plate": ([], [])}
for i in range(6):
    st = read_images(ROOT / "rosbags" / sess[f"pass_{i:02d}"], "/cam_watch/color/image_raw")
    for j in range(len(st.log_t)):
        bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
        if not is_clean(bgr): continue
        for region, wins in (("seam", SEAM_WIN), ("plate", PLATE_WIN)):
            for pch in patches(bgr, wins):
                early[region][0].append(i); early[region][1].append(pch)
endsel = {"seam": ([], []), "plate": ([], [])}
for i in range(12):
    f = next(SEL.glob(f"pass_{i:02d}_f*.jpg")); bgr = cv2.imread(str(f))
    for region, wins in (("seam", SEAM_WIN), ("plate", PLATE_WIN)):
        for pch in patches(bgr, wins):
            endsel[region][0].append(i); endsel[region][1].append(pch)


def arr(d, region, keep=None):
    P = np.array(d[region][0])
    X = (np.stack(d[region][1]).astype(np.float32) / 255).transpose(0, 3, 1, 2)
    if keep is not None:
        m = np.isin(P, list(keep)); P, X = P[m], X[m]
    return P, X


CSEAM, CPLATE = "#c0392b", "#2c7fb8"
results = {}


def panel(ax, ks_s, mz_s, sd_s, r_s, ks_p, mz_p, sd_p, r_p, title):
    ax.errorbar(ks_s, mz_s, yerr=sd_s, fmt="o-", color=CSEAM, capsize=3, lw=2,
                label=f"seam / ROI (ground)  ρ={r_s:+.2f}")
    ax.errorbar(ks_p, mz_p, yerr=sd_p, fmt="s--", color=CPLATE, capsize=3, lw=2,
                label=f"non-ROI control (same session/light)  ρ={r_p:+.2f}")
    z = (ks_s - ks_s.mean()) / (ks_s.std() + 1e-9)
    ax.plot(ks_s, z, ":", color="gray", lw=1.2, label="ideal monotone (ref)")
    ax.set_title(title, fontsize=10); ax.set_xlabel("true pass (ground amount →)")
    ax.set_ylabel("predicted grade (z-scored)"); ax.set_xticks(ks_s)
    ax.legend(fontsize=7); ax.grid(alpha=0.25)


fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.9))
specs = [("early 0–5 (dense clean)", early, set(range(6)), EP_EARLY),
         ("all 12 (endsel)", endsel, None, EP_ENDSEL),
         ("late 6–11 (endsel)", endsel, set(range(6, 12)), EP_ENDSEL)]
for ax, (ttl, src, keep, ep) in zip(axs, specs):
    sP, sX = arr(src, "seam", keep); pP, pX = arr(src, "plate", keep)
    print(f"supcon {ttl} (ep={ep}) seam (randomsplit)..."); ks_s, mz_s, sd_s, r_s = seeded_z(supcon_randomsplit, (sP, sX, ep))
    print(f"supcon {ttl} plate..."); ks_p, mz_p, sd_p, r_p = seeded_z(supcon_randomsplit, (pP, pX, ep))
    results[f"supcon_{ttl}"] = {"seam_rho": round(r_s, 3), "plate_rho": round(r_p, 3), "epochs": ep}
    panel(ax, ks_s, mz_s, sd_s, r_s, ks_p, mz_p, sd_p, r_p, f"SupCon (random split) — {ttl}")
fig.suptitle("Supervised contrastive — RANDOM within-pass split (LEAKY: test pass seen in train): "
             "z-scored predicted grade vs true pass (seam/ROI vs non-ROI control; native overlap patches; mean±std seeds)",
             fontsize=10.0)
fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(OUT / "p24_supcon_grading_randomsplit.png", dpi=130); plt.close(fig)
print("wrote p24_supcon_grading_randomsplit.png")
(OUT / "p24_results.json").write_text(json.dumps(results, indent=2))
print("RESULTS:", json.dumps(results))
