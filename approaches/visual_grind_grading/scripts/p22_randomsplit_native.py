"""LEAKY per-pass-anchor (random-within-pass) split on the native-patch pipeline.

Contrast to p21 (honest LOPO). Here we leave out RANDOM patches from each pass, so
every pass (=every session) appears in BOTH train and test. Then:
  - SupCon: build anchors for ALL K passes from train patches; grade test patches by
    softmax-similarity to those anchors (test pass HAS its own anchor -> leak).
  - CNN regressor: train on 70% patches (all passes), predict held-out 30%.
This is the user's original "anchor patches from each pass" idea. It LEAKS session
appearance (1 session/pass) so numbers inflate; useful only as the leak upper-bound to
compare against the honest LOPO (p21). Same native overlap ROI-width patches.

Graphs: p22_supcon_grading_randomsplit.png, p22_cnn_grading_randomsplit.png (z-scored).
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
EP_EARLY, EP_ENDSEL, EP_SUPCON = 30, 110, 50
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
rng0 = np.random.RandomState(0)
cap = max(1, int(1.5 * len(SEAM_WIN)))
if len(PLATE_WIN) > cap:
    PLATE_WIN = [PLATE_WIN[k] for k in sorted(rng0.choice(len(PLATE_WIN), cap, replace=False))]
print(f"patch={PW}x{PH} native stride=({SX},{SY}); windows/frame seam={len(SEAM_WIN)} plate={len(PLATE_WIN)}")


def patches(bgr, wins):
    return [bgr[y:y + PH, x:x + PW] for (x, y) in wins]


class Reg(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        s.h = nn.Linear(64, 1)

    def forward(s, x): return s.h(s.f(x).flatten(1)).squeeze(1)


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


def split(P, seed):
    """random within-pass: each pass -> FRAC_TEST patches to test, rest train."""
    rng = np.random.RandomState(seed); te = np.zeros(len(P), bool)
    for c in np.unique(P):
        idx = np.where(P == c)[0]; rng.shuffle(idx)
        nt = max(1, int(FRAC_TEST * len(idx))); te[idx[:nt]] = True
    return ~te, te


def cnn_perpass(P, X, epochs, bs=256):
    tr, te = split(P, 0)  # seed handled outside (torch); split fixed per call's np seed
    Xt = torch.from_numpy(X).to(DEV)
    net = Reg().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    yt = torch.from_numpy(P[tr].astype(np.float32)).to(DEV); n = int(tr.sum())
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEV); net.train()
        for k in range(0, n, bs):
            idx = perm[k:k + bs]
            if len(idx) < 2: continue
            xb = illum_norm(Xt[tr][idx])
            if torch.rand(1).item() < 0.5: xb = torch.flip(xb, [3])
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                loss = ((net(xb) - yt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        pr = net(illum_norm(Xt[te])).float().cpu().numpy()
    byp = defaultdict(list)
    for p, v in zip(P[te], pr): byp[int(p)].append(v)
    return {k: float(np.mean(byp[k])) for k in byp}


def supcon_perpass(P, X, epochs, bs=256):
    tr, te = split(P, 0)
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
    Ptr = P[tr]; allc = sorted(set(P))                  # anchors for ALL passes (leak)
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


# Fig 1: SupCon early, random split
sP, sX = arr(early, "seam"); pP, pX = arr(early, "plate")
print("supcon seam (randomsplit)..."); ks_s, mz_s, sd_s, r_s = seeded_z(supcon_perpass, (sP, sX, EP_SUPCON))
print("supcon plate..."); ks_p, mz_p, sd_p, r_p = seeded_z(supcon_perpass, (pP, pX, EP_SUPCON))
results["supcon_early"] = {"seam_rho": round(r_s, 3), "plate_rho": round(r_p, 3)}
fig, ax = plt.subplots(figsize=(6.4, 4.7))
panel(ax, ks_s, mz_s, sd_s, r_s, ks_p, mz_p, sd_p, r_p,
      "SupCon — early 0–5 — RANDOM within-pass split (LEAKY: test pass seen in train)\n"
      "z-scored predicted grade vs true pass (native overlap patches, mean±std seeds)")
fig.tight_layout(); fig.savefig(OUT / "p22_supcon_grading_randomsplit.png", dpi=130); plt.close(fig)
print("wrote p22_supcon_grading_randomsplit.png")

# Fig 2: CNN regressor, random split
fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.9))
specs = [("early 0–5 (dense clean)", early, set(range(6)), EP_EARLY),
         ("all 12 (endsel)", endsel, None, EP_ENDSEL),
         ("late 6–11 (endsel)", endsel, set(range(6, 12)), EP_ENDSEL)]
for ax, (ttl, src, keep, ep) in zip(axs, specs):
    sP, sX = arr(src, "seam", keep); pP, pX = arr(src, "plate", keep)
    print(f"cnn {ttl} seam (randomsplit)..."); ks_s, mz_s, sd_s, r_s = seeded_z(cnn_perpass, (sP, sX, ep))
    print(f"cnn {ttl} plate..."); ks_p, mz_p, sd_p, r_p = seeded_z(cnn_perpass, (pP, pX, ep))
    results[f"cnn_{ttl}"] = {"seam_rho": round(r_s, 3), "plate_rho": round(r_p, 3), "epochs": ep}
    panel(ax, ks_s, mz_s, sd_s, r_s, ks_p, mz_p, sd_p, r_p, f"CNN regressor — {ttl}")
fig.suptitle("CNN regressor — RANDOM within-pass split (LEAKY): z-scored grade vs true pass "
             "(seam/ROI vs non-ROI control; native overlap patches; mean±std seeds)", fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(OUT / "p22_cnn_grading_randomsplit.png", dpi=130); plt.close(fig)
print("wrote p22_cnn_grading_randomsplit.png")

# compare to honest LOPO (p21)
try:
    lopo = json.loads((OUT / "p21_results.json").read_text())
except Exception:
    lopo = {}
results["_compare_lopo_p21"] = lopo
(OUT / "p22_results.json").write_text(json.dumps(results, indent=2))
print("\nRANDOM-SPLIT (leaky):", json.dumps({k: v for k, v in results.items() if not k.startswith("_")}))
print("LOPO (honest, p21) :", json.dumps(lopo))
