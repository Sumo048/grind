"""Grade ONLY passes 0-5 (neutral light) — blue passes excluded entirely.

Question: within the constant-light early half, can a model grade the seam by pass?
Detector-selected seam blocks vs plate-not-ROI baseline. Two graders, both
leave-one-PASS-out over the 6 early passes (held-out pass never in train), frame as
the unit (mean patch prediction per frame), headline = Spearman(frame pred, pass):
  - hand : v2 texture features + ridge rank regression
  - cnn  : small CNN regressor to pass index (illum-normalized input + jitter aug)
Decisive control: seam must grade and beat the inert plate baseline. If the bare
plate grades as well (session drift), it's not a grinding signal.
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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
THR, MAXF, EARLY = 0.65, 60, list(range(6))
torch.manual_seed(0); np.random.seed(0)


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


p7 = _imp("p7", "p7_cnn_train.py")
bs = _imp("p7bs", "p7_build_samples.py")
v2 = _imp("v2", "p0_confound_v2.py")
p1bm = _imp("p1bm", "p1_blocks_multiframe.py")


def collect():
    meta = json.loads(str(np.load(OUT / "p7_samples.npz", allow_pickle=True)["meta"]))
    B, C, NET = meta["BLK"], meta["ctx_px"], meta["NET_IN"]
    plate = np.array(json.loads((OUT / "seam_poly.json").read_text())["plate"], np.int32)
    bx0, by0, bw, bh = cv2.boundingRect(plate)
    cells = [(x, y) for y in range(by0, by0 + bh - B + 1, B) for x in range(bx0, bx0 + bw - B + 1, B)
             if cv2.pointPolygonTest(plate, (float(x + B / 2), float(y + B / 2)), False) >= 0]
    net = p7.TinyNet().to(DEV)
    net.load_state_dict(torch.load(OUT / "roi_cnn/roi_cnn.pt", map_location=DEV)); net.eval()
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    data = {"seam": [], "plate": []}    # list of (pass, uid, patch32_bgr, handfeat)
    for i in EARLY:
        p = f"pass_{i:02d}"
        st = read_images(ROOT / "rosbags" / sess[p], "/cam_watch/color/image_raw")
        uidx = [j for j in range(len(st.log_t))
                if p1bm.usable(p1bm.warp(cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR), p1bm.SEAM))]
        if len(uidx) > MAXF:
            uidx = [uidx[k] for k in np.linspace(0, len(uidx) - 1, MAXF).round().astype(int)]
        for j in uidx:
            bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
            ctx = np.stack([cv2.resize(bs.crop_context(bgr, int(x + B / 2), int(y + B / 2), C),
                                       (NET, NET)) for (x, y) in cells])
            prob = p7.predict(net, (ctx.astype(np.float32) / 255).transpose(0, 3, 1, 2).copy())
            uid = f"{i}_{j}"
            for k, (x, y) in enumerate(cells):
                patch = cv2.resize(bgr[y:y + B, x:x + B], (NET, NET))
                hf = v2.patch_features(bgr[y:y + B, x:x + B])
                tag = "seam" if prob[k] >= THR else "plate"
                data[tag].append((i, uid, patch, hf))
    return data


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


def illum_norm(x):       # per-patch per-channel z-norm -> kill brightness/exposure
    m = x.mean((2, 3), keepdim=True); sd = x.std((2, 3), keepdim=True) + 1e-4
    return (x - m) / sd


def cnn_lopo(items):
    """items: list of (pass, uid, patch32_bgr). LOPO over passes; frame-level Spearman."""
    P = np.array([it[0] for it in items]); U = [it[1] for it in items]
    X = (np.stack([it[2] for it in items]).astype(np.float32) / 255).transpose(0, 3, 1, 2)
    fpred, fpass, seen = {}, {}, defaultdict(list)
    for q in EARLY:
        tr, te = P != q, P == q
        Xtr = torch.from_numpy(X[tr]).to(DEV); ytr = torch.from_numpy(P[tr].astype(np.float32)).to(DEV)
        net = Reg().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        n = len(ytr)
        for _ in range(20):
            perm = torch.randperm(n, device=DEV); net.train()
            for k in range(0, n, 512):
                idx = perm[k:k + 512]; xb = illum_norm(Xtr[idx])
                if torch.rand(1).item() < 0.5: xb = torch.flip(xb, [3])
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    loss = ((net(xb) - ytr[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            Xte = torch.from_numpy(X[te]).to(DEV)
            pr = []
            for k in range(0, len(Xte), 1024):
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    pr.append(net(illum_norm(Xte[k:k + 1024])).float().cpu().numpy())
            pr = np.concatenate(pr)
        for u, pp, pa in zip(np.array(U)[te], pr, P[te]):
            seen[u].append(pp); fpass[u] = pa
    for u in seen:
        fpred[u] = np.mean(seen[u])
    uids = list(fpred)
    return spearmanr([fpred[u] for u in uids], [fpass[u] for u in uids]).statistic, len(uids)


def hand_lopo(items):
    P = np.array([it[0] for it in items]); U = np.array([it[1] for it in items])
    X = np.array([it[3] for it in items])[:, v2.TEX_IDX]
    fr = defaultdict(list); fp = {}
    for u, x, p in zip(U, X, P): fr[u].append(x); fp[u] = p
    uids = list(fr); Xf = np.array([np.mean(fr[u], 0) for u in uids]); pf = np.array([fp[u] for u in uids])
    preds = np.full(len(uids), np.nan)
    for q in EARLY:
        tr, te = pf != q, pf == q
        if te.sum() == 0: continue
        m, s = Xf[tr].mean(0), Xf[tr].std(0) + 1e-9
        A = ((Xf[tr] - m) / s); B = ((Xf[te] - m) / s)
        W = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (pf[tr] - pf[tr].mean()))
        preds[te] = B @ W + pf[tr].mean()
    return spearmanr(preds, pf).statistic, len(uids)


def main():
    data = collect()
    print(f"early seam patches={len(data['seam'])}  plate patches={len(data['plate'])}")
    res = {}
    for region in ("seam", "plate"):
        items = data[region]
        h, nh = hand_lopo(items)
        c, nc = cnn_lopo(items)
        res[region] = {"hand_rho": round(float(h), 3), "cnn_rho": round(float(c), 3), "n_frames": nh}
        print(f"{region:6s}: hand-ridge rho={h:+.3f}   CNN-regressor rho={c:+.3f}  (n_frames={nh})")
    (OUT / "p11_grade_early_results.json").write_text(json.dumps(res, indent=2))
    print("\nDecider: seam must beat plate baseline AND be clearly positive/monotonic.")
    print("wrote", OUT / "p11_grade_early_results.json")


if __name__ == "__main__":
    main()
