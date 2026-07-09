"""Small CNN ROI detector: leave-one-pass-out, lighting-robust augmentation,
threshold tuning. Trains on context patches from p7_build_samples.py.

- Tiny net (~24k params, << 5M), GPU bf16, class-balanced BCE.
- Color/brightness jitter augmentation -> robust to the neutral->blue cast.
- LOPO: train on 11 passes, test held-out; pool held-out probs for honest metrics.
- Threshold sweep on pooled held-out probs (user: tune threshold last).
- Final model on all passes -> ROI heatmaps + saved weights.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"
VIZ = OUT / "roi_cnn"; VIZ.mkdir(exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


bs = _imp("p7bs", "p7_build_samples.py")


class TinyNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1))
        s.head = nn.Linear(64, 1)

    def forward(s, x):
        return s.head(s.f(x).flatten(1)).squeeze(1)


def augment(x):
    """x: (B,3,H,W) in [0,1]. Lighting-robust jitter + flips (train only)."""
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, [3])
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, [2])
    gain = (0.7 + 0.6 * torch.rand(x.size(0), 3, 1, 1, device=x.device))   # per-channel gain
    bright = (-0.1 + 0.2 * torch.rand(x.size(0), 1, 1, 1, device=x.device))
    return (x * gain + bright).clamp(0, 1)


def train_fold(Xtr, ytr, epochs=12, bs_=512, aug=True):
    net = TinyNet().to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    pos = max(1, int(ytr.sum())); neg = len(ytr) - pos
    pw = torch.tensor([neg / pos], device=DEV)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xtr = torch.from_numpy(Xtr).to(DEV); ytr = torch.from_numpy(ytr).float().to(DEV)
    n = len(ytr)
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEV)
        net.train()
        for k in range(0, n, bs_):
            idx = perm[k:k + bs_]
            xb = Xtr[idx]
            if aug:
                xb = augment(xb)
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                loss = lossf(net(xb), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return net


@torch.no_grad()
def predict(net, X, bs_=1024):
    net.eval(); out = []
    Xt = torch.from_numpy(X)
    for k in range(0, len(X), bs_):
        xb = Xt[k:k + bs_].to(DEV)
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            out.append(torch.sigmoid(net(xb)).float().cpu().numpy())
    return np.concatenate(out)


def prf(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tp = int(((yh == 1) & (y == 1)).sum()); fp = int(((yh == 1) & (y == 0)).sum())
    fn = int(((yh == 0) & (y == 1)).sum())
    pr = tp / (tp + fp + 1e-9); rc = tp / (tp + fn + 1e-9)
    return pr, rc, 2 * pr * rc / (pr + rc + 1e-9)


def main():
    d = np.load(OUT / "p7_samples.npz", allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    X = (d["patches"].astype(np.float32) / 255.0).transpose(0, 3, 1, 2).copy()  # (N,3,H,W) BGR
    y = d["y"].astype(np.int64); pid = d["pid"].astype(np.int64)
    print(f"{len(y)} samples, {int(y.sum())} pos ({y.mean()*100:.1f}%), dev={DEV}, "
          f"net params={sum(p.numel() for p in TinyNet().parameters())}")

    probs = np.full(len(y), np.nan);
    for q in range(12):
        tr, te = pid != q, pid == q
        if y[tr].sum() == 0 or te.sum() == 0:
            continue
        net = train_fold(X[tr], y[tr])
        probs[te] = predict(net, X[te])
        pr, rc, f1 = prf(y[te], probs[te])
        print(f"  held-out pass_{q:02d}: P={pr:.3f} R={rc:.3f} F1={f1:.3f} (npos={int(y[te].sum())})")

    m = ~np.isnan(probs)
    yv, pv, pidv = y[m], probs[m], pid[m]
    P5, R5, F5 = prf(yv, pv); acc = float(((pv >= 0.5) == yv).mean())
    lopo05 = {"acc": round(acc, 3), "P": round(P5, 3), "R": round(R5, 3), "F1": round(F5, 3)}
    print(f"\nLOPO @0.5: acc={acc:.3f} P={P5:.3f} R={R5:.3f} F1={F5:.3f}")
    regime = {}
    for lab, gs in (("neutral_0-5", set(range(6))), ("blue_6-11", set(range(6, 12)))):
        mm = np.isin(pidv, list(gs))
        p2, r2, f2 = prf(yv[mm], pv[mm])
        regime[lab] = {"P": round(p2, 3), "R": round(r2, 3), "F1": round(f2, 3)}
        print(f"  {lab:11s}: P={p2:.3f} R={r2:.3f} F1={f2:.3f}")

    # threshold sweep on pooled held-out probs
    print("\nthreshold sweep (pooled LOPO):")
    sweep = []
    for thr in np.round(np.arange(0.3, 0.91, 0.05), 2):
        p2, r2, f2 = prf(yv, pv, thr); sweep.append({"thr": float(thr), "P": round(p2, 3),
                                                     "R": round(r2, 3), "F1": round(f2, 3)})
        print(f"  thr={thr:.2f}  P={p2:.3f} R={r2:.3f} F1={f2:.3f}")
    best = max(sweep, key=lambda s: s["F1"])
    print(f"best F1 thr={best['thr']} -> P={best['P']} R={best['R']} F1={best['F1']}")

    # final model on all + heatmaps
    net = train_fold(X, y)
    torch.save(net.state_dict(), VIZ / "roi_cnn.pt")
    cfg = json.loads((OUT / "seam_poly.json").read_text())
    roi = np.array(cfg["roi"], np.int32); plate = np.array(cfg["plate"], np.int32)
    mask = np.zeros((720, 1280), np.uint8); cv2.fillPoly(mask, [roi], 1)
    tx0, ty0, tx1, ty1 = meta["tile_box"]; B = meta["BLK"]; C = meta["ctx_px"]; S = meta["STRIDE"]
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    end = json.loads((OUT / "p0_endframe_choices.json").read_text())
    thr = best["thr"]
    cells = [(xx, yy) for yy in range(ty0, ty1 - B + 1, S) for xx in range(tx0, tx1 - B + 1, S)
             if cv2.pointPolygonTest(plate, (float(xx + B // 2), float(yy + B // 2)), False) >= 0]
    for i in (0, 2, 8, 11):
        p = f"pass_{i:02d}"
        st = read_images(ROOT / "rosbags" / sess[p], "/cam_watch/color/image_raw")
        bgr = cv2.cvtColor(st.images[end[p]["frame"]], cv2.COLOR_RGB2BGR)
        batch = np.stack([cv2.resize(bs.crop_context(bgr, xx + B // 2, yy + B // 2, C),
                                     (meta["NET_IN"], meta["NET_IN"])) for (xx, yy) in cells])
        probv = predict(net, (batch.astype(np.float32) / 255).transpose(0, 3, 1, 2).copy())
        heat = bgr.copy()
        for (xx, yy), pb in zip(cells, probv):
            if pb >= thr:
                cv2.rectangle(heat, (xx, yy), (xx + B, yy + B), (0, int(255 * pb), int(255 * (1 - pb))), 1)
            if mask[yy:yy + B, xx:xx + B].mean() >= meta["THRESH"]:
                cv2.circle(heat, (xx + B // 2, yy + B // 2), 2, (255, 255, 255), -1)
        cv2.polylines(heat, [roi], True, (0, 0, 255), 2)
        cv2.polylines(heat, [plate], True, (255, 0, 0), 1)
        cv2.imwrite(str(VIZ / f"{p}_cnn_roi.png"), heat[ty0 - 15:ty1 + 15, tx0 - 15:tx1 + 15])
    res = {"meta": meta, "lopo_at_0.5": lopo05, "by_regime_at_0.5": regime,
           "threshold_sweep": sweep, "best_threshold": best}
    (OUT / "p7_cnn_results.json").write_text(json.dumps(res, indent=2))
    print("wrote", VIZ, "and", OUT / "p7_cnn_results.json")


if __name__ == "__main__":
    main()
