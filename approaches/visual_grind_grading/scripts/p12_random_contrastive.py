"""Two requested experiments, both with a seam-vs-plate baseline:

(1) RANDOM-BLOCK split grading (vs leave-one-pass-out). Patch-level 80/20 random
    split -> every pass (its session) is in train AND test. This LEAKS session
    identity, so a high score measures per-pass separability / memorization, NOT
    grinding generalization. Reported with the inert-plate baseline for context.

(2) SUPERVISED CONTRASTIVE (group patches by pass) + anchor-distance inference.
    Encoder -> 64-d L2 embedding, SupCon loss (pass = class), illumination-
    normalized input (must use texture not brightness). Two evals:
      B1 (leaky, the proposed inference): random split, per-pass anchor = mean
         train embedding; query's soft distance to anchors -> expected pass.
      B2 (honest ordinal): leave-one-pass-out. Train on 11 passes, build 11
         anchors, embed the held-out pass, nearest/soft anchor -> does it land at
         the right RANK? Spearman over the 12 held-out. This is the real test of
         whether the embedding geometry is ordinal (grinding) vs session clusters.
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
THR, MAXF, CAP = 0.65, 40, 6000
torch.manual_seed(0); np.random.seed(0)


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


p7 = _imp("p7", "p7_cnn_train.py"); bs = _imp("p7bs", "p7_build_samples.py")
v2 = _imp("v2", "p0_confound_v2.py"); p1bm = _imp("p1bm", "p1_blocks_multiframe.py")
p11 = _imp("p11", "p11_grade_early.py")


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
    out = {"seam": [], "plate": []}
    for i in range(12):
        st = read_images(ROOT / "rosbags" / sess[f"pass_{i:02d}"], "/cam_watch/color/image_raw")
        uidx = [j for j in range(len(st.log_t))
                if p1bm.usable(p1bm.warp(cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR), p1bm.SEAM))]
        if len(uidx) > MAXF:
            uidx = [uidx[k] for k in np.linspace(0, len(uidx) - 1, MAXF).round().astype(int)]
        for j in uidx:
            bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
            ctx = np.stack([cv2.resize(bs.crop_context(bgr, int(x + B / 2), int(y + B / 2), C),
                                       (NET, NET)) for (x, y) in cells])
            prob = p7.predict(net, (ctx.astype(np.float32) / 255).transpose(0, 3, 1, 2).copy())
            for k, (x, y) in enumerate(cells):
                tag = "seam" if prob[k] >= THR else "plate"
                out[tag].append((i, cv2.resize(bgr[y:y + B, x:x + B], (NET, NET)),
                                 v2.patch_features(bgr[y:y + B, x:x + B])))
    for t in out:                                    # cap per region (random subsample)
        if len(out[t]) > CAP:
            sel = np.random.choice(len(out[t]), CAP, replace=False)
            out[t] = [out[t][k] for k in sel]
    return out


def arrs(items):
    P = np.array([it[0] for it in items])
    X = (np.stack([it[1] for it in items]).astype(np.float32) / 255).transpose(0, 3, 1, 2)
    H = np.array([it[2] for it in items])[:, v2.TEX_IDX]
    return P, X, H


# ---------- (1) random-block split grading ----------
def random_split_grade(P, X, H, group):
    m = np.isin(P, list(group))
    Pg, Xg, Hg = P[m], X[m], H[m]
    rng = np.random.RandomState(0); te = rng.rand(len(Pg)) < 0.2; tr = ~te
    # hand ridge
    mu, sd = Hg[tr].mean(0), Hg[tr].std(0) + 1e-9
    A = (Hg[tr] - mu) / sd; Bt = (Hg[te] - mu) / sd
    w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (Pg[tr] - Pg[tr].mean()))
    hand = spearmanr(Bt @ w + Pg[tr].mean(), Pg[te]).statistic
    # cnn regressor
    net = p11.Reg().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xtr = torch.from_numpy(Xg[tr]).to(DEV); ytr = torch.from_numpy(Pg[tr].astype(np.float32)).to(DEV)
    for _ in range(15):
        perm = torch.randperm(len(ytr), device=DEV); net.train()
        for k in range(0, len(ytr), 512):
            idx = perm[k:k + 512]; xb = p11.illum_norm(Xtr[idx])
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                loss = ((net(xb) - ytr[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        pr = net(p11.illum_norm(torch.from_numpy(Xg[te]).to(DEV))).float().cpu().numpy()
    cnn = spearmanr(pr, Pg[te]).statistic
    return round(float(hand), 3), round(float(cnn), 3)


# ---------- (2) supervised contrastive ----------
class Enc(nn.Module):
    def __init__(s, d=64):
        super().__init__()
        s.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        s.h = nn.Linear(64, d)

    def forward(s, x):
        return F.normalize(s.h(s.f(x).flatten(1)), dim=1)


def supcon(z, y, t=0.1):
    sim = z @ z.t() / t
    n = z.size(0); diag = torch.eye(n, device=z.device).bool()
    sim.masked_fill_(diag, -1e9)
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    same = (y[:, None] == y[None, :]) & ~diag
    cnt = same.sum(1).clamp(min=1)
    return -(logp * same).sum(1).div(cnt).mean()


def train_enc(X, P, epochs=12):
    net = Enc().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X).to(DEV); yt = torch.from_numpy(P).to(DEV)
    n = len(yt)
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEV); net.train()
        for k in range(0, n, 256):
            idx = perm[k:k + 256]
            if len(idx) < 8: continue
            xb = p11.illum_norm(Xt[idx])
            if torch.rand(1).item() < 0.5: xb = torch.flip(xb, [3])
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                z = net(xb); loss = supcon(z.float(), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return net


@torch.no_grad()
def embed(net, X):
    net.eval(); out = []
    Xt = torch.from_numpy(X)
    for k in range(0, len(X), 1024):
        out.append(net(p11.illum_norm(Xt[k:k + 1024].to(DEV))).float().cpu().numpy())
    return np.concatenate(out)


def soft_pass(z, anchors, anchor_pass, t=0.1):
    d = z @ anchors.T                         # cosine sim (z, anchors L2-normed)
    wts = np.exp(d / t); wts /= wts.sum(1, keepdims=True)
    return wts @ anchor_pass                  # expected pass (continuous ordinal)


def contrastive_eval(P, X):
    # B1 leaky random split
    rng = np.random.RandomState(0); te = rng.rand(len(P)) < 0.2; tr = ~te
    net = train_enc(X[tr], P[tr])
    Ztr, Zte = embed(net, X[tr]), embed(net, X[te])
    passes = np.unique(P[tr])
    anc = np.stack([Ztr[P[tr] == p].mean(0) for p in passes])
    anc /= np.linalg.norm(anc, axis=1, keepdims=True)
    predB1 = soft_pass(Zte, anc, passes.astype(float))
    b1 = spearmanr(predB1, P[te]).statistic
    # B2 honest LOPO ordinal
    fpred = {}
    for q in range(12):
        tr2 = P != q
        net2 = train_enc(X[tr2], P[tr2], epochs=10)
        Ztr2 = embed(net2, X[tr2]); Zq = embed(net2, X[q == P])
        ps = np.unique(P[tr2]); anc2 = np.stack([Ztr2[P[tr2] == p].mean(0) for p in ps])
        anc2 /= np.linalg.norm(anc2, axis=1, keepdims=True)
        fpred[q] = float(np.mean(soft_pass(Zq, anc2, ps.astype(float))))
    qs = sorted(fpred); b2 = spearmanr([fpred[q] for q in qs], qs).statistic
    return round(float(b1), 3), round(float(b2), 3), {int(q): round(fpred[q], 2) for q in qs}


def main():
    data = collect()
    Ps, Xs, Hs = arrs(data["seam"]); Pp, Xp, Hp = arrs(data["plate"])
    print(f"seam patches={len(Ps)}  plate patches={len(Pp)}\n")
    groups = {"all(0-11)": set(range(12)), "early(0-5)": set(range(6)), "late(6-11)": set(range(6, 12))}
    res = {"random_split": {}, "contrastive": {}}

    print("(1) RANDOM-BLOCK split grading [LEAKY: session in train+test] — Spearman on held-out patches")
    print(f"{'region':6s} {'group':11s} {'hand_rho':>9s} {'cnn_rho':>8s}")
    for region, (P, X, H) in (("seam", (Ps, Xs, Hs)), ("plate", (Pp, Xp, Hp))):
        for g, gs in groups.items():
            h, c = random_split_grade(P, X, H, gs)
            res["random_split"][f"{region}/{g}"] = {"hand": h, "cnn": c}
            print(f"{region:6s} {g:11s} {h:>+9.3f} {c:>+8.3f}")
    print()

    print("(2) SUPERVISED CONTRASTIVE + anchor-distance")
    for region, (P, X) in (("seam", (Ps, Xs)), ("plate", (Pp, Xp))):
        b1, b2, curve = contrastive_eval(P, X)
        res["contrastive"][region] = {"B1_leaky_randomsplit_rho": b1,
                                      "B2_honest_LOPO_ordinal_rho": b2, "B2_pred_per_pass": curve}
        print(f"  {region:6s}: B1 leaky random-split rho={b1:+.3f}   "
              f"B2 honest LOPO-ordinal rho={b2:+.3f}")
    (OUT / "p12_results.json").write_text(json.dumps(res, indent=2))
    print("\nwrote", OUT / "p12_results.json")


if __name__ == "__main__":
    main()
