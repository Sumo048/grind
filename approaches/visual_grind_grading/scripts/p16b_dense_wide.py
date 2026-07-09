"""Decisive check: WIDE patches + DENSE clean sampling (early passes 0-5).

p16 showed wide (~ROI) patches lift the seam early ordering, but on 1 clean
frame/pass (n=6) — the same setting where the narrow-patch signal was a small-sample
artifact (collapsed under dense sampling, p14 vs p13). So here: gather ALL clean
frames of passes 0-5 (strict gate), extract wide seam bands vs plate bands, grade
frame-unit leave-one-pass-out. If the seam ordering HOLDS with many clean frames it
is real; if it collapses it was small-sample. Permutation p over the 6 passes.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
import torch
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


v2 = _imp("v2", "p0_confound_v2.py"); p11 = _imp("p11", "p11_grade_early.py")
p13 = _imp("p13", "p13_clean_grade.py")    # clean_metrics / PLATE gate

roi = np.array(json.loads((OUT / "seam_poly.json").read_text())["roi"], np.int32)
rx0, ry0, rw, rh = cv2.boundingRect(roi)
SEAM_CX, ROI_W = rx0 + rw // 2, rw
Y0, Y1, H, YS, PLATE_DX = ry0, ry0 + rh, 24, 14, 110
WIDTHS = [ROI_W, 60]


def bands(bgr, cx, W):
    x0 = max(0, cx - W // 2); x1 = min(bgr.shape[1], cx + W // 2)
    return [bgr[y:y + H, x0:x1] for y in range(Y0, Y1 - H + 1, YS)]


def is_clean(bgr):
    s, gl, d = p13.clean_metrics(bgr)
    return s < 0.003 and gl < 0.03 and d < 0.06


def lopo_frame(items):           # items: (pass, frameuid, featvec) -> frame-mean ridge LOPO
    fr, fp = defaultdict(list), {}
    for pi, uid, f in items:
        fr[uid].append(f); fp[uid] = pi
    uids = list(fr); X = np.array([np.mean(fr[u], 0) for u in uids]); P = np.array([fp[u] for u in uids])
    if len(np.unique(P)) < 3: return np.nan, X, P
    pr = np.full(len(uids), np.nan)
    for q in np.unique(P):
        tr, te = P != q, P == q
        m, s = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = (X[tr] - m) / s; Bt = (X[te] - m) / s
        w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (P[tr] - P[tr].mean()))
        pr[te] = Bt @ w + P[tr].mean()
    return spearmanr(pr, P).statistic, X, P


def perm_p(X, P):
    P = np.array(P)
    def stat(lbl):
        pr = np.full(len(P), np.nan)
        for q in np.unique(lbl):
            tr, te = lbl != q, lbl == q
            m, s = X[tr].mean(0), X[tr].std(0) + 1e-9
            A = (X[tr] - m) / s; Bt = (X[te] - m) / s
            w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (lbl[tr] - lbl[tr].mean()))
            pr[te] = Bt @ w + lbl[tr].mean()
        return spearmanr(pr, lbl).statistic
    uniq = np.unique(P); obs = stat(P)
    null = []
    for pm in permutations(range(len(uniq))):
        remap = {uniq[k]: pm[k] for k in range(len(uniq))}
        null.append(stat(np.array([remap[p] for p in P])))
    return round(float(obs), 3), round(float((np.array(null) >= obs).mean()), 3)


# gather clean frames for passes 0-5
summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
sess = {r["pass"]: r["session"] for r in summ}
clean = {}
for i in range(6):
    st = read_images(ROOT / "rosbags" / sess[f"pass_{i:02d}"], "/cam_watch/color/image_raw")
    idx = [j for j in range(len(st.log_t)) if is_clean(cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR))]
    clean[i] = [(j, cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)) for j in idx]
    print(f"pass_{i:02d}: {len(idx)} clean frames")

res = {}
for W in WIDTHS:
    seam_items, plate_items = [], []
    cnn_rows = {"seam": ([], [], []), "plate": ([], [], [])}
    for i in range(6):
        for j, bgr in clean[i]:
            uid = f"{i}_{j}"
            for region, cx in (("seam", SEAM_CX), ("plate", SEAM_CX + PLATE_DX)):
                bb = bands(bgr, cx, W)
                feats = [np.array(v2.patch_features(b))[v2.TEX_IDX] for b in bb]
                (seam_items if region == "seam" else plate_items).append((i, uid, np.mean(feats, 0)))
                for b in bb:
                    cnn_rows[region][0].append(i); cnn_rows[region][1].append(uid)
                    cnn_rows[region][2].append(cv2.resize(b, (64, 24)))
    sh, Xs, Ps = lopo_frame(seam_items); ph, _, _ = lopo_frame(plate_items)
    obs, pp = perm_p(Xs, Ps)

    def cnn(rows):
        P = np.array(rows[0]); U = np.array(rows[1])
        X = (np.stack(rows[2]).astype(np.float32) / 255).transpose(0, 3, 1, 2)
        fp = defaultdict(list)
        for q in np.unique(P):
            tr, te = P != q, P == q
            net = p11.Reg().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
            Xt = torch.from_numpy(X[tr]).to(DEV); yt = torch.from_numpy(P[tr].astype(np.float32)).to(DEV)
            for _ in range(18):
                perm = torch.randperm(len(yt), device=DEV); net.train()
                for k in range(0, len(yt), 256):
                    idx = perm[k:k + 256]; xb = p11.illum_norm(Xt[idx])
                    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                        loss = ((net(xb) - yt[idx]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                prq = net(p11.illum_norm(torch.from_numpy(X[te]).to(DEV))).float().cpu().numpy()
            for u, pp_ in zip(U[te], prq): fp[u].append(pp_)
        # frame-agg then pass-agg
        fpass = {r[1]: r[0] for r in zip(rows[0], rows[1])}
        framevals = {u: np.mean(fp[u]) for u in fp}
        byp = defaultdict(list)
        for u, val in framevals.items(): byp[fpass[u]].append(val)
        ks = sorted(byp)
        return round(float(spearmanr([np.mean(byp[k]) for k in ks], ks).statistic), 3)

    sc = cnn(cnn_rows["seam"]); pc = cnn(cnn_rows["plate"])
    res[W] = {"seam_hand_frame_early": round(float(sh), 3), "plate_hand_frame_early": round(float(ph), 3),
              "seam_hand_perm_p": pp, "seam_cnn_early": sc, "plate_cnn_early": pc,
              "n_clean_frames": int(len(set(u for _, u, _ in seam_items)))}
    print(f"\n=== WIDTH {W}px, DENSE clean early (n_frames={res[W]['n_clean_frames']}) ===")
    print(f"  seam  hand={sh:+.3f} (perm p={pp})   cnn={sc:+.3f}")
    print(f"  plate hand={ph:+.3f}                  cnn={pc:+.3f}")

(OUT / "p16b_dense_wide_results.json").write_text(json.dumps(res, indent=2))
print("\nwrote", OUT / "p16b_dense_wide_results.json")
