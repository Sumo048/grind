"""CNN regressor with EVERY improvement stacked (user: "test with all changes").

Stack of everything that helped across p6-p18:
  - CNN regressor (p11.Reg, illum-normed input, AdaptiveAvgPool -> ordinal scalar)
  - WIDE bands ~ROI width (p16/p18), tiled along seam
  - DENSE clean frames (p13 strict whole-plate gate) for early 0-5
  - frames_endsel (clean, 1/pass) for late 6-11 + all-12 (no clean late frames exist)
  - honest LEAVE-ONE-PASS-OUT, frame-aggregated predictions
  - within-regime split (early 0-5 neutral, late 6-11 blue) + all-12
  - CONTROLS: inert plate-not-ROI region + per-frame light-cancel roi_minus_plate
  - 4 seeds (CNN regressor is seed-noisy at this n), report mean.

Decision rule: seam must beat the inert plate, and roi_minus_plate (lighting removed)
must stay positive, for a grinding signal. Else = session/lighting confound.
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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


v2 = _imp("v2", "p0_confound_v2.py")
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


def _perm_p(vals, ks):
    """permutation p for monotone-increasing Spearman; exact if <=7 passes else sampled."""
    from itertools import permutations
    ks = list(ks); obs = spearmanr(vals, ks).statistic
    if len(ks) <= 7:
        null = [spearmanr(vals, list(pm)).statistic for pm in permutations(ks)]
    else:
        null = [spearmanr(vals, list(np.random.permutation(ks))).statistic for _ in range(5000)]
    return round(float(obs), 3), round(float((np.array(null) >= obs).mean()), 3)


def cnn_lopo(P, U, X, seeds=(0, 1, 2, 3)):
    """frame-aggregated LOPO Spearman over passes; mean over seeds.
    Returns (rho_mean, rho_std, perpass_mean_pred, perm_p_on_mean)."""
    if len(np.unique(P)) < 3:
        return None
    Xt = torch.from_numpy(X).to(DEV)
    rhos = []
    perpass_acc = defaultdict(list)
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        fp = defaultdict(list)                          # frame uid -> [pred]
        for q in np.unique(P):
            tr, te = P != q, P == q
            net = p11.Reg().to(DEV)
            opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
            yt = torch.from_numpy(P[tr].astype(np.float32)).to(DEV)
            for _ in range(25):
                perm = torch.randperm(len(yt), device=DEV); net.train()
                for k in range(0, len(yt), 128):
                    idx = perm[k:k + 128]
                    if len(idx) < 2: continue
                    xb = p11.illum_norm(Xt[tr][idx])
                    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                        loss = ((net(xb) - yt[idx]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                pr = net(p11.illum_norm(Xt[te])).float().cpu().numpy()
            for u, v in zip(U[te], pr): fp[u].append(v)
        fpass = {u: p for p, u in zip(P, U)}
        fv = {u: np.mean(fp[u]) for u in fp}
        byp = defaultdict(list)
        for u, v in fv.items(): byp[fpass[u]].append(v)
        ks = sorted(byp)
        for k in ks: perpass_acc[k].append(np.mean(byp[k]))
        rhos.append(spearmanr([np.mean(byp[k]) for k in ks], ks).statistic)
    ks = sorted(perpass_acc)
    perpass = {int(k): round(float(np.mean(perpass_acc[k])), 3) for k in ks}
    obs, pp = _perm_p([perpass[k] for k in ks], ks)
    return round(float(np.mean(rhos)), 3), round(float(np.std(rhos)), 3), perpass, pp


def hand_lopo_rmp(seam_items, plate_items):
    """roi_minus_plate hand-texture ridge, frame-unit LOPO (per-frame light cancel)."""
    sf, pf, fp = defaultdict(list), defaultdict(list), {}
    for pi, u, f in seam_items: sf[u].append(f); fp[u] = pi
    for pi, u, f in plate_items: pf[u].append(f)
    uids = [u for u in sf if u in pf]
    X = np.array([np.mean(sf[u], 0) - np.mean(pf[u], 0) for u in uids])
    Pp = np.array([fp[u] for u in uids])
    if len(np.unique(Pp)) < 3: return None
    pr = np.full(len(uids), np.nan)
    for q in np.unique(Pp):
        tr, te = Pp != q, Pp == q
        m, s = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = (X[tr] - m) / s; Bt = (X[te] - m) / s
        w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (Pp[tr] - Pp[tr].mean()))
        pr[te] = Bt @ w + Pp[tr].mean()
    return round(float(spearmanr(pr, Pp).statistic), 3)


# ---------- gather: dense clean early (0-5) ----------
summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
sess = {r["pass"]: r["session"] for r in summ}
early = {"seam": ([], [], []), "plate": ([], [], [])}     # P, U, img
early_hand = {"seam": [], "plate": []}
for i in range(6):
    st = read_images(ROOT / "rosbags" / sess[f"pass_{i:02d}"], "/cam_watch/color/image_raw")
    n = 0
    for j in range(len(st.log_t)):
        bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
        if not is_clean(bgr): continue
        n += 1; uid = f"{i}_{j}"
        for region, cx in (("seam", SEAM_CX), ("plate", SEAM_CX + PLATE_DX)):
            for b in bands(bgr, cx):
                early[region][0].append(i); early[region][1].append(uid)
                early[region][2].append(cv2.resize(b, (NETIN[1], NETIN[0])))
                early_hand[region].append((i, uid, np.array(v2.patch_features(b))[v2.TEX_IDX]))
    print(f"pass_{i:02d}: {n} clean frames")

# ---------- gather: endsel (clean, 1/pass) all 12 ----------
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


res = {}
print("\n==================== CNN REGRESSOR + ALL IMPROVEMENTS ====================")

def show(tag, s_cnn, p_cnn, extra=""):
    sr, ss, spp, spv = s_cnn; pr, ps, ppp, ppv = p_cnn
    print(f"\n[{tag}]")
    print(f"    seam  CNN rho = {sr:+.3f} ±{ss:.3f}   perm_p={spv}   ladder={spp}")
    print(f"    plate CNN rho = {pr:+.3f} ±{ps:.3f}   perm_p={ppv}   (control){extra}")

# A) early 0-5 dense clean
sP, sU, sX = arr(early, "seam"); pP, pU, pX = arr(early, "plate")
s_cnn = cnn_lopo(sP, sU, sX); p_cnn = cnn_lopo(pP, pU, pX)
rmp = hand_lopo_rmp(early_hand["seam"], early_hand["plate"])
res["early_0_5_dense_clean"] = {"seam_cnn": s_cnn, "plate_cnn": p_cnn, "roi_minus_plate_hand": rmp,
                                "n_seam_patches": int(len(sP))}
show(f"A) EARLY 0-5 dense clean (n_patch={len(sP)})", s_cnn, p_cnn,
     f"\n    roi_minus_plate hand rho = {rmp:+.3f}   (per-frame light cancel)")
print(f"    NOTE n=6 passes: Spearman needs |rho|>=0.829 for p<0.05 (one-tail).")

# B) all 12 endsel + within-regime late
for tag, keep in (("all_12", None), ("late_6_11", set(range(6, 12)))):
    sP, sU, sX = arr(endsel, "seam", keep); pP, pU, pX = arr(endsel, "plate", keep)
    s_cnn = cnn_lopo(sP, sU, sX); p_cnn = cnn_lopo(pP, pU, pX)
    res[f"{tag}_endsel"] = {"seam_cnn": s_cnn, "plate_cnn": p_cnn, "n_seam_patches": int(len(sP))}
    show(f"{tag} endsel (n_patch={len(sP)})", s_cnn, p_cnn)

(OUT / "p19_cnn_kitchensink_results.json").write_text(json.dumps(res, indent=2))
print("\nwrote", OUT / "p19_cnn_kitchensink_results.json")
