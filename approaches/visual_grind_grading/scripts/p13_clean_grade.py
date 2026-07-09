"""Grade using ONLY frames where the robot is not a distractor on the plate.

Hypothesis (user): frames with the grinder body / sparks / blue glow over the plate
inject nuisance that masks a real grinding signal. Test: a STRICT whole-plate
cleanliness gate (no sparks, no blue glow, no dark grinder body over the plate
polygon); keep only clean frames; then grade detector-selected seam vs plate-not-ROI
(hand ridge + CNN regressor, leave-one-pass-out, within regime).

First reports clean-frame counts per pass (this itself is the key feasibility fact:
late passes 6-11 may have ~0 robot-free frames). Saves a clean-frame contact sheet.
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
DEV = "cuda" if torch.cuda.is_available() else "cpu"
THR = 0.65


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


p7 = _imp("p7", "p7_cnn_train.py"); bs = _imp("p7bs", "p7_build_samples.py")
v2 = _imp("v2", "p0_confound_v2.py"); p11 = _imp("p11", "p11_grade_early.py")

PLATE = np.array(json.loads((OUT / "seam_poly.json").read_text())["plate"], np.int32)
PMASK = np.zeros((720, 1280), np.uint8); cv2.fillPoly(PMASK, [PLATE], 1)
PM = PMASK.astype(bool)


def clean_metrics(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    b = bgr[..., 0].astype(int); r = bgr[..., 2].astype(int)
    pm = PM
    spark = float((g[pm] > 245).mean())
    glow = float((((b - r) > 35) & (g > 110))[pm].mean())
    dark = float((g[pm] < 45).mean())
    return spark, glow, dark


def is_clean(bgr):
    s, gl, d = clean_metrics(bgr)
    return s < 0.003 and gl < 0.03 and d < 0.06


def main():
    meta = json.loads(str(np.load(OUT / "p7_samples.npz", allow_pickle=True)["meta"]))
    B, C, NET = meta["BLK"], meta["ctx_px"], meta["NET_IN"]
    bx0, by0, bw, bh = cv2.boundingRect(PLATE)
    cells = [(x, y) for y in range(by0, by0 + bh - B + 1, B) for x in range(bx0, bx0 + bw - B + 1, B)
             if cv2.pointPolygonTest(PLATE, (float(x + B / 2), float(y + B / 2)), False) >= 0]
    net = p7.TinyNet().to(DEV)
    net.load_state_dict(torch.load(OUT / "roi_cnn/roi_cnn.pt", map_location=DEV)); net.eval()
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}

    counts = {}; data = {"seam": [], "plate": []}; sheet = []
    for i in range(12):
        st = read_images(ROOT / "rosbags" / sess[f"pass_{i:02d}"], "/cam_watch/color/image_raw")
        clean_idx, best = [], None
        for j in range(len(st.log_t)):
            bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
            s, gl, d = clean_metrics(bgr)
            if s < 0.003 and gl < 0.03 and d < 0.06:
                clean_idx.append(j)
            score = -(s + gl + d)
            if best is None or score > best[0]:
                best = (score, j, bgr, (s, gl, d))
        counts[i] = len(clean_idx)
        # sheet tile: cleanest frame, plate crop
        _, j, bgr, (s, gl, d) = best
        crop = bgr[by0 - 10:by0 + bh + 10, bx0 - 10:bx0 + bw + 10].copy()
        crop = cv2.resize(crop, (260, int(crop.shape[0] * 260 / crop.shape[1])))
        ok = "CLEAN" if (s < 0.003 and gl < 0.03 and d < 0.06) else "none"
        cv2.putText(crop, f"p{i:02d} {ok} n={len(clean_idx)}", (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(crop, f"p{i:02d} {ok} n={len(clean_idx)}", (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        sheet.append(crop)
        # collect clean-frame patches for grading
        for j in clean_idx:
            bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
            ctx = np.stack([cv2.resize(bs.crop_context(bgr, int(x + B / 2), int(y + B / 2), C),
                                       (NET, NET)) for (x, y) in cells])
            prob = p7.predict(net, (ctx.astype(np.float32) / 255).transpose(0, 3, 1, 2).copy())
            for k, (x, y) in enumerate(cells):
                tag = "seam" if prob[k] >= THR else "plate"
                data[tag].append((i, f"{i}_{j}", cv2.resize(bgr[y:y + B, x:x + B], (NET, NET)),
                                  v2.patch_features(bgr[y:y + B, x:x + B])))
    print("clean frames per pass:", {f"p{i:02d}": counts[i] for i in range(12)})
    print("seam clean patches:", len(data["seam"]), " plate clean patches:", len(data["plate"]))

    h = max(t.shape[0] for t in sheet); w = sheet[0].shape[1]
    sheet = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in sheet]
    grid = np.zeros((3 * h, 4 * w, 3), np.uint8)
    for k, t in enumerate(sheet):
        rr, cc = divmod(k, 4); grid[rr * h:rr * h + t.shape[0], cc * w:cc * w + w] = t
    cv2.imwrite(str(OUT / "p13_clean_frames_sheet.png"), grid)

    # grade clean-only: hand ridge + CNN regressor, seam vs plate, within regime
    def hand(items, gset):
        fr, fp = defaultdict(list), {}
        for pi, uid, _, hf in items:
            if pi in gset:
                fr[uid].append(np.array(hf)[v2.TEX_IDX]); fp[uid] = pi
        uids = [u for u in fr];
        if len(set(fp[u] for u in uids)) < 3: return np.nan
        X = np.array([np.mean(fr[u], 0) for u in uids]); P = np.array([fp[u] for u in uids])
        pr = np.full(len(uids), np.nan)
        for q in np.unique(P):
            tr, te = P != q, P == q
            m, s = X[tr].mean(0), X[tr].std(0) + 1e-9
            A = (X[tr] - m) / s; Bt = (X[te] - m) / s
            w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (P[tr] - P[tr].mean()))
            pr[te] = Bt @ w + P[tr].mean()
        return round(float(spearmanr(pr, P).statistic), 3)

    def cnn(items, gset):
        sub = [it for it in items if it[0] in gset]
        if len(set(it[0] for it in sub)) < 3: return np.nan
        P = np.array([it[0] for it in sub])
        X = (np.stack([it[2] for it in sub]).astype(np.float32) / 255).transpose(0, 3, 1, 2)
        U = np.array([it[1] for it in sub])
        fp, fpass = defaultdict(list), {}
        for q in np.unique(P):
            tr, te = P != q, P == q
            net2 = p11.Reg().to(DEV); opt = torch.optim.Adam(net2.parameters(), 1e-3, weight_decay=1e-4)
            Xt = torch.from_numpy(X[tr]).to(DEV); yt = torch.from_numpy(P[tr].astype(np.float32)).to(DEV)
            for _ in range(18):
                perm = torch.randperm(len(yt), device=DEV); net2.train()
                for k in range(0, len(yt), 512):
                    idx = perm[k:k + 512]; xb = p11.illum_norm(Xt[idx])
                    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                        loss = ((net2(xb) - yt[idx]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            net2.eval()
            with torch.no_grad():
                prq = net2(p11.illum_norm(torch.from_numpy(X[te]).to(DEV))).float().cpu().numpy()
            for u, pp in zip(U[te], prq): fp[u].append(pp)
            for u in U[te]: fpass[u] = q
        uids = list(fp); pred = [np.mean(fp[u]) for u in uids]; tru = [fpass[u] for u in uids]
        return round(float(spearmanr(pred, tru).statistic), 3)

    groups = {"all": set(range(12)), "early(0-5)": set(range(6)), "late(6-11)": set(range(6, 12))}
    res = {"clean_counts": counts, "grade": {}}
    print(f"\n{'region':6s} {'group':11s} {'hand':>7s} {'cnn':>7s}")
    for region in ("seam", "plate"):
        for g, gs in groups.items():
            h_ = hand(data[region], gs); c_ = cnn(data[region], gs)
            res["grade"][f"{region}/{g}"] = {"hand": None if np.isnan(h_) else h_,
                                             "cnn": None if np.isnan(c_) else c_}
            print(f"{region:6s} {g:11s} {str(h_):>7s} {str(c_):>7s}")
    (OUT / "p13_clean_results.json").write_text(json.dumps(res, indent=2))
    print("\nwrote", OUT / "p13_clean_results.json", "and p13_clean_frames_sheet.png")


if __name__ == "__main__":
    main()
