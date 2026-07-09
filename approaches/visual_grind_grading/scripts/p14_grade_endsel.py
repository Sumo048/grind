"""Grade using ONLY the 12 clean frames in outputs/frames_endsel/ (one per pass).

User correction: use only the clean representative end frames (no grinding-frame
contamination). One clean image per pass, all 12. Detector selects seam vs
plate-not-ROI blocks; grade within regime, seam vs plate, hand-features + a small
CNN. With 1 frame/pass the unit is the frame (12 points); also report patch-level.
Reads the saved jpgs directly (no mcap decode).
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
HERE = Path(__file__).parent
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
THR = 0.65
torch.manual_seed(0); np.random.seed(0)


def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


p7 = _imp("p7", "p7_cnn_train.py"); bs = _imp("p7bs", "p7_build_samples.py")
v2 = _imp("v2", "p0_confound_v2.py"); p11 = _imp("p11", "p11_grade_early.py")


def main():
    meta = json.loads(str(np.load(OUT / "p7_samples.npz", allow_pickle=True)["meta"]))
    B, C, NET = meta["BLK"], meta["ctx_px"], meta["NET_IN"]
    plate = np.array(json.loads((OUT / "seam_poly.json").read_text())["plate"], np.int32)
    bx0, by0, bw, bh = cv2.boundingRect(plate)
    cells = [(x, y) for y in range(by0, by0 + bh - B + 1, B) for x in range(bx0, bx0 + bw - B + 1, B)
             if cv2.pointPolygonTest(plate, (float(x + B / 2), float(y + B / 2)), False) >= 0]
    net = p7.TinyNet().to(DEV)
    net.load_state_dict(torch.load(OUT / "roi_cnn/roi_cnn.pt", map_location=DEV)); net.eval()

    # collect from the 12 clean frames only
    seam, plate_items = [], []         # (pass, patch32, handfeat)
    frame_mean = {"roi": {}, "plate": {}}
    viz = []
    for i in range(12):
        f = next(SEL.glob(f"pass_{i:02d}_f*.jpg"))
        bgr = cv2.imread(str(f))
        ctx = np.stack([cv2.resize(bs.crop_context(bgr, int(x + B / 2), int(y + B / 2), C),
                                   (NET, NET)) for (x, y) in cells])
        prob = p7.predict(net, (ctx.astype(np.float32) / 255).transpose(0, 3, 1, 2).copy())
        rf, pf = [], []
        heat = bgr.copy()
        for k, (x, y) in enumerate(cells):
            patch = cv2.resize(bgr[y:y + B, x:x + B], (NET, NET))
            hf = np.array(v2.patch_features(bgr[y:y + B, x:x + B]))
            if prob[k] >= THR:
                seam.append((i, patch, hf)); rf.append(hf)
                cv2.rectangle(heat, (x, y), (x + B, y + B), (0, 255, 0), 1)
            else:
                plate_items.append((i, patch, hf)); pf.append(hf)
        frame_mean["roi"][i] = np.mean(rf, 0); frame_mean["plate"][i] = np.mean(pf, 0)
        crop = cv2.resize(heat[by0 - 12:by0 + bh + 12, bx0 - 12:bx0 + bw + 12], (240, 150))
        cv2.putText(crop, f"p{i:02d}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        viz.append(crop)
    print(f"clean frames=12  seam patches={len(seam)}  plate patches={len(plate_items)}")
    h, w = viz[0].shape[:2]; grid = np.zeros((3 * h, 4 * w, 3), np.uint8)
    for k, t in enumerate(viz):
        r, c = divmod(k, 4); grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
    cv2.imwrite(str(OUT / "p14_endsel_selection.png"), grid)

    groups = {"all(0-11)": set(range(12)), "early(0-5)": set(range(6)), "late(6-11)": set(range(6, 12))}

    def hand_frame(region_mean, gset, idx):
        ps = sorted([i for i in gset]);
        if len([i for i in ps if i in region_mean]) < 3: return np.nan
        X = np.array([region_mean[i] for i in ps])[:, idx]; P = np.array(ps)
        pr = np.full(len(ps), np.nan)
        for qi, q in enumerate(P):
            tr = P != q; te = P == q
            m, s = X[tr].mean(0), X[tr].std(0) + 1e-9
            A = (X[tr] - m) / s; Bt = (X[te] - m) / s
            wgt = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ (P[tr] - P[tr].mean()))
            pr[te] = Bt @ wgt + P[tr].mean()
        return round(float(spearmanr(pr, P).statistic), 3)

    def hand_patch(items, gset, idx):
        sub = [(p, hf) for p, _, hf in items if p in gset]
        P = np.array([p for p, _ in sub]); X = np.array([hf for _, hf in sub])[:, idx]
        if len(np.unique(P)) < 3: return np.nan
        pr = np.full(len(P), np.nan)
        for q in np.unique(P):
            tr, te = P != q, P == q
            m, s = X[tr].mean(0), X[tr].std(0) + 1e-9
            A = (X[tr] - m) / s; Bt = (X[te] - m) / s
            wgt = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (P[tr] - P[tr].mean()))
            pr[te] = Bt @ wgt + P[tr].mean()
        return round(float(spearmanr(pr, P).statistic), 3)

    def cnn_patch(items, gset):
        sub = [it for it in items if it[0] in gset]
        if len(set(it[0] for it in sub)) < 3: return np.nan
        P = np.array([it[0] for it in sub])
        X = (np.stack([it[1] for it in sub]).astype(np.float32) / 255).transpose(0, 3, 1, 2)
        fp, fpass = defaultdict(list), {}
        for q in np.unique(P):
            tr, te = P != q, P == q
            net2 = p11.Reg().to(DEV); opt = torch.optim.Adam(net2.parameters(), 1e-3, weight_decay=1e-4)
            Xt = torch.from_numpy(X[tr]).to(DEV); yt = torch.from_numpy(P[tr].astype(np.float32)).to(DEV)
            for _ in range(20):
                perm = torch.randperm(len(yt), device=DEV); net2.train()
                for k in range(0, len(yt), 256):
                    idx = perm[k:k + 256]; xb = p11.illum_norm(Xt[idx])
                    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                        loss = ((net2(xb) - yt[idx]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            net2.eval()
            with torch.no_grad():
                prq = net2(p11.illum_norm(torch.from_numpy(X[te]).to(DEV))).float().cpu().numpy()
            for pp, pa in zip(prq, P[te]): fp[pa].append(pp)
            for pa in P[te]: fpass[pa] = pa
        ks = sorted(fp); return round(float(spearmanr([np.mean(fp[k]) for k in ks], ks).statistic), 3)

    # roi_minus_plate per-frame
    rmp = {i: frame_mean["roi"][i] - frame_mean["plate"][i] for i in range(12)}

    res = {"n_seam": len(seam), "n_plate": len(plate_items), "rho": {}}
    print(f"\n{'metric':22s} {'group':11s} {'set':8s} {'rho':>8s}")
    for gname, gset in groups.items():
        for sname, idx in (("color", v2.COLOR_IDX), ("texture", v2.TEX_IDX)):
            vals = {
                "seam_hand_frame": hand_frame(frame_mean["roi"], gset, idx),
                "plate_hand_frame": hand_frame(frame_mean["plate"], gset, idx),
                "roiMinusPlate_hand_frame": hand_frame(rmp, gset, idx),
                "seam_hand_patch": hand_patch(seam, gset, idx),
                "plate_hand_patch": hand_patch(plate_items, gset, idx),
            }
            for kk, vv in vals.items():
                res["rho"][f"{kk}/{gname}/{sname}"] = None if (isinstance(vv, float) and np.isnan(vv)) else vv
                print(f"{kk:22s} {gname:11s} {sname:8s} {str(vv):>8s}")
        print()
    print("CNN-regressor (patch, illum-norm) Spearman:")
    for gname, gset in groups.items():
        sc = cnn_patch(seam, gset); pc = cnn_patch(plate_items, gset)
        res["rho"][f"seam_cnn_patch/{gname}"] = None if np.isnan(sc) else sc
        res["rho"][f"plate_cnn_patch/{gname}"] = None if np.isnan(pc) else pc
        print(f"  {gname:11s}: seam={sc}  plate={pc}")
    (OUT / "p14_endsel_results.json").write_text(json.dumps(res, indent=2))
    print("\nwrote", OUT / "p14_endsel_results.json", "and p14_endsel_selection.png")


if __name__ == "__main__":
    main()
