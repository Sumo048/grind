"""Phase 0 confound gate, REDONE on the corrected end-frame selection (all 12 passes).

Now the surface is observable for every pass (grinder-clearing end frame). The
remaining confound: passes 6-11 are blue-lit (grinder LED), passes 0-5 neutral.
So we test separability with THREE feature sets and compare strip vs bare-table
background for each:
  - color   : per-channel means only          (illumination-sensitive)
  - texture : std/sharpness/gradient/GLCM/entropy + LOCAL-normalized (illum-robust)
  - full    : both
A real surface signal must show the STRIP separating passes MORE than the bare
TABLE *under texture features* (which blue light cannot fake). If strip ~= table
even on texture, it is confounded.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"

ROIS = {
    "strip_plate":    (450, 395, 650, 478),   # plate surface + seam band, below resting disc
    "bg_table_bot":   (360, 640, 760, 715),
    "bg_table_left":  (40, 450, 260, 610),
    "bg_table_right": (770, 450, 980, 610),
}
PATCH, STRIDE = 28, 20

COLOR_IDX = [0, 1, 2]          # meanB,G,R
TEX_IDX = list(range(3, 11))   # everything else


def patch_features(p):
    b, g, r = [p[..., i].astype(np.float32) for i in range(3)]
    gray = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gn = (gray - gray.mean()) / (gray.std() + 1e-6)          # local-normalized (illum-robust)
    feats = [b.mean(), g.mean(), r.mean()]                    # 0-2 color
    feats += [float(gn.std())]                               # 3 (≡1, kept for shape)
    feats.append(float(cv2.Laplacian(gn, cv2.CV_32F).var())) # 4 sharpness (on normalized)
    gx = cv2.Sobel(gn, cv2.CV_32F, 1, 0); gy = cv2.Sobel(gn, cv2.CV_32F, 0, 1)
    feats.append(float(np.hypot(gx, gy).mean()))             # 5 grad energy
    q = ((gray * 16 / 256).astype(np.int32)).clip(0, 15)
    a, bb = q[:, :-1].ravel(), q[:, 1:].ravel()
    glcm = np.zeros((16, 16)); np.add.at(glcm, (a, bb), 1.0); glcm /= glcm.sum() + 1e-9
    ii, jj = np.indices((16, 16))
    feats.append(float((glcm * (ii - jj) ** 2).sum()))       # 6 contrast
    feats.append(float((glcm / (1.0 + (ii - jj) ** 2)).sum()))  # 7 homogeneity
    feats.append(float((glcm ** 2).sum()))                   # 8 energy
    h = np.bincount(gray.astype(np.uint8).ravel(), minlength=256).astype(float); h /= h.sum() + 1e-9
    feats.append(float(-(h[h > 0] * np.log2(h[h > 0])).sum()))   # 9 entropy
    feats.append(float(gray.std()))                          # 10 raw contrast
    return feats


def tile(img, roi):
    x0, y0, x1, y1 = roi; sub = img[y0:y1, x0:x1]; out = []
    for yy in range(0, sub.shape[0] - PATCH + 1, STRIDE):
        for xx in range(0, sub.shape[1] - PATCH + 1, STRIDE):
            out.append(sub[yy:yy + PATCH, xx:xx + PATCH])
    return out


def ridge_lopo(X, y, passes, idx, lam=10.0):
    X = X[:, idx]
    uniq = np.unique(passes); preds = np.full(len(y), np.nan)
    for p in uniq:
        tr, te = passes != p, passes == p
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
        w = np.linalg.solve(A, Xtr.T @ (y[tr] - y[tr].mean()))
        preds[te] = Xte @ w + y[tr].mean()
    med = np.array([np.median(preds[passes == p]) for p in uniq])
    return spearmanr(preds, y).statistic, spearmanr(med, uniq).statistic


def main():
    choices = json.loads((OUT / "p0_endframe_choices.json").read_text())
    files = {p: next(SEL.glob(f"{p}_f*.jpg")) for p in choices}
    # ROI overlay on a clean late frame for verification
    ov = cv2.imread(str(files["pass_11"]))
    for name, (x0, y0, x1, y1) in ROIS.items():
        col = (0, 0, 255) if name.startswith("strip") else (0, 255, 0)
        cv2.rectangle(ov, (x0, y0), (x1, y1), col, 2)
        cv2.putText(ov, name, (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    cv2.imwrite(str(OUT / "p0_roi_overlay_v2.png"), ov)

    rows = []
    for p in choices:
        img = cv2.imread(str(files[p]))
        pi = int(p.split("_")[1])
        for name, roi in ROIS.items():
            for patch in tile(img, roi):
                rows.append((name, pi, patch_features(patch)))

    sets = {"color": COLOR_IDX, "texture": TEX_IDX, "full": COLOR_IDX + TEX_IDX}
    results = {}
    print(f"{'ROI':16s} {'set':8s} {'rho_patch':>10s} {'rho_passmed':>12s}")
    for name in ROIS:
        sub = [(pi, f) for n, pi, f in rows if n == name]
        passes = np.array([pi for pi, _ in sub]); X = np.array([f for _, f in sub], float)
        y = passes.astype(float); results[name] = {"n": int(len(passes))}
        for sname, idx in sets.items():
            rp, rpm = ridge_lopo(X, y, passes, idx)
            results[name][sname] = {"rho_patch": round(float(rp), 3),
                                    "rho_passmedian": round(float(rpm), 3)}
            print(f"{name:16s} {sname:8s} {rp:>+10.3f} {rpm:>+12.3f}")
    (OUT / "p0_confound_v2_results.json").write_text(json.dumps(
        {"rois": ROIS, "results": results}, indent=2))
    print("\nwrote", OUT / "p0_confound_v2_results.json")


if __name__ == "__main__":
    main()
