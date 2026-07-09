"""Phase 0 core: separability + confound gate.

Question (brief): is pass index readable from image patches, and is that signal
surface state or session/process nuisance? Test: tile a STRIP ROI (the plate) and
several pure-BACKGROUND ROIs (perforated table, physically identical across all
sessions). Compute simple features per patch. Predict pass index leave-one-pass-out
(LOPO). If background predicts pass as well as the strip, the signal is session
nuisance (white balance / exposure / camera / sparks), NOT grinding.

Uses the per-pass representative frame chosen by p0_select_frames.py.
Pure numpy/scipy (no sklearn). Writes report assets under outputs/.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_selected"

# ROIs in full-res (1280x720) x0,y0,x1,y1.
ROIS = {
    "strip_plate":   (430, 345, 660, 480),   # the grind strip (plate surface)
    "bg_table_bot":  (360, 640, 760, 715),   # pure perforated table, foreground
    "bg_table_left": (40, 450, 260, 610),    # pure table, left
    "bg_table_right": (770, 450, 980, 610),  # pure table, right
}
PATCH, STRIDE = 32, 24


def patch_features(p: np.ndarray) -> list[float]:
    """p: HxWx3 BGR uint8 patch -> feature vector."""
    b, g, r = [p[..., i].astype(np.float32) for i in range(3)]
    gray = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    feats = [b.mean(), g.mean(), r.mean(), b.std(), g.std(), r.std()]
    feats.append(float(cv2.Laplacian(gray, cv2.CV_32F).var()))           # sharpness
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    feats.append(float(np.hypot(gx, gy).mean()))                         # grad energy
    # GLCM (16 levels, offset (0,1)) contrast + homogeneity
    q = (gray.astype(np.int32) * 16 // 256).clip(0, 15)
    a, bb = q[:, :-1].ravel(), q[:, 1:].ravel()
    glcm = np.zeros((16, 16), np.float64)
    np.add.at(glcm, (a, bb), 1.0)
    glcm /= glcm.sum() + 1e-9
    ii, jj = np.indices((16, 16))
    feats.append(float((glcm * (ii - jj) ** 2).sum()))                  # contrast
    feats.append(float((glcm / (1.0 + (ii - jj) ** 2)).sum()))          # homogeneity
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    hist /= hist.sum() + 1e-9
    feats.append(float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum()))  # entropy
    return feats


def tile_roi(img: np.ndarray, roi) -> list[np.ndarray]:
    x0, y0, x1, y1 = roi
    sub = img[y0:y1, x0:x1]
    out = []
    for yy in range(0, sub.shape[0] - PATCH + 1, STRIDE):
        for xx in range(0, sub.shape[1] - PATCH + 1, STRIDE):
            out.append(sub[yy:yy + PATCH, xx:xx + PATCH])
    return out


def ridge_lopo(X: np.ndarray, y: np.ndarray, passes: np.ndarray, lam=10.0):
    """Leave-one-pass-out ridge; return patch-level Spearman + per-pass-median Spearman."""
    uniq = np.unique(passes)
    preds = np.full(len(y), np.nan)
    for p in uniq:
        tr, te = passes != p, passes == p
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
        w = np.linalg.solve(A, Xtr.T @ (y[tr] - y[tr].mean()))
        preds[te] = Xte @ w + y[tr].mean()
    rho_patch = spearmanr(preds, y).statistic
    med = np.array([np.median(preds[passes == p]) for p in uniq])
    rho_pass = spearmanr(med, uniq).statistic
    return rho_patch, rho_pass, preds


def main() -> None:
    choices = json.loads((OUT / "p0_selected_frames.json").read_text())["choices"]
    # draw ROI overlay for verification
    ov = cv2.imread(str(SEL / "pass_08_full.jpg"))
    for name, (x0, y0, x1, y1) in ROIS.items():
        col = (0, 0, 255) if name.startswith("strip") else (0, 255, 0)
        cv2.rectangle(ov, (x0, y0), (x1, y1), col, 2)
        cv2.putText(ov, name, (x0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    cv2.imwrite(str(OUT / "p0_roi_overlay.png"), ov)

    # build feature table
    rows = []
    for ch in choices:
        p = int(ch["pass"].split("_")[1])
        img = cv2.imread(str(SEL / f"{ch['pass']}_full.jpg"))
        for name, roi in ROIS.items():
            for patch in tile_roi(img, roi):
                rows.append((name, p, patch_features(patch)))

    results = {}
    for name in ROIS:
        sel = [(p, f) for n, p, f in rows if n == name]
        passes = np.array([p for p, _ in sel])
        X = np.array([f for _, f in sel], float)
        y = passes.astype(float)
        rho_patch, rho_pass, _ = ridge_lopo(X, y, passes)
        # simple per-pass mean-feature Spearman (which raw feature tracks pass best)
        per_feat = []
        for k in range(X.shape[1]):
            means = np.array([X[passes == p, k].mean() for p in np.unique(passes)])
            per_feat.append(abs(spearmanr(means, np.unique(passes)).statistic))
        results[name] = {
            "n_patches": int(len(passes)),
            "lopo_rho_patch": round(float(rho_patch), 3),
            "lopo_rho_passmedian": round(float(rho_pass), 3),
            "best_single_feat_rho": round(float(np.nanmax(per_feat)), 3),
        }
        print(f"{name:16s} n={len(passes):4d} LOPO rho_patch={rho_patch:+.3f} "
              f"rho_passmed={rho_pass:+.3f} best_feat_rho={np.nanmax(per_feat):.3f}")

    feat_names = ["meanB", "meanG", "meanR", "stdB", "stdG", "stdR",
                  "laplvar", "gradE", "glcm_contrast", "glcm_homog", "entropy"]
    (OUT / "p0_confound_results.json").write_text(json.dumps(
        {"rois": ROIS, "patch": PATCH, "stride": STRIDE,
         "feat_names": feat_names, "results": results}, indent=2))
    print("\nwrote", OUT / "p0_confound_results.json")
    print("ROI overlay ->", OUT / "p0_roi_overlay.png")


if __name__ == "__main__":
    main()
