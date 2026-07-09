"""Clean ROI + plate patches cropped from the 12 grinder-CLEARED end frames.

The end frames in frames_endsel/ are the cleanest views (grinder lifted/clear of
the plate) of each pass. Rectify the plate quad to an axis-aligned rectangle, tile
that rectified plate into PATCHxPATCH cells, and label each cell ROI (seam) vs
plate-not-ROI by the transformed ROI polygon. No robot/grinder distractor: the
plate region in these frames is clear. Saves the patch set + verification collages.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"

# rectified plate canvas + patch grid
W, H = 360, 200
PATCH = 20                       # cell size in rectified px
ROI_MARGIN = 0.50                # cell is ROI if >=this fraction of its area in ROI poly

cfg = json.loads((OUT / "seam_poly.json").read_text())
roi = np.array(cfg["roi"], np.float32)            # TL,TR,BR,BL
plate = np.array(cfg["plate"], np.float32)
DST = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
M = cv2.getPerspectiveTransform(plate, DST)
roi_rect = cv2.perspectiveTransform(roi.reshape(1, -1, 2), M).reshape(-1, 2)


def roi_frac(cx, cy):
    """fraction of the PATCH cell centered at (cx,cy) inside the rectified ROI poly."""
    sub = 5
    hit = 0
    for j in range(sub):
        for i in range(sub):
            px = cx - PATCH / 2 + (i + 0.5) * PATCH / sub
            py = cy - PATCH / 2 + (j + 0.5) * PATCH / sub
            if cv2.pointPolygonTest(roi_rect, (float(px), float(py)), False) >= 0:
                hit += 1
    return hit / (sub * sub)


def main():
    cells = []
    for yy in range(0, H - PATCH + 1, PATCH):
        for xx in range(0, W - PATCH + 1, PATCH):
            cx, cy = xx + PATCH / 2, yy + PATCH / 2
            f = roi_frac(cx, cy)
            cells.append((xx, yy, 1 if f >= ROI_MARGIN else 0))
    n_roi = sum(c[2] for c in cells)
    print(f"grid {W}x{H} patch {PATCH}: {len(cells)} cells, {n_roi} ROI, {len(cells)-n_roi} plate")

    patches, labels, pid = [], [], []
    overlays, roi_strips = [], []
    for i in range(12):
        f = next(SEL.glob(f"pass_{i:02d}_f*.jpg"))
        img = cv2.imread(str(f))
        rect = cv2.warpPerspective(img, M, (W, H))
        ov = rect.copy()
        roi_tiles = []
        for (xx, yy, lab) in cells:
            patch = rect[yy:yy + PATCH, xx:xx + PATCH].copy()
            patches.append(patch); labels.append(lab); pid.append(i)
            col = (0, 220, 0) if lab else (0, 0, 220)
            cv2.rectangle(ov, (xx, yy), (xx + PATCH, yy + PATCH), col, 1)
            if lab:
                roi_tiles.append(patch)
        cv2.putText(ov, f"p{i:02d}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(ov, f"p{i:02d}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        overlays.append(ov)
        # vertical strip of this pass's ROI patches (upscaled)
        ups = [cv2.resize(t, (44, 44), interpolation=cv2.INTER_NEAREST) for t in roi_tiles]
        strip = np.vstack(ups) if ups else np.zeros((44, 44, 3), np.uint8)
        roi_strips.append((i, strip))

    patches = np.array(patches, np.uint8)
    labels = np.array(labels, np.int8)
    pid = np.array(pid, np.int16)
    np.savez_compressed(OUT / "p14_endframe_patches.npz",
                        patches=patches, y=labels, pid=pid,
                        meta=json.dumps({"W": W, "H": H, "PATCH": PATCH,
                                         "ROI_MARGIN": ROI_MARGIN, "roi_rect": roi_rect.tolist()}))
    print(f"saved {len(patches)} patches "
          f"({int((labels==1).sum())} ROI / {int((labels==0).sum())} plate) "
          f"-> p14_endframe_patches.npz")

    # sheet 1: rectified plates with grid overlay, 4x3
    gap = 6
    rows = []
    for r in range(3):
        row = [overlays[r * 4 + c] for c in range(4)]
        row = np.hstack([np.pad(t, ((0, 0), (0, gap), (0, 0)), constant_values=40) for t in row])
        rows.append(row)
    sheet = np.vstack([np.pad(r, ((0, gap), (0, 0), (0, 0)), constant_values=40) for r in rows])
    cv2.imwrite(str(OUT / "p14_plate_grid_sheet.png"), sheet)
    print("wrote", OUT / "p14_plate_grid_sheet.png", sheet.shape)

    # sheet 2: ROI patch strips side by side, one column per pass
    maxh = max(s.shape[0] for _, s in roi_strips)
    cols = []
    for i, s in roi_strips:
        s = np.pad(s, ((0, maxh - s.shape[0]), (0, 0), (0, 0)), constant_values=30)
        lab = np.full((26, s.shape[1], 3), 25, np.uint8)
        cv2.putText(lab, f"{i:02d}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cols.append(np.vstack([lab, s]))
    gapc = np.full((cols[0].shape[0], 6, 3), 60, np.uint8)
    strip_sheet = cols[0]
    for c in cols[1:]:
        strip_sheet = np.hstack([strip_sheet, gapc, c])
    cv2.imwrite(str(OUT / "p14_roi_patches_sheet.png"), strip_sheet)
    print("wrote", OUT / "p14_roi_patches_sheet.png", strip_sheet.shape)


if __name__ == "__main__":
    main()
