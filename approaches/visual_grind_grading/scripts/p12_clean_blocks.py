"""Robot-distractor-free ROI blocks for grading.

For grading the ROI between passes we must NOT let the grinder/robot leak into the
patches. Take the ROI/seam blocks (positives in p7_samples) and drop any whose
24px context patch shows the robot: white-hot SPARKS, intense blue GLOW-CORE
(LED), or a large DARK region (grinder body / clamp). Report clean counts/pass and
collage the survivors so they can be eyeballed. Saves a clean grading set.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "outputs"

# Robot signatures on the 32x32 context patch. Blue AMBIENT light is NOT the robot
# (it's lighting) -> glow-CORE test uses a high brightness so ambient passes; the
# gray grinder DISC over the seam is SMOOTH (real seam has groove texture).
SPARK_FR, TEAL_FR, CORE_FR, SMOOTH_LAP, DARK_FR = 0.006, 0.05, 0.03, 9.0, 0.40


def robot_in(patch_bgr):
    b = patch_bgr[..., 0].astype(int); r = patch_bgr[..., 2].astype(int)
    gray = (0.114 * patch_bgr[..., 0] + 0.587 * patch_bgr[..., 1] + 0.299 * patch_bgr[..., 2])
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    H, S = hsv[..., 0].astype(int), hsv[..., 1].astype(int)
    spark = (gray > 245).mean()
    teal = ((H > 80) & (H < 105) & (S > 50)).mean()               # green/teal grinder body
    core = ((b - r > 80) & (gray > 205)).mean()                   # intense LED core (not ambient)
    dark = (gray < 60).mean()                                     # mostly-dark = disc/clamp occluder
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F).var()  # disc face is smooth
    bad = (spark > SPARK_FR) or (teal > TEAL_FR) or (core > CORE_FR) or (lap < SMOOTH_LAP) \
        or (dark > DARK_FR)
    return bad, (spark, teal, core, dark, lap)


def main():
    d = np.load(OUT / "p7_samples.npz", allow_pickle=True)
    patches, y, pid = d["patches"], d["y"], d["pid"]
    pos = np.where(y == 1)[0]
    clean_flag = np.zeros(len(patches), bool)
    for s in pos:
        bad, _ = robot_in(patches[s])
        clean_flag[s] = not bad

    print(f"{'pass':6s} {'ROI blks':>8s} {'clean':>6s} {'dropped':>7s}")
    keep_idx = []
    for i in range(12):
        tot = int(((pid == i) & (y == 1)).sum())
        cln = int(((pid == i) & (y == 1) & clean_flag).sum())
        keep_idx += list(np.where((pid == i) & (y == 1) & clean_flag)[0])
        print(f"p{i:02d}    {tot:>8d} {cln:>6d} {tot-cln:>7d}")
    keep_idx = np.array(keep_idx)
    np.savez_compressed(OUT / "p12_clean_roi.npz",
                        patches=patches[keep_idx], pid=pid[keep_idx])
    print(f"\nkept {len(keep_idx)}/{len(pos)} ROI blocks "
          f"({100*len(keep_idx)/len(pos):.0f}%) -> p12_clean_roi.npz")

    # collage: rows = passes, K clean ROI blocks each
    K, UP, B = 10, 46, 3
    rng = np.random.default_rng(0)
    CELL = UP + 2 * B
    gap = np.full((CELL, 5, 3), 35, np.uint8)
    rows = []
    for i in range(12):
        idx = np.where((pid == i) & (y == 1) & clean_flag)[0]
        sel = rng.choice(idx, size=min(K, len(idx)), replace=False) if len(idx) else []
        tiles = []
        for s in sel:
            t = cv2.resize(patches[s], (UP, UP), interpolation=cv2.INTER_NEAREST)
            tiles.append(cv2.copyMakeBorder(t, B, B, B, B, cv2.BORDER_CONSTANT, value=(0, 200, 0)))
        while len(tiles) < K:
            tiles.append(np.full((CELL, CELL, 3), 35, np.uint8))
        lab = np.full((CELL, 60, 3), 25, np.uint8)
        cv2.putText(lab, f"p{i:02d}", (4, CELL // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        parts = [lab]
        for t in tiles:
            parts += [gap, t]
        rows.append(np.hstack(parts))
    W = rows[0].shape[1]
    rowgap = np.full((6, W, 3), 70, np.uint8)
    out = rows[0]
    for r in rows[1:]:
        out = np.vstack([out, rowgap, r])
    cv2.imwrite(str(OUT / "p12_clean_roi_collage.png"), out)
    print("wrote", OUT / "p12_clean_roi_collage.png")


if __name__ == "__main__":
    main()
