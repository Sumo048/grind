"""Phase 2 data: extract seam + table 90x90 block crops over usable frames/pass.

Same seam quad (user-picked) and same-shape table quad as Phase 1. For each pass,
all usable frames (seam region unoccluded), capped/spread to MAXF; each frame's
warped 90x300 strip -> overlapping 90x90 blocks. Cached to npz so training reruns
don't re-decode the bags.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEAM = np.float32([[600, 409], [623, 410], [621, 520], [584, 515]])
TABLE = SEAM + np.float32([[230, 0]] * 4)
RW, RH, BLK, BSTRIDE, MAXF = 90, 300, 90, 30, 24
DST = np.float32([[0, 0], [RW, 0], [RW, RH], [0, RH]])


def warp(img, quad):
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, DST), (RW, RH))


def usable(sw):
    g = cv2.cvtColor(sw, cv2.COLOR_BGR2GRAY)
    b = sw[..., 0].astype(int); r = sw[..., 2].astype(int)
    return (g < 45).mean() < .30 and (g > 250).mean() < .05 and ((b - r > 80) & (g > 180)).mean() < .30


def main():
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    seam, table, pas, uid, blk = [], [], [], [], []
    for i in range(12):
        st = read_images(ROOT / "rosbags" / sess[f"pass_{i:02d}"], "/cam_watch/color/image_raw")
        bgrs = [cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR) for j in range(len(st.log_t))]
        uidx = [j for j, b in enumerate(bgrs) if usable(warp(b, SEAM))]
        if len(uidx) > MAXF:
            uidx = [uidx[k] for k in np.linspace(0, len(uidx) - 1, MAXF).round().astype(int)]
        for j in uidx:
            sw, tw = warp(bgrs[j], SEAM), warp(bgrs[j], TABLE)
            for bid, y0 in enumerate(range(0, RH - BLK + 1, BSTRIDE)):
                seam.append(sw[y0:y0 + BLK]); table.append(tw[y0:y0 + BLK])
                pas.append(i); uid.append(i * 1000 + j); blk.append(bid)
        print(f"pass_{i:02d}: {len(uidx)} frames")
    np.savez_compressed(OUT / "p2_crops.npz",
                        seam=np.array(seam, np.uint8), table=np.array(table, np.uint8),
                        passes=np.array(pas), uid=np.array(uid), block=np.array(blk))
    print("saved", OUT / "p2_crops.npz", "n=", len(pas))


if __name__ == "__main__":
    main()
