"""Dense crop extraction for the constant-light early passes (0-5) only.

Constant neutral lighting across 0-5 removes the pass-6 confound. Early passes have
many grinder-clear frames, so raise the frame cap and use finer block overlap to
get more (still session-correlated) samples per pass. Reports available usable
frames per pass. Same seam quad + same-shape table baseline.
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
RW, RH, BLK, BSTRIDE, MAXF = 90, 300, 90, 18, 60
DST = np.float32([[0, 0], [RW, 0], [RW, RH], [0, RH]])


def warp(img, q):
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, DST), (RW, RH))


def usable(sw):
    g = cv2.cvtColor(sw, cv2.COLOR_BGR2GRAY); b = sw[..., 0].astype(int); r = sw[..., 2].astype(int)
    return (g < 45).mean() < .30 and (g > 250).mean() < .05 and ((b - r > 80) & (g > 180)).mean() < .30


summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
sess = {r["pass"]: r["session"] for r in summ}
seam, table, pas, uid, blk = [], [], [], [], []
avail = {}
for i in range(6):
    st = read_images(ROOT / "rosbags" / sess[f"pass_{i:02d}"], "/cam_watch/color/image_raw")
    bgrs = [cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR) for j in range(len(st.log_t))]
    uidx = [j for j, b in enumerate(bgrs) if usable(warp(b, SEAM))]
    avail[f"pass_{i:02d}"] = {"total_frames": len(bgrs), "usable": len(uidx)}
    if len(uidx) > MAXF:
        uidx = [uidx[k] for k in np.linspace(0, len(uidx) - 1, MAXF).round().astype(int)]
    for j in uidx:
        sw, tw = warp(bgrs[j], SEAM), warp(bgrs[j], TABLE)
        for bid, y0 in enumerate(range(0, RH - BLK + 1, BSTRIDE)):
            seam.append(sw[y0:y0 + BLK]); table.append(tw[y0:y0 + BLK])
            pas.append(i); uid.append(i * 1000 + j); blk.append(bid)
    print(f"pass_{i:02d}: total={avail[f'pass_{i:02d}']['total_frames']:3d} "
          f"usable={avail[f'pass_{i:02d}']['usable']:3d} used={len(uidx):3d}")
np.savez_compressed(OUT / "p4_crops_early.npz", seam=np.array(seam, np.uint8),
                    table=np.array(table, np.uint8), passes=np.array(pas),
                    uid=np.array(uid), block=np.array(blk))
(OUT / "p4_avail.json").write_text(json.dumps(avail, indent=2))
print("saved p4_crops_early.npz n=", len(pas), "| blocks/frame=", len(range(0, RH - BLK + 1, BSTRIDE)))
