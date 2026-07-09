"""Representative = grinder-CLEARING end frame, for ALL 12 passes.

Revised after user note: passes 6-11 DO show the plate in their final frame(s)
(grinder lifting; blue-tinted but visible). My earlier glow-penalizing pick buried
these. Here:
  - passes 0-5 : use the clean lifted frame already found (p0_filmstrip_best).
  - passes 6-11: use the END frame where the disc has cleared the plate centre,
    chosen from the last few frames by a spark/dark-occluder penalty only
    (NOT blue glow, since blue is ambient cast not occlusion).
Crop the plate region, zoom, build a 12-tile comparison so the surface can be
read across the full ordinal range.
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
SEL = OUT / "frames_endsel"
SEL.mkdir(parents=True, exist_ok=True)
COLOR_TOPIC = "/cam_watch/color/image_raw"
WIDE = (360, 300, 770, 525)

best_early = {b["pass"]: b["best_frame"]
              for b in json.loads((OUT / "p0_filmstrip_best.json").read_text())}


def disc_penalty(crop_bgr: np.ndarray) -> float:
    """High when disc/grinder body or sparks cover the plate centre; ignores blue cast."""
    h, w = crop_bgr.shape[:2]
    cen = crop_bgr[int(h * 0.25):int(h * 0.85), int(w * 0.30):int(w * 0.70)]
    g = cv2.cvtColor(cen, cv2.COLOR_BGR2GRAY)
    spark = float((g > 245).mean())
    dark = float((g < 45).mean())                      # dark grinder body/disc
    b = cen[..., 0].astype(int); r = cen[..., 2].astype(int)
    glow_core = float(((b - r > 80) & (g > 180)).mean())  # intense glow core only
    return spark + dark + 0.5 * glow_core


summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
sess = {r["pass"]: r["session"] for r in summ}
x0, y0, x1, y1 = WIDE
choices, tiles = {}, []
for i in range(12):
    p = f"pass_{i:02d}"
    st = read_images(ROOT / "rosbags" / sess[p], COLOR_TOPIC)
    n = len(st.log_t)
    if i <= 5:
        fi = best_early[p]
    else:
        tail = range(max(0, n - 6), n)              # last 6 frames
        pens = []
        for j in tail:
            bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
            pens.append((disc_penalty(bgr[y0:y1, x0:x1]), -j, j))  # tie-break: latest
        fi = min(pens)[2]
    bgr = cv2.cvtColor(st.images[fi], cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(SEL / f"{p}_f{fi}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    crop = cv2.resize(bgr[y0:y1, x0:x1], None, fx=1.7, fy=1.7)
    cv2.putText(crop, f"{p} f{fi+1}/{n}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(crop, f"{p} f{fi+1}/{n}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    tiles.append(crop)
    choices[p] = {"frame": int(fi), "n": int(n)}
    print(f"{p}: frame {fi}/{n}")

h, w = tiles[0].shape[:2]
grid = np.full((3 * h, 4 * w, 3), 40, np.uint8)
for k, t in enumerate(tiles):
    r, c = divmod(k, 4)
    grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
cv2.imwrite(str(OUT / "p0_endframe_compare.png"), grid)
(OUT / "p0_endframe_choices.json").write_text(json.dumps(choices, indent=2))
print("wrote", OUT / "p0_endframe_compare.png")
