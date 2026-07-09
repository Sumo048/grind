"""Phase 0 recheck: per-pass filmstrip of EVERY color frame (wide plate-area crop).

User pushback: the plate may be visible at the END of a pass (grinder retracting)
even if the min-blue-glow frame isn't clean. So scan all frames, not just the
glow-min pick, over a WIDE crop that tolerates re-fixturing translation of the plate.

For each pass writes outputs/filmstrips/<pass>.png: all frames, labelled with
frame index + a "plate_score" (more positive = more bare-steel plate visible,
less blue-glow / sparks). Eyeball is the arbiter; score only orders the strip.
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
FS = OUT / "filmstrips"
FS.mkdir(parents=True, exist_ok=True)
COLOR_TOPIC = "/cam_watch/color/image_raw"

# wide crop around the plate area, tolerant to re-fixture shift (full-res px)
WIDE = (360, 300, 770, 525)
TILE_W = 168
COLS = 8


def plate_score(bgr_crop: np.ndarray) -> float:
    """+ = bare steel plate visible; - = blue glow / sparks / dark occluder."""
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    b = bgr_crop[..., 0].astype(int); r = bgr_crop[..., 2].astype(int)
    platey = (s < 70) & (v > 70) & (v < 235) & ((b - r) < 25)   # grayish mid steel
    glow = ((b - r) > 40) & (v > 120)                            # blue contact glow
    spark = (v > 245)                                           # white-hot sparks
    return float(platey.mean() - glow.mean() - 0.5 * spark.mean())


def main() -> None:
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    x0, y0, x1, y1 = WIDE
    best = []
    for rr in summ:
        passid, session = rr["pass"], rr["session"]
        st = read_images(ROOT / "rosbags" / session, COLOR_TOPIC)
        tiles, scores = [], []
        for i in range(len(st.log_t)):
            bgr = cv2.cvtColor(st.images[i], cv2.COLOR_RGB2BGR)
            crop = bgr[y0:y1, x0:x1]
            sc = plate_score(crop)
            scores.append(sc)
            scale = TILE_W / crop.shape[1]
            t = cv2.resize(crop, None, fx=scale, fy=scale)
            txt = f"{i}:{sc:+.2f}"
            cv2.putText(t, txt, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
            cv2.putText(t, txt, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            tiles.append(t)
        # mark best
        bi = int(np.argmax(scores))
        cv2.rectangle(tiles[bi], (0, 0), (tiles[bi].shape[1] - 1, tiles[bi].shape[0] - 1),
                      (0, 0, 255), 3)
        th, tw = tiles[0].shape[:2]
        rows = (len(tiles) + COLS - 1) // COLS
        grid = np.full((rows * th, COLS * tw, 3), 40, np.uint8)
        for k, t in enumerate(tiles):
            ry, cx = divmod(k, COLS)
            grid[ry * th:ry * th + t.shape[0], cx * tw:cx * tw + t.shape[1]] = t
        cv2.imwrite(str(FS / f"{passid}.png"), grid)
        best.append({"pass": passid, "session": session, "best_frame": bi,
                     "best_score": round(scores[bi], 3), "n": len(tiles)})
        print(f"{passid}: best frame {bi}/{len(tiles)} score={scores[bi]:+.3f}")
    (OUT / "p0_filmstrip_best.json").write_text(json.dumps(best, indent=2))
    print("wrote filmstrips ->", FS)


if __name__ == "__main__":
    main()
