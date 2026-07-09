"""Phase 0 step 3: pick the least-occluded (grinder-lifted) frame per pass.

The grinder + its blue contact-LED occlude the plate while grinding. The bare
plate shows as bright low-saturation steel; when the disc is down, a strong blue
glow sits over the plate centre. So per pass we choose the color frame that
MINIMISES blue-glow coverage in a fixed plate ROI (grinder lifted away), with
plate brightness as a tie-break.

Camera is static across sessions (table holes / fixture co-located in every
frame), so a single pixel ROI approximately localises the plate across passes;
re-fixturing may shift it a few px (refined later by scar/ECC alignment, Phase 1b).

Writes a verification sheet of the 12 selected plate crops + a JSON of choices.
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
SEL = OUT / "frames_selected"
SEL.mkdir(parents=True, exist_ok=True)
COLOR_TOPIC = "/cam_watch/color/image_raw"

# fixed plate ROI in full-res (1280x720) pixels: x0,y0,x1,y1
PLATE = (430, 345, 660, 480)


def blue_glow_frac(roi_bgr: np.ndarray) -> float:
    b = roi_bgr[..., 0].astype(int)
    r = roi_bgr[..., 2].astype(int)
    glow = (b - r > 40) & (b > 120)
    return float(glow.mean())


def main() -> None:
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sheet_tiles, choices = [], []
    for r in summ:
        passid, session = r["pass"], r["session"]
        stream = read_images(ROOT / "rosbags" / session, COLOR_TOPIC)
        x0, y0, x1, y1 = PLATE
        scores = []
        for i in range(len(stream.log_t)):
            img = stream.images[i]
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if stream.encoding == "rgb8" else img
            roi = bgr[y0:y1, x0:x1]
            g = blue_glow_frac(roi)
            bright = float(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).mean())
            scores.append((g, -bright, i))
        scores.sort()  # min glow, then max brightness
        best = scores[0][2]
        img = stream.images[best]
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if stream.encoding == "rgb8" else img
        cv2.imwrite(str(SEL / f"{passid}_full.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        roi = bgr[y0:y1, x0:x1].copy()
        cv2.imwrite(str(SEL / f"{passid}_roi.png"), roi)
        tile = cv2.resize(roi, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, passid, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(tile, passid, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        sheet_tiles.append(tile)
        choices.append({"pass": passid, "session": session, "frame": int(best),
                        "n_frames": len(stream.log_t),
                        "glow_frac": round(scores[0][0], 4)})
        print(f"{passid}: frame {best}/{len(stream.log_t)} glow={scores[0][0]:.3f}")

    h, w = sheet_tiles[0].shape[:2]
    cols, rows = 4, 3
    grid = np.zeros((rows * h, cols * w, 3), np.uint8)
    for k, t in enumerate(sheet_tiles):
        rr, cc = divmod(k, cols)
        grid[rr * h:(rr + 1) * h, cc * w:(cc + 1) * w] = t
    cv2.imwrite(str(OUT / "p0_selected_roi_sheet.png"), grid)
    (OUT / "p0_selected_frames.json").write_text(json.dumps(
        {"plate_roi_xyxy": PLATE, "choices": choices}, indent=2))
    print("wrote", OUT / "p0_selected_roi_sheet.png")


if __name__ == "__main__":
    main()
