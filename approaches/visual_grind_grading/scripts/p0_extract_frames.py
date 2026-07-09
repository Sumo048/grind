"""Phase 0 step 1: extract candidate representative color frames per pass.

Hypothesis under test: a surface patch's color/IR appearance encodes how much it
has been ground, so pass index (0=roughest .. 11=smoothest) is recoverable as an
ordinal label. Before any model we must (a) pick one representative frame per
pass that shows the grind strip, and (b) check separability vs a background
confound (Phase 0).

This script only does the dumb-but-necessary first thing: pull the first-K and
last-K color frames of each of the 12 usable sessions so a human can eyeball
which convention (pre-contact / grinder-lifted) gives the cleanest strip view.

Frozen inputs (read-only): rosbags/, src/grind/, data/processed/.
Writes ONLY under approaches/visual_grind_grading/.

Run: nice -n 10 .venv/bin/python approaches/visual_grind_grading/scripts/p0_extract_frames.py
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

OUT = ROOT / "approaches/visual_grind_grading/outputs"
FRAMES = OUT / "frames_raw"
FRAMES.mkdir(parents=True, exist_ok=True)

COLOR_TOPIC = "/cam_watch/color/image_raw"
K = 3  # first-K and last-K frames per session


def pass_session_map() -> list[tuple[str, str]]:
    """Read pass->session from the frozen build summary, in pass order."""
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    return [(r["pass"], r["session"]) for r in summ]


def main() -> None:
    meta = []
    for passid, session in pass_session_map():
        sess_dir = ROOT / "rosbags" / session
        stream = read_images(sess_dir, COLOR_TOPIC)
        if stream is None:
            print(f"{passid} {session}: NO COLOR FRAMES")
            continue
        n = len(stream.log_t)
        # color encoding is rgb8 -> cv2 expects bgr to write
        idxs = sorted(set(list(range(min(K, n))) + list(range(max(0, n - K), n))))
        for i in idxs:
            img = stream.images[i]
            if img.ndim == 3 and stream.encoding == "rgb8":
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            tag = f"{passid}_f{i:03d}"
            cv2.imwrite(str(FRAMES / f"{tag}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        span_s = float((stream.log_t[-1] - stream.log_t[0]) / 1e9)
        meta.append({
            "pass": passid, "session": session, "n_color": n,
            "span_s": round(span_s, 2), "fps": round(n / span_s, 2) if span_s > 0 else None,
            "H": int(stream.images.shape[1]), "W": int(stream.images.shape[2]),
            "encoding": stream.encoding, "saved_idxs": idxs,
        })
        print(f"{passid} {session}: {n} frames, {span_s:.1f}s, "
              f"{stream.images.shape[2]}x{stream.images.shape[1]} {stream.encoding}")
    (OUT / "p0_frame_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nwrote {len(meta)} sessions -> {OUT/'p0_frame_meta.json'}")


if __name__ == "__main__":
    main()
