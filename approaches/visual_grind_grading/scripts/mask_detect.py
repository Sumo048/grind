"""Generate a grind mask for an image: which parts of the plate are weld seam.

Standalone -- depends only on torch + opencv + numpy. Does NOT import the p6/p7
training scripts and does NOT need the rosbags, so it works from a fresh clone
plus ./pull_checkpoints.sh. See MASK_DETECT.md.

    python mask_detect.py --image frame.png --out-mask mask.png --out-overlay ov.png

The plate polygon bounds where the detector is allowed to look. It defaults to the
one in outputs/seam_poly.json, which is correct only for the original camera setup
-- pass --plate for any other scene.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"

# Geometry the detector was trained at (outputs/p7_cnn_results.json "meta").
BLK = 12        # the block we paint
CTX = 24        # decision window centred on that block
NET_IN = 32     # what the network eats
DEFAULT_THR = 0.80


class TinyNet(nn.Module):
    """3 conv blocks -> global average pool -> 1 logit. 23,873 params."""

    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1))
        s.head = nn.Linear(64, 1)

    def forward(s, x):
        return s.head(s.f(x).flatten(1)).squeeze(1)


def load_detector(weights: Path, device: str = "cpu") -> TinyNet:
    net = TinyNet().to(device)
    net.load_state_dict(torch.load(weights, map_location=device))
    net.eval()
    return net


def crop_context(img: np.ndarray, cx: int, cy: int, c: int) -> np.ndarray:
    """c x c window centred on (cx, cy), zero-padded at the image border."""
    h, w = img.shape[:2]
    half = c // 2
    x0, y0 = cx - half, cy - half
    patch = np.zeros((c, c, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + c), min(h, y0 + c)
    patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return patch


@torch.no_grad()
def predict_blocks(net, patches: np.ndarray, device: str = "cpu", batch: int = 1024) -> np.ndarray:
    """patches: (N, NET_IN, NET_IN, 3) uint8 BGR -> (N,) probabilities."""
    x = (patches.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)
    out = []
    xt = torch.from_numpy(np.ascontiguousarray(x))
    for k in range(0, len(xt), batch):
        out.append(torch.sigmoid(net(xt[k:k + batch].to(device))).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def grind_mask(bgr: np.ndarray, net, plate: np.ndarray, thr: float = DEFAULT_THR,
               blk: int = BLK, ctx: int = CTX, net_in: int = NET_IN, device: str = "cpu"):
    """-> (mask uint8 HxW in {0,255}, prob float32 HxW, n_blocks, n_fired).

    Tiles the plate polygon into blk-px blocks, classifies each from its ctx-px
    context window, and paints the block with that probability.
    """
    h, w = bgr.shape[:2]
    bx, by, bw, bh = cv2.boundingRect(plate)
    cells = [(xx, yy)
             for yy in range(by, by + bh - blk + 1, blk)
             for xx in range(bx, bx + bw - blk + 1, blk)
             if cv2.pointPolygonTest(plate, (float(xx + blk / 2), float(yy + blk / 2)), False) >= 0]
    if not cells:
        raise SystemExit("no blocks inside the plate polygon -- is --plate right for this image?")

    patches = np.stack([cv2.resize(crop_context(bgr, int(xx + blk / 2), int(yy + blk / 2), ctx),
                                   (net_in, net_in)) for (xx, yy) in cells])
    probs = predict_blocks(net, patches, device)

    prob_map = np.zeros((h, w), np.float32)
    for (xx, yy), p in zip(cells, probs):
        prob_map[yy:yy + blk, xx:xx + blk] = p
    mask = ((prob_map >= thr) * 255).astype(np.uint8)
    return mask, prob_map, len(cells), int((probs >= thr).sum())


def overlay(bgr: np.ndarray, prob_map: np.ndarray, plate: np.ndarray, thr: float) -> np.ndarray:
    """Green where the detector fires, intensity proportional to probability."""
    out = bgr.astype(np.float32)
    a = (prob_map * 0.7)[..., None]
    out = out * (1 - a) + np.array([0, 255, 0], np.float32) * a
    out = out.astype(np.uint8)
    fired = (prob_map >= thr).astype(np.uint8)
    cnts, _ = cv2.findContours(fired, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 255, 255), 1)
    cv2.polylines(out, [plate], True, (255, 0, 0), 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, type=Path, help="input image (any cv2-readable format)")
    ap.add_argument("--weights", type=Path, default=OUT / "roi_cnn/roi_cnn.pt")
    ap.add_argument("--plate", type=Path, default=None,
                    help='JSON with {"plate": [[x,y],...]}; default outputs/seam_poly.json')
    ap.add_argument("--thr", type=float, default=DEFAULT_THR,
                    help=f"fire above this probability (default {DEFAULT_THR}; 0.5 = high recall)")
    ap.add_argument("--out-mask", type=Path, default=None, help="write binary mask PNG")
    ap.add_argument("--out-overlay", type=Path, default=None, help="write green overlay PNG")
    ap.add_argument("--out-npy", type=Path, default=None, help="write raw float probability map")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    if not a.weights.exists():
        raise SystemExit(f"weights not found: {a.weights}\nrun ./pull_checkpoints.sh from the repo root")
    bgr = cv2.imread(str(a.image), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"could not read image: {a.image}")

    cfg_path = a.plate or (OUT / "seam_poly.json")
    plate = np.array(json.loads(cfg_path.read_text())["plate"], np.int32)

    net = load_detector(a.weights, a.device)
    mask, prob, n_blocks, n_fired = grind_mask(bgr, net, plate, thr=a.thr, device=a.device)

    px = int((mask > 0).sum())
    print(f"{a.image.name}: {bgr.shape[1]}x{bgr.shape[0]}  plate blocks={n_blocks}  "
          f"fired={n_fired} ({n_fired / n_blocks * 100:.1f}%) @thr={a.thr}  mask px={px}")

    if a.out_mask:
        cv2.imwrite(str(a.out_mask), mask); print(f"  mask    -> {a.out_mask}")
    if a.out_overlay:
        cv2.imwrite(str(a.out_overlay), overlay(bgr, prob, plate, a.thr)); print(f"  overlay -> {a.out_overlay}")
    if a.out_npy:
        np.save(a.out_npy, prob); print(f"  probs   -> {a.out_npy}")
    if not (a.out_mask or a.out_overlay or a.out_npy):
        print("  (nothing written -- pass --out-mask / --out-overlay / --out-npy)")


if __name__ == "__main__":
    main()
