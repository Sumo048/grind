"""Shared config + helpers for adapting the Sandpaper WTB benchmark into the
visual-grind-grading patch schema (see WIDE_PATCH_DATASET.md).

FROZEN (read-only) upstream: src/grind/, approaches/visual_grind_grading/scripts/.
This module + the sp1/sp2 scripts are the ONLY new code; they never import the
frozen scripts (we mirror the schema by construction, not by calling gather_early).

Schema we target (produced by scripts/shared_grading.gather_early, consumed by
SupCon p18/p23/p24, RNC p25, native-overlap regression p21/p22):

    npz keys:  seam_X (N,PH,PW,3) uint8 BGR native crop
               seam_P (N,) int      ordinal label
               seam_U (N,) <U..     unit id "<label>_<frame>"  (leave-one-out group)
               plate_X / plate_P / plate_U   inert control region (MUST exist)
    loader arr(): X -> (N,3,H,W) float/255 ; Enc has AdaptiveAvgPool2d -> size-agnostic.

Grit -> ordinal polarity (MATCHES grind: higher ordinal = finer = smoother = "more
ground"; grind pass 0 = roughest -> pass 11 = smoothest):
    P40->0  P60->1  P80->2  P100->3  P120->4  P180->5  P240->6
"""
from __future__ import annotations

import csv
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SP = ROOT / "Sandpaper_data/Sandpaper"
IMG_DIR = SP / "Images"
GT_DIR = SP / "Microscopy Ground Truth"

# ---- grit -> ordinal (fineness rank; higher = finer/smoother, matches grind) ----
GRITS = ["P40", "P60", "P80", "P100", "P120", "P180", "P240"]
ORD = {g: i for i, g in enumerate(GRITS)}

# ---- patch geometry (tunable; FLAGGED: 6.8x resolution gap vs grind 1280x720) ----
# We tile at NATIVE resolution to preserve grit texture, then optionally resize when
# materializing to the schema tensor shape. NATIVE_PATCH chosen so the coarsest grit
# (P40, particle ~425um ~= 60 native px) still spans several grains per patch.
NATIVE_PATCH = 256        # native crop side (px), square (sample is a 2-D area, not a strip)
STRIDE = 384              # grid stride (px); >PATCH => sampled non-overlapping grid
YELLOW_FRAC_KEEP = 0.70   # keep patch iff >= this fraction of pixels are "sample"
V_LO, V_HI = 45, 235      # per-patch mean-value gate (drop shadow / blown highlight)

# HSV yellow-sample gate (OpenCV H in 0..180). Validated on all 7 grits (fill .91-.96).
H_LO, H_HI, S_MIN = 18, 45, 60


def img_paths(grit: str) -> list[str]:
    return sorted(glob.glob(str(IMG_DIR / grit / "image_*.[jJ][pP][gG]")))


def yellow_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of 'sample' (yellow sandpaper) pixels."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= H_LO) & (h <= H_HI) & (s >= S_MIN) & (v >= V_LO) & (v <= V_HI)


def foam_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of 'foam' (white styrofoam) pixels -> inert control region.
    Low saturation, high brightness, not the gray background wall (which is dimmer)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    return (s < 45) & (v > 150)


def tile_coords(w: int, h: int, patch: int = NATIVE_PATCH, stride: int = STRIDE):
    """Top-left (x,y) of every candidate patch fully inside the image."""
    xs = list(range(0, max(1, w - patch + 1), stride))
    ys = list(range(0, max(1, h - patch + 1), stride))
    return [(x, y) for y in ys for x in xs]


# purity gate: reject sample patches contaminated by the blue boundary tape or a foam
# sliver (a 70%-yellow patch can still carry 30% edge junk -> "garbage patches").
BLUE_MAX = 0.03    # <=3% blue-tape pixels
FOAM_MAX = 0.05    # <=5% foam pixels


def sample_clean(bgr_crop: np.ndarray) -> bool:
    """True iff a (already >=YELLOW_FRAC_KEEP yellow) sample patch is free of blue-tape /
    foam contamination and not shadow/blown."""
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if not (V_LO <= v.mean() <= V_HI):
        return False
    blue = ((h >= 90) & (h <= 135) & (s > 60)).mean()
    foam = ((s < 45) & (v > 150)).mean()
    return blue < BLUE_MAX and foam < FOAM_MAX


def keep_patch(mask_crop: np.ndarray, bgr_crop: np.ndarray) -> bool:
    return mask_crop.mean() >= YELLOW_FRAC_KEEP and sample_clean(bgr_crop)


# ---------------- Ra ground truth (per grit, from HIROX height-map CSV) ----------------
def _load_heightmap(csv_path: str):
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    cal = float(rows[1][1].replace("μm/pxl", "").replace("µm/pxl", "").strip())
    data = rows[5:]
    Z = np.array([[float(v) for v in r if v != ""] for r in data], dtype=np.float32)
    return Z, cal


def grit_ra(grit: str):
    """Plane-detrended Ra + Sq (um) for a grit, or (nan, nan) if no CSV (P80).
    Ra = mean|residual|, Sq = rms(residual) after subtracting a least-squares plane
    (removes sample tilt/form; leaves micro-roughness)."""
    p = GT_DIR / f"{grit}.csv"
    if not p.exists():
        return float("nan"), float("nan")
    Z, _ = _load_heightmap(str(p))
    # subsample for speed (roughness stats are stable under 2x decimation)
    Zs = Z[::2, ::2].astype(np.float64)
    yy, xx = np.mgrid[0:Zs.shape[0], 0:Zs.shape[1]]
    A = np.c_[xx.ravel(), yy.ravel(), np.ones(Zs.size)]
    coef, *_ = np.linalg.lstsq(A, Zs.ravel(), rcond=None)
    res = Zs.ravel() - A @ coef
    return float(np.mean(np.abs(res))), float(np.sqrt(np.mean(res ** 2)))


def all_ra():
    return {g: grit_ra(g) for g in GRITS}


# ---------------- camera-angle / height-band recovery ----------------
# The capture rig ("3 vertical bands of 19 images in a semicircle") is standardized
# across all grits (ReadMe). Only ONE position table is shipped (in P80/); we apply it
# to every grit [INFERRED: identical rig + identical image_NN ordering across grits].
# CSV: "image_NN.jpg ; X ; Y ; Z".  Z in {1000,1331,1631} = height band 0/1/2.
# (X,Y) = arc position = camera angle; 19 unique positions, snake order across bands.
POS_CSV = IMG_DIR / "P80" / "180DegreePositions Initial.csv"


def _load_positions():
    rows = []
    with open(POS_CSV) as f:
        for r in csv.reader(f, delimiter=";"):
            if len(r) < 4:
                continue
            rows.append((Path(r[0].strip()).stem, int(r[1]), int(r[2]), int(r[3])))
    zbands = sorted({r[3] for r in rows})                       # -> band_id
    band0 = [(x, y) for (s, x, y, z) in rows if z == zbands[0]]  # img01..19 define arc order
    angle_of = {xy: i for i, xy in enumerate(dict.fromkeys(band0))}  # (X,Y) -> angle 0..18
    pos = {}
    for s, x, y, z in rows:
        pos[s] = dict(x=x, y=y, z=z, angle=angle_of[(x, y)], band=zbands.index(z))
    return pos, zbands, angle_of


POS, ZBANDS, _ANGLE_OF = _load_positions()
# image_57 is absent from the table (only 56-image grit shipped it). It is band-2's
# missing 19th angle -> angle 18, band 2 [INFERRED].
_LAST = dict(x=-1, y=-1, z=ZBANDS[2], angle=18, band=2, inferred=True)


def angle_band(stem: str) -> dict:
    """image stem (e.g. 'image_05') -> {x,y,z,angle 0..18, band 0..2, inferred}."""
    if stem in POS:
        d = dict(POS[stem]); d["inferred"] = False
        return d
    return dict(_LAST)


if __name__ == "__main__":
    for g in GRITS:
        ra, sq = grit_ra(g)
        n = len(img_paths(g))
        print(f"{g:5s} ord={ORD[g]} nimg={n:3d} Ra={ra:7.2f}um Sq={sq:7.2f}um")
