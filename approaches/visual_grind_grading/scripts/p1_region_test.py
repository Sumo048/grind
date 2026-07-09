"""Within-regime separability on the user's hand-picked seam region.

Decisive re-test: does the tight seam region order by pass WITHIN each
constant-illumination group (0-5, 6-11), and does it beat a same-shape, same-light
bare-table region? If yes -> tight ROI rescued a real signal. If still flat/negative
within regime and no better than table -> confirmed confound even on the seam.
"""
from __future__ import annotations

import json
import importlib.util
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"
spec = importlib.util.spec_from_file_location("v2", Path(__file__).parent / "p0_confound_v2.py")
v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2)

SEAM = np.float32([[600, 409], [623, 410], [621, 520], [584, 515]])
TABLE = SEAM + np.float32([[230, 0]] * 4)   # same shape/light, shifted onto bare table
RW, RH = 90, 300
DST = np.float32([[0, 0], [RW, 0], [RW, RH], [0, RH]])
PATCH, STRIDE = 24, 12


def tile(warp):
    out = []
    for yy in range(0, RH - PATCH + 1, STRIDE):
        for xx in range(0, RW - PATCH + 1, STRIDE):
            out.append(warp[yy:yy + PATCH, xx:xx + PATCH])
    return out


regions = {"seam": SEAM, "table_sameshape": TABLE}
rows = []
for i in range(12):
    f = next(SEL.glob(f"pass_{i:02d}_f*.jpg"))
    img = cv2.imread(str(f))
    for rname, quad in regions.items():
        M = cv2.getPerspectiveTransform(quad, DST)
        warp = cv2.warpPerspective(img, M, (RW, RH))
        for patch in tile(warp):
            rows.append((rname, i, v2.patch_features(patch)))

groups = {"all(0-11)": set(range(12)), "early(0-5)": set(range(6)), "late(6-11)": set(range(6, 12))}
sets = {"color": v2.COLOR_IDX, "texture": v2.TEX_IDX}
print(f"{'region':16s} {'group':11s} {'set':8s} {'rho_patch':>10s}")
res = {}
for rname in regions:
    res[rname] = {}
    for gname, gset in groups.items():
        sub = [(i, f) for n, i, f in rows if n == rname and i in gset]
        passes = np.array([i for i, _ in sub]); X = np.array([f for _, f in sub], float)
        for sname, idx in sets.items():
            rp, _ = v2.ridge_lopo(X, passes.astype(float), passes, idx)
            res[rname][f"{gname}/{sname}"] = round(float(rp), 3)
            print(f"{rname:16s} {gname:11s} {sname:8s} {rp:>+10.3f}")
    print()
(OUT / "p1_region_test_results.json").write_text(json.dumps(res, indent=2))
print("wrote", OUT / "p1_region_test_results.json")
