"""Decisive Phase-0 check: monotonicity WITHIN each constant-illumination group.

The texture signal (strip +0.33) could be a real grinding progression OR just a
step at the pass-6 lighting change (neutral->blue). To tell them apart, measure
texture separability within passes 0-5 (neutral light) and within passes 6-11
(blue light) separately. A real surface signal trends monotonically inside each
group; a lighting-step artifact does not.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

import importlib.util
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"

spec = importlib.util.spec_from_file_location("v2", Path(__file__).parent / "p0_confound_v2.py")
v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2)

choices = json.loads((OUT / "p0_endframe_choices.json").read_text())
files = {p: next(SEL.glob(f"{p}_f*.jpg")) for p in choices}

rows = []
for p in choices:
    img = cv2.imread(str(files[p])); pi = int(p.split("_")[1])
    for name, roi in v2.ROIS.items():
        for patch in v2.tile(img, roi):
            rows.append((name, pi, v2.patch_features(patch)))

groups = {"early(0-5)": set(range(0, 6)), "late(6-11)": set(range(6, 12)),
          "all(0-11)": set(range(0, 12))}
sets = {"color": v2.COLOR_IDX, "texture": v2.TEX_IDX}

print(f"{'ROI':14s} {'group':11s} {'set':8s} {'rho_patch':>10s}")
res = {}
for name in v2.ROIS:
    res[name] = {}
    for gname, gset in groups.items():
        sub = [(pi, f) for n, pi, f in rows if n == name and pi in gset]
        passes = np.array([pi for pi, _ in sub]); X = np.array([f for _, f in sub], float)
        y = passes.astype(float)
        for sname, idx in sets.items():
            rp, _ = v2.ridge_lopo(X, y, passes, idx)
            res[name][f"{gname}/{sname}"] = round(float(rp), 3)
            if name == "strip_plate" or gname != "all(0-11)":
                print(f"{name:14s} {gname:11s} {sname:8s} {rp:>+10.3f}")
    print()

(OUT / "p0_within_regime_results.json").write_text(json.dumps(res, indent=2))
print("wrote", OUT / "p0_within_regime_results.json")
