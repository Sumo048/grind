"""Phase 0 visual: per-pass mean colour of strip vs pure-background ROIs.

If the strip's appearance tracks pass index because of *grinding*, only the strip
should drift; the bare table should be flat. If both drift together, the signal is
session nuisance (exposure / white balance / camera). This plot is the eyeball
version of the confound numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_selected"
ROIS = json.loads((OUT / "p0_confound_results.json").read_text())["rois"]
choices = json.loads((OUT / "p0_selected_frames.json").read_text())["choices"]

passes = [int(c["pass"].split("_")[1]) for c in choices]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
chans = {"R (mean)": 2, "G (mean)": 1, "B (mean)": 0}
for ax, (clab, ci) in zip(axes, chans.items()):
    for name, roi in ROIS.items():
        x0, y0, x1, y1 = roi
        vals = []
        for c in choices:
            img = cv2.imread(str(SEL / f"{c['pass']}_full.jpg"))
            vals.append(img[y0:y1, x0:x1, ci].mean())
        ls = "-o" if name.startswith("strip") else "--."
        lw = 2.5 if name.startswith("strip") else 1.2
        ax.plot(passes, vals, ls, lw=lw, label=name)
    ax.set_title(clab)
    ax.set_xlabel("pass index (0 rough -> 11 smooth)")
    ax.set_ylabel("mean intensity (0-255)")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8, loc="best")
fig.suptitle("Phase 0 confound: strip (solid) vs bare-table background (dashed) co-drift with pass index",
             fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "p0_confound_colordrift.png", dpi=110)
print("wrote", OUT / "p0_confound_colordrift.png")
