"""Visualize Phase 2 CNN per-pass scores: all-12 (step at pass 6) vs within-regime."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[3] / "approaches/visual_grind_grading/outputs"
r = json.load(open(OUT / "p2_results.json"))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))

for key, sty, lab in [("seam_norm_all", "-o", "seam (norm)"), ("table_norm_all", "--s", "table (norm)")]:
    ax[0].plot(r[key]["passes"], r[key]["pass_scores"], sty, label=lab)
ax[0].axvline(5.5, color="r", ls=":", alpha=.6); ax[0].text(5.6, ax[0].get_ylim()[0], "regime step", color="r")
ax[0].set_title("All-12 LOPO (illum-norm): seam steps at pass 6 = confound")
ax[0].set_xlabel("true pass"); ax[0].set_ylabel("CNN pred score"); ax[0].legend(); ax[0].grid(alpha=.3)

for key, sty in [("seam_norm_early", "-o"), ("seam_norm_late", "-o"), ("table_norm_early", "--s"), ("table_norm_late", "--s")]:
    ax[1].plot(r[key]["passes"], r[key]["pass_scores"], sty, label=key.replace("seam_norm_", "seam ").replace("table_norm_", "table "))
ax[1].set_title("Within-regime LOPO: weak rise early, ~flat late")
ax[1].set_xlabel("true pass"); ax[1].set_ylabel("CNN pred score"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)

fig.suptitle("Phase 2 CNN (leave-one-pass-out): big number is the pass-6 regime step, not grinding")
fig.tight_layout(); fig.savefig(OUT / "p2_scores.png", dpi=110)
print("wrote", OUT / "p2_scores.png")
