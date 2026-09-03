# grind — repo guide

- [Sandpaper WTB patch dataset](approaches/visual_grind_grading/SANDPAPER_PATCH_DATASET.md) — real-Ra patch set (7 grits, 64×64, grind-schema drop-in) for validating the contrastive/regression grinding-grader.
- [ROI detector](approaches/visual_grind_grading/ROI_DETECTOR.md) — the trained seam-masking CNN (which parts of the plate to grind): weights, operating config, lineage, figures, and how to regenerate them.
- [Mask detector how-to](approaches/visual_grind_grading/MASK_DETECT.md) — setup and use: install, fetch weights, run `scripts/mask_detect.py` on an image to get a grind mask, threshold and pixel-scale guidance.
