# ROI detector — the trained seam-masking model

Answers **"which parts of the plate does the robot need to grind?"** by classifying
small blocks of the plate as seam-ROI vs plate-not-ROI. This is a *localisation*
tool. It is a separate question from grading *how much* a seam has been ground —
that hypothesis is RED (see `README.md`, `reports/p0`–`p4`).

> **Just want to run it?** [`MASK_DETECT.md`](MASK_DETECT.md) is the setup-and-use
> guide: install, fetch weights, produce a mask from an image. This page is the
> reference — architecture, lineage, provenance, and how the figures were made.

## Deployed model

| | |
|---|---|
| weights | `outputs/roi_cnn/roi_cnn.pt` (101 KB, hosted — see below) |
| architecture | `TinyNet` in `scripts/p7_cnn_train.py`: 3 × (conv3×3 → BN → ReLU), 16/32/64 ch, 2 max-pools → global-avg-pool → Linear(64→1) → sigmoid |
| parameters | 23,873 |
| input | 32×32 BGR, the 24 px context window around a block, `/255` |
| output | P(block is seam ROI) |
| paint block | 12 px |
| context window | 24 px (2.0 × the paint block) |
| plate bbox | `[500, 412, 713, 519]` (see `outputs/seam_poly.json`) |
| operating threshold | **0.80** — best F1 0.703 (P 0.68 / R 0.72). Use 0.5 for recall 0.91; blue-lit passes want a lower threshold |

Held-out (leave-one-pass-out) performance, `outputs/p7_cnn_results.json`:
F1 0.632 @0.5 pooled, neutral passes 0–5 F1 0.701, blue passes 6–11 F1 0.580.

### Loading it

```python
import torch, importlib.util, pathlib
spec = importlib.util.spec_from_file_location("p7", "scripts/p7_cnn_train.py")
p7 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p7)
net = p7.TinyNet()
net.load_state_dict(torch.load("outputs/roi_cnn/roi_cnn.pt", map_location="cpu"))
net.eval()
```

## Lineage

1. **p6** — appearance-only (colour + texture, *no pixel position*, so it cannot
   memorise where the seam sits) class-balanced logistic regression over the whole
   scene. LOPO F1 0.519, P 0.363, R 0.909. `reports/p6_roi_classifier.md`.
   - **p6b**: precision is *capped* at 0.27–0.37, not tunable — the hand quad labels
     only a narrow sub-segment of a longer seam, so genuine seam counts as a false
     positive. A labelling-scope mismatch, not a boundary-sharpness problem.
   - **p6c**: wiring the detector into grading block-selection is a **negative** —
     it over-selects under blue light and does worse than the fixed hand quad.
2. **p7** — the deployed CNN. Plate-restricted sampling, context patches, and
   colour/brightness-jitter augmentation. F1 0.52 → 0.69; the real win is
   cross-lighting (blue F1 0.48 → 0.67). A second pass fixed a train/inference
   mismatch by labelling the 12 px block actually painted at inference, lifting
   recall 0.56 → 0.91. `reports/p7_cnn_roi_detector.md`.
3. **p8** — paint-granularity sweep at fixed decision window. 12 px is the sweet
   spot; at 10 px the 24 px window can no longer resolve the sub-block.
   Superseded by p7's matched config. `reports/p8_multiscale_roi.md`.

## Labels

`outputs/seam_poly.json` — two hand-clicked polygons in image coordinates:
`roi` (the seam) and `plate` (the sampling domain). Produced with
`scripts/make_clicker.py` / `scripts/make_seam_clicker.py`.

## Figures

Tracked in git (they are cited by the reports, and the bags they render from are
not in this repo):

| file | what |
|---|---|
| `outputs/p9_roi_all_passes.png` | 4×3 sheet, deployed detector over all 12 passes |
| `outputs/roi_cnn/all_pass_XX.png` | per-pass heatmap, green ∝ probability, red = ROI polygon, blue = plate |
| `outputs/roi_clf/pass_XX_roi_pred.png` | the p6 logistic-regression baseline, for contrast |
| `outputs/roi_multiscale/p8_multiscale_compare.png` | granularity sweep, neutral pass 00 vs blue pass 11 |

## Regenerating

The figures need the raw bags, which live outside this repo. Two inputs must be
staged first:

```bash
ln -s /path/to/rosbags rosbags          # 12 grinding_20260605_* sessions
mkdir -p data/processed
python - <<'EOF'                        # rebuild the pass -> session map
import json, pathlib
meta = json.loads(pathlib.Path("approaches/visual_grind_grading/outputs/p0_frame_meta.json").read_text())
pathlib.Path("data/processed/02_build_summary.json").write_text(
    json.dumps([{"pass": r["pass"], "session": r["session"]} for r in meta], indent=2))
EOF

./pull_checkpoints.sh                   # fetch roi_cnn.pt from Hugging Face

python approaches/visual_grind_grading/scripts/p9_roi_viz_all.py        # main sheet
python approaches/visual_grind_grading/scripts/p6_roi_block_classifier.py
python approaches/visual_grind_grading/scripts/p8_multiscale_roi.py
```

Needs `mcap`, `mcap-ros2-support`, `opencv`, `torch`, `numpy`. CPU is fine — the
net is 24 k parameters.

`p9` and `p8` originally read their block/context geometry from
`outputs/p7_samples.npz`, a ~27 k-patch training cache that is **not** hosted.
Both now fall back: `p9` to the `meta` block in `outputs/p7_cnn_results.json`
(same fields), `p8` to a pinned `NATIVE_META` recording the pre-fix 20 px decision
scale that sweep was run at.

### Reproduction status

- **p6 reproduces exactly** — acc 0.868, P 0.363, R 0.909, F1 0.519, identical to
  the tracked `outputs/p6_roi_clf_results.json`.
- **p8 does not, and cannot.** Its recorded table came from the *pre-fix*
  checkpoint; the deployed `roi_cnn.pt` is the *post-fix* retrain, which has much
  higher recall, so the sweep now selects ~2× as many blocks (recall ~0.88 vs
  ~0.51, precision correspondingly lower). The pre-fix checkpoint was overwritten
  and is not recoverable. The regenerated numbers are kept alongside, not on top
  of, the original: `outputs/p8_multiscale_results_postfix_ckpt.json`.

## Not hosted

`outputs/p7_samples.npz` (the training patches) is gone — not on disk, not in git,
not on Hugging Face. Rebuild it with `scripts/p7_build_samples.py` if the detector
ever needs retraining.
