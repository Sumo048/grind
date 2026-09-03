# MASK_DETECT — setting up and using the grind mask detector

Given an image of a metal plate with a weld bead, this produces a **mask of the
parts the robot needs to grind**: the weld seam, separated from bare plate.

Input: one RGB frame. Output: a binary mask (and a float probability map) in the
same pixel coordinates.

![detector across all 12 passes](outputs/p9_roi_all_passes.png)

*Green ∝ P(seam), red = the annotated seam polygon, blue = the plate boundary.
Top two rows are neutral lighting, bottom rows are blue-lit — the model's hard case.*

This page is the **how-to**. For what the model is, how it was trained, and how it
compares to the earlier logistic-regression baseline, see
[`ROI_DETECTOR.md`](ROI_DETECTOR.md).

---

## 1. Setup

### Dependencies

Only three things at inference time — no ROS, no mcap, no rosbags:

```bash
pip install torch numpy opencv-python-headless
```

CPU is fine. The network is 23,873 parameters; a 1280×720 frame takes well under a
second on CPU.

### Get the weights

The checkpoint is not in git — it is hosted on Hugging Face (public, no auth):

```bash
git clone git@github.com:BabaYaga840/grind.git
cd grind
./pull_checkpoints.sh          # needs huggingface_hub; installs it if missing
```

That lands `approaches/visual_grind_grading/outputs/roi_cnn/roi_cnn.pt` (101 KB).
Or fetch just that one file directly:

```bash
curl -L -o roi_cnn.pt \
  https://huggingface.co/Soumojit048/grind-visual-grading/resolve/main/outputs/roi_cnn/roi_cnn.pt
```

### Check it loaded

```bash
python -c "
import torch; sd = torch.load('outputs/roi_cnn/roi_cnn.pt', map_location='cpu')
print(len(sd), 'tensors,', sum(v.numel() for v in sd.values()), 'params')"
# 23 tensors, 24100 params
```

---

## 2. Use it — command line

`scripts/mask_detect.py` is standalone: it does not import the training scripts and
does not need the rosbags.

```bash
python approaches/visual_grind_grading/scripts/mask_detect.py \
    --image frame.png \
    --out-mask mask.png \
    --out-overlay overlay.png
```

```
frame.png: 1280x720  plate blocks=124  fired=17 (13.7%) @thr=0.8  mask px=2448
  mask    -> mask.png
  overlay -> overlay.png
```

| flag | meaning |
|---|---|
| `--image` | input frame, any format OpenCV reads |
| `--out-mask` | binary PNG, 255 = grind here |
| `--out-overlay` | the input with the mask painted green, for eyeballing |
| `--out-npy` | raw float32 probability map, if you want to threshold yourself |
| `--thr` | fire above this probability (default **0.80**) |
| `--plate` | JSON with the plate polygon (see §4) |
| `--weights` | path to `roi_cnn.pt` |
| `--device` | `cpu` or `cuda`; auto-detected |

## 3. Use it — Python

```python
import cv2, json, numpy as np
from mask_detect import load_detector, grind_mask

net   = load_detector("outputs/roi_cnn/roi_cnn.pt", device="cpu")
bgr   = cv2.imread("frame.png")                                    # BGR, uint8
plate = np.array(json.load(open("outputs/seam_poly.json"))["plate"], np.int32)

mask, prob, n_blocks, n_fired = grind_mask(bgr, net, plate, thr=0.80)
# mask : (H,W) uint8, 255 where the robot should grind
# prob : (H,W) float32 probability map
```

To go from mask to something a planner can consume:

```python
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
regions = [c for c in cnts if cv2.contourArea(c) >= 2 * 12 * 12]    # drop specks
```

---

## 4. Pointing it at your own scene

Two things are scene-specific. Get these wrong and the output is meaningless even
though nothing errors.

### The plate polygon

The detector only looks **inside a plate polygon** you supply — that is what keeps
it off the workbench, clamps, and background. The default in
`outputs/seam_poly.json` is hand-clicked for the original camera pose and is
correct only for that setup. For a new scene, pass your own:

```json
{ "plate": [[531,413],[696,412],[712,517],[500,518]] }
```

Any number of vertices, in image pixels. `scripts/make_clicker.py` and
`scripts/make_seam_clicker.py` are self-contained HTML click-to-annotate tools that
emit exactly this.

### Pixel scale — the part that bites

The model is **not scale invariant**. It decides a 12 px block from a 24 px window,
and it learned what a seam looks like at the original standoff, where:

- the plate spans about **213 × 107 px**
- the seam is about **21–38 px wide**

If your camera sits closer, further, or at a different resolution, resize the image
so the seam lands in roughly that 20–40 px band before running the detector, then
scale the mask back up. Feeding it a 4K close-up will not work.

---

## 5. Choosing the threshold

Default **0.80** — the best-F1 operating point (F1 0.703, precision 0.68, recall
0.72) from the held-out sweep in `outputs/p7_cnn_results.json`.

| threshold | precision | recall | use when |
|---|---|---|---|
| 0.50 | 0.485 | 0.906 | you must not miss seam; downstream can reject extras |
| 0.65 | 0.571 | 0.838 | balanced |
| **0.80** | **0.684** | **0.723** | **default — best F1** |
| 0.90 | 0.793 | 0.562 | only grind where you are confident |

**Lighting shifts this a lot.** Measured on real frames, same plate, same 124
candidate blocks:

| frame | @0.50 | @0.80 |
|---|---|---|
| neutral lighting (pass 00) | 18 blocks | 17 blocks |
| blue lighting (pass 11) | 31 blocks | 12 blocks |

Under neutral light the threshold barely matters. Under the blue cast the model is
much less certain, so 0.80 throws away real seam — **lower the threshold to ~0.5
for blue-lit or otherwise unusual illumination.** Held-out F1 is 0.701 on neutral
frames vs 0.580 on blue ones; that gap is the single biggest weakness.

---

## 6. How it works

```
plate polygon
   └─ tile into 12 px blocks           ← the unit you paint
       └─ for each block: crop the 24 px window centred on it   ← the unit it decides from
           └─ resize to 32×32, /255, BGR
               └─ TinyNet → sigmoid → P(seam)
                   └─ paint the 12 px block with that probability
                       └─ threshold → mask
```

`TinyNet`: 3 × (conv3×3 → BatchNorm → ReLU) at 16/32/64 channels with two
max-pools, global average pool, `Linear(64→1)`. 23,873 parameters.

The block/window split matters: the block is small so the mask has fine
resolution, but the decision uses 2× that area, so the model sees the seam's
context rather than a texture crop it cannot place. Training labelled the same
12 px block that inference paints — an earlier version labelled a 20 px block and
painted 12 px, and that mismatch cost 35 points of recall.

Robustness to the neutral→blue lighting change comes from three things:
sampling only inside the plate, the context window, and per-channel colour and
brightness jitter during training.

---

## 7. Limits

- **One plate, one camera, one seam type.** Trained on 12 passes of a single
  grinding session. Treat it as a strong starting point for this rig, not a
  general weld-seam segmenter.
- **Sensitive to illumination**, as quantified above.
- **The remaining false positives are boundary blocks** hugging the seam edge —
  blocks 40–60 % inside the seam that the labels call negative. They are adjacent
  to real seam, not scattered noise, which is a benign failure for a grinding plan.
- **It finds the seam; it does not tell you how much has been ground.** That
  question was investigated and the visual signal did not hold up — see the
  approach README. Do not use `prob` as a proxy for grinding progress.
- **Not scale invariant** (§4).

## 8. Retraining

Needs the raw rosbags, which are not in this repo.

```bash
ln -s /path/to/rosbags rosbags       # the 12 grinding_20260605_* sessions
python scripts/p7_build_samples.py   # rebuild outputs/p7_samples.npz (not hosted)
python scripts/p7_cnn_train.py       # leave-one-pass-out + threshold sweep + weights
```

`p7_build_samples.py` also needs `data/processed/02_build_summary.json`; if it is
missing, rebuild it from `outputs/p0_frame_meta.json` — the recipe is in
[`ROI_DETECTOR.md`](ROI_DETECTOR.md).

## 9. Troubleshooting

| symptom | cause |
|---|---|
| `weights not found` | run `./pull_checkpoints.sh` from the repo root |
| `no blocks inside the plate polygon` | `--plate` does not overlap the image, or is in the wrong coordinate frame |
| mask is empty | threshold too high for the lighting — try `--thr 0.5`; or the seam is outside your plate polygon |
| mask covers most of the plate | plate polygon too generous, or the scene is far from training conditions |
| fires on the workbench | your plate polygon includes non-plate area — the model was only ever trained inside the plate |
| everything fires at any threshold | pixel scale is wrong (§4) — resize so the seam is ~20–40 px wide |
