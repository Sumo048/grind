# Wide-Patch Grading Dataset (ROI-width bands, all 12 passes)

This document describes the dataset used by the **wide-patch** grinding-grading
experiments (`p16_wide_patches.py`, `p16b_dense_wide.py`, `p17_show_wide_patches.py`):
where the raw data lives, how the wide (≈ROI-width) seam patches are extracted, and
how to run the grading tests (early passes 0–5 only, late 6–11, or all 12).

> **One-line truth up front.** The hypothesis this dataset tests — *that the wide
> seam patch's appearance encodes how much the surface has been ground* — came out
> **RED** (not supported). The dataset is still fully documented here so the tests
> are reproducible and so a future re-collection can reuse the same pipeline. See
> [§7 Caveats](#7-caveats--known-confounds) for why.

---

## 1. What the data is

- **Modality:** color camera stream `/cam_watch/color/image_raw` (RGB, 1280×720),
  sparse (~1 fps, 6–95 frames per session).
- **Task framing:** 12 grinding passes, ordinal. `pass 0` = roughest / least ground →
  `pass 11` = smoothest / most ground. We grade a fixed surface patch (the **seam ROI**)
  by *rank* across passes (Spearman / Kendall), never calibrated microns, never R².
- **One session per pass.** Each pass is a separate rosbag recording. This is the
  structural fact that dominates everything (see [§7](#7-caveats--known-confounds)).

### Pass → session (rosbag) map

All bags live under the **read-only** `rosbags/` directory at repo root.

| pass | session (rosbag dir)        | regime          |
|------|-----------------------------|-----------------|
| 00   | `grinding_20260605_154259`  | early (neutral) |
| 01   | `grinding_20260605_154537`  | early (neutral) |
| 02   | `grinding_20260605_154637`  | early (neutral) |
| 03   | `grinding_20260605_154810`  | early (neutral) |
| 04   | `grinding_20260605_154911`  | early (neutral) |
| 05   | `grinding_20260605_155106`  | early (neutral) |
| 06   | `grinding_20260605_155454`  | late (blue LED) |
| 07   | `grinding_20260605_155649`  | late (blue LED) |
| 08   | `grinding_20260605_155816`  | late (blue LED) |
| 09   | `grinding_20260605_155855`  | late (blue LED) |
| 10   | `grinding_20260605_160002`  | late (blue LED) |
| 11   | `grinding_20260605_160103`  | late (blue LED) |

Mapping source: `data/processed/02_build_summary.json` (read-only). The bag
`grinding_20260605_150232` is **not** a grinding pass (setup/other) and is excluded.

**Regime split matters.** Passes 0–5 are lit with neutral light and use one grinder;
at pass 6 the lighting turns blue (grinder LED) *and* the equipment changes. So "all
12" mixes a hard lighting/equipment step that is perfectly correlated with pass index.
Always read the within-regime (0–5 and 6–11) numbers, not just all-12.

---

## 2. Two data tiers (which frames feed the patches)

There are two ways frames are sourced. Both are used; they answer different questions.

### Tier A — `frames_endsel/` (1 clean frame per pass, **all 12 passes**)

- Location: `approaches/visual_grind_grading/outputs/frames_endsel/`
- 12 JPGs, one per pass, hand/heuristic-picked **grinder-cleared end frame** where the
  plate surface is visible (last 1–2 frames of each session). Filenames encode the
  source frame index, e.g. `pass_00_f85.jpg`, `pass_05_f0.jpg`, `pass_11_f21.jpg`.
- This is the **only** tier that covers passes 6–11 (late passes are continuously
  occluded by the grinder; the end frame is the one clean look).
- **Sample size = 1 frame/pass → n=6 per regime, n=12 all.** Good for eyeballing and
  for the all-12 view, but far too small for a trustworthy correlation (see the
  small-sample mirage in [§7](#7-caveats--known-confounds)).
- Used by: `p16_wide_patches.py`, `p17_show_wide_patches.py`.

### Tier B — dense clean frames (gathered live from rosbags, **passes 0–5 only**)

- Not stored as files; gathered at run time from `rosbags/` via `read_images(...)`
  and filtered by a strict whole-plate cleanliness gate (`p13_clean_grade.clean_metrics`:
  spark < 0.003, glow < 0.03, dark < 0.06 over the plate polygon).
- **Clean-frame counts** (this is the hard ceiling on dense sampling):

  | pass | 0  | 1 | 2  | 3 | 4  | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
  |------|----|---|----|---|----|---|---|---|---|---|----|----|
  | clean| 35 | 9 | 15 | 5 | 25 | 6 | 0 | 0 | 0 | 0 | 0  | 0  |

- **Passes 6–11 have ZERO clean frames** — the grinder is in-frame every frame. So
  dense clean grading is **only possible for passes 0–5** (≈95 frames total).
- Used by: `p16b_dense_wide.py` (the decisive check).

> **Rule of thumb:** any *all-12* result must come from Tier A (1 frame/pass, weak).
> Any *dense / trustworthy* result is Tier B and therefore **0–5 only**. There is no
> dense, clean, all-12 option in this frozen data.

---

## 3. ROI geometry (where the wide patch comes from)

Annotations: `approaches/visual_grind_grading/outputs/seam_poly.json`

```json
{
  "roi":   [[601,413],[622,412],[620,517],[582,518]],
  "plate": [[531,413],[696,412],[712,517],[500,518]]
}
```

- `roi` = the seam quad (the ground band). Bounding box ≈ **41 px wide × 104 px tall**,
  centered at `x ≈ 602`. `SEAM_CX = bbox.x + bbox.w//2`, `ROI_W = bbox.w ≈ 41`.
- `plate` = the whole plate trapezoid (x 500–712). Used to place the **confound
  baseline** band on bare plate (same material, same lighting, NOT ground).
- Plate assumed fixed in the frame across all passes, so the same pixel box is the
  seam in every pass.

### Wide-band extraction (the "as wide as the ROI" patch)

A wide patch is a horizontal band spanning the full seam width, tiled down the seam
length. From `bands(bgr, cx, W)`:

- `W` = band width. Wide-patch widths swept: `{12 (sliver), 41 (=ROI), 60, 80}`.
- `H = 24` px band height, `YSTRIDE = 14` px (bands overlap down the seam).
- Bands run `y` from `ROI.y0` to `ROI.y1 - H`, giving ~6 bands per frame.
- **Seam band:** `cx = SEAM_CX` (≈602).
- **Plate (baseline) band:** `cx = SEAM_CX + PLATE_DX`, `PLATE_DX = 110` → lands on bare
  plate, off the seam, same width/height. This is the confound control.

So each frame yields ~6 seam bands and ~6 matched plate bands, each ≈ `W×24`.

---

## 4. Features (what the model reads)

Two feature paths, both run on every band:

1. **Hand texture features** — `p0_confound_v2.patch_features(band)` returns an
   11-dim vector; grading uses the **texture subset** `TEX_IDX = [3..10]`:
   - 3 normalized-gray std, 4 Laplacian-variance sharpness, 5 Sobel gradient energy,
     6 GLCM contrast, 7 GLCM homogeneity, 8 GLCM energy, 9 entropy, 10 raw gray std.
   - Color means (idx 0–2 = mean B,G,R) are deliberately **excluded** from grading —
     color is the lighting confound, not grinding.
   - Per-frame the band features are mean-pooled before the ridge fit.

2. **CNN regressor** — `p11_grade_early.Reg` (small conv net with
   `AdaptiveAvgPool2d`, so variable band size is fine). Input is
   `p11.illum_norm(band)` = per-patch, per-channel z-normalization (kills global
   brightness/white-balance), band resized to a fixed `H×W` (e.g. 64×24) tensor.

---

## 5. Grading protocol (how a test is run)

- **Split = Leave-One-Pass-Out (LOPO).** Hold out one entire pass, train on the rest,
  predict the held-out pass, repeat. **Never** random patch/block splits — those leak
  session appearance into train+test and inflate the score (verified in `p12`).
- **Unit = frame.** Bands → features → mean-pool per frame → ridge (hand) or CNN
  regression to pass index → Spearman ρ of predicted vs true pass over the held-out
  frames/passes.
- **Always grade the plate baseline too.** Report `seam ρ` **and** `plate ρ` on the
  same frames. If the inert plate orders the passes as well as (or better than) the
  seam, the "signal" is session nuisance (exposure/WB drift), not grinding.
- **Permutation test** (`perm_p`): with only 6 passes, permute the 6 pass labels over
  all `6! = 720` assignments; p = fraction of permutations whose ρ ≥ observed.
- **Metric:** Spearman / Kendall rank agreement only. No R².

### Test groups

| group       | passes | data tier available     | what it isolates                          |
|-------------|--------|--------------------------|-------------------------------------------|
| `early(0-5)`| 0–5    | A (n=6) **or** B (dense) | neutral light, one grinder → cleanest test |
| `late(6-11)`| 6–11   | A only (n=6)             | blue regime; **no dense clean frames**     |
| `all(0-11)` | 0–11   | A only (n=12)            | includes the pass-6 lighting/equip step    |

> The honest, decisive test is **`early(0-5)` on Tier B (dense)**. Everything else is
> either tiny (n=6/12) or dominated by the pass-6 step.

---

## 6. How to run

All scripts use the project venv. From repo root `/home/soumojit/grind`:

```bash
# Wide patches on the 12 clean end frames (Tier A, n=6/12). Sweeps widths {12,41,60,80},
# reports seam vs plate hand-texture + CNN for early / late / all.
.venv/bin/python approaches/visual_grind_grading/scripts/p16_wide_patches.py
#   -> outputs/p16_wide_results.json

# DECISIVE: wide patches + DENSE clean sampling (Tier B, passes 0-5, ~95 frames).
# Widths {41, 60}, LOPO frame ridge + CNN, seam vs plate, permutation p.
.venv/bin/python approaches/visual_grind_grading/scripts/p16b_dense_wide.py
#   -> outputs/p16b_dense_wide_results.json

# Visual inspection sheets of the wide bands per pass (no model).
.venv/bin/python approaches/visual_grind_grading/scripts/p17_show_wide_patches.py
#   -> outputs/p17_wide_by_pass.png, p17_wide_same_spot.png, p17_wide_mean.png
```

### Knobs (edit at the top of the scripts)

- `WIDTHS` — patch widths to sweep (`p16`: `[12, ROI_W, 60, 80]`; `p16b`: `[ROI_W, 60]`).
- `H`, `YSTRIDE` — band height / tiling stride (24 / 14).
- `PLATE_DX` — plate-baseline horizontal offset (110 px). Increase to move the baseline
  band further onto bare plate.
- `groups` (in `p16`) — `{all, early(0-5), late(6-11)}` selection sets.
- Clean gate thresholds — in `p13_clean_grade.clean_metrics` (spark/glow/dark cutoffs);
  loosening them adds frames but admits grinder contamination.

### To test only passes 0–5

- `p16b_dense_wide.py` already restricts to 0–5 (loops `range(6)`), because 6–11 have no
  clean frames. Run it as-is for the dense early-only test.
- In `p16_wide_patches.py`, read the `early(0-5)` rows of the printed table /
  `p16_wide_results.json` (it computes all three groups in one run).

### To test all passes (0–11)

- Use `p16_wide_patches.py` and read the `all` rows. Note this is Tier A (1 frame/pass)
  and the `all` correlation is dominated by the pass-6 neutral→blue step, **not**
  progressive grinding. Treat a high all-12 ρ as a regime detector, not a grader.

---

## 7. Caveats — known confounds

These are the reasons the wide-patch hypothesis is RED. Read before trusting any number.

1. **1 session per pass = the fatal confound.** Grinding amount is perfectly confounded
   with per-session appearance (exposure, white balance, sensor drift). Sessions are
   time-ordered, so that drift correlates with pass index. No model can separate
   "more ground" from "later session" in this data.

2. **Small-sample mirage.** Every methodological tweak (clean-only frames, wide patches)
   produces an apparent seam signal at **n=6** (1 frame/pass) that **evaporates under
   dense sampling + the plate baseline**. Concretely for wide patches:

   | setting (W=41/ROI) | seam | plate (inert baseline) | verdict |
   |--------------------|------|------------------------|---------|
   | Tier A, n=6, CNN early | **+0.83** | ~0.03 | looks real… |
   | Tier B, dense, hand early | **−0.142** (perm p=0.172) | −0.702 | collapses |
   | Tier B, dense, CNN early  | +0.543 | −0.429 | inconsistent w/ hand |
   | Tier B, dense W=60, CNN   | +0.714 | **+0.600** | plate nearly matches → exposure drift |

   Hand-features and CNN **disagree on identical dense data** (−0.14 vs +0.71) → no
   robust signal; the CNN is reading per-session exposure drift that is present on the
   inert plate too.

3. **Late passes have no clean frames.** Passes 6–11 are grinder-occluded every frame,
   so dense/clean grading is impossible there. Any all-12 result rests on 1 frame each
   for the late passes.

4. **The pass-6 step.** Neutral→blue lighting + equipment change at pass 6 is correlated
   with pass index. A model can score high on "all 12" just by detecting that step.
   This is why within-regime (0–5, 6–11) numbers are the ones that matter.

**Net:** patch width is **not** the bottleneck — wider patches did show the full seam
cross-section (the sliver was genuinely too thin), but the improvement is the
small-sample mirage above. The bottleneck is **session count**. A rescue needs
re-collection with **≥ several independent sessions per grinding level** (so positives
span different sessions), exposure/WB locked, constant light (no blue LED), a single
grinder, and a guaranteed grinder-lifted clean frame per pass.

---

## 8. File index

| path | what |
|------|------|
| `rosbags/grinding_2026*` | raw bags, one per pass (read-only). See §1 map. |
| `data/processed/02_build_summary.json` | pass→session map + per-pass stats (read-only). |
| `outputs/seam_poly.json` | seam ROI + plate polygons. |
| `outputs/frames_endsel/pass_NN_fK.jpg` | Tier A: 1 clean end frame per pass (all 12). |
| `scripts/p16_wide_patches.py` | wide patches, Tier A, width sweep, early/late/all. |
| `scripts/p16b_dense_wide.py` | wide patches, Tier B dense, passes 0–5, decisive. |
| `scripts/p17_show_wide_patches.py` | wide-band visualization sheets. |
| `scripts/p0_confound_v2.py` | `patch_features` / `TEX_IDX` hand features. |
| `scripts/p11_grade_early.py` | `Reg` CNN regressor + `illum_norm`. |
| `scripts/p13_clean_grade.py` | clean-frame gate (`clean_metrics`) + counts. |
| `outputs/p16_wide_results.json` | Tier A results. |
| `outputs/p16b_dense_wide_results.json` | Tier B dense results (decisive). |
| `outputs/p17_wide_*.png` | inspection sheets. |
| `reports/p16_wide_patches.md` | written verdict for the wide-patch test. |
