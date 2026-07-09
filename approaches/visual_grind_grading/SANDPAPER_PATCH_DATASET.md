# Sandpaper WTB Patch Dataset (real Ra ground truth)

A drop-in patch dataset that adapts the open **Sandpaper Wind-Turbine-Blade benchmark**
(Mendeley `hcgcnm269w`) into the grind patch schema (see
[WIDE_PATCH_DATASET.md](WIDE_PATCH_DATASET.md)). It exists to **validate the
contrastive / regression grinding-grader on data that has real roughness ground truth**
— the one thing the grind rosbags lack. It tests the *method*, not the grind surface
(see [Caveats](#caveats)).

> **One-line truth up front.** This is a *method validation* set. 7 sandpaper grits
> (P40 rough → P240 fine) photographed at 3 heights × 19 camera angles, tiled into
> 64×64 patches, labelled by grit ordinal, with a **per-grit** HIROX Ra attached.
> There is **no** image↔heightmap registration, so Ra is a per-grit material constant,
> not a per-patch field. P80 has no Ra CSV (NaN).

---

## 1. Files

| path | what |
|------|------|
| `sandpaper/sandpaper_patches_64.npz` | the dataset (drop-in schema, see §3) |
| `sandpaper/sandpaper_patches_64_stats.json` | counts per grit / angle / band, Ra coverage |
| `sandpaper/sp_common.py` | config: grit→ordinal, Ra, yellow/foam masks, angle/band recovery |
| `sandpaper/sp1_patchify_preview.py` | Phase-1 preview + interactive HTML (STOP GATE 1) |
| `sandpaper/sp2_build_npz.py` | Phase-2 materializer (produces the npz) |
| `sandpaper/sp3_verify.py` | drop-in + split-well-formedness check |
| `reports/sandpaper_patch_preview.html` | the visual gate viewer |

Raw source (read-only): `Sandpaper_data/Sandpaper/{Images,Microscopy Ground Truth}/`.

---

## 2. Load / usage

```python
import numpy as np
z = np.load("approaches/visual_grind_grading/sandpaper/sandpaper_patches_64.npz",
            allow_pickle=True)

# ----- exactly the grind schema (shared_grading.arr expects this) -----
def arr(z, region, keep=None):                 # region = "seam" (sample) | "plate" (foam)
    P = z[f"{region}_P"]; U = z[f"{region}_U"]
    X = (z[f"{region}_X"].astype(np.float32) / 255).transpose(0, 3, 1, 2)  # (N,3,64,64)
    if keep is not None:
        m = np.isin(P, list(keep)); P, U, X = P[m], U[m], X[m]
    return P, U, X

P, U, X = arr(z, "seam")     # P = grit ordinal 0..6, U = "<ord>_<image>", X in [0,1]
```

This is byte-for-byte the transform in `scripts/shared_grading.arr`. The encoder
(`shared_grading.Enc`) ends in `AdaptiveAvgPool2d(1)`, so the 64×64 patch size is a
**no-op change** vs the grind 20×41 band — the same SupCon (`p18/p23/p24`), RNC (`p25`)
and native-overlap regression (`p21/p22`) code runs unmodified once pointed at this npz.

> **Memory note.** `arr()` materialises **all** patches to float32
> (N×3×64×64×4 bytes ≈ N×49 KB). At ~15 K seam patches that is ~0.7 GB — fine. If you
> load seam **and** plate together, budget ~1 GB. (The full un-capped grid was 66 K
> patches / 3.2 GB and OOM'd a small box; `sp2` caps to `SEAM_CAP_PER_IMG` per image.)

---

## 3. Schema

Two regions, same keys as grind's `gather_early`:

| region | meaning | grind analog |
|--------|---------|--------------|
| `seam`  | sandpaper **sample** patch | seam ROI (the ground band) |
| `plate` | styrofoam **foam** control patch | bare-plate baseline (inert) |

Both regions carry these index-aligned arrays (`<region>_*`):

| key | dtype | meaning |
|-----|-------|---------|
| `_X` | uint8 `(N,64,64,3)` | patch, **BGR**, AREA-downsampled from a 256 px native tile; sample patches pass a purity gate (≥70 % yellow, < 3 % blue tape, < 5 % foam, not shadow/blown) |
| `_P` | int64 `(N,)` | **grit ordinal** 0..6 (the label & LOPO split key) |
| `_U` | str `(N,)` | unit id `"<ordinal>_<image_stem>"` (per-source-image group) |
| `_Ra` | float32 `(N,)` | **per-grit** Ra (µm), plane-detrended; **NaN for P80** |
| `_Sq` | float32 `(N,)` | per-grit RMS roughness Sq (µm); NaN for P80 |
| `_angle` | int8 `(N,)` | camera angle id **0..18** (arc position) |
| `_band` | int8 `(N,)` | height band id **0..2** (camera Z = 1000/1331/1631) |
| `_src` | str `(N,)` | source image filename (e.g. `image_05.JPG`) |
| `_grit` | str `(N,)` | grit name (`P40`..`P240`) |
| `_x`,`_y` | int32 `(N,)` | patch top-left in the **native** 8688×5792 source |
| `_isfoam` | bool `(N,)` | `False` for seam, `True` for plate |
| `meta` | str (json) | provenance: source, config, mappings, this polarity note |

Consumers that only know the grind schema read `seam_X/P/U` + `plate_X/P/U` and ignore
the rest. The extra arrays exist for the split conventions in §6.

---

## 4. Grit → ordinal (polarity matches grind)

```
P40 → 0   P60 → 1   P80 → 2   P100 → 3   P120 → 4   P180 → 5   P240 → 6
rough/coarse ─────────────────────────────────────────────► fine/smooth
```

**Higher ordinal = finer grit = smoother surface = "more ground".** This matches grind's
pass polarity (grind `pass 0` = roughest/least-ground → `pass 11` = smoothest/most-ground),
so a grader trained on grind passes and evaluated here keeps the same sign convention —
predicting a *higher* number means *smoother*. Do not flip it.

---

## 5. Ra ground truth (per-grit, NOT per-patch)

- Each grit ships **one** HIROX RH-2000 height map (`Microscopy Ground Truth/P*.csv`):
  a ~1.0 × ~10 mm strip at 1.09 µm/pxl of z-heights (µm).
- **No image↔heightmap registration exists** — it is a different instrument imaging a
  different, tiny physical patch, one scan per grit vs 57 DSLR photos, no fiducials, no
  shared frame, ~6× scale gap. So Ra **cannot** be localised to a photo patch.
- Therefore `Ra`/`Sq` are **per-grit constants broadcast to every patch of that grit**.
  Computed as plane-detrended `mean|z − plane|` (Ra) and `rms` (Sq); the plane fit
  removes sample tilt/form and leaves micro-roughness.

Per-grit Ra (µm), monotone with the ordinal (finer ⇒ lower Ra):

| grit | P40 | P60 | P80 | P100 | P120 | P180 | P240 |
|------|-----|-----|-----|------|------|------|------|
| ord  | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| Ra   | 87.7 | 60.0 | **NaN** | 52.4 | 32.6 | 19.0 | 19.5 |

- **P80 = NaN** (no CSV shipped). Not interpolated/fabricated — filter it out if your
  test needs Ra: `m = ~np.isnan(z["seam_Ra"])`.
- P180 (19.0) and P240 (19.5) are within noise of each other — Ra saturates at the fine
  end even though grit number keeps rising. The **ordinal** remains the clean label;
  treat Ra as an auxiliary continuous target, not the primary one.
- Use Ra for a **regression sanity check** (predict grit and correlate the predicted
  ordinal against per-grit Ra) — not as a per-patch continuous target (it is constant
  within a grit).

---

## 6. Split conventions

### (a) Leave-grit-out — ordinal generalization (MAIN test)

Hold out one entire grit, train on the other six, predict the held-out grit's ordinal,
Spearman ρ of predicted vs true over held-out grits. This is the direct analog of grind
**LOPO** (leave-one-pass-out) and the primary question: *does the learned texture ordering
generalize to an unseen roughness level?*

```python
P = z["seam_P"]
for q in sorted(set(P.tolist())):
    tr, te = (P != q), (P == q)      # train on 6 grits, test the 7th
```

### (b) Leave-angle-out — nuisance invariance (the confound test with ground truth)

Hold out **camera angles**, keep all grits in both splits. Train on angles `{0..k}`,
test on `{k+1..18}`. Same grit appears at train and test angles, so a grader that has
merely memorised per-angle lighting/foreshortening (the sandpaper analog of grind's
per-session exposure confound) **fails**, while one that reads true texture passes.

```python
ang = z["seam_angle"]
train = np.isin(ang, range(0, 13))   # angles 0..12
test  = np.isin(ang, range(13, 19))  # angles 13..18, all 7 grits present in both
```

This is exactly the test grind could **never** run (grind had 1 session per pass, so
"more ground" and "later session" were inseparable). Here roughness is fixed per grit
while the nuisance (angle, height band) varies independently — a real invariance probe.
For a stronger version, also split on `band` (train bands {0,1}, test band {2}).

> `angle`/`band` are recovered from `P80/180DegreePositions Initial.csv` (the only
> position table shipped), applied to all grits — the capture rig is standardized
> (3 bands × 19 angles, semicircle) [INFERRED: identical `image_NN` ordering across
> grits]. `image_57` (present only in the 57-image grits, absent from the table) is
> assigned band 2 / angle 18 [INFERRED].

### Foam control (`plate`)

`plate` patches are styrofoam foam (`is_foam=True`). Use them like grind's plate baseline:
grade them too; if the inert foam orders grits as well as the sandpaper, your "signal" is
nuisance. **But** foam is a **weak/easy negative** — it is a different *material*, so a
color/texture detector separates foam from sandpaper trivially. **The hard nuisance test
is within-grit camera-angle variation (§6b), not foam-vs-sample.** Do not report passing
the foam control as evidence of invariance.

---

## 7. Dataset stats

From 397 source images (7 grits × 57, minus 1 each for P80/P240). Patch grid: 256 px
native tile, stride 384, capped `SEAM_CAP_PER_IMG=40` / `FOAM_CAP_PER_IMG=8` per image.

- **seam (sample): 15 880 patches** · **plate (foam): 2 935** · npz **142.5 MB**.
- Per grit (seam): P40 2280 · P60 2280 · P80 2240 · P100 2280 · P120 2280 · P180 2280 · P240 2240.
- Per camera angle (seam): 840 each for angles 0–17, **760** for angle 18 (missing on the
  56-image grits) — near-perfectly balanced for leave-angle-out.
- Per height band (seam): band0 5320 · band1 5320 · band2 5240.
- Ra coverage: **6/7 grits** (P80 NaN); Ra range 19.0–87.7 µm.
- LOPO folds: ~13.6 K train / ~2.24–2.28 K test each. Leave-angle-out (0–12 / 13–18):
  10 920 train / 4 960 test, all 7 grits in both splits.

Regenerate: `nice -n 10 .venv/bin/python approaches/visual_grind_grading/sandpaper/sp2_build_npz.py`
then `sp3_verify.py`. Live numbers in `sandpaper/sandpaper_patches_64_stats.json`.

---

## Caveats

1. **Domain gap: sandpaper ≠ ground metal.** These are yellow aluminum-oxide sandpaper
   sheets on a styrofoam blade, not a ground steel seam. This set validates that a
   grading **method** can read a monotone roughness axis from image texture with real Ra;
   it says nothing about the grind *surface* itself. A method that works here still has
   to be re-proven on grind data.
2. **Resolution mismatch (transfer risk).** Patches are stored **64×64**, AREA-downsampled
   from 256 px native crops of a 50 MP DSLR photo — the fine grits already lose micro-
   texture at 20×41 (why we did not use the grind band size; see the preview's "schema
   shape" strip). Real grind seam patches come from a **1280×720** frame (the seam ROI is
   ~41 px wide), i.e. **much lower** effective resolution. A grader that needs 64×64 detail
   to separate grits may **transfer harder** to the coarse grind seam. Treat a good score
   here as necessary, not sufficient.
3. **Ra is per-grit, saturates fine.** No per-patch Ra (no registration); P80 missing;
   P180≈P240. Use the ordinal as the label; Ra is an auxiliary check.
4. **Grid patches are correlated.** Multiple patches come from one image (one angle); they
   are not independent. Always split by grit or by angle (§6), never by random patch —
   random splits leak per-image appearance into train+test (the same lesson as grind's
   `p12`).
5. **Angle/band are [INFERRED]** from a single position table (§6b). If a per-grit rig
   difference existed, angle ids could be mislabelled; the standardized protocol makes
   this unlikely but it is not independently verified per grit.
