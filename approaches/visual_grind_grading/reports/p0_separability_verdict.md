# Phase 0 — Separability / Confound Gate — VERDICT: **RED (confounded)**

> **Update 2026-06-29 (after review): the surface IS observable for all 12 passes**
> via the grinder-clearing END frame of each pass (the first pass over the bags
> picked min-blue-glow frames, which buried the blue-tinted but plate-visible end
> frames of passes 6–11). Re-run on the corrected end-frame set — see
> "Corrected analysis" at the bottom. The verdict stays **RED**, now on stronger
> evidence: even with the surface visible for every pass, the cross-pass signal is
> the neutral→blue lighting/equipment step at pass 6, not grinding. The original
> "surface unobservable" sections below are kept for the record but superseded by
> the corrected analysis.

Hypothesis under test: a surface patch's color/IR appearance encodes how much it
has been ground, so pass index (0 = roughest … 11 = smoothest) is recoverable as
an ordinal label. Phase 0 asks, before any model: is pass index readable from
image patches, **and is that signal surface state or session/process nuisance?**

**STOP GATE. Read this before any training. Conclusion: do not proceed to a model
on this frame set as specified.** Reasoning + evidence below.

## Data source used

- Stream: **color** `/cam_watch/color/image_raw`, 1280×720 rgb8, ~1 fps, 6–95
  frames per session (chosen over IR: IR sensors saturate on grinding sparks and
  are not L/R synced — reports/02_extraction.md §6; color shows the plate).
- One representative frame per pass, chosen as the **least grinder-occluded**
  frame (min blue-glow coverage in the plate ROI; `p0_select_frames.py`).
- Pass→session map and order from the frozen `02_build_summary.json`
  (pass_00 = 154259 … pass_11 = 160103, the 12 usable sessions in start-time order).

## Finding 1 — the clean grind surface is **only observable for passes 0–2**

Per-frame blue-glow coverage of the plate ROI across every recorded color frame:

| pass | min glow frac | clean (grinder-lifted) frame exists? |
|------|---------------|--------------------------------------|
| 00   | 0.00 | yes (plate visible in ~99% of frames) |
| 01–02| 0.00 | yes |
| 03–05| ~0.00 but disc enters ROI / near-aborted | partial (disc in frame, sparks) |
| 06   | 0.46 | **no — every frame is mid-grind** |
| 07–11| 0.46–0.49 | **no — every frame is mid-grind, incl. first & last** |

The camera's recording window for the **later** sessions coincides entirely with
**active grinding**: a glowing blue grinder disc + spark shower sits over the
plate in *all* recorded frames (verified on first, last, min, max of each
session, `p0_extract_frames.py`/glow trajectory). There is **no unoccluded view
of the ground surface for passes 6–11**. So the cumulative-grinding surface state
— the thing the hypothesis is about — is **not observable** for half the ordinal
range. See `outputs/p0_selected_roi_sheet.png` and `outputs/early_rois` contact
sheets: passes 0–2 show bare steel + a horizontal grind seam; passes 6–11 show
the glowing tool and sparks, not the surface.

## Finding 2 — the strip's pass-separability is a **process/occlusion step, not surface**

Per-pass mean colour of the plate ROI (`outputs/p0_confound_colordrift.png`):
the strip's blue/green channel **jumps as a step at pass 6** (B: ~120 → ~210),
exactly where the blue-glow disc enters the ROI. It is **not** a gradual surface
trend; it is the binary "grinder actively glow-grinding in frame" state turning
on. That state is a recording/process artifact perfectly correlated with pass
index, not cumulative material removal.

## Finding 3 — bare un-ground table predicts pass index **nearly as well as the strip**

Leave-one-pass-out (LOPO) ridge on simple patch features (per-channel mean/std,
Laplacian-variance sharpness, Sobel gradient energy, GLCM contrast/homogeneity,
entropy), Spearman of predicted vs true pass on held-out passes
(`p0_confound.py`):

| ROI | n patches | LOPO ρ (patch) | LOPO ρ (pass-median) | best single feature ρ |
|-----|-----------|----------------|----------------------|------------------------|
| **strip_plate**   | 540 | +0.67 | **+0.63** | 0.87 |
| bg_table_bottom   | 384 | +0.45 | +0.60 | 0.76 |
| bg_table_left     | 576 | +0.52 | +0.57 | 0.80 |
| bg_table_right    | 576 | +0.44 | +0.53 | 0.62 |

The background ROIs are **pure perforated steel table** — physically identical
across all 12 sessions (`outputs/p0_roi_overlay.png`). Their only cross-pass
variation is session nuisance (exposure / white balance / camera / lighting drift
over the time-ordered sessions). They predict pass index at ρ ≈ 0.53–0.60 — i.e.
**bare un-ground background separates passes almost as well as the plate (0.63).**
Per the gate's own criterion ("if bare background predicts pass index as well as
the grind strip, the signal is session nuisance, NOT grinding"), this is the
confound signature. The strip's small excess over background is fully explained
by Finding 2 (the glow/spark process step), not by surface grinding.

## Verdict

**RED.** Pass index *is* readable from the images, but the readable signal is
(a) the binary grinder-glow **occlusion/process** state (step at pass 6) and
(b) global **session nuisance** that a bare un-ground steel table carries just as
strongly. The **surface itself is unobservable for passes 6–11**, so the
hypothesis cannot even be fairly tested across the ordinal range on this frame
set. By the separability number alone (strip 0.63 ≈ background 0.60) this is at
best YELLOW/confounded; the mechanism evidence (occlusion step + half the passes
have no surface view) makes it RED in substance.

**Do not train a model on these representative frames** — it would learn the
session/process, not the grinding (exactly the failure the brief's MUST-PASS
confound control forbids).

## What could rescue the visual hypothesis (out of scope for this frozen data)

1. **Re-collected frames with the grinder lifted at the end of every pass**, all
   12 passes, fixed exposure/white-balance locked, constant lighting (kill the
   blue work-LED for the capture frame). Then the surface is observable for all
   passes and the session-nuisance confound is controlled.
2. Only passes **0–2** have clean surface here and do show a plausible
   oxide→bright-ground-seam progression — but 3 points at the rough end is not an
   ordinal test, and it is not separable from white balance with this data.

Inputs were frozen and read-only; everything above is reproducible from
`approaches/visual_grind_grading/scripts/p0_*.py`. [INFERRED] tags: plate ROI box,
glow heuristic, patch size/stride, feature set — all documented in the scripts.

---

## Corrected analysis (2026-06-29) — end-frame selection, surface observable for all 12

The grinder retracts in the **final 1–2 frames** of every pass, including
6–11; those frames show the plate (blue-tinted under the grinder LED, but
visible). `p0_endframe_compare.py` selects the grinder-clearing end frame per
pass (`outputs/p0_endframe_compare.png`, `outputs/frames_endsel/`). By eye there
is a plausible progression — passes 0–5 orange oxide + raised weld seam, passes
6–11 cleaner/smoother/flatter seam — i.e. exactly what grinding would do. But
passes 0–5 are **neutral-lit** and passes 6–11 are **blue-lit** (grinder LED on),
so "cleaner" is confounded with "blue light suppresses orange oxide."

**Confound gate on the corrected frames** (`p0_confound_v2.py`, LOPO ridge,
Spearman of patch-level pred vs true pass; strip plate ROI vs three pure-table
background ROIs; three feature sets):

| ROI | color ρ | texture ρ (illum-robust) | full ρ |
|-----|---------|--------------------------|--------|
| **strip_plate**   | +0.65 | **+0.33** | +0.68 |
| bg_table_bottom   | +0.51 | −0.24 | +0.51 |
| bg_table_left     | +0.19 | +0.17 | +0.30 |
| bg_table_right    | +0.18 | −0.35 | +0.22 |

Color separability is confounded (bare table separates by colour too — the blue
step). Texture-only gave the strip a modest edge (+0.33 vs ~0), which *looked*
like a faint real surface signal — so we ran the decisive test.

**Decisive: monotonicity WITHIN each constant-illumination group**
(`p0_within_regime.py`). A real grinding progression must trend inside passes
0–5 and inside passes 6–11, not just jump between them:

| ROI | early(0–5) texture ρ | late(6–11) texture ρ | all(0–11) texture ρ |
|-----|----------------------|----------------------|---------------------|
| **strip_plate**   | **−0.67** | **−0.74** | +0.33 |
| bg_table_bottom   | −0.89 | −0.93 | — |
| bg_table_left     | −0.74 | −0.81 | — |
| bg_table_right    | −0.90 | −0.98 | — |

Within a fixed lighting regime the strip texture does **not** order by pass
(LOPO ρ strongly negative — no learnable monotonic trend) and is **no different
from bare table**. The strip's only positive number (+0.33 over all 12) comes
entirely from the neutral→blue **step at pass 6**. So the corrected analysis
reaches the same verdict by a sharper route: **the cross-pass appearance signal,
including illumination-robust texture, is the pass-6 lighting/equipment change,
not cumulative grinding. RED — confounded.**

Note also a visible **equipment/process change at the 5→6 boundary**: passes 0–5
use a green angle-grinder that lifts/rests (no glow); passes 6–11 a blue-glowing
grinder that stays planted and sparks continuously. This is a hard confound
perfectly correlated with pass index, independent of any surface effect.

Rescue still requires re-collection with **locked exposure/white-balance, constant
illumination (no blue LED), a single grinder, and a grinder-lifted clean surface
frame per pass** — then re-run this exact gate. Reproduce: `p0_endframe_compare.py`,
`p0_confound_v2.py`, `p0_within_regime.py`.
