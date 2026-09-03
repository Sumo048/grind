# visual_grind_grading

Tests whether the **color/IR image appearance** of the workpiece encodes
cumulative grinding, so pass index (0 = roughest … 11 = smoothest) is recoverable
as an **ordinal** label (rank, not calibrated microns). Evaluated as rank
agreement, never R² vs a physical truth.

Inputs are frozen/read-only: `rosbags/`, `src/grind/`, `data/processed/`,
`approaches/thermal_extrinsics/outputs/`. This approach writes only under its own
directory. External issues logged to `reports/shared_layer_issues.md`.

## Status: Phases 0→4 complete — verdict **RED (hypothesis not supported)**

The clean constant-light test (Phase 4) settled it: see
`reports/p4_constant_light_negative.md`. Restricting to passes 0-5 (no pass-6
lighting/equipment confound) and sampling densely, **no approach (hand features,
small/deep CNN, SimCLR contrastive) orders the seam by pass better than inert
table** — the bare table out-scores the seam under the CNNs (+0.65 vs +0.02), and
nothing is monotonic. The earlier faint within-early signal (+0.30) was a
small-sample artifact that vanished with more frames (hand-texture flipped
+0.11→−0.50). Root cause firmly established: **1 session per pass** → time-ordered
per-session exposure/WB nuisance is inseparable from grinding and dominates. The
detail below traces the YELLOW way-points that Phase 4 overturned.


Reports: `reports/p0_separability_verdict.md` (Phase 0/1 + corrected end-frame
analysis), `reports/p2_model_results.md` (Phase 2 CNN). Journey:
- **Surface IS observable for all 12 passes** via the grinder-clearing end frame
  (initial min-blue-glow pick wrongly buried blue-tinted late frames).
- Hard confounds: a neutral→blue **lighting** change and a green→blue-glow
  **equipment** change at the pass-5→6 boundary, perfectly correlated with pass.
- Phase 0/1: by colour, a bare table separates passes about as well as the plate;
  **within each constant-illumination regime** the coarse plate texture does not
  order by pass. A user-picked tight **seam ROI** + multiple frames/pass surfaced
  a faint seam-specific, illumination-robust ordering significant vs a same-shape
  table baseline (perm p=0.039/0.011) but **non-monotonic**.
- Phase 2 (small leakage-safe ordinal CNN, leave-one-pass-out + leave-block-out,
  vs table baseline): on illumination-normalized input the CNN reads the seam
  better than hand-features **in the neutral early passes** (frame ρ +0.30 vs
  table −0.53; hand-feature was +0.11). But its strong all-12 ρ (+0.75) is the
  **pass-6 regime step**, not a grinding ladder, and the blue-lit late passes
  yield ~0 (ρ +0.09).

- Phase 3 (`reports/p3_squeeze_deep_contrastive.md`): pushed harder — seam
  geometry/specular features, a deeper/longer CNN, and SimCLR contrastive (GPU).
  None unlocked a robust signal: specular features make the bare table order too
  (confound), a deeper net raised the table nuisance baseline as much as the seam
  (margin collapsed) and amplified the all-12 regime confound, and SimCLR's
  illumination invariance erased the within-regime seam signal. A faint
  seam-specific texture cue survives (beats the table noise-floor in most settings)
  but is weak, non-monotonic, and illumination-fragile.

→ A real but faint visual grinding cue exists (seam carries something the inert
table does not), readable weakly by a model — but it is too weak / non-monotonic /
illumination-fragile to grade cumulative grinding, and every method's *strong*
number is the pass-6 lighting/equipment confound. Root limiter: **1 session per
pass** + the pass-6 lighting/equipment change. A clean test needs re-collection
(locked exposure/WB, constant light, single grinder, grinder-lifted surface frame
per pass).

## Side result that DID work — the ROI detector

The grading hypothesis is RED, but the seam **localiser** built along the way
works and is deployed: a 24 k-parameter CNN that masks which blocks of the plate
are seam (F1 0.70, robust across the neutral→blue lighting change).

- **[`MASK_DETECT.md`](MASK_DETECT.md)** — how to set it up and run it on an image.
- **[`ROI_DETECTOR.md`](ROI_DETECTOR.md)** — what it is: weights, lineage, figures,
  provenance (reports `p6`–`p8`).

Detecting *where* to grind is a different, easier question than grading *how much*
has been ground.

## Registration mode

METRIC mode requires `approaches/thermal_extrinsics/outputs/color_extrinsics.yaml`,
which **does not exist** (that dir is empty). The validated color extrinsics noted
in `shared_layer_issues.md` #4 (2026-06-23) live in `approaches/ar_planner`, not at
the contracted path, and are outside this approach's frozen-read set. Phase 0 needs
no registration; the question is moot unless a future phase is authorized.

## Scripts (run from repo root with `.venv/bin/python`, `nice -n 10`)

- `p0_extract_frames.py` — first/last-K color frames per pass → `outputs/frames_raw/`.
- `p0_contact_sheet.py`  — first vs last contact sheets (`outputs/p0_sheet_*.png`).
- `p0_select_frames.py`  — least-occluded frame per pass → `outputs/frames_selected/`,
  `outputs/p0_selected_roi_sheet.png`, `outputs/p0_selected_frames.json`.
- `p0_confound.py`       — strip vs pure-background LOPO rank test →
  `outputs/p0_confound_results.json`, `outputs/p0_roi_overlay.png`.
- `p0_plot.py`           — per-pass strip-vs-background colour drift →
  `outputs/p0_confound_colordrift.png`.
