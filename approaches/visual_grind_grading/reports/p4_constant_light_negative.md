# Phase 4 — constant-light subset (passes 0-5) — VERDICT: NEGATIVE (no seam-specific signal)

The pass-6 neutral→blue lighting + equipment change was the dominant confound. To
remove it entirely, restrict to **passes 0-5** (all neutral-lit, green grinder) and
ask cleanly: does the seam order by pass? This is the best-case test — same
lighting, the user's hand-picked seam ROI, and dense sampling.

## Data
Dense early crops (`p4_extract_early.py`): all 0-5 frames are seam-visible
(usable frames: pass_00=95, 01=18, 02=51, 03=43, 04=78, 05=6), capped at 60/pass,
12 overlapping 90×90 blocks/frame → 2856 patches. (pass_05 stays thin at 72
patches — the near-aborted outlier, issue #7.)

## Result — LOPO (6-fold), frame-unit Spearman, seam vs same-shape table

| approach | seam ρ | table ρ | margin (seam−table) | seam perm p |
|----------|--------|---------|---------------------|-------------|
| hand texture | −0.50 | −0.90 | +0.40 | 0.078 (n.s.) |
| hand geom    | −0.45 | −0.73 | +0.28 | 0.047 |
| small CNN    | +0.02 | **+0.65** | **−0.63** | — |
| deep CNN     | +0.07 | **+0.64** | **−0.56** | — |
| SimCLR       | −0.18 | −0.26 | +0.09 | — |

(`outputs/p4_early_monotonicity.png`: all curves jagged, non-monotonic.)

## Reading
- **The earlier within-early "signal" was a small-sample artifact.** With 24
  frames/pass (Phase 1/2) hand-texture seam ρ was +0.11 and small-CNN +0.30; with
  60 frames/pass it flips to **−0.50** / **+0.02**. More (better) samples → the
  apparent ordering disappears. Permutation p is non-significant (0.078).
- **The bare table now out-scores the seam** under both CNNs (+0.65 vs +0.02). The
  0-5 sessions are time-ordered, so exposure / white-balance drift monotonically;
  that per-session nuisance lives on the inert table too, and the CNN reads it. The
  seam carries **no grinding signal beyond** this session nuisance — it is in fact
  *less* session-orderable than bare table (its grinding variation adds noise).
- **No monotonicity** for any approach over passes 0-5.

## Verdict: the visual grinding-grading hypothesis is **NOT supported** (RED)

Even in the cleanest possible setting (constant lighting, hand-picked seam ROI,
dense sampling, five model families incl. a contrastive one), the seam does not
order by cumulative grinding any better than inert background, and not
monotonically. Combined with: specular features letting the table win (Phase 3),
SimCLR illumination-invariance erasing the signal (Phase 3), and the all-12 numbers
being the pass-6 confound — the conclusion is that **the colour-image appearance of
this seam does not encode a gradable cumulative-grinding signal separable from
session nuisance on this data.**

The faint cross-pass effects seen earlier were (a) the pass-6 lighting/equipment
step and (b) time-ordered per-session exposure drift — both nuisance. Root limiter
unchanged and now firmly established: **1 session per pass**, so per-session
nuisance is inseparable from grinding, and it dominates any true surface signal.

Rescue requires re-collection: ≥several sessions per grinding level (break the
1-session-per-pass confound), locked exposure/white-balance, constant illumination,
single grinder, grinder-lifted clean surface frame per pass.

Reproduce: `p4_extract_early.py`, `p4_compare.py`. Results:
`outputs/p4_early_results.json`, `outputs/p4_early_monotonicity.png`.

## Follow-ups (separability lens + confound-adjustment), gray 0-5

`p6_gray_only.py`:
- Random-split 6-way 1-NN classification (leaky — same session train+test):
  **seam 0.49 vs table 0.33** (chance 0.17). The seam IS more separable than the
  bare table — real seam-specific structure (session identity). PCA shows a loose
  pass gradient in the seam, more than the table (`outputs/p6_gray_pca.png`).
  Contrast-stretched mean patches (`outputs/p6_gray_meanpatch.png`) show per-pass
  differences that look like the seam shifting position/width per session, not a
  monotonic smoothing. No single texture feature is monotonic with pass
  (Spearman −0.44…+0.33).
- So the seam is recognisable per-session, but that is not a grinding ORDER.

`p7_nuisance_removal.py` — the decisive confound-adjusted test. Same-frame table
features capture each frame's session nuisance; residualise the seam features on
them, then test if the residual orders by pass (frame-unit LOPO):
```
table_only                         -0.66
seam_only                          -0.18
seam + table                       -0.15
seam_resid (nuisance removed)      -0.31   perm p = 0.122 (n.s.)
```
Removing the per-session nuisance leaves **no** grinding-ordinal signal in the
seam (residual −0.31, not significant). Conclusion firm: the seam's within-gray
distinctiveness is session identity, not cumulative grinding. With one session per
pass the two are unidentifiable, and every estimator confirms it.
