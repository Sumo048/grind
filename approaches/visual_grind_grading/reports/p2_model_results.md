# Phase 2 — Ordinal CNN — result: weak real signal (neutral passes), no full-range grader

Question the model was asked: can a learned representation recover cumulative
grinding (pass index, ordinal) from the seam appearance that hand-features missed?

## Setup
- Data: the user's hand-picked seam quad, warped to 90×300, tiled into overlapping
  90×90 blocks over multiple usable frames per pass (1976 samples; ~6–24 frames/pass).
  Same-shape **table** region = confound baseline (identical pipeline).
- Model: small CNN (3 conv blocks + linear head, ~50k params), CPU, bf16 not needed.
  Ordinal-as-regression to normalized pass index, Spearman eval.
- Two input modes: **rgb** (sees colour → exposes lighting confound) and **normgray**
  (per-block z-scored grayscale → illumination-robust).
- Splits (leakage-safe): **leave-one-PASS-out** (all-12 and within-regime),
  **leave-block-out** (spatial). No random patch splits.
- MUST-PASS control: seam must beat the table baseline by a clear margin.

## Results (Spearman of held-out predictions vs true pass)

| experiment | ρ frame | ρ pass |
|------------|---------|--------|
| seam rgb all-12        | +0.74 | +0.78 |
| table rgb all-12       | +0.62 | +0.67 |
| **seam normgray all-12**   | **+0.75** | +0.74 |
| **table normgray all-12**  | **−0.18** | −0.08 |
| seam normgray early(0–5)   | +0.31 | +0.89 |
| table normgray early       | −0.53 | −0.54 |
| seam normgray late(6–11)   | +0.09 | −0.09 |
| table normgray late        | −0.97 | −0.94 |
| seam normgray leave-block  | +0.90 | +0.98 |

## Reading (see `outputs/p2_scores.png`)

1. **rgb all-12 is confounded** — seam +0.78 barely beats table +0.67: the colour
   model mostly reads the blue-light regime, not grinding.

2. **normgray all-12 (+0.75) looks strong but is the pass-6 regime STEP, not a
   ladder.** Per-pass scores are early-negative / late-positive with a jump at
   pass 6 (early: −0.05,−0.36,−0.19,−0.05,−0.16,−0.19; late:
   +0.15,+0.18,+0.22,+0.22,+0.33,+0.13), jagged within each half. The table
   collapses to −0.08 because normalization erased its regime signature; the seam
   keeps a regime-correlated micro-texture (specular glints under the blue LED)
   that survives per-block z-scoring. So the seam's advantage over table here is
   seam-specific but it is the **lighting/equipment step**, not monotonic grinding.

3. **Within-regime is the honest test.** Neutral early passes: seam frame ρ **+0.30**
   (vs table −0.53) — a weak but real, illumination-robust, seam-specific rise that
   **beats both the background baseline and the hand-feature result** (Phase 1 hand
   texture early = +0.11). So the CNN did extract a little more than we could see by
   hand. Blue late passes: seam frame ρ **+0.09** — essentially nothing.

4. **leave-block-out (+0.90) does NOT hold out passes** (all passes are in training),
   so it only shows spatial generalization with session memorization — not evidence
   of pass generalization. Ignored for the headline.

## Verdict: **YELLOW**

There is a real, faint, illumination-robust, seam-specific visual grinding signal,
strongest in the neutral-lit early passes, that a small CNN reads better than hand
features and that clearly beats the background confound baseline. But it is weak
(ρ≈0.3 within the neutral half), absent in the blue-lit late passes, and the only
*strong* learnable cross-pass signal is the pass-6 lighting/equipment regime step
(a confound). This is **not** a usable full-range ordinal grinding grader on this
data.

Root limiter unchanged: **1 session per pass** + a hard neutral→blue lighting and
equipment change at pass 6. A clean test needs re-collection with locked
exposure/white-balance, constant illumination (no blue LED), a single grinder, and
a grinder-lifted surface frame per pass.

Reproduce: `p2_extract_crops.py`, `p2_train.py`, `p2_plot.py`.
