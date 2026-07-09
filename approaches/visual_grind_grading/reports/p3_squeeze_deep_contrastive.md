# Phase 3 — feature squeeze + deeper/longer CNN + contrastive — verdict: YELLOW holds

User asked to push harder: squeeze better features, train bigger/deeper/longer,
and try contrastive learning. Honest guardrail kept throughout: the verdict is the
**within-regime, leave-one-pass-out** Spearman vs the **same-shape table baseline**
(all-12 LOPO inflates via the pass-6 lighting/equipment step and is not trusted).

## What was run
- **Geometry/specular features** (`p3_geom_features.py`): cross-seam profile
  flatness, bead width/curvature, specular fraction/sharpness, gradient-orientation
  coherence (grinding-mark anisotropy). Per-block z-scored (illumination-robust).
- **Deeper CNN** (`p3_deep.py`, `Res` ~1.3M params, 120 epochs, normgray, AdamW +
  augmentation), GPU (RTX 4060, torch 2.6 cu124).
- **SimCLR** self-supervised pretrain on RGB crops with STRONG colour/brightness
  jitter + random grayscale (forces illumination invariance; no labels → no
  representation leakage), then ridge linear-probe of pass under LOPO.

## Within-regime confound margin (seam − table), the honest metric

| method | EARLY seam / table / margin | LATE seam / table / margin |
|--------|------------------------------|-----------------------------|
| hand texture (ridge)   | +0.11 / −0.50 / +0.61 | —              |
| small CNN (normgray)   | +0.30 / −0.53 / +0.83 | +0.09 / −0.97 / +1.06 |
| deep CNN (normgray)    | +0.40 / +0.24 / +0.16 | +0.43 / −0.72 / +1.14 |
| SimCLR (illum-invar.)  | +0.02 / −0.29 / +0.31 | −0.22 / −0.80 / +0.58 |
| geometry/specular      | +0.17 / +0.52 / −0.35 | +0.52 / −0.22 / +0.74 |

(table's negative within-regime ρ is the LOPO noise-floor for 6 points with no
real order, not zero.)

## Reading
1. **Feature squeeze FAILED the confound control.** Specular/geometry features make
   the bare **table** order by pass too (early ρ +0.52, perm p=0.014) — they read
   per-session lighting-geometry, not grinding. Worse than plain texture.
2. **Deeper/longer did not cleanly help.** It nudged the seam up (early +0.30→+0.40)
   but raised the table nuisance baseline far more (−0.53→+0.24) — the early margin
   collapsed 0.83→0.16. All-12 LOPO went to seam +0.80 / table +0.70: both high =
   the pass-6 regime step. Bigger net = better at the confound, as predicted.
3. **Contrastive (SimCLR) erased the within-regime seam signal** (early ρ +0.02).
   Forcing genuine illumination invariance removed it → the earlier normgray signal
   was partly illumination residual, not pure surface texture.
4. **What survives**: a faint, seam-specific texture ordering that beats the table
   noise-floor in most settings (especially LATE: margins +0.58…+1.14), consistent
   with *some* grinding effect on the seam. But it is weak (|ρ|≈0.1–0.4),
   non-monotonic (Phase 2 trajectories), method-dependent (margin swings +0.83 →
   −0.35), and not illumination-invariant (dies under SimCLR).

## Verdict: **YELLOW (unchanged)** — faint real signal, no usable grader

Squeezing features, scaling the network, training longer, and contrastive learning
did **not** uncover a strong hidden grinding signal. They confirmed the Phase 0–2
picture: a weak, seam-specific visual cue exists (the seam carries *something* the
inert table does not), but it is too faint, non-monotonic, and illumination-fragile
to grade cumulative grinding, and every method's *strong* number is the pass-6
lighting/equipment confound. Root limiter unchanged: **1 session per pass** + the
neutral→blue light & green→blue-glow grinder change at pass 6.

Reproduce: `p3_geom_features.py`, `p3_deep.py`, `p3_tablelate.py`. Results:
`outputs/p3_geom_results.json`, `outputs/p3_deep_results.json`.
