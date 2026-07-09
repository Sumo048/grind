# P14 — Grade on ONLY the clean frames_endsel images (user correction)

User: use only the clean representative end frames (`outputs/frames_endsel/`, one
per pass, all 12), not the multi-frame sampling that pulled grinding frames
(glow/sparks) for late passes. Detector-selected seam vs plate-not-ROI; hand
features + CNN; within regime. `p14_grade_endsel.py` (reads the saved jpgs directly).
Selection viz `outputs/p14_endsel_selection.png` confirms patches are clean and
on-seam for all 12.

## Result — early(0–5), texture (the meaningful, within-regime channel)

| metric | seam | plate (inert) |
|--------|------|----------------|
| frame-level (1/pass, n=6) | +0.486 | −0.60 |
| patch-level | +0.145 | −0.843 |
| CNN illum-norm | −0.029 | −0.543 |
| roi−plate (lighting-cancelled), frame | **+0.771** | — |

all-12 texture is high for seam (+0.79) and roi−plate (+0.82) but that is the
pass-6 lighting step (confound). Late(6–11) is negative/messy (seam patch −0.69).

## Permutation significance (exact, 720 perms over the 6 early passes)

| metric | ρ | one-sided perm p |
|--------|---|-------------------|
| seam patch texture early | 0.145 | 0.042 |
| roi−plate frame texture early | 0.771 | 0.044 |

Nominally significant (~0.04). BUT this is significance of a **non-robust**
statistic — see the reconciliation.

## Reconciliation with the dense-clean run (p13) — the decisive check

| sampling (clean frames only) | seam early texture ρ |
|------------------------------|----------------------|
| 1 clean frame/pass (frames_endsel, n=6) | +0.15 (patch) / +0.49 (frame) |
| **all clean early frames** (p13, ~95 frames) | **−0.035** |

With one clean frame per pass the seam beats the inert plate (p≈0.04); with **all**
clean frames of the **same** early passes it **collapses to ≈0**. A signal that is
"significant" at 6 frames but vanishes when more clean frames of the same passes are
added is a **small-sample artifact**, not grinding. The permutation p tests "does
this ordering beat chance for these 6 frames", which is not "is it grinding" — and
the dense-clean estimate (more frames per pass, better per-pass mean) is the robust
one, and it is ≈0.

## Verdict — RED stands; cleanliness is not the bottleneck

Using only the clean images (the user's correct methodological point) gives the seam
its best, cleanest showing — a faint, nominally-significant edge over the inert plate
in the neutral early half — but it is **fragile** (evaporates with denser clean
sampling), tiny (+0.15 patch / ~0 CNN), early-only, and at **6 early passes = 6
single sessions** cannot be separated from per-session identity. Same root limiter:
1 session per grinding level. Reproduce: `p14_grade_endsel.py`, `p14b_perm.py`,
cross-check `p13_clean_grade.py`.
