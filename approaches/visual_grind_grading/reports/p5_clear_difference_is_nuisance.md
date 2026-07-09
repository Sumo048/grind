# Phase 5 — "there's a clear difference between the patches" — yes, and it's nuisance

Claim under test: the patches clearly differ across passes, so a CV method should
grade them. The patches DO clearly differ — but the difference is session
identity (lighting + per-session exposure), not grinding, and no CV method can
separate the two on this data. Evidence:

## 1. The patches are separable (the observation is correct)
Random 5-fold 1-NN on texture features, 12-way pass classification
(`p5_separability.py`):
- **seam: 0.331** accuracy (chance 0.083 → 4× chance)
- **table: 0.236** accuracy (3× chance)

So yes — clear, separable differences. But the **bare un-ground table is also
strongly separable** by pass. Most of the "clear difference" is therefore session
identity, present on inert background.

## 2. The dominant difference is the lighting step, not grinding
`outputs/p5_mean_patch_per_pass.png` (mean seam patch per pass): passes 0–5 are
neutral gray, passes 6–11 are solid blue. The biggest visual axis across passes is
the neutral→blue grinder-LED lighting change at pass 6 — a confound, not material
removal. `outputs/p5_pca.png`: seam features show a loose pass gradient, but the
**bare table shows the same pass clustering** — session nuisance.

## 3. Why "many CV methods" cannot fix it — it is the data, not the algorithm
Classification only looks easy because a RANDOM split puts patches from the same
session in both train and test (the model recognises the session, the brief
forbids this). The leakage-safe question — grade an UNSEEN pass — is literally
unlearnable as classification: each pass is exactly ONE recording session, so a
held-out pass has zero training examples. Posed as ordinal regression (leave-one-
pass-out), every method (hand features, small/deep CNN, SimCLR, geometry/specular)
fails to beat the bare-table baseline (Phases 2–4).

This is an **aliasing / identifiability** problem: grinding level and session are
perfectly confounded (one session per level). When two factors are perfectly
aliased, NO estimator — classical or deep — can attribute the observed difference
to one rather than the other. More CV sophistication cannot create information the
data does not contain.

## What WOULD let CV work (the pipeline is already built)
- **≥ several independent sessions per grinding level** (so grinding repeats while
  session nuisance varies → the two are no longer aliased), or
- **locked exposure / white-balance + constant illumination + single grinder**, so
  session nuisance is removed and the only thing left to vary is the surface.

With either, the exact pipeline here (`p2_*`–`p5_*`, leave-one-pass-out, table
control) would give a valid grinding-grading answer. On THIS data the answer is
RED, and the limiter is the experiment design, not the method.
