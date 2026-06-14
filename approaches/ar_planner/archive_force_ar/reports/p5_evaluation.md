# ar_planner Phase 5 — offline replay evaluation

Runner: `scripts/p5_eval.py`; all numbers + CIs: `cache/p5_eval.json`;
figure: `p5_operating_curve.png`. Permutation p-values 10 000 draws,
bootstrap 95% CIs 10 000 resamples, seeded. **Headline: the de-confounded
field carries no predictive signal and the waypoint mask has no operating
point better than "always grind" — both exactly as the RED verdict
predicted. No STOP-rule contradiction; the build confirms the validation.**

## 1. Field accuracy (predict pass-k field from pass-(k−1) labels)

Prediction: C1-residualized pass-(k−1) labels → 10 mm kernel field evaluated
at pass-k contacted patch centers (only patches with 20 mm support get a
numeric prediction = "known"). Ground truth: pass-k label residualized with
the **pass-(k−1)-fitted** drive model (no refit on the target pass; the
target pass's measured drive is used only to construct GT — replay-honest).

| pair | subset | n | R² [95% CI] | ρ [95% CI] | perm p (ρ) |
|---|---|---|---|---|---|
| 00→01 | de-conf, known | 35 | **−0.52** [−1.55, +0.07] | **−0.02** [−0.42, +0.37] | 0.56 |
| 00→01 | de-conf, co-visited | 27 | −0.48 [−1.56, +0.01] | −0.16 [−0.58, +0.28] | 0.79 |
| 01→02 | de-conf, known | 12 | −0.49 [−1.36, +0.35] | +0.34 [−0.46, +0.87] | 0.15 |
| 01→02 | de-conf, co-visited | 8 | −0.45 [−1.74, +0.55] | +0.60 [−0.29, +1.00] | 0.068 |
| 00→01 | raw label (consistency check) | 27 | +0.56 [−0.01, +0.81] | +0.59 [+0.23, +0.77] | 0.0008 |
| 01→02 | raw label (consistency check) | 8 | −0.14 [−2.96, +0.45] | +0.81 [+0.29, +1.00] | 0.012 |

- **De-confounded field ≈ no signal.** ρ = −0.02 on the only adequately
  sized pair (n=35); R² negative everywhere (worse than predicting the
  mean). The n=8 co-visited 01→02 ρ=+0.60 (p=0.068, CI spanning −0.29 to
  +1.00) is what 8 points produce; not evidence.
- **Consistency check passes.** Pushing the *raw* label through the same
  kernel machinery reproduces the p3 §1 persistence numbers (00→01
  co-visited: R²=+0.56/ρ=+0.59 here vs +0.505/+0.560 in p3) — the pipeline
  is correct, and what it transports is the artifact-carried signal the
  verdict attributed to operator drive. Removing the drive (C1) removes the
  signal. **Replay therefore confirms, not contradicts, the validation**
  (`stop_rule_contradiction: false`).
- n honesty: 27 and 8 co-visited pairs; every CI above shows what that
  means.

## 2. Waypoint mask precision/recall vs measured labels

Protocol identical to geometric phase 5: GT positive = zarr patch
`roughness_median` > frozen pass_00 percentile cutoff (p25/p50/p75);
patches with `unstable_mean > 0.5` dropped (0 in practice). Prediction =
kernel field at patch center > τ (swept); patches without 20 mm support are
unknown ⇒ **flagged** (C2: unknown = grind). pred pass_01: 15/50 patches
unknown-flagged; pred pass_02: 6/18.

| target | GT cutoff | prevalence | ar best F1 | geometric best F1 | always-grind F1 |
|---|---|---|---|---|---|
| pass_01 | p25 | 0.84 | 0.913 | 0.913 | 0.913 |
| pass_01 | p50 | 0.50 | 0.667 | 0.667 | 0.667 |
| pass_01 | p75 | 0.40 | 0.571 | 0.651 | 0.571 |
| pass_02 | p25 | 1.00 | 1.000 | 1.000 | 1.000 |
| pass_02 | p50 | 0.89 | 0.941 | 0.941 | 0.941 |
| pass_02 | p75 | 0.78 | 0.875 | 0.875 | 0.875 |

Every ar_planner best-F1 sits at the sweep minimum τ (flag everything) and
**equals the always-grind baseline**: the de-confounded field provides no
mask better than full coverage. The geometric approach's one nominally
higher cell (0.651 at pass_01/p75) is its own flag-nearly-everything point —
neither approach beats "always grind" in any meaningful sense. Mid-sweep
the ar curve does rise above prevalence (fig., precision ~0.6 at recall
~0.5 on pass_01/p50), but so does the geometric curve, and at n=50/18
patches none of these excursions are distinguishable from noise.
Side-by-side curves: `p5_operating_curve.png`.

Note: pass_02 prevalence is 0.78–1.00 — by pass_00-calibrated cutoffs the
*final* pass is almost entirely "still rough", consistent with the
non-decreasing label (reports/03) and a GT that is itself the confounded
label (the same caveat geometric phase 5 carried: a comparison between two
confounded quantities cannot apportion blame).

## 3. Pass-1 coverage sanity

On the corrected **workpiece** extent (z-band + largest component; see
p4_planner.md — the earlier raw-cloud extent wrongly included the clamp arc
and off-plate blob):

| metric | value |
|---|---|
| occupancy cells (5 mm, after closing) | 43 (10.8 cm²) |
| waypoints | 33 |
| path length | 0.19 m |
| cells within 10 mm (lane pitch) of a waypoint | **100 %** (≥95 % required → **pass**) |

The seam is ~160 mm × 10 mm (one patch-row wide), so a single boustrophedon
lane down it at 5 mm pitch covers all cells.

## 4. Loop simulation

**Not performed and not performable.** All three recorded passes are
full-coverage human passes; there are no targeted-grind outcomes anywhere in
the data, so closed-loop behavior (plan → grind → re-measure → re-plan) has
no causal ground truth here. Per C4/§5 there is additionally no evidence
that planned effort moves the label at all. No fictitious material removal
was simulated; no convergence is claimed.

## Termination (C3, reported not validated)

Relative improvement of the pass_01-predicted field vs the pass-1 field at
τ=0: flagged fraction 0.68 → 0.47 (improvement 0.31, threshold 0.9 → do not
terminate). **Absolute termination remains uncalibratable on this data**
(p3 §6: first-vs-last AUC 0.62); the relative criterion is a placeholder
that only deployment data could calibrate.
