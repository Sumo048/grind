# ar_planner Phase 3 — persistence validation: VERDICT **RED**

**Question under test:** is the persistence result from
approaches/force_supervised/ (ŷ_k = y_{k−1} at the same patch: R²=+0.30,
ρ=+0.51, p=0.002, region-blocked, 35 pairs) persistent *surface* state, or a
persistent *artifact*? An AR planner (predict pass-k roughness field from
pass-(k−1) labels) is only justified in the first case.

**Answer up front: it decomposes almost entirely into two stationary operator
artifacts.** (i) The R² (variance-explained) component is the strip-vs-edge
patch-type separation: restricted to on-strip patches, persistence R² falls
from +0.30 to **+0.006**. (ii) The surviving on-strip *rank* correlation
(ρ≈0.49) is carried by a spatially persistent operator drive pattern — the
operator applies similar dwell/force at the same locations every pass
(ρ(dwell_k, dwell_{k−1}) = +0.56) and the label couples to current drive
(ρ(y, nf_k) = +0.43). Partialing contact force+dwell+feed out of both passes
leaves **r = +0.006 (perm p = 0.98)**. Independently, the controllability
proxy finds no evidence that grinding effort reduces the subsequent label
(§5), and a label threshold cannot separate first-pass from last-pass
distributions (AUC = 0.62, §6). Planner build is not justified on this data.

Data: 35 supervised pairs (27 pass_00→01, 8 pass_01→02) from the frozen
cache `approaches/force_supervised/cache/rung1_table.npz` plus per-sample
caches; nothing re-extracted from bags. Passes are #10/#11/#13 of 13 — late,
near-smooth; every conclusion inherits that limitation (STOP GATE 2,
reports/03_go_no_go.md).

Method notes. Persistence has no fitted parameters, so region-blocked-CV
pooled predictions are *identical* to full-sample evaluation; the original
"+0.30 under region-blocked CV" was never protected by the blocking. All
p-values here are permutation tests (label shuffled within pass-pair ×
stratum, 10 000 draws); CIs are 95% bootstrap resampling rows within
pass-pair. R² for persistence = 1 − Σ(y−y_prev)²/Σ(y−ȳ)² (identity
predictor; punishes magnitude error). Script:
`approaches/ar_planner/scripts/p3_validate.py`; full numbers:
`approaches/ar_planner/cache/p3_results.json`.

## 1. Stratified persistence (label = y_logvib)

On-strip = iv 0 (main strip); edge = iv > 0 (edge-excursion patches, exist
only in pair 00→01). The known threat was ρ(label, iv) = −0.76.

| stratum | n | R² [95% CI] | ρ [95% CI] | perm p (R²) | perm p (ρ) |
|---|---|---|---|---|---|
| all 35 (replication) | 35 | **+0.295** [−0.36, +0.65] | +0.507 [+0.17, +0.70] | 0.0001 | 0.0001 |
| on-strip, pooled | 22 | **+0.006** [−0.74, +0.44] | +0.491 [+0.06, +0.75] | 0.0036 | 0.0094 |
| on-strip, 00→01 | 14 | +0.097 [−0.81, +0.46] | +0.508 [−0.08, +0.82] | 0.033 | 0.033 |
| on-strip, 01→02 (= split B) | 8 | **−0.278** [−3.77, +0.65] | +0.548 [−0.28, +0.98] | 0.037 | 0.088 |
| edge only (contrast) | 13 | −1.276 [−3.31, −0.63] | **−0.637** [−0.98, +0.00] | 0.96 | 0.99 |
| all of pair 00→01 | 27 | +0.505 [−0.04, +0.75] | +0.560 [+0.16, +0.75] | 0.0001 | 0.0020 |

Findings:

- **The R² of persistence is the patch-type artifact.** On-strip R² is
  +0.006 pooled and −0.278 on the deployment-shaped 01→02 split. The +0.30
  headline exists only when strip and edge patches are mixed, where
  persistence trivially "predicts" the fixed strip/edge separation. Note the
  deployment-shaped negative R² was already in the frozen cache
  (`rung1_results.json: B/y_logvib/PERSIST R²=−0.278`) but not surfaced in
  the phase-1 report table.
- **Within edge patches persistence is anti-correlated** (ρ=−0.64): the
  predictor is not merely weaker off-strip, it is wrong there.
- A rank signal survives on-strip (ρ≈0.49–0.55, perm p≈0.01 pooled) —
  ordering persists even though magnitude does not. Section 2b attributes it.

## 2. Partial persistence

Rank-based partial correlation of (y_k, y_{k−1}); Freedman–Lane permutation
within pass-pair. Confounds as covariates with intercept.

| controlling for | n | partial r | perm p |
|---|---|---|---|
| iv | 35 | +0.272 | 0.112 |
| iu | 35 | +0.544 | 0.0023 |
| iv + iu | 35 | +0.376 | 0.065 |
| iv + iu + pair | 35 | +0.486 | 0.021 |
| iv + iu + t_first (both passes) | 35 | +0.485 | 0.019 |
| on-strip: iu | 22 | +0.504 | 0.022 |
| on-strip: iu + t_first (both passes) | 22 | +0.561 | 0.019 |

Linear-in-ranks control for iv alone already drops persistence below
significance (r=+0.27, p=0.11); adding iu and pair brings back a marginal
~0.4–0.5. Within the on-strip stratum, persistence is *not* explained by
along-strip position or by the session clock (on-strip ρ(y, t_first)=+0.24,
ρ(y, iu)=0.00) — the thermal-style clock confound from phase 1 is not what
carries it. Section 2b finds what does.

## 2b. Drive-persistence control (the decisive test)

Hypothesis: hand-driven passes have a spatially fixed *drive habit* — the
operator presses/dwells the same way at the same place every pass — and the
label is mechanically coupled to drive. Then y_{k−1} predicts y_k through
the operator, not the surface. On-strip measurements (n=22):

- drive is itself persistent across passes at the same patch:
  ρ(nf_k, nf_{k−1}) = **+0.25**, ρ(dwell_k, dwell_{k−1}) = **+0.56**;
- label couples to current drive: ρ(y_k, log nf_k) = **+0.43**
  (pooled over all 35: +0.61).

Partial rank correlation of (y_k, y_{k−1}) on-strip, controlling drive in
**both** passes:

| controlling for | partial r | perm p |
|---|---|---|
| (none — §1 baseline) | +0.491 | 0.009 |
| nf_k, nf_{k−1} | +0.342 | 0.168 |
| + dwell_k, dwell_{k−1} | +0.098 | 0.716 |
| + feed_k | **+0.006** | **0.979** |

The on-strip rank persistence collapses to zero once contact force, dwell
and feed are controlled. The point estimate goes to ~0 — this is
attribution, not power loss.

Honest caveat, both directions: dwell/force could be a *mediator* rather
than a confound (operator feels a rough spot and dwells longer there), in
which case this partialing over-controls and removes genuine
surface-mediated signal. Observational hand-driven data cannot separate the
two. But for the AR-planner decision it does not matter which reading is
true: an autonomous planner will not reproduce the operator's drive
pattern, so a persistence signal that is carried by (or even just routed
through) operator drive does not transfer to planner execution.

## 3. Label variants

y_resid = drive-conditioned residual (per reports/03b), drive model refit on
train-side samples only, per split — and, required for persistence, the same
train-fit coefficients applied to the *previous* pass's samples to build the
predictor. y_ratio = legacy ratio label.

| variant / stratum | n | R² [95% CI] | ρ [95% CI] | perm p (ρ) |
|---|---|---|---|---|
| y_resid, region folds, all | 35 | +0.126 [−0.67, +0.56] | +0.624 | 0.0001 |
| y_resid, region folds, on-strip | 22 | −0.091 [−0.90, +0.41] | +0.521 | 0.0081 |
| y_resid, split B (01→02) | 8 | −0.638 [−2.91, +0.50] | +0.500 | 0.103 |
| y_ratio, all | 35 | −0.199 [−1.79, +0.63] | +0.244 | 0.290 |
| y_ratio, on-strip | 22 | −0.571 [−1.80, +0.05] | −0.034 | 0.723 |

- y_resid behaves like y_logvib: rank persistence survives stratification
  (ρ=+0.52 on-strip), R² does not (≤0 on-strip, −0.64 deployment-shaped).
  So the persistent component is **not removed** by the per-sample drive
  *model* (feed^0.04·nf^0.70) — but §2b shows it **is** removed by directly
  controlling dwell+force+feed. Consistent reading: the drive model's 2
  pooled exponents under-correct (no dwell term, R²=0.23 fit); residualizing
  through a weak model leaves the drive artifact in place.
- y_ratio persistence is dead everywhere — the legacy label does not even
  persist, consistent with reports/03b's mis-normalization finding.

## 4. Spatial structure of the label field

Needed by any AR planner to interpolate the field between contact lanes.
Per-pass, all contacted patches (38/50/18), label = log_vib_mean, patch =
10 mm. Two views: 2-D binned autocorrelation (Moran-style on z-scores) and
1-D along-strip (iv=0) lag correlation.

Pooled 2-D autocorrelation by patch distance: **0.66 @ 10 mm, 0.54 @ 20 mm,
0.39 @ 30 mm, 0.11 @ 40–55 mm, ≤0 beyond.** But this is inflated by the
strip/edge type separation (low-iv patches resemble each other for the
artifact reason). The cleaner number is along-strip:

| pass | lag-1 (10 mm) | lag-2 (20 mm) | lag-3 (30 mm) |
|---|---|---|---|
| pass_00 | +0.63 | +0.08 | −0.35 |
| pass_01 | +0.57 | +0.06 | −0.19 |
| pass_02 | +0.30 | −0.53 | −0.42 |

**Within-strip decorrelation length ≈ 10–20 mm (1–2 patches).** Constraint
for any future planner on this kind of label: interpolating the roughness
field between contact lanes spaced more than ~2 patches apart has no support
in the data; the field would have to be re-measured, not predicted.

## 5. Controllability proxy (observational — stated plainly)

For the 35 consecutive-pass patches: does more grinding effort in pass k−1
(dwell, path length/density, mean normal force, impulse = nf·dwell, from the
contact segments) predict a *lower* label in pass k? Raw ρ(Δlabel, effort)
is negative (−0.30…−0.44, some nominal p<0.05) — but Δ = y_k − y_{k−1}
contains −y_{k−1}, and effort is mechanically correlated with y_{k−1}
(force exponent 0.7), so a negative raw ρ is the regression-to-the-mean
artifact, not causal signal. The honest test is partial r(y_k, effort |
y_{k−1}):

| effort metric | all 35: partial r (perm p) | on-strip 22: partial r (perm p) |
|---|---|---|
| dwell_s | −0.02 (0.93) | +0.30 (0.21) |
| path length | +0.10 (0.60) | +0.40 (0.07) |
| path density | +0.10 (0.60) | +0.40 (0.08) |
| mean normal force | −0.11 (0.61) | −0.18 (0.46) |
| impulse | −0.01 (0.97) | +0.33 (0.17) |

**No negative effort→label relationship survives the control; on-strip the
point estimates lean positive.** The mission brief called the absence of
this relationship a major red flag, and it is absent. This is observational,
on late near-smooth passes with a narrow effort range, so it cannot *rule
out* controllability — but there is zero supporting evidence for the AR
planner's core premise that planned grinding effort moves the label, and
the label's strong coupling to concurrent drive (ρ(y, nf_k)=+0.61) means
any planner that changes the drive changes its own measurement.

## 6. Termination feasibility

First vs last available pass per patch (n=27 patches seen in ≥2 passes;
first/last here are passes #10 vs #13 of the true sequence — the smooth
end, so a real first-vs-last contrast would be larger on full data).

| label | first (μ±σ) | last (μ±σ) | AUC(last<first) | paired ↓ frac | best threshold acc | Wilcoxon p (↓) |
|---|---|---|---|---|---|---|
| y_logvib | 6.73 ± 0.24 | 6.63 ± 0.20 | 0.62 | 0.59 | 0.61 | 0.045 |
| y_resid (global fit) | +0.02 ± 0.14 | −0.06 ± 0.13 | 0.62 | 0.74 | 0.63 | 0.014 |

There is a weak paired decrease (consistent with reports/03b's
drive-conditioned reading), but the distributions overlap almost completely:
the best single threshold classifies first-vs-last at **61–63%** — barely
above chance. **Design constraint, not a footnote: a label-thresholded
termination criterion cannot work on this label as measured.** Termination
would need either a far less noisy label or a statistical stopping rule on
field-level change, neither of which exists yet.

## Verdict: **RED**

Persistence is mostly stationary artifact; an AR planner build is not
justified on this data. Recommend against, and stop.

Decomposition of the R²=+0.30 / ρ=+0.51 result:

1. **Magnitude (R²): strip-vs-edge artifact.** On-strip R² = +0.006 pooled,
   −0.28 deployment-shaped. Nothing of the variance-explained survives
   stratification (§1).
2. **Ordering (ρ): operator-drive artifact (or at best drive-routed).**
   On-strip ρ≈0.49 collapses to r=+0.006 (p=0.98) when contact
   force/dwell/feed in both passes are partialed out; the drive pattern is
   itself spatially persistent across passes (§2b). Even on the
   mediator reading, a signal routed through operator drive does not
   transfer to autonomous execution.
3. **Independent planner-killers regardless of 1–2:** no evidence grinding
   effort reduces the subsequent label once regression-to-mean is controlled
   (§5); label-threshold termination infeasible, 61–63% separability (§6);
   field decorrelates in 10–20 mm along-strip, so inter-lane interpolation —
   the planner's core spatial operation — is unsupported (§4).

What would change this verdict (in order of value):
1. The missing rough-end passes #1–#9 (standing STOP GATE 2 condition) —
   wider label range, real cross-pass trend, wider effort range for §5.
2. Robot-driven (or at least force/feed-controlled) passes — breaks the
   operator-drive confound that this report cannot break observationally.
3. A label re-derivation that demonstrably decouples from concurrent drive
   (the current drive model under-corrects; it has no dwell term).

STOP GATE: per the mission, no planner, no waypoints. This report ends the
ar_planner work pending human review.

Artifacts: `scripts/p3_validate.py` (single run, ~1 min, CPU, seeded),
`cache/p3_results.json` (all numbers, CIs, permutation p-values).
