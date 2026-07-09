# RNC fixes — cone-collapse: cause, fix, effect

**One-line.** RNC (with cosine similarity + τ=0.1) collapses every embedding into a narrow
cone, which compresses the grade scale and inflates cross-domain cosines. **Fix = raise the
temperature τ from 0.1 to 0.5.** It opens the cone ~4×, widens the grade dynamic-range ~6×,
and *improves* held-out ranking — one-line change, no new loss term. Two alternatives tested
(uniformity, mean-centering) are worse or backfire.

---

## 1. The problem (what broke)

The grade is `g = z · a_smooth` (cosine of a patch embedding to the shared smooth-goal
direction). With the default **τ=0.1**, the RNC-trained embedding collapses:

- **dispersion** `mean(1−z·ĉ)` = **0.077** — all patches within ~21° of one axis.
- all 13 class centroids are **0.93-aligned** to that single axis.
- so the 6×7 grind×grit centroid-cosine grid reads **high everywhere** (0.4–0.98) —
  dominated by the shared axis, *not* by roughness-specific structure.

Symptoms:
- **grade scale compressed** — grades bunch near the top (e.g. RNC grinding grades span only
  0.08→0.88 vs the full −1..1 available); p26 measured the readout gain at ~1/8.
- **small margin** between adjacent roughness levels → noise-fragile.
- **misleading heatmaps** — the high cosines look like strong correspondence but are collapse.

What it does **not** break: **ranking**. Held-out ρ stays ~0.93 even collapsed. Collapse is a
*scale/calibration* problem, not a *does-it-order* problem.

## 2. Root cause

RNC's loss constrains only the **order** of pairwise similarities (for anchor *i*, pull *j*
nearer than any *k* that is at least as far in label space). It never constrains the
**absolute spread** of similarities. So it is **invariant to global contraction**: a tightly
collapsed cone with a faint monotone gradient satisfies the loss perfectly. τ=0.1 (inherited
from SupCon; RNC's own paper uses τ=2) makes the softmax over-sharp, gradients saturate on the
nearest pairs, and the embedding packs into a thin cone. No term pushes negatives to low
absolute similarity — exactly the "negatives not pushed away" intuition.

## 3. Fixes tested

Multi-session setup (grinding ⊕ sandpaper), shallow encoder, centroid anchor λ=1, 50 epochs,
held-out sandpaper angle-out for ρ. Figure: `outputs/p33_fixes.png`.

| variant | dispersion (cone) | held-out ρ(g,grit) | grade dynamic-range | verdict |
|---|---|---|---|---|
| rnc τ=0.1 (baseline) | 0.077 | +0.935 | 0.31 | collapsed |
| **rnc τ=0.5** | 0.341 | **+0.948** | 1.51 | **best** |
| rnc + uniformity 0.5 | 0.348 | +0.900 | 0.54 | opens cone, costs ρ |
| rnc + uniformity 1.0 | 0.509 | +0.886 | 0.67 | opens more, costs more ρ |
| rnc + mean-center | 0.002 | +0.891 | 0.005 | **backfires** |

- **(A) Raise τ** — winner. Softens the softmax → gradients stay informative over a wider
  angular range → embedding spreads. Opens the cone *and* widens the grade *and* keeps/improves
  ρ. Nothing else added.
- **(B) Uniformity term** (`sg.uniformity_masked`, within-session Wang-Isola push-apart): the
  explicit "push negatives apart" fix. Works — opens the cone — but **costs ranking**
  (ρ 0.94→0.90) and gives smaller calibration gain than τ. Second-best.
- **(C) Mean-centering** z before the loss (a normalization idea): **backfires**. Collapses
  *harder* (disp 0.002), grade range dies (0.005). It strips the common-mode direction — which
  is ≈ `a_smooth`, the very axis the grade reads from. Wrong fix.

## 4. τ sweep — sweet spot

Figure: `outputs/p33_tau_sweep.png` (2 seeds held-out).

| τ | dispersion | held-out ρ(g,grit) | ρ(g, real Ra) | grade dynamic-range | de-coned nearest-grit ρ |
|---|---|---|---|---|---|
| 0.1 | 0.077 | +0.935 | −0.943 | 0.31 | +0.83 |
| 0.3 | 0.249 | +0.935 | −0.943 | 1.03 | +0.88 |
| **0.5** | 0.341 | **+0.948** | −0.943 | 1.51 | +0.83 |
| **1.0** | 0.308 | +0.938 | −0.943 | **1.91** | +0.88 |

Monotone and clean: **τ↑ opens the cone (~4×) and widens the grade range (~6×, 0.31→1.91)**,
held-out ρ stays flat/slightly-better (peak 0.948 @ τ=0.5), and **real-Ra tracking is invariant
(−0.94)**. **Sweet spot τ ∈ [0.5, 1.0]** — τ=0.5 best rank, τ=1.0 best calibration. τ=2.0
destabilises (anchor cosine oscillates; also coincided with a transient GPU fault) — avoid.

## 5. Effect / what changed

- **Grade scale**: RNC-fix grades span the full ~[−1, 1] instead of bunching at the top —
  visible in `outputs/p35_avg_grade_*.png` / `p36_avg_grade_*.png` (orange RNC+fix spread wide;
  red RNC τ=0.1 squished high).
- **Ranking / physical tracking**: unchanged-to-better — held-out ρ(g,grit) +0.95, ρ(g,Ra)
  −0.94. τ fixes the *scale*, not the signal.
- **Correspondence effect-size**: unchanged — de-coned nearest-grit ρ stays ~0.83–0.88. The
  raw heatmap looked stronger only because of collapse; the real (de-coned) structure is the
  same before and after.

## 6. Recommendation

Adopt **τ=0.5** as the multi-session RNC default (or τ=1.0 if a wide, well-calibrated grade
scale matters more than the last bit of rank). One-line change:
`sg.rnc_masked(z, lbl, sess, temp=0.5)`. Left as a recommendation, **not** silently applied to
the frozen defaults.

## 7. Reading the grade (two gotchas)

- **Negative grades are normal, not a bug.** `g = z·a_smooth` is a cosine (−1..1). A very-rough
  patch sits >90° from the smooth-goal direction → negative g. At τ=0.1 the cone is so tight all
  grades land 0.6–1.0 (positive); τ=0.5 opens it so rough patches go negative. Negative = "far
  from the smooth goal" = very rough. It is a relative score, not a probability.
- **Normalized vs raw in the figures.** The *patch-strip* figures
  (`p3*_patches_pred_vs_actual.png`) show `pred` **min-max normalized to 0→1** (roughest level
  0.00, smoothest 1.00) so predicted-*rank* is comparable to actual-*rank* at a glance. The
  *avg-grade graphs* (`p3*_avg_grade_*.png`) show the **raw** grade `g = z·a_smooth` on −1..1.
  Same grades, two displays — that is why the strip is all-positive while the graph spans −1..1.

## Artifacts

- `scripts/p33_decone.py` — fix comparison + τ sweep (`--variants rnc,rnc_tau0.5,rnc+unif0.5,
  rnc+center,...`).
- `scripts/shared_grading.py` — `uniformity_masked` added; `rnc_masked` takes `temp`.
- `cache/decone_results.json`, `outputs/p33_fixes.png`, `outputs/p33_tau_sweep.png`,
  `outputs/p32c_conecollapse_diag.png` (cone-collapse diagnostic: raw vs axis-removed grid).

Reproduce: `.venv/bin/python approaches/visual_grind_grading/scripts/p33_decone.py`
(cached; `--force` to retrain).
