# RNC — Rank-N-Contrast grading under the same confound control

**Verdict: RED.** Adding ordinal ordering did **not** resolve the confound — it made the
ROI signal *worse*. RNC-pure |ρ_ROI| collapses to **0.49 (not significant)** while the
non-ROI control still orders the passes perfectly (**0.94**). Decision rule fails:
`|ρ_ROI|` is not significant AND `|ρ_ROI| < |ρ_non-ROI|`. This is the expected,
acceptable outcome (see non-negotiable #1: RNC rewards *any* monotone-with-label
direction, and the cleanest one on this data is session drift, which lives in the
control, not the ROI).

## What changed vs SupCon

**Only the training loss.** Encoder, init, per-patch illumination z-score, native
ROI-width overlap patches (41×20, stride 7; seam 55/frame, plate 82), LOPO folds,
seeds `[0,1,2]`, batch 256, Adam(1e-3, wd 1e-4), 50 epochs, and anchor-distance
inference are imported **verbatim** from `shared_grading.py` (extracted from p21). So
SupCon-here and RNC-here are apples-to-apples. SupCon-here reproduces p21 to 3 decimals
(|ρ_ROI| 0.886, |ρ_ctrl| 0.943) → harness validated.

RNC loss (Zha et al., NeurIPS 2023), stabilized like the repo's SupCon:
`L = (1/N) Σ_i (1/(N−1)) Σ_{j≠i} −log[ exp(s_ij) / Σ_{k≠i: d_ik≥d_ij} exp(s_ik) ]`,
`d_ij=|y_i−y_j|`, `s_ij = z_iᵀz_j/τ` (cosine, τ=0.1, to match SupCon). Vectorized
form verified against a brute-force reference (Δ<1e-4) and against the ordered-vs-random
sanity (ordered loss ≪ random).

## Results — early passes 0–5, dense clean, mean over 3 seeds

| method | ρ_ROI (curve) | ρ_non-ROI (curve) | gap =\|ρ_ROI\|−\|ρ_ctrl\| | ROI sig (perm p) | decision |
|--------|---------------|--------------------|--------------------------|------------------|----------|
| SupCon (baseline) | +0.886 | **−0.943** | **−0.057** | yes (p=0.033) | **RED** |
| RNC-pure | +0.486 | **−0.943** | **−0.457** | **no** (p=0.356) | **RED** |
| RNC-combined | — deferred (STOP GATE) — | | | | |

`ρ_curve` = Spearman of the seed-averaged z-scored per-pass curve vs true pass (p21
convention). Per-seed-mean |ρ| tells the same story (SupCon ROI 0.81 / ctrl 0.90;
RNC ROI 0.45 / ctrl 0.90). Significance = exact permutation test over the 6-pass curve
(6!=720 label perms; matches p21's n=6 bar |ρ|≥0.83).

**Decision rule outcome (RNC-pure):** `RNC signal real ⇔ |ρ_ROI| significant AND
|ρ_ROI| > |ρ_non-ROI|` → **FALSE on both clauses.** RED.

## Did ordering change the confound? No — it exposed it harder.

The non-ROI control ρ is **bit-identical between SupCon and RNC** (−0.943, per-seed
0.905, perm p 0.017). The raw ĝ(q) values differ between the two losses, but the
**rank order of the 6 passes is the same** (`0>1>2>3>5>4` every seed). Meaning: on the
flat plate the only signal is a clean monotone session-appearance drift
(exposure/WB/warmup), and it is so dominant that *both* losses recover the same pass
ordering — the loss choice is irrelevant there. `|ρ_non-ROI| ≥ |ρ_ROI|` in both rows ⇒
the embedding is ordering the **session**, not the grind.

On the ROI/seam, forcing a *global* monotone rank over 5225 patches (RNC) produced a
noisier, non-significant ordering (0.49) than SupCon's same-pass-clustering (0.89),
because the seam's true grinding signal is weak relative to the session confound and
RNC's stricter ordinal constraint latches onto whatever monotone-with-label axis it can
find — which, at the ROI, is a noisier mix than the control's clean drift. Ordering did
not add grinding sensitivity; it just made the ROI fit the label worse while the control
kept fitting it perfectly. Root limiter unchanged: **1 session per grinding level ⇒
grinding amount ≡ session identity**, mathematically inseparable on this data.

## STOP

First full ROI+control run complete (SupCon baseline + RNC-pure). Per the hard stop
gate, **RNC-combined (`L_SupCon+λ·L_RNC`) is NOT run** — it is implemented behind
`p25_rnc.py --combined` and awaits human review of this RED verdict before any
escalation (combined loss, bigger model, more seeds, hyperparameter search).

## [INFERRED]

- `sim = cosine (z_iᵀz_j)` for RNC (paper default is −L2; monotone-equivalent on the
  unit sphere; cosine chosen to match SupCon exactly).
- `τ = 0.1` for RNC (paper default τ=2; kept at SupCon's 0.1 for comparability; tunable).
- RNC epochs = 50 = SupCon's `EP_SUPCON` (held identical, not tuned).
- `λ = 1.0` for the (deferred) combined loss.
- Significance = exact 6!-permutation test over the per-pass curve (added here; the
  SupCon scripts reported the n=6 |ρ|≥0.83 bar, which this reproduces).
- Repo python env = `.venv` (3.12); DEV=cuda (RTX 4060), bf16 autocast, as existing scripts.

## Artifacts

- `scripts/shared_grading.py` — verbatim-extracted shared pieces + RNC/combined loss.
- `scripts/p25_rnc.py` — RNC training + inference, `pure`/`--combined` flag.
- `cache/rnc_results.json` — per-method, per-region, per-seed, per-fold(=pass) ĝ(q),
  ρ_ROI, ρ_non-ROI, perm p, decision.
- `cache/patches_early_p0-5_*.npz` — cached patches (resumable gather).
- `outputs/p25_rnc_grading.png` — SupCon vs RNC-pure panels (seam/ROI vs non-ROI control).

Reproduce: `.venv/bin/python approaches/visual_grind_grading/scripts/p25_rnc.py`

---

# Readout scale calibration (p26) — fixes the grade SCALE, not the verdict

The grade was rank-correct but **scale-compressed**: the anchor-expectation readout
`ĝ_i = Σ_c w_ic·c` is a convex combination of training pass indices, so it structurally
shrinks toward the mean (gain < 1). `p26_readout_calibration.py` keeps the **loss,
encoder, training, LOPO folds and seeds identical** (imported verbatim from
`shared_grading.py`) and only swaps the readout. Harness check: the anchor readout here
reproduces p25 (SupCon ρ_ROI **0.886**, RNC ρ_ROI **0.486**, ctrl −0.943) to the digit.

## 1. Diagnostic — gain and why RNC shrinks more

**Gain = slope of ĝ(q) vs true pass q** (fit over the 6 held-out passes):

| method / region | anchor gain | anchor ρ | end residual [q0, q5] |
|-----------------|------------|----------|------------------------|
| SupCon / ROI  | **+0.36** | +0.89 | [+2.0, −1.4] |
| RNC-pure / ROI | **+0.13** | +0.49 | [+2.3, −2.0] |
| SupCon / ctrl | −0.24 | −0.94 | [+3.0, −2.8] |
| RNC-pure / ctrl | −0.26 | −0.94 | [+3.1, −2.9] |

Confirmed: gain ≈ **1/3 (SupCon)**, **~1/8 (RNC)** — RNC compresses far harder. Cause is
the embedding geometry, per the **anchor–anchor cosine** (seam, full-data anchors):

- **SupCon off-diagonal cos = 0.26** (anchors well-separated) → weights spread → less shrink.
- **RNC off-diagonal cos = 0.90** (anchors nearly collinear) → softmax over near-identical
  anchors ≈ uniform → ĝ collapses to the mean → heavy shrink.

The **end residuals** show the LOPO structural cap: held-out pass 0 predicts ≈ +2 (no
anchor at/below itself), pass 5 predicts ≈ 3–4 (no anchor at/above). The two extremes can
never reach 0 or 5 under leave-one-pass-out — **gain = 1 is impossible for the endpoints**,
independent of readout.

## 2. Readout comparison — gain, ρ (ROI = seam, ctrl = plate)

| readout | SupCon ROI | SupCon ctrl | RNC ROI | RNC ctrl |
|---------|-----------|-------------|---------|----------|
| anchor (old)        | 0.36 / +0.89 | −0.24 / −0.94 | 0.13 / +0.49 | −0.26 / −0.94 |
| anchor+affine       | 0.39 / +0.89 | −0.27 / −0.94 | 0.32 / +0.54 | −0.27 / −0.83 |
| τ′-tuned (τ′=0.01)  | **0.42 / +0.89** | −0.21 / −0.94 | 0.36 / +0.77 | −0.23 / −0.94 |
| linear-probe (ridge)| 0.42 / +0.77 | −0.27 / −0.83 | 0.39 / +0.77 | −0.26 / −0.83 |

(gain / ρ. Figure: `outputs/p26_readout_calibration.png`, rows = readout, cols =
method/region, with the y=x reference line.)

**τ′ sweep (ROI), gain / ρ** — inference-only, no retrain:

| τ′ | 0.01 | 0.03 | 0.05 | 0.1 | 0.3 |
|----|------|------|------|-----|-----|
| SupCon | 0.42 / 0.89 | 0.42 / 0.89 | 0.40 / 0.89 | 0.36 / 0.89 | 0.19 / 0.89 |
| RNC    | 0.36 / **0.77** | 0.29 / 0.77 | 0.24 / 0.77 | 0.13 / **0.49** | −0.04 / **−0.43** |

## 3. Which readout gets gain closest to 1 while preserving ρ?

- **SupCon: τ′→0 (hard-nearest anchor).** ρ_ROI is **invariant at 0.89 across every τ′**
  (pure rescale — rank untouched), and gain rises 0.19→**0.42** as τ′↓. It plateaus ~0.42,
  not 1, because of the LOPO endpoint cap above. This is the clean, rank-preserving fix.
- **RNC: no clean rescale exists — FLAG.** Every alternative readout **moves ρ_ROI**
  (0.49 → 0.54 affine, 0.77 ridge/τ′≤0.05), and τ′=0.3 even **flips its sign** (−0.43).
  Because RNC's anchors are near-collinear, the readout *chooses* the ranking rather than
  merely rescaling it — so a higher-gain RNC grade is a **different grader**, not the same
  one at a better scale. Ridge/affine likewise change ρ on both methods (they re-fit).
- Affine barely helps (0.36→0.39 SupCon): it is fit on **training** patches, where the
  anchor readout already has gain ≈ 1 (each train patch sits on its own anchor), so it
  learns α ≈ 1 and cannot know the held-out shrink — exactly the predicted weakness vs the
  probe.

## 4. Caveat — this is calibration, NOT signal (verdict stays RED)

Fixing the scale makes ĝ span more of [0,5], but **does not touch the confound**. Under
**every** readout the inert non-ROI control still orders the passes as strongly as (or
stronger than) the ROI:

| readout | \|ρ_ROI\| | \|ρ_ctrl\| | control ≥ ROI? |
|---------|-----------|------------|----------------|
| anchor (SupCon) | 0.89 | 0.94 | yes → RED |
| anchor (RNC)    | 0.49 | 0.94 | yes → RED |
| ridge (SupCon)  | 0.77 | 0.83 | yes → RED |
| ridge (RNC)     | 0.77 | 0.83 | yes → RED |
| τ′-tuned (RNC)  | 0.77 | 0.94 | yes → RED |

`|ρ_control| ≥ |ρ_ROI|` in every row ⇒ the embedding still orders the **session**, not the
grind. **Readout scale and grinding validity are separate axes**: a range-spanning grade
looks calibrated but is the same confounded signal. The p25 RED verdict is unchanged.

## [INFERRED]
- Ridge `λ` per fold by leave-one-**train**-pass-out CV over `{1e-2,1e-1,1,10,100}`.
- τ′ sweep `{0.01,0.03,0.05,0.1,0.3}`; τ′ is the *inference* softmax temp, separate from
  training τ=0.1. τ′→0 = hard nearest-anchor (integer grades, loses sub-pass resolution).
- τ′-tuned = τ′ minimising |gain−1| subject to |ρ| ≥ |ρ_anchor|−0.1.

## Artifacts (p26)
- `scripts/p26_readout_calibration.py` — readout swaps (loss/training untouched).
- `outputs/p26_readout_calibration.png` — 4 readouts × 4 method/region panels, y=x ref.
- `cache/rnc_results.json` → new `readout_calibration` key (gains, ρ, τ′ sweep, end
  residuals, anchor cosine matrices); prior p25 keys preserved.

Reproduce: `.venv/bin/python approaches/visual_grind_grading/scripts/p26_readout_calibration.py`
