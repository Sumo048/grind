# Grind grading methods on the Sandpaper WTB validation set

**Question:** does the grinding-grader read real surface texture, or a nuisance?
Run on `approaches/visual_grind_grading/sandpaper/sandpaper_patches_64.npz` (real per-grit
HIROX Ra), the three existing methods **unmodified** (losses/encoder/readout imported
verbatim from `scripts/shared_grading.py`; regression `Reg`+`cnn_perpass` copied verbatim
from `p21_native_overlap.py`, which is import-unsafe). Driver: `sandpaper/sp4_run_methods.py`.

> **Verdict up front.** On sandpaper the texture signal is **real and viewpoint-invariant**
> for all three methods — the positive control the grind rosbags never gave. The confound
> arbiter (does inert foam order by grit?) is what separates them: **SupCon GREEN,
> Regression GREEN, RNC YELLOW** — RNC's rank objective rides a per-grit nuisance that
> SupCon/Regression ignore. This is the grind failure mode, reproduced, and it fingers RNC.

![results](sandpaper_method_results.png)

---

## Setup

- **Data:** `sandpaper_patches_64.npz`, subsampled **K=30 per (grit×angle)** → 3 990 seam
  (sample) + 2 935 plate (foam) patches. [INFERRED] subsample: the frozen `train_perpass`
  does full-batch inference on ALL patches at once; 15 880 @64² OOMs the 8 GB 4060 (3.9 GB
  single activation). K=30 keeps all 19 angles for the leave-angle-out test, peak 2.7 GB.
  Fixed seed → identical patches for every method/task.
- **Training:** verbatim recipe — Adam 1e-3 wd 1e-4, bs 256, bf16 autocast, SupCon/RNC
  50 ep, Regression 30 ep, seeds {0,1,2}, anchor-distance soft-ordinal readout (contrastive)
  / per-unit mean (regression). RTX 4060, sequential (one method per process, GPU freed
  between). Splits are never random (grind p12 lesson).

## Results

| method | T1 seam ρ | T1 perm_p | T2b **foam** ρ (perm_p) | T2a contig ρ | T2a **interleaved** ρ | T2c angle acc (chance .053) | T3 pred-vs-Ra ρ | **verdict** |
|--------|-----------|-----------|--------------------------|--------------|------------------------|------------------------------|------------------|-------------|
| **SupCon**     | +0.93 | 0.007 | **+0.25 (0.59, ns)** | +0.92 | +0.95 | 0.13 | −0.94 | **GREEN** |
| **RNC**        | +0.96 | 0.003 | **−0.86 (0.024, sig)** | +1.00 | +1.00 | 0.16 | −0.89 | **YELLOW** |
| **Regression** | +0.96 | 0.003 | **−0.21 (0.44, ns)** | +1.00 | +1.00 | 0.19 | −1.00 | **GREEN** |

(ρ = Spearman of predicted-vs-true grit ordinal; foam = same protocol on inert foam;
angle acc = linear probe recovering camera angle 0–18 from the embedding.)

### Task 1 — ordinal generalization (leave-grit-out) — ALL PASS
All three order held-out grits by roughness: |ρ| 0.93–0.96, all significant (perm p<0.01).
The sandpaper texture axis **is** readable from image patches — the thing grind's 1-session-
per-pass data could never establish. RNC and Regression edge SupCon (0.96 vs 0.93).

### Task 2a — angle-nuisance invariance (leave-angle-out) — ALL PASS
Held-out camera angles, all grits both sides. **Interleaved** (even-train/odd-test, the pure
invariance probe): SupCon 0.95, RNC 1.00, Regression 1.00. Contiguous (0–12 / 13–18): 0.92 /
1.00 / 1.00. Ordering **survives viewpoint holdout** → the grader reads texture, not camera
angle/foreshortening. This is exactly the confound test grind could never run (1 session/pass
made "more ground" ≡ "later session"); here roughness is fixed per grit while angle varies
independently, and the methods pass.

### Task 2b — foam-orders-by-grit arbiter (the decisive number) — RNC FAILS
Train+grade on **inert styrofoam** foam patches (same images/lighting as each grit, zero
grinding texture), grit labels, leave-grit-out:
- **SupCon foam ρ=+0.25 (p=0.59, not significant)** — foam does NOT order by grit → SupCon's
  sample signal is texture, not per-grit lighting.
- **Regression foam ρ=−0.21 (p=0.44, ns)** — same, clean.
- **RNC foam ρ=−0.86 (p=0.024, significant)** — the inert foam orders by grit **as strongly
  as the sample** (|ρ| 0.86 ≈ seam 0.96). Each grit was a separate capture; per-grit
  exposure/WB drift is monotone-ish with grit, and RNC's rank loss latches onto it even with
  no texture present. This is the **exact grind failure signature** (non-ROI control orders as
  well as ROI ⇒ reading the session, not the surface) — reproduced, and specific to RNC.

### Task 2c — angle decodability — all mild
Angle linear-probe acc 0.13/0.16/0.19 vs chance 0.053 (2.5–3.6× chance). Embeddings carry a
little viewpoint info (Regression's 64-d backbone the most) but far too little to break the
ordering — consistent with Task 2a passing.

### Task 3 — Ra sanity — all strong
Predicted ordinal vs **real per-grit Ra** (µm, P80 dropped, NaN): ρ = −0.94 / −0.89 / **−1.00**.
Strong negative as expected (finer grit → lower Ra → higher predicted ordinal). The predictions
track measured roughness, not just the grit index. (Ra saturates P180≈P240, so this is an
auxiliary check; ordinal is primary.)

---

## Task 4 — verdicts + RNC-vs-SupCon + grind transfer

**Per-method:**
- **SupCon — GREEN.** Orders grits (0.93, sig), survives interleaved angle-holdout (0.95),
  foam does NOT order (0.25, ns). Cleanest separation of texture from nuisance.
- **Regression — GREEN.** Orders (0.96), angle-invariant (1.00), foam clean (−0.21, ns),
  best Ra (−1.00). Tied-best and confound-robust.
- **RNC — YELLOW.** Highest headline ordinal (0.96) and perfect angle-holdout (1.00), **but
  fails the foam arbiter** (foam |ρ|=0.86, sig). Its ordering ability is partly nuisance-driven.

**Does RNC's rank objective help or hurt invariance?** Both — and that is the point. On the
*sample* it helps: RNC fits the ordinal axis best (Task 1 0.96, Task 2a 1.00). But a rank loss
rewards **any** embedding direction monotone with the label, so it also locks onto a nuisance
that happens to drift monotonically with grit. The foam arbiter exposes this: SupCon foam 0.25
(ns) vs **RNC foam 0.86 (sig)** on *identical* foam patches — the only difference is the loss.
So RNC's higher sample ρ is texture **plus** per-grit lighting; SupCon's slightly lower ρ is
mostly texture. The live risk you named — "a rank method passing Task 1 but failing Task 2b" —
is realized exactly. **For a confound-robust grader, prefer SupCon or Regression over RNC**,
despite RNC's better headline number.

**Grind transfer (necessary, not sufficient).** Sandpaper patches are 64² crops of a 50 MP
DSLR photo; the real grind seam is ~41 px wide from a 1280×720 frame — **much coarser**.
Passing here means the *methods* can read a monotone roughness axis and stay angle-invariant
when the confound is decorrelated from the label. It does **not** mean they will work on grind.
**Weakest links for transfer, in order:**
1. **Resolution.** The fine-grit discrimination that drives the sandpaper score lives in
   micro-texture that already collapses at 20×41 (P120–P240 → identical yellow; see the patch
   preview). A 41-px grind seam cannot carry it. The finest-level ordering here likely will
   **not** survive grind's seam resolution — the #1 risk.
2. **The built-in per-session confound.** Grind has 1 session per pass, so the per-grit
   nuisance sandpaper only exhibits in foam is **unavoidable and label-correlated** in grind.
   The RNC foam result is a direct warning: on grind, a rank loss would ride that drift. Use
   the confound-robust loss (SupCon/Regression), and always report the non-ROI/plate control.
3. **Domain.** Yellow AlOx sandpaper speckle ≠ ground-steel grind marks; texture statistics
   differ, so a detector tuned to sandpaper grain may not read metal.

---

## Caveats
- Subsample to 3 990/2 935 patches (GPU fit); numbers are stable across 3 seeds but not the
  full 15 880-patch set. [INFERRED]
- Foam ρ negative sign is arbitrary (embedding orientation); |ρ| and its perm_p are what matter.
- 7-grit Spearman is coarse — |ρ|=1.0 is reachable; perm_p over 7! = 5 040 permutations.
- Verdict thresholds [INFERRED]: orders/invariant |ρ|≥0.70 & perm p<0.05; foam-clean = foam
  |ρ|<0.50 and seam−foam ≥0.20. See `sp5_compare.py`.

Reproduce: `sp4_run_methods.py {supcon|rnc|reg}` (sequential) → `sp5_compare.py`.
Raw: `sandpaper/sp4_{supcon,rnc,reg}.json`, `sandpaper/sp5_comparison.json`.
