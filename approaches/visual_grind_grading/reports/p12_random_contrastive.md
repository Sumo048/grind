# P12 — Random-block split + supervised-contrastive anchor grading

Two requested variants, each with a seam vs inert-plate baseline. `p12_random_contrastive.py`
(detector-selected seam blocks, ≤40 frames/pass, ≤6000 patches/region, illumination-
normalized input, GPU SupCon).

## (1) Random-block split (instead of leave-one-pass-out)

Patch-level 80/20 random split → every pass (its session) is in train AND test
(LEAKS session identity). Spearman on held-out patches:

| region | all-12 hand / cnn | early(0–5) hand / cnn | late(6–11) hand / cnn |
|--------|-------------------|------------------------|------------------------|
| **seam**  | 0.44 / 0.78 | 0.28 / **0.36** | 0.21 / 0.12 |
| plate     | 0.21 / 0.62 | 0.05 / 0.11 | 0.17 / −0.05 |

Random split lifts everything vs LOPO (~0) — the leakage we warned of: the model
memorizes per-pass appearance. The seam beats the plate (early cnn 0.36 vs 0.11),
i.e. the seam carries some extra per-pass structure — but under leakage this is
**recognition of which session a patch is from**, not grinding generalization
(honest LOPO p10/p11 shows it vanishes on an unseen pass).

## (2) Supervised contrastive (group by pass) + anchor-distance

Encoder → 64-d L2 embedding, SupCon loss (pass = class), illumination-normalized
input. Inference: per-pass anchor = mean embedding; query's soft cosine distance to
anchors → expected pass.

| region | B1 leaky random-split ρ | B2 honest LOPO-ordinal ρ |
|--------|-------------------------|---------------------------|
| **seam**  | 0.80 | 0.52 |
| plate (inert) | 0.67 | **0.60** |

B2 (honest): train on 11 passes, embed the held-out pass, soft-nearest among the 11
anchors → predicted rank. Two findings kill it as a grinding grader:

1. **Per-pass prediction is a STEP, not a ladder.** Seam B2 predictions:
   passes 0–5 → 3.58, 2.92, 3.00, 2.80, 2.78, 2.27; passes 6–11 → 8.45, 8.48, 8.32,
   8.21, 7.84, 7.48. A held-out patch lands in the right *half* (neutral vs blue),
   but *within* each half it is flat and slightly **reversed**. The ρ=0.52 is the
   pass-6 lighting/equipment regime jump, not cumulative grinding.
2. **The inert plate scores HIGHER (0.60 > 0.52).** Bare plate-not-ROI anchors grade
   the held-out pass as well or better → the embedding encodes session/lighting
   regime (present on the plate too), not seam grinding.

## Verdict — both confirm RED

- Random-block split = memorization (leaks session); not a valid grading test.
- The contrastive anchor approach is a good **regime/session detector** (separates
  neutral 0–5 from blue 6–11, ρ≈0.5–0.8) but **not a grinding grader**: non-monotonic
  within a lighting regime and matched/beaten by the inert plate baseline.

Same root cause: **1 session per pass** → "grinding amount" ≡ "session appearance".
Distance-to-anchors therefore measures session/regime identity, which the bare plate
shares. A real grading grader needs ≥several sessions per grinding level so the
contrastive positives ("same grinding level") span *different* sessions — impossible
on this data. Reproduce: `p12_random_contrastive.py`, `outputs/p12_results.json`.
