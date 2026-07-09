# Value-Function Approach — Phase 0 Verdict: **RED (structural)**

**Date:** 2026-06-30
**Scope:** Ordinal grind value-function over image patches (the "fresh approach").
**Result:** STOP before Phase 1. The dataset does not have the structure this
approach is built on. Verdict is structural, not empirical-marginal — no training
can fix it.

---

## 1. The fatal mismatch (flagged as instructed)

The approach brief assumes:

> "Multiple SESSIONS. Each session = multiple PASSES = monotone grind progression.
> WITHIN-session pass order = strong trusted ordering signal. CROSS-session link =
> WEAK: only endpoints. Multi-session is the lever that makes confound beatable
> (session ≠ grind state now, unlike single-run)."

The actual dataset (confirmed against `WIDE_PATCH_DATASET.md` §1 and
`data/processed/02_build_summary.json`) is the **exact opposite**:

| assumed | actual |
|---|---|
| many sessions, each holding a multi-pass progression | **1 session ↔ 1 pass, bijective** |
| within-session pass order = trusted signal | each session has exactly **one** pass label → no within-session order exists |
| cross-session endpoints comparable (start≈unground, end≈ground) | no per-session start/end; each session **is** a single grind level |
| session ≠ grind state (the "lever") | **session == grind state, perfectly aliased** |

Build summary is a flat list of 12 entries, one (pass, session) each:

```
pass_00 ↔ grinding_20260605_154259
pass_01 ↔ grinding_20260605_154537
...
pass_11 ↔ grinding_20260605_160103
```

12 grinding rosbags = 12 passes, one-to-one. (13th bag `..._150232` = setup, excluded.)

**Consequence:** the brief's "lever" does not exist. This is precisely the
single-run confound the brief believed it had escaped — and here it is unbeatable,
because the label (grind amount) is a deterministic function of the session, so any
per-session nuisance (exposure, white balance, sensor drift, and the pass-6
neutral→blue-LED + equipment step) is perfectly correlated with the label and
cannot be separated from it.

---

## 2. Every Phase-0 sub-check is degenerate under 1:1

The Phase-0 checks were defined over the assumed multi-session structure. Under the
real bijective structure they are not "hard," they are **ill-posed**:

- **(a) Nuisance baseline, "per-session AND pooled."** "Per-session" == "per-pass"
  (one source each) → degenerate. Pooled nuisance baseline is the *only* meaningful
  variant, and it is already known to be ~ceiling (see §3).
- **(b) Session-leakage probe ("predict which SESSION → want ~chance").** session ==
  pass label. Predicting session **is** predicting the target. A session-invariant
  encoder is therefore a grind-*blind* encoder. The objective is self-contradictory:
  you cannot want both "features predict grind" and "features can't predict session"
  when the two are the same variable. Guaranteed-fail by construction, not by data.
- **(c) Endpoint comparability (cluster all session-START / all session-END).** No
  per-session grind endpoints exist (each session = one level). Not applicable.

So Phase 0 cannot even be *run* as specified. There is nothing to train that would
change the answer.

---

## 3. Corroborating evidence already on disk (independent confirmations)

This is not a new or marginal finding — three independent artifacts in this dir
already establish it:

1. **Inert-region nuisance baseline** — `outputs/p0_within_regime_results.json`.
   Regions that contain **no seam** (bare background table, bare plate) order the
   passes about as strongly as anything:

   | inert region | early(0-5) texture ρ | late(6-11) texture ρ |
   |---|---|---|
   | `bg_table_right` | **−0.895** | **−0.979** |
   | `bg_table_bot`   | −0.892 | −0.928 |
   | `strip_plate`    | −0.666 | −0.741 |

   |ρ| ≈ 0.7–0.98 on **inert background** = the nuisance baseline is at ceiling.
   Any seam "signal" lives under this. (Sign flips positive on all(0-11) only
   because the pass-6 regime step dominates — a regime detector, not a grader.)

2. **Decisive dense test** — `WIDE_PATCH_DATASET.md` §7.2 / `p16b_dense_wide`.
   On dense clean frames (passes 0–5), seam hand-features give ρ=−0.142 (perm
   p=0.172) while the inert plate baseline gives −0.702; CNN gives seam +0.543 vs
   plate −0.429, and at W=60 plate (+0.600) nearly matches seam (+0.714). Hand and
   CNN **disagree on identical data** → no robust signal; both read per-session
   exposure drift present on the inert plate.

3. **Prior verdict chain** — `reports/p4_constant_light_negative.md`,
   `p5_clear_difference_is_nuisance.md`, `p16_wide_patches.md`: visual grading RED,
   same root cause (1 session/pass).

All three agree with §1.

---

## 4. Verdict

**Phase 0 = RED (structural). STOP. Do not proceed to Phase 1.**

Phase 1's three losses each require structure this data lacks:
within-session rank (no within-session order), cross-session endpoint anchor (no
endpoints), ranked-contrastive session-invariance (session = label, so invariance
= label-blindness). Building the model would optimize against a confound it cannot
defeat and would, at best, re-detect session/regime — exactly the prior failures.

## 5. What a rescue actually needs (unchanged from `WIDE_PATCH_DATASET.md` §7)

Re-collection, not re-modeling:

- **≥ several independent sessions per grind level** (so a grind level spans
  multiple sessions and the brief's "lever" genuinely exists). This is the one
  thing that makes the confound beatable.
- Exposure / white-balance **locked**; constant neutral light (no blue LED).
- Single grinder across all levels (no pass-6-style equipment step).
- A guaranteed grinder-lifted **clean frame per pass**, including late passes
  (currently passes 6–11 have **zero** clean frames).

Only after such a collection does the multi-session value-function plan become
well-posed. [INFERRED] With that structure, the brief's Phase 0 → Phase 1 design is
sound; the blocker is purely the data, not the method.
