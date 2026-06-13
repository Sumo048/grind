# Phase 3 — Go / No-Go Monotonicity Check

Passes analysed: **12** of 13 recordings (150232 dropped — 1.7 s aborted). Sessions are start-time ordered, so pass 0 is the **first / roughest** grinding pass and pass 11 the **last / smoothest**. This is the full smoothing progression — the decisive test the earlier 3-pass report could not run.

Per-patch test follows the spec: patches visited in **≥ 3 passes**. 71 of 158 10 mm patches qualify (vs 8 co-visited in the 3-pass run) — now adequately powered.

## Verdict (a): **NO — signal trends OPPOSITE to smoothing (well-powered)**

## (a) Force-roughness as a label — does it decrease across the progression?

If the label tracks smoothing, both the raw vibration and the normalized label should **fall** as pass index rises. Observed (per-pass medians over each pass's coverage):

| quantity | trend corr w/ pass | first→last | reading |
|---|---|---|---|
| raw 20–200 Hz vib power | **+0.67** | +358 | rises with smoothing |
| normalized roughness label | +0.41 | — | rises with smoothing |

Per-patch trend over patches seen in ≥3 passes (**N=71**):

| metric | raw vib power | normalized label |
|---|---|---|
| patches with negative slope | 4% | 42% |
| patches lower at last obs than first | 8/71 | 32/71 |
| sign-test p (decrease) | 1.000 | 0.829 |

Paired Cohen's d (first−last, + = decrease): **-0.16**. Median relative change first→last: **-10%**.

![roughness vs pass](03_roughness_vs_pass.png)

**The force-vibration signal trends the WRONG WAY.** Raw 20–200 Hz vibration power *rises* with pass index (corr +0.67; only 8/71 patches end lower than they start), and the normalized label shows no significant decrease (sign-test p=0.83). This is **not** the underpowered/ambiguous picture of the 3-pass run: with 71 qualifying patches across the full rough→smooth progression, the absence of the expected decrease is a **well-powered negative**. The earlier hope — that fixing the `/(feed·normal_force)` normalization would uncover a hidden decrease — does not survive: the *raw, un-normalized* vibration itself increases with smoothing. So force-vibration roughness, as captured here, is not a monotone smoothing label.

Plausible mechanisms (for the downstream team, not resolvable in the data layer): as the plate smooths the disc rubs/burnishes rather than bites, raising chatter; or vibration is dominated by spindle/feed dynamics and contact stiffness rather than surface texture; or the human varied attack as the surface changed. Any of these breaks the rough→high-vibration assumption.

## (b) Geometric roughness resolvability

Per-pass mean per-patch tooltip-height std (the only geometric proxy — TCP path scatter, not an independent scan):

| pass | height std (mm) |
|---|---|
| 0 | 3.39 |
| 1 | 0.30 |
| 2 | 0.34 |
| 3 | 0.24 |
| 4 | 0.51 |
| 5 | 0.02 |
| 6 | 0.63 |
| 7 | 0.46 |
| 8 | 0.33 |
| 9 | 0.55 |
| 10 | 0.34 |
| 11 | 0.61 |

These are sub-mm and dominated by FK/path noise — no monotone geometric signal. **Depth sensor vs signal:**
- Intended depth stream (`/cam_watch/depth/image_rect_raw`): **empty in every session** (Phase 1).
- Stereo-IR fallback (option c): viable = **False**. Depth quantization ≈ **11.74 mm / disparity step** at ~0.85 m; pair unsynced (~148 ms); sparks saturate the IR; camera unregistered to the robot.
- Per-pass material removal in fine grinding is tens of microns to ~1 mm — **1–2 orders below the ~11.74 mm depth noise floor.**

## Verdicts

**(a) Force-roughness valid as a label?  → NO — signal trends OPPOSITE to smoothing (well-powered).** Across 12 passes spanning the full rough→smooth range and 71 qualifying patches, the force-vibration roughness does not decrease as the object smooths — the raw signal trends upward (corr +0.67). This is now a powered result, not the earlier underpowered guess. Force-roughness as currently defined is **not** a valid monotone smoothing label for this object/setup.

**(b) Geometric roughness resolvable by this depth sensor?  → NO.** Depth empty dataset-wide; stereo-IR floor ~1–2 orders coarser than per-pass removal, unsynced, spark-saturated, unregistered.

## STOP GATE 2 — human decision required before any downstream work

1. **The go/no-go is now answered, and it is negative for the force-roughness label.** The missing-data caveat is gone (12 passes, full range, 71 patches). Downstream approaches that assume force-vibration decreases monotonically with smoothing should **not** launch on this dataset as-is.
2. **New lead — the signal is in audio, not force.** Phase 3b (run on all 12 passes) confirms the force negative holds under drive-conditioning, but finds the **1–10 kHz grinding-audio band power falls with pass index (corr −0.68)** — the only modality that decreases as the object smooths (F/T vibration rises, accel flat). It is global (per-pass, not per-patch) and not yet drive-conditioned, so verify before trusting — but the downstream roughness label should probably come from **sound**. See reports/03b_label_robustness.md.
3. Geometric/depth path is a dead end with current sensing — needs a hardware change (registered, synced, spark-tolerant depth), out of scope for this data layer.
4. Grinder TCP offset still unmeasured; cross-pass results hold without it (constant offset cancels), only absolute surface coordinates are biased.