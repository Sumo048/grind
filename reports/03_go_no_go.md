# Phase 3 — Go / No-Go Monotonicity Check

Passes analysed: **3** (recordings #10/#11/#13 of 13 — the only sessions with mcap data; see reports/01). Patches visited in all 3 passes: **8**.

> Hard caveat up front: 3 passes, all late in the smoothing sequence, over 8 co-visited 10 mm patches. This is a feasibility signal, **not** a powered statistical test. Treat every number below as indicative.

## (a) Force-roughness as a label — monotonic decrease across passes

Expected if the label tracks smoothing: roughness **decreases** with pass index. Observed:

| metric | value |
|---|---|
| patches strictly decreasing every pass | 0% |
| patches near-monotone decreasing (15% tol) | 0% |
| patches with last < first | 2/8 |
| median relative change first→last | -14% |
| paired Cohen's d (first−last; +=decrease) | -0.48 |
| sign-test p (roughness decreases) | 0.965 |

**The expected decrease is NOT present** — normalized roughness is flat-to-rising across these 3 passes (Cohen's d is negative = a slight *increase*; sign test gives no evidence of decrease).

Per-shared-patch normalized roughness by pass:

| patch (iu,iv) | pass_00 | pass_01 | pass_02 | trend |
|---|---|---|---|---|
| (10, 0) | 1.03e+03 | 802 | 1.27e+03 | up |
| (11, 0) | 1.05e+03 | 1.06e+03 | 1.63e+03 | up |
| (12, 0) | 994 | 1.49e+03 | 694 | down |
| (13, 0) | 1.01e+03 | 1.36e+03 | 1.87e+03 | up |
| (14, 0) | 838 | 1.5e+03 | 848 | up |
| (15, 0) | 1.22e+03 | 1.55e+03 | 1.29e+03 | up |
| (16, 0) | 1.11e+03 | 1.31e+03 | 577 | down |
| (17, 0) | 619 | 857 | 1.69e+03 | up |

### Why — normalization confound (the important finding)

| pass | raw vibration power (N²) | normalized roughness |
|---|---|---|
| pass_00 | 1102 | 985 |
| pass_01 | 1128 | 1241 |
| pass_02 | 893 | 1232 |

![roughness vs pass](03_roughness_vs_pass.png)

**Raw 20–200 Hz vibration power is essentially flat across the three passes; the rise in normalized roughness comes entirely from the `/(feed·normal_force)` normalization.** In hand-driven passes the operator pressed less hard / moved slower on the later runs, which inflates the ratio. So the label as currently defined is dominated by per-pass *drive conditions*, not by the *surface*. Two readings, both consistent with the data: (i) at passes #10–#13 the plate is already near-smooth so there is little surface roughness left to register, and/or (ii) the force-vibration channel here is driven more by spindle and contact mechanics than by surface texture. The available passes cannot separate these.

## (b) Geometric roughness resolvability

Per-pass mean of per-patch tooltip-height std (the only geometric proxy available — TCP path scatter, not an independent scan):

| pass | height std (mm) |
|---|---|
| pass_00 | 0.29 |
| pass_01 | 0.35 |
| pass_02 | 0.67 |

Change first→last: **-0.38 mm**. This proxy conflates surface change with tool-path and FK noise; it is not a clean geometric-roughness measurement.

**Depth sensor vs signal:**
- Intended depth stream (`/cam_watch/depth/image_rect_raw`): **empty in every session** (Phase 1).
- Stereo-IR fallback (option c): viable = **False**. Depth quantization ≈ **11.74 mm per disparity step** at the ~0.85 m working distance; pair unsynced (~148 ms); sparks saturate the IR.
- Per-pass material removal in fine grinding is tens of microns to ~1 mm. The depth noise floor (~11.74 mm, best case still ~mm with sub-pixel) is **1–2 orders of magnitude larger than the geometric change to detect.**

## Verdicts

**(a) Force-roughness valid as a label?  → NOT DEMONSTRATED on the available data (inconclusive, leaning negative as currently defined).** The expected cross-pass decrease does not appear: only 2/8 co-visited patches drop first→last, and raw 20–200 Hz vibration power is flat while the normalized label drifts upward — i.e. the label is being moved by per-pass feed/force differences, not by the surface. Two non-exclusive causes (object already near-smooth at passes #10–#13; vibration channel dominated by drive/spindle mechanics) cannot be separated with 3 late passes. This does **not** condemn the approach — the test is underpowered and positioned at the smooth end of the curve — but it is **not** a green light. The label must be re-evaluated on the **earlier passes (#1–#9)**, which carry the rough end of the range, and the normalization should be checked against a fixed-feed/fixed-force reference before it is trusted as a smoothing label.

**(b) Geometric roughness resolvable by this depth sensor?  → NO.** Depth is empty dataset-wide; the stereo-IR fallback has a noise floor ~1–2 orders of magnitude coarser than per-pass material removal, is unsynced and spark-saturated, and is unregistered to the robot. Geometry cannot serve as a roughness label or cross-check here. Force-roughness is the only usable per-pass surface signal.

## STOP GATE 2 — human decision required before any downstream work

1. **Do not launch downstream training/planning on the current 3-pass label yet.** The monotonicity evidence is absent and the label is confounded by drive conditions. Recommended path: **recover the missing earlier mcaps (#1–#9)** — they hold the rough end where the signal, if real, must appear — and re-run Phases 2–3. That is the test that actually settles go/no-go.
2. Decide how to handle the normalization confound: either control feed/normal-force in the label (e.g. condition on, or stratify by, drive state) or collect a reference pass at fixed feed/force. The data layer exposes raw `vib_power`, `feed`, and `normal_force` per sample so either is possible without re-extraction.
3. Geometric/depth path is a dead end with current sensing (depth empty; stereo noise floor ~1–2 orders above per-pass removal; unsynced; unregistered). If geometry is needed, it requires a hardware change — out of scope for this data layer.
4. Provide the measured grinder TCP offset so absolute surface coordinates become meaningful (cross-pass results already hold without it).