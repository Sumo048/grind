# Phase 5 — Evaluation against force-roughness ground truth

Runner: `scripts/05_evaluate.py`; full curves in `outputs/05_evaluation.json`;
figure: `05_operating_curve.png`.

## Protocol (fixed before reading held-out numbers)

- Unit: shared-layer 10 mm patch. Patches with `unstable_mean > 0.5` dropped
  (0 dropped in practice).
- Design pass **pass_00** (calibration from Phase 2 + operating τ by best F1);
  **pass_01 / pass_02 held out**, untouched by tuning.
- GT positive: patch `roughness_median` > frozen cutoff from the pass_00
  distribution (p25/p50/p75 sensitivity; per-pass splits would erase
  shrinkage by construction).
- Prediction: patch-mean combined geometric score > τ, swept τ ∈ [−1, 6].

## Results

**Rank correlation (patch geometric score vs force label):**

| pass | Spearman ρ | p | n patches |
|---|---|---|---|
| pass_00 (design) | **−0.47** | 0.003 | 38 |
| pass_01 (held out) | +0.22 | 0.12 | 50 |
| pass_02 (held out) | −0.04 | 0.87 | 18 |

On the design pass the only significant relationship is **negative** —
geometrically "rough" patches carry *lower* force-roughness. Held-out passes
show no significant relationship and the sign flips between them.

**Operating curve:** best-F1 selection on pass_00 drives τ to the sweep
minimum (−1.0 = flag everything). Across the whole sweep, precision sits at
or below the GT prevalence baseline on every pass (pass_00 below it —
worse than chance, the ρ < 0 in threshold form). The detector has **no
operating point better than "always grind"**.

**Shrinkage criterion** (mask must shrink with pass index, ~empty on final
pass): fails at *every* τ. From Phase 3 (τ=1.0): flagged point fraction
0.28 → 0.45 → 0.50; flagged patch fraction at any fixed τ is flat-to-rising
(fig. right panel: the three curves nearly coincide, pass_02 ≥ pass_00
almost everywhere). Final pass nowhere near empty.

![operating curves](05_operating_curve.png)

## Verdict

**The geometric pipeline is structurally complete and contract-compliant,
but carries no usable signal for "needs grinding" on this dataset.** Both
failure modes were predicted by reports/03_go_no_go.md:

1. The only available "scan" is TCP path scatter, which the go/no-go already
   characterized as conflating surface change with tool-path and FK noise
   (§b). Phase 2 confirmed: the score rises with pass index, tracking path
   geometry (stroke curves/turns), not surface state.
2. The GT itself is the force-roughness label the same report found
   confounded by drive conditions and non-monotone over these 3 late passes
   (§a). A negative comparison between two confounded proxies cannot
   apportion blame between them.

**No STOP condition**: results *confirm* the go/no-go report rather than
contradict it (its §b verdict was precisely that geometry is a dead end with
current sensing). Per its STOP GATE 2, what would change the picture:
recover early-pass mcaps #1–#9 (rough end of the range), a real registered
depth/scan sensor, a measured grinder TCP offset, and a fixed-feed/force
reference pass to de-confound the label.

## What survives this negative result

- `CONTRACT.md` waypoint interface + validator: consumer-ready, shared with
  the parallel approach, unchanged since first commit.
- The geometry-independent machinery — threshold → DBSCAN → boustrophedon →
  greedy TSP → dwell-weighted waypoints (`pipeline/segment.py`,
  `pipeline/coverage.py`, `pipeline/waypoints.py`) — is roughness-source
  agnostic: swap `combined` for any better per-point score (e.g. from a real
  scanner or the parallel approach's predictions) and the rest of the
  pipeline and contract hold as-is.
