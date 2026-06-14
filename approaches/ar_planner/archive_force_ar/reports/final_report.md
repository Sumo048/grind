# ar_planner — final report

## One paragraph

An autoregressive grinding planner was built and replayed offline on the
three available passes, **after** the Phase-3 persistence validation
returned RED and **under explicit instruction** to proceed within that
verdict's constraints. The planner is structurally complete and
contract-compliant: a pass-1 cold-start plan covers 100 % of the observed
object extent at the lane pitch, and pass-k plans turn de-confounded
previous-pass labels into a kernel-interpolated residual-roughness field,
threshold it, and emit boustrophedon/TSP waypoints through the frozen
geometric pipeline. Functionally, the replay evaluation reproduces the RED
verdict point by point: once operator drive (normal force, dwell, feed) and
the strip/edge stratum are removed — which the validation mandates, because
that is what carried the apparent persistence — the predicted field has no
correlation with the next pass's measured field (ρ=−0.02 at n=35; R²<0
everywhere), and no threshold on it yields a waypoint mask better than
"grind everything". **The honest deliverable is therefore: a working
planner harness, a validated full-coverage cold start, and quantified
evidence that on this dataset the autoregressive component adds nothing
beyond full coverage.**

## What was built (Phase 4)

- `planner.py` — `pass1` (workpiece-extent full coverage; canonical-plane
  z-band + occupancy grid + closing + largest connected component; **no**
  roughness mask, per the rung-1 negative), `passk` (de-confound → kernel
  field → τ-threshold → frozen segment/coverage/waypoints pipeline),
  `terminate` (relative-improvement status, flagged uncalibratable).
- Waypoint JSONs for the cold start and for predicted pass_01/pass_02, all
  passing the frozen CONTRACT.md `validate()` with 0 violations.
- Frozen-module reuse is verbatim and read-only; the only new geometry code
  is the occupancy mask and thin glue (`_paths`) documented in
  `p4_planner.md`.

## Verdict-constraint compliance

| constraint | status |
|---|---|
| C1 de-confound on drive + stratum (§2b set incl. dwell) | done; fit R² 0.76–0.81 — drive+stratum explain ~4/5 of patch-label variance |
| C2 10 mm kernel bandwidth, no field beyond 20 mm, unknown ⇒ grind | done; unknown fractions 0 %/1.4 % (cells), 30 %/33 % (target patches) |
| C3 termination relative-only, absolute flagged uncalibratable | done; flagged in code output, both reports, and here |
| C4 no controllability assumption, no removal simulation | done; loop simulation explicitly not performed |
| R1 no pass-1 roughness mask | done; extent-only |
| extent = workpiece, not raw TCP scatter | done; z-band + largest component (Phase 7 caught the raw-cloud bug) |

## What replay showed (Phase 5)

1. **Field accuracy:** de-confounded prediction ρ=−0.02 (p=0.56, n=35) for
   pass_00→01; R² negative on every subset. The raw-label control run
   through identical machinery reproduces p3's artifact-carried persistence
   (ρ=+0.59, p=0.0008) — pipeline verified, signal correctly attributed.
   No contradiction with the validation; the STOP rule was checked
   programmatically and did not fire.
2. **Masks:** best F1 equals the always-grind baseline at every GT cutoff
   on both predicted passes; the AR field never beats full coverage.
3. **Coverage sanity:** pass-1 plan covers 100 % of occupancy cells at the
   10 mm lane pitch (≥95 % required); 33 waypoints, 0.19 m path, 10.8 cm²
   over the corrected workpiece seam.
4. **Loop simulation:** impossible on this data (full-coverage human passes,
   no targeted-grind outcomes); not simulated.

## Image overlay (Phase 6 object-frame + Phase 7 camera)

Object-frame figures (`reports/p6_*.png`) show the pipeline stages on the
real data: cloud→mask→coverage path, and labels→de-confounded
residual→kernel field→plan. The camera overlay (`reports/p7_*.png`) places
the plan on the actual color frame via an **illustrative seam-anchored
similarity** — metric registration is impossible here (no extrinsics; glow
tracking fails, corr(object-u, glow-x)=+0.17 because the seam is along the
camera axis and the LED sits on the tool body; details in p7_image_overlay.md
and reports/shared_layer_issues.md). **Phase 7's real value: projecting the
plan onto the plate caught a planner bug** — the pass-1 extent had been built
from the raw TCP cloud and wrongly targeted the fixturing-clamp arc and an
off-plate blob alongside the seam. Fixed with the canonical-plane z-band +
largest-connected-component extent; the corrected plan covers the seam only.

n honesty: every cross-pass number rests on 27 (00→01) and 8 (01→02)
co-visited patches from passes #10–#13 of 13 — the smooth end of the
sequence. CIs in `cache/p5_eval.json` and the Phase-5 report.

## What deployment would test that replay cannot

Replay on these three human passes can validate *plumbing* (contract,
coverage geometry, field mechanics) but none of the planner's load-bearing
premises. Deployment — robot-driven, even a handful of passes — would test:

1. **Controllability** (the core premise): does planned effort (dwell,
   force, lanes) actually reduce the subsequent label at targeted patches?
   Observationally absent here (§5); only interventional passes can
   establish it.
2. **Drive-decoupled labels:** with commanded force/feed held constant, the
   §2b confound is broken *by construction* — the first measurement of
   whether any surface-attributable roughness signal exists in the F/T
   channel at all.
3. **Transfer of the persistence structure:** whether any cross-pass field
   structure survives when the operator's spatially persistent drive habit
   is gone (the validation's central attribution).
4. **Unknown-cell policy cost:** the unknown⇒grind rule is conservative;
   deployment would measure how much redundant grinding it causes vs how
   many misses it prevents.
5. **Termination calibration:** a relative-improvement threshold (now an
   arbitrary 0.9) can only be set against passes that actually progress
   from rough to smooth — i.e. data spanning the rough end (missing passes
   #1–#9, the standing STOP GATE 2 condition) or new robot-driven passes.
6. **Closed-loop convergence:** plan → grind → re-measure → re-plan, with
   targeted (non-full-coverage) passes — the loop replay cannot enter.

## Standing limitations / what would change the picture

Unchanged from the validation and the shared-layer reports: recover mcaps
#1–#9 (rough end), robot-driven or force/feed-controlled passes, a label
demonstrably decoupled from concurrent drive, registered vision/depth, a
measured TCP offset. Until at least one of those exists, this planner
should be treated as **full-coverage with paperwork**: the cold-start pass
is its only component with demonstrated value.

## Artifacts

- `planner.py`; `scripts/p5_eval.py`, `scripts/p6_visualize.py`,
  `scripts/p7_image_overlay.py` (seeded, CPU ≤4 threads)
- `outputs/waypoints_pass1_full_coverage.json`,
  `outputs/waypoints_pred_pass_01.json`, `outputs/waypoints_pred_pass_02.json`
- `cache/p5_eval.json`, `cache/p7_registration.json`
- `reports/p4_planner.md`, `p5_evaluation.md`, `p5_operating_curve.png`,
  `p6_visualizations.md` + `p6_*.png`, `p7_image_overlay.md` + `p7_*.png`
- Phase 3 (pre-existing): `scripts/p3_validate.py`, `cache/p3_results.json`,
  `reports/p3_persistence_validation.md`
