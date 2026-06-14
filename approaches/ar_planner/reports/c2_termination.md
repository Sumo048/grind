# ar_planner C2 — audio-based termination

Runner: `planner.py terminate`; interface `audio_progress.py`; evaluation
`scripts/c_eval.py`; figure `c_termination.png`. The only data-driven part of
the planner.

## Interface (the deliverable that is ready now)

Termination consumes a **per-pass audio progress scalar** through one seam,
`audio_progress.load_progress()`, so the signal can be swapped without touching
`planner.py`. Source priority:

1. **Canonical (now active)** — `reports/03c_audio_progress.json` (and/or
   `data/processed/03c_results.json` Part A), published by the shared layer.
   reports/03c Part A is **GREEN**, so this is what `terminate` now uses; the
   `usable`/`verdict_part_a` field drives the GREEN/RED switch below. The swap
   from interim → canonical needed **no code change**.
2. **Interim (fallback compute)** — if neither canonical artifact exists, the
   scalar is self-computed from the `/audio/raw` mcaps (reports/03b method +
   per-pass drive-conditioning), cached in `cache/audio_progress_interim.json`,
   flagged interim. Superseded now that 03c is published.

## Termination rule

`progress(pass)` falls as the plate smooths (lower = smoother). Stop at the
first pass whose progress reaches the **smooth-end level** τ, where τ is
calibrated on the last `N_CALIB_SMOOTH=3` (smoothest) **valid** passes
(τ = mean of their progress). A **contact-coverage gate** (≥ 0.3 × median
contact-chunk count) excludes passes whose audio measurement has too little
contact to be trusted (shared_issues #7). Two readings: **first-crossing**
(first valid pass ≤ τ) and **sustained** (first valid pass from which all
remaining valid passes stay ≤ τ). If the Part-A verdict is **RED** (audio was
just feed/force taper), `audio_progress` returns `usable=False` and `planner`
**falls back to an operator pass-count** (`FALLBACK_PASS_COUNT`, default 8) —
implemented and flagged.

## Replay on the 12 passes (CANONICAL 03c signal + contact gate)

**Signal source now canonical.** reports/03c Part A landed **GREEN** and the
interface picks up `reports/03c_audio_progress.json` (= the drive-conditioned
1–10 kHz residual, pooled **4655-chunk** drive model log bp = 0.47·log feed +
5.66·log nf + c). No code change — re-running `terminate` switched from the
interim self-compute to the canonical artifact automatically. Trend corr with
pass **−0.64** (Spearman −0.63, perm p 0.023); the audio fall **survives**
drive-conditioning (raw −0.69 → residual −0.64). This is a real upgrade over
the interim (−0.32): conditioning on the *pooled* model, not a 12-point
self-fit.

**Contact gate (shared_issues #7).** A pass may trigger/calibrate termination
only if its audio measurement has enough contact: ≥ 0.3 × median contact-chunk
count (= 108). Per-pass contact chunks: 663, 146, 552, 407, 606, **93**, 772,
313, 234, 415, 198, 209 — the gate **excludes exactly pass_05** (93 < 108; next
lowest is pass_01 at 146, so the result is insensitive to the gate value
anywhere in (93, 146]).

Canonical drive-conditioned residual per pass (lower = smoother):

| pass | 0 | 1 | 2 | 3 | 4 | 5* | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| residual | +2.29 | +1.19 | +0.58 | +0.01 | **−1.36** | −2.53* | +0.07 | −0.58 | −1.51 | −1.51 | −0.22 | −1.19 |

(\* pass_05 gated out.) τ = −0.97 (mean of the last 3 *valid* passes 9/10/11).
**First trigger: pass_04. Sustained trigger: pass_11.**

## Did the gate fix it? Partly — and the honest limit is now visible

- **The gate removes the spurious pass_05 stop.** With the canonical signal the
  first-crossing trigger pass now moves **monotonically** with τ (0→1→2→3→4
  across the sweep, `c_termination.png` right) instead of jumping to the
  pass_05 anomaly. The "stop at a near-aborted pass" failure is gone.
- **But a single threshold still cannot mark the smooth end on this one run.**
  The residual is **non-monotonic**: it rebounds at pass_06 (+0.07) and pass_10
  (−0.22) — drive conditioning cannot remove these (the bumps are not
  feed/force taper). So at the calibrated τ=−0.97 the **first-crossing
  (pass_04) and the sustained trigger (pass_11) diverge by 7 passes**: no τ
  exists that triggers late *and* stays triggered. Termination would either
  fire early (pass_04) or only at the final pass.
- **Root cause is run length, not the rule or the signal.** The signal is now
  validated (−0.64, GREEN) and the anomaly is gated out; what remains is that
  **n=12 passes of one object, one run** cannot separate the smoothing trend
  from pass-to-pass acoustic variation (chatter, room coupling, tool-wear /
  warmup; 03b caveat 3, 03c B5 reverb caveat). Calibrating a robust stop level
  needs the spread *across runs*, which a single run does not provide.

## End state: wired, validated signal, gate working — needs repeat runs to calibrate

The honest status:
- ✅ Interface consumes the **canonical, drive-conditioning-validated** audio
  signal (03c Part A GREEN, −0.64); swap was automatic.
- ✅ Contact-coverage **gate** removes the pass_05 data-quality artifact; the
  trigger is now monotone in τ.
- ❌ A single threshold still cannot robustly mark the smooth end on **one**
  run — first-crossing and sustained triggers diverge because the validated
  residual is non-monotonic across these 12 passes.

What would close it: **repeat runs** (≥ a few rough→smooth sequences) to
calibrate τ from the cross-run smooth-end distribution; that is the only
missing ingredient and it is a data-collection task, not a planner one. Per
03c Part B (YELLOW) there is also **no per-patch** audio label — termination
stays global. Until repeat runs exist, the operator default remains the
**pass-count fallback** (`FALLBACK_PASS_COUNT`), with audio termination wired
and validated, ready to arm once τ can be calibrated.
