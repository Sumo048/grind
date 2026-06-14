# Schema — `reports/03c_audio_progress.json`

Consumable interface artifact for the **per-pass audio progress scalar**.
Emitted by `scripts/03c_audio_anomaly.py` (Part A); consumed by
`approaches/ar_planner/audio_progress.py` (`load_progress()`, canonical source).
**Serialization only** — it carries exactly the numbers reports/03c Part A
established; no separate analysis.

## What it is

The smoothing signal in this dataset lives in sound: contact-gated 1–10 kHz
audio band power falls as the plate smooths. The scalar published here is the
**drive-conditioned** version: per-pass median of the residual of
`log(bandpower) ~ α·log(feed) + β·log(normal_force) + c`, where the drive model
is fitted **once over all 4655 contact audio chunks pooled** (not a weak per-pass
self-fit). This removes the feed/force confound that sank the force-vibration
label. **Lower = smoother.** It is a **per-pass GLOBAL** scalar (one scene mic) —
**not** a per-patch label (Part B verdict YELLOW: single-mic per-patch structure
is fixed-mic geometry, not surface).

## Fields

| field | type | meaning |
|---|---|---|
| `signal_name` | str | identifier of the signal |
| `description` | str | human description (how the scalar is built) |
| `drive_conditioned` | bool | always `true` — feed/force regressed out |
| `drive_model` | obj | `form`, `alpha_logfeed`, `beta_lognormalforce`, `R2`, `n_contact_chunks` of the pooled fit |
| `lower_is_smoother` | bool | `true` — progress decreases as the surface smooths |
| `verdict_part_a` | `"GREEN"`\|`"RED"` | does the audio fall survive drive-conditioning? RED ⇒ consumer sets `usable=False` |
| `usable` | bool | convenience mirror of `verdict_part_a != "RED"` |
| `trend_corr_with_pass` | float | Pearson corr of the per-pass scalar vs pass index (−0.64) |
| `trend_spearman_with_pass` | float | Spearman variant (−0.63) |
| `trend_perm_p` | float | permutation p for the trend (0.023) |
| `per_pass` | obj | `pass_00`…`pass_11` → progress scalar (float). All 12 keys present. |
| `per_pass_n_contact_chunks` | obj | `pass_00`…`pass_11` → contact audio-chunk count. **Gate near-aborted passes here** (e.g. `pass_05` = 94 chunks, a 12 s pass). |
| `source` / `schema_doc` | str | provenance pointers |
| `caveats` | list[str] | global-only, single-run, bimodal, gating note |

## Consumer contract

`audio_progress.py` reads `per_pass` (all 12 `pass_NN` keys, float),
`verdict_part_a` (→ `usable`), `drive_conditioned`, `signal_name`, and
`trend_corr_with_pass`. Unknown fields are ignored, so `per_pass_n_contact_chunks`
and `drive_model` are additive and safe. If this file is absent the consumer
falls back to its own interim computation.

## Regenerate

```
OMP_NUM_THREADS=4 nice -n 10 .venv/bin/python scripts/03c_audio_anomaly.py --part A
```
Rewrites both this artifact and reports/03c_audio_and_anomaly.md from the
12-pass zarr + cached per-chunk band power. Idempotent.
