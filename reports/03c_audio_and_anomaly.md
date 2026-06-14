# Phase 3c — Audio signal, per-patch feasibility, pass-0 anomaly

ANALYSIS ONLY (STOP GATE 2 stands). Reuses the 12-pass `surface_dataset.zarr` and streamed bag audio; per-chunk band-power scalars cached in `data/processed/03c_audio_cache/`.

## A. Is the audio fall surface, or feed/force taper?

The −0.68 cross-pass audio fall (reports/03b) could be the grinding getting *gentler* across passes rather than the surface smoothing. Settling it directly.

### A1. Per-pass drive conditions (never reported before)

| pass | median feed (mm/s) | median normal force (N) |
|---|---|---|
| 0 | 16.0 | 36.1 |
| 1 | 9.4 | 41.7 |
| 2 | 16.1 | 52.0 |
| 3 | 14.2 | 53.9 |
| 4 | 13.3 | 37.9 |
| 5 | 8.6 | 37.1 |
| 6 | 13.1 | 33.2 |
| 7 | 14.2 | 44.3 |
| 8 | 16.6 | 38.6 |
| 9 | 12.5 | 38.9 |
| 10 | 11.5 | 39.8 |
| 11 | 11.3 | 41.3 |

Trend with pass index (Pearson corr; first→last change): feed **-0.19** (-4.7 mm/s), normal force **-0.23** (+5.2 N over a non-monotonic series).

→ **No strong drive taper in either** (|corr| < 0.25 for both; medians scatter 9–17 mm/s and 33–54 N without a clear ramp). There is little taper to explain the −0.69 audio fall — but since the force-vib residual in 03b trended *more* positive than raw (+0.77 vs +0.67), the mild feed drift is real and is conditioned out below regardless.

### A2. Drive-conditioned audio

Pooled over **4655** contact audio chunks: `log(bandpower) = α·log(feed) + β·log(normal_force) + c`.

- α (feed) = **0.47**, β (normal force) = **5.66**, R² = 0.58. The steep β is **real, not a between-pass artefact**: fit *within* each pass it holds (median within-pass R² = 0.77, feed/force collinearity only 0.25). Audio power scales steeply with contact force, weakly with feed.
- Raw audio band power per pass: trend corr **-0.69** (Spearman -0.45; log-mean variant -0.31 — sign robust to the statistic, though per-chunk power is bimodal so median and mean differ in magnitude).
- **Drive-conditioned** residual per pass: trend corr **-0.64** (Spearman -0.63, permutation p = 0.023).

### A3. Verdict — audio as a per-pass progress label

**GREEN (qualified).** The audio fall **survives** drive-conditioning (raw -0.69 → residual -0.64): feed/force barely taper across passes (A1), and after removing them the 1–10 kHz band power still trends down across the smoothing progression. The fall happens at ~constant drive, so it is consistent with a genuine surface effect, not a gentler grind. Qualifications: it is a *per-pass global* label (one mic), a *single run* (no repeat to rule out tool-wear/warmup tracking pass index), and per-chunk power is bimodal. Part B tests whether any spatial/per-patch structure exists; B5 notes a single channel cannot separate direct contact sound from room reverb.

**Interface artifact.** This per-pass scalar is serialized to `reports/03c_audio_progress.json` (schema: `reports/03c_audio_progress.schema.md`) — the consumable the planner (`approaches/ar_planner/audio_progress.py`) polls. It carries the pooled-4655-chunk-model residual `per_pass` series, `verdict_part_a=GREEN`, the `usable` flag, and `per_pass_n_contact_chunks` so a consumer can gate near-aborted passes (e.g. pass_05 = 94 chunks). Serialization of Part A only — no new analysis.


## B. Can a single mic give a per-patch audio label?

One scene mic gives a per-pass scalar, but the grinder is the sound source and its TCP position is known at 500 Hz — so the audio time axis may double as a spatial axis. Testing per-window attribution.

### B1. Geometric feasibility

Median TCP speed in contact: **14.1 mm/s**. The native audio chunk is **46 ms** (2048 samp @ 44.1 kHz), and chunks arrive only every ~100 ms (≈46% duty), so the chunk *is* the short-time window (arbitrary windows can't span the gaps).

- Tool travel per 46 ms window: **0.66 mm** (per 100 ms: 1.41 mm) — both ≪ half a 10 mm patch (5 mm). **Geometrically sound** [INFERRED window = native chunk].

### B2–B3. Short-time band power → patch, variance decomposition

Computed drive-conditioned short-time residual for **4655** contact chunks, each mapped to its TCP (u,v) patch. Variance of the residual splits as:

- **within-pass: 58%**, between-pass: 42%.

Within-pass variance is substantial, so there *is* sub-pass variation. But that could be spatial (patch), residual force variation, chatter, or reverb — B4 tests whether it is spatially *persistent*.

### B4. Cross-pass per-patch persistence

For patches visited in ≥3 passes, each patch's residual is centred within its pass (its loud/quiet *anomaly* vs that pass's mean), then we ask whether a patch keeps the same anomaly across the passes that visit it. Metric: ICC(1) over patches; significance by region-blocked permutation (shuffle anomalies among patches within pass × iv-tertile).

- patches with ≥3 coverage: **65**
- raw persistence **ICC = +0.67**, region-blocked permutation **p = 0.000** (2000 perms) — strong and highly significant.

That looks GREEN at first glance. **But two checks say the persistence is not a surface label:**
- **Fixed-mic geometry confound:** the per-patch anomaly is largely explained by the patch's *position* — regressing it on patch (u,v) gives R² = **0.41**. A patch sits at a fixed distance/angle from the one scene mic on *every* pass, so its acoustic transfer is pass-invariant by construction. That alone manufactures high ICC with zero surface content.
- **Weak/ambiguous surface corroboration:** the audio per-patch anomaly only weakly tracks the force-vibration per-patch anomaly (corr = **+0.38**) — and force-vibration is itself *not* a validated roughness signal here (reports/03), so even this weak agreement is not evidence of surface texture.
- **No smoothing trend:** per-patch anomaly slope is negative in only 51% of patches (≈ chance) — the persistent structure does not fade as the surface smooths.

**YELLOW — spatial structure present but confounded, not a usable per-patch surface label.** The strong ICC is reproducible *acoustic geometry* (patch→fixed-mic transfer, position R² above) more than surface texture: it only weakly tracks force-vibration spatial structure and does not decrease as the surface smooths. So the single mic gives a solid **per-pass** progress signal (Part A) and a reproducible **spatial fingerprint of the mic layout**, but **no per-patch roughness/smoothing label**. The supervised/persistence/spatial-planner approaches should **not** treat per-patch audio as a surface target on this single-mic data.

### B5. Reverb / smear caveat

A single channel cannot separate direct contact sound from room reflection and machine-body resonance. Even the B4 result is **necessary-not-sufficient**: apparent persistence could ride on pass-invariant room acoustics rather than the surface, and absence could be reverb smearing a real signal. A mic array / contact mic would be needed to settle it.


## C. The pass-0 geometry anomaly

reports/03 (b) lists pass 0's tooltip height-std at **3.39 mm**, ~10× every other pass, and reads it as possibly mm-scale scatter on the roughest plate. It is **an outlier/statistic artifact, not real surface scatter.** Pass 0's *median* per-patch height std is **0.12 mm** while its *mean* is **3.39 mm** — the mean is dragged up by a handful of patches whose std reaches 20–32 mm but whose MAD is ~0–6 mm (a few centimetre-level samples among otherwise tight points). Robust measures agree it is sub-mm: mean within-patch MAD = **0.57 mm**, and despiking at 5·MAD collapses the mean std to **0.37 mm** — squarely in the other passes' range (0.02–0.41 mm despiked). The spikes are brief off-plane samples the force contact-gate admitted during lift/transition motion, concentrated in pass 0 because it is the longest (130 s, 57 contact segments) and roughest hand pass. This does **not** revive geometry — even the robust ~0.4 mm is TCP/FK path scatter, not an independent scan, and still dwarfs the tens-of-µm per-pass removal — but reports/03 (b) should report a robust within-patch scatter (MAD/despiked) rather than the outlier-sensitive std, under which the pass-0 entry is ~0.4 mm like the rest, not an anomalous 3.39 mm.


## STOP GATE
Analysis complete; STOP GATE 2 stands. **Part A = GREEN** (audio is a usable per-pass progress label, survives drive-conditioning). **Part B = YELLOW** (no usable per-patch audio *surface* label on single-mic data — strong persistence is mostly fixed-mic geometry, no smoothing trend). Part C corrects the pass-0 height-std one-liner (outlier artifact, robustly ~0.4 mm). A human reads A/B before 2B / persistence / spatial-planner work resumes.
