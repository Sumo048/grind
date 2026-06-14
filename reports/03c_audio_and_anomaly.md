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

