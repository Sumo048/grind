# Phase 3b — Label Robustness (full 12-pass run)

In-scope data-layer follow-up to reports/03_go_no_go.md, now on the full **12-pass** progression (rough pass 0 → smooth pass 11). This re-runs the two checks that, on 3 late passes, had hinted the negative might be a normalization artefact: (1) a fitted drive-conditioned label, (2) independent sensors. No downstream modelling; STOP GATE 2 stands.

> The 3-pass version of this report saw the drive-conditioned residual *reverse* to a weak decrease. That flip does **not** survive the full progression — see below.

## 1. Drive-conditioned label (removing the normalization confound)

Pooled model over all contact samples of all passes: `log(vib_power) = α·log(feed) + β·log(normal_force) + c`.

- α (log feed) = **0.07**, β (log normal_force) = **0.55**, model R² = 0.24.
- Fitted exponents are still far from the (1, 1) the original ratio label assumed, so that ratio remains mis-normalized — but with the rough passes in, the drive model now spans a far wider feed/force range.

Drive-conditioned residual (surface-attributable vibration), mean per pass over patches seen in ≥3 passes (**N=71**): -0.23 → -0.27 → -0.08 → -0.04 → -0.04 → +0.17 → -0.12 → +0.24 → +0.14 → +0.05 → +0.14 → +0.14 (log units).

- Trend correlation with pass index: **+0.77**
- Patches with negative residual slope: 10%. Patches lower at last obs than first: 11/71.

→ **The 3-pass flip does not hold.** Drive-conditioning the label does **not** produce a cross-pass decrease over the full progression (trend +0.77, only 11/71 patches down). The earlier reversal was an artefact of 3 late, near-smooth passes and a low-R² self-fit. Correcting the normalization does not rescue the label.

## 2. Independent-sensor corroboration — and a divergence

Contact-gated band power/RMS per pass, trend = correlation with pass index (− = falls as the object smooths). The three modalities **do not agree**:

| sensor | band | trend corr w/ pass | reading |
|---|---|---|---|
| F/T vibration (Phase 3) | 20–200 Hz power | **+0.67** | rises ↑ |
| ee_accel (200 Hz) | 20–90 Hz RMS | -0.17 | flat |
| audio (44.1 kHz) | 1–10 kHz power | **-0.68** | falls ↓ |

**The audio channel falls ~monotonically with smoothing (corr -0.68) — the only sensor that behaves like a roughness signal.** F/T vibration rises, the accelerometer is flat, but the grinding *sound* gets quieter in the 1–10 kHz band as the plate smooths. This is the most promising lead in the dataset and was invisible on 3 late passes.

Caveats before treating audio as the label (all real):
1. **Global, not spatial** — one scene microphone; it gives a per-pass progress level, **not** the per-waypoint roughness the project needs.
2. **Not yet drive-conditioned** — later passes may use lower feed/force and so be quieter regardless of surface; the same confound that sank the F/T ratio could inflate this correlation. Audio band power must be regressed on feed/force before it is trusted.
3. **Single run** — n=12 passes, one object; no repeat to rule out drift (tool wear, spindle warmup) tracking pass index.

## 3. Patch-size sensitivity

Patches seen in ≥3 passes, and the fraction whose raw vib power fell first→last, across patch sizes:

| patch size (m) | qualifying patches | raw-vib decreased first→last |
|---|---|---|
| 0.010 | 70 | 9/70 |
| 0.015 | 49 | 6/49 |
| 0.020 | 33 | 6/33 |
| 0.030 | 25 | 3/25 |

The minority-decrease pattern is **stable across patch sizes** now that each size has tens of qualifying patches — not a 10 mm artefact.

## Conclusion

On the full 12-pass progression, the **force-vibration** negative is robust: it holds after correcting the normalization (the 3-pass flip was a small-sample artefact — drive-conditioned residual now trends +0.77 *up*), and across patch sizes. F/T vibration does not track smoothing for this object/setup.

**But the audio channel does** — 1–10 kHz contact band power falls with pass index (corr -0.68), the one modality that decreases as the surface smooths. The headline for go/no-go therefore flips from a flat negative to a **redirect**: the smoothing signal in this dataset lives in *sound*, not force. It is global (per-pass, not per-patch) and not yet drive-conditioned, so it is a lead to verify, not a finished label.

Carry-forward for the downstream team:
1. **Do not** use force-vibration as a monotone smoothing label here.
2. **Investigate audio** as the roughness/progress signal: first drive-condition it (regress band power on feed/normal_force) to rule out the feed/force confound; if it survives, it is a per-pass progress label. A per-waypoint version needs a spatially-resolved or beam-formed mic, which this single channel is not.
3. Mechanism of the F/T *upward* trend (burnishing/chatter vs spindle/feed dynamics) is open; raw `vib_power`, `feed`, `normal_force`, `ee_accel`, `audio` per-sample channels are in the dataset for that.
4. STOP GATE 2 stands: a human should read this and reports/03 before any downstream approach launches.