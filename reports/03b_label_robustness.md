# Phase 3b — Label Robustness (follow-up to go/no-go)

In-scope data-layer follow-up to reports/03_go_no_go.md. Still 3 late passes (#10/#11/#13) — the conclusions inherit that limitation — but they test whether Phase 3's no-decrease reading was real or an artefact of the label normalization. No downstream modelling; STOP GATE 2 still stands.

## 1. Drive-conditioned label (removing the normalization confound)

Pooled model over all contact samples: `log(vib_power) = α·log(feed) + β·log(normal_force) + c`.

- α (log feed) = **0.04**, β (log normal_force) = **0.70**, model R² = 0.23.
- The original label divided by `feed¹·normal_force¹`; the fitted exponents are far from (1, 1), confirming that ratio **over-corrects** and injects drive-condition variance into the label.

Drive-conditioned residual (surface-attributable vibration), mean over 8 shared patches, by pass: **+0.14 → +0.11 → -0.05** (log units, monotone decreasing). Patches decreasing first→last: **6/8**.

→ **This reverses the raw-ratio reading.** With the confound properly removed, a weak *decreasing* trend emerges that the raw ratio label masked — the original `/(feed·normal_force)` label was mis-normalized (feed exponent ≈ 0, not 1), and that mis-normalization, not the surface, drove its upward drift. Caveats remain heavy: the drive model explains only 23% of variance, it is fitted on the same 3 passes it is tested on, and the residual span is small over 8 patches. Suggestive, not conclusive.

## 2. Independent-sensor corroboration

Do other transducers see a cross-pass decrease during contact?

| sensor | band | per-pass (contact) | first→last | monotone↓? |
|---|---|---|---|---|
| ee_accel (200 Hz) | 20–90 Hz RMS | 4.58 / 11.63 / 8.09 | +3.51 | no |
| audio (44.1 kHz) | 1–10 kHz power | 20643 / 14697 / 27353 | +6710 | no |

Both channels are contact-gated with the same gate as the F/T label. **Neither corroborates a decrease** — both are non-monotone and end higher than they start. So the weak decrease seen in the drive-conditioned F/T residual is **not** independently confirmed: it may be real signal that the noisier accel/audio channels cannot resolve over 3 late passes, or it may be overfitting of the drive model. The data cannot distinguish these.

## 3. Patch-size sensitivity

Does the negative result depend on the 10 mm patch choice?

| patch size (m) | triple-overlap patches | raw-vib decreased first→last |
|---|---|---|
| 0.010 | 5 | 2/5 |
| 0.015 | 5 | 3/5 |
| 0.020 | 4 | 3/4 |
| 0.030 | 3 | 3/3 |

With only 3–5 triple-overlap patches the raw-vibration trend is **unstable across patch sizes** (2/5 decreasing at 10 mm up to 3/3 at 30 mm) — too few patches at any size to call. This is a sample-size limitation, not a resolved trend; it reinforces that 3 passes cannot settle the question either way.

## Conclusion

The verdict is **label-definition-sensitive**, which is itself the main finding. The raw `/(feed·normal_force)` ratio label (Phase 3) was mis-normalized and drifted *up*; a properly fitted drive-conditioned residual instead shows a *weak decrease* (6/8 patches, monotone pass-means). But **no independent sensor (ee_accel, audio) corroborates** that decrease, and the drive model is low-R² and self-fitted. So the go/no-go remains **genuinely inconclusive** on 3 late passes — now for a sharper reason: the answer depends on label engineering that 3 passes cannot validate.

Concrete carry-forward (all implemented, ready for when passes #1–#9 arrive):
1. Drop the raw ratio label; use the **drive-conditioned residual** (feed exp ≈ 0.04, force exp ≈ 0.70) — but **refit the drive model on early/rough passes**, where feed/force range is wider, before trusting it.
2. Require **multi-sensor agreement** (F/T residual + ee_accel + audio) before accepting a smoothing trend as real — wired up here.
3. STOP GATE 2 still stands: no downstream work until the rough-end passes settle this.