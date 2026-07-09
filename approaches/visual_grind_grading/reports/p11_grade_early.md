# P11 — Grade passes 0–5 only (neutral light; blue passes excluded)

Test the user's idea: drop the blue-lit late passes entirely and learn the grading
ladder from the constant-light early half (0–5). Detector-selected seam blocks vs
plate-not-ROI baseline; leave-one-PASS-out over the 6 early passes (held-out pass
never in train), frame as the unit, headline = Spearman(frame prediction, pass).
Two graders: hand-features + ridge, and a small CNN regressor to pass index
(illumination-normalized input + flip/jitter aug). `p11_grade_early.py`,
5225 seam / 24287 plate patches over 238 early frames.

| region | hand-ridge ρ | CNN-regressor ρ |
|--------|--------------|------------------|
| **seam**  | +0.013 | −0.864 |
| plate (baseline) | −0.803 | −0.887 |

## Reading

- **No region grades.** Seam hand-feature ρ ≈ 0; the CNN regressor is strongly
  **negative for both seam (−0.86) and plate (−0.89)**.
- The strongly-negative CNN ρ is the leave-one-pass-out signature of **no
  generalizable signal**: with one session per pass the CNN learns each training
  session's idiosyncratic appearance, so the held-out pass maps anti-correlated.
  Seam behaves like the inert plate → the model reads session identity, not grinding.
- Removing the blue passes does **not** rescue grading. The blue/equipment step at
  pass 6 was never the only confound — the deeper, fatal one is **1 session per
  pass**: even in the clean neutral half, cumulative-grinding amount is inseparable
  from per-session exposure/WB/appearance.

## Verdict

Confirms RED, now specifically for the early-only setting the user proposed —
independently reproducing Phase 4 (`p4_constant_light_negative.md`) with the
detector-ROI + CNN-regressor pipeline. A clean test needs **several sessions per
grinding level** (break the 1-session/pass confound), locked exposure/WB, constant
light, single grinder.
