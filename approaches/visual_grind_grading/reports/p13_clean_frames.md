# P13 — Grade using only robot-free (clean) frames

Hypothesis (user): training/grading on frames where the grinder body / sparks / blue
glow contaminate the plate injects nuisance that masks a real grinding signal. Test:
a STRICT whole-plate cleanliness gate (over the plate polygon: spark frac < 0.003,
blue-glow frac < 0.03, dark frac < 0.06 → no grinder, sparks, or glow); keep only
clean frames; grade detector-selected seam vs plate-not-ROI (hand ridge + CNN
regressor, leave-one-pass-out). `p13_clean_grade.py`.

## Clean-frame counts per pass (the key feasibility fact)

| pass | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|------|---|---|---|---|---|---|---|---|---|---|----|----|
| clean frames | 35 | 9 | 15 | 5 | 25 | 6 | **0** | **0** | **0** | **0** | **0** | **0** |

**Passes 6–11 have ZERO robot-free frames** — the grinder grinds (blue glow + sparks)
in every recorded color frame (`outputs/p13_clean_frames_sheet.png`: each late pass's
*cleanest* frame still shows the glowing disc). So clean-only grading is impossible
across the range; it collapses to passes 0–5.

## Grade on clean frames (only 0–5 have any)

| region | early(0–5) hand ρ | early(0–5) cnn ρ |
|--------|-------------------|-------------------|
| seam   | −0.035 | −0.106 (also +0.611 on an identical-data re-draw → training noise) |
| plate  | −0.917 | −0.943 |

- Seam hand ≈ 0; the CNN result is unstable across identical-data runs (−0.11 ↔ +0.61)
  = within training variance, not a stable signal. The inert plate is strongly
  negative (LOPO-on-noise signature). Even on pristine robot-free plate views, the
  seam does not order by pass.

## Verdict — removing the robot distractor is NOT the fix

1. It is impossible for half the passes (6–11 have no robot-free frame).
2. Where it IS possible (0–5), clean-only grading still shows no seam grinding signal
   (reproduces Phase 4 / p11).

Root cause unchanged: **1 session per pass**. Clean or not, each pass is one session,
so per-session exposure/WB/appearance is the dominant axis and a held-out pass is
unpredictable. The distractor frames were a real nuisance source but not the
bottleneck. Reproduce: `p13_clean_grade.py`, `outputs/p13_clean_results.json`,
`outputs/p13_clean_frames_sheet.png`.
