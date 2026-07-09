# P24 — SupCon RANDOM within-pass split (leaky), 3-panel (vs honest LOPO p23)

Same 3-panel layout as p23 but SupCon uses the **random-within-pass** split (per-pass
anchors) instead of LOPO. Each pass split ~70/30 train/test → every pass (=session) in
both; anchors built for ALL passes from train patches; test patch graded against its
own session's anchor → leak. Same native overlap ROI-width patches.
`p24_supcon_randomsplit_panels.py`, `outputs/p24_supcon_grading_randomsplit.png`.

## Results — leaky vs honest LOPO (p23)

| panel | seam RANDOM | non-ROI RANDOM | seam LOPO | non-ROI LOPO |
|-------|------------|-----------------|-----------|--------------|
| early 0–5 | **1.000** | 1.000 | 0.886 | −0.943 |
| all-12 | **1.000** | 0.874 | 0.895 | +0.517 |
| late 6–11 | **1.000** | 0.657 | 0.600 | −0.886 |

## Read

- **Leaky split drives seam to 1.000 in every panel** (red on the diagonal, tiny seed
  variance), including late 6–11 (0.60→1.00) — pure session **memorization** (test
  patch's own session in training).
- **Non-ROI control also inflates** (1.00 / 0.87 / 0.66): the leak is recoverable off
  the never-target plate → memorized signal is session appearance, not seam grinding.
- Gap leaky (≈1.0) vs honest LOPO (0.60 late / 0.89 early) **is** the leakage. The
  random-within-pass split (the user's per-pass-anchor idea) measures session
  memorization, not grinding generalization.

## Verdict

Mirrors the CNN-regressor leaky run (p22). LOPO is the only split keeping the test
session out of training; under it the ROI never beats the non-ROI control. RED unchanged.
Reproduce: `p24_supcon_randomsplit_panels.py`, `outputs/p24_results.json`.
