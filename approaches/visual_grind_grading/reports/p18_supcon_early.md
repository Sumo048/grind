# P18 — Supervised contrastive on EARLY passes 0–5 (seam vs inert-plate control)

User push: "clear difference pass 0→5; a neural net / contrastive should detect it."
Correct that an NN can detect it. The scientific question is GRINDING vs SESSION:
with 1 session per pass, any pass-separator is also a session-classifier. The only
internal control available (no spare sessions to hold out) is whether the ground
**seam** orders the passes better than the **inert plate** region (same frames, same
light, never ground). `p18_supcon_early.py`.

## Setup

- Dense **clean** early frames only (p13 whole-plate gate). Counts 0–5 =
  {35, 9, 15, 5, 25, 6}; 570 wide bands (≈ROI width, 41×24) per region.
- Supervised contrastive (group patches by pass, temp 0.1) small CNN encoder →
  32-d embedding, illum-normalized input.
- Honest **leave-one-pass-out anchor-distance** (the user's earlier idea): for held-
  out pass q, train SupCon on the other 5 passes, build 5 class anchors, predict each
  held-out patch via softmax-similarity-weighted anchor pass. Spearman over the 6
  passes. Run identically for seam and plate. 4 seeds.

## Result — plate beats seam, decisively and stably

| region | |ρ| (mean of 4 seeds) | per-pass pred (1 seed) |
|--------|----------------------|------------------------|
| **seam** (ground)        | **0.27** (0.20–0.37) | {0:2.2, 1:2.0, 2:2.2, 3:2.4, 4:1.8, 5:3.1} — jumbled |
| **plate** (NEVER ground) | **1.00** (all 4 seeds) | {0:3.01, 1:2.80, 2:2.60, 3:2.41, 4:2.19, 5:2.00} — perfect monotone |

The inert plate orders the 6 early sessions **perfectly** (|ρ|=1.0 every seed, smooth
3.0→2.0 gradient). The ground seam orders them **worse and non-monotonically**
(|ρ|≈0.27).

## Verdict — RED, strongest demonstration in the series

Contrastive *does* detect a 0→5 ordering (user's intuition right) — but it detects it
**perfectly on metal that was never ground** and only weakly on the ground seam. If
0→5 appearance encoded grinding, the ground seam would have to order ≥ the never-
ground plate; it's the opposite. So the visible "clear 0→5 difference" is **per-
session exposure/WB drift** across the 6 time-ordered sessions, present across the
whole plate; grinding texture on the seam adds noise rather than an orderable signal.

Bigger/deeper/contrastive does not help: a stronger net is a stronger session-
memorizer, which raises the plate control too. The control tracks the signal.

Root limiter unchanged and now visually provable: **1 session per grinding level** →
grinding amount ≡ session identity; inseparable by any model. Fix = recollect with
several independent sessions per grinding level. Reproduce: `p18_supcon_early.py`,
`outputs/p18_supcon_early_results.json`.
