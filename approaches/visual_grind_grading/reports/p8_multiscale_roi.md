# P8 — Finer-grained ROI selection at multiple sub-block scales

Keep the detector's native decision window (x = 20px block + 1.2× context = 24px,
the input it was trained on) but paint ROI membership at a FINER resolution:
divide the plate into (f·x)×(f·x) sub-blocks; a sub-block is ROI if the x-window
centred on it fires (prob ≥ 0.65). Sweep f ∈ {0.9, 0.8, 0.6, 0.5}.
Deployed detector `roi_cnn/roi_cnn.pt` (p7). `p8_multiscale_roi.py`.

| f | sub-block | n_blocks | n_selected | P | R | F1 |
|---|-----------|----------|------------|---|---|----|
| 0.9 | 18px | 600  | 65  | 0.85 | 0.51 | 0.64 |
| 0.8 | 16px | 828  | 90  | 0.81 | 0.51 | 0.62 |
| **0.6** | **12px** | 1488 | 140 | **0.86** | **0.56** | **0.67** |
| 0.5 | 10px | 2244 | 210 | 0.74 | 0.50 | 0.59 |

- **f = 0.6 (12px)** is the granularity sweet spot — finest resolution before
  precision degrades. At f = 0.5 the 24px decision window can no longer resolve
  10px sub-blocks, so boundary errors rise (precision 0.86→0.74).
- Metrics use the deployed all-data model (train-on-test → optimistic); honest
  cross-pass generalization is the LOPO numbers in p7. Relative trend across f is
  the takeaway.
- **Lighting caveat** (`outputs/roi_multiscale/p8_multiscale_compare.png`): on
  neutral passes (0–5) the selection is a dense, tight band on the seam; on
  blue-lit passes (6–11) it is sparse at thr 0.65 (recall ~0.5 overall, worse for
  blue). Blue passes need a lower detector threshold for full coverage — the same
  threshold↔illumination tradeoff seen throughout. Recommend f = 0.6 with a
  per-regime or lowered threshold if full blue recall is needed.

## Note — the table above is NOT reproducible from the hosted checkpoint

The numbers above were produced with the **pre-fix** detector (labelled on the
20px block). The `roi_cnn.pt` now hosted is the **post-fix** retrain, whose recall
is much higher (0.91 vs ~0.56 @0.5, see p7). Re-running this sweep against it
keeps the geometry identical (sub-blocks 18/16/12/10 px, 600/828/1488/2244 blocks)
but selects ~2× as many blocks, so recall rises to ~0.88 and precision falls:

| f | sub-block | n_selected | P | R | F1 |
|---|-----------|-----------|---|---|----|
| 0.9 | 18px | 131 | 0.725 | 0.880 | 0.795 |
| 0.8 | 16px | 151 | 0.583 | 0.611 | 0.597 |
| 0.6 | 12px | 255 | 0.776 | 0.917 | 0.841 |
| 0.5 | 10px | 378 | 0.728 | 0.881 | 0.797 |

Kept as `outputs/p8_multiscale_results_postfix_ckpt.json`; the original table's
JSON is left untouched. The pre-fix checkpoint was overwritten and is gone. The
f = 0.6 sweet-spot conclusion is unchanged (still the best F1). The regenerated
figure `outputs/roi_multiscale/p8_multiscale_compare.png` is from the post-fix
checkpoint.
