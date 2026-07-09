# P6 — ROI-membership block classifier (which plate blocks are the seam ROI)

Separate tool from the grading question: learn the seam ROI from *appearance* so
ROI selection no longer depends on the fixed hand quad. Tile the plate area
(`PLATE_BOX`) into blocks; a block is POSITIVE if ≥ `thresh` (default 0.60) of its
area lies inside the seam polygon `SEAM` (the user's 4 points). Block size, stride,
threshold are CLI-tunable (`p6_roi_block_classifier.py`).

- Features: appearance only (color + texture, `v2.patch_features`) — **no pixel
  position**, so the model can't cheat by memorising where the ROI sits.
- Classifier: class-balanced logistic regression (numpy, no sklearn).
- Eval: **leave-one-pass-out** — train on 11 passes, test the held-out pass — i.e.
  can it find the ROI in an unseen pass / lighting.

## Result (blk=20, stride=10, thresh=0.60; 4896 blocks, 7.8% positive)

| split | accuracy | precision | recall | F1 |
|-------|----------|-----------|--------|----|
| LOPO all | 0.868 | 0.363 | 0.909 | 0.519 |
| held-out neutral 0–5 | — | 0.419 | 0.880 | 0.568 |
| held-out blue 6–11   | — | 0.322 | 0.937 | 0.479 |

Reads as: **high recall** (finds the ROI in unseen passes, both lighting regimes)
but **low precision** (over-flags). Two causes, both visible in
`outputs/roi_clf/*.png`:
1. The hand quad labels only a *narrow vertical sub-segment* of a longer
   horizontal seam, so the classifier correctly flags the rest of the seam — those
   count as "false positives" against the narrow GT (mostly seam-continuation, not
   random scatter — pass_00).
2. Under blue light (6–11) the seam is less distinctive, so some table blocks get
   flagged (scattered FPs — pass_11), dropping precision 0.42→0.32.

## Caveat — this does NOT revive the grading hypothesis

Detecting *where* the seam is (works) is a different task from grading *how much*
it has been ground (confounded; Phases 0–4 RED, `p0`–`p4` reports). The ROI
classifier is a useful localisation utility (e.g. auto-select grading blocks,
handle re-fixturing), not evidence that appearance encodes cumulative grinding.

## Suggestion 1 — precision tuning (p6b_tune.py): precision is CAPPED, not tunable

Sweep over block ∈ {12,16,20,24}, thresh ∈ {0.6,0.7,0.8} (stride = blk/2):
precision stays **0.27–0.37**, best F1 0.522 (blk=24, thresh=0.6); higher thresh
*lowers* precision. Reason: the classifier correctly fires on the **whole seam**
while the hand quad labels only a narrow sub-segment, so genuine seam reads as
"false positive." Not a boundary-sharpness problem — a labeling-scope mismatch.
To raise precision, relabel ROI = whole seam (then those FPs become TPs); block/
thresh tuning cannot.

## Suggestion 3 — wire detector into grading block-selection (p6c_roi_grading.py)

Replace the fixed quad with detector-selected blocks, then run the within-regime
grading test (frame-unit LOPO Spearman vs pass; multi-frame). vs hand quad + inert
table:

| region | all-12 tex | early(0–5) tex | late(6–11) tex |
|--------|-----------|----------------|----------------|
| auto_roi (detector) | +0.76 | −0.04 | −0.22 |
| hand_seam (quad)    | +0.68 | **+0.11** | **+0.18** |
| table (inert)       | +0.63 | −0.18 | −0.65 |

Findings: (1) auto-ROI **over-selects** under blue light (150–182 blocks/frame vs
75–118 neutral) → dilutes the seam → within-regime texture ~0/negative, **worse**
than the tight hand quad. (2) The hand quad stays the best region (only one
positive in both regimes, +0.11/+0.18) but faint. (3) all-12 texture is high for
**every** region incl. bare table (+0.63) → the pass-6 lighting step, a confound,
not grinding. Conclusion: the ROI detector is a good localiser but a poor
grading-block selector; it does not unlock signal. Consistent with Phases 0–4 RED.

## Further knobs (not run)
- Relabel ROI = whole seam for an honest precision number.
- Small CNN on raw block pixels (torch+CUDA) for cross-lighting precision.
- Threshold the detector higher (prob ≥ 0.7) to curb blue-light over-selection.
