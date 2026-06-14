# ar_planner Phase 6 — visualizations (reading guide)

Generator: `scripts/p6_visualize.py` (no new analysis — every quantity comes
from the Phase-4 planner / Phase-5 evaluation code paths, replayed on the
real data). All coordinates are the object frame (u, v) in mm.

## p6_pass1_coldstart.png — what pass 1 does

a) The pass_00 contact cloud **colored by height z**. This is the key
panel: the workpiece grind seam is the horizontal strip at v≈−22 mm, z≈0;
the up-right arc climbs to z=+10 mm (the tool on the fixturing clamps) and
the left squiggle is off-plate repositioning — neither is workpiece.
b) The **workpiece-extent mask**: |z−median|≤2.5 mm z-band + 5 mm occupancy
grid + closing + largest connected component. Rejected points (the arc and
blob) are gray; the kept mask cells (red squares, 43) are the clean seam.
c) The emitted full-coverage plan: 33 waypoints, 1 cluster, single
boustrophedon lane down the seam + uniform dwell; 100 % of cells within the
10 mm lane pitch.

> Earlier revision built the mask from the *raw* cloud (arc + blob included);
> the closing then bridged the arc to the seam and the path oscillated
> seam↔corner. That was a real bug, caught on the image overlay (p7); the
> z-band + largest-component fix above is the correction.

## p6_ar_pipeline_pass_01.png / p6_ar_pipeline_pass_02.png — what pass k does

Four stages, top to bottom:
a) measured per-patch labels of pass k−1 (log vib power);
b) the C1 de-confounded residual — note the fit R² (0.81 / 0.76) in the
title: the drive model absorbs most of panel (a), and what remains is small
and pale — this *is* the RED verdict, visible;
c) the kernel field on the extent cells (bw 10 mm), with measurement points
and unknown cells (× = no support within 20 mm ⇒ grind);
d) the emitted plan at τ=0: flagged cells (red), DBSCAN clusters,
boustrophedon+TSP path, with stats in the title.

## p6_pred_vs_measured.png — does the predicted mask match reality?

Per 10 mm patch of the *next* pass: red = flagged and measured rough
(correct), orange = flagged but measured smooth, blue = missed (measured
rough), gray = correctly skipped, × = unknown ⇒ flagged. Agreement 0.36
(pred pass_01, n=50, prevalence 0.50) and 0.56 (pred pass_02, n=18,
prevalence 0.89) — at or below chance, the spatial form of the Phase-5
result that no τ beats "always grind".
