# Multi-session grading — session-masked ordinal + shared smooth anchor

**Verdict: MACHINERY RUNS, CONFOUND INTACT** (the expected, acceptable outcome). The
multi-session loss trains and converges; session-masked ordinal (Term 1) recovers correct
**within-session** ordering in *both* sessions (ρ_grind **+0.87±0.02**, ρ_sand
**+0.93±0.02**, 3 seeds); the cross-session smooth anchor (Term 2) pulls the two sessions'
terminal centroids together **modestly** (+0.91 → **+0.95**, gain **+0.04**) **without
straining Term 1** (strain +0.03 / +0.01, i.e. none); no embedding collapse (dispersion
~0.09, stable). This is a **plumbing test only** — the two sessions are physically
different surfaces, so **no number here is evidence that cross-session grinding grading
works.** Both standing confounds remain fully intact (below).

## What this run is (scope — read before any number)

We do not yet have repeated grinding runs, so the two "sessions" are:

- **Session 0 = grinding**, seam-ROI patches (native 20×41), passes as within-session order.
- **Session 1 = sandpaper** (Mendeley `hcgcnm269w`), 7 grits P40→P240 as ordered passes
  (coarse→fine = rough→smooth), native 64×64 patches.

Different pass counts (**6 vs 7** — see data note), different terminal states. The two
terminals — a mid-grind metal seam vs fine sandpaper — are **not the same goal class.** So
this run answers only the *machinery* question: does session-masked ordinal + cross-session
anchor **train, converge, order within-session, and yield a coherent shared grade axis?**
It is **NOT** evidence that grading transfers across grinding sessions. Real validation
needs ≥2 repeated grinding runs with a genuine shared smooth end.

**[DATA] Grinding session is passes 0–5, not 0–11.** The p13 clean-frame gate rejects
passes 6–11 *entirely*: every late-pass frame has glow metric **0.69–0.91** vs the 0.03
gate (hot-tooltip glow — the same glow that made the color camera unregisterable). 0
clean frames survive for 6–11, no relaxation recovers them without accepting glow-corrupted
patches. So grinding = 6 passes (0–5), and its "terminal" (passes 4–5) is **mid-process,
not a polished end** — which only reinforces the machinery-only scoping.

## What changed vs the prior work (reuse)

Encoder, per-patch illumination z-score, unit-sphere embedding, seeds `[0,1,2]`, Adam
(1e-3, wd 1e-4), bf16, τ=0.1 are imported **verbatim** from `shared_grading.py`. Only four
things are new (all added to `shared_grading.py`, no fork):

- **`rnc_masked`** — Term 1. The repo's stabilized RNC with a **same-session mask**:
  positives *j* and the denominator set *k* are both confined to the anchor's own session
  (`A(i)={j≠i : s_j=s_i}`), label distance `d_ij=|p_i−p_j|` on within-session pass. No
  cross-session pair ever enters. Verified against a brute-force reference (Δ<1e-5) and the
  ordered≪random sanity.
- **`smooth_anchor`** — Term 2 (default). Centroid attraction: pull terminal patches (any
  session) to their shared normalized centroid `a_smooth`, centroid detached (pure pull,
  cannot fight Term 1). `smooth_anchor_supcon` is the [INFERRED] SupCon-form alt, behind a
  flag, **not run** (STOP GATE).
- **`SessionStratifiedSampler`** — equal per-session quota spread across many passes, with
  ≥`min_terminal`=8 terminal patches force-included from *each* session per batch (Term 2
  needs terminals from ≥2 sessions; Term 1 needs same-session pairs at varied distance).
  Batch 256.
- **Grade readout** `g_i = z_iᵀ a_smooth` (higher = closer to shared smooth goal), plus
  per-session Spearman ρ(g, pass).

Total loss `L = L_ord + λ·L_anchor`, λ=1.0, N_SMOOTH=2 (both [INFERRED], flagged).

## Results (3 seeds, 50 epochs, in-sample readout)

| metric | **full** (λ=1) | **ordinal-only** (λ=0) | Δ (full − λ0) |
|---|---|---|---|
| ρ(grade, pass) grinding | **+0.874 ± 0.022** | +0.846 ± 0.033 | **+0.029** |
| ρ(grade, pass) sandpaper | **+0.934 ± 0.018** | +0.920 ± 0.003 | **+0.015** |
| cross-session terminal cosine | **+0.954 ± 0.023** | +0.913 ± 0.036 | **+0.041** |
| embedding dispersion `mean(1−z·ĉ)` | 0.086 ± 0.008 | 0.102 ± 0.006 | −0.016 |

Per-pass grade is cleanly monotone (seed-0 grinding g: 0.68, 0.76, 0.87, 0.93, 0.95, 0.97;
sandpaper likewise 0.60→0.99). On the **shared grade axis** both sessions' terminal patches
pile near g≈1 (grinding terminal mean g **0.95**, sandpaper **0.99**) while rougher passes
spread lower — a coherent common axis (figure, top-right panel).

### Term-1 (within-session ordinal): works, both sessions

ρ ≈ +0.87 (grind) / +0.93 (sand) — the masked RNC orders each session's passes correctly
*without ever comparing passes across sessions*. Confirms the session mask is doing its job.

### Term-2 anchor diagnostic: modest real pull, but terminals were **already** close

The honest baseline is **not** random init. Random-init cross-cosine is **+0.99** — an
artifact: the untrained encoder collapses (dispersion **0.006**), so *all* centroids are
near-parallel and the number is meaningless. The meaningful Term-2 baseline is
**ordinal-only after training** (λ=0), where the embedding has spread out (dispersion 0.10):

- **λ=0 (no anchor):** cross-session terminal cosine is already **+0.91**.
- **λ=1 (anchor on):** **+0.95** — a real but **small** gain (**+0.04**).

So Term 2 *does* pull the two sessions' terminals together, monotonically over training and
above the λ=0 curve every epoch (figure, bottom-middle) — but they were **never far apart
to begin with** (+0.91 without it). Two reasons, both worth stating plainly: (1) the
embedding stays low-dispersion (~0.09), so distinct centroids are only ~25° apart at most;
(2) at λ=1 the anchor loss magnitude is **~0.02**, ~180× smaller than `L_ord≈3.7` (figure,
bottom-left), so it exerts only a gentle pull. A genuine "can Term 2 align *far-apart*
terminals, and how hard does it strain Term 1" stress-test needs a **much larger λ** — that
is a λ-sweep, deferred by the STOP GATE.

### Term-1 strain under alignment: none

Δ(full − λ0) on ρ is **+0.03 / +0.01** — i.e. adding the anchor did **not** degrade
within-session ordering (if anything marginally helped, within seed noise). Consistent with
the tiny anchor-loss magnitude above: at λ=1 the terms do not meaningfully compete on this
data. (No claim that they *never* would — that is the deferred λ-sweep.)

### Collapse check: none

Dispersion holds at ~0.05–0.11 throughout for both conditions (figure, bottom-right), far
from 0. λ=0 sits slightly higher (0.10) than full (0.09) — expected, since Term 2 pulls
terminals to a point and mildly reduces spread — but neither collapses to the pole.

## Standing confounds — intact, this run does not break either (required note)

High within-session ρ here is **expected and confounded**, not evidence of reading
roughness:

- **Grinding:** each pass is a **separate rosbag/recording**, so pass ≡ per-recording
  appearance (exposure/WB/warmup). Ordering can ride that session drift without seeing the
  grind — exactly the RED finding in `rnc_grading.md` (there, the *inert plate control*
  ordered the passes as well as the seam). This run runs no ROI-vs-control test, so ρ_grind
  +0.87 **cannot** be attributed to grinding.
- **Sandpaper:** each grit is a distinct set of photos, so grit ≡ image identity; ρ could
  ride per-grit color/appearance rather than micro-texture. The real invariance probe for
  this set is **leave-angle-out** (§6b of the dataset doc), which is **not run here** — this
  is an in-sample per-grit readout.
- **Readout is in-sample** (no holdout): grade is computed on the training patches. Fine
  for a plumbing test, not for generalization.

Neither session breaks its own confound, and the machinery test does not claim to. The
result is precisely "the loss trains, converges, and orders — with the confounds untouched."

## [INFERRED]

- `N_SMOOTH = 2` (terminal = last 2 passes of each session); `λ = 1.0`; anchor =
  centroid-attraction (default) vs SupCon-form (flag, not run).
- τ = 0.1 and RNC `sim = cosine` inherited from the repo (match SupCon/p25).
- Cross-size batching: grinding (20×41) and sandpaper (64×64) patches keep **native** size;
  each session is forwarded on its own size (encoder ends in `AdaptiveAvgPool2d(1)`) and
  embeddings concatenated — no resize artifact, but BatchNorm normalizes each session-group
  by its own batch stats.
- `min_terminal = 8` forced terminals per session per batch; `sessions_per_batch` = all
  (=2 here, clamped ≥2).
- 50 epochs (= repo `EP`), seeds `[0,1,2]`, no sandpaper cap (all 15 880 seam patches).
- Dispersion metric = `mean_i (1 − z_i·ĉ)`, ĉ = normalized global mean (0 = collapsed).

## STOP GATE

First full run complete (both sessions, both terms, ablation + diagnostics). **STOPPING for
human review** before any escalation — λ-sweep (incl. the hard-alignment stress test),
SupCon-form anchor, more/real sessions, bigger model. Surfaced plainly: Term 2 aligns the
terminals only **modestly (+0.04)** because they were already close (+0.91 at λ=0), and
Term 1 shows **no strain** at λ=1 largely because the anchor pull is gentle there. Nothing
here is a cross-session grinding-grading claim.

## Artifacts

- `scripts/shared_grading.py` — `rnc_masked`, `smooth_anchor`, `smooth_anchor_supcon`,
  `SessionStratifiedSampler` (added; prior pieces untouched).
- `scripts/p27_multisession.py` — two-session loader, training, readout, `--lam`,
  `--n_smooth`, `--anchor {centroid,supcon}`, `--seeds`, `--sand_cap` flags; runs the full
  loss and the λ=0 ablation.
- `cache/multisession_results.json` — per-seed & per-session ρ (full + λ0), cross-session
  terminal cosines (rand-init, λ0, full), dispersion curves, per-pass grades, Term-2 gain,
  Term-1 strain.
- `cache/p27_emb_*_seed*.npz` — cached embeddings + history per condition/seed (resumable).
- `outputs/p27_multisession.png` — per-session grade-vs-pass (full vs λ0), shared-axis grade
  histogram (terminals pile high), training losses, Term-2 cross-cosine ablation, collapse
  check.

Reproduce: `.venv/bin/python approaches/visual_grind_grading/scripts/p27_multisession.py`
(add `--force` to retrain; cached otherwise).

---

# p28 — λ stress-test (human-approved escalation)

**Verdict: the alignment/strain/collapse trade-off is now MAPPED.** Term 2 *can* force the
two sessions' terminals onto the same point (cross-cosine → 1.0), so p27's tiny +0.04 gain
was purely because λ=1 is a gentle pull — not a limit of the term. But **forcing alignment
degrades within-session ordering, asymmetrically**: grinding's fragile 6-pass signal breaks
first, sandpaper resists to λ=100, and at λ=1000 everything collapses to the pole. The
default **λ∈[0.1, 1] is the safe zone** — it buys a modest alignment boost with **no** Term-1
strain. Still machinery-only; no grinding claim.

## Sweep (λ ∈ {0, 0.1, 1, 10, 100, 1000}, 3 seeds, 50 ep, in-sample)

| λ | ρ_grind (Term-1) | ρ_sand (Term-1) | cross-term cos (Term-2) | dispersion (collapse) |
|---|---|---|---|---|
| 0 | +0.846 | +0.920 | +0.913 | 0.102 |
| 0.1 | +0.859 | +0.935 | +0.938 | 0.101 |
| **1** | **+0.874** | +0.934 | +0.954 | 0.086 |
| 10 | +0.741 | +0.943 | +0.995 | 0.054 |
| 100 | +0.599 | +0.933 | +0.999 | 0.035 |
| 1000 | +0.366 | +0.639 | **+1.000** | **0.000** |

## Reads

- **Term 2 works when pushed.** Cross-session terminal cosine rises monotonically
  0.91 → 0.94 → 0.95 → **0.995 → 0.999 → 1.000**, plateauing (terminals fully fused) by
  λ≈10. So the anchor term *does* register the two floating scales onto one goal point when
  given weight — p27's small gain was a λ artifact, not a ceiling.
- **Term-1 strain is real and asymmetric.** Grinding ρ improves slightly to λ=1 (0.85→0.87)
  then falls off a cliff: **0.74 (λ10) → 0.60 (λ100) → 0.37 (λ1000)**. Sandpaper ρ is robust
  — flat ~0.93–0.94 all the way through λ=100, only collapsing at λ=1000 (0.64). Grinding
  breaks first because its within-session signal is weak/fragile (6 confound-ridden passes,
  5 225 patches) and easily overridden by the pull, whereas sandpaper's strong per-grit
  appearance separation (7 grits, 15 880 patches) resists until the anchor totally dominates.
- **Collapse at λ=1000.** Dispersion → **0.000**: every embedding runs to the shared pole,
  so cross-cosine is a trivial 1.0 (all vectors identical) and *both* ρ degrade. This is the
  predicted "λ too high ⇒ everything to the pole" failure — now bounded.
- **Sweet spot λ∈[0.1, 1].** Alignment +0.02–0.04 over λ=0 with grinding ρ at its best and
  no sandpaper cost. Beyond λ=10 the terminals are already fused, so extra λ only buys
  cosmetic cosine while grinding's ordering pays — a bad trade. The p27 default (λ=1) sits
  correctly inside the safe zone.

## Scope / confounds — unchanged

Same as p27: grinding⊕sandpaper terminals are different physical surfaces, so this sweep is
a **trade-off characterization of the loss machinery**, not evidence for cross-session
grinding grading. Both within-session confounds (grinding pass≡recording appearance,
sandpaper grit≡image identity) and the in-sample readout are untouched; the ρ values move
because the *loss* re-weights, not because anything new about grinding was learned.

## STOP GATE

λ sweep complete. **STOPPING** before further escalation (SupCon-form anchor, bigger/deeper
encoder, more/real sessions). Open items surfaced: alignment is achievable but trades
against grinding's ordering above λ≈1; a real test of whether the *goal-registration* idea
helps needs ≥2 **repeated grinding** runs (a genuine shared smooth end), not this
cross-domain proxy.

## p28 artifacts

- `scripts/p28_lambda_sweep.py` — λ sweep over the p27 loss; reuses p27's loader/train/
  readout verbatim and shares its embedding cache (λ=0, λ=1 seeds reused, not retrained).
- `cache/lambda_sweep_results.json` — per-λ, per-seed ρ (both sessions), cross-term cosine,
  dispersion, terminal-mean-g.
- `outputs/p28_lambda_sweep.png` — three trade-off curves vs λ: Term-1 ρ, Term-2 cosine,
  dispersion (collapse).

Reproduce: `.venv/bin/python approaches/visual_grind_grading/scripts/p28_lambda_sweep.py`
(cached; `--force` to retrain).

---

# p29–p31 — variants, held-out grading, cross-domain correspondence (approved escalation)

**Verdicts up front.**
- **p29 (variants):** the **deep encoder + centroid anchor** is best; the **SupCon-form anchor
  is worse than centroid** on both sessions (it pushes non-terminals apart and fights Term 1).
  The p27 defaults (centroid, and a shallow encoder as baseline) were sound.
- **p30 (held-out grading — the real "how good" test):** **the sandpaper grader is REAL.**
  Held out across unseen camera angles it scores ρ(g,grit)=**+0.93** and its per-grit grade
  tracks ground-truth **Ra at |ρ|≈0.95**; leave-grit-out (unseen roughness) ρ **0.71–0.82**.
  **The grinding grader stays CONFOUNDED** (leave-pass-out ρ 0.71–0.83, but pass≡recording —
  no grinding claim).
- **p31 (correspondence):** the loss learns a **genuine shared, cross-domain, roughness-ordered
  axis** — rough-grind co-locates with coarse-sand, smooth-grind with fine-sand (nearest-grit
  monotone ρ **+0.99**, patch roughness-match slope **−0.92**, seed-robust, learned not
  artifact). **But** it is *relative-progress* co-registration (not absolute physical
  roughness), it is mostly the single shared grade axis, and only its **sandpaper half is
  texture-grounded** (the grinding half rides the confound).

## p29 — encoder × anchor variants (λ=1, 3 seeds, in-sample)

| config | ρ_grind | ρ_sand | cross-term cos | dispersion |
|---|---|---|---|---|
| shallow / centroid | +0.874 | +0.934 | +0.954 | 0.086 |
| shallow / supcon | +0.821 | +0.927 | +0.923 | 0.136 |
| **deep / centroid** | **+0.905** | **+0.963** | **+0.986** | 0.152 |
| deep / supcon | +0.889 | +0.930 | +0.978 | 0.174 |

- **Deep > shallow** on in-sample ρ and dispersion (more capacity, embeddings spread more →
  less collapse-prone, cleaner axis — see p31).
- **SupCon anchor < centroid** everywhere: shallow ρ_grind drops 0.87→0.82, cross-cos 0.95→0.92;
  deep ρ_sand drops 0.96→0.93. As predicted in p27, SupCon's terminal-class contrast also
  *repels* non-terminals, competing with Term 1. Centroid attraction (pure pull) is the right
  default. (These ρ are in-sample/confounded — p30 is the real quality test.)

Figure `outputs/p29_variants.png`; data `cache/variants_results.json`.

## p30 — held-out grading quality (grade computed on UNSEEN patches)

`a_smooth` is built from **training** terminals only; grade = z·a_smooth on held-out patches.

| encoder | sandpaper angle-out ρ(g,grit) | ρ(g, real Ra) | sandpaper grit-out ρ | grinding pass-out ρ * |
|---|---|---|---|---|
| shallow | **+0.930 ± 0.007** | **−0.962** | +0.821 | +0.829 |
| deep | **+0.930 ± 0.021** | −0.943 | +0.714 | +0.714 |

\* grinding pass-out is **CONFOUNDED** (pass≡recording) — reported for completeness, not
grinding-grading evidence.

- **Sandpaper leave-angle-out is the real invariance test** (train camera angles 0–12, grade
  angles 13–18; every grit present in both, so pure per-angle appearance memorisation fails).
  ρ(g,grit)=**+0.93** for both encoders → the grader reads texture that survives the nuisance.
  And the sign-correct **ρ(g, Ra)≈−0.95** (grade↑ ⇔ Ra↓, finer) means the predicted grade
  tracks **ground-truth physical roughness**. This is a genuine positive for the *method* on
  the set that has real Ra.
- **Sandpaper leave-grit-out** (predict a roughness level never trained on): ρ **0.82 (shallow)
  / 0.71 (deep)** — ordinal generalises to unseen grits, moderately. **Shallow generalises
  better than deep** here (deep overfits per-grit appearance more, despite winning in-sample) —
  the classic capacity/leakage trade-off.
- **Grinding leave-pass-out** ρ 0.71–0.83 *looks* good but is the known confound (a held-out
  pass is recognised by its recording appearance, cf. the RED ROI-vs-control result in
  `rnc_grading.md`). No grinding-grading claim.

Figure `outputs/p30_heldout.png` (Ra scatter + held-out grade curves); data
`cache/heldout_results.json`.

## p31 — cross-domain correspondence (do ground & sanded patches share an axis?)

Analysis (no training) of the deep/centroid joint embedding (`outputs/p31_correspondence_deep_
centroid.png`):

- **Shared roughness axis, clearly.** The 6×7 grind-pass × sand-grit centroid-cosine heatmap
  has a clean diagonal: pass 0↔P40 =0.98, pass 5↔P240 =0.93, anti-diagonal ≈0 (pass0↔P240=0.08,
  pass5↔P40=−0.10). Nearest-grit monotone ρ=**+0.99**. Patch-level roughness-match slope
  (cosine vs |rank_grind−rank_sand|) = **−0.92 (r=−0.92)**. In joint PCA both domains lie on
  **one shared parabolic manifold** ordered by grade g, the two centroid trajectories overlay
  and meet at the shared anchor ★.
- **Domains are NOT separate blobs.** Mean patch cosine: intra-grind 0.56, intra-sand 0.78,
  **INTER-domain 0.63** — cross-domain similarity *exceeds* grinding's own intra-similarity;
  the two interleave along the shared axis.

### Adversarial verification (`p31b_verify_corr.py`, `cache/correspondence_verify.json`)

| control | roughness-match slope | reads |
|---|---|---|
| deep/centroid λ=1, seeds 0/1/2 | −0.92 / −0.93 / −0.75 | **seed-robust**, not a fluke |
| shallow λ=0 (**no anchor**) | −0.25 (ρ_nn +0.96) | correspondence exists **without Term 2** |
| shallow λ=1 (anchor on) | −0.40 (ρ_nn +0.98) | anchor **reinforces**, doesn't create it |
| **untrained** (random init) | **0.00** (r 0.06) | correspondence is **learned**, not an illum/arch artifact |
| deep λ=1, a_smooth **projected out** | −0.73 but **r −0.92→−0.32** | correspondence is **mostly the 1-D grade axis**; weak residual off-axis |

So the correspondence is **real, learned, seed-robust, and ordinal-driven** (present at λ=0;
the anchor sharpens it). It is **largely the shared 1-D grade axis** — projecting a_smooth out
keeps the sign but collapses the correlation — i.e. co-registration onto one axis, not a rich
multi-dimensional texture match.

### Honest limits of the correspondence

1. **Relative, not absolute.** Ranks are normalised **per session** (0=start, 1=end). Grinding's
   "terminal" (pass 5) is **mid-process** (glow gate killed passes 6–11), yet co-registers with
   P240 (Ra 19 µm, very fine). Physically pass-5 metal ≠ fine sandpaper. The axis matches
   *fraction-through-the-session*, co-registered by the anchor — **not** an absolute physical
   roughness scale.
2. **Asymmetric physical grounding.** Only the **sandpaper** half of the axis is texture-real
   (p30: angle-out + Ra). The **grinding** half rides the recording-appearance confound (all
   prior work). So the shared axis co-registers sandpaper's *real* roughness axis with
   grinding's *confounded* one; the geometry is real, the grinding physics is not established.
3. Deep encoder gives the cleanest manifold (slope −0.92, PC1 explains 78% variance); shallow
   is weaker (−0.40) and more collapsed.

**Net:** the multi-session loss *does* place equally-(relative-)rough ground and sanded patches
close and builds a coherent shared axis — a real, if largely 1-D and partly confounded, learned
correspondence. It is **not** evidence that the model equates the absolute micro-texture of
rough steel and coarse sandpaper.

## STOP GATE

Escalation batch (variants + held-out + correspondence + verification) complete. **STOPPING.**
The one physically-grounded win is the **sandpaper** grader (real Ra, angle-invariant); the
grinding side and the cross-domain physics remain gated on **≥2 repeated real grinding runs**.

## p29–p31 artifacts

- `scripts/shared_grading.py` — `EncDeep` (deep encoder) added; `p27.train` now takes `enc_fn`.
- `scripts/p29_variants.py` — encoder×anchor grid; `cache/variants_results.json`,
  `outputs/p29_variants.png`.
- `scripts/p30_heldout.py` — leave-angle-out (+Ra) / leave-grit-out / leave-pass-out held-out
  grading; `cache/heldout_results.json`, `outputs/p30_heldout.png`.
- `scripts/p31_correspondence.py` — cross-domain matrix / domain separation / roughness-match /
  joint PCA; `cache/correspondence_{enc}_{anchor}.json`, `outputs/p31_correspondence_*.png`.
- `scripts/p31b_verify_corr.py` — adversarial verification (seed / anchor / untrained /
  projection); `cache/correspondence_verify.json`.
- `cache/p29_emb_*_seed*.npz` — per-config embeddings (reused by p31, resumable).

Reproduce: `p29_variants.py` → `p30_heldout.py` → `p31_correspondence.py --enc deep` →
`p31b_verify_corr.py` (all cached; `--force` to recompute).

---

# p32 — SupCon vs RNC: grade-vs-ground-truth and the shared axis

**Verdict.** Both losses grade the **sandpaper** well against **real Ra** held-out
(RNC −0.96, SupCon −0.94), so reading physical roughness does not require the ordinal. But
the **shared cross-domain roughness axis is an ORDINAL (RNC) phenomenon** — RNC builds a
clean monotone "rough-grind↔coarse-sand, smooth↔fine" axis (nearest-grit ρ **+0.97**), while
SupCon (clustering, no order) gives a **degraded, non-monotone** one (nearest-grit ρ **+0.68**,
with *negative* cross cosines in its matrix). Grinding stays confounded under both.

Session-masked Term-1 compared: **RNC** = `rnc_masked` (ordinal) vs **SupCon** =
`supcon_masked` (same-(session,pass) clusters, same-session contrast only — the fair analog,
no cross-session repulsion). Both + centroid anchor, λ=1, shallow encoder, held-out.

| Term-1 | sand angle-out ρ(g,grit) | ρ(g, real Ra) | sand grit-out ρ | grind pass-out ρ * | shared-axis slope | nearest-grit ρ |
|---|---|---|---|---|---|---|
| **RNC** | **+0.930** | **−0.962** | +0.821 | +0.829 | **−0.305** | **+0.971** |
| SupCon | +0.867 | −0.943 | **+0.929** | +0.943 | −0.194 | +0.683 |

\* grinding pass-out CONFOUNDED (pass≡recording).

- **Grade vs ground truth (`outputs/p32_grade_vs_gt.png`).** Left panel: held-out sandpaper
  grade vs real HIROX Ra — both losses monotone-decreasing (grade↑ ⇔ Ra↓), RNC tighter and
  more angle-invariant (0.93 vs 0.87). Middle: leave-grit-out — SupCon edges RNC (0.93 vs
  0.82; clustering may interpolate a single unseen level better, 1 seed). Right: grinding
  pass-out — both order the passes but this is the confound, not grinding signal.
- **Shared axis (`outputs/p32_shared_axis.png`).** RNC's 6×7 heatmap is a clean diagonal
  (p0↔P40 0.92 … p5↔P240 0.98); SupCon's is blocky with *negative* entries (e.g. p1↔P240
  −0.39) — its passes cluster but don't line up with grits. RNC nearest-grit monotone ρ
  **+0.97** vs SupCon **+0.68**; roughness-match slope −0.31 vs −0.19. In joint PCA both
  losses form an arc, but only RNC's is cleanly grade-ordered end-to-end.
- **Takeaway:** the "genuine shared roughness axis" (p31) is driven by the **ordinal** term,
  not by contrastive clustering per se. Physical-roughness *reading* (sandpaper Ra) survives
  under both losses; cross-domain *co-registration into one ordered axis* needs RNC.

### CAVEAT — the RNC heatmap's high absolute values are CONE-COLLAPSE, not correspondence strength

The p32/p31 heatmaps are **in-sample** (full-joint, no held-out split — only the p32 *grade
vs GT* figure is held-out). And RNC's grid being 0.4–0.98 *everywhere* is an **artifact of RNC
collapsing all embeddings into a narrow cone**, not evidence of strong physical similarity
(diagnostic fig `outputs/p32c_conecollapse_diag.png`):

| | RNC | SupCon |
|---|---|---|
| global dispersion `mean(1−z·ĉ)` | **0.077** (collapsed) | 0.232 (3× spread) |
| mean centroid alignment to one global axis | **0.93** (~21° cone) | 0.68 (~48°) |
| cross-grid mean, RAW | +0.85 | +0.28 |
| cross-grid mean, **global axis removed** | **−0.17** | −0.28 |
| nearest-grit ρ, RAW → axis-removed | +0.97 → **+0.83** | +0.68 → +0.68 |

All 13 class centroids sit within ~21° of one shared direction (the cone axis ≈ a_smooth), so
*every* pairwise cosine is high regardless of roughness — the same near-collinear RNC geometry
documented in p26 (anchor off-diag cos 0.90). **Removing that shared axis** drops the grid mean
from +0.85 to −0.17: the impressive "0.9s everywhere" was the common component. What *survives*
the removal is the **monotone ordering** (nearest-grit ρ 0.97→**0.83**), and the axis-removed
heatmap shows a clean diagonal (rough↔coarse green top-left, smooth↔fine green bottom-right).
So: the correspondence is **real but weaker than the raw heatmap implies** — trust the ordering
(ρ), not the absolute cosines. SupCon is spread out (dispersion 0.23) so its grid is not
cone-inflated; its ordering is genuinely weaker (ρ 0.68, unchanged by axis removal). This is the
same phenomenon p31b flagged (projecting a_smooth out dropped pearson r −0.92→−0.32).

Artifacts: `scripts/p32_supcon_vs_rnc.py`, `scripts/shared_grading.py` (+`supcon_masked`;
`p27.train` gains `term1_fn`), `cache/supcon_vs_rnc_results.json`, `cache/p32_emb_*_seed0.npz`,
`outputs/p32_grade_vs_gt.png`, `outputs/p32_shared_axis.png`.
Reproduce: `.venv/bin/python approaches/visual_grind_grading/scripts/p32_supcon_vs_rnc.py`
(cached; `--force` to retrain).

---

# p33 — RNC cone-collapse: is it an issue, can we fix it?

**Verdict.** The collapse is a **real but bounded** issue — it compresses the grade scale
(p26 gain ~1/8) and shrinks inter-level margin, but does **not** break ranking (held-out
ρ 0.93). **It is trivially fixable: raise the RNC temperature τ (0.1 → 0.5).** We had
inherited τ=0.1 from SupCon; RNC's own paper uses τ=2. Two review hypotheses tested:
**(a) push-apart** (uniformity term) works but costs ranking; **(b) normalization**
(mean-centering) **backfires**; **raising τ wins on every axis.**

## Root cause

RNC constrains only the **order** of pairwise similarities (pull j nearer than any
farther-label k), never their absolute spread — so it is invariant to global contraction: a
tight cone with a faint gradient minimises it perfectly. τ=0.1 makes the softmax over-sharp,
gradients saturate, embeddings pack into a ~21° cone (dispersion 0.077, all 13 class
centroids 0.93-aligned to one axis). That is why the p31/p32 centroid-cosine grids read high
everywhere (they are dominated by the shared cone axis; remove it and the grid mean drops
+0.85→−0.17 — `p32c_conecollapse_diag.png`).

## Fixes tested (multi-session, shallow enc, centroid anchor λ=1)

`outputs/p33_fixes.png` (50 ep, 2 seeds held-out):

| variant | dispersion (cone) | held-out ρ(g,grit) | grade range (calibration) |
|---|---|---|---|
| rnc τ=0.1 (baseline) | 0.077 | +0.935 | 0.31 |
| **rnc τ=0.5** | 0.341 | **+0.948** | 1.51 |
| rnc + uniformity 0.5 | 0.348 | +0.900 | 0.54 |
| rnc + uniformity 1.0 | 0.509 | +0.886 | 0.67 |
| rnc + mean-center | **0.002** | +0.891 | **0.005** |

- **(a) uniformity** (within-session Wang-Isola push-apart, `sg.uniformity_masked`): opens the
  cone (disp 0.35–0.51) but **costs ranking** (ρ 0.90→0.89) and gives only modest calibration
  gain. Second-best.
- **(b) mean-centering** z before the loss: **backfires** — collapses *harder* (disp 0.002),
  grade range dies (0.005). It strips the common-mode direction that is ≈ `a_smooth`, i.e. the
  axis the grade reads from. Wrong fix.
- **raising τ**: opens the cone **and** expands the grade scale **and** keeps/improves ρ.

## τ sweep (`outputs/p33_tau_sweep.png`)

| τ | dispersion | held-out ρ(g,grit) | ρ(g, real Ra) | grade dynamic-range | de-coned nearest-grit ρ |
|---|---|---|---|---|---|
| 0.1 | 0.077 | +0.935 | −0.943 | 0.31 | +0.83 |
| 0.3 | 0.249 | +0.935 | −0.943 | 1.03 | +0.88 |
| **0.5** | 0.341 | **+0.948** | −0.943 | 1.51 | +0.83 |
| **1.0** | 0.308 | +0.938 | −0.943 | **1.91** | +0.88 |

Monotone and clean: **τ↑ opens the cone (4×) and expands the grade dynamic-range ~6×
(0.31→1.91)** while held-out ρ stays flat/slightly-better (peak 0.948 at τ=0.5) and Ra
tracking is invariant (−0.94). **Sweet spot τ∈[0.5, 1.0]** — τ=0.5 best rank, τ=1.0 best
calibration. τ=2.0 destabilises (anchor cosine oscillates; it also coincided with a transient
GPU fault) — not recommended.

## Recommendation

Adopt **τ=0.5** as the multi-session RNC default (or τ=1.0 if a wide, well-calibrated grade
scale matters more than the last bit of rank). This is a one-line change (`rnc_masked(...,
temp=0.5)`); left as a recommendation, not silently applied to the frozen defaults. Note the
correspondence *effect size* is unchanged — de-coning still gives nearest-grit ρ ~0.83–0.88 —
τ fixes the *scale/collapse*, not the (already-real, already-bounded) correspondence.

Artifacts: `scripts/p33_decone.py`, `scripts/shared_grading.py` (+`uniformity_masked`),
`cache/decone_results.json`, `outputs/p33_fixes.png`, `outputs/p33_tau_sweep.png`,
`outputs/p32c_conecollapse_diag.png`.
Reproduce: `.venv/bin/python approaches/visual_grind_grading/scripts/p33_decone.py`
(cached; `--force` to retrain).
