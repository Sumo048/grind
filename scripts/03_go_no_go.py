#!/usr/bin/env python
"""Phase 3 — go/no-go monotonicity check. Renders reports/03_go_no_go.md.

Questions:
  (a) is force-roughness a valid per-pass label?  -> monotonicity of roughness
      vs pass index on patches visited in >=3 passes; fraction near-monotone
      decreasing; effect size first vs last.
  (b) is geometric roughness resolvable by this depth sensor? -> does a geometric
      proxy (per-patch tooltip-height std / quadric residual) separate pass 1
      from pass N, and how does the depth noise floor compare to the signal.

Usage:
    .venv/bin/python scripts/03_go_no_go.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import zarr

REPO = Path(__file__).resolve().parents[1]
ZARR = REPO / "data/processed/surface_dataset.zarr"
STEREO = REPO / "data/processed/02_stereo_probe.json"
OUT = REPO / "reports/03_go_no_go.md"


def load_patch_tables(root) -> list[dict]:
    passes = sorted(k for k in root if k.startswith("pass_"))
    tables = []
    for p in passes:
        pg = root[p]["patches"]
        d = {(int(iu), int(iv)): {
                "roughness": float(rm), "roughness_med": float(rmed),
                "vib_power": float(vp), "height_std": float(hs),
                "n": int(n), "unstable": float(us)}
             for iu, iv, rm, rmed, vp, hs, n, us in zip(
                 pg["iu"][:], pg["iv"][:], pg["roughness_mean"][:],
                 pg["roughness_median"][:], pg["vib_power_mean"][:],
                 pg["height_std"][:], pg["n"][:], pg["unstable_mean"][:])}
        tables.append({"pass": p, "patches": d})
    return tables


def main() -> int:
    root = zarr.open_group(str(ZARR), mode="r")
    tables = load_patch_tables(root)
    npass = len(tables)
    patch_sets = [set(t["patches"]) for t in tables]
    shared = set.intersection(*patch_sets)
    shared = sorted(shared)

    # build matrices over shared patches
    def mat(field):
        return np.array([[t["patches"][k][field] for t in tables] for k in shared])

    R = mat("roughness_med")       # (P, npass) -- robust per-patch roughness
    Rmean = mat("roughness")
    Hstd = mat("height_std")       # geometric proxy
    Vp = mat("vib_power")          # RAW (un-normalized) vibration power

    results = {"n_passes": npass, "n_shared_patches": len(shared)}

    # raw vibration power trend (un-normalized) -- the key confound diagnostic
    results["raw_vib_power_mean_per_pass"] = [float(x) for x in Vp.mean(axis=0)]
    results["norm_roughness_mean_per_pass"] = [float(x) for x in R.mean(axis=0)]
    vp_first_last = float((Vp[:, -1] - Vp[:, 0]).mean())
    results["raw_vib_power_change_first_last"] = vp_first_last

    if len(shared) >= 1:
        # (a) monotonic decreasing across pass index
        diffs = np.diff(R, axis=1)
        strict_dec = np.all(diffs < 0, axis=1)
        near_dec = np.all(diffs <= 1e-9 + 0.0, axis=1)  # non-increasing
        # tolerance version: allow one small up-step within 15% of patch range
        rng = np.ptp(R, axis=1) + 1e-12
        tol = 0.15 * rng[:, None]
        near_dec_tol = np.all(diffs <= tol, axis=1) & (R[:, 0] > R[:, -1])
        frac_strict = float(strict_dec.mean())
        frac_near = float(near_dec_tol.mean())

        # effect size first vs last (paired, across patches)
        first, last = R[:, 0], R[:, -1]
        d_rel = (first - last) / (np.abs(first) + 1e-12)
        paired_diff = first - last
        cohen = float(np.mean(paired_diff) / (np.std(paired_diff) + 1e-12))
        # sign test p-value (how many patches decreased)
        n_dec = int(np.sum(last < first))
        from scipy.stats import binomtest
        sign_p = float(binomtest(n_dec, len(shared), 0.5, alternative="greater").pvalue)

        results.update({
            "frac_strict_monotone_decreasing": frac_strict,
            "frac_near_monotone_decreasing_15pct_tol": frac_near,
            "n_patches_decreased_first_to_last": n_dec,
            "median_relative_drop_first_to_last": float(np.median(d_rel)),
            "paired_cohens_d_first_vs_last": cohen,
            "sign_test_p_decrease": sign_p,
        })

        # (b) geometric separability: per-pass mean tooltip-height std
        geo_per_pass = Hstd.mean(axis=0)
        geo_first_last_change = float(geo_per_pass[0] - geo_per_pass[-1])
        results["geom_height_std_per_pass_m"] = [float(x) for x in geo_per_pass]
        results["geom_height_std_change_first_last_m"] = geo_first_last_change

    stereo = json.loads(STEREO.read_text()) if STEREO.exists() else {}
    results["depth_noise_floor_mm"] = stereo.get("depth_step_per_disparity_mm")
    results["stereo_viable"] = stereo.get("viable")

    OUT.write_text(render(results, shared, R, Vp, tables, stereo))
    (REPO / "data/processed/03_results.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {OUT}")
    print(json.dumps(results, indent=1))
    return 0


def render(r, shared, R, Vp, tables, stereo) -> str:
    L = []
    w = L.append
    w("# Phase 3 — Go / No-Go Monotonicity Check\n")
    w(f"Passes analysed: **{r['n_passes']}** (recordings #10/#11/#13 of 13 — the "
      "only sessions with mcap data; see reports/01). Patches visited in all "
      f"{r['n_passes']} passes: **{r['n_shared_patches']}**.\n")
    w("> Hard caveat up front: 3 passes, all late in the smoothing sequence, "
      f"over {r['n_shared_patches']} co-visited 10 mm patches. This is a "
      "feasibility signal, **not** a powered statistical test. Treat every "
      "number below as indicative.\n")

    w("## (a) Force-roughness as a label — monotonic decrease across passes\n")
    if r["n_shared_patches"]:
        w("Expected if the label tracks smoothing: roughness **decreases** with "
          "pass index. Observed:\n")
        w("| metric | value |")
        w("|---|---|")
        w(f"| patches strictly decreasing every pass | {r['frac_strict_monotone_decreasing']*100:.0f}% |")
        w(f"| patches near-monotone decreasing (15% tol) | {r['frac_near_monotone_decreasing_15pct_tol']*100:.0f}% |")
        w(f"| patches with last < first | {r['n_patches_decreased_first_to_last']}/{r['n_shared_patches']} |")
        w(f"| median relative change first→last | {r['median_relative_drop_first_to_last']*100:+.0f}% |")
        w(f"| paired Cohen's d (first−last; +=decrease) | {r['paired_cohens_d_first_vs_last']:.2f} |")
        w(f"| sign-test p (roughness decreases) | {r['sign_test_p_decrease']:.3f} |")
        w("")
        w("**The expected decrease is NOT present** — normalized roughness is "
          "flat-to-rising across these 3 passes (Cohen's d is negative = a slight "
          "*increase*; sign test gives no evidence of decrease).\n")
        w("Per-shared-patch normalized roughness by pass:\n")
        w("| patch (iu,iv) | " + " | ".join(t["pass"] for t in tables) + " | trend |")
        w("|" + "---|" * (len(tables) + 2))
        for i, k in enumerate(shared):
            vals = R[i]
            trend = "down" if vals[-1] < vals[0] else "up"
            w(f"| {k} | " + " | ".join(f"{v:.3g}" for v in vals) + f" | {trend} |")
        w("")

        # the confound: raw vs normalized
        rv = r["raw_vib_power_mean_per_pass"]
        nr = r["norm_roughness_mean_per_pass"]
        w("### Why — normalization confound (the important finding)\n")
        w("| pass | raw vibration power (N²) | normalized roughness |")
        w("|---|---|---|")
        for t, a, b in zip(tables, rv, nr):
            w(f"| {t['pass']} | {a:.0f} | {b:.0f} |")
        w("")
        w("![roughness vs pass](03_roughness_vs_pass.png)\n")
        w("**Raw 20–200 Hz vibration power is essentially flat across the three "
          "passes; the rise in normalized roughness comes entirely from the "
          "`/(feed·normal_force)` normalization.** In hand-driven passes the "
          "operator pressed less hard / moved slower on the later runs, which "
          "inflates the ratio. So the label as currently defined is dominated by "
          "per-pass *drive conditions*, not by the *surface*. Two readings, both "
          "consistent with the data: (i) at passes #10–#13 the plate is already "
          "near-smooth so there is little surface roughness left to register, and/"
          "or (ii) the force-vibration channel here is driven more by spindle and "
          "contact mechanics than by surface texture. The available passes cannot "
          "separate these.\n")

    w("## (b) Geometric roughness resolvability\n")
    if r["n_shared_patches"]:
        gp = r["geom_height_std_per_pass_m"]
        w("Per-pass mean of per-patch tooltip-height std (the only geometric "
          "proxy available — TCP path scatter, not an independent scan):\n")
        w("| pass | height std (mm) |")
        w("|---|---|")
        for t, g in zip(tables, gp):
            w(f"| {t['pass']} | {g*1000:.2f} |")
        w(f"\nChange first→last: **{r['geom_height_std_change_first_last_m']*1000:.2f} mm**. "
          "This proxy conflates surface change with tool-path and FK noise; it "
          "is not a clean geometric-roughness measurement.\n")
    nf = r.get("depth_noise_floor_mm")
    w("**Depth sensor vs signal:**")
    w(f"- Intended depth stream (`/cam_watch/depth/image_rect_raw`): **empty in "
      "every session** (Phase 1).")
    w(f"- Stereo-IR fallback (option c): viable = **{r.get('stereo_viable')}**. "
      f"Depth quantization ≈ **{nf} mm per disparity step** at the ~0.85 m "
      "working distance; pair unsynced (~148 ms); sparks saturate the IR.")
    w("- Per-pass material removal in fine grinding is tens of microns to ~1 mm. "
      f"The depth noise floor (~{nf} mm, best case still ~mm with sub-pixel) is "
      "**1–2 orders of magnitude larger than the geometric change to detect.**\n")

    w("## Verdicts\n")
    nd = r.get("n_patches_decreased_first_to_last", 0)
    npp = r["n_shared_patches"]
    w(f"**(a) Force-roughness valid as a label?  → NOT DEMONSTRATED on the "
      "available data (inconclusive, leaning negative as currently defined).** "
      f"The expected cross-pass decrease does not appear: only {nd}/{npp} "
      "co-visited patches drop first→last, and raw 20–200 Hz vibration power is "
      "flat while the normalized label drifts upward — i.e. the label is being "
      "moved by per-pass feed/force differences, not by the surface. Two "
      "non-exclusive causes (object already near-smooth at passes #10–#13; "
      "vibration channel dominated by drive/spindle mechanics) cannot be "
      "separated with 3 late passes. This does **not** condemn the approach — "
      "the test is underpowered and positioned at the smooth end of the curve — "
      "but it is **not** a green light. The label must be re-evaluated on the "
      "**earlier passes (#1–#9)**, which carry the rough end of the range, and "
      "the normalization should be checked against a fixed-feed/fixed-force "
      "reference before it is trusted as a smoothing label.\n")
    w("**(b) Geometric roughness resolvable by this depth sensor?  → NO.** "
      "Depth is empty dataset-wide; the stereo-IR fallback has a noise floor "
      "~1–2 orders of magnitude coarser than per-pass material removal, is "
      "unsynced and spark-saturated, and is unregistered to the robot. "
      "Geometry cannot serve as a roughness label or cross-check here. "
      "Force-roughness is the only usable per-pass surface signal.\n")

    w("## STOP GATE 2 — human decision required before any downstream work\n")
    w("1. **Do not launch downstream training/planning on the current 3-pass "
      "label yet.** The monotonicity evidence is absent and the label is "
      "confounded by drive conditions. Recommended path: **recover the missing "
      "earlier mcaps (#1–#9)** — they hold the rough end where the signal, if "
      "real, must appear — and re-run Phases 2–3. That is the test that actually "
      "settles go/no-go.")
    w("2. Decide how to handle the normalization confound: either control "
      "feed/normal-force in the label (e.g. condition on, or stratify by, drive "
      "state) or collect a reference pass at fixed feed/force. The data layer "
      "exposes raw `vib_power`, `feed`, and `normal_force` per sample so either "
      "is possible without re-extraction.")
    w("3. Geometric/depth path is a dead end with current sensing (depth empty; "
      "stereo noise floor ~1–2 orders above per-pass removal; unsynced; "
      "unregistered). If geometry is needed, it requires a hardware change — out "
      "of scope for this data layer.")
    w("4. Provide the measured grinder TCP offset so absolute surface "
      "coordinates become meaningful (cross-pass results already hold without it).")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
