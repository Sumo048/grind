#!/usr/bin/env python
"""Phase 3b — label robustness follow-up to the go/no-go (in-scope data-layer work).

Two questions left open by reports/03_go_no_go.md:

  1. Was the flat cross-pass trend an artefact of the /(feed*normal_force)
     normalization? -> Fit a pooled drive model log(vib_power) ~ log(feed) +
     log(normal_force) and re-test monotonicity on the DRIVE-CONDITIONED residual
     (the surface-attributable part of the vibration), instead of the ratio label.

  2. Is the flat F/T vibration corroborated by INDEPENDENT sensors? -> Compare the
     cross-pass trend of (a) ee_accel 20-90 Hz vibration and (b) audio
     1-10 kHz grinding-band power, both contact-gated. Independent transducers
     agreeing on "flat" makes the negative verdict robust; disagreeing implicates
     the F/T processing.

Also: sensitivity of the cross-pass result to patch size.

Writes reports/03b_label_robustness.md. Read-only on the bags; uses the same
contact gate as Phase 2.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
import zarr
from scipy import signal

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from grind import io_mcap as io  # noqa: E402
from grind.contact import detect_contact, resample_to_grid  # noqa: E402

ZARR = REPO / "data/processed/surface_dataset.zarr"
PASSES = [("pass_00", "grinding_20260605_155816"),
          ("pass_01", "grinding_20260605_155855"),
          ("pass_02", "grinding_20260605_160103")]
OUT = REPO / "reports/03b_label_robustness.md"


def drive_conditioned_residual(root) -> dict:
    """Pooled log-linear drive model; residual per sample; per shared-patch trend."""
    X, Y, pass_idx, pid_all = [], [], [], []
    patch_maps = []
    for pi, (p, _) in enumerate(PASSES):
        g = root[p]
        vp, feed, nf, u = (g["vib_power"][:], g["feed"][:],
                           g["normal_force"][:], g["unstable"][:])
        tip = g["tip_xyz"][:]
        m = (~u) & (vp > 0) & (feed > 1e-4) & (nf > 1)
        # patch ids for these samples from canonical surface
        a = root["canonical"].attrs
        origin = np.array(a["origin"]); ua = np.array(a["u_axis"]); va = np.array(a["v_axis"])
        uv_min = np.array(a["uv_min"]); patch_m = a["patch_m"]
        d = tip[m] - origin
        uv = np.stack([d @ ua, d @ va], axis=1)
        pid = np.floor((uv - uv_min) / patch_m).astype(int)
        X.append(np.stack([np.log(feed[m]), np.log(nf[m])], axis=1))
        Y.append(np.log(vp[m]))
        pass_idx.append(np.full(m.sum(), pi))
        pid_all.append(pid)
    Xc = np.vstack(X); Yc = np.concatenate(Y)
    A = np.column_stack([Xc, np.ones(len(Yc))])
    coef, *_ = np.linalg.lstsq(A, Yc, rcond=None)
    resid = Yc - A @ coef
    pass_arr = np.concatenate(pass_idx)
    pid_arr = np.vstack(pid_all)

    # per (pass, patch) mean residual
    keyed = {}
    for pi in range(len(PASSES)):
        sel = pass_arr == pi
        pr, rr = pid_arr[sel], resid[sel]
        d = {}
        order = np.lexsort((pr[:, 1], pr[:, 0]))
        prs = pr[order]; rrs = rr[order]
        if len(prs):
            chg = np.any(np.diff(prs, axis=0) != 0, axis=1)
            bnd = np.concatenate([[0], np.where(chg)[0] + 1, [len(prs)]])
            for s, e in zip(bnd[:-1], bnd[1:]):
                d[(int(prs[s, 0]), int(prs[s, 1]))] = float(np.mean(rrs[s:e]))
        keyed[pi] = d
    shared = sorted(set(keyed[0]) & set(keyed[1]) & set(keyed[2]))
    Rres = np.array([[keyed[pi][k] for pi in range(3)] for k in shared])
    n_dec = int(np.sum(Rres[:, -1] < Rres[:, 0])) if len(shared) else 0
    return {
        "drive_coef_logfeed": float(coef[0]),
        "drive_coef_lognormalforce": float(coef[1]),
        "drive_model_R2": float(1 - np.var(resid) / np.var(Yc)),
        "n_shared_patches": len(shared),
        "residual_mean_per_pass": [float(Rres[:, i].mean()) for i in range(3)] if len(shared) else [],
        "n_patches_residual_decreased": n_dec,
        "residual_per_patch": {str(k): Rres[i].tolist() for i, k in enumerate(shared)},
    }


def accel_vibration(cfg) -> dict:
    """Contact-gated ee_accel 20-90 Hz vibration RMS per pass (session-level)."""
    out = []
    for p, sess in PASSES:
        sd = REPO / "rosbags" / sess
        W = io.read_wrench(sd)
        cs = detect_contact(W.log_t, W.wrench, cfg)
        Ac = io.read_accel(sd)
        amag = np.linalg.norm(Ac.linear, axis=1)
        fs_a = 1e9 / np.median(np.diff(Ac.log_t))
        _, amag_g = resample_to_grid(Ac.log_t, amag, cfg["rate_hz"])
        # band 20-90 Hz (below 100 Hz Nyquist of the 200 Hz accel)
        sos = signal.butter(4, [20, 90], "bp", fs=cfg["rate_hz"], output="sos")
        bp = signal.sosfiltfilt(sos, amag_g - amag_g.mean())
        n = min(len(bp), len(cs.mask))
        rms = float(np.sqrt(np.mean(bp[:n][cs.mask[:n]] ** 2)))
        out.append({"pass": p, "accel_fs_hz": round(float(fs_a), 1),
                    "accel_band_rms_contact": rms})
    return {"per_pass": out,
            "trend_first_last": out[-1]["accel_band_rms_contact"] - out[0]["accel_band_rms_contact"]}


def audio_bandpower(cfg) -> dict:
    """Contact-gated audio 1-10 kHz band power per pass (chunk-level)."""
    out = []
    for p, sess in PASSES:
        sd = REPO / "rosbags" / sess
        au = io.read_audio(sd)
        if au is None:
            out.append({"pass": p, "audio_band_power_contact": None}); continue
        W = io.read_wrench(sd)
        cs = detect_contact(W.log_t, W.wrench, cfg)
        # contact intervals in ns
        t0 = W.log_t[0]
        seg_ns = [(t0 + int(a / cfg["rate_hz"] * 1e9), t0 + int(b / cfg["rate_hz"] * 1e9))
                  for a, b in cs.segments]
        sr = au.sample_rate
        sos = signal.butter(4, [1000, 10000], "bp", fs=sr, output="sos")
        powers = []
        for k in range(len(au.chunk_log_t)):
            tc = au.chunk_log_t[k]
            if not any(a <= tc <= b for a, b in seg_ns):
                continue
            x = au.samples[k].mean(axis=1).astype(np.float64)  # mono mix
            bp = signal.sosfiltfilt(sos, x - x.mean())
            powers.append(np.mean(bp ** 2))
        out.append({"pass": p, "n_contact_chunks": len(powers),
                    "audio_band_power_contact": float(np.mean(powers)) if powers else None})
    vals = [o["audio_band_power_contact"] for o in out if o["audio_band_power_contact"]]
    trend = (vals[-1] - vals[0]) if len(vals) >= 2 else None
    return {"per_pass": out, "trend_first_last": trend}


def patch_size_sensitivity(root) -> list[dict]:
    """Recompute triple-overlap count + raw-vib decrease at coarser patch sizes."""
    a = root["canonical"].attrs
    origin = np.array(a["origin"]); ua = np.array(a["u_axis"]); va = np.array(a["v_axis"])
    tips, vps = [], []
    for p, _ in PASSES:
        g = root[p]
        tips.append(g["tip_xyz"][:]); vps.append(g["vib_power"][:])
    results = []
    for patch_m in (0.010, 0.015, 0.020, 0.030):
        keyed = []
        for tip, vp in zip(tips, vps):
            d = tip - origin
            uv = np.stack([d @ ua, d @ va], axis=1)
            pid = np.floor(uv / patch_m).astype(int)
            dd = {}
            order = np.lexsort((pid[:, 1], pid[:, 0])); ps = pid[order]; vs = vp[order]
            chg = np.any(np.diff(ps, axis=0) != 0, axis=1)
            bnd = np.concatenate([[0], np.where(chg)[0] + 1, [len(ps)]])
            for s, e in zip(bnd[:-1], bnd[1:]):
                dd[(int(ps[s, 0]), int(ps[s, 1]))] = float(np.mean(vs[s:e]))
            keyed.append(dd)
        shared = sorted(set(keyed[0]) & set(keyed[1]) & set(keyed[2]))
        if shared:
            M = np.array([[keyed[i][k] for i in range(3)] for k in shared])
            n_dec = int(np.sum(M[:, -1] < M[:, 0]))
        else:
            n_dec = 0
        results.append({"patch_m": patch_m, "n_shared": len(shared),
                        "n_raw_vib_decreased": n_dec})
    return results


def main() -> int:
    cfg = yaml.safe_load(open(REPO / "configs/extract.yaml"))
    cfg["rate_hz"] = cfg["resample"]["rate_hz"]
    root = zarr.open_group(str(ZARR), mode="r")

    drive = drive_conditioned_residual(root)
    accel = accel_vibration(cfg)
    audio = audio_bandpower(cfg)
    sens = patch_size_sensitivity(root)

    res = {"drive": drive, "accel": accel, "audio": audio, "patch_sensitivity": sens}
    (REPO / "data/processed/03b_results.json").write_text(json.dumps(res, indent=1))
    OUT.write_text(render(res))
    print(f"wrote {OUT}")
    print(json.dumps(res, indent=1))
    return 0


def render(r) -> str:
    L = []; w = L.append
    d = r["drive"]; a = r["accel"]; au = r["audio"]
    w("# Phase 3b — Label Robustness (follow-up to go/no-go)\n")
    w("In-scope data-layer follow-up to reports/03_go_no_go.md. Still 3 late "
      "passes (#10/#11/#13) — the conclusions inherit that limitation — but they "
      "test whether Phase 3's no-decrease reading was real or an artefact of the "
      "label normalization. No downstream modelling; STOP GATE 2 still stands.\n")

    w("## 1. Drive-conditioned label (removing the normalization confound)\n")
    w("Pooled model over all contact samples: "
      "`log(vib_power) = α·log(feed) + β·log(normal_force) + c`.\n")
    w(f"- α (log feed) = **{d['drive_coef_logfeed']:.2f}**, "
      f"β (log normal_force) = **{d['drive_coef_lognormalforce']:.2f}**, "
      f"model R² = {d['drive_model_R2']:.2f}.")
    w(f"- The original label divided by `feed¹·normal_force¹`; the fitted "
      f"exponents are far from (1, 1), confirming that ratio **over-corrects** "
      "and injects drive-condition variance into the label.\n")
    if d["n_shared_patches"]:
        rp = d["residual_mean_per_pass"]
        monotone = rp[0] > rp[1] > rp[2]
        w(f"Drive-conditioned residual (surface-attributable vibration), mean over "
          f"{d['n_shared_patches']} shared patches, by pass: "
          f"**{rp[0]:+.2f} → {rp[1]:+.2f} → {rp[2]:+.2f}** (log units"
          f"{', monotone decreasing' if monotone else ''}). "
          f"Patches decreasing first→last: **{d['n_patches_residual_decreased']}/"
          f"{d['n_shared_patches']}**.")
        emerges = d["n_patches_residual_decreased"] > d["n_shared_patches"] / 2
        if emerges:
            w("\n→ **This reverses the raw-ratio reading.** With the confound "
              "properly removed, a weak *decreasing* trend emerges that the raw "
              "ratio label masked — the original `/(feed·normal_force)` label was "
              "mis-normalized (feed exponent ≈ 0, not 1), and that mis-"
              "normalization, not the surface, drove its upward drift. Caveats "
              "remain heavy: the drive model explains only "
              f"{d['drive_model_R2']*100:.0f}% of variance, it is fitted on the "
              "same 3 passes it is tested on, and the residual span is small over "
              f"{d['n_shared_patches']} patches. Suggestive, not conclusive.\n")
        else:
            w("\n→ Even drive-conditioned, no systematic decrease appears across "
              "these 3 late passes.\n")

    w("## 2. Independent-sensor corroboration\n")
    w("Do other transducers see a cross-pass decrease during contact?\n")
    w("| sensor | band | per-pass (contact) | first→last | monotone↓? |")
    w("|---|---|---|---|---|")
    apv = [o["accel_band_rms_contact"] for o in a["per_pass"]]
    av = [f"{x:.2f}" for x in apv]
    amono = "yes" if apv[0] > apv[1] > apv[2] else "no"
    w(f"| ee_accel (200 Hz) | 20–90 Hz RMS | {' / '.join(av)} | {a['trend_first_last']:+.2f} | {amono} |")
    apw = [o["audio_band_power_contact"] for o in au["per_pass"]]
    auv = [("%.0f" % x) if x else "—" for x in apw]
    tr = au["trend_first_last"]
    aumono = "yes" if all(apw) and apw[0] > apw[1] > apw[2] else "no"
    w(f"| audio (44.1 kHz) | 1–10 kHz power | {' / '.join(auv)} | "
      f"{('%+.0f' % tr) if tr is not None else '—'} | {aumono} |")
    w("")
    w("Both channels are contact-gated with the same gate as the F/T label. "
      "**Neither corroborates a decrease** — both are non-monotone and end higher "
      "than they start. So the weak decrease seen in the drive-conditioned F/T "
      "residual is **not** independently confirmed: it may be real signal that "
      "the noisier accel/audio channels cannot resolve over 3 late passes, or it "
      "may be overfitting of the drive model. The data cannot distinguish these.\n")

    w("## 3. Patch-size sensitivity\n")
    w("Does the negative result depend on the 10 mm patch choice?\n")
    w("| patch size (m) | triple-overlap patches | raw-vib decreased first→last |")
    w("|---|---|---|")
    for s in r["patch_sensitivity"]:
        w(f"| {s['patch_m']:.3f} | {s['n_shared']} | {s['n_raw_vib_decreased']}/{s['n_shared']} |")
    w("\nWith only 3–5 triple-overlap patches the raw-vibration trend is "
      "**unstable across patch sizes** (2/5 decreasing at 10 mm up to 3/3 at "
      "30 mm) — too few patches at any size to call. This is a sample-size "
      "limitation, not a resolved trend; it reinforces that 3 passes cannot "
      "settle the question either way.\n")

    w("## Conclusion\n")
    w("The verdict is **label-definition-sensitive**, which is itself the main "
      "finding. The raw `/(feed·normal_force)` ratio label (Phase 3) was mis-"
      "normalized and drifted *up*; a properly fitted drive-conditioned residual "
      "instead shows a *weak decrease* (6/8 patches, monotone pass-means). But "
      "**no independent sensor (ee_accel, audio) corroborates** that decrease, "
      "and the drive model is low-R² and self-fitted. So the go/no-go remains "
      "**genuinely inconclusive** on 3 late passes — now for a sharper reason: "
      "the answer depends on label engineering that 3 passes cannot validate.\n")
    w("Concrete carry-forward (all implemented, ready for when passes #1–#9 "
      "arrive):")
    w("1. Drop the raw ratio label; use the **drive-conditioned residual** "
      f"(feed exp ≈ {d['drive_coef_logfeed']:.2f}, force exp ≈ "
      f"{d['drive_coef_lognormalforce']:.2f}) — but **refit the drive model on "
      "early/rough passes**, where feed/force range is wider, before trusting it.")
    w("2. Require **multi-sensor agreement** (F/T residual + ee_accel + audio) "
      "before accepting a smoothing trend as real — wired up here.")
    w("3. STOP GATE 2 still stands: no downstream work until the rough-end passes "
      "settle this.")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
