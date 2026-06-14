#!/usr/bin/env python
"""ar_planner Phase 3: stress-test the persistence result from
approaches/force_supervised/ (R2=+0.30, rho=+0.51 region-blocked, 35 pairs)
before any AR planner is built.

Reads ONLY cached tables from approaches/force_supervised/cache/ (read-only)
and writes results JSON to approaches/ar_planner/cache/. Analysis only.

Sections (mirror reports/p3_persistence_validation.md):
  1 stratified persistence (on-strip iv==0 only; per pair; edge contrast)
  2 partial persistence (control iv, iu, pair, t_first; residualized)
  3 label variants (y_resid train-only refit per split; y_ratio)
  4 spatial structure of the label field (variogram / lag correlation)
  5 controllability proxy (Delta-label vs prev-pass contact intensity)
  6 termination feasibility (first-vs-last label overlap per patch)

Persistence has NO fitted parameters, so "region-blocked CV" pooled
predictions are identical to full-sample evaluation; significance comes from
permutation (label shuffled within pair x stratum), uncertainty from
bootstrap (resample rows within pair x stratum).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve()
APPROACH = HERE.parents[1]
FS_CACHE = APPROACH.parent / "force_supervised" / "cache"
OUT = APPROACH / "cache"

RNG = np.random.default_rng(7)
N_PERM = 10000
N_BOOT = 10000
REGION_BLOCKS = [(5, 9), (10, 13), (14, 16), (17, 19)]  # same as f2_rung1.py
PATCH_M = 0.010  # m, from canonical grid (reports/02_schema)


# ---------------------------------------------------------------- utilities
def r2_persist(y, yhat):
    ss = ((y - yhat) ** 2).sum()
    st_ = ((y - y.mean()) ** 2).sum()
    return float(1 - ss / st_) if st_ > 0 else np.nan


def perm_p(y, yhat, groups, stat_fn, n=N_PERM):
    """One-sided p: P(stat(perm) >= stat(obs)); y permuted within groups."""
    obs = stat_fn(y, yhat)
    cnt = 0
    gids = [np.where(groups == g)[0] for g in np.unique(groups)]
    for _ in range(n):
        yp = y.copy()
        for idx in gids:
            yp[idx] = RNG.permutation(yp[idx])
        if stat_fn(yp, yhat) >= obs:
            cnt += 1
    return (cnt + 1) / (n + 1)


def boot_ci(y, yhat, groups, stat_fn, n=N_BOOT):
    """Percentile 95% CI, resampling rows within groups."""
    gids = [np.where(groups == g)[0] for g in np.unique(groups)]
    vals = []
    for _ in range(n):
        idx = np.concatenate([RNG.choice(g, len(g), replace=True) for g in gids])
        v = stat_fn(y[idx], yhat[idx])
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def spear(y, yhat):
    if len(np.unique(y)) < 2 or len(np.unique(yhat)) < 2:
        return np.nan
    return float(stats.spearmanr(yhat, y).statistic)


def persistence_block(y, yhat, groups, tag):
    out = {
        "n": int(len(y)),
        "R2": r2_persist(y, yhat),
        "pearson": float(stats.pearsonr(yhat, y).statistic) if len(y) > 2 else np.nan,
        "spearman": spear(y, yhat),
        "perm_p_R2": perm_p(y, yhat, groups, r2_persist),
        "perm_p_rho": perm_p(y, yhat, groups, spear),
        "boot_R2_ci": boot_ci(y, yhat, groups, r2_persist),
        "boot_rho_ci": boot_ci(y, yhat, groups, spear),
    }
    print(f"  {tag:34s} n={out['n']:2d} R2={out['R2']:+.3f} "
          f"CI[{out['boot_R2_ci'][0]:+.2f},{out['boot_R2_ci'][1]:+.2f}] "
          f"rho={out['spearman']:+.3f} CI[{out['boot_rho_ci'][0]:+.2f},{out['boot_rho_ci'][1]:+.2f}] "
          f"p_R2={out['perm_p_R2']:.4f} p_rho={out['perm_p_rho']:.4f}")
    return out


def rank(x):
    return stats.rankdata(x)


def partial_corr(y, x, Z, n_perm=N_PERM, groups=None, use_rank=True):
    """Partial corr of (y, x) given confound matrix Z (with intercept).
    Freedman-Lane permutation on y residuals, within groups."""
    if use_rank:
        y, x = rank(y), rank(x)
        Z = np.column_stack([rank(Z[:, j]) for j in range(Z.shape[1])])
    A = np.column_stack([Z, np.ones(len(y))])
    by, *_ = np.linalg.lstsq(A, y, rcond=None)
    bx, *_ = np.linalg.lstsq(A, x, rcond=None)
    ry, rx = y - A @ by, x - A @ bx
    if ry.std() == 0 or rx.std() == 0:
        return {"r": np.nan, "perm_p": np.nan}
    obs = float(np.corrcoef(ry, rx)[0, 1])
    if groups is None:
        groups = np.zeros(len(y))
    gids = [np.where(groups == g)[0] for g in np.unique(groups)]
    cnt = 0
    yfit = A @ by
    for _ in range(n_perm):
        rp = ry.copy()
        for idx in gids:
            rp[idx] = RNG.permutation(rp[idx])
        yp = yfit + rp
        byp, *_ = np.linalg.lstsq(A, yp, rcond=None)
        ryp = yp - A @ byp
        if abs(np.corrcoef(ryp, rx)[0, 1]) >= abs(obs):
            cnt += 1
    return {"r": obs, "perm_p": (cnt + 1) / (n_perm + 1)}


# ---------------------------------------------------------------- data load
def load():
    t = np.load(FS_CACHE / "rung1_table.npz", allow_pickle=False)
    table = {k: t[k] for k in t.files}
    inv = json.loads((FS_CACHE / "phase0_inventory.json").read_text())
    samples = {}
    for p in ["pass_00", "pass_01", "pass_02"]:
        d = np.load(FS_CACHE / f"samples_{p}.npz")
        samples[p] = {k: d[k] for k in d.files}
    # prev-pass t_first per row (for clock partial)
    prev_tf = np.full(len(table["iu"]), np.nan)
    prev_of = {"pass_00->pass_01": "pass_00", "pass_01->pass_02": "pass_01"}
    for pair, prev in prev_of.items():
        lut = {(r["iu"], r["iv"]): r["t_first_contact"]
               for r in inv["patch_rows"][prev]}
        m = table["pair"] == pair
        prev_tf[m] = [lut[(u, v)] for u, v in zip(table["iu"][m], table["iv"][m])]
    table["ar_tfirst"] = prev_tf
    return table, inv, samples


def stable_logs(s):
    m = ~s["unstable"]
    return {
        "iu": s["iu"][m], "iv": s["iv"][m],
        "log_vib": np.log(np.maximum(s["vib_power"][m], 1e-12)),
        "log_feed": np.log(np.maximum(s["feed"][m], 1e-6)),
        "log_nf": np.log(np.maximum(s["normal_force"][m], 1e-6)),
    }


def patch_mean_resid(sl, coef, iu, iv):
    resid = sl["log_vib"] - coef[0] * sl["log_feed"] - coef[1] * sl["log_nf"] - coef[2]
    m = (sl["iu"] == iu) & (sl["iv"] == iv)
    return float(resid[m].mean()) if m.any() else np.nan


def fit_drive(sls, keysets):
    """Fit log_vib ~ a*log_feed + b*log_nf + c on samples whose (iu,iv) is in
    keysets[pass_name]. sls: {pass_name: stable_logs}."""
    Xs, ys = [], []
    for p, keys in keysets.items():
        sl = sls[p]
        m = np.array([(u, v) in keys for u, v in zip(sl["iu"], sl["iv"])])
        Xs.append(np.stack([sl["log_feed"][m], sl["log_nf"][m]], 1))
        ys.append(sl["log_vib"][m])
    A = np.concatenate(Xs)
    A = np.column_stack([A, np.ones(len(A))])
    coef, *_ = np.linalg.lstsq(A, np.concatenate(ys), rcond=None)
    return coef


# ---------------------------------------------------------------- sections
def sec1_stratified(table, res):
    print("\n== 1. stratified persistence (y_logvib, yhat = ar_logvib)")
    y, ar = table["y_logvib"], table["ar_logvib"]
    iv, pair = table["iv"], table["pair"]
    strata = {
        "all_35 (replication)": np.ones(len(y), bool),
        "on_strip_iv0 (pooled)": iv == 0,
        "on_strip_pair0 (00->01)": (iv == 0) & (pair == "pass_00->pass_01"),
        "on_strip_pair1 (01->02 = split B)": (iv == 0) & (pair == "pass_01->pass_02"),
        "edge_iv>0 (contrast, pair0 only)": iv > 0,
        "all_pair0 (00->01)": pair == "pass_00->pass_01",
    }
    res["1_stratified"] = {}
    for tag, m in strata.items():
        res["1_stratified"][tag] = persistence_block(y[m], ar[m], pair[m], tag)


def sec2_partial(table, res):
    print("\n== 2. partial persistence (y_logvib)")
    y, ar = table["y_logvib"], table["ar_logvib"]
    iv, iu, pair = table["iv"].astype(float), table["iu"].astype(float), table["pair"]
    tf, artf = table["t_first"], table["ar_tfirst"]
    onstrip = table["iv"] == 0
    res["2_partial"] = {}
    confs = {
        "given_iv": np.column_stack([iv]),
        "given_iu": np.column_stack([iu]),
        "given_iv_iu": np.column_stack([iv, iu]),
        "given_iv_iu_pair": np.column_stack([iv, iu, (pair == "pass_01->pass_02").astype(float)]),
        "given_iv_iu_tfirst": np.column_stack([iv, iu, tf, artf]),
    }
    for tag, Z in confs.items():
        out = partial_corr(y, ar, Z, groups=pair)
        out["n"] = int(len(y))
        res["2_partial"][tag] = out
        print(f"  partial rank-corr {tag:22s} r={out['r']:+.3f} perm_p={out['perm_p']:.4f}")
    # within on-strip stratum, control along-strip position + clock
    for tag, Z in {
        "onstrip_given_iu": np.column_stack([iu[onstrip]]),
        "onstrip_given_iu_tfirst": np.column_stack([iu[onstrip], tf[onstrip], artf[onstrip]]),
    }.items():
        out = partial_corr(y[onstrip], ar[onstrip], Z, groups=pair[onstrip])
        out["n"] = int(onstrip.sum())
        res["2_partial"][tag] = out
        print(f"  partial rank-corr {tag:22s} r={out['r']:+.3f} perm_p={out['perm_p']:.4f} n={out['n']}")
    # raw on-strip clock structure for context
    res["2_partial"]["context"] = {
        "rho_y_tfirst_onstrip": float(stats.spearmanr(y[onstrip], tf[onstrip]).statistic),
        "rho_ar_artfirst_onstrip": float(stats.spearmanr(ar[onstrip], artf[onstrip]).statistic),
        "rho_tfirst_artfirst_onstrip": float(stats.spearmanr(tf[onstrip], artf[onstrip]).statistic),
        "rho_y_iu_onstrip": float(stats.spearmanr(y[onstrip], iu[onstrip]).statistic),
    }
    print("  context:", {k: round(v, 3) for k, v in res["2_partial"]["context"].items()})


def sec2b_drive_persistence(table, samples, res):
    """Is on-strip rank persistence just persistent OPERATOR DRIVE (the
    operator applying similar force/dwell at the same spot every pass)?
    Partial out current- and prev-pass contact force and dwell."""
    print("\n== 2b. drive-persistence control (on-strip)")
    y, ar, pair = table["y_logvib"], table["ar_logvib"], table["pair"]
    onstrip = table["iv"] == 0
    cur_pass = {"pass_00->pass_01": "pass_01", "pass_01->pass_02": "pass_02"}
    prev_pass = {"pass_00->pass_01": "pass_00", "pass_01->pass_02": "pass_01"}
    n = len(y)
    cols = {k: np.full(n, np.nan) for k in
            ["nf_cur", "nf_prev", "dwell_cur", "dwell_prev", "feed_cur"]}
    for i in range(n):
        fc = effort_features(samples[cur_pass[table["pair"][i]]],
                             table["iu"][i], table["iv"][i])
        fp = effort_features(samples[prev_pass[table["pair"][i]]],
                             table["iu"][i], table["iv"][i])
        if fc:
            cols["nf_cur"][i] = np.log(max(fc["mean_nf"], 1e-6))
            cols["dwell_cur"][i] = fc["dwell_s"]
        if fp:
            cols["nf_prev"][i] = np.log(max(fp["mean_nf"], 1e-6))
            cols["dwell_prev"][i] = fp["dwell_s"]
        sc = samples[cur_pass[table["pair"][i]]]
        mc = (sc["iu"] == table["iu"][i]) & (sc["iv"] == table["iv"][i])
        cols["feed_cur"][i] = np.log(max(sc["feed"][mc].mean(), 1e-6))
    m = onstrip & np.all([np.isfinite(v) for v in cols.values()], axis=0)
    res["2b_drive"] = {"n": int(m.sum())}
    # is the drive itself spatially persistent?
    res["2b_drive"]["rho_nf_cur_prev"] = float(
        stats.spearmanr(cols["nf_cur"][m], cols["nf_prev"][m]).statistic)
    res["2b_drive"]["rho_dwell_cur_prev"] = float(
        stats.spearmanr(cols["dwell_cur"][m], cols["dwell_prev"][m]).statistic)
    res["2b_drive"]["rho_y_nf_cur"] = float(
        stats.spearmanr(y[m], cols["nf_cur"][m]).statistic)
    res["2b_drive"]["rho_ar_nf_prev"] = float(
        stats.spearmanr(ar[m], cols["nf_prev"][m]).statistic)
    print("  on-strip drive persistence: rho(nf_cur,nf_prev)="
          f"{res['2b_drive']['rho_nf_cur_prev']:+.3f} "
          f"rho(dwell_cur,dwell_prev)={res['2b_drive']['rho_dwell_cur_prev']:+.3f}")
    print(f"  mechanical coupling: rho(y,nf_cur)={res['2b_drive']['rho_y_nf_cur']:+.3f} "
          f"rho(ar,nf_prev)={res['2b_drive']['rho_ar_nf_prev']:+.3f}")
    for tag, names in {
        "given_nf_both": ["nf_cur", "nf_prev"],
        "given_nf_dwell_both": ["nf_cur", "nf_prev", "dwell_cur", "dwell_prev"],
        "given_nf_dwell_feed": ["nf_cur", "nf_prev", "dwell_cur", "dwell_prev", "feed_cur"],
    }.items():
        Z = np.column_stack([cols[k][m] for k in names])
        out = partial_corr(y[m], ar[m], Z, groups=pair[m])
        out["n"] = int(m.sum())
        res["2b_drive"][tag] = out
        print(f"  on-strip partial rank-corr {tag:20s} r={out['r']:+.3f} "
              f"perm_p={out['perm_p']:.4f}")


def sec3_label_variants(table, samples, res):
    print("\n== 3. label variants")
    pair, iv = table["pair"], table["iv"]
    iu_t, iv_t = table["iu"], table["iv"]
    label_pass = {"pass_00->pass_01": "pass_01", "pass_01->pass_02": "pass_02"}
    prev_pass = {"pass_00->pass_01": "pass_00", "pass_01->pass_02": "pass_01"}
    sls = {p: stable_logs(samples[p]) for p in samples}
    n = len(table["iu"])
    res["3_variants"] = {}

    # --- y_resid, drive model refit on TRAIN label-side samples per region fold
    folds = [(table["iu"] >= lo) & (table["iu"] <= hi) for lo, hi in REGION_BLOCKS]
    y_all, ar_all = np.full(n, np.nan), np.full(n, np.nan)
    coefs = []
    for te in folds:
        tr = ~te
        keysets = {}
        for pr in np.unique(pair):
            m = (pair == pr) & tr
            keysets.setdefault(label_pass[pr], set()).update(
                zip(table["iu"][m].tolist(), table["iv"][m].tolist()))
        coef = fit_drive(sls, keysets)
        coefs.append([round(float(c), 3) for c in coef])
        for i in np.where(te)[0]:
            pr = pair[i]
            y_all[i] = patch_mean_resid(sls[label_pass[pr]], coef, iu_t[i], iv_t[i])
            ar_all[i] = patch_mean_resid(sls[prev_pass[pr]], coef, iu_t[i], iv_t[i])
    res["3_variants"]["y_resid_coefs_per_fold"] = coefs
    ok = np.isfinite(y_all) & np.isfinite(ar_all)
    res["3_variants"]["y_resid_regionCV_all"] = persistence_block(
        y_all[ok], ar_all[ok], pair[ok], "y_resid regionCV all")
    m = ok & (iv == 0)
    res["3_variants"]["y_resid_regionCV_onstrip"] = persistence_block(
        y_all[m], ar_all[m], pair[m], "y_resid regionCV on-strip")

    # --- y_resid, split B (fit on pair0 patches' label-side samples = pass_01)
    trB = pair == "pass_00->pass_01"
    keysets = {"pass_01": set(zip(table["iu"][trB].tolist(), table["iv"][trB].tolist()))}
    coefB = fit_drive(sls, keysets)
    res["3_variants"]["y_resid_coefs_splitB"] = [round(float(c), 3) for c in coefB]
    teB = np.where(~trB)[0]
    yB = np.array([patch_mean_resid(sls["pass_02"], coefB, iu_t[i], iv_t[i]) for i in teB])
    arB = np.array([patch_mean_resid(sls["pass_01"], coefB, iu_t[i], iv_t[i]) for i in teB])
    res["3_variants"]["y_resid_splitB"] = persistence_block(
        yB, arB, pair[teB], "y_resid split B (01->02)")

    # --- y_ratio
    y, ar = table["y_ratio"], table["ar_ratio"]
    res["3_variants"]["y_ratio_all"] = persistence_block(y, ar, pair, "y_ratio all")
    m = iv == 0
    res["3_variants"]["y_ratio_onstrip"] = persistence_block(
        y[m], ar[m], pair[m], "y_ratio on-strip")


def sec4_spatial(inv, res):
    print("\n== 4. spatial structure of the label field (per pass)")
    res["4_spatial"] = {}
    pooled_pairs = {}
    for p in ["pass_00", "pass_01", "pass_02"]:
        rows = inv["patch_rows"][p]
        iu = np.array([r["iu"] for r in rows], float)
        iv = np.array([r["iv"] for r in rows], float)
        yv = np.array([r["log_vib_mean"] for r in rows], float)
        z = (yv - yv.mean()) / yv.std()
        # all-pairs lag correlation, binned by uv distance (patch units)
        d = np.sqrt((iu[:, None] - iu[None, :]) ** 2 + (iv[:, None] - iv[None, :]) ** 2)
        pp = {}
        bins = [(0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5.5), (5.5, 12.0)]
        for lo, hi in bins:
            ii, jj = np.where((d > lo) & (d <= hi) & (np.arange(len(z))[:, None] < np.arange(len(z))[None, :]))
            key = f"{lo}-{hi}"
            if len(ii) >= 5:
                corr = float(np.mean(z[ii] * z[jj]))  # Moran-style on z-scores
                gamma = float(np.mean(0.5 * (yv[ii] - yv[jj]) ** 2) / yv.var())
                pp[key] = {"n_pairs": int(len(ii)), "autocorr": corr, "gamma_norm": gamma}
                pooled_pairs.setdefault(key, []).append((len(ii), corr, gamma))
            else:
                pp[key] = {"n_pairs": int(len(ii))}
        # 1-D along-strip (iv==0) lag-1..3 autocorrelation
        strip = iv == 0
        su, sy = iu[strip], yv[strip]
        order = np.argsort(su)
        su, sy = su[order], sy[order]
        strip_ac = {}
        for lag in [1, 2, 3]:
            pairs = [(a, b) for a in range(len(su)) for b in range(len(su))
                     if su[b] - su[a] == lag]
            if len(pairs) >= 5:
                aa = np.array([sy[a] for a, b in pairs])
                bb = np.array([sy[b] for a, b in pairs])
                strip_ac[f"lag{lag}"] = {
                    "n": len(pairs),
                    "corr": float(np.corrcoef(aa, bb)[0, 1])}
        res["4_spatial"][p] = {"n_patches": len(rows), "binned": pp,
                               "strip_lag_corr": strip_ac,
                               "label_var": float(yv.var())}
        print(f"  {p}: n={len(rows)}  strip lag-corr:",
              {k: round(v['corr'], 3) for k, v in strip_ac.items()})
        for key, v in pp.items():
            if "autocorr" in v:
                print(f"    d={key} patches: n_pairs={v['n_pairs']:4d} "
                      f"autocorr={v['autocorr']:+.3f} gamma/var={v['gamma_norm']:.3f}")
    pooled = {k: {"autocorr": float(np.average([c for _, c, _ in v], weights=[n for n, _, _ in v])),
                  "gamma_norm": float(np.average([g for _, _, g in v], weights=[n for n, _, _ in v])),
                  "n_pairs": int(sum(n for n, _, _ in v))}
              for k, v in pooled_pairs.items()}
    res["4_spatial"]["pooled"] = pooled
    print("  pooled:", {k: round(v["autocorr"], 3) for k, v in pooled.items()})


def effort_features(s, iu, iv):
    """Contact-intensity stats of one pass at one patch from contact samples."""
    m = (s["iu"] == iu) & (s["iv"] == iv)
    if m.sum() < 3:
        return None
    t = s["t"][m]
    xyz = s["tip_xyz"][m]
    order = np.argsort(t)
    t, xyz = t[order], xyz[order]
    dt = np.diff(t)
    dwell = float(np.sum(np.clip(dt, 0, 0.05)))  # cap gaps; 500 Hz nominal
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    path = float(step[dt < 0.2].sum())
    nf = float(s["normal_force"][m].mean())
    return {"dwell_s": dwell, "path_m": path,
            "path_density": path / (PATCH_M ** 2),
            "mean_nf": nf, "impulse": nf * dwell}


def sec5_controllability(table, samples, res):
    print("\n== 5. controllability proxy (observational)")
    prev_pass = {"pass_00->pass_01": "pass_00", "pass_01->pass_02": "pass_01"}
    n = len(table["iu"])
    feats = {k: np.full(n, np.nan) for k in
             ["dwell_s", "path_m", "path_density", "mean_nf", "impulse"]}
    for i in range(n):
        f = effort_features(samples[prev_pass[table["pair"][i]]],
                            table["iu"][i], table["iv"][i])
        if f:
            for k, v in f.items():
                feats[k][i] = v
    y, ar, pair, iv = (table["y_logvib"], table["ar_logvib"],
                       table["pair"], table["iv"])
    dlt = y - ar
    res["5_controllability"] = {"effort_summary": {
        k: {"median": float(np.nanmedian(v)), "iqr": [float(np.nanpercentile(v, 25)),
                                                      float(np.nanpercentile(v, 75))]}
        for k, v in feats.items()}}
    for stratum, m0 in {"all": np.ones(n, bool), "onstrip": iv == 0}.items():
        block = {}
        for k, v in feats.items():
            m = m0 & np.isfinite(v) & np.isfinite(dlt)
            # raw rank corr of Delta with prev-pass effort
            raw = stats.spearmanr(v[m], dlt[m])
            # partial: y_k ~ effort | y_{k-1}  (controls regression-to-mean)
            pc = partial_corr(y[m], v[m], np.column_stack([ar[m]]),
                              groups=pair[m], n_perm=2000)
            block[k] = {"n": int(m.sum()),
                        "rho_delta_raw": float(raw.statistic),
                        "rho_delta_raw_p": float(raw.pvalue),
                        "partial_r_y_effort_given_prev": pc["r"],
                        "partial_perm_p": pc["perm_p"]}
            print(f"  [{stratum:7s}] {k:12s} n={m.sum():2d} "
                  f"rho(Delta,effort)={raw.statistic:+.3f} (p={raw.pvalue:.3f})  "
                  f"partial r(y,effort|y_prev)={pc['r']:+.3f} (perm_p={pc['perm_p']:.3f})")
        res["5_controllability"][stratum] = block
    # context: mechanical coupling of label to CURRENT pass force
    cur_nf = np.log(np.maximum([effort_features(
        samples[{"pass_00->pass_01": "pass_01", "pass_01->pass_02": "pass_02"}[table["pair"][i]]],
        table["iu"][i], table["iv"][i])["mean_nf"] for i in range(n)], 1e-6))
    res["5_controllability"]["context_rho_y_cur_nf"] = float(
        stats.spearmanr(y, cur_nf).statistic)
    print(f"  context: rho(y_k, log mean_nf in pass k) = "
          f"{res['5_controllability']['context_rho_y_cur_nf']:+.3f}")


def sec6_termination(inv, samples, res):
    print("\n== 6. termination feasibility (first vs last pass label per patch)")
    passes = ["pass_00", "pass_01", "pass_02"]
    lut = {p: {(r["iu"], r["iv"]): r["log_vib_mean"] for r in inv["patch_rows"][p]}
           for p in passes}
    # global drive resid (leaky but uniform; for variant view)
    sls = {p: stable_logs(samples[p]) for p in passes}
    all_keys = {p: set(lut[p].keys()) for p in passes}
    coefG = fit_drive(sls, all_keys)
    res["6_termination"] = {"global_resid_coefs": [round(float(c), 3) for c in coefG]}
    lutR = {p: {k: patch_mean_resid(sls[p], coefG, *k) for k in lut[p]} for p in passes}

    for name, L in [("y_logvib", lut), ("y_resid_global", lutR)]:
        firsts, lasts = [], []
        for key in sorted(set().union(*[set(L[p].keys()) for p in passes])):
            seen = [p for p in passes if key in L[p]]
            if len(seen) >= 2:
                firsts.append(L[seen[0]][key])
                lasts.append(L[seen[-1]][key])
        f, l = np.array(firsts), np.array(lasts)
        # rank AUC: P(last < first) for random first/last draw (unpaired view)
        auc = float(np.mean(l[:, None] < f[None, :]))
        # best single-threshold separation accuracy (unpaired)
        thr_cands = np.unique(np.concatenate([f, l]))
        best_acc, best_thr = 0.0, np.nan
        for thr in thr_cands:
            acc = 0.5 * ((f > thr).mean() + (l <= thr).mean())
            if acc > best_acc:
                best_acc, best_thr = float(acc), float(thr)
        w = stats.wilcoxon(f, l, alternative="greater") if len(f) >= 5 else None
        out = {"n_patches": int(len(f)),
               "first_mean": float(f.mean()), "last_mean": float(l.mean()),
               "first_sd": float(f.std()), "last_sd": float(l.std()),
               "auc_last_below_first": auc,
               "paired_decrease_frac": float((l < f).mean()),
               "best_threshold_acc": best_acc, "best_threshold": best_thr,
               "wilcoxon_p_decrease": float(w.pvalue) if w else None}
        res["6_termination"][name] = out
        print(f"  {name:15s} n={out['n_patches']} first={out['first_mean']:+.3f}"
              f"+-{out['first_sd']:.3f} last={out['last_mean']:+.3f}+-{out['last_sd']:.3f} "
              f"AUC(last<first)={auc:.3f} dec_frac={out['paired_decrease_frac']:.2f} "
              f"thr_acc={best_acc:.2f} wilcoxon_p={out['wilcoxon_p_decrease']}")


def main():
    table, inv, samples = load()
    res = {}
    sec1_stratified(table, res)
    sec2_partial(table, res)
    sec2b_drive_persistence(table, samples, res)
    sec3_label_variants(table, samples, res)
    sec4_spatial(inv, res)
    sec5_controllability(table, samples, res)
    sec6_termination(inv, samples, res)
    OUT.mkdir(exist_ok=True)
    (OUT / "p3_results.json").write_text(json.dumps(res, indent=1, default=float))
    print("\nwrote", OUT / "p3_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
