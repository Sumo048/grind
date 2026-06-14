"""Clean interface to the per-pass AUDIO progress scalar used for termination.

The smoothing signal in this dataset lives in sound: 1-10 kHz contact-band
power falls as the plate smooths (corr -0.68; reports/03b). It is GLOBAL — one
scene microphone, one scalar per pass, NOT per-waypoint. This module is the
single seam through which the planner consumes it, so the actual signal can be
swapped without touching planner.py.

Source priority (`load_progress`):
  1. CANONICAL_SCHEMA — `reports/03c_audio_progress.json`, the documented
     forward-compat schema (see `_load_schema`). Used if present.
  2. CANONICAL_03C — the shared layer's actual published artifact
     `data/processed/03c_results.json` (Part A; reports/03c_audio_and_anomaly).
     The progress scalar is `A.resid_pass_median` — the drive-conditioned
     per-pass 1-10 kHz residual from the pooled 4655-chunk model
     (log bp = 0.47·log feed + 5.66·log nf + c), trend corr -0.64, Spearman
     -0.63, perm p 0.023. Part A verdict is GREEN (audio survives
     drive-conditioning); `usable=True` when trend<=-0.2 and perm p<0.05.
     Per-pass contact-chunk counts (the measurement weight behind each
     residual, for the planner's data-quality gate) are recomputed from the
     cached chunks in `data/processed/03c_audio_cache/` gated against the
     zarr contact stream.
  3. INTERIM — if neither canonical artifact exists, compute the scalar here
     from the raw `/audio/raw` mcaps (reports/03b method) + a per-pass
     drive-conditioning regression. Cached to
     `cache/audio_progress_interim.json`, flagged interim.

Nothing here is a per-patch label — it is a per-pass progress scalar only.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve()
APPROACH = HERE.parent
REPO = APPROACH.parents[1]
sys.path.insert(0, str(REPO / "src"))

ZARR = str(REPO / "data" / "processed" / "surface_dataset.zarr")
CANONICAL_SCHEMA = REPO / "reports" / "03c_audio_progress.json"
CANONICAL_03C = REPO / "data" / "processed" / "03c_results.json"
AUDIO_CACHE_DIR = REPO / "data" / "processed" / "03c_audio_cache"
INTERIM_CACHE = APPROACH / "cache" / "audio_progress_interim.json"
PASSES = tuple(f"pass_{i:02d}" for i in range(12))
CONTACT_GATE_S = 0.05         # audio chunk within this of a contact sample

BAND_HZ = (1000.0, 10000.0)   # reports/03b grinding-audio band
WELCH_NPERSEG = 1024
USABLE_TREND = -0.2           # |trend| gate; canonical also checks perm p<0.05


@dataclasses.dataclass
class AudioProgress:
    values: dict           # pass_id -> progress scalar (lower = smoother)
    name: str
    source: str            # "canonical:<path>" | "interim:computed" | "interim:cache"
    drive_conditioned: bool
    usable: bool           # False -> planner uses pass-count fallback
    trend_corr: float      # corr(pass_index, signal)
    note: str
    raw: dict | None = None      # also the un-conditioned raw band power
    n_chunks: dict | None = None  # per-pass contact audio-chunk count (gate metric)


# ------------------------------------------------------------ chunk counts
def _contact_chunk_counts() -> dict | None:
    """Per-pass count of cached audio chunks that fall within CONTACT_GATE_S of
    a zarr contact sample — the measurement weight behind each pass's residual,
    used as the planner's data-quality gate. Returns None if the cache is
    absent."""
    epf = AUDIO_CACHE_DIR / "epochs.json"
    if not epf.exists():
        return None
    import zarr
    ep = json.loads(epf.read_text())
    root = zarr.open_group(ZARR, mode="r")
    out = {}
    for p in PASSES:
        npz = AUDIO_CACHE_DIR / f"{p}_audio.npz"
        if not npz.exists():
            return None
        g = root[p]
        jt0 = ep[g.attrs["session"]]
        zt = np.asarray(g["t"])
        ct = (np.load(npz)["chunk_ns"] - jt0) / 1e9
        j = np.searchsorted(zt, ct)
        near = np.full(len(ct), 1e9)
        lo = j > 0
        near[lo] = np.minimum(near[lo], np.abs(ct[lo] - zt[j[lo] - 1]))
        hi = j < len(zt)
        near[hi] = np.minimum(near[hi], np.abs(zt[j[hi]] - ct[hi]))
        out[p] = int((near <= CONTACT_GATE_S).sum())
    return out


# ------------------------------------------------------------ canonical load
def _load_schema() -> AudioProgress | None:
    """Forward-compat documented schema file (see module docstring)."""
    if not CANONICAL_SCHEMA.exists():
        return None
    d = json.loads(CANONICAL_SCHEMA.read_text())
    verdict = str(d.get("verdict_part_a", "GREEN")).upper()
    nch = d.get("per_pass_n_contact_chunks")
    n_chunks = {p: int(nch[p]) for p in PASSES} if nch else _contact_chunk_counts()
    raw = None
    if CANONICAL_03C.exists():
        a = json.loads(CANONICAL_03C.read_text())["A"]
        raw = {p: float(a["raw_audio_bp_pass_med"][i]) for i, p in enumerate(PASSES)}
    return AudioProgress(
        values={p: float(d["per_pass"][p]) for p in PASSES},
        name=d.get("signal_name", "audio_progress"),
        source=f"canonical_schema:{CANONICAL_SCHEMA.name}",
        drive_conditioned=bool(d.get("drive_conditioned", True)),
        usable=bool(d.get("usable", verdict != "RED")),
        trend_corr=float(d.get("trend_corr_with_pass", float("nan"))),
        note=(f"03c Part A verdict={verdict}; drive-conditioned 1-10 kHz "
              f"residual (pooled 4655-chunk model), trend "
              f"{d.get('trend_corr_with_pass', float('nan')):+.2f}, perm p "
              f"{d.get('trend_perm_p', float('nan')):.3f}. Global per-pass "
              "scalar; Part B = no per-patch audio label."),
        raw=raw, n_chunks=n_chunks)


def _load_03c() -> AudioProgress | None:
    """The shared layer's actual published artifact (data/processed/
    03c_results.json), Part A drive-conditioned residual."""
    if not CANONICAL_03C.exists():
        return None
    d = json.loads(CANONICAL_03C.read_text())["A"]
    resid = d["resid_pass_median"]
    raw = d["raw_audio_bp_pass_med"]
    trend = float(d["resid_trend_corr"])
    perm_p = float(d["resid_trend_perm_p"])
    usable = (trend <= USABLE_TREND) and (perm_p < 0.05)   # Part A GREEN
    return AudioProgress(
        values={p: float(resid[i]) for i, p in enumerate(PASSES)},
        name="audio_1_10kHz_driveconditioned_resid (03c canonical, pooled "
             "4655-chunk model)",
        source=f"canonical:{CANONICAL_03C.relative_to(REPO)}",
        drive_conditioned=True, usable=usable, trend_corr=trend,
        raw={p: float(raw[i]) for i, p in enumerate(PASSES)},
        n_chunks=_contact_chunk_counts(),
        note=("03c Part A GREEN: drive-conditioned 1-10 kHz residual survives "
              f"feed/force conditioning (trend {trend:+.2f}, Spearman "
              f"{d['resid_spearman']:+.2f}, perm p {perm_p:.3f}; raw "
              f"{d['raw_audio_trend_corr']:+.2f}). Per-pass GLOBAL scalar, "
              "single run."))


def _load_canonical() -> AudioProgress | None:
    return _load_schema() or _load_03c()


# -------------------------------------------------------------- interim compute
def _band_power_per_pass() -> dict:
    """1-10 kHz contact-gated band power + per-pass log feed / log nf, from the
    raw mcaps (reports/03b method). Returns dict keyed by pass_id."""
    from scipy import signal
    import zarr
    from grind.io_mcap import read_audio, iter_topic
    root = zarr.open_group(ZARR, mode="r")
    out = {}
    for i, p in enumerate(PASSES):
        g = root[p]
        ses = g.attrs["session"]
        sdir = REPO / "rosbags" / ses
        jt0 = next(t for _, t, _ in iter_topic(sdir, ["/ur20/joint_states"]))
        zt = np.asarray(g["t"])
        stable = ~np.asarray(g["unstable"])
        au = read_audio(sdir)
        x = au.samples.reshape(au.samples.shape[0], -1, au.n_channels).mean(2)
        ctimes = (au.chunk_log_t - jt0) / 1e9
        j = np.searchsorted(zt, ctimes)
        near = np.full(len(ctimes), 1e9)
        in_lo = j > 0
        near[in_lo] = np.minimum(near[in_lo], np.abs(ctimes[in_lo] - zt[j[in_lo] - 1]))
        in_hi = j < len(zt)
        near[in_hi] = np.minimum(near[in_hi], np.abs(zt[j[in_hi]] - ctimes[in_hi]))
        contact = near <= CONTACT_GATE_S
        bps = []
        for ch in np.where(contact)[0]:
            f, Pxx = signal.welch(x[ch].astype(float), fs=au.sample_rate,
                                  nperseg=WELCH_NPERSEG)
            band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
            bps.append(float(Pxx[band].mean()))
        out[p] = {
            "raw_band_power": float(np.mean(bps)) if bps else float("nan"),
            "n_contact_chunks": int(contact.sum()),
            "feed_mean": float(np.asarray(g["feed"])[stable].mean()),
            "nf_mean": float(np.asarray(g["normal_force"])[stable].mean()),
        }
    return out


def _compute_interim() -> dict:
    from scipy import stats
    per = _band_power_per_pass()
    raw = np.array([per[p]["raw_band_power"] for p in PASSES])
    feed = np.log([per[p]["feed_mean"] for p in PASSES])
    nf = np.log([per[p]["nf_mean"] for p in PASSES])
    pi = np.arange(len(PASSES))
    logbp = np.log(np.maximum(raw, 1e-9))
    A = np.column_stack([feed, nf, np.ones(len(PASSES))])
    coef, *_ = np.linalg.lstsq(A, logbp, rcond=None)
    resid = logbp - A @ coef
    return {
        "per_pass": per,
        "raw_band_power": {p: float(raw[k]) for k, p in enumerate(PASSES)},
        "driveconditioned_resid": {p: float(resid[k]) for k, p in enumerate(PASSES)},
        "drive_coef_logfeed_lognf_c": [float(c) for c in coef],
        "trend_corr_raw": float(stats.pearsonr(pi, raw)[0]),
        "trend_corr_driveconditioned": float(stats.pearsonr(pi, resid)[0]),
    }


def _load_interim() -> AudioProgress:
    if INTERIM_CACHE.exists():
        d = json.loads(INTERIM_CACHE.read_text())
        src = "interim:cache"
    else:
        d = _compute_interim()
        INTERIM_CACHE.parent.mkdir(exist_ok=True)
        INTERIM_CACHE.write_text(json.dumps(d, indent=1))
        src = "interim:computed"
    trend = d["trend_corr_driveconditioned"]
    nchunks = {p: int(d["per_pass"][p]["n_contact_chunks"]) for p in PASSES} \
        if "per_pass" in d else _contact_chunk_counts()
    return AudioProgress(
        values={p: float(d["driveconditioned_resid"][p]) for p in PASSES},
        name="audio_1_10kHz_driveconditioned_resid_logpower (INTERIM)",
        source=src, drive_conditioned=True,
        usable=(trend <= USABLE_TREND),
        trend_corr=trend,
        raw={p: float(d["raw_band_power"][p]) for p in PASSES},
        n_chunks=nchunks,
        note=("INTERIM self-computed from mcaps (reports/03b method) + per-pass "
              "drive-conditioning regression; raw-band-power trend "
              f"{d['trend_corr_raw']:+.2f}, drive-conditioned {trend:+.2f}. "
              "Superseded by data/processed/03c_results.json when present."))


def load_progress() -> AudioProgress:
    return _load_canonical() or _load_interim()


if __name__ == "__main__":
    ap = load_progress()
    print("source:", ap.source, "| usable:", ap.usable,
          "| drive_conditioned:", ap.drive_conditioned)
    print("name:", ap.name)
    print("trend_corr:", round(ap.trend_corr, 3))
    print("note:", ap.note)
    for p in PASSES:
        extra = f"  raw={ap.raw[p]:.2f}" if ap.raw else ""
        nc = f"  n_chunks={ap.n_chunks[p]}" if ap.n_chunks else ""
        print(f"  {p}: progress={ap.values[p]:+.3f}{extra}{nc}")
