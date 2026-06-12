"""Contact-segment detection from the raw F/T stream.

Problem: the grinder spindle vibrates continuously and the F/T reading carries
the tool's gravity load, so neither a plain |F| threshold nor a plain vibration
threshold isolates grinding contact on its own. We combine two gates:

  force-above-gravity : |F| exceeds the session free-space level (a low |F|
                        percentile -- gravity magnitude is ~constant) plus a margin
  vibration-present   : band-limited (20-200 Hz) force RMS exceeds a multiple of
                        the session-median band RMS

A sample is in contact when BOTH hold. Hysteresis + min-duration + gap-merge
turn the boolean mask into clean segments. All parameters come from
configs/extract.yaml and are [INFERRED]; see reports/02_extraction.md.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy import signal


@dataclasses.dataclass
class ContactSegments:
    mask: np.ndarray              # (n,) bool on the uniform grid
    segments: list[tuple[int, int]]   # [start_idx, end_idx) on the uniform grid
    t_grid: np.ndarray            # (n,) seconds from session start
    fmag: np.ndarray              # (n,) |F| on the grid
    band_rms: np.ndarray          # (n,) 20-200 Hz force RMS
    gravity_level_n: float        # estimated free-space |F|


def _uniform_grid(log_t: np.ndarray, fs: float) -> np.ndarray:
    t = (log_t - log_t[0]) / 1e9
    return t, np.arange(t[0], t[-1], 1.0 / fs)


def resample_to_grid(log_t: np.ndarray, x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Linear-interp columns of x onto a uniform fs grid. Returns (t_grid, x_grid)."""
    t, tu = _uniform_grid(log_t, fs)
    if x.ndim == 1:
        return tu, np.interp(tu, t, x)
    return tu, np.stack([np.interp(tu, t, x[:, i]) for i in range(x.shape[1])], axis=1)


def band_rms(sig: np.ndarray, fs: float, band: tuple[float, float], win_s: float = 0.1) -> np.ndarray:
    sos = signal.butter(4, list(band), "bp", fs=fs, output="sos")
    bp = signal.sosfiltfilt(sos, sig - np.mean(sig))
    win = max(1, int(win_s * fs))
    return np.sqrt(np.convolve(bp ** 2, np.ones(win) / win, mode="same"))


def detect_contact(log_t: np.ndarray, wrench: np.ndarray, cfg: dict) -> ContactSegments:
    """log_t (n,) ns, wrench (n,6). cfg = configs/extract.yaml['contact'] + resample rate."""
    fs = cfg["rate_hz"]
    c = cfg["contact"]
    t_grid, F = resample_to_grid(log_t, wrench[:, :3], fs)
    fmag = np.linalg.norm(F, axis=1)

    fg = float(np.percentile(fmag, c["gravity_percentile"]))
    enter_f = fg + c["force_margin_n"]
    release_f = fg + c["force_margin_n"] * c["hysteresis"]

    brms = band_rms(fmag, fs, tuple(c["vib_band_hz"]))
    vib_med = float(np.median(brms))
    enter_v = vib_med * c["vib_factor"]
    release_v = enter_v * c["hysteresis"]

    # hysteresis on the AND of both gates
    n = len(fmag)
    mask = np.zeros(n, dtype=bool)
    on = False
    for i in range(n):
        if not on:
            if fmag[i] > enter_f and brms[i] > enter_v:
                on = True
        else:
            if fmag[i] < release_f or brms[i] < release_v:
                on = False
        mask[i] = on

    segments = _mask_to_segments(mask, fs, c["min_contact_s"], c["min_gap_s"])
    # rebuild mask from cleaned segments
    mask = np.zeros(n, dtype=bool)
    for a, b in segments:
        mask[a:b] = True
    return ContactSegments(mask, segments, t_grid, fmag, brms, fg)


def _mask_to_segments(mask: np.ndarray, fs: float, min_s: float, gap_s: float) -> list[tuple[int, int]]:
    segs = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            segs.append([i, j])
            i = j
        else:
            i += 1
    if not segs:
        return []
    # merge gaps
    merged = [segs[0]]
    for a, b in segs[1:]:
        if (a - merged[-1][1]) / fs < gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    # drop short
    return [(a, b) for a, b in merged if (b - a) / fs >= min_s]
