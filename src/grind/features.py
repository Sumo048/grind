"""Force-derived roughness features, computed per sample on the uniform grid.

All features are local (sliding window) so they can later be aggregated per
surface patch. Definitions (see reports/02_extraction.md for justification):

  hf_var        variance of the >5 Hz force-magnitude residual in the window.
                Broadband high-frequency force fluctuation.
  vib_power     mean-square of the 20-200 Hz band-passed force magnitude in the
                window. Band-limited vibration power -- the grinding-texture band.
  feed_speed    |linear TCP velocity| (from /ur20/ee_twist), m/s.
  normal_force  mean force load in the window along the window's dominant force
                direction (the pressing/contact load), N.

  roughness     vib_power normalized by feed speed and normal force:
                    R = vib_power / (max(feed, vmin) * max(normal_force, fmin))
                Rationale: vibration power scales with how hard (normal force)
                and how fast (feed) the tool is driven over the texture; dividing
                removes that drive dependence so R reflects the SURFACE, which is
                the quantity that changes across passes.

Samples where feed < min_feed or normal_force < min_force are flagged
(`unstable_norm`) -- their normalized roughness is unreliable.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy import signal


@dataclasses.dataclass
class RoughnessFeatures:
    hf_var: np.ndarray         # (n,)
    vib_power: np.ndarray      # (n,)
    feed_speed: np.ndarray     # (n,) m/s
    normal_force: np.ndarray   # (n,) N
    roughness: np.ndarray      # (n,) normalized
    unstable_norm: np.ndarray  # (n,) bool


def _sliding_var(x: np.ndarray, win: int) -> np.ndarray:
    k = np.ones(win) / win
    m = np.convolve(x, k, mode="same")
    m2 = np.convolve(x * x, k, mode="same")
    return np.maximum(m2 - m * m, 0.0)


def _sliding_mean(x: np.ndarray, win: int) -> np.ndarray:
    return np.convolve(x, np.ones(win) / win, mode="same")


def compute_features(fmag_grid: np.ndarray, F_grid: np.ndarray, feed_grid: np.ndarray,
                     fs: float, fcfg: dict) -> RoughnessFeatures:
    """fmag_grid (n,), F_grid (n,3) force vector, feed_grid (n,) m/s. fcfg = cfg['features']."""
    win = max(1, int(fcfg["patch_window_s"] * fs))

    # high-frequency residual variance
    sos_hp = signal.butter(4, fcfg["hf_highpass_hz"], "hp", fs=fs, output="sos")
    hp = signal.sosfiltfilt(sos_hp, fmag_grid - np.mean(fmag_grid))
    hf_var = _sliding_var(hp, win)

    # band-limited vibration power
    sos_bp = signal.butter(4, [20, 200], "bp", fs=fs, output="sos")
    bp = signal.sosfiltfilt(sos_bp, fmag_grid - np.mean(fmag_grid))
    vib_power = _sliding_mean(bp * bp, win)

    # normal/contact load: window-mean force projected on the window mean force dir
    Fmean = np.stack([_sliding_mean(F_grid[:, i], win) for i in range(3)], axis=1)
    norm = np.linalg.norm(Fmean, axis=1)
    normal_force = norm  # mean force magnitude in the window = steady contact load

    feed = np.maximum(feed_grid, 0.0)
    vmin = fcfg["min_feed_mm_s"] / 1000.0
    fmin = fcfg["min_normal_force_n"]
    roughness = vib_power / (np.maximum(feed, vmin) * np.maximum(normal_force, fmin))
    unstable = (feed < vmin) | (normal_force < fmin)

    return RoughnessFeatures(hf_var, vib_power, feed, normal_force, roughness, unstable)
