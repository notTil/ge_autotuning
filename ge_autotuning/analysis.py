"""Simple, transparent analysis functions (numpy in, numbers out)."""

from typing import Any, Dict

import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import config as cfg


def analyse_coulomb_trace(v, current, smoothing_v: float = 0.001, background_v: float = 0.03) -> Dict[str, Any]:
    """Coulomb peaks in a plunger sweep: number, spacing, regularity, height, steepest flank.

    The slowly varying background (opening of the barriers by cross talk) is
    removed before peak finding: Gaussian high-pass with width background_v (V).

    Returns a dict with
      n_peaks, peak_voltages (V), spacing_mV (mean addition voltage),
      spacing_cv (std / mean of the spacing, 0 = perfectly regular),
      height_pA (median prominence), max_slope_pA_per_mV (steepest flank),
      noise_pA, snr, dot_formed (>= MIN_PEAKS peaks and spacing_cv <= MAX_SPACING_CV)
    """
    order = np.argsort(v)
    v, current = np.asarray(v)[order], np.asarray(current)[order]
    dv = float(np.mean(np.diff(v)))
    d = np.diff(current)
    noise = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)  # robust white noise estimate
    smooth = gaussian_filter1d(current, max(smoothing_v / dv, 0.5))
    detrended = smooth - gaussian_filter1d(current, background_v / dv, mode="nearest")
    span = float(np.max(detrended) - np.min(detrended))
    peaks, props = find_peaks(detrended, prominence=max(5 * noise, 0.1 * span, 1e-15))
    spacing = np.diff(v[peaks])
    slope = np.abs(np.gradient(smooth, v))
    n = len(peaks)
    spacing_mean = float(np.mean(spacing)) if n > 1 else np.nan
    spacing_cv = float(np.std(spacing) / spacing_mean) if n > 2 else np.nan
    height = float(np.median(props["prominences"])) if n else 0.0
    return {
        "n_peaks": n,
        "peak_voltages": v[peaks].tolist(),
        "spacing_mV": spacing_mean * 1e3,
        "spacing_cv": spacing_cv,
        "height_pA": height * 1e12,
        "max_slope_pA_per_mV": float(np.max(slope)) * 1e9,
        "noise_pA": float(noise) * 1e12,
        "snr": float(height / noise) if noise > 0 else np.inf,
        "dot_formed": bool(n >= cfg.MIN_PEAKS and spacing_cv <= cfg.MAX_SPACING_CV),
    }


def sensor_score(m: Dict[str, Any]) -> float:
    """Sensor quality: steepest flank (pA/mV), penalised by irregular peaks. 0 if no dot."""
    return m["max_slope_pA_per_mV"] * (1.0 - min(m["spacing_cv"], 1.0)) if m["dot_formed"] else 0.0


def shift_slope(xs: np.ndarray, ys: np.ndarray, traces: np.ndarray) -> float:
    """How far a pattern moves along x per volt on y (dx/dy), from a stack of 1D traces.

    Shift between neighbouring rows by cross-correlation of the derivatives
    (sub-pixel), median over all row pairs -> robust against single charge jumps.
    """
    dx = float(np.mean(np.diff(xs)))
    slopes = []
    for k in range(len(ys) - 1):
        a = np.gradient(gaussian_filter1d(traces[k], 1.0))
        b = np.gradient(gaussian_filter1d(traces[k + 1], 1.0))
        a, b = a - a.mean(), b - b.mean()
        c = np.correlate(b, a, mode="full")
        lags = np.arange(-len(a) + 1, len(a))
        keep = np.abs(lags) <= len(a) // 4
        c, lags = c[keep], lags[keep]
        i = int(np.argmax(c))
        frac = 0.0
        if 0 < i < len(c) - 1:  # parabola through the maximum
            den = c[i - 1] - 2 * c[i] + c[i + 1]
            frac = 0.5 * (c[i - 1] - c[i + 1]) / den if den != 0 else 0.0
        slopes.append((lags[i] + frac) * dx / (ys[k + 1] - ys[k]))
    return float(np.median(slopes))


def scan_shift_slope(da: xr.DataArray, y_gate: str, x_gate: str) -> float:
    """shift_slope() of a 2D scan (dims channel, y_gate, x_gate)."""
    d = da.isel(channel=0).transpose(y_gate, x_gate)
    return shift_slope(d[x_gate].values, d[y_gate].values, d.values)
