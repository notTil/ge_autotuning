"""Noise of the QDAC gate currents: all gate lines recorded simultaneously, then spectra.

measure_gate_noise(setup, writer) records the current of every gate line at the same time
(QDAC-II, one internal trigger, config.GATE_NOISE_SAMPLES x config.GATE_NOISE_APERTURE), and
  - prints per line: mean, standard deviation, white noise level (median of the spectrum
    between GATE_NOISE_BAND) and the 50 Hz line
  - lists pairs of lines whose fluctuations are strongly correlated (|r| > GATE_NOISE_CORRELATION):
    the two pads of one electrode, but also lines that are connected (short) or couple
  - saves one dataset (time traces, spectra, correlation matrix) for Qimchi and shows a plot.
Reads only: no gate voltage, no relay, no bias is changed. Meant for all gates at 0 V.
"""

from typing import Optional

import numpy as np
import xarray as xr
from scipy import signal

from . import config as cfg


def spectrum(x: np.ndarray, dt: float):
    """One-sided amplitude spectral density (A/sqrt(Hz)) of a current trace, Welch method."""
    nperseg = min(len(x), 1024)
    f, psd = signal.welch(x - np.mean(x), fs=1.0 / dt, nperseg=nperseg, detrend="linear")
    return f, np.sqrt(psd)


def measure_gate_noise(setup, writer=None, n_samples: Optional[int] = None,
                       aperture_s: Optional[float] = None, show: bool = True) -> xr.Dataset:
    """Record all gate lines of `setup` (hardware_dc.DCSetup) at once and analyse the noise."""
    n_samples = n_samples or cfg.GATE_NOISE_SAMPLES
    aperture_s = aperture_s or cfg.GATE_NOISE_APERTURE
    w = setup.wiring
    gate_of = {n: g for g, names in w.members.items() for n in names}
    names = sorted(gate_of, key=lambda n: w.pins[n])
    print(f"Recording {len(names)} gate lines at once: {n_samples} samples x {aperture_s * 1e3:g} ms "
          f"= {n_samples * aperture_s:.1f} s ...")
    traces, info = setup.record_line_currents([w.pins[n] for n in names], n_samples, aperture_s)
    if not info["simultaneous"]:
        print("NOTE: the shared trigger did not start the channels; they were started one after the "
              "other (a few ms apart). Spectra are fine, correlations only roughly.")
    if info.get("corrupt_replies"):
        print(f"NOTE: {info['corrupt_replies']} damaged serial replies, recorded again "
              f"({info['attempts']} attempts).")
    if info.get("errors") and not str(info["errors"]).startswith("0"):
        print(f"QDAC error queue: {info['errors']}")
    expected = n_samples * aperture_s
    if info["wall_time_s"] > 1.5 * expected + 1.0:
        print(f"NOTE: the recording took {info['wall_time_s']:.1f} s instead of ~{expected:.1f} s: "
              f"the sample interval may be longer than the aperture (frequency axis then too high).")

    x = np.array([traces[w.pins[n]] for n in names])          # (line, sample)
    dt = aperture_s
    t = np.arange(n_samples) * dt
    f, _ = spectrum(x[0], dt)
    asd = np.array([spectrum(row, dt)[1] for row in x])
    band = (f >= cfg.GATE_NOISE_BAND[0]) & (f <= cfg.GATE_NOISE_BAND[1])
    white = np.median(asd[:, band], axis=1) if band.any() else np.full(len(names), np.nan)
    corr = np.corrcoef(x - x.mean(axis=1, keepdims=True)) if n_samples > 2 else np.eye(len(names))

    def at(freq):
        k = int(np.argmin(abs(f - freq)))
        return asd[:, k] if f[0] <= freq <= f[-1] else np.full(len(names), np.nan)

    f_line = 50.0
    print(f"\n{'pin':>3} {'name':5s} {'gate':4s} {'mean (nA)':>10} {'std (pA)':>9} "
          f"{'white (pA/rtHz)':>16} {'50 Hz (pA/rtHz)':>16}")
    a50 = at(f_line)
    for k, n in enumerate(names):
        print(f"{w.pins[n]:3d} {n:5s} {gate_of[n]:4s} {x[k].mean() * 1e9:+10.3f} {x[k].std() * 1e12:9.1f} "
              f"{white[k] * 1e12:16.2f} {a50[k] * 1e12:16.2f}"
              + ("   <- 50 Hz line" if a50[k] > 5 * white[k] else ""))
    print(f"(white = median between {cfg.GATE_NOISE_BAND[0]:g} and {cfg.GATE_NOISE_BAND[1]:g} Hz; "
          f"frequencies up to {f[-1]:.0f} Hz)")

    pairs = [(names[a], names[b], corr[a, b]) for a in range(len(names)) for b in range(a + 1, len(names))
             if abs(corr[a, b]) > cfg.GATE_NOISE_CORRELATION]
    print(f"\nStrongly correlated lines (|r| > {cfg.GATE_NOISE_CORRELATION}):")
    if not pairs:
        print("  none")
    for a, b, r in sorted(pairs, key=lambda p: -abs(p[2])):
        same = gate_of[a] == gate_of[b]
        hint = "pads of one electrode" if same else (
            "opposite: current flows from one line into the other (short / leak between them?)" if r < 0
            else "same sign: common source (pickup, ground)")
        print(f"  {a:4s} (pin {w.pins[a]:2d}) - {b:4s} (pin {w.pins[b]:2d}): r = {r:+.2f}   {hint}")

    ds = xr.Dataset(
        {"current": (("line", "time"), x, {"label": "QDAC current", "unit": "A"}),
         "asd": (("line", "frequency"), asd, {"label": "Current noise (amplitude spectral density)", "unit": "A/sqrt(Hz)"}),
         "white_noise": ("line", white, {"label": f"Median ASD {cfg.GATE_NOISE_BAND[0]:g}-{cfg.GATE_NOISE_BAND[1]:g} Hz", "unit": "A/sqrt(Hz)"}),
         "correlation": (("line", "line_2"), corr, {"label": "Correlation of the fluctuations", "unit": ""})},
        coords={"line": ("line", names, {"label": "Bond-map name", "unit": ""}),
                "line_2": ("line_2", names, {"label": "Bond-map name", "unit": ""}),
                "pin": ("line", [w.pins[n] for n in names], {"label": "Pin = QSwitch line = QDAC channel", "unit": ""}),
                "gate": ("line", [gate_of[n] for n in names], {"label": "Logical gate", "unit": ""}),
                "time": ("time", t, {"label": "Time", "unit": "s"}),
                "frequency": ("frequency", f, {"label": "Frequency", "unit": "Hz"})},
        attrs={"aperture_s": aperture_s, "n_samples": n_samples, "simultaneous": int(info["simultaneous"]),
               "wall_time_s": info["wall_time_s"]})
    if writer is not None:
        path = writer.save_dataset("Gate current noise at 0 V", ds)
        print(f"Saved: {path}")
    if show:
        plot_noise(ds)
    return ds


def plot_noise(ds: xr.Dataset):
    import matplotlib.pyplot as plt

    names = list(ds["line"].values)
    fig, (ax_t, ax_f, ax_c) = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    cmap = plt.get_cmap("tab20")
    x = ds["current"].values
    t, f = ds["time"].values, ds["frequency"].values
    for k, n in enumerate(names):
        c = cmap(k % 20)
        ax_t.plot(t, (x[k] - x[k].mean()) * 1e12, lw=0.6, color=c, label=n)
        ax_f.loglog(f[1:], ds["asd"].values[k, 1:], lw=0.8, color=c, label=n)
    ax_t.set(xlabel="time (s)", ylabel="I - mean (pA)", title="Gate currents (simultaneous)")
    ax_f.set(xlabel="frequency (Hz)", ylabel="current noise (A/$\\sqrt{Hz}$)", title="Spectra")
    ax_f.grid(True, which="both", alpha=0.3)
    ax_f.legend(fontsize=6, ncol=2)
    im = ax_c.imshow(ds["correlation"].values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax_c.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax_c.set_yticks(range(len(names)), names, fontsize=7)
    ax_c.set_title("Correlation of the fluctuations")
    fig.colorbar(im, ax=ax_c, shrink=0.8)
    fig.tight_layout()
    plt.show()
    return fig
