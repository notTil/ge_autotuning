"""Result figures of the tuning steps (physical voltages)."""

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from . import config as cfg
from .analysis import scan_shift_slope
from .session import Session
from .toolkit_adapters import to_physical
from .ui import show_plots


def pinch_offs(s: Session, results: Dict[str, object]):
    """Step C: pinch-off sweep of every rail gate, dashed = extracted pinch-off voltage."""
    fig, axs = plt.subplots(len(cfg.RAILS), 6, figsize=(18, 3.2 * len(cfg.RAILS)), squeeze=False)
    for i, rail in enumerate(cfg.RAILS):
        for j, name in enumerate(cfg.RAIL_GATES[rail]):
            ax = axs[i, j]
            if name in results:
                raw = results[name].ancestry[-2].data["raw_data"]  # toolkit sweep, x in tuning coordinates
                x = to_physical(raw[raw.dims[-1]].values)
                ax.plot(x, np.asarray(raw.values).reshape(-1, len(x))[0] * 1e12)
            v = s.progress.get("pinch_off", {}).get(name)
            if v is None:  # e.g. the top gates (no pinch-off measured)
                ax.set_title(f"{name}: not measured")
                ax.set_axis_off()
                continue
            ax.axvline(v, color="C3", ls="--")
            ax.set_title(f"{name}: {v:+.3f} V")
            ax.set_xlabel(f"{name} (V)")
            ax.set_ylabel(f"I_{rail} (pA)")
            ax.grid(alpha=0.3)
    fig.tight_layout()
    show_plots()


def single_dots(dots: Dict[str, dict]):
    """Step D: top = barrier-barrier scan with the corner finder result, bottom = plunger sweep with peaks."""
    fig, axs = plt.subplots(2, len(dots), figsize=(4.2 * len(dots), 7.5), squeeze=False)
    for k, (plunger, d) in enumerate(dots.items()):
        bl, br = d["barriers"]
        ax = axs[0, k]
        d["_barrier_scan"].sel(channel=f"I_{d['rail']}").plot(ax=ax, cmap="viridis", center=False, add_colorbar=False)
        ax.plot(d["operating_point"][bl], d["operating_point"][br], "r*", ms=14, label="corner finder")
        ax.set_title(f"{plunger}: {bl} vs {br}")
        ax.legend(fontsize=8, loc="upper right")

        ax = axs[1, k]
        trace, m = d["_sweep"], d["metrics"]
        ax.plot(trace[plunger], trace * 1e12, lw=0.8)
        for pv in m["peak_voltages"]:
            ax.axvline(pv, color="C3", alpha=0.3)
        ax.set_title(f"{plunger}: {m['n_peaks']} peaks, {m['spacing_mV']:.0f} mV, "
                     f"{'dot' if m['dot_formed'] else 'no dot'}", fontsize=10)
        ax.set_xlabel(f"{plunger} (V)")
        ax.set_ylabel(f"I_{d['rail']} (pA)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    show_plots()


def sensor_check(s: Session, trace: xr.DataArray):
    """Step G: sensor plunger sweep with the operating point."""
    sp, rail = s.progress["sensor"]["plunger"], s.progress["sensor"]["rail"]
    slope = s.progress["sensor"]["slope_A_per_V"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(trace[sp], trace * 1e12)
    ax.axvline(s.voltage(sp), color="C3", ls="--", label="operating point")
    ax.set_xlabel(f"{sp} (V)")
    ax.set_ylabel(f"I_{rail} (pA)")
    ax.set_title(f"sensor {sp}: {slope * 1e9:+.1f} pA/mV at the operating point")
    ax.legend()
    ax.grid(alpha=0.3)
    show_plots()


def virtual_gate_check(s: Session, checks: Dict[str, Tuple[xr.DataArray, xr.DataArray]]):
    """Step H: top = physical gates, bottom = virtual gates (sensor lines should be vertical)."""
    sp, rail = s.progress["sensor"]["plunger"], s.progress["sensor"]["rail"]
    fig, axs = plt.subplots(2, len(checks), figsize=(4.5 * len(checks), 7), squeeze=False)
    for k, (g, (phys, virt)) in enumerate(checks.items()):
        for row, (da, x_gate, y_gate) in enumerate(((phys, sp, g), (virt, "v" + sp, "v" + g))):
            da.sel(channel=f"I_{rail}").plot(ax=axs[row, k], cmap="viridis", add_colorbar=False)
            axs[row, k].set_title(f"{x_gate} vs {y_gate}: dx/dy = {scan_shift_slope(da, y_gate, x_gate):+.4f}",
                                  fontsize=10)
    fig.tight_layout()
    show_plots()
