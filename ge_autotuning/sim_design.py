"""Helpers for 00_simulation_design.py: look at the simulation and compare it with the device.

They work directly on a GeTwoRailSimulation (no confirmation, no elicit) and use
knowledge only the simulation has (e.g. the pinch-off envelope without Coulomb
peaks). On the real device the tuning steps find these operating points.
"""

from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.patches import Rectangle

from . import config as cfg
from .simulation import RAIL_Y_NM, SEM_FILE, SEM_NM_PER_PX, SEM_ORIGIN_PX, GeTwoRailSimulation, gate_shapes

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROLE_COLORS = {"screening": "tab:red", "top": "tab:purple", "barrier": "gold", "plunger": "tab:green"}


# =============================================================================
# setting voltages and measuring in the simulation (physical V)
# =============================================================================
def reset(sim: GeTwoRailSimulation, value: float = 0.0):
    """Rail gates to `value`, screening gates to their configured voltages."""
    for name, g in sim.device_parameter.items():
        g.value(float(cfg.SCREENING_VOLTAGES.get(name, value)))


def set_rail(sim: GeTwoRailSimulation, rail: str, value: float):
    """All gates of one rail (top, barriers, plungers) to `value`."""
    for name in cfg.RAIL_GATES[rail]:
        sim.device_parameter[name].value(float(value))


def current(sim: GeTwoRailSimulation, rail: str) -> float:
    return sim.get_one_single_point(f"I_{rail}")


def scan(sim: GeTwoRailSimulation, x_gate: str, y_gate: Optional[str] = None, x_range: float = 0.3,
         y_range: float = 0.3, x_points: int = 301, y_points: int = 101) -> xr.DataArray:
    """1D / 2D scan around the present voltages, dims (channel, [y_gate], x_gate), both rail currents."""
    return sim.measurement_function(x_gate, x_range, x_points, y_gate, y_range, y_points)


def print_voltages(sim: GeTwoRailSimulation, title: str = "Gate voltages (V):"):
    print(title)
    print("  screening: " + "  ".join(f"{n}={sim.device_parameter[n].value():+.3f}" for n in cfg.SCREENING_GATES))
    for rail, gates in cfg.RAIL_GATES.items():
        print(f"  {rail}-rail:    " + "  ".join(f"{n}={sim.device_parameter[n].value():+.3f}" for n in gates))


@contextmanager
def envelope_only(sim: GeTwoRailSimulation):
    """Temporarily switch off the dots (Coulomb peaks) and the noise."""
    old = sim.with_coulomb, sim.with_noise
    sim.with_coulomb, sim.with_noise = False, False
    try:
        yield
    finally:
        sim.with_coulomb, sim.with_noise = old


def _sweep(sim: GeTwoRailSimulation, rail: str, gates: Sequence[str], values: np.ndarray) -> np.ndarray:
    """Set the given gates to each value and read the rail current; the gates go back afterwards."""
    start = {n: sim.device_parameter[n].value() for n in gates}
    out = []
    try:
        for v in values:
            for n in gates:
                sim.device_parameter[n].value(float(v))
            out.append(current(sim, rail))
    finally:
        for n, v in start.items():
            sim.device_parameter[n].value(v)
    return np.array(out)


# =============================================================================
# operating points (simulation shortcuts)
# =============================================================================
def estimate_pinch_off(sim: GeTwoRailSimulation, rail: str, gate: str, accumulated: float = -0.9,
                       level: float = 0.1, points: int = 601) -> float:
    """Voltage at which `gate` alone reduces the rail current to `level` (relative).
    All other gates of the rail stay at `accumulated`."""
    start = {n: sim.device_parameter[n].value() for n in cfg.RAIL_GATES[rail]}
    try:
        set_rail(sim, rail, accumulated)
        with envelope_only(sim):
            i0 = current(sim, rail)
            for x in np.linspace(accumulated, -cfg.POLARITY * 0.8, points):
                sim.device_parameter[gate].value(float(x))
                if current(sim, rail) < level * i0:
                    return float(x)
    finally:
        for n, v in start.items():
            sim.device_parameter[n].value(v)
    return float("nan")


def estimate_all_pinch_offs(sim: GeTwoRailSimulation, accumulated: float = -0.9) -> Dict[str, float]:
    return {g: estimate_pinch_off(sim, r, g, accumulated) for r in cfg.RAILS for g in cfg.RAIL_GATES[r]}


def form_dot(sim: GeTwoRailSimulation, plunger: str, pinch_offs: Dict[str, float], accumulated: float = -0.9,
             barrier_margin: float = 0.03) -> Tuple[str, str]:
    """Single dot under `plunger`: rail accumulated, its two barriers `barrier_margin`
    on the conducting side of their pinch-off."""
    set_rail(sim, cfg.rail_of(plunger), accumulated)
    barriers = cfg.neighbours(plunger)
    for b in barriers:
        sim.device_parameter[b].value(pinch_offs[b] + cfg.POLARITY * barrier_margin)
    return barriers


def form_double_dot(sim: GeTwoRailSimulation, rail: str, pinch_offs: Dict[str, float], accumulated: float = -0.9,
                    barrier_margin: float = 0.03):
    """Double dot in `rail`: all three barriers just above their pinch-off."""
    set_rail(sim, rail, accumulated)
    for b in cfg.RAILS[rail]["barriers"]:
        sim.device_parameter[b].value(pinch_offs[b] + cfg.POLARITY * barrier_margin)


def put_on_flank(sim: GeTwoRailSimulation, plunger: str, window: float = 0.06, points: int = 301) -> float:
    """Move `plunger` to the steepest point of its Coulomb peak flank nearby (noise off)."""
    rail = cfg.rail_of(plunger)
    v0 = sim.device_parameter[plunger].value()
    v = np.linspace(v0 - window / 2, v0 + window / 2, points)
    old = sim.with_noise
    sim.with_noise = False
    try:
        trace = _sweep(sim, rail, [plunger], v)
    finally:
        sim.with_noise = old
    best = float(v[np.argmax(np.abs(np.gradient(trace)))])
    sim.device_parameter[plunger].value(best)
    return best


# =============================================================================
# plots
# =============================================================================
def plot_layout(ax: Optional[plt.Axes] = None, sem: bool = True, zoom: bool = True):
    """Gate footprints used by the simulation, drawn on top of the SEM image.

    Coloured outlines = gate shapes (by role), triangles = dot positions under the
    plungers, x = barrier sites, dashed lines = channel centre lines.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 7))
    if sem and (PROJECT_DIR / SEM_FILE).exists():
        img = plt.imread(PROJECT_DIR / SEM_FILE)
        h, w = img.shape[:2]
        x0, y0 = SEM_ORIGIN_PX
        k = SEM_NM_PER_PX
        ax.imshow(img, extent=(-x0 * k, (w - x0) * k, -(h - y0) * k, y0 * k), alpha=0.8)

    lim = 400 if zoom else 900
    for name, rects in gate_shapes().items():
        color = ROLE_COLORS[cfg.role_of(name)]
        for (rx0, rx1, ry0, ry1) in rects:
            rx0, rx1 = max(rx0, -lim), min(rx1, lim)
            ry0, ry1 = max(ry0, -lim), min(ry1, lim)
            ax.add_patch(Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, fill=False, ec=color, lw=1.5))
        rx0, rx1, ry0, ry1 = rects[0]  # label at a visible spot of the first footprint
        lx = np.clip((max(rx0, -lim) + min(rx1, lim)) / 2, -lim + 30, lim - 30)
        ly = np.clip((max(ry0, -lim) + min(ry1, lim)) / 2, -lim + 15, lim - 15)
        if name.endswith("T"):
            lx = -lim + 60
        ax.annotate(name, (lx, ly), ha="center", va="center", fontsize=8, color="white",
                    bbox=dict(boxstyle="round,pad=0.15", fc=color, ec="none", alpha=0.8))

    shapes = gate_shapes()
    for rail, y in RAIL_Y_NM.items():
        ax.axhline(y, color="white", ls="--", lw=0.8)
        for g in cfg.RAIL_GATES[rail][1:]:
            x0_, x1_, _, _ = shapes[g][0]
            marker = "^" if g in cfg.RAILS[rail]["plungers"] else "x"
            ax.scatter((x0_ + x1_) / 2, y, marker=marker, s=80 if marker == "^" else 40,
                       color="red" if marker == "^" else "white", ec="white" if marker == "^" else None, zorder=5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    ax.set_title("Simulation geometry on SEM image  (red triangle = dot under plunger)")
    return ax


def plot_cross_talk(sim: GeTwoRailSimulation):
    """Lever arms alpha[site, gate] used by the simulation."""
    labels = [f"{s['rail']}: {s['gate']}" + (" (L)" if s["index_in_rail"] == 0 else " (R)" if s["role"] == "top" else "")
              for s in sim.sites]
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(sim.alpha, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(sim.gate_names)), sim.gate_names, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("gate")
    ax.set_ylabel("position in the channel")
    for (i, j), v in np.ndenumerate(sim.alpha):
        if v >= 0.01:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v < 0.6 else "black")
    fig.colorbar(im, ax=ax, label="lever arm alpha")
    ax.set_title("Gate cross talk (rows: where in the channel, columns: which gate)")
    fig.tight_layout()
    return fig


def plot_rail_sweeps(sim: GeTwoRailSimulation, rail: str, accumulated: float = -0.9, points: int = 400):
    """Left: all gates of the rail swept together (turn-on), dashed = envelope.
    Right: every gate alone from the accumulated rail towards depletion (envelopes)."""
    p = cfg.POLARITY
    acc = accumulated if p == -1 else -accumulated
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))

    v = np.linspace(0, acc * 1.3, points)
    axs[0].plot(v, _sweep(sim, rail, cfg.RAIL_GATES[rail], v) * 1e12, lw=0.8)
    with envelope_only(sim):
        axs[0].plot(v, _sweep(sim, rail, cfg.RAIL_GATES[rail], v) * 1e12, "k--", label="envelope")
    axs[0].set_title(f"{rail}-rail turn-on (all gates)")
    axs[0].legend(fontsize=8)

    start = {n: sim.device_parameter[n].value() for n in cfg.RAIL_GATES[rail]}
    try:
        set_rail(sim, rail, acc)
        v = np.linspace(acc, -p * 0.6, points)
        with envelope_only(sim):
            for n in cfg.RAIL_GATES[rail]:
                axs[1].plot(v, _sweep(sim, rail, [n], v) * 1e12, label=n)
    finally:
        for n, val in start.items():
            sim.device_parameter[n].value(val)
    axs[1].set_title(f"{rail}-rail pinch-off per gate (others at {acc:+.2f} V)")
    axs[1].legend(fontsize=8)
    for ax in axs:
        ax.set_xlabel("V (physical)")
        ax.set_ylabel(f"I_{rail} (pA)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_scan(da: xr.DataArray, channel: str, ax: Optional[plt.Axes] = None, title: str = "",
              derivative: bool = False):
    """One channel of a 1D / 2D scan. derivative=True: gradient along x (charge transitions)."""
    da = da.sel(channel=channel)
    if ax is None:
        _, ax = plt.subplots()
    if derivative:
        da = da.differentiate(da.dims[-1])
    if da.ndim == 1:
        da.plot(ax=ax)
    elif derivative:
        da.plot(ax=ax, cmap="RdBu_r", robust=True)
    else:
        da.plot(ax=ax, cmap="viridis", center=False)
    ax.set_title(title or channel)
    return ax
