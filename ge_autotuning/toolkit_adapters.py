"""How the tuning_toolkit is plugged into our session.

Polarity
--------
The toolkit procedures are written for electrons: accumulate = sweep towards
positive voltages (e.g. ``ScaledAccumulationTuner`` can only sweep upwards).
For holes the toolkit therefore works on mirrored "tuning gates" u = -V. They
forward every value to the physical gate (V = -u) and keep the names, so the
toolkit runs unchanged while the real gates get the real, negative voltages.
For electrons tuning gates and physical gates are the same objects.

Confirmation
------------
Toolkit operations only ever move gates through our physical gates, which ask
the GateGuard. To ask ONCE per operation instead of once per point:
  guard_accumulation / guard_pinch_off   one question per toolkit sweep
  watch_tuner                            one question per tuner move (all gates together)

The toolkit deep-copies its operations when it saves them. Therefore the
session is only referenced through closures here, never stored as an attribute.
"""

from typing import TYPE_CHECKING, Callable, Dict

import numpy as np
import xarray as xr

import tuning_toolkit.framework as ttf

from . import config as cfg

if TYPE_CHECKING:
    from .session import Session

Gates = Dict[str, ttf.hardware.DeviceParameter]


# =============================================================================
# tuning coordinates
# =============================================================================
def to_physical(u):
    """Tuning coordinate(s) -> physical voltage(s). The same formula converts back."""
    return cfg.POLARITY * np.asarray(u) if np.ndim(u) else cfg.POLARITY * float(u)


def tuning_gate(g: ttf.hardware.DeviceParameter) -> ttf.hardware.DeviceParameter:
    """The gate as the toolkit sees it: u = POLARITY * V."""
    if cfg.POLARITY == +1:
        return g
    lo, hi = g.bounds
    return ttf.hardware.DeviceParameter(
        name=g.name, unit="V",
        setter=lambda u, _g=g: (_g.value(-u), None)[1],  # returns None: the toolkit stores u (not V)
        getter=lambda _g=g: -_g.value(),
        bounds=(-hi, -lo), use_cached=False,             # always read through, the physical gate caches
    )


def action_range(gates: Gates) -> ttf.skeleton.ValueConditioner:
    """Range in which toolkit tuners may move the gates (their bounds, tuning coordinates)."""
    return ttf.skeleton.ValueConditioner(
        name="gate bounds",
        vmin={n: g.bounds[0] for n, g in gates.items()},
        vmax={n: g.bounds[1] for n, g in gates.items()},
        device_parameter=gates,
    )


# =============================================================================
# scans for the toolkit pipelines (corner finder, sensor tuning, lever arms)
# =============================================================================
class ScanSystem(ttf.hardware.System):
    """Toolkit System whose 1D / 2D scans are done with Session.scan().

    Scans come back in tuning coordinates with ascending axes, so for holes the
    toolkit's "lower-left corner" is the most depleted one, as it expects.
    """

    def __init__(self, gates: Gates, action_range_: ttf.skeleton.ValueConditioner, scan: Callable):
        ttf.hardware.System.__init__(self)
        self.device_parameter = gates
        self.action_range = action_range_
        self._scan = scan          # a plain function (closure), see the module docstring
        self._instances = {}

    def get_ttf_measurement(self, x_gate: str, y_gate: str = None, channels=None, additional_identifier: str = "",
                            auto_save: bool = False, **kwargs) -> ttf.skeleton.Measurement:
        tag = additional_identifier or kwargs.get("additional_keyword", "")  # the toolkit uses both spellings
        key = f"{x_gate}|{y_gate}|{tag}|{channels}"
        if key in self._instances:
            return self._instances[key]
        scanned = [x_gate] + ([y_gate] if y_gate else [])
        rail = channels[0].removeprefix("I_") if channels else None  # e.g. the sensor rail for charge sensing
        scan = self._scan

        def measurement_function(x_range=0.3, x_points=61, y_range=0.3, y_points=61, **kw):
            da = scan(x_gate, y_gate, x_range=x_range, y_range=y_range, x_points=x_points,
                      y_points=y_points, rail=rail, title=tag)
            for g in scanned:  # physical -> tuning coordinates, axes ascending
                da = da.assign_coords({g: cfg.POLARITY * da.coords[g].values}).sortby(g)
            return da

        params = {"x_range": 0.3, "x_points": 61}
        if y_gate:
            params.update({"y_range": 0.3, "y_points": 61})
        m = ttf.skeleton.MeasureFunction(
            name=f"{' vs '.join(scanned)} {tag}".strip(),
            parameter=params, device_parameter=self.device_parameter, save_path=ttf.DATA_PATH,
            cachelogic=ttf.skeleton.CACHELOGICS["only_same_parameter"], auto_save=auto_save,
            measurement_function=measurement_function,
        )
        m.x_gate = self.device_parameter[x_gate]
        m.y_gate = self.device_parameter[y_gate] if y_gate else None
        self._instances[key] = m
        self.measurements[m.name] = m
        return m


# =============================================================================
# one confirmation per toolkit operation
# =============================================================================
def guard_accumulation(session: "Session", meas):
    """Accumulation sweep (ScanndSPAAccumulationMeasurement) asks once, with the range of every gate."""
    original = meas.measurement_function
    guard = session.guard

    def measurement_function(**p):
        ranges = {}
        for g in meas.gates:
            f = p["gate_scaling"][g.name] if isinstance(p["gate_scaling"], dict) else p["gate_scaling"]
            o = p["gate_offsets"][g.name] if isinstance(p["gate_offsets"], dict) else p["gate_offsets"]
            ranges[g.name] = (to_physical(p["lower_bound"] * f + o), to_physical(p["upper_bound"] * f + o))
        with guard.plan(f"{meas.name}: sweep, stops early at I = {p['max_current']:.0e} A", ranges):
            return original(**p)

    meas.measurement_function = measurement_function
    return meas


def guard_pinch_off(session: "Session", meas):
    """Pinch-off sweep (ScanndSPAPinchOffMeasurement) asks once before it runs."""
    original = meas.measurement_function
    guard, voltage = session.guard, session.voltage

    def measurement_function(**p):
        ranges = {}
        for i, n in enumerate(p["gate_names"]):
            lo = p["lower_bound"][i] if np.ndim(p["lower_bound"]) else p["lower_bound"]
            hi = p["upper_bound"][i] if np.ndim(p["upper_bound"]) else p["upper_bound"]
            start = voltage(n) if np.isnan(lo) else to_physical(lo)
            ranges[n] = (start, to_physical(hi))
        with guard.plan(f"{meas.name}: sweep until the current is gone (at most to the bound)", ranges):
            return original(**p)

    meas.measurement_function = measurement_function
    return meas


def watch_tuner(session: "Session", tuner: ttf.skeleton.Tuner) -> ttf.skeleton.Tuner:
    """Every gate move of a toolkit tuner asks once (all gates of the move together)."""
    changer = tuner.device_parameter_changer
    original = changer.set_values
    guard, voltage, physical = session.guard, session.voltage, session.physical

    def set_values(key_and_values, step=None):
        if isinstance(key_and_values, dict):
            targets = {k: float(v) for k, v in key_and_values.items()}
        else:  # xr.DataArray with a "channel" dimension
            targets = {str(c): float(key_and_values.loc[{"channel": c}].values.ravel()[0])
                       for c in key_and_values.coords["channel"].values}
        # physical gates are asked here together; virtual gates ask in their own setter
        moves = {g: (to_physical(u), to_physical(u)) for g, u in targets.items()
                 if g in physical and np.isfinite(u) and abs(to_physical(u) - voltage(g)) > guard.TOL}
        if not moves:
            return original(key_and_values, step=step)
        with guard.plan(f"{tuner.name}: move gates", moves):
            return original(key_and_values, step=step)

    changer.set_values = set_values
    return tuner
