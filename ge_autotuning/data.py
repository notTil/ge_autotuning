"""Measurement data for Qimchi (https://qimchi.squad-lab.org/), the data viewer used with qanary.

Every scan and every live trace of the session is saved as one Zarr dataset (xarray) in the
layout Qimchi and qanary use: swept gates as coordinates, measured currents as data variables,
"label" / "unit" on each, and the dataset attributes Measurement ID, Timestamp, Experiment Name,
Sample Name, Device Type, Wafer ID, Cryostat, Parameters Snapshot and Extra Metadata (JSON).

    config.DATA_DIR/<sample>/<YYYY-MM-DD>/<HH-MM-SS>_<title>.zarr
    simulated instruments: <project>/data_sim/<sim-preset>/<YYYY-MM-DD>/...

Open the folder in Qimchi's Explorer. With the package qimchi-connect (Python >= 3.13) a running
measurement also appears in Qimchi's Live panel (Qimchi on the same PC, same Windows user).
Saving never stops a measurement: if it fails, a warning is printed and the tuning goes on.
"""

import contextlib
import json
import re
import threading
import time
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import xarray as xr

from . import PROJECT_DIR
from . import config as cfg

SAVE_EVERY = 2.0   # s, while a measurement runs its file is rewritten at most this often (and at its end)


def safe_name(text: str) -> str:
    """Usable as a Windows file name."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text).strip(" .")
    return cleaned[:80] or "measurement"


def _voltage_attrs(gate: str) -> dict:
    virtual = gate.startswith("v") and gate[1:] in cfg.GATE_NAMES
    return {"label": f"{gate} voltage" + (" (virtual)" if virtual else ""), "unit": "V"}


def _current_attrs(rail: str) -> dict:
    return {"label": f"{rail}-rail current", "unit": "A"}


def _gate_current_attrs(gate: str) -> dict:
    return {"label": f"{gate} gate current", "unit": "A",
            "description": "QDAC current of the gate's lines (pads summed) minus its offset at 0 V (step A), "
                           "read right after the rail current of the same point"}


def gate_var(gate: str) -> str:
    """Name of the data variable with the current of `gate` (logged at every point)."""
    return f"I_gate_{gate}"


# =============================================================================
# one measurement while it runs
# =============================================================================
class Recording:
    """A dataset that is being measured. The writer sets `path` and `attrs` when it starts."""

    def __init__(self):
        self.lock = threading.Lock()     # qimchi-connect reads snapshots from another thread
        self.path: Optional[Path] = None
        self.attrs: dict = {}
        self._saved_at = 0.0
        self._failed = False

    def build(self) -> xr.Dataset:       # called with the lock held
        raise NotImplementedError

    def snapshot(self) -> xr.Dataset:
        with self.lock:
            return self.build().copy(deep=True)

    def save(self, force: bool = False):
        if self.path is None or self._failed:
            return
        if not force and time.monotonic() - self._saved_at < SAVE_EVERY:
            return
        self._saved_at = time.monotonic()
        try:
            with warnings.catch_warnings():   # zarr 3: "Consolidated metadata is not part of the v3 spec"
                warnings.filterwarnings("ignore", message="Consolidated metadata")
                self.snapshot().to_zarr(self.path, mode="w")
        except Exception as e:           # never stop a measurement because of the data file
            self._failed = True
            print(f"WARNING: could not save {self.path}: {e!r}. The measurement goes on without this file.")


class GridRecording(Recording):
    """1D or 2D scan on a grid: I_<rail> over (y_gate, x_gate), slow axis first."""

    def __init__(self, rail: str, x_gate: str, xs, y_gate: Optional[str] = None, ys=None):
        super().__init__()
        self.rail, self.x_gate, self.y_gate = rail, x_gate, y_gate
        self.xs = np.asarray(xs, dtype=float)
        self.ys = None if y_gate is None else np.asarray(ys, dtype=float)
        shape = (len(self.xs),) if y_gate is None else (len(self.ys), len(self.xs))
        self.values = np.full(shape, np.nan)
        self.gate_currents: Dict[str, np.ndarray] = {}   # gate -> array like values

    def set(self, index, value: float, gate_currents: Optional[Dict[str, float]] = None):
        with self.lock:
            self.values[index] = value
            for g, i in (gate_currents or {}).items():
                if g not in self.gate_currents:
                    self.gate_currents[g] = np.full(self.values.shape, np.nan)
                self.gate_currents[g][index] = i
        self.save()

    def build(self) -> xr.Dataset:
        coords = {self.x_gate: (self.x_gate, self.xs, _voltage_attrs(self.x_gate))}
        dims = (self.x_gate,)
        if self.y_gate is not None:
            coords[self.y_gate] = (self.y_gate, self.ys, _voltage_attrs(self.y_gate))
            dims = (self.y_gate, self.x_gate)
        data = {f"I_{self.rail}": (dims, self.values, _current_attrs(self.rail))}
        data.update({gate_var(g): (dims, v, _gate_current_attrs(g)) for g, v in self.gate_currents.items()})
        return xr.Dataset(data, coords=coords, attrs=self.attrs)


class TraceRecording(Recording):
    """Readings in the order they were taken (searches, sweeps forth and back): the current
    over the voltage of `x_gate` (may repeat), plus the time of each reading."""

    def __init__(self, x_gate: str):
        super().__init__()
        self.x_gate = x_gate
        self.x, self.t = [], []
        self.currents: Dict[str, list] = {}
        self.gate_currents: Dict[str, list] = {}
        self._t0 = time.monotonic()

    def add(self, x: float, rail: Optional[str], current: Optional[float],
            gate_currents: Optional[Dict[str, float]] = None):
        """One reading. rail None: only the gate currents (e.g. the leakage test)."""
        with self.lock:
            self.x.append(float(x))
            self.t.append(time.monotonic() - self._t0)
            n = len(self.x)
            for table, new in ((self.currents, {} if rail is None else {rail: current}),
                               (self.gate_currents, gate_currents or {})):
                for key in new:
                    table.setdefault(key, [np.nan] * (n - 1))
                for key, values in table.items():
                    values.append(float(new[key]) if key in new else np.nan)
        self.save()

    def save(self, force: bool = False):
        if self.x:                       # no file for a trace without readings
            super().save(force)

    def build(self) -> xr.Dataset:
        g = self.x_gate
        coords = {g: (g, np.array(self.x, dtype=float), _voltage_attrs(g)),
                  "time": (g, np.array(self.t, dtype=float), {"label": "Time since start", "unit": "s"})}
        data = {f"I_{r}": (g, np.array(v, dtype=float), _current_attrs(r)) for r, v in self.currents.items()}
        data.update({gate_var(gate): (g, np.array(v, dtype=float), _gate_current_attrs(gate))
                     for gate, v in self.gate_currents.items()})
        return xr.Dataset(data, coords=coords, attrs=self.attrs)


# =============================================================================
# writer: folder, metadata, Qimchi live panel
# =============================================================================
def _qimchi_live():
    try:
        from qimchi_connect import live_measurement
        return live_measurement
    except ImportError:
        return None


class DataWriter:
    def __init__(self, folder: Optional[Path], attrs: Dict[str, str],
                 parameters: Callable[[], dict] = dict, extra: Callable[[], dict] = dict):
        self.folder = folder                    # None: nothing is saved
        self.attrs = attrs                      # Sample Name, Device Type, Wafer ID, Cryostat
        self.parameters = parameters            # -> "Parameters Snapshot" {name: {label, value, unit}}
        self.extra = extra                      # -> "Extra Metadata"
        self.live = _qimchi_live() if cfg.QIMCHI_LIVE else None

    def describe(self) -> str:
        if self.folder is None:
            return "Data: not saved (config.SAVE_DATA = False)"
        live = ("Qimchi Live panel on" if self.live is not None else
                "Qimchi Live panel off (package qimchi-connect not installed)" if cfg.QIMCHI_LIVE else
                "Qimchi Live panel off (config.QIMCHI_LIVE)")
        return f"Data for Qimchi: {self.folder} ({live})"

    def _start(self, rec: Recording, title: str):
        now = datetime.now().astimezone()
        rec.attrs = {"Measurement ID": f"1-{uuid.uuid4()}", "Timestamp": now.isoformat(),
                     "Experiment Name": title, **self.attrs,
                     "Parameters Snapshot": json.dumps(self.parameters()),
                     "Extra Metadata": json.dumps(self.extra())}
        if self.folder is not None:
            day = self.folder / now.strftime("%Y-%m-%d")
            day.mkdir(parents=True, exist_ok=True)
            rec.path = (day / f"{now:%H-%M-%S}_{safe_name(title)}.zarr").resolve()

    @contextlib.contextmanager
    def record(self, rec: Recording, title: str, live: bool = True):
        """Save `rec` while the block runs (and once more at its end, also after an error)."""
        try:
            self._start(rec, title)
        except Exception as e:
            rec.path = None
            print(f"WARNING: no data file for {title!r}: {e!r}. The measurement goes on.")
        with contextlib.ExitStack() as stack:
            if live and rec.path is not None and self.live is not None:
                try:
                    stack.enter_context(self.live(measurement_id=rec.attrs["Measurement ID"], snapshot=rec.snapshot,
                                                  disk_path=rec.path, append_only=False))
                except Exception as e:
                    print(f"WARNING: Qimchi Live panel not available ({e!r}); the file is still written.")
            try:
                yield rec
            finally:
                rec.save(force=True)

    def save_dataset(self, title: str, dataset: xr.Dataset) -> Optional[Path]:
        """Save a finished dataset (e.g. the results of check_setup.py)."""
        class _Done(Recording):
            def build(self):
                return dataset.assign_attrs(self.attrs)
        rec = _Done()
        with self.record(rec, title, live=False):
            pass
        return rec.path


def writer_for(instruments_name: str, parameters: Callable[[], dict] = dict,
               extra: Callable[[], dict] = dict) -> DataWriter:
    """DataWriter for the DC setup ("dc", sample config.SAMPLE) or a simulation ("sim-...")."""
    if instruments_name == "dc":
        spec = cfg.SAMPLES[cfg.SAMPLE]
        # DATA_DIR/<wafer>/<design>/<sample> (SAMPLES[...]["data_folder"]), else DATA_DIR/<sample key>
        parts = Path(spec.get("data_folder") or cfg.SAMPLE).parts
        folder = Path(cfg.DATA_DIR).joinpath(*(safe_name(p) for p in parts))
        attrs = {"Sample Name": cfg.SAMPLE, "Device Type": spec.get("device_type") or "",
                 "Wafer ID": spec.get("wafer_id") or "", "Cryostat": cfg.CRYOSTAT}
    else:
        folder = PROJECT_DIR / "data_sim" / safe_name(instruments_name)
        attrs = {"Sample Name": instruments_name, "Device Type": "simulation", "Wafer ID": "",
                 "Cryostat": "simulation"}
    return DataWriter(folder if cfg.SAVE_DATA else None, attrs, parameters, extra)
