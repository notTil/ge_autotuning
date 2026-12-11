"""One measurement session: everything the tuning steps need, in one object.

    session = Session(connect("sim-always_on"), results_file=...)

What it holds (all voltages PHYSICAL unless noted)
--------------------------------------------------
session.instruments     .gates (GateSource) and .readout (Readout), see instruments.py
session.physical        gates as toolkit DeviceParameters: ramped, every change confirmed (GateGuard)
session.gates           the same gates in tuning coordinates u = POLARITY * V -> hand these to the toolkit
session.action_range    gate bounds in tuning coordinates (for toolkit tuners)
session.system          toolkit System for the scan-based pipelines
session.guard           the GateGuard (confirmation)
session.progress        results of the steps, saved as JSON (lets you continue later)
session.control / .live control window / live plot window (or None)
session.data            every scan and live trace as a Zarr dataset for Qimchi (data.py)

Main methods
------------
voltage(g), print_voltages(), set_voltages({g: V}, title), ramp_all_to_zero()
read_current(rail), route_readout(rail), check_gate_leakage(), current_threshold(rail, minimum)
scan(x_gate, y_gate, ...), step(title), live_trace(label, x_gate), setup_virtual_gates(basis, matrix)
"""

import contextlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import xarray as xr

import tuning_toolkit.framework as ttf

from . import config as cfg
from .data import GridRecording, TraceRecording, writer_for
from .instruments import Instruments
from .safety import GateChangeRejected, GateGuard
from .toolkit_adapters import ScanSystem, action_range, tuning_gate
from .ui import ControlWindow, LiveWindow


class Session:

    def __init__(self, instruments: Instruments, results_file: Path, confirm_mode: str = "ask",
                 control_window: bool = True, live_plot: bool = True):
        self.instruments = instruments
        self._io = instruments.gates
        self.grounded = False   # True after ground_all(): instruments closed, nothing can be set

        # present gate voltages, as read from the instrument
        self._last_set: Dict[str, float] = {n: self._io.get(n) for n in cfg.GATE_NAMES}

        # --- safety + gates -------------------------------------------------------------
        self.guard = GateGuard(confirm_mode, read=self.voltage)
        self.guard.after_operation = self.check_gate_leakage   # gate currents after every confirmed operation
        self.last_gate_currents: Optional[Dict[str, float]] = None
        self.last_decayed: List[str] = []   # gates whose charging current decayed in the last gate_currents_settled()
        self.physical = {n: self._make_gate(n) for n in cfg.GATE_NAMES}

        # --- windows -------------------------------------------------------------------
        self.control = None
        if control_window:
            groups = {"screening": cfg.SCREENING_GATES, **{f"{r}-rail": cfg.RAIL_GATES[r] for r in cfg.RAILS}}
            self.control = ControlWindow(groups, read=self.voltage,
                                         bounds={n: g.bounds for n, g in self.physical.items()}, scale={},
                                         on_zero=self._zero_from_button, stop_to_zero=cfg.STOP_TO_ZERO)
            self.guard.ui = self.control
        self.live = LiveWindow() if live_plot else None
        self._trace: Optional[tuple] = None   # (TraceRecording, x getter, show) while a live trace runs, see live_trace()
        self._step_title: Optional[str] = None

        # --- toolkit side ----------------------------------------------------------------
        self.gates = {n: tuning_gate(g) for n, g in self.physical.items()}
        self.action_range = action_range(self.gates)
        self.system = ScanSystem(self.gates, self.action_range,
                                 scan=lambda *a, **k: self.scan(*a, **k))   # closure, see toolkit_adapters
        self.virtual: Optional[VirtualGateSet] = None
        self.virtual_gates: Dict[str, ttf.hardware.DeviceParameter] = {}    # "v<gate>", physical coordinates

        # --- progress file -----------------------------------------------------------------
        self.progress = Progress(results_file)
        print(f"Progress file: {results_file} ({'loaded: ' + ', '.join(self.progress.steps()) if self.progress else 'new'})")
        self.data = writer_for(instruments.name, parameters=self._parameters_snapshot, extra=self._extra_metadata)
        print(self.data.describe())
        self._push_warned = set()
        self.guard.annotate = self._push_note
        for n in cfg.GATE_NAMES:  # voltages that are already applied count as well
            self._note_accumulation(n, self._last_set[n])
        if "virtual" in self.progress:  # from step H of an earlier session
            self.setup_virtual_gates(self.progress["virtual"]["basis"], self.progress["virtual"]["matrix"])
            print("Virtual gates loaded from the progress file.\n" + self.virtual.describe())

        # --- instrument setup (dc: DCSetup.initialise, QSwitch relays + MFLI) ----------------
        problems = getattr(self._io, "setup_problems", lambda: [])()
        if problems:
            self.guard.confirm(getattr(self._io, "setup_title", "Instrument setup"), problems)
            self._io.fix_setup()
            print("Instrument setup done.")

    @property
    def simulated(self) -> bool:
        return self.instruments.simulated

    def close(self):
        """Close the windows (e.g. before cell 1 is run again)."""
        for window in (self.control, self.live):
            if window is not None:
                window.close()

    # =========================================================================
    # gates
    # =========================================================================
    def _make_gate(self, name: str) -> ttf.hardware.DeviceParameter:
        lo, hi = cfg.bounds_of(name)

        def setter(v):
            v = float(v)
            if self.grounded:
                raise RuntimeError("Every line is grounded and the instruments are closed (cell Z). "
                                   "To measure again, run cell 1.")
            if not lo - 1e-9 <= v <= hi + 1e-9:  # last line of defence (the toolkit clips as well)
                raise ValueError(f"{name} = {v:+.3f} V refused: outside its bounds ({lo:+.2f}, {hi:+.2f}) V")
            old = self._last_set[name]
            self.guard.check(name, old, v)                      # may ask / raise GateChangeRejected
            n_steps = max(1, int(np.ceil(abs(v - old) / cfg.RAMP_STEP)))
            for k in range(1, n_steps + 1):                     # ramp in small steps
                if k > 1 and self.control is not None and self.control.take_stop():
                    raise GateChangeRejected(f"STOP pressed: {name} stopped during its ramp at "
                                             f"{self._last_set[name]:+.3f} V")
                value = old + (v - old) * k / n_steps
                self._io.set(name, value)
                self._last_set[name] = value
                self._note_accumulation(name, value)
                if self.control is not None:
                    self.control.value_changed(name)
                if n_steps > 1 and not self.simulated:
                    time.sleep(cfg.RAMP_DELAY)
            return None

        return ttf.hardware.DeviceParameter(
            name=name, unit="V", setter=setter, getter=lambda: self._last_set[name],
            bounds=cfg.bounds_of(name),  # the toolkit clips to these bounds (with a warning)
            use_cached=True,
        )

    def voltage(self, name: str) -> float:
        """Present value of a gate (physical V), as last set by this session."""
        return self._last_set[name]

    def voltages(self) -> Dict[str, float]:
        return dict(self._last_set)

    def print_voltages(self, title: str = "Gate voltages (V):"):
        print(title)
        print("  screening: " + "  ".join(f"{n}={self._last_set[n]:+.3f}" for n in cfg.SCREENING_GATES))
        for r, gates in cfg.RAIL_GATES.items():
            print(f"  {r}-rail:    " + "  ".join(f"{n}={self._last_set[n]:+.3f}" for n in gates))

    def check_hardware_voltages(self, tol: float = 1e-3):
        """Compare the voltages this session assumes with what the instrument reports."""
        bad = {n: (self._last_set[n], v) for n in cfg.GATE_NAMES
               if abs(self._last_set[n] - (v := self._io.get(n))) > tol}
        if bad:
            print("WARNING, voltages differ (script vs instrument):", {n: f"{a:+.3f} vs {b:+.3f}" for n, (a, b) in bad.items()})
        else:
            print("Instrument voltages agree with the script.")

    def set_voltages(self, targets: Dict[str, float], title: str):
        """Set several gates after ONE confirmation that lists all changes, in the given order."""
        changes = {g: (float(v), float(v)) for g, v in targets.items()
                   if abs(float(v) - self._last_set[g]) > GateGuard.TOL * 1e-3}
        if not changes:
            print(f"[gate change] {title}: nothing to change")
            return
        with self.guard.plan(title, changes):
            for g, (v, _) in changes.items():
                self.physical[g].value(v)

    def ramp_all_to_zero(self):
        """All gates to 0 V (one confirmation). Always-on samples: 0 V = fully conducting rails."""
        self.set_voltages({n: 0.0 for n in cfg.GATE_NAMES}, "ALL gates to 0 V")

    def ground_all(self):
        """End of a measurement (cell Z): every gate ramped to 0 V, then (DC setup) MFLI output
        off, every line grounded on the QSwitch, instruments closed: the sample can be unplugged.
        Two questions: the ramp down, then the grounding. To measure again, run cell 1."""
        with self.step("Z. ramp down and ground every line"):
            self.ramp_all_to_zero()
            self.print_voltages()
            backend = self.instruments.backend
            if backend is None or not hasattr(backend, "shutdown"):
                print("Simulated instruments: nothing to ground.")
                return
            self.guard.confirm("Ground every line (end of the measurement)", backend.shutdown_plan())
            backend.shutdown()
            self.grounded = True
        if self.control is not None:
            self.control.log(f"ALL {len(cfg.GATE_NAMES)} gates at 0 V, every line grounded: the sample can be unplugged")

    @contextlib.contextmanager
    def step(self, title: str):
        """Group the operations of one tuning step (the answer "all" is valid until it ends)."""
        self._step_title = title
        try:
            with self.guard.step(title):
                yield
        finally:
            self._step_title = None
            if self.control is not None and self.control.take_zero_request():
                self.control.run_zero()   # "All gates to 0 V" was pressed during this step

    def _zero_from_button(self, confirmed: bool = False):
        """Control window: every gate is ramped to 0 V.
        Button "All gates to 0 V": after one confirmation (also asked in log mode).
        STOP (confirmed=True, config.STOP_TO_ZERO): without a further question."""
        source = "STOP" if confirmed else "All gates to 0 V"
        print(f"\n[control window] {source}: all gates to 0 V")
        lines = [f"{g:5s} {v:+.4f} -> +0.0000 V" for g, v in self.voltages().items() if abs(v) > GateGuard.TOL]
        if not lines:
            print("All gates are at 0 V already.")
            return
        if not confirmed and self.guard.mode == "log" and self.control.ask("All gates to 0 V", lines) != "y":
            print("Ramp down cancelled.")
            return
        try:
            with self.step(f"ramp down ({source} in the control window)"):
                if confirmed:
                    with self.guard.preapproved("STOP pressed"):
                        self.ramp_all_to_zero()
                else:
                    self.ramp_all_to_zero()
        except GateChangeRejected:
            print("Ramp down cancelled.")
            return
        self.print_voltages()

    # =========================================================================
    # accumulation history (hysteresis, see Massai et al. 2024 in the research doc)
    # =========================================================================
    # Accumulating a gate further than ever before fills traps and can shift the
    # pinch-offs. progress["max_accumulation"][gate] keeps the strongest accumulation
    # ever applied; step C stores a copy in progress["accumulation_at_pinch_off"].
    # A later push beyond that copy is reported (turn-on / pinch-offs may have shifted).
    def _note_accumulation(self, gate: str, v: float):
        history = self.progress.setdefault("max_accumulation", {})
        if gate in history and cfg.POLARITY * v <= cfg.POLARITY * history[gate] + 1e-9:
            return
        history[gate] = v
        reference = self.progress.get("accumulation_at_pinch_off", {}).get(gate)
        if reference is not None and cfg.POLARITY * v > cfg.POLARITY * reference + 1e-9 and gate not in self._push_warned:
            self._push_warned.add(gate)
            msg = (f"NOTE: {gate} = {v:+.3f} V is beyond its strongest accumulation before the pinch-off "
                   f"measurement ({reference:+.3f} V). Traps may shift turn-on / pinch-offs: consider repeating steps B and C.")
            print(msg)
            if self.control is not None:
                self.control.log(f"{gate}: new strongest accumulation {v:+.3f} V (was {reference:+.3f} V at step C)")

    def _push_note(self, gate: str, a: float, b: float) -> str:
        """Note for the confirmation question if a planned move accumulates a gate further than
        at the pinch-off measurement (step C). Before step C every accumulation is new: no note."""
        reference = self.progress.get("accumulation_at_pinch_off", {}).get(gate)
        extreme = a if cfg.POLARITY * a > cfg.POLARITY * b else b
        if gate not in self.physical or reference is None or cfg.POLARITY * extreme <= cfg.POLARITY * reference + 1e-6:
            return ""
        return f"   <- more accumulated than at the pinch-off measurement ({reference:+.3f} V)"

    def mark_pinch_off_reference(self):
        """Called by step C: the accumulation history at the time the pinch-offs were measured."""
        self.progress["accumulation_at_pinch_off"] = dict(self.progress.get("max_accumulation", {}))
        self._push_warned = set()

    # =========================================================================
    # current readout
    # =========================================================================
    def read_current(self, rail: str) -> float:
        """One current value of `rail` in A (positive = conducting)."""
        readout = self.instruments.readout
        if readout.needs_routing and readout.routed != rail:
            self.route_readout(rail)
        if cfg.SETTLE_TIME > 0 and not self.simulated:
            time.sleep(cfg.SETTLE_TIME)
        current = readout.read(rail)
        if abs(current) > cfg.CURRENT_ABORT:
            raise RuntimeError(f"|I_{rail}| = {abs(current):.2e} A > CURRENT_ABORT = {cfg.CURRENT_ABORT:.0e} A, "
                               f"stopped. Check the device, then ramp down (cell Z).")
        if self._trace is not None:
            recording, x_of, show = self._trace
            x = x_of()
            recording.add(x, rail, current, self.gate_currents_now())
            if show and self.live is not None:
                self.live.add(x, current * 1e12)
        return current

    def current_reader(self, rail: str) -> Callable[[], float]:
        """Zero-argument current getter, as the toolkit procedures expect it.
        Connects the readout to `rail` right away (outside the toolkit's sweep)."""
        self.route_readout(rail)
        return lambda: self.read_current(rail)

    def route_readout(self, rail: str):
        """Connect the current readout to `rail` (e.g. QSwitch relays of the ohmics), after confirmation."""
        readout = self.instruments.readout
        if not readout.needs_routing or readout.routed == rail:
            return
        self.guard.confirm(f"current readout: switch from the {readout.routed}-rail to the {rail}-rail"
                           if readout.routed else f"current readout: connect to the {rail}-rail",
                           readout.route_description(rail))
        readout.route(rail)
        print(f"Current readout now on the {rail}-rail.")
        if self.control is not None:
            self.control.log(f"readout -> {rail}-rail")

    def read_cross_current(self) -> Optional[float]:
        """Current BETWEEN the two rails (A), positive = connected; None if the readout cannot
        measure it. Switching the readout there is asked first."""
        readout = self.instruments.readout
        lines = readout.cross_description()
        if lines is None:
            return None
        if not readout.cross_connected:
            self.guard.confirm("current readout: between the rails (isolation check)", lines)
            readout.connect_cross()
            print("Current readout now between the rails.")
            if self.control is not None:
                self.control.log("readout -> between the rails")
        if cfg.SETTLE_TIME > 0 and not self.simulated:
            time.sleep(cfg.SETTLE_TIME)
        current = readout.read_cross()
        if abs(current) > cfg.CURRENT_ABORT:
            raise RuntimeError(f"|I between the rails| = {abs(current):.2e} A > CURRENT_ABORT = "
                               f"{cfg.CURRENT_ABORT:.0e} A, stopped.")
        if self._trace is not None:
            recording, x_of, show = self._trace
            x = x_of()
            recording.add(x, "".join(cfg.RAILS), current, self.gate_currents_now())
            if show and self.live is not None:
                self.live.add(x, current * 1e12)
        return current

    def gate_currents_now(self) -> Optional[Dict[str, float]]:
        """Currents of ALL gates minus their offsets, without waiting (logged with every point of
        every measurement, config.LOG_GATE_CURRENTS). None if off or not measurable."""
        if not cfg.LOG_GATE_CURRENTS:
            return None
        raw = self._io.gate_currents(None)
        if raw is None:
            return None
        offsets = self.progress.get("gate_current_offsets", {})
        return {g: i - offsets.get(g, 0.0) for g, i in raw.items()}

    def record_gate_currents(self):
        """Inside live_trace: one point with only the gate currents (no rail current)."""
        if self._trace is not None:
            recording, x_of, _ = self._trace
            currents = self.gate_currents_now()
            if currents is not None:
                recording.add(x_of(), None, None, currents)

    def gate_currents_settled(self, gates: Optional[List[str]] = None, limit: Optional[float] = None,
                              report: bool = True) -> Optional[Dict[str, float]]:
        """gate_currents(); a value above `limit` (default GATE_LEAK_LIMIT) is read again every
        GATE_CURRENT_SETTLE for up to LEAK_RECHECK_TIME: the charging current of the lines after a
        voltage step decays, a leak stays. Returns the last reading of every gate; the gates whose
        current decayed below the limit are in self.last_decayed (printed if `report`)."""
        limit = cfg.GATE_LEAK_LIMIT if limit is None else limit
        self.last_decayed = []
        currents = self.gate_currents(gates)
        if currents is None or self.simulated:
            return currents
        first = dict(currents)
        t0 = time.monotonic()
        while time.monotonic() - t0 < cfg.LEAK_RECHECK_TIME:
            high = [g for g, i in currents.items() if abs(i) > limit]
            if not high:
                break
            if cfg.GATE_CURRENT_SETTLE <= 0:
                time.sleep(0.5)                     # gate_currents() waits GATE_CURRENT_SETTLE itself
            currents.update(self.gate_currents(high))
        decayed = [g for g, i in first.items() if abs(i) > limit >= abs(currents[g])]
        self.last_decayed = decayed
        if decayed and report:
            print("  charging current decayed below the leak limit: " + ", ".join(
                f"{g} {first[g] * 1e9:+.1f} -> {currents[g] * 1e9:+.1f} nA" for g in decayed))
        return currents

    def gate_currents(self, gates: Optional[List[str]] = None) -> Optional[Dict[str, float]]:
        """Gate currents (A) minus their offsets (progress["gate_current_offsets"], step A), after
        GATE_CURRENT_SETTLE. None if the gate instrument cannot measure them."""
        if cfg.GATE_CURRENT_SETTLE > 0 and not self.simulated:
            time.sleep(cfg.GATE_CURRENT_SETTLE)
        raw = self._io.gate_currents(gates)
        if raw is None:
            return None
        offsets = self.progress.get("gate_current_offsets", {})
        return {g: i - offsets.get(g, 0.0) for g, i in raw.items()}

    def measure_gate_current_offsets(self, samples: int = 5) -> Optional[Dict[str, float]]:
        """Mean gate currents at the present voltages -> progress["gate_current_offsets"]
        (step A, at 0 V: the offsets of the QDAC current measurement)."""
        if cfg.GATE_CURRENT_SETTLE > 0 and not self.simulated:
            time.sleep(cfg.GATE_CURRENT_SETTLE)
        reads = [self._io.gate_currents() for _ in range(samples)]
        if reads[0] is None:
            return None
        offsets = {g: float(np.mean([r[g] for r in reads])) for g in reads[0]}
        self.progress["gate_current_offsets"] = offsets
        return offsets

    def check_gate_leakage(self, gates: Optional[List[str]] = None) -> Optional[Dict[str, float]]:
        """Gate currents minus offsets (if the gate instrument measures them). Raises if one stays
        above GATE_LEAK_LIMIT (charging currents are given LEAK_RECHECK_TIME to decay)."""
        currents = self.gate_currents_settled(gates)
        if currents is None:
            return None
        self.last_gate_currents = currents
        leaking = {g: i for g, i in currents.items() if abs(i) > cfg.GATE_LEAK_LIMIT}
        if leaking:
            raise RuntimeError("Gate leakage (current minus its offset at 0 V): " + ", ".join(f"{g} {i * 1e9:+.2f} nA" for g, i in leaking.items())
                               + f" (limit {cfg.GATE_LEAK_LIMIT * 1e9:.2f} nA, still above after "
                               f"{cfg.LEAK_RECHECK_TIME:g} s). Check the gates, then decide how to go on.")
        return currents

    def current_threshold(self, rail: str, minimum: float) -> float:
        """A "no current" threshold for `rail`: `minimum`, or NOISE_FACTOR x the noise
        measured in step A if that is larger."""
        noise = self.progress.get("noise", {}).get(rail, {}).get("std")
        return max(minimum, cfg.NOISE_FACTOR * noise) if noise else minimum

    def current_offset(self, rail: str) -> float:
        """Current of `rail` with closed rails, measured in step A (0 if not measured)."""
        return self.progress.get("noise", {}).get(rail, {}).get("offset", 0.0)

    @contextlib.contextmanager
    def live_trace(self, label: str, x_gate: str, show: bool = True):
        """While active, every current reading is saved (one dataset for Qimchi, with the
        currents of all gates at every reading) and added to the live window (if `show`),
        with x = voltage of x_gate."""
        title = f"{self._step_title}: {label}" if self._step_title else label
        recording = TraceRecording(x_gate)
        with self.data.record(recording, title):
            if show and self.live is not None:
                self.live.new_trace(label)
            self._trace = (recording, lambda: self._last_set[x_gate], show)
            try:
                yield
            finally:
                self._trace = None
                if self.live is not None:
                    self.live.refresh(rescale=True)

    def _parameters_snapshot(self) -> dict:
        """"Parameters Snapshot" of every data file: all gate voltages, readout settings."""
        snap = {g: {"label": f"{g} voltage", "value": v, "unit": "V"} for g, v in self.voltages().items()}
        if self.instruments.name == "dc":
            snap.update({
                "mfli_amplitude": {"label": "MFLI amplitude (bias)", "value": cfg.MFLI_AMPLITUDE, "unit": "V"},
                "mfli_frequency": {"label": "MFLI frequency", "value": cfg.MFLI_FREQUENCY, "unit": "Hz"},
                "mfli_time_constant": {"label": "MFLI time constant", "value": cfg.MFLI_TIME_CONSTANT, "unit": "s"},
                "current_sign": {"label": "CURRENT_SIGN", "value": cfg.CURRENT_SIGN, "unit": ""},
            })
        return snap

    def _extra_metadata(self) -> dict:
        return {"step": self._step_title, "instruments": self.instruments.name,
                "readout_on": self.instruments.readout.routed, "progress_file": str(self.progress.path)}

    # =========================================================================
    # scans
    # =========================================================================
    def scan(self, x_gate: str, y_gate: Optional[str] = None, x_range: float = 0.3, y_range: float = 0.3,
             x_points: int = 61, y_points: int = 61, rail: Optional[str] = None, title: str = "") -> xr.DataArray:
        """1D / 2D scan around the present voltages, point by point, PHYSICAL axes.

        x_gate / y_gate can be physical or virtual gates. Returns a DataArray with
        dims ("channel", [y_gate], x_gate) and one channel I_<rail> (default: the
        rail of x_gate; for charge sensing pass the sensor rail).
        One confirmation for the whole scan; the gates go back to their start values afterwards.
        """
        rail = rail or cfg.rail_of(x_gate)
        x0 = self.param(x_gate).value()
        xs = x0 + np.linspace(-x_range / 2, x_range / 2, x_points)
        if y_gate is not None:
            y0 = self.param(y_gate).value()
            ys = y0 + np.linspace(-y_range / 2, y_range / 2, y_points)
        else:
            ys = [None]

        # physical range of every gate that moves (corners of the scan window)
        corners: Dict[str, List[float]] = {}
        for xv in (xs[0], xs[-1]):
            for yv in (ys[0], ys[-1]):
                corner = {x_gate: xv, **({y_gate: yv} if y_gate is not None else {})}
                for g, v in self.physical_targets(corner).items():
                    corners.setdefault(g, []).append(v)
        ranges = {g: (min(v), max(v)) for g, v in corners.items() if max(v) - min(v) > GateGuard.TOL}

        name = f"scan {x_gate}" + (f" vs {y_gate}" if y_gate else "") + (f" ({title})" if title else "")
        data = np.full((len(ys), len(xs)), np.nan)
        self.route_readout(rail)  # before the scan's question, so that the two questions do not mix
        recording = GridRecording(rail, x_gate, xs, y_gate, ys if y_gate is not None else None)
        with self.guard.plan(f"{name}, {len(xs) * len(ys)} points, back to the start afterwards", ranges),                 self.data.record(recording, name):
            if self.live is not None:
                if y_gate is None:
                    self.live.new_plot(name, f"{x_gate} (V)")
                    self.live.new_trace(f"I_{rail}")
                else:
                    self.live.new_image(name, xs, ys, f"{x_gate} (V)", f"{y_gate} (V)")
            try:
                for i, y in enumerate(ys):
                    if y_gate is not None:
                        self.param(y_gate).value(y)
                    for j, x in enumerate(xs):
                        self.param(x_gate).value(x)
                        data[i, j] = self.read_current(rail)
                        recording.set((i, j) if y_gate is not None else j, data[i, j], self.gate_currents_now())
                        if self.live is not None and y_gate is None:
                            self.live.add(x, data[i, j] * 1e12, every=5)
                    if self.live is not None and y_gate is not None:
                        self.live.set_row(i, data[i] * 1e12)
            finally:
                self.param(x_gate).value(x0)
                if y_gate is not None:
                    self.param(y_gate).value(y0)

        if y_gate is None:
            return xr.DataArray(data[0][None], dims=("channel", x_gate),
                                coords={"channel": [f"I_{rail}"], x_gate: xs})
        return xr.DataArray(data[None], dims=("channel", y_gate, x_gate),
                            coords={"channel": [f"I_{rail}"], y_gate: ys, x_gate: xs})

    # =========================================================================
    # virtual gates
    # =========================================================================
    def param(self, name: str) -> ttf.hardware.DeviceParameter:
        """Physical gate or virtual gate ("v<name>"), physical coordinates."""
        return self.physical[name] if name in self.physical else self.virtual_gates[name]

    def physical_targets(self, assign: Dict[str, float]) -> Dict[str, float]:
        """Physical gate voltages that result from setting the given (physical or virtual) gates."""
        targets = {}
        virtual_part = {n: v for n, v in assign.items() if n not in self.physical}
        if virtual_part:
            mixed = [n for n in assign if n in self.physical and n in self.virtual.basis]
            if mixed:  # e.g. physical uP1 together with vdP1: the physical setting would undo the compensation
                raise ValueError(f"Do not mix virtual gates with physical gates of the virtual basis {mixed}: "
                                 f"use {['v' + n for n in mixed]} instead.")
            targets.update(self.virtual.physical_targets(virtual_part))
        targets.update({n: v for n, v in assign.items() if n in self.physical})
        return targets

    def move_physical(self, targets: Dict[str, float], title: str):
        """Set several physical gates; ask once unless all moves are inside confirmed ranges."""
        changes = {g: float(v) for g, v in targets.items() if abs(float(v) - self._last_set[g]) > GateGuard.TOL}
        if not changes:
            return
        if all(self.guard.is_allowed(g, v) for g, v in changes.items()):
            for g, v in changes.items():
                self.physical[g].value(v)
        else:
            with self.guard.plan(title, {g: (v, v) for g, v in changes.items()}):
                for g, v in changes.items():
                    self.physical[g].value(v)

    def setup_virtual_gates(self, basis: List[str], matrix) -> "VirtualGateSet":
        """Create (or replace) the virtual gates "v<gate>" and hand them to the toolkit (gates / action_range)."""
        for n in list(self.virtual_gates):  # remove an old set
            self.virtual_gates.pop(n)
            self.gates.pop(n, None)
        self.virtual = vs = VirtualGateSet(basis, matrix, read=self.voltage)
        for vn, b in zip(vs.names, vs.basis):
            g = ttf.hardware.DeviceParameter(
                name=vn, unit="V",
                setter=lambda v, _n=vn: (self.move_physical(vs.physical_targets({_n: float(v)}), f"virtual gate {_n}"), None)[1],
                getter=lambda _n=vn: float(vs.values()[vs.names.index(_n)]),
                bounds=self.physical[b].bounds, use_cached=False,
            )
            self.virtual_gates[vn] = g
            self.gates[vn] = tuning_gate(g)
        # self.gates was changed in place (the toolkit objects keep a reference to it);
        # tuners created from now on get the new action range
        self.action_range = action_range(self.gates)
        self.system.action_range = self.action_range
        return vs


class VirtualGateSet:
    """Virtual gates for a subset of gates (`basis`): physical = M @ virtual.

    Column j of M says how the physical gates move when virtual gate j moves by
    1 V. M = identity means virtual = physical. The virtual gate of physical gate
    "dP1" is called "vdP1". Gates outside the basis are not affected.
    Stage 1 (step H): the sensor plunger compensates the DQD gates.
    """

    def __init__(self, basis: List[str], matrix=None, read: Callable[[str], float] = None):
        self.basis = list(basis)
        self.M = np.eye(len(basis)) if matrix is None else np.array(matrix, dtype=float)
        assert self.M.shape == (len(basis), len(basis))
        self.names = ["v" + b for b in basis]
        self.read = read

    def values(self) -> np.ndarray:
        """Present virtual values (computed from the physical voltages)."""
        return np.linalg.solve(self.M, np.array([self.read(b) for b in self.basis]))

    def physical_targets(self, assign: Dict[str, float]) -> Dict[str, float]:
        v = self.values()
        for name, value in assign.items():
            v[self.names.index(name)] = value
        return dict(zip(self.basis, self.M @ v))

    def describe(self) -> str:
        lines = ["virtual gate = sum of physical gate moves per 1 V:"]
        for j, vn in enumerate(self.names):
            parts = [f"{self.M[i, j]:+.4f} {b}" for i, b in enumerate(self.basis) if abs(self.M[i, j]) > 1e-9]
            lines.append(f"  {vn:6s} = " + "  ".join(parts))
        return "\n".join(lines)


class Progress(dict):
    """Results of the tuning steps (turn-on, pinch-offs, dots, sensor, virtual gates).

    Saved as JSON after every step, so a later step can run in a new session.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        super().__init__(json.loads(self.path.read_text()) if self.path.exists() else {})

    def steps(self) -> List[str]:
        return [k for k in self if k != "saved"]

    def save(self):
        self.path.parent.mkdir(exist_ok=True)
        self["saved"] = datetime.now().isoformat(timespec="seconds")
        self.path.write_text(json.dumps(_plain(self), indent=2))
        print(f"Progress saved to {self.path}")


def _plain(x):
    """Convert numpy types so that json can store them."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x
