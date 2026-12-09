"""The instruments, split into two exchangeable parts.

    gates     GateSource: sets / reads gate voltages, optionally measures gate currents
    readout   Readout:    one current reading per rail, optionally with routing
                          (e.g. one MFLI input that the QSwitch connects to one rail at a time)

    connect("dc")          QDAC-II + QSwitch (gates), MFLI on two QSwitch breakouts (readout),
                           see hardware_dc.py. Sample, bond map, wiring: config.SAMPLE / config.SAMPLES.
    connect("sim-<preset>") the same interfaces on the two-rail simulation, e.g. "sim-always_on",
                           "sim-clean", "sim-dirty" (see simulation.SIMULATION_PRESETS).

A later RF readout is a new Readout class; the gates and all tuning code stay the same.
Everything is in PHYSICAL voltages and A. The Session (session.py) does the ramping and
the confirmation; these classes only execute single, already confirmed steps.
"""

import abc
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from . import config as cfg


# =============================================================================
# interfaces
# =============================================================================
class GateSource(abc.ABC):
    """Gate voltages. `names` are the logical gates of config.GATE_NAMES."""
    names: List[str]

    @abc.abstractmethod
    def get(self, gate: str) -> float:
        """Present voltage of a gate (V)."""

    @abc.abstractmethod
    def set(self, gate: str, value: float):
        """Set a gate (one small step; the session ramps and confirms)."""

    def gate_currents(self, gates: Optional[List[str]] = None) -> Optional[Dict[str, float]]:
        """Current flowing out of each gate line (A), or None if the instrument cannot measure it."""
        return None

    def describe(self) -> str:
        return type(self).__name__


class Readout(abc.ABC):
    """Current of the rails. If `needs_routing`, only the rail in `routed` can be read and
    route(rail) switches (the session asks for confirmation first)."""
    needs_routing: bool = False
    routed: Optional[str] = None

    @abc.abstractmethod
    def read(self, rail: str) -> float:
        """One current reading of `rail` in A, positive = conducting."""

    def route(self, rail: str):
        self.routed = rail

    def route_description(self, rail: str) -> List[str]:
        """Lines for the confirmation question before route(rail)."""
        return [f"connect the readout to the {rail}-rail"]

    # current BETWEEN the rails (isolation check of the screening gates, step A). Optional.
    def cross_description(self) -> Optional[List[str]]:
        """Lines for the confirmation question before connect_cross(); None if this readout
        cannot measure between the rails."""
        return None

    @property
    def cross_connected(self) -> bool:
        return False

    def connect_cross(self):
        raise NotImplementedError

    def read_cross(self) -> float:
        """Current from one rail into the other (A), positive = the rails are connected."""
        raise NotImplementedError

    def describe(self) -> str:
        return type(self).__name__


@dataclass
class Instruments:
    name: str                      # "dc", "sim-always_on", ...
    gates: GateSource
    readout: Readout
    simulation: object = None      # GeTwoRailSimulation for simulated instruments, else None
    backend: object = None         # dc: hardware_dc.DCSetup (print_mapping(), shutdown(); the instruments
                                   # are .qdac/.qswitch/.mfli: voltages set there bypass the session)

    @property
    def simulated(self) -> bool:
        return self.simulation is not None


def connect(kind: str) -> Instruments:
    if kind == "dc":
        from .hardware_dc import connect_dc
        return connect_dc(cfg.SAMPLE)
    if kind.startswith("sim-"):
        return connect_simulated(kind.removeprefix("sim-"))
    raise ValueError(f"Unknown instruments {kind!r}, use 'dc' or 'sim-<preset>'.")


# =============================================================================
# simulation
# =============================================================================
class SimulatedGates(GateSource):
    """Gates of the simulation model; gate currents from SimulationConfig.gate_leakage."""

    def __init__(self, model):
        self.model = model
        self.names = list(cfg.GATE_NAMES)
        self._rng = np.random.default_rng(0)
        for g in self.names:  # everything starts at 0 V, like a freshly cooled device
            model.device_parameter[g].value(0.0)

    def get(self, gate: str) -> float:
        return float(self.model.device_parameter[gate].value())

    def set(self, gate: str, value: float):
        self.model.device_parameter[gate].value(float(value))

    def gate_currents(self, gates=None) -> Dict[str, float]:
        leak = self.model.sc.gate_leakage
        return {g: leak.get(g, 0.0) * abs(self.get(g)) + self._rng.normal(0.0, 5e-12)
                for g in (gates or self.names)}


class SimulatedReadout(Readout):
    """Rail currents of the simulation model. With one_rail_at_a_time it behaves like the
    DC setup: only the routed rail can be read."""

    def __init__(self, model, one_rail_at_a_time: bool = True):
        self.model = model
        self.needs_routing = one_rail_at_a_time
        self.routed = None
        self._cross = False
        self._rng = np.random.default_rng(1)

    def read(self, rail: str) -> float:
        if self.needs_routing and rail != self.routed:
            raise RuntimeError(f"Readout is connected to the {self.routed}-rail, not to the {rail}-rail.")
        return self.model.get_one_single_point(f"I_{rail}")

    def route(self, rail: str):
        self.routed, self._cross = rail, False

    def route_description(self, rail: str) -> List[str]:
        return [f"(simulation) connect the ohmics of the {rail}-rail to the current readout"]

    def cross_description(self) -> List[str]:
        a, b = list(cfg.RAILS)[:2]
        return [f"(simulation) readout between an ohmic of the {a}-rail and one of the {b}-rail"]

    @property
    def cross_connected(self) -> bool:
        return self._cross

    def connect_cross(self):
        self.routed, self._cross = None, True

    def read_cross(self) -> float:
        """Hole gas below the middle screening gate: open below sc.rail_link_off, closed above."""
        if not self._cross:
            raise RuntimeError("Readout is not connected between the rails.")
        sc = self.model.sc
        v = float(self.model.device_parameter["SM"].value())
        x = float(np.clip(-cfg.POLARITY * (v - sc.rail_link_off) / sc.rail_link_width, -50.0, 50.0))
        return sc.rail_link_current / (1.0 + np.exp(x)) + self._rng.normal(0.0, sc.noise_level)


def connect_simulated(preset: str = "always_on") -> Instruments:
    from .simulation import SIMULATION_PRESETS, GeTwoRailSimulation

    model = GeTwoRailSimulation(SIMULATION_PRESETS[preset])
    print(f"Simulated instruments, sample preset {preset!r} (no real hardware).")
    return Instruments(name=f"sim-{preset}", gates=SimulatedGates(model), readout=SimulatedReadout(model),
                       simulation=model)
