"""Simple, fast simulation of the Ge two-rail device, to test the tuning code without hardware.

Contents
--------
SimulationConfig, SIMULATION_PRESETS   knobs of the model, "clean" and "dirty" sample
gate_shapes(), RAIL_Y_NM, SEM_*        device geometry measured from docs/device_sem.png
GeTwoRailSimulation                    the model (a toolkit System)

Model (per rail, evaluated vectorised on whole voltage grids)
--------------------------------------------------------------
1. Electrostatics: every "site" along a channel (lead L, B1, P1, B12, P2, B2,
   lead R) feels a weighted sum of all gate voltages,
       drive_site = polarity * sum_g alpha[site, g] * V_g
   alpha = (1 + (d / depth)^2) ^ -exponent, d = in-plane distance from the site
   to the gate footprint. Gates of the other rail are additionally damped by
   ``cross_rail_screening`` (mS screens them).
2. Pinch-off: each site conducts with a sigmoid in (drive - threshold). The
   thresholds come from the "turn-on" voltages per gate role plus random
   gate-to-gate spread. The rail is a series circuit, so every gate can pinch
   off the rail on its own.
3. Dots: a plunger site whose two neighbouring barriers are (partly) closed
   forms a dot. Confinement kappa = (1 - T_left) * (1 - T_right).
   - occupation: constant-interaction model of the two dots of each rail
     (charging energy, mutual charging energy) -> honeycomb charge diagram,
   - transport: Coulomb peaks of each dot multiply the rail current, the peak
     width grows when the barriers open,
   - charge sensing: every dot is shifted by the charges in the dots of the
     other rail (``cross_rail_coupling``), so either rail can act as sensor.

All voltages are physical. Holes and electrons only differ by the polarity.
This is a tool to test tuning workflows, not a physical device simulation.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
import xarray as xr

import tuning_toolkit.framework as ttf

from . import config as cfg

INF = float("inf")


# =============================================================================
# knobs of the model
# =============================================================================
@dataclass
class SimulationConfig:
    """Voltages are PHYSICAL voltages. "Turn-on" values are the voltages at which
    the region below a gate starts to conduct when ALL gates of the rail are swept together."""
    seed: int = 1234
    noise: bool = True
    noise_level: float = 2e-12           # white current noise in A
    current_amplitude: float = 1e-9      # current of the fully open rail in A

    # electrostatics: lever arm of a gate on a channel position at in-plane distance d
    #   alpha = (1 + (d / depth_nm)^2) ^ (-cross_talk_exponent)
    depth_nm: float = 40.0               # effective quantum well depth, sets the cross-talk range
    cross_talk_exponent: float = 1.5     # larger = faster decay = less cross talk
    cross_rail_screening: float = 0.3    # mS screens the other rail: factor on the cross-rail lever arms

    # turn-on per gate role (physical V) and their spread between gates
    turn_on: Dict[str, float] = field(default_factory=lambda: {"top": -0.45, "barrier": -0.65, "plunger": -0.5})
    turn_on_spread: float = 0.04         # random gate-to-gate variation (V)
    transition_width: float = 0.025      # width of the pinch-off transitions (V)

    # dots
    charging_voltage: float = 0.025      # Coulomb peak spacing in plunger voltage (V)
    charging_spread: float = 0.15        # relative random variation per dot
    peak_width: float = 0.002            # Coulomb peak width for closed barriers (V)
    peak_broadening: float = 0.012       # extra width for open barriers (V)
    interdot_coupling: float = 0.3       # mutual charging energy / charging energy (same rail)
    cross_rail_coupling: float = 0.12    # shift of a dot by one hole in the opposite dot / charging energy
    max_holes: int = 25                  # occupation cut-off of the charge model

    # leaky gates (to test the leakage test): gate -> A per V of |gate voltage|, flows into the
    # current of the gate's rail and is measured as the gate's own current (QDAC)
    gate_leakage: Dict[str, float] = field(default_factory=dict)

    # the two rails connected through the hole gas below mS (isolation check, step A): current
    # between the rails = rail_link_current with SM fully accumulated, gone beyond rail_link_off
    rail_link_current: float = 0.0       # A (0: the rails are never connected)
    rail_link_off: float = 0.25          # V of SM where the link closes
    rail_link_width: float = 0.02        # V


# "clean" = the defaults above. "dirty" = a less ideal sample to test the robustness:
#   - turn-on / pinch-off further away from 0 V (u-rail turn-on ~ -1.03 V instead of -0.67 V)
#   - larger gate-to-gate variation and softer pinch-off transitions
#   - more cross talk: ~1.6x stronger barrier -> dot, ~4x stronger DQD gate -> sensor dot
#   - stronger capacitive coupling between the dots, more noise, more irregular dots
# Note: peak_broadening must stay well below the charging voltage, otherwise the
# Coulomb peaks wash out completely (= no dots at all, not a "dirty" sample).
SIMULATION_PRESETS: Dict[str, SimulationConfig] = {
    "clean": SimulationConfig(),
    "dirty": SimulationConfig(
        noise_level=4e-12,
        depth_nm=50.0, cross_talk_exponent=1.35, cross_rail_screening=0.6,
        turn_on={"top": -0.8, "barrier": -1.0, "plunger": -0.9}, turn_on_spread=0.08, transition_width=0.05,
        charging_spread=0.2, interdot_coupling=0.4, cross_rail_coupling=0.25,
    ),
    # "always_on": like 022_2_A2 at 4 K. The hole gas is accumulated at 0 V; with the screening
    # gates at +0.4 V the rails pinch off at about +1.1 V, single gates (others at +1 V) at
    # +1.2 ... +1.9 V, the top gates not up to +2 V. A few nA at 0 V. Rails connected at
    # SM = 0 V (as 11030_A3 in the fridge), separated above SM ~ +0.25 V.
    "always_on": SimulationConfig(
        current_amplitude=3e-9, noise_level=3e-12, rail_link_current=3e-9,
        turn_on={"top": 2.6, "barrier": 1.2, "plunger": 1.25}, turn_on_spread=0.08, transition_width=0.04,
    ),
}


# =============================================================================
# geometry, measured from the SEM image (lengths in nm)
# =============================================================================
# origin: x = centre of xB12, y = centre of mS, +y towards uS (upwards in the image)
SEM_FILE = "docs/device_sem.png"
SEM_NM_PER_PX = 200 / 106                # scale bar: 200 nm = 106 px
SEM_ORIGIN_PX = (432.0, 345.5)           # (x of uB12/dB12 centre, y of mS centre)
RAIL_Y_NM = {"u": +76.0, "d": -81.0}     # centre line of each channel

Rect = tuple  # (x0, x1, y0, y1) in nm


def gate_shapes() -> Dict[str, List[Rect]]:
    """Gate footprints near the channels, keyed by the gate names of config.py.

    Only the part of each gate that matters for the electrostatics is kept:
    vertical gates are strips across their channel (ending on the middle screening
    gate), T gates cover the channel outside |x| > 158 nm, screening gates are half
    planes / a strip. Positions along the channel: B1, P1, J (B12), P2, B2.
    """
    x_barriers = (-132.0, 0.0, +133.0)
    x_plungers = (-66.0, +70.0)
    width = {"barrier": 35.0, "plunger": 65.0}
    y_rail = {"u": (27.0, 125.0), "d": (-135.0, -27.0)}  # channel between the screening gates
    t_edge = 158.0         # inner edge of the T gates
    s_upper, s_middle, s_lower = cfg.SCREENING_GATES     # above the u-rail, between, below the d-rail

    shapes: Dict[str, List[Rect]] = {
        s_upper: [(-INF, INF, y_rail["u"][1], INF)],
        s_middle: [(-INF, INF, -27.0, 27.0)],
        s_lower: [(-INF, INF, -INF, y_rail["d"][0])],
    }
    for rail, c in cfg.RAILS.items():
        y0, y1 = (0.0, INF) if rail == "u" else (-INF, 0.0)  # strips from outside down / up to the middle gate
        shapes[c["top"]] = [(-INF, -t_edge, *y_rail[rail]), (t_edge, INF, *y_rail[rail])]
        for name, x in zip(c["barriers"], x_barriers):
            shapes[name] = [(x - width["barrier"] / 2, x + width["barrier"] / 2, y0, y1)]
        for name, x in zip(c["plungers"], x_plungers):
            shapes[name] = [(x - width["plunger"] / 2, x + width["plunger"] / 2, y0, y1)]
    return shapes


def _distance_to_rect(x: float, y: float, rect) -> float:
    x0, x1, y0, y1 = rect
    dx = max(x0 - x, 0.0, x - x1)
    dy = max(y0 - y, 0.0, y - y1)
    return float(np.hypot(dx, dy))


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


# =============================================================================
# the model
# =============================================================================
class GeTwoRailSimulation(ttf.hardware.System):
    """Two-rail Ge device simulation with the toolkit ``System`` interface.

    Channels: ``I_u``, ``I_d`` (rail currents in A) and ``N_<plunger>``
    (hole number of each dot, for debugging / validation).
    Gates: ``device_parameter`` (virtual DeviceParameters, physical V).
    """

    LEAD_X_NM = 210.0  # position of the lead sites below the T gates

    def __init__(self, sim: SimulationConfig = None):
        ttf.hardware.System.__init__(self)
        self.sc = sc = sim or SimulationConfig()
        self.rng = np.random.default_rng(sc.seed)
        self.polarity = cfg.POLARITY
        self.shapes = gate_shapes()
        self.with_coulomb = True   # False: only pinch-off envelopes (no dots)
        self.with_noise = sc.noise

        gates = {}
        for name in cfg.GATE_NAMES:
            g = ttf.hardware.DeviceParameter(name=name, unit="V", virtual_parameter=True, bounds=cfg.bounds_of(name))
            g.value(float(cfg.SCREENING_VOLTAGES.get(name, 0.0)))
            gates[name] = g
        self.device_parameter = gates
        self.gate_names: List[str] = list(gates)
        self.measurement_instances: Dict[str, ttf.skeleton.Measurement] = {}

        self._build_sites()
        self._build_dots()

    # ------------------------------------------------------------------ setup
    def _gate_x(self, gate: str) -> float:
        x0, x1, _, _ = self.shapes[gate][0]
        return 0.5 * (x0 + x1)

    def _kernel(self, d):
        return (1.0 + (np.asarray(d) / self.sc.depth_nm) ** 2) ** (-self.sc.cross_talk_exponent)

    def _build_sites(self):
        sc = self.sc
        self.sites = []  # dicts: rail, gate, role, x, y
        for rail_name in cfg.RAILS:
            chain = cfg.RAIL_GATES[rail_name] + [cfg.RAILS[rail_name]["top"]]  # top, B1, P1, B12, P2, B2, top
            for i, gate in enumerate(chain):
                if i == 0:
                    x = -self.LEAD_X_NM
                elif i == len(chain) - 1:
                    x = +self.LEAD_X_NM
                else:
                    x = self._gate_x(gate)
                self.sites.append({"rail": rail_name, "gate": gate, "role": cfg.role_of(gate),
                                   "x": x, "y": RAIL_Y_NM[rail_name], "index_in_rail": i})

        # lever arms site <- gate
        alpha = np.zeros((len(self.sites), len(self.gate_names)))
        for i, s in enumerate(self.sites):
            for j, g in enumerate(self.gate_names):
                d = min(_distance_to_rect(s["x"], s["y"], r) for r in self.shapes[g])
                a = self._kernel(d)
                g_rail = cfg.rail_of(g)
                if g_rail is not None and g_rail != s["rail"]:
                    a *= sc.cross_rail_screening
                alpha[i, j] = a
        self.alpha = alpha

        # thresholds and transition widths in "drive" units
        rail_gate_index = {r: [self.gate_names.index(g) for g in cfg.RAIL_GATES[r]] for r in cfg.RAILS}
        self.sum_alpha = np.array([alpha[i, rail_gate_index[s["rail"]]].sum() for i, s in enumerate(self.sites)])
        turn_on = np.array([sc.turn_on[s["role"]] for s in self.sites])
        spread = self.rng.normal(0.0, sc.turn_on_spread, len(self.sites))
        self.threshold = (self.polarity * turn_on + spread) * self.sum_alpha
        self.width = sc.transition_width * self.sum_alpha

    def _site(self, rail: str, gate: str) -> int:
        for i, s in enumerate(self.sites):
            if s["rail"] == rail and s["gate"] == gate:
                return i
        raise KeyError(gate)

    def _build_dots(self):
        sc = self.sc
        self.dots = []  # dicts: rail, plunger, site, left/right barrier site, Ec, x, y
        for rail_name in cfg.RAILS:
            for p in cfg.RAILS[rail_name]["plungers"]:
                bl, br = cfg.neighbours(p)
                site = self._site(rail_name, p)
                a_pp = self.alpha[site, self.gate_names.index(p)]
                ec = sc.charging_voltage * a_pp * (1.0 + self.rng.normal(0.0, sc.charging_spread))
                self.dots.append({"rail": rail_name, "plunger": p, "site": site,
                                  "left": self._site(rail_name, bl), "right": self._site(rail_name, br),
                                  "Ec": abs(ec), "x": self.sites[site]["x"], "y": self.sites[site]["y"]})

        # coupling between dots of different rails (relative to the charging energy)
        n = len(self.dots)
        d_ref = abs(RAIL_Y_NM["u"] - RAIL_Y_NM["d"])
        self.cross = np.zeros((n, n))
        for i, a in enumerate(self.dots):
            for j, b in enumerate(self.dots):
                if a["rail"] != b["rail"]:
                    d = np.hypot(a["x"] - b["x"], a["y"] - b["y"])
                    self.cross[i, j] = sc.cross_rail_coupling * self._kernel(d) / self._kernel(d_ref)

    # ------------------------------------------------------------- the model
    def evaluate(self, V: np.ndarray) -> Dict[str, np.ndarray]:
        """Evaluate the device for gate voltages V with shape (n_gates, ...)."""
        sc = self.sc
        drive = self.polarity * np.tensordot(self.alpha, V, axes=(1, 0))  # (n_sites, ...)
        shape = (-1, *[1] * (V.ndim - 1))
        T = _sigmoid((drive - self.threshold.reshape(shape)) / self.width.reshape(shape))  # transmission per site

        out: Dict[str, np.ndarray] = {}
        n_eff, occ, mu, kappa = {}, {}, {}, {}

        # 1) occupations per rail (constant interaction model, 2 dots)
        for rail_name in cfg.RAILS:
            dots = [i for i, d in enumerate(self.dots) if d["rail"] == rail_name]
            i1, i2 = dots
            for i in dots:
                d = self.dots[i]
                mu[i] = drive[d["site"]] - self.threshold[d["site"]]
                kappa[i] = (1.0 - T[d["left"]]) * (1.0 - T[d["right"]])
            ec1, ec2 = self.dots[i1]["Ec"], self.dots[i2]["Ec"]
            em = sc.interdot_coupling * np.sqrt(ec1 * ec2)
            occ[i1], occ[i2] = self._ground_state(mu[i1], mu[i2], ec1, ec2, em)
            for i in dots:
                if not self.with_coulomb:
                    kappa[i] = np.zeros_like(kappa[i])
                # unconfined dots act like a continuous charge (no steps)
                cont = np.clip(mu[i], 0.0, None) / self.dots[i]["Ec"]
                n_eff[i] = kappa[i] * occ[i] + (1.0 - kappa[i]) * cont
                out[f"N_{self.dots[i]['plunger']}"] = occ[i].astype(float)

        # 2) transport per rail
        for rail_name in cfg.RAILS:
            sites = [i for i, s in enumerate(self.sites) if s["rail"] == rail_name]
            g_series = len(sites) / np.sum(1.0 / (T[sites] + 1e-12), axis=0)
            modulation = np.ones_like(g_series)
            for i, d in enumerate(self.dots):
                if d["rail"] != rail_name:
                    continue
                j = [k for k, e in enumerate(self.dots) if e["rail"] == rail_name and k != i][0]
                ec = d["Ec"]
                shift = sc.interdot_coupling * np.sqrt(ec * self.dots[j]["Ec"]) * n_eff[j]
                shift = shift + ec * sum(self.cross[i, k] * n_eff[k] for k in range(len(self.dots)) if self.cross[i, k] != 0)
                mu_eff = mu[i] - shift
                gamma = sc.peak_width + sc.peak_broadening * 0.5 * (T[d["left"]] + T[d["right"]])
                frac = np.mod(mu_eff, ec)
                dist1 = np.where(mu_eff < 0, -mu_eff, np.minimum(frac, ec - frac))
                dist2 = np.where(mu_eff < 0, ec - mu_eff, np.maximum(frac, ec - frac))
                peaks = np.clip(gamma**2 / (gamma**2 + dist1**2) + gamma**2 / (gamma**2 + dist2**2), 0.0, 1.0)
                modulation = modulation * ((1.0 - kappa[i]) + kappa[i] * peaks)
            out[f"I_{rail_name}"] = sc.current_amplitude * g_series * modulation

        # 3) gate leakage (only if configured)
        for gate, conductance in sc.gate_leakage.items():
            upper, _, lower = cfg.SCREENING_GATES
            rails = [cfg.rail_of(gate)] if cfg.rail_of(gate) else {upper: ["u"], lower: ["d"]}.get(gate, list(cfg.RAILS))
            for r in rails:
                out[f"I_{r}"] = out[f"I_{r}"] + conductance * np.abs(V[self.gate_names.index(gate)])
        return out

    @staticmethod
    def _ground_state(mu1, mu2, ec1, ec2, em):
        """Hole numbers (N1, N2) minimising the constant-interaction energy.

        E = Ec1/2 N1(N1-1) + Ec2/2 N2(N2-1) + Em N1 N2 - mu1 N1 - mu2 N2
        (single dot: N jumps from n to n+1 at mu = n * Ec).
        """
        # continuous minimum as starting guess, then search the 5x5 neighbourhood
        det = ec1 * ec2 - em**2
        n1c = (ec2 * (mu1 + ec1 / 2) - em * (mu2 + ec2 / 2)) / det
        n2c = (ec1 * (mu2 + ec2 / 2) - em * (mu1 + ec1 / 2)) / det
        base1, base2 = np.floor(n1c), np.floor(n2c)
        best_e = np.full(np.shape(mu1), np.inf)
        best1 = np.zeros(np.shape(mu1))
        best2 = np.zeros(np.shape(mu1))
        for o1 in range(-2, 3):
            for o2 in range(-2, 3):
                n1 = np.clip(base1 + o1, 0, None)
                n2 = np.clip(base2 + o2, 0, None)
                e = 0.5 * ec1 * n1 * (n1 - 1) + 0.5 * ec2 * n2 * (n2 - 1) + em * n1 * n2 - mu1 * n1 - mu2 * n2
                better = e < best_e
                best_e = np.where(better, e, best_e)
                best1 = np.where(better, n1, best1)
                best2 = np.where(better, n2, best2)
        return best1, best2

    # ------------------------------------------------------ toolkit interface
    def current_voltages(self) -> np.ndarray:
        return np.array([self.device_parameter[g].value() for g in self.gate_names], dtype=float)

    def measurement_function(self, x_gate: str, x_range: float, x_points: int,
                             y_gate: Optional[str] = None, y_range: Optional[float] = None,
                             y_points: Optional[int] = None, channels: Optional[List[str]] = None,
                             **kwargs) -> xr.DataArray:
        """Scan around the present gate voltages; returns dims (channel, [y_gate], x_gate)."""
        v0 = self.current_voltages()
        x_points = int(x_points)
        ux = v0[self.gate_names.index(x_gate)] + np.linspace(-x_range / 2, x_range / 2, x_points)
        if y_gate is None:
            V = np.repeat(v0[:, None], x_points, axis=1)
            V[self.gate_names.index(x_gate)] = ux
            dims, coords = [x_gate], {x_gate: ux}
        else:
            y_points = int(y_points)
            uy = v0[self.gate_names.index(y_gate)] + np.linspace(-y_range / 2, y_range / 2, y_points)
            V = np.repeat(np.repeat(v0[:, None, None], y_points, axis=1), x_points, axis=2)
            V[self.gate_names.index(x_gate)] = ux[None, :]
            V[self.gate_names.index(y_gate)] = uy[:, None]
            dims, coords = [y_gate, x_gate], {y_gate: uy, x_gate: ux}

        res = self.evaluate(V)
        channels = channels or [f"I_{r}" for r in cfg.RAILS]
        data = np.stack([self._with_noise(res[c], c) for c in channels])
        return xr.DataArray(data, dims=["channel", *dims], coords={"channel": channels, **coords})

    def _with_noise(self, values: np.ndarray, channel: str) -> np.ndarray:
        if self.with_noise and channel.startswith("I_"):
            return values + self.rng.normal(0.0, self.sc.noise_level, np.shape(values))
        return values

    def get_one_single_point(self, channel: str = "I_d") -> float:
        """Single point acquisition of one channel at the present gate voltages."""
        res = self.evaluate(self.current_voltages())
        return float(self._with_noise(res[channel], channel))

    def get_ttf_measurement(self, x_gate: str, y_gate: str = None, channels: Union[List[str], None] = None,
                            additional_identifier: str = "", additional_keywords: Union[None, Dict] = None,
                            initial_parameter: Union[None, Dict[str, Any]] = None, relevant_device_parameter=None,
                            auto_save: bool = False, **kwargs) -> ttf.skeleton.Measurement:
        """1D (y_gate=None) or 2D scan measurement around the present operating point.

        Parameters of the returned measurement: x_range, x_points (and y_range, y_points).
        """
        channels = list(channels) if channels else [f"I_{r}" for r in cfg.RAILS]
        identifier = f"{x_gate}vs{y_gate}_{'_'.join(channels)}{additional_identifier}"
        if identifier not in self.measurement_instances:
            def measurement_function(x_range=0.5, x_points=101, y_range=0.5, y_points=101,
                                     _x=x_gate, _y=y_gate, _ch=tuple(channels), **kw):
                if _y is None:
                    return self.measurement_function(_x, x_range, x_points, channels=list(_ch))
                return self.measurement_function(_x, x_range, x_points, _y, y_range, y_points, channels=list(_ch))

            m = ttf.skeleton.MeasureFunction(
                name=identifier,
                parameter={"x_range": 0.5, "x_points": 101, **({} if y_gate is None else {"y_range": 0.5, "y_points": 101})},
                device_parameter=self.device_parameter,
                relevant_device_parameter=relevant_device_parameter,
                save_path=ttf.DATA_PATH,
                cachelogic=ttf.skeleton.CACHELOGICS["only_same_parameter"],
                auto_save=auto_save,
                measurement_function=measurement_function,
            )
            m.x_gate = self.device_parameter[x_gate]
            m.y_gate = self.device_parameter[y_gate] if y_gate is not None else None
            m.input_channels = channels
            if initial_parameter is not None:
                m.update_params(initial_parameter)
            self.measurement_instances[identifier] = m
        return self.measurement_instances[identifier]
