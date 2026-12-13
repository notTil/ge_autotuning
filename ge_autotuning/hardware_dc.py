"""DC setup: QDAC-II (gates), QSwitch (relays), MFLI (current of one rail at a time).

Wiring (as in the 4 K dipper): carrier pin n = QSwitch line n = QDAC channel n.
QSwitch taps of a line: 0 = ground, 9 = QDAC, 1..8 = breakouts (BNC). The relays are in one
of these states:

    every gate line                -> QDAC (tap 9), always
    ohmics, unbonded pins          -> ground (tap 0)
    MFLI on rail r (or on no rail) -> input ohmic of r  -> breakout of the MFLI current input
                                      output ohmic of r -> breakout of the MFLI output
    (setup check: the MFLI on any two ohmics, connect_mfli((input, output)))

Gates never leave the QDAC, so connecting the MFLI to other ohmics never touches a gate.
Switching: MFLI output off, open the relays that change, then close the new ones (the
driver alone closes before it opens), read the relays back, MFLI output on again.
The relays are also read back before every gate-current reading; if they differ from the
state set here, the MFLI output goes off and everything stops.

    logical gate (config)  ->  bond-map names  ->  pin = QSwitch line = QDAC channel
    "UT"                   ->  UT1, UT2            (two top gates, always set together)
    "SU"                   ->  US1, US2            (two pads of one electrode)
    "UP1"                  ->  UP1
    rail "u"               ->  MFLI input UO1, MFLI output UO2

Start (connect_dc): opens the instruments and switches nothing. Then
  - all 24 QDAC channels at 0 V -> the session asks, then DCSetup.initialise()
  - channels not at 0 V (e.g. kernel restart during the tuning) and the relays are in one of
    the states above -> that state is taken over as it is
  - otherwise: error, nothing is switched.
Running cell 1 again reuses the open instruments of this Python kernel.

Drivers: QDac2 and MFLI (older versions: Lockin) from the SQUAD package qcdrivers, QSwitch from qcodes_contrib_drivers.
"""

import cmath
import itertools
import math
import time
from typing import Dict, List, Optional, Set, Tuple

from . import config as cfg
from .instruments import GateSource, Instruments, Readout

GROUND, QDAC = 0, 9      # QSwitch taps
N_LINES = 24
ZERO_V = 1e-6            # |V| at or below this counts as 0 V for the start checks
ADC_CURRENT = 1          # MFLI demods[0].adcselect: 0 = Sig In 1 (voltage), 1 = Curr In 1 (current)
MFLI_ON_WAIT = 0.3       # s after the MFLI output is switched on

_SETUP = None            # DCSetup of this kernel (cell re-run: the instruments are open already)


# =============================================================================
# wiring of one sample (config.SAMPLES), checked before any hardware access
# =============================================================================
class Wiring:
    def __init__(self, sample: str):
        if sample not in cfg.SAMPLES:
            raise ValueError(f"config.SAMPLE = {sample!r} is not in config.SAMPLES ({list(cfg.SAMPLES)}).")
        spec = cfg.SAMPLES[sample]
        where = f"config.SAMPLES[{sample!r}]"
        self.sample, self.description = sample, spec.get("description", "")
        self.hardware = dict(spec["hardware"])

        pins = spec.get("pins")
        if not pins:
            raise ValueError(f"{where}['pins'] is empty: enter the bond map of this sample.")
        bad = {n: p for n, p in pins.items() if type(p) is not int or not 1 <= p <= N_LINES}
        if bad:
            raise ValueError(f"{where}['pins']: pins must be integers 1..{N_LINES}: {bad}")
        if len(set(pins.values())) != len(pins):
            raise ValueError(f"{where}['pins']: two names on the same pin.")
        self.pins: Dict[str, int] = dict(pins)

        # logical gates -> bond-map names
        self.members = {g: list(spec.get("gate_pins", {}).get(g, [g])) for g in cfg.GATE_NAMES}
        unknown = {g: [n for n in ns if n not in pins] for g, ns in self.members.items()}
        unknown = {g: ns for g, ns in unknown.items() if ns}
        if unknown:
            raise ValueError(f"{where}: no pin for {unknown}. Known names: {sorted(pins)}. "
                             f"Fix 'gate_pins' or 'pins'.")

        # ohmics: rail -> (MFLI input, MFLI output)
        self.ohmics: Dict[str, Tuple[str, str]] = {}
        for rail in cfg.RAILS:
            pair = tuple(spec.get("ohmics", {}).get(rail, ()))
            if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= set(pins):
                raise ValueError(f"{where}['ohmics'][{rail!r}] must be two different names of 'pins', got {pair}.")
            self.ohmics[rail] = pair

        # ohmics for the current BETWEEN the rails (isolation check): (MFLI input, MFLI output).
        # Default: first ohmic of the first rail, second ohmic of the second rail.
        (a_in, _), (_, b_out) = list(self.ohmics.values())[:2]
        cross = tuple(spec.get("cross_pair") or (a_in, b_out))
        if len(cross) != 2 or cross[0] == cross[1] or not set(cross) <= set(self.ohmic_names):
            raise ValueError(f"{where}['cross_pair'] must be two different ohmics {self.ohmic_names}, got {cross}.")
        self.cross_pair: Tuple[str, str] = cross

        used = [n for ns in self.members.values() for n in ns] + [n for p in self.ohmics.values() for n in p]
        twice = sorted({n for n in used if used.count(n) > 1})
        if twice:
            raise ValueError(f"{where}: names used twice (two logical gates, or gate and ohmic): {twice}")
        self.unused = sorted(set(pins) - set(used))          # bonded, but grounded (no role here)
        self.gate_lines = sorted(pins[n] for ns in self.members.values() for n in ns)

        # gates locked at 0 V (e.g. shorted lines): every other value is refused by DCGates.set
        self.fixed_zero = list(spec.get("fixed_zero", []))
        if set(self.fixed_zero) - set(cfg.GATE_NAMES):
            raise ValueError(f"{where}['fixed_zero']: unknown gates {sorted(set(self.fixed_zero) - set(cfg.GATE_NAMES))}")

        # hard voltage limit of every logical gate
        limits = spec["max_voltage"]
        self.max_voltage = {g: float(limits["screening" if g in cfg.SCREENING_GATES else "rail"])
                            for g in cfg.GATE_NAMES}
        for g, limit in self.max_voltage.items():
            lo, hi = cfg.bounds_of(g)
            if max(abs(lo), abs(hi)) > limit:
                print(f"WARNING: bounds of {g} ({lo:+.2f}, {hi:+.2f}) V exceed max_voltage {limit:g} V "
                      f"of {where}; values beyond it are refused.")

        # MFLI breakouts
        hw = self.hardware
        breakouts = [hw["mfli_input_breakout"], hw["mfli_output_breakout"]]
        if any(type(b) is not int or not 1 <= b <= 8 for b in breakouts) or breakouts[0] == breakouts[1]:
            raise ValueError(f"MFLI breakouts must be two different integers 1..8, got {breakouts}.")

    @property
    def ohmic_names(self) -> List[str]:
        return [n for pair in self.ohmics.values() for n in pair]

    def relay_plan(self, pair: Optional[Tuple[str, str]]) -> Set[Tuple[int, int]]:
        """Closed relays (line, tap) of all 24 lines with the MFLI on the ohmics `pair` =
        (input, output), None: on no ohmics."""
        taps = {line: GROUND for line in range(1, N_LINES + 1)}
        for line in self.gate_lines:
            taps[line] = QDAC
        if pair is not None:
            inp, out = pair
            if inp == out or not {inp, out} <= set(self.ohmic_names):
                raise ValueError(f"The MFLI can only be connected to two different ohmics {self.ohmic_names}, "
                                 f"got {pair}.")
            taps[self.pins[inp]] = self.hardware["mfli_input_breakout"]
            taps[self.pins[out]] = self.hardware["mfli_output_breakout"]
        return set(taps.items())

    def tap_name(self, tap: int) -> str:
        if tap == GROUND:
            return "ground"
        if tap == QDAC:
            return "QDAC"
        role = {self.hardware["mfli_input_breakout"]: "MFLI input",
                self.hardware["mfli_output_breakout"]: "MFLI output"}.get(tap, "?")
        return f"breakout {tap} ({role})"


# =============================================================================
# the instruments and the relay state
# =============================================================================
class DCSetup:
    """QDAC, QSwitch, MFLI of one sample. `pair`: the ohmics (input, output) on the MFLI,
    `routed`: the rail of that pair. `ready`: relays and MFLI were set by initialise() (or
    taken over) and are as expected."""

    def __init__(self, wiring: Wiring, qdac, qswitch, mfli):
        self.wiring, self.qdac, self.qswitch, self.mfli = wiring, qdac, qswitch, mfli
        self.ready = False
        self.pair: Optional[Tuple[str, str]] = None

    @property
    def routed(self) -> Optional[str]:
        return next((r for r, p in self.wiring.ohmics.items() if p == self.pair), None)

    # ---- low level -----------------------------------------------------------
    def channel(self, line: int):
        return getattr(self.qdac, f"ch{line:02d}")

    def read_line_currents(self, lines: List[int]) -> Dict[int, float]:
        """QDAC currents (A) of several lines with ONE query ("read? (@1,2,...)", all channels
        measure in parallel); one query per channel if that fails."""
        lines = sorted(set(lines))
        try:
            reply = self.qdac.ask("read? (@" + ",".join(str(n) for n in lines) + ")")
            values = [float(x) for x in str(reply).split(",")]
            if len(values) == len(lines):
                return dict(zip(lines, values))
        except Exception:
            pass
        return {n: float(self.channel(n).read_current_A()) for n in lines}

    def record_line_currents(self, lines: List[int], n_samples: int, aperture_s: float,
                             timeout_s: Optional[float] = None, attempts: int = 3) -> Tuple[Dict[int, List[float]], dict]:
        """Current time traces (A) of several QDAC lines, recorded simultaneously: every channel
        is armed for n_samples consecutive measurements of aperture_s each, and ONE internal
        trigger starts all of them. Reads only: no voltage and no relay is changed.
        Plain SCPI (QDAC-II manual, SENSe subsystem): each channel is aborted, configured, given
        its trigger source and then armed (INIT). The buffers are read only after every channel
        has finished, one channel after the other, and every reply is checked (a long serial
        reply can lose characters: then the whole recording is repeated, up to `attempts` times).
        Afterwards every channel is back at single readings with its previous integration time.
        Returns ({line: samples}, info); info["simultaneous"] = False if the trigger did not start
        the channels and they had to be started one after the other."""
        q = self.qdac
        lines = sorted(set(lines))
        duration = n_samples * aperture_s
        timeout_s = timeout_s if timeout_s is not None else 3 * duration + 10.0
        info = {"simultaneous": True, "attempts": 0, "corrupt_replies": 0}
        info["errors_before"] = str(q.ask("syst:err:all?"))   # empties the error queue
        old_nplc = {}
        for n in lines:
            try:
                old_nplc[n] = max(1, int(round(float(q.ask(f"sens{n}:nplc?")))))
            except Exception:
                old_nplc[n] = 1
        trigger = q.allocate_trigger()

        def arm(n: int, source: str):
            for cmd in (f"sens{n}:abor", f"sens{n}:rang {cfg.QDAC_CURRENT_RANGE}", f"sens{n}:aper {aperture_s}",
                        f"sens{n}:coun {n_samples}", f"sens{n}:del 0", f"sens{n}:trig:sour {source}",
                        f"sens{n}:init:cont off", f"sens{n}:init"):
                q.write(cmd)

        def wait_done(deadline: float) -> Dict[int, int]:
            """Short queries only, until every buffer holds n_samples (or the deadline)."""
            time.sleep(min(duration, max(0.0, deadline - time.monotonic())))
            while True:
                counts = {n: int(float(q.ask(f"sens{n}:data:poin?"))) for n in lines}
                if all(c >= n_samples for c in counts.values()) or time.monotonic() > deadline:
                    return counts
                time.sleep(0.2)

        def read_buffer(n: int) -> Optional[List[float]]:
            """The whole buffer of channel n; None if the reply is damaged."""
            tokens = [x.strip() for x in str(q.ask(f"sens{n}:data:rem?")).split(",")]
            try:
                values = [float(x) for x in tokens if x]
            except ValueError:
                return None
            return values if len(values) == n_samples else None

        def record_once() -> Optional[Dict[int, List[float]]]:
            for n in lines:
                arm(n, f"int{trigger.value}")
            errors = str(q.ask("syst:err:all?"))
            if not errors.startswith("0"):
                raise RuntimeError(f"QDAC refused the current recording setup: {errors}")
            t0 = time.monotonic()
            q.write(f"tint {trigger.value}")                   # starts every channel at once
            counts = wait_done(t0 + min(timeout_s, 2 * duration + 2.0))
            if not any(counts.values()):                        # the trigger did not start them
                info["simultaneous"] = False
                for n in lines:
                    arm(n, "imm")                               # immediate: INIT starts at once
                t0 = time.monotonic()
                counts = wait_done(t0 + timeout_s)
            info["wall_time_s"] = time.monotonic() - t0
            if not all(c >= n_samples for c in counts.values()):
                raise RuntimeError("QDAC current recording incomplete: "
                                   + ", ".join(f"line {n}: {c}/{n_samples}" for n, c in counts.items())
                                   + f". QDAC errors: {q.ask('syst:err:all?')}")
            data = {}
            for n in lines:
                values = read_buffer(n)
                if values is None:
                    info["corrupt_replies"] += 1
                    print(f"  reply of line {n} damaged (serial), the recording is repeated")
                    for m in lines:
                        q.write(f"sens{m}:abor")
                    return None
                data[n] = values
            return data

        try:
            data = None
            while data is None:
                if info["attempts"] >= attempts:
                    raise RuntimeError(f"QDAC current recording: replies damaged in {attempts} attempts. "
                                       f"Try fewer samples (config.GATE_NOISE_SAMPLES).")
                info["attempts"] += 1
                data = record_once()
        finally:
            for n in lines:                                     # back to single readings
                for cmd in (f"sens{n}:abor", f"sens{n}:trig:sour imm", f"sens{n}:coun 1", f"sens{n}:nplc {old_nplc[n]}"):
                    q.write(cmd)
            q.free_trigger(trigger)
        info["errors"] = str(q.ask("syst:err:all?"))
        return data, info

    def closed_relays(self) -> Set[Tuple[int, int]]:
        return set(map(tuple, self.qswitch.closed_relays()))

    def channels_not_at_zero(self) -> Dict[int, float]:
        values = {n: float(self.channel(n).dc_constant_V()) for n in range(1, N_LINES + 1)}
        return {n: v for n, v in values.items() if not abs(v) <= ZERO_V}     # NaN counts as not 0

    def _fail(self, text: str):
        self.ready = False
        self.mfli.on(False)
        raise RuntimeError(text + " The MFLI output was switched off. Check the QSwitch, then run cell 1 again.")

    def check_relays(self):
        """Raise (MFLI output off) unless the relays are in the state set by this code."""
        if not self.ready:
            raise RuntimeError("DC setup not initialised (or stopped after an error): run cell 1 again.")
        expected, actual = self.wiring.relay_plan(self.pair), self.closed_relays()
        if actual != expected:
            self._fail(f"QSwitch state mismatch: closed but not expected {sorted(actual - expected)}, "
                       f"expected but open {sorted(expected - actual)}.")

    def _switch_to(self, target: Set[Tuple[int, int]], make_before_break: bool = False):
        """Break before make: open what changes, then close the new relays, then read back.
        make_before_break (grounding): close the new relays first, then open the old ones, so
        no line is floating in between (the QDAC channels are at 0 V then)."""
        actual = self.closed_relays()
        self.qswitch.closed_relays(sorted(actual | target if make_before_break else actual & target))
        self.qswitch.closed_relays(sorted(target))
        if self.closed_relays() != target:
            self._fail(f"QSwitch did not reach the planned state {sorted(target)}.")

    # ---- start / routing / end -----------------------------------------------
    def initialise_plan(self) -> List[str]:
        """What initialise() does (for the question before it)."""
        hw = self.wiring.hardware
        return ["QSwitch: every gate line to the QDAC (all channels are at 0 V), ohmics and "
                "unbonded pins to ground (old relays open before new ones close)",
                f"MFLI: output off; {cfg.MFLI_FREQUENCY:g} Hz, amplitude {cfg.MFLI_AMPLITUDE * 1e6:g} uV, "
                f"time constant {cfg.MFLI_TIME_CONSTANT * 1e3:g} ms (order {cfg.MFLI_FILTER_ORDER}), "
                f"current input range {cfg.MFLI_CURRENT_RANGE * 1e9:g} nA. Connected to ohmics later, "
                f"after a question (breakouts {hw['mfli_input_breakout']} input / {hw['mfli_output_breakout']} output)",
                f"QDAC: current measurement range {cfg.QDAC_CURRENT_RANGE!r} on all channels"]

    def initialise(self):
        """From all QDAC channels at 0 V: gate lines on the QDAC, the rest grounded, MFLI set up
        with its output off and connected to no ohmics."""
        self.ready = False
        self.mfli.on(False)
        nonzero = self.channels_not_at_zero()
        if nonzero:
            raise RuntimeError("QDAC channels not at 0 V: " + channel_list(nonzero)
                               + ". Ramp them to 0 V before initialising.")
        hw = self.wiring.hardware
        self.qswitch.error_indicator("on")
        self.qswitch.auto_save("off")
        self.qswitch.arrange(lines=dict(self.wiring.pins),
                             breakouts={"mfli_curr": hw["mfli_input_breakout"], "mfli_out": hw["mfli_output_breakout"]})
        self._switch_to(self.wiring.relay_plan(None))
        self.pair = None
        for n in range(1, N_LINES + 1):
            self.channel(n).measurement_range(cfg.QDAC_CURRENT_RANGE)
        m = self.mfli
        m.frequency(cfg.MFLI_FREQUENCY)
        m.demods[0].adcselect(ADC_CURRENT)
        m.order(cfg.MFLI_FILTER_ORDER)
        m.tc(cfg.MFLI_TIME_CONSTANT)
        m.sinc(cfg.MFLI_SINC)
        m.amplitude(cfg.MFLI_AMPLITUDE)
        m.currin_range(cfg.MFLI_CURRENT_RANGE)
        self.ready = True

    # ---- diagnosis: every line on the QDAC --------------------------------------
    def all_lines_to_qdac(self):
        """Diagnosis: EVERY one of the 24 lines (ohmics and unbonded pins too) on the QDAC at 0 V,
        so that the QDAC measures the current of every line; MFLI output off and on no line.
        Ground relays open only after the QDAC relays are closed (no line floats).
        Afterwards: restore_relays(). Nothing else of this code works in this state (ready False)."""
        nonzero = self.channels_not_at_zero()
        if nonzero:
            raise RuntimeError("QDAC channels not at 0 V: " + channel_list(nonzero) + ". Every line must be at 0 V.")
        self.mfli.on(False)
        self.ready = False
        self._switch_to({(line, QDAC) for line in range(1, N_LINES + 1)}, make_before_break=True)
        self.pair = None

    def connect_mfli_lines(self, inp: Optional[int], out: Optional[int]):
        """Diagnosis: MFLI current input on line `inp`, MFLI output on line `out` (any two lines,
        not only the configured ohmics); every other line as usual (gate lines on the QDAC at 0 V,
        the rest grounded). None, None: MFLI on no line. MFLI output off while switching, new relays
        close before old ones open (a gate line goes QDAC 0 V -> MFLI input ~0 V without floating),
        output on afterwards. Afterwards: restore_relays(). Nothing else of this code works meanwhile."""
        lines = [x for x in (inp, out) if x is not None]
        if len(lines) == 1 or (len(lines) == 2 and inp == out) or any(not 1 <= x <= N_LINES for x in lines):
            raise ValueError(f"Two different lines 1..{N_LINES} (or None, None) needed, got {inp}, {out}.")
        at_v = {n: v for n, v in self.channels_not_at_zero().items() if n in self.wiring.gate_lines}
        if at_v:
            raise RuntimeError("Gate lines not at 0 V: " + channel_list(at_v) + ". Every gate must be at 0 V.")
        hw = self.wiring.hardware
        taps = dict(self.wiring.relay_plan(None))
        if lines:
            taps[inp], taps[out] = hw["mfli_input_breakout"], hw["mfli_output_breakout"]
        self.mfli.on(False)
        self.ready = False
        self._switch_to(set(taps.items()), make_before_break=True)
        self.pair = None
        if lines:
            time.sleep(MFLI_ON_WAIT)
            self.mfli.on(True)
            time.sleep(MFLI_ON_WAIT)

    def restore_relays(self):
        """Back from all_lines_to_qdac(): gate lines on the QDAC, ohmics and unused pins grounded
        (ground relays close before the QDAC relays open), MFLI on no ohmics, setup ready."""
        nonzero = self.channels_not_at_zero()
        if nonzero:
            raise RuntimeError("QDAC channels not at 0 V: " + channel_list(nonzero) + ". Set them to 0 V first.")
        self.mfli.on(False)
        self._switch_to(self.wiring.relay_plan(None), make_before_break=True)
        self.pair = None
        self.ready = True

    def connect_mfli(self, pair: Optional[Tuple[str, str]]):
        """MFLI to the ohmics `pair` = (input, output), None: to no ohmics (output stays off).
        The gates stay on the QDAC."""
        self.wiring.relay_plan(pair)                 # raises for anything but two ohmics
        self.check_relays()
        self.mfli.on(False)
        self.ready = False
        self._switch_to(self.wiring.relay_plan(pair))
        self.pair = None if pair is None else tuple(pair)
        if pair is not None:
            self.mfli.on(True)
            time.sleep(MFLI_ON_WAIT)
        self.ready = True

    def route(self, rail: Optional[str]):
        """MFLI to the ohmics of `rail` (None: to no ohmics)."""
        self.connect_mfli(None if rail is None else self.wiring.ohmics[rail])

    def read_mfli(self) -> complex:
        """One MFLI reading as complex current X + iY (A), P in degrees. Not scaled or sign-corrected."""
        return float(self.mfli.R()) * cmath.exp(1j * math.radians(float(self.mfli.P())))

    def _known_state(self) -> Tuple[bool, Optional[Tuple[str, str]]]:
        """(True, pair) if the present relays are in a state of this code, else (False, None)."""
        actual = self.closed_relays()
        for pair in [None, *itertools.permutations(self.wiring.ohmic_names, 2)]:
            if actual == self.wiring.relay_plan(pair):
                return True, pair
        return False, None

    def relay_state(self) -> str:
        """Description of the present relays. Reads only."""
        known, pair = self._known_state()
        if known:
            return ("gates on the QDAC, MFLI on no ohmics" if pair is None
                    else f"gates on the QDAC, MFLI on {pair[0]} (input) / {pair[1]} (output)")
        actual = self.closed_relays()
        if actual == {(line, GROUND) for line in range(1, N_LINES + 1)}:
            return "all 24 lines grounded (e.g. after switching on; initialise connects the gates)"
        not_ground = ", ".join(f"line {n} -> {self.wiring.tap_name(t)}" for n, t in sorted(actual) if t != GROUND)
        return f"not a state of this code; not grounded: {not_ground or 'none'}"

    def take_over(self) -> Optional[str]:
        """If the closed relays are in one of the states of this code, take that state over
        (nothing is switched). Returns its description, or None."""
        known, pair = self._known_state()
        if not known:
            return None
        self.pair, self.ready = pair, True
        return self.relay_state()

    def close(self):
        """Close the connections (nothing is switched), e.g. so another Python process can open them."""
        global _SETUP
        for instrument in (self.mfli, self.qswitch, self.qdac):
            instrument.close()
        self.ready = False
        if _SETUP is self:
            _SETUP = None

    def shutdown_plan(self) -> List[str]:
        """What shutdown() does (for the question before it)."""
        return ["MFLI: output off",
                f"QSwitch: all {N_LINES} lines to ground (ground relays close first, then the QDAC and "
                f"MFLI relays open; read back afterwards)",
                "instruments closed: afterwards the sample can be unplugged; to measure again run cell 1"]

    def shutdown(self):
        """End of the day: MFLI output off, every line grounded, instruments closed.
        The gates must be at 0 V already (cell Z); no gate voltage is changed here."""
        at_v = {n: v for n, v in self.channels_not_at_zero().items() if n in self.wiring.gate_lines}
        if at_v:
            raise RuntimeError("Gate lines not at 0 V: " + channel_list(at_v) + ". Run cell Z first.")
        self.mfli.on(False)
        self.ready = False
        self.pair = None
        self._switch_to({(line, GROUND) for line in range(1, N_LINES + 1)}, make_before_break=True)
        self.close()
        print(f"MFLI output off, all {N_LINES} lines grounded (read back), instruments closed. "
              f"The sample can be unplugged.")

    def print_mapping(self):
        w = self.wiring
        name_of = {p: n for n, p in w.pins.items()}
        gate_of = {n: g for g, ns in w.members.items() for n in ns}
        taps = dict(w.relay_plan(self.pair))
        print("pin  name  gate  QSwitch")
        for line in range(1, N_LINES + 1):
            name = name_of.get(line, "-")
            print(f"{line:3d}  {name:4s}  {gate_of.get(name, ''):4s}  {w.tap_name(taps[line])}")
        for rail, (inp, out) in w.ohmics.items():
            print(f"{rail}-rail: MFLI input {inp} (pin {w.pins[inp]}), output {out} (pin {w.pins[out]})")
        if w.unused:
            print(f"bonded, but no role here (grounded): {w.unused}")


def channel_list(values: Dict[int, float]) -> str:
    return ", ".join(f"ch{n:02d} {v:+.4f} V" for n, v in values.items())


# =============================================================================
# gates
# =============================================================================
class DCGates(GateSource):
    """Logical gates on the QDAC; the bond-map names of one gate are set together."""

    setup_title = "Initialise the DC setup (all QDAC channels are at 0 V)"

    def __init__(self, setup: DCSetup):
        self.setup = setup
        self.names = list(cfg.GATE_NAMES)

    def _channels(self, gate: str):
        w = self.setup.wiring
        return [(n, self.setup.channel(w.pins[n])) for n in w.members[gate]]

    def get(self, gate: str) -> float:
        values = [(n, float(ch.dc_constant_V())) for n, ch in self._channels(gate)]
        if max(v for _, v in values) - min(v for _, v in values) > 1e-3:
            print(f"WARNING: the lines of {gate} are at different voltages: "
                  + ", ".join(f"{n} {v:+.4f} V" for n, v in values))
        return values[0][1]

    def set(self, gate: str, value: float):
        if not self.setup.ready:
            raise RuntimeError("DC setup not initialised (or stopped after an error): run cell 1 again.")
        if gate in self.setup.wiring.fixed_zero and abs(value) > 1e-9:
            raise ValueError(f"{gate}: {value!r} V refused, this gate is locked at 0 V for this sample "
                             f"(config.SAMPLES[...]['fixed_zero']: shorted lines).")
        limit = self.setup.wiring.max_voltage[gate]
        if not math.isfinite(value) or abs(value) > limit:
            raise ValueError(f"{gate}: {value!r} V refused, |V| must stay within {limit:g} V "
                             f"(config.SAMPLES[...]['max_voltage']).")
        for _, ch in self._channels(gate):
            ch.dc_constant_V(float(value))

    def gate_currents(self, gates: Optional[List[str]] = None) -> Dict[str, float]:
        """Sum of the QDAC currents of the lines of each gate (A). Checks the relays first."""
        self.setup.check_relays()
        w = self.setup.wiring
        gates = gates or self.names
        lines = {g: [w.pins[n] for n in w.members[g]] for g in gates}
        currents = self.setup.read_line_currents([n for ns in lines.values() for n in ns])
        return {g: sum(currents[n] for n in ns) for g, ns in lines.items()}

    # ---- start (called by the session, after a question) ---------------------
    def setup_problems(self) -> List[str]:
        """What initialise() will do if the setup is not ready yet (else [])."""
        return [] if self.setup.ready else self.setup.initialise_plan()

    def fix_setup(self):
        self.setup.initialise()
        self.setup.print_mapping()

    def describe(self) -> str:
        w = self.setup.wiring
        return "QDAC-II via QSwitch: " + ", ".join(
            f"{g}=" + "+".join(f"{n}({w.pins[n]})" for n in ns) for g, ns in w.members.items())


# =============================================================================
# readout: MFLI on the ohmics of one rail
# =============================================================================
class DCReadout(Readout):
    needs_routing = True

    def __init__(self, setup: DCSetup):
        self.setup = setup

    @property
    def routed(self) -> Optional[str]:
        return self.setup.routed

    def route_description(self, rail: str) -> List[str]:
        w, hw = self.setup.wiring, self.setup.wiring.hardware
        out = []
        for r, (a, b) in w.ohmics.items():
            if r != rail:
                out.append(f"{r}-rail ohmics {a} (pin {w.pins[a]}), {b} (pin {w.pins[b]}) -> ground")
        inp, op = w.ohmics[rail]
        out.append(f"{inp} (pin {w.pins[inp]}) -> MFLI current input (breakout {hw['mfli_input_breakout']})")
        out.append(f"{op} (pin {w.pins[op]}) -> MFLI output (breakout {hw['mfli_output_breakout']}), "
                   f"MFLI output on afterwards ({cfg.MFLI_AMPLITUDE * 1e6:g} uV)")
        out.append("(MFLI output off while switching; old relays open before new ones close)")
        return out

    def route(self, rail: str):
        self.setup.route(rail)

    # isolation check: MFLI input on an ohmic of one rail, output on an ohmic of the other rail
    # (Wiring.cross_pair), the two remaining ohmics grounded. Current only flows if the rails connect.
    def _cross_pair(self) -> Tuple[str, str]:
        return self.setup.wiring.cross_pair      # config SAMPLES[...]["cross_pair"] or the default

    def cross_description(self) -> List[str]:
        w, hw = self.setup.wiring, self.setup.wiring.hardware
        inp, op = self._cross_pair()
        rest = [n for n in w.ohmic_names if n not in (inp, op)]
        return ([f"{n} (pin {w.pins[n]}) -> ground" for n in rest]
                + [f"{inp} (pin {w.pins[inp]}) -> MFLI current input (breakout {hw['mfli_input_breakout']})",
                   f"{op} (pin {w.pins[op]}) -> MFLI output (breakout {hw['mfli_output_breakout']}), "
                   f"MFLI output on afterwards ({cfg.MFLI_AMPLITUDE * 1e6:g} uV): current only if the rails connect",
                   "(MFLI output off while switching; old relays open before new ones close)"])

    @property
    def cross_connected(self) -> bool:
        return self.setup.pair == self._cross_pair()

    def connect_cross(self):
        self.setup.connect_mfli(self._cross_pair())

    def read_cross(self) -> float:
        if not self.cross_connected:
            raise RuntimeError("The MFLI is not connected between the rails.")
        if not self.setup.ready:
            raise RuntimeError("DC setup not initialised (or stopped after an error): run cell 1 again.")
        z = self.setup.read_mfli()
        value = abs(z) if cfg.MFLI_QUANTITY == "r" else z.real
        return cfg.CURRENT_SIGN * value * cfg.TO_AMPERE

    def read(self, rail: str) -> float:
        if rail != self.routed:
            raise RuntimeError(f"The MFLI is connected to the {self.routed}-rail, not to the {rail}-rail.")
        if not self.setup.ready:
            raise RuntimeError("DC setup not initialised (or stopped after an error): run cell 1 again.")
        z = self.setup.read_mfli()
        value = abs(z) if cfg.MFLI_QUANTITY == "r" else z.real
        return cfg.CURRENT_SIGN * value * cfg.TO_AMPERE

    def describe(self) -> str:
        return f"MFLI ({cfg.MFLI_QUANTITY.upper()}) via QSwitch, connected to: {self.routed or 'no rail'}"


# =============================================================================
# connect
# =============================================================================
def _open_instruments(hw: dict):
    try:
        from qcdrivers.qdevil.qdac2 import QDac2
        try:
            from qcdrivers.zurich import MFLI as Lockin      # qcdrivers >= 0.6
        except ImportError:
            from qcdrivers.squad.helpers import Lockin       # older qcdrivers (dipper PC)
        from qcodes_contrib_drivers.drivers.QDevil import QSwitch
    except ImportError as e:
        raise ImportError(f"Instrument driver missing ({e}). The DC setup needs the packages "
                          "qcdrivers (QDac2, MFLI) and qcodes_contrib_drivers (QSwitch): "
                          "pip install -r requirements.txt") from None
    opened = []
    try:
        qdac_kwargs = {"visalib": hw["qdac_visalib"]} if hw.get("qdac_visalib") else {}
        qdac = QDac2(name="qdac", address=hw["qdac_address"], **qdac_kwargs)
        opened.append(qdac)
        qswitch = QSwitch.QSwitch("qswitch", visalib=hw.get("qswitch_visalib"), address=hw["qswitch_address"])
        opened.append(qswitch)
        mfli = Lockin(name="mfli", address=hw["mfli_host"], serial=hw["mfli_serial"])
        opened.append(mfli)
    except BaseException:
        for instrument in reversed(opened):
            instrument.close()
        raise
    return qdac, qswitch, mfli


def open_setup(sample: str) -> DCSetup:
    """Open (or reuse) the instruments for `sample`. Switches nothing."""
    global _SETUP
    wiring = Wiring(sample)                        # all config checks before any hardware access
    if _SETUP is not None and _SETUP.wiring.sample != sample:
        raise RuntimeError(f"Sample {_SETUP.wiring.sample} is connected in this Python kernel. "
                           f"Run cell Z (ramp down, ground, close), or close() it, then connect {sample}.")
    if _SETUP is None:
        _SETUP = DCSetup(wiring, *_open_instruments(wiring.hardware))
    else:
        print("Instruments already open in this kernel: reused.")
        _SETUP.wiring = wiring                     # config may have been edited
        if _SETUP.ready:
            _SETUP.check_relays()
    setup = _SETUP

    if not setup.ready:
        nonzero = setup.channels_not_at_zero()
        if nonzero:
            taken = setup.take_over()
            if taken is None:
                raise RuntimeError("QDAC channels not at 0 V (" + channel_list(nonzero) + ") and the QSwitch "
                                   "relays are in no state of this code. Nothing was switched. Ramp these "
                                   "channels to 0 V (QDAC) and run cell 1 again.")
            print(f"QSwitch relays taken over as they are ({taken}); nothing switched. "
                  f"Channels not at 0 V: {sorted(nonzero)}. MFLI settings and output left as they are.")
        # all at 0 V: the session asks, then initialise() (DCGates.setup_problems / fix_setup)
    return setup


def connect_dc(sample: str) -> Instruments:
    """Instruments for the tuning session. Switches nothing."""
    setup = open_setup(sample)
    wiring = setup.wiring
    gates, readout = DCGates(setup), DCReadout(setup)
    print(f"Sample {sample} ({wiring.description})")
    print("  " + gates.describe())
    for r, (inp, out) in wiring.ohmics.items():
        print(f"  {r}-rail: MFLI input {inp} (pin {wiring.pins[inp]}), output {out} (pin {wiring.pins[out]})")
    if wiring.unused:
        print(f"  bonded, but no role here (grounded): {wiring.unused}")
    print("  " + readout.describe())
    return Instruments(name="dc", gates=gates, readout=readout, backend=setup)
