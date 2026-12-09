"""Steps A-C: start state, gate leakage test, turn-on of both rails, pinch-off of every rail gate.

A   start_state(s)     read voltages; gate current offsets (if all gates are at 0 V) and gate currents;
                       ask for and set the screening voltages; isolation check of the rails (current
                       between them; if connected: ISOLATION_GATE towards depletion until isolated);
                       read both rail currents (noise only if a rail is closed)
A2  leakage test:      a gate current above GATE_LEAK_LIMIT is read again for LEAK_RECHECK_TIME
                       (charging currents decay); only a current that stays above it is a leak.
A2  leakage_test(s)    every gate alone over LEAK_TEST_RANGE while its own current is measured (QDAC);
                       without gate current measurement: the rail currents (needs closed rails)
B   find_turn_on(s)    per rail:
                         rail conducts at the start (always-on sample): all rail gates together towards
                         depletion until I < TARGET_CURRENT -> turn-on; noise right behind it (closed rail)
                         rail closed at the start: accumulate with the toolkit's ScaledAccumulationTuner
                       then the hysteresis loop (turn-on -> turn-on + OVERDRIVE -> closed -> turn-on),
                       which also conditions the rail before step C
C   pinch_off_all(s)   rail at turn-on + OVERDRIVE, every rail gate alone (not the top gates) towards
                       depletion until the current is gone

Results go to s.progress["gate_current_offsets"], ["screening"], ["leakage"], ["turn_on"], ["noise"], ["hysteresis"], ["pinch_off"].
Step C also stores the accumulation history ("accumulation_at_pinch_off"): a later step that
accumulates a gate further is reported, because trapped charge can shift turn-on and pinch-offs.
"""

from typing import Dict, List, Tuple

import numpy as np

import tuning_toolkit as tt
import tuning_toolkit.framework as ttf

from . import config as cfg
from .safety import GateChangeRejected
from .session import Session
from .toolkit_adapters import guard_accumulation, guard_pinch_off, to_physical, watch_tuner


# =============================================================================
# A. start state
# =============================================================================
def start_state(s: Session):
    with s.step("A. start state"):
        s.print_voltages()
        s.check_hardware_voltages()
        gate_current_offsets(s)
        currents = s.check_gate_leakage()  # raises above GATE_LEAK_LIMIT (current minus offset)
        if currents is not None:
            print(f"Gate currents minus offsets: max |I| = {max(abs(i) for i in currents.values()) * 1e12:.0f} pA")

        screening = ask_screening_voltages(s)
        s.set_voltages(screening, "screening gates")
        s.progress["screening"] = screening
        if cfg.ISOLATION_CHECK:
            isolation_check(s)
        print(f"Bias: from the readout (about {cfg.BIAS_AT_SAMPLE * 1e6:.0f} uV at the sample; dc: the MFLI output "
              f"is switched on when it is connected to a rail).")

        closed = []
        for rail in cfg.RAILS:
            i = s.read_current(rail)
            conducts = i > cfg.TARGET_CURRENT
            print(f"I_{rail} = {i * 1e12:+.1f} pA" + ("  (rail conducts: noise is measured in step B)" if conducts else ""))
            if i < -cfg.TARGET_CURRENT:
                print(f"WARNING: I_{rail} is negative. If the rail conducts, set config.CURRENT_SIGN = "
                      f"{-cfg.CURRENT_SIGN} (or check the MFLI phase); step B refuses negative currents.")
            elif not conducts:
                closed.append(rail)
        measure_noise(s, closed)
    s.progress.save()


def gate_current_offsets(s: Session):
    """Offsets of the gate current measurement. All gates at 0 V: measured now (QDAC offsets can be
    a few nA). Otherwise the stored ones from an earlier session, or the present currents."""
    at_zero = all(abs(v) < 1e-6 for v in s.voltages().values())
    if not at_zero and "gate_current_offsets" in s.progress:
        print("Gate current offsets: from the progress file (the gates are not at 0 V).")
        return
    offsets = s.measure_gate_current_offsets()
    if offsets is None:
        return
    print(("Gate current offsets at 0 V: " if at_zero else
           "NOTE: no offsets known and the gates are not at 0 V: the present gate currents are the reference. ")
          + "  ".join(f"{g} {i * 1e9:+.2f}" for g, i in offsets.items()) + " nA")
    big = [g for g, i in offsets.items() if abs(i) > 5 * cfg.GATE_LEAK_LIMIT]
    if big:
        print(f"WARNING: large gate current at the start on {big}: leakage at 0 V, or a QDAC offset?")


def ask_screening_voltages(s: Session) -> Dict[str, float]:
    """The screening voltages for this session. Proposal: last session's values, else config."""
    proposal = {g: float(s.progress.get("screening", {}).get(g, cfg.SCREENING_VOLTAGES[g])) for g in cfg.SCREENING_GATES}
    if s.guard.mode == "log":  # no questions (simulation tests)
        return proposal
    if s.control is not None:
        values = s.control.ask_values("A. Screening voltages", proposal, {g: cfg.bounds_of(g) for g in proposal})
        if values is None:
            raise GateChangeRejected("Screening voltages: cancelled")
        return values
    values = {}
    for g, v in proposal.items():
        text = input(f"Screening gate {g} in V [{v:+.3f}]: ").strip()
        values[g] = float(text) if text else v
        lo, hi = cfg.bounds_of(g)
        if not lo <= values[g] <= hi:
            raise ValueError(f"{g} = {values[g]:+.3f} V is outside its bounds ({lo:+.2f}, {hi:+.2f}) V")
    return values


def _mean_cross_current(s: Session, n: int) -> Tuple[float, float]:
    values = np.array([s.read_cross_current() for _ in range(n)])
    return float(values.mean()), float(values.std())


def isolation_check(s: Session) -> dict:
    """Are the two rails isolated from each other? Current between an ohmic of one rail and an
    ohmic of the other (screening gates as set). Not isolated: ISOLATION_GATE is swept towards
    depletion (one confirmation) until the current is below ISOLATION_LIMIT, then
    ISOLATION_MARGIN further (within its bounds). Still connected at the bound: RuntimeError.
    Result: progress["isolation"]; the new screening voltage also in progress["screening"]."""
    if s.instruments.readout.cross_description() is None:
        print("Isolation check skipped: this readout cannot measure between the rails.")
        return {}
    gate, limit = cfg.ISOLATION_GATE, cfg.ISOLATION_LIMIT
    a, b = list(cfg.RAILS)[:2]
    i, std = _mean_cross_current(s, cfg.ISOLATION_SAMPLES)
    print(f"Current between the {a}- and the {b}-rail: {i * 1e12:+.1f} pA (noise {std * 1e12:.1f} pA, "
          f"limit {limit * 1e12:.0f} pA) at {gate} = {s.voltage(gate):+.3f} V")
    result = {"gate": gate, "start": s.voltage(gate), "current_start": i, "limit": limit}
    if abs(i) < limit:
        print(f"Rails isolated.")
        result.update(isolated=True, voltage=s.voltage(gate), current=i, noise=std)
        s.progress["isolation"] = result
        return result

    # sweep the separating screening gate towards depletion until the rails are isolated
    lo, hi = cfg.bounds_of(gate)
    end = hi if -cfg.POLARITY > 0 else lo
    start = s.voltage(gate)
    n = max(int(np.ceil(abs(end - start) / cfg.ISOLATION_STEP)), 1)
    found = None
    if s.live is not None:
        s.live.new_plot("Isolation of the rails", f"{gate} (V)", f"I {a} -> {b} (pA)")
    title = (f"isolation: {gate} from {start:+.3f} V towards {end:+.3f} V until the current between the "
             f"rails < {limit * 1e12:.0f} pA, then {cfg.ISOLATION_MARGIN:+.2f} V further")
    with s.guard.plan(title, {gate: (start, end)}):
        with s.live_trace(f"{gate} isolation sweep", gate):
            for v in np.linspace(start, end, n + 1)[1:]:
                s.physical[gate].value(float(v))
                if abs(s.read_cross_current()) < limit:
                    found = float(v)
                    break
            if found is not None:
                target = float(np.clip(found - cfg.POLARITY * cfg.ISOLATION_MARGIN, lo, hi))
                s.physical[gate].value(target)
    if found is None:
        i_end, _ = _mean_cross_current(s, cfg.ISOLATION_SAMPLES)
        result.update(isolated=False, voltage=s.voltage(gate), current=i_end)
        s.progress["isolation"] = result
        s.progress.save()
        raise RuntimeError(f"Rails NOT isolated: {i_end * 1e12:+.1f} pA between them with {gate} at its bound "
                           f"{s.voltage(gate):+.3f} V. Check the other screening gates / the bounds, then decide.")
    i, std = _mean_cross_current(s, cfg.ISOLATION_SAMPLES)
    print(f"Rails isolated from {gate} = {found:+.3f} V on; {gate} now {s.voltage(gate):+.3f} V: "
          f"{i * 1e12:+.1f} pA between the rails (noise {std * 1e12:.1f} pA).")
    if abs(i) >= limit:
        print(f"WARNING: at {s.voltage(gate):+.3f} V the current between the rails is above the limit again.")
    s.progress["screening"][gate] = s.voltage(gate)
    result.update(isolated=abs(i) < limit, isolated_from=found, voltage=s.voltage(gate), current=i, noise=std)
    s.progress["isolation"] = result
    return result


def measure_noise(s: Session, rails: List[str]):
    """Offset and noise of each rail current with a CLOSED rail -> the "no current" thresholds."""
    for rail in rails:
        values = np.array([s.read_current(rail) for _ in range(cfg.NOISE_SAMPLES)])
        offset, std = float(values.mean()), float(values.std())
        if abs(offset) > 0.1 * cfg.TARGET_CURRENT:
            print(f"WARNING: I_{rail} = {offset:+.2e} A, the rail is not closed. Noise not measured.")
            continue
        s.progress.setdefault("noise", {})[rail] = {"offset": offset, "std": std}
        print(f"I_{rail} with closed rail: offset {offset * 1e12:+.1f} pA, noise {std * 1e12:.1f} pA "
              f"-> zero level {s.current_threshold(rail, cfg.ZERO_LEVEL) * 1e12:.0f} pA, "
              f"corner level {s.current_threshold(rail, cfg.CORNER_ZERO_LEVEL) * 1e12:.0f} pA")
        if abs(offset) > cfg.NOISE_FACTOR * std:
            print(f"WARNING: the offset of I_{rail} is larger than {cfg.NOISE_FACTOR} x noise: "
                  f"leakage, or an offset of the current amplifier?")


# =============================================================================
# A2. gate leakage test
# =============================================================================
def leakage_test(s: Session, gates: List[str] = None) -> Dict[str, dict]:
    """Every gate alone over LEAK_TEST_RANGE (all others stay), watching for leakage.

    With gate current measurement (QDAC): the gate's own current (minus its offset) must stay
    below GATE_LEAK_LIMIT. Without: the rail currents must stay at their closed-rail offset
    (needs closed rails). A leaking gate stops its sweep at once and goes back.
    Raises RuntimeError at the end if any gate leaks.
    """
    if not cfg.LEAK_TEST:
        print("Leakage test switched off (config.LEAK_TEST).")
        return {}
    gates = gates or cfg.GATE_NAMES
    own_current = s.instruments.gates.gate_currents(gates[:1]) is not None
    if s.live is not None:
        s.live.new_plot("Gate leakage test", "gate voltage (V)",
                        "|gate current| (pA)" if own_current else "max |I_rail - offset| (pA)")
    results = {}
    with s.step("A2. gate leakage test"):
        for g in gates:
            results[g] = _leak_sweep(s, g, own_current)
            r = results[g]
            print(f"  {g:5s} {r['tested_from']:+.2f} ... {r['tested_to']:+.2f} V, max |I| {r['max_current'] * 1e12:7.1f} pA"
                  + (f"   <- LEAKS at {r['leak_at']:+.3f} V" if r["leaky"] else "")
                  + (f"   ({r['decayed_points']} points above the limit at first, charging current decayed)"
                     if r["decayed_points"] else ""))
    s.progress["leakage"] = results
    s.progress.save()
    leaky = [g for g, r in results.items() if r["leaky"]]
    if leaky:
        raise RuntimeError(f"Gate leakage on {leaky}: check these gates before going on.")
    print("No gate leaks.")
    return results


def _leak_sweep(s: Session, g: str, own_current: bool) -> dict:
    start = s.voltage(g)
    lo = max(cfg.LEAK_TEST_RANGE[0], cfg.bounds_of(g)[0])
    hi = min(cfg.LEAK_TEST_RANGE[1], cfg.bounds_of(g)[1])

    def leg(a, b):  # points from a to b (without a)
        n = max(int(np.ceil(abs(b - a) / cfg.LEAK_TEST_STEP)), 1)
        return list(np.linspace(a, b, n + 1)[1:])

    limit = cfg.GATE_LEAK_LIMIT if own_current else min(s.current_threshold(r, cfg.ZERO_LEVEL) for r in cfg.RAILS)

    def leakage() -> float:
        if own_current:  # above the limit: read again until the charging current has decayed
            i = abs(s.gate_currents_settled([g], limit, report=False)[g])
            if g in s.last_decayed:
                result["decayed_points"] += 1
            return i
        return max(abs(s.read_current(r) - s.current_offset(r)) for r in cfg.RAILS)

    path = leg(start, lo) + leg(lo, start) + leg(start, hi) + leg(hi, start)
    result = {"tested_from": lo, "tested_to": hi, "max_current": 0.0, "leaky": False, "leak_at": None,
              "decayed_points": 0}
    if s.live is not None:
        s.live.new_trace(g)
    with s.guard.plan(f"leakage test {g}: alone {lo:+.2f} ... {hi:+.2f} V, then back to {start:+.3f} V", {g: (lo, hi)}), \
            s.live_trace(f"leakage {g}", g, show=False):      # saved: the currents of all gates at every point
        try:
            for v in path:
                s.physical[g].value(float(v))
                i = leakage()
                if own_current:
                    s.record_gate_currents()
                result["max_current"] = max(result["max_current"], i)
                if s.live is not None:
                    s.live.add(v, i * 1e12, every=1)
                if i > limit:
                    result.update(leaky=True, leak_at=float(v))
                    break
        finally:
            s.physical[g].value(start)
    return result


# =============================================================================
# B. turn-on
# =============================================================================
def find_turn_on(s: Session):
    """Turn-on of both rails (+ hysteresis check and conditioning)."""
    if s.live is not None:
        s.live.new_plot("Turn-on", "rail gates (V)")
        s.live.mark(y=cfg.TARGET_CURRENT * 1e12, label="target", color="gray", ls=":")
    for rail in cfg.RAILS:
        current = s.read_current(rail)
        if current < -cfg.TARGET_CURRENT:
            raise RuntimeError(f"I_{rail} = {current * 1e12:+.0f} pA is negative: check config.CURRENT_SIGN "
                               f"(or the MFLI phase) before the turn-on search.")
        if current > cfg.TARGET_CURRENT:
            deplete_to_turn_on(s, rail)       # always-on: the rail conducts already
        else:
            accumulate_rail(s, rail)          # the rail is closed: accumulate
        if cfg.HYSTERESIS_CHECK:
            hysteresis_check(s, rail)          # includes the conditioning
        elif cfg.CONDITION_RAILS:
            condition_rail(s, rail)
    s.progress.save()
    s.print_voltages("After the turn-on search:")


def deplete_to_turn_on(s: Session, rail: str) -> float:
    """All rail gates together from their present values towards depletion until the current
    falls below TARGET_CURRENT (never beyond TURN_ON_LIMIT). Then NOISE_MARGIN further to
    measure the noise of the closed rail, and back to the turn-on. Returns the turn-on (top gate)."""
    gates = cfg.RAIL_GATES[rail]
    top = cfg.RAILS[rail]["top"]
    start = {g: s.voltage(g) for g in gates}
    direction = -cfg.POLARITY                                   # towards depletion
    span = direction * (cfg.TURN_ON_LIMIT - start[top])
    if span <= 0:
        raise ValueError(f"{top} = {start[top]:+.3f} V is already beyond TURN_ON_LIMIT = {cfg.TURN_ON_LIMIT:+.3f} V")
    n_max = int(np.ceil(span / cfg.TURN_ON_STEP))
    turn_on_shift = None

    with s.step(f"B. turn-on {rail}-rail (the rail conducts: depleting)"):
        title = f"{rail}-rail turn-on: rail gates towards depletion until I < {cfg.TARGET_CURRENT * 1e12:.0f} pA"
        with s.guard.plan(title, {g: (start[g], start[g] + direction * span) for g in gates}):
            # (No, STOP or CURRENT_ABORT raise here and leave the gates where they are.)
            with s.live_trace(f"{rail}-rail", top):
                previous = (0.0, s.read_current(rail))
                for k in range(1, n_max + 1):
                    shift = direction * k * cfg.TURN_ON_STEP
                    for g in gates:
                        s.physical[g].value(start[g] + shift)
                    current = s.read_current(rail)
                    if turn_on_shift is None and current < cfg.TARGET_CURRENT:
                        (d0, i0), (d1, i1) = previous, (shift, current)
                        turn_on_shift = d0 + (cfg.TARGET_CURRENT - i0) * (d1 - d0) / (i1 - i0)
                    if turn_on_shift is not None and abs(shift - turn_on_shift) >= cfg.NOISE_MARGIN:
                        break
                    previous = (shift, current)
            if turn_on_shift is None:                  # no pinch-off up to the limit: back to the start
                for g in gates:
                    s.physical[g].value(start[g])
                raise RuntimeError(f"The {rail}-rail does not pinch off up to TURN_ON_LIMIT = {cfg.TURN_ON_LIMIT:+.2f} V.")
            measure_noise(s, [rail])                   # the rail is closed here
            for g in gates:                            # back to the turn-on
                s.physical[g].value(start[g] + turn_on_shift)

    turn_on = start[top] + turn_on_shift
    s.progress.setdefault("turn_on", {})[rail] = turn_on
    print(f"{rail}-rail: turn-on at {turn_on:+.3f} V (depleting from {start[top]:+.3f} V), "
          f"I = {s.read_current(rail):.2e} A")
    if s.live is not None:
        s.live.mark(x=turn_on, label=f"{rail} turn-on {turn_on:+.3f} V", color="C3")
    return turn_on


def accumulate_rail(s: Session, rail: str) -> float:
    """Ramp all gates of `rail` together from ACCUM_START until TARGET_CURRENT flows. Returns the turn-on.

    Toolkit: ScanndSPAAccumulationMeasurement -> EvaluateAccumulation -> ScaledAccumulationTuner
    (all gates with ratio 1; each tuner step sweeps at most ACCUM_MAX_STEP = one confirmation).
    """
    with s.step(f"B. accumulation {rail}-rail"):
        s.set_voltages({n: cfg.ACCUM_START for n in cfg.RAIL_GATES[rail]}, f"{rail}-rail gates to the start value")
        rail_gates = {n: s.gates[n] for n in cfg.RAIL_GATES[rail]}
        save = dict(auto_save=cfg.SAVE_TOOLKIT_DATA, save_path=ttf.DATA_PATH)

        meas = guard_accumulation(s, tt.procedures.accumulation.ScanndSPAAccumulationMeasurement(
            name=f"{rail}-rail accumulation",
            gates=list(rail_gates.values()),
            current_spa_callable=s.current_reader(rail),
            leakage_spa_callable=None,
            use_elicit_plotter=False,
            elicit_enviroment=None,
            parameter={
                "resolution": cfg.ACCUM_RESOLUTION, "filter_delay": 0.1, "termination_delay": 0.3,
                "lower_bound": 0, "upper_bound": 0.02, "gate_offsets": 0, "gate_scaling": 1,
                "min_current": cfg.TARGET_CURRENT, "max_current": cfg.TARGET_CURRENT,  # the sweep stops here
                "pause": 0,  # waiting is done in read_current (SETTLE_TIME)
                "hold": True, "leakage_threshold": None,
            },
            device_parameter=s.gates, auto_plot=False, **save,
        ))
        evaluator = tt.procedures.accumulation.EvaluateAccumulation(
            name=f"{rail}-rail accumulation evaluator", measurements={"accum": meas}, device_parameter=s.gates, **save)
        tuner = watch_tuner(s, tt.procedures.accumulation.ScaledAccumulationTuner(
            name=f"{rail}-rail accumulation tuner", gates=rail_gates,
            ratios={n: 1.0 for n in rail_gates},        # relative ramp speed per gate
            accumulation_evaluator=evaluator, action_range=s.action_range,
            parameter={"target_current": cfg.TARGET_CURRENT, "tolerance": 0.3 * cfg.TARGET_CURRENT,
                       "max_step_size": cfg.ACCUM_MAX_STEP},
            device_parameter=s.gates, auto_plot=False, **save,
        ))
        with s.live_trace(f"{rail}-rail", cfg.RAILS[rail]["top"]):
            tuner.tune(steps=cfg.ACCUM_MAX_STEPS)

        turn_on = s.voltage(cfg.RAILS[rail]["top"])
        s.progress.setdefault("turn_on", {})[rail] = turn_on
        print(f"{rail}-rail: turn-on at {turn_on:+.3f} V, I = {s.read_current(rail):.2e} A, tuned: {tuner.is_tuned()}")
        if s.live is not None:
            s.live.mark(x=turn_on, label=f"{rail} turn-on {turn_on:+.3f} V", color="C3")
    return turn_on


def hysteresis_check(s: Session, rail: str) -> dict:
    """Loop of all rail gates together: turn-on -> turn-on + OVERDRIVE (open) ->
    HYSTERESIS_DEPTH beyond the turn-on (closed) -> turn-on.

    Compares the top-gate voltage at which the current crosses HYSTERESIS_LEVEL x
    TARGET_CURRENT on the way closed and on the way open. The loop also conditions
    the rail (turn-on + OVERDRIVE before step C); the rail ends at its turn-on again.
    """
    gates = cfg.RAIL_GATES[rail]
    top = cfg.RAILS[rail]["top"]
    start = {g: s.voltage(g) for g in gates}
    open_shift, closed_shift = cfg.POLARITY * cfg.OVERDRIVE, -cfg.POLARITY * cfg.HYSTERESIS_DEPTH
    level = cfg.HYSTERESIS_LEVEL * cfg.TARGET_CURRENT

    def segment(a: float, b: float) -> np.ndarray:  # shifts from a to b (without a)
        n = max(int(np.ceil(abs(b - a) * cfg.ACCUM_RESOLUTION)), 1)
        return np.linspace(a, b, n + 1)[1:]

    def sweep(shifts) -> Tuple[np.ndarray, np.ndarray]:
        v_top, current = [], []
        for d in shifts:
            for g in gates:
                s.physical[g].value(start[g] + d)
            v_top.append(s.voltage(top))
            current.append(s.read_current(rail))
        return np.array(v_top), np.array(current)

    with s.step(f"B. hysteresis check {rail}-rail"):
        title = (f"{rail}-rail hysteresis loop: rail gates to turn-on + OVERDRIVE ({start[top] + open_shift:+.3f} V), "
                 f"to {start[top] + closed_shift:+.3f} V (closed) and back to the turn-on")
        ranges = {g: tuple(sorted((start[g] + open_shift, start[g] + closed_shift))) for g in gates}
        with s.guard.plan(title, ranges):
            with s.live_trace(f"{rail} to open", top):
                sweep(segment(0.0, open_shift))
            with s.live_trace(f"{rail} closing", top):
                v_closing, i_closing = sweep(segment(open_shift, closed_shift))
            with s.live_trace(f"{rail} opening", top):
                v_opening, i_opening = sweep(segment(closed_shift, 0.0))

    at_closing = _crossing(v_closing, i_closing, level)
    at_opening = _crossing(v_opening, i_opening, level)
    result = {"level": level, "closing": at_closing, "opening": at_opening, "shift": abs(at_opening - at_closing)}
    s.progress.setdefault("hysteresis", {})[rail] = result
    print(f"{rail}-rail hysteresis: I = {level * 1e12:.0f} pA at {at_closing:+.3f} V (closing) / "
          f"{at_opening:+.3f} V (opening), shift {result['shift'] * 1e3:.1f} mV")
    if not np.isfinite(result["shift"]) or result["shift"] > cfg.HYSTERESIS_WARN:
        print(f"WARNING: {rail}-rail hysteresis larger than HYSTERESIS_WARN = {cfg.HYSTERESIS_WARN * 1e3:.0f} mV "
              f"(or the current did not cross the level): the turn-on depends on the sweep history.")
    return result


def condition_rail(s: Session, rail: str):
    """All rail gates together to turn-on + OVERDRIVE and back to the turn-on.

    Step D works at turn-on + OVERDRIVE. Going there once BEFORE the pinch-off
    measurement means that step C already sees the device after this push
    (accumulating further than before fills traps and can shift the pinch-offs).
    """
    gates = cfg.RAIL_GATES[rail]
    turn_on = s.progress["turn_on"][rail]
    target = turn_on + cfg.POLARITY * cfg.OVERDRIVE
    start = {g: s.voltage(g) for g in gates}
    n = max(int(np.ceil(abs(target - turn_on) / cfg.RAMP_STEP)), 1)
    path = list(np.linspace(0.0, 1.0, n + 1)[1:]) + list(np.linspace(1.0, 0.0, n + 1)[1:])  # out and back
    with s.step(f"B. conditioning {rail}-rail"):
        title = f"{rail}-rail conditioning: rail gates to turn-on + OVERDRIVE = {target:+.3f} V and back"
        with s.guard.plan(title, {g: (start[g], target) for g in gates}):
            with s.live_trace(f"{rail} conditioning", cfg.RAILS[rail]["top"]):
                for f in path:  # all gates together, step by step
                    for g in gates:
                        s.physical[g].value(start[g] + f * (target - start[g]))
                    s.read_current(rail)  # also watches CURRENT_ABORT
    print(f"{rail}-rail conditioned: rail gates went to {target:+.3f} V and back to the turn-on, "
          f"I = {s.read_current(rail):.2e} A")


def _crossing(v: np.ndarray, current: np.ndarray, level: float) -> float:
    """First voltage at which the current crosses `level` (either direction), interpolated."""
    above = current >= level
    idx = np.nonzero(above[:-1] != above[1:])[0]
    if idx.size == 0:
        return float("nan")
    i = idx[0]
    return float(v[i] + (level - current[i]) * (v[i + 1] - v[i]) / (current[i + 1] - current[i]))


# =============================================================================
# C. pinch-off
# =============================================================================
def pinch_off_all(s: Session) -> Dict[str, object]:
    """Pinch-off of every rail gate except the top gates, with the rail at the working point of
    step D (all rail gates at turn-on + OVERDRIVE; needs the turn-on from step B).

    Returns the toolkit results per gate (for the plot), the voltages go to s.progress["pinch_off"].
    """
    results = {}
    for rail in cfg.RAILS:
        with s.step(f"C. pinch-offs {rail}-rail"):
            working_point = s.progress["turn_on"][rail] + cfg.POLARITY * cfg.OVERDRIVE
            s.set_voltages({g: working_point for g in cfg.RAIL_GATES[rail]},
                           f"{rail}-rail gates to the working point turn-on + OVERDRIVE = {working_point:+.3f} V")
            if s.live is not None:
                s.live.new_plot(f"Pinch-off, {rail}-rail", "gate voltage (V)")
            for name in cfg.pinch_off_gates(rail):
                v, results[name] = pinch_off_gate(s, rail, name)
                s.progress.setdefault("pinch_off", {})[name] = v
                print(f"  {name}: pinch-off {v:+.3f} V")
    s.mark_pinch_off_reference()  # later pushes beyond today's accumulation are reported
    s.progress.save()

    print("\nPinch-off table (V):")
    for rail in cfg.RAILS:
        row = "  ".join(f"{n}={s.progress['pinch_off'][n]:+.3f}" for n in cfg.pinch_off_gates(rail))
        print(f"  {rail}-rail (turn-on {s.progress['turn_on'][rail]:+.3f}):  {row}")
    return results


def pinch_off_gate(s: Session, rail: str, name: str) -> Tuple[float, object]:
    """Sweep one gate towards depletion until the rail current is gone, then set it back.

    The sweep ends at the gate bound on the depletion side, but never beyond PINCH_LIMIT.
    "Gone" = below ZERO_LEVEL (at least NOISE_FACTOR x noise).
    Returns (pinch-off voltage in physical V, toolkit result).
    """
    g = s.gates[name]
    end = g.bounds[0]  # depletion side bound (tuning coordinates)
    if cfg.PINCH_LIMIT is not None:
        end = max(end, cfg.POLARITY * cfg.PINCH_LIMIT)
    zero_level = s.current_threshold(rail, cfg.ZERO_LEVEL)
    meas = guard_pinch_off(s, tt.procedures.pinch_off.ScanndSPAPinchOffMeasurement(
        name=f"Pinch-off {name}", gates={name: g}, current_spa_callable=s.current_reader(rail),
        use_elicit_plotter=False, elicit_enviroment=None,
        parameter={
            "gate_names": [name], "lower_bound": [np.nan],  # nan = start at the present value
            "upper_bound": [end],                           # end point of the sweep
            "resolution": cfg.PINCH_RESOLUTION, "filter_delay": 0.1,
            "termination_delay": 0.3,                       # continue this far after the pinch-off
            "signal_threshold": zero_level, "min_change": 10e-12, "pause": 0,
        },
        device_parameter=s.gates, save_path=ttf.DATA_PATH,
    ))
    evaluator = tt.procedures.pinch_off.EvaluatePinchOff(
        name=f"Pinch-off {name} evaluator", pinch_off_measurement=meas,
        parameter={"zero_level": zero_level}, save_path=ttf.DATA_PATH,
    )
    meas.auto_save = evaluator.auto_save = cfg.SAVE_TOOLKIT_DATA  # these classes have no auto_save argument

    start = s.voltage(name)
    bound = to_physical(end)
    # going back to `start` is part of the confirmed sweep -> no extra question
    with s.guard.allow({name: (min(start, bound), max(start, bound))}):
        try:
            with s.live_trace(name, name):
                result = evaluator.evaluate(remeasure=True)
        finally:
            s.physical[name].value(start)
    return float(to_physical(result.data["pinchoff"][0])), result
