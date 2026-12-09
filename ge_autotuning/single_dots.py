"""Steps D-F: a single dot under every plunger, sensor recommendation, sensor choice.

D  characterise_all(s)      for every plunger in PLUNGERS_TO_TUNE:
                              1. prepare_dot: rail OVERDRIVE beyond turn-on, the two barriers at their pinch-off
                              2. find_barrier_corner: toolkit corner finder in the barrier-barrier plane
                                 (coarse, then fine) -> both barriers just about closed
                              3. walk_plunger: plunger sweeps -> Coulomb peaks (analysis.analyse_coulomb_trace);
                                 the window moves into accumulation until the peaks are found
                              4. no dot: corner finder again with the plunger at its best window (DOT_RETRIES)
E  recommend_sensor(s)      ranking by sensor quality; a candidate only counts if both
                            plungers of the OTHER rail formed dots (that rail gets the double dot)
F  choose_sensor(s, plunger) your decision (control window buttons or the argument)

Uses s.progress["turn_on"] / ["pinch_off"] from steps B and C, so it can run in a new session.
Results: s.progress["dots"][plunger], ["recommended_sensor"], ["sensor"], ["dqd"].
"""

import contextlib
import io
from typing import Dict, Optional, Tuple

import xarray as xr

import tuning_toolkit as tt

from . import config as cfg
from .analysis import analyse_coulomb_trace, sensor_score
from .safety import GateChangeRejected
from .session import Session
from .toolkit_adapters import watch_tuner


# =============================================================================
# D. single dots
# =============================================================================
def characterise_all(s: Session) -> Dict[str, dict]:
    """Step D for every plunger in PLUNGERS_TO_TUNE. Returns {plunger: result} (incl. scans for the plots)."""
    dots = {}
    for plunger in cfg.PLUNGERS_TO_TUNE:
        with s.step(f"D. single dot {plunger}"):
            dots[plunger] = characterise_dot(s, plunger)
        s.progress.setdefault("dots", {})[plunger] = {k: v for k, v in dots[plunger].items() if not k.startswith("_")}
        s.progress.save()
        _print_dot(dots[plunger])
    return dots


def characterise_dot(s: Session, plunger: str) -> dict:
    """Form a single dot under `plunger` and measure its Coulomb peaks.

    Returns {"plunger", "rail", "barriers", "corner_found", "operating_point", "metrics",
             "_barrier_scan", "_sweep"} (keys with "_" are scans, not saved to the progress file).
    """
    rail = cfg.rail_of(plunger)
    bl, br = cfg.neighbours(plunger)
    prepare_dot(s, plunger)
    for attempt in range(cfg.DOT_RETRIES + 1):
        corner_found = find_barrier_corner(s, plunger)
        metrics, trace = walk_plunger(s, plunger)
        if metrics["dot_formed"] or attempt == cfg.DOT_RETRIES:
            break
        # No dot in any window: find the corner again, now with the plunger at its best window
        print(f"  no dot found (attempt {attempt + 1}): corner finder again with {plunger} = {s.voltage(plunger):+.3f} V")

    operating_point = {g: s.voltage(g) for g in cfg.RAIL_GATES[rail]}
    barrier_scan = s.scan(bl, br, title=f"{plunger} overview", **cfg.OVERVIEW_SCAN)
    metrics["toolkit_score"] = toolkit_sensor_score(s, plunger) if cfg.USE_TOOLKIT_SCORE else float("nan")
    metrics["sensor_score"] = sensor_score(metrics)
    return {"plunger": plunger, "rail": rail, "barriers": [bl, br], "corner_found": corner_found,
            "operating_point": operating_point, "metrics": metrics,
            "_barrier_scan": barrier_scan, "_sweep": trace}


def prepare_dot(s: Session, plunger: str):
    """Rail OVERDRIVE beyond turn-on, the dot's barriers at their pinch-off,
    other rail at OTHER_RAIL_VOLTAGE (None: unchanged)."""
    rail = cfg.rail_of(plunger)
    targets = {n: s.progress["turn_on"][rail] + cfg.POLARITY * cfg.OVERDRIVE for n in cfg.RAIL_GATES[rail]}
    for b in cfg.neighbours(plunger):
        targets[b] = s.progress["pinch_off"][b]
    if cfg.OTHER_RAIL_VOLTAGE is not None:
        targets.update({n: cfg.OTHER_RAIL_VOLTAGE for n in cfg.RAIL_GATES[cfg.other_rail(rail)]})
    s.set_voltages(targets, f"{plunger}: prepare single dot")


def find_barrier_corner(s: Session, plunger: str) -> bool:
    """Toolkit corner finder in the plane of the two barriers of `plunger`: coarse, then fine.

    Toolkit: EvaluateConductiveRegion + BasicTetragonRecenterTuner. Returns True if the corner was found.
    """
    bl, br = cfg.neighbours(plunger)
    stages = [("fine", cfg.CORNER_SCAN)]
    if cfg.CORNER_SCAN_COARSE:
        stages.insert(0, ("coarse", cfg.CORNER_SCAN_COARSE))
    found = False
    for stage, scan_params in stages:
        meas = s.system.get_ttf_measurement(bl, br, additional_identifier=f"corner {stage}")
        meas.update_params(scan_params)
        evaluator = tt.procedures.corner_finder.EvaluateConductiveRegion(
            name=f"{bl}/{br} conductive region ({stage})", measurements={"meas": meas},
            parameter={"zero_level": s.current_threshold(cfg.rail_of(plunger), cfg.CORNER_ZERO_LEVEL),
                       "kernel_sigma": 0.005},
            auto_save=cfg.SAVE_TOOLKIT_DATA, device_parameter=s.gates,
        )
        tuner = watch_tuner(s, tt.procedures.corner_finder.BasicTetragonRecenterTuner(
            name=f"{bl}/{br} corner finder ({stage})", region_eval=evaluator, action_range=s.action_range,
            device_parameter=s.gates, auto_save=cfg.SAVE_TOOLKIT_DATA, auto_plot=False, use_fast_forward=False,
        ))
        # hide the corner finder's debug prints (the confirmation questions stay visible)
        with contextlib.redirect_stdout(io.StringIO()):
            tuner.tune(steps=cfg.CORNER_STEPS)
            found = tuner.is_tuned()
        print(f"  corner finder {stage}: {'found' if found else 'NOT found'}, "
              f"{bl}={s.voltage(bl):+.3f} V, {br}={s.voltage(br):+.3f} V")
    return found


def toolkit_sensor_score(s: Session, plunger: str) -> float:
    """The toolkit's 1D sensor score on an extra plunger sweep (only informative)."""
    meas = s.system.get_ttf_measurement(plunger, additional_identifier="score")
    meas.update_params({"x_range": cfg.PLUNGER_RANGE, "x_points": cfg.PLUNGER_POINTS})
    evaluator = tt.procedures.sensor_tuning.SensorScore1DPeakAnalysisEvaluator(
        name=f"{plunger} sensor score", sensor_measurement_1d=meas, device_parameter=s.gates,
        auto_save=cfg.SAVE_TOOLKIT_DATA,
    )
    try:
        return float(evaluator.evaluate(remeasure=True).data)
    except GateChangeRejected:
        raise
    except Exception as e:  # do not stop the run for an informative number
        print(f"  toolkit score failed for {plunger}: {type(e).__name__}: {e}")
        return float("nan")


def walk_plunger(s: Session, plunger: str) -> Tuple[dict, xr.DataArray]:
    """Plunger sweeps in windows that move into accumulation until the Coulomb peaks are found.

    Window k is centred PLUNGER_WALK_STEP * k further into accumulation than the
    present plunger value. Stops at the first window with PLUNGER_WALK_GOOD_PEAKS
    regular peaks (else after PLUNGER_WALK_MAX windows or at the gate bound), then
    sets the plunger to the centre of the best window. Returns (metrics, sweep) of that window.
    """
    rail = cfg.rail_of(plunger)
    lo, hi = cfg.bounds_of(plunger)
    start = s.voltage(plunger)
    windows = []  # (centre, metrics, sweep)
    for k in range(cfg.PLUNGER_WALK_MAX):
        centre = start + cfg.POLARITY * k * cfg.PLUNGER_WALK_STEP
        if k > 0:
            if not (lo <= centre - cfg.PLUNGER_RANGE / 2 and centre + cfg.PLUNGER_RANGE / 2 <= hi):
                print(f"  {plunger}: the next window would leave the gate bounds, stop walking")
                break
            s.set_voltages({plunger: centre}, f"{plunger}: sweep window {k * cfg.PLUNGER_WALK_STEP:.2f} V further into accumulation")
        trace = s.scan(plunger, x_range=cfg.PLUNGER_RANGE, x_points=cfg.PLUNGER_POINTS,
                       title=f"{plunger} Coulomb peaks").sel(channel=f"I_{rail}")
        m = analyse_coulomb_trace(trace[plunger].values, trace.values)
        windows.append((centre, m, trace))
        print(f"  window around {centre:+.3f} V: {m['n_peaks']} peaks, cv {m['spacing_cv']:.2f}, dot formed: {m['dot_formed']}")
        if m["dot_formed"] and m["n_peaks"] >= cfg.PLUNGER_WALK_GOOD_PEAKS:
            break

    good = windows[-1][1]["dot_formed"] and windows[-1][1]["n_peaks"] >= cfg.PLUNGER_WALK_GOOD_PEAKS
    if good:  # the first window with enough regular peaks
        centre, metrics, trace = windows[-1]
    else:     # none good enough: the best one
        centre, metrics, trace = max(windows, key=lambda w: (w[1]["dot_formed"], sensor_score(w[1]), w[1]["n_peaks"]))
    if abs(centre - s.voltage(plunger)) > 1e-9:
        s.set_voltages({plunger: centre}, f"{plunger}: back to the best sweep window")
    return metrics, trace


def _print_dot(d: dict):
    m, (bl, br), op = d["metrics"], d["barriers"], d["operating_point"]
    print(f"  corner found: {d['corner_found']}, {bl}={op[bl]:+.3f} V, {br}={op[br]:+.3f} V")
    print(f"  peaks: {m['n_peaks']}, spacing {m['spacing_mV']:.1f} mV (cv {m['spacing_cv']:.2f}), "
          f"height {m['height_pA']:.0f} pA, steepest flank {m['max_slope_pA_per_mV']:.1f} pA/mV, "
          f"SNR {m['snr']:.0f}, dot formed: {m['dot_formed']}")


# =============================================================================
# E. sensor recommendation
# =============================================================================
def recommend_sensor(s: Session) -> Optional[str]:
    """Rank all measured dots as sensor candidates. The final decision is yours (step F)."""
    dots = s.progress.get("dots", {})
    ranking = []
    for plunger, d in dots.items():
        other = cfg.other_rail(d["rail"])
        other_ok = all(dots.get(p, {}).get("metrics", {}).get("dot_formed", False) for p in cfg.RAILS[other]["plungers"])
        ranking.append((sensor_score(d["metrics"]) if other_ok else 0.0, plunger, other, other_ok))

    print("Sensor candidates (sensor dot in one rail, double dot in the other):")
    for score, plunger, other, other_ok in sorted(ranking, reverse=True):
        m = dots[plunger]["metrics"]
        note = "" if other_ok else f"  ({other}-rail: not both dots formed / measured)"
        print(f"  {plunger:4s} score {score:6.1f}   flank {m['max_slope_pA_per_mV']:5.1f} pA/mV, "
              f"cv {m['spacing_cv']:.2f}  -> double dot in {other}-rail{note}")

    best = max(ranking) if ranking else (0.0, None, None, False)
    s.progress["recommended_sensor"] = best[1] if best[0] > 0 else None
    s.progress.save()
    if best[0] > 0:
        print(f"\nRecommendation: sensor under {best[1]}, double dot in the {best[2]}-rail.")
    else:
        print("\nNo valid sensor / double dot combination yet - check the plots.")
    return s.progress["recommended_sensor"]


# =============================================================================
# F. sensor choice
# =============================================================================
def choose_sensor(s: Session, plunger: Optional[str] = None) -> str:
    """Set the sensor plunger; the double dot goes into the other rail.

    plunger=None: choose with buttons in the control window (recommendation in green);
    without control window the saved choice or the recommendation of step E is kept.
    """
    saved = s.progress.get("sensor", {}).get("plunger")
    chosen = plunger
    if chosen is None and s.control is not None:
        chosen = s.control.choose("F. Which dot is the charge sensor?", _choice_texts(s, saved),
                                  highlight=s.progress.get("recommended_sensor"))
        if chosen is None:
            print(f"Choice cancelled, keeping the saved choice: {saved}")
    chosen = chosen or saved or (s.progress.get("recommended_sensor") if s.control is None else None)
    if chosen is None:
        raise RuntimeError("Choose the sensor: in the control window or with choose_sensor(session, 'UP1').")
    assert chosen in cfg.PLUNGERS, f"{chosen} is not a plunger ({cfg.PLUNGERS})"

    sensor_rail = cfg.rail_of(chosen)
    dqd_rail = cfg.other_rail(sensor_rail)
    dots = s.progress.get("dots", {})
    if not dots.get(chosen, {}).get("metrics", {}).get("dot_formed", False):
        print(f"WARNING: no regular single dot under {chosen} in step D - is it a good sensor?")
    for p in cfg.RAILS[dqd_rail]["plungers"]:
        if not dots.get(p, {}).get("metrics", {}).get("dot_formed", False):
            print(f"WARNING: no single dot under {p} in step D - the double dot may not form.")

    if saved not in (None, chosen):
        print(f"Sensor changed ({saved} -> {chosen}): old sensor tuning and virtual gates are dropped.")
        s.progress.pop("virtual", None)
        s.progress["sensor"] = {}
    s.progress["sensor"] = {**s.progress.get("sensor", {}), "plunger": chosen, "rail": sensor_rail,
                            "barriers": list(cfg.neighbours(chosen))}
    s.progress["dqd"] = {"rail": dqd_rail, "plungers": cfg.RAILS[dqd_rail]["plungers"],
                         "barriers": cfg.RAILS[dqd_rail]["barriers"], "top": cfg.RAILS[dqd_rail]["top"]}
    s.progress.save()
    print(f"Sensor: {chosen} ({sensor_rail}-rail, barriers {cfg.neighbours(chosen)}). "
          f"Double dot: {dqd_rail}-rail, plungers {cfg.RAILS[dqd_rail]['plungers']}.")
    return chosen


def _choice_texts(s: Session, saved: Optional[str]) -> Dict[str, str]:
    texts = {}
    for p in cfg.PLUNGERS:
        m = s.progress.get("dots", {}).get(p, {}).get("metrics")
        text = p + ("  (recommended)" if p == s.progress.get("recommended_sensor") else "") \
                 + ("  (saved)" if p == saved else "")
        if m is None:
            text += "\nnot measured"
        else:
            text += f"\n{'dot' if m['dot_formed'] else 'NO dot'}, {m['n_peaks']} peaks\nflank {m['max_slope_pA_per_mV']:.1f} pA/mV"
        texts[p] = text + f"\n-> double dot in {cfg.other_rail(cfg.rail_of(p))}-rail"
    return texts
