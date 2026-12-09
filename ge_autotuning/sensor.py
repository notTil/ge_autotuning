"""Steps G-H: tune the charge sensor, virtual gates stage 1 (sensor compensation).

G  tune_sensor(s)          sensor rail -> its single-dot point, DQD rail -> start point,
                           corner finder again, then the toolkit slope tuners (2D barriers, 1D plunger)
H  compensate_sensor(s)    how far the sensor plunger must move per volt on each DQD gate so that
                           the sensor stays on its flank -> virtual gates "v<gate>"
   check_virtual_gates(s)  scans physical vs. virtual gates: with virtual gates the lines must be vertical

Needs s.progress["sensor"] / ["dqd"] from step F.
"""

import contextlib
import io
from typing import Dict, List, Tuple

import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter1d

import tuning_toolkit as tt

from . import config as cfg
from .analysis import scan_shift_slope, shift_slope
from .session import Session
from .single_dots import find_barrier_corner
from .toolkit_adapters import watch_tuner


# =============================================================================
# G. sensor tuning
# =============================================================================
def tune_sensor(s: Session) -> xr.DataArray:
    """Step G. Returns the final plunger sweep of the sensor (for the plot)."""
    sp = s.progress["sensor"]["plunger"]
    sensor_rail, dqd_rail = s.progress["sensor"]["rail"], s.progress["dqd"]["rail"]
    with s.step(f"G. sensor tuning {sp}"):
        targets = {**s.progress["dots"][sp]["operating_point"], **dqd_start_point(s)}
        s.set_voltages(targets, f"sensor rail to the {sp} single dot point, {dqd_rail}-rail to the DQD start point")
        corner_found = find_barrier_corner(s, sp) if cfg.SENSOR_REFIND_CORNER else None
        tuned = tune_sensor_slope(s, sp)
        trace, slope = sensor_check(s, sp)

    s.progress["sensor"].update({
        "operating_point": {g: s.voltage(g) for g in cfg.RAIL_GATES[sensor_rail]},
        "dqd_start": {g: s.voltage(g) for g in cfg.RAIL_GATES[dqd_rail]},
        "slope_A_per_V": slope, "corner_found": corner_found, "tuned": tuned,
    })
    s.progress.save()
    print(f"Sensor {sp}: corner {corner_found}, tuned {tuned}, slope at the operating point "
          f"{slope * 1e9:+.1f} pA/mV (target {cfg.SENSOR_SLOPE_1D * 1e9:.1f})")
    print("Sensor operating point: " + "  ".join(f"{g}={v:+.4f}" for g, v in s.progress["sensor"]["operating_point"].items()))
    return trace


def dqd_start_point(s: Session) -> Dict[str, float]:
    """Start voltages of the DQD rail: top gate at turn-on + OVERDRIVE; plungers and outer
    barriers from their single-dot operating points (step D), middle barrier = mean of the
    two single-dot values. Fallbacks: turn-on + OVERDRIVE (plungers), pinch-off (barriers)."""
    r = s.progress["dqd"]["rail"]
    p1, p2 = cfg.RAILS[r]["plungers"]
    b1, b12, b2 = cfg.RAILS[r]["barriers"]
    rail_value = s.progress["turn_on"][r] + cfg.POLARITY * cfg.OVERDRIVE

    def single_dot(plunger, gate, fallback):
        return s.progress.get("dots", {}).get(plunger, {}).get("operating_point", {}).get(gate, fallback)

    targets = {n: rail_value for n in cfg.RAIL_GATES[r]}
    targets.update({
        p1: single_dot(p1, p1, rail_value), p2: single_dot(p2, p2, rail_value),
        b1: single_dot(p1, b1, s.progress["pinch_off"][b1]), b2: single_dot(p2, b2, s.progress["pinch_off"][b2]),
        b12: 0.5 * (single_dot(p1, b12, s.progress["pinch_off"][b12]) + single_dot(p2, b12, s.progress["pinch_off"][b12])),
    })
    return targets


def tune_sensor_slope(s: Session, sp: str) -> Dict[str, bool]:
    """Toolkit sensor tuning (as in the toolkit's ChargeSensor): steepest slope in the
    barrier-barrier plane, then steepest usable slope on the plunger flank."""
    bl, br = cfg.neighbours(sp)
    channels = [f"I_{cfg.rail_of(sp)}"]
    st = tt.procedures.sensor_tuning

    def tuner_params(target, distance):
        return {"distance_to_slope": distance, "lower_slope_threshold": target / 3,
                "min_slope": target / 1.2, "target_slope": target, "plot_evaluators": False}

    # 2D: both barriers of the sensor dot
    m2 = s.system.get_ttf_measurement(bl, br, channels=channels, additional_identifier="sensor 2d")
    m2.update_params(cfg.SENSOR_2D_SCAN)
    e2 = st.Evaluate2DSensorSteepestSlope(name=f"{sp} 2d slope", measurement=m2, device_parameter=s.gates,
                                          parameter={"kernel_sigma": 0.002}, auto_save=cfg.SAVE_TOOLKIT_DATA)
    t2 = watch_tuner(s, st.BasicSensorSingleNDReTuner(
        name=f"{sp} steepest 2d slope", evaluator=e2, action_range=s.action_range, device_parameter=s.gates,
        parameter=tuner_params(cfg.SENSOR_SLOPE_2D, 0.002), auto_save=cfg.SAVE_TOOLKIT_DATA))

    # 1D: sensor plunger
    m1 = s.system.get_ttf_measurement(sp, channels=channels, additional_identifier="sensor 1d")
    m1.update_params(cfg.SENSOR_1D_SCAN)
    e1 = st.Evaluate1DSensorSlopeWithinWideRange(name=f"{sp} 1d slope", measurement=m1, parameter={},
                                                 device_parameter=s.gates, auto_save=cfg.SAVE_TOOLKIT_DATA)
    e1.update_params({"slope_threshold": cfg.SENSOR_SLOPE_1D, "kernel_sigma": 0.001, "choose_region_center": False})
    t1 = watch_tuner(s, st.BasicSensorSingleNDReTuner(
        name=f"{sp} steepest 1d slope", evaluator=e1, action_range=s.action_range, device_parameter=s.gates,
        parameter=tuner_params(cfg.SENSOR_SLOPE_1D, 0.0005), auto_save=cfg.SAVE_TOOLKIT_DATA))

    result = {}
    with contextlib.redirect_stdout(io.StringIO()):  # toolkit debug prints (the questions stay visible)
        for key, tuner in (("2d", t2), ("1d", t1)):
            tuner.tune(steps=cfg.SENSOR_STEPS)
            result[key] = bool(tuner.is_tuned())
    return result


def sensor_check(s: Session, sp: str) -> Tuple[xr.DataArray, float]:
    """Plunger sweep around the operating point -> slope (A/V) at the operating point."""
    trace = s.scan(sp, x_range=cfg.SENSOR_1D_SCAN["x_range"], x_points=cfg.SENSOR_1D_SCAN["x_points"],
                   title="sensor check").sel(channel=f"I_{cfg.rail_of(sp)}")
    x = trace[sp].values
    smooth = gaussian_filter1d(trace.values, max(0.0005 / abs(x[1] - x[0]), 0.5))
    slope = float(np.gradient(smooth, x)[np.argmin(np.abs(x - s.voltage(sp)))])
    return trace, slope


# =============================================================================
# H. virtual gates, stage 1: sensor compensation
# =============================================================================
def compensate_sensor(s: Session):
    """Step H: measure the compensation, create the virtual gates, save them."""
    sp = s.progress["sensor"]["plunger"]
    comp_gates = cfg.COMPENSATED_GATES or [*s.progress["dqd"]["plungers"], s.progress["dqd"]["barriers"][1]]
    with s.step("H. sensor compensation"):
        comp = measure_sensor_compensation(s, sp, comp_gates)

    print("Sensor compensation c = dV_sensor / dV_gate:")
    coeff = {}
    for g in comp_gates:
        t, o = comp[g]["toolkit"], comp[g]["own"]
        coeff[g] = t if cfg.COMPENSATION_SOURCE == "toolkit" and np.isfinite(t) else o
        disagree = np.isfinite(t) and np.isfinite(o) and abs(t - o) > 0.3 * max(abs(t), abs(o), 1e-3)
        print(f"  {g:5s} toolkit {t:+.4f}   own {o:+.4f}   -> used {coeff[g]:+.4f}"
              + ("   <- toolkit and own estimate disagree, check the scans" if disagree else ""))

    basis = [sp] + comp_gates
    M = np.eye(len(basis))
    for j, g in enumerate(comp_gates, start=1):
        M[0, j] = coeff[g]  # moving gate g by 1 V moves the sensor plunger by c_g
    s.setup_virtual_gates(basis, M)
    s.progress["virtual"] = {"stage": 1, "basis": basis, "matrix": M.tolist(),
                             "compensation": {g: comp[g] for g in comp_gates}, "source": cfg.COMPENSATION_SOURCE}
    s.progress.save()
    print(s.virtual.describe())


def measure_sensor_compensation(s: Session, sp: str, comp_gates: List[str]) -> Dict[str, Dict[str, float]]:
    """How much the sensor plunger has to move per volt on each gate so that the sensor stays on its flank.

    Toolkit: LeverarmFrom2DScansMeasurement + lever arm evaluators (as in
    ChargeSensor._build_linear_leverarm_compensation). Own: shift_slope() on the
    same scans. Returns {gate: {"toolkit": c, "own": c}} with c = dV_sensor / dV_gate.
    """
    channels = [f"I_{cfg.rail_of(sp)}"]
    la = tt.procedures.lever_arm
    scans = {g: s.system.get_ttf_measurement(sp, g, channels=channels, additional_identifier="leverarm")
             for g in comp_gates}
    meas = la.LeverarmFrom2DScansMeasurement(
        name=f"{sp} sensor lever arms", basis_gate=s.gates[sp], other_gates={g: s.gates[g] for g in comp_gates},
        other_gates_2d_measurements=scans, device_parameter=s.gates, auto_save=cfg.SAVE_TOOLKIT_DATA)
    meas.update_params(cfg.LEVERARM_SCAN)
    corr = la.LeverarmByCorrEvaluator(name=f"{sp} lever arm by correlation", leverarm_measurement=meas,
                                      device_parameter=s.gates, parameter={"lowpass": 0.001})
    sig = la.LeverarmBySignalEvaluator(name=f"{sp} lever arm by signal", leverarm_measurement=meas,
                                       device_parameter=s.gates, parameter={"lowpass": 0.001})
    comb = la.LeverarmCombinedEvaluator(name=f"{sp} lever arm combined", leverarm_evaluators={"corr": corr, "signal": sig},
                                        fallback_leverarm_evaluator=corr, device_parameter=s.gates)
    for op in (corr, sig, comb):
        op.auto_save = cfg.SAVE_TOOLKIT_DATA

    data = meas.measure().data  # {gate: {y value: trace}}, tuning coordinates
    out = {g: {"toolkit": np.nan, "own": np.nan} for g in comp_gates}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = comb.evaluate(use_cached=True).data
        for g in comp_gates:
            # relative lever arm L of gate g on the sensor dot -> compensation c = -L
            out[g]["toolkit"] = -float(res.loc[{"reference_gate": s.gates[sp].name, "other_gates": g, "value_or_std": "value"}])
    except Exception as e:  # keep going with the own estimate
        print(f"  toolkit lever arm evaluation failed: {type(e).__name__}: {e}")
    for g in comp_gates:
        ys = np.array(sorted(data[g]))
        traces = np.array([np.asarray(data[g][y].values)[0] for y in ys])
        xs = data[g][ys[0]].coords[data[g][ys[0]].dims[-1]].values
        out[g]["own"] = shift_slope(xs, ys, traces)  # the ratio is the same in tuning and physical coordinates
    return out


def check_virtual_gates(s: Session) -> Dict[str, Tuple[xr.DataArray, xr.DataArray]]:
    """Scans sensor plunger vs. each compensated gate, physical and virtual.

    With working virtual gates the sensor lines are vertical in the virtual scan:
    the residual shift dx/dy (saved in s.progress["virtual"]["residual"]) should be ~0.
    Returns {gate: (physical scan, virtual scan)} for the plot.
    """
    sp, s_rail = s.progress["sensor"]["plunger"], s.progress["sensor"]["rail"]
    comp_gates = s.virtual.basis[1:]
    with s.step("H. check of the virtual gates"):
        checks = {g: (s.scan(sp, g, rail=s_rail, title="physical", **cfg.VERIFY_SCAN),
                      s.scan("v" + sp, "v" + g, rail=s_rail, title="virtual", **cfg.VERIFY_SCAN)) for g in comp_gates}
    s.progress["virtual"]["residual"] = {g: scan_shift_slope(virt, "v" + g, "v" + sp) for g, (_, virt) in checks.items()}
    s.progress.save()
    print("Residual shift with virtual gates (should be ~0):",
          {g: round(v, 4) for g, v in s.progress["virtual"]["residual"].items()})
    return checks
