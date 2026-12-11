# %% [markdown]
# # Ge two-rail device: from an empty device to a tuned charge sensor
#
# Run the cells one after another and look at the plots in between.
#
#   1. connect the instruments (DC setup or simulation) and open the session
#   A. start state: voltages, gate currents, screening voltages (asked), isolation of the rails
#      (current between them; if connected, SM is raised until they are isolated), rail currents
#  A2. gate leakage test: every gate alone, its own current (QDAC) must stay below GATE_LEAK_LIMIT
#      (a current above it gets LEAK_RECHECK_TIME to decay: charging of the lines is no leak)
#   B. turn-on of both rails (always-on: depleting from 0 V), noise, hysteresis check, conditioning
#   C. pinch-off of every rail gate (not the top gates)
#   D. single dot under every plunger (toolkit corner finder + plunger sweep)
#   E. sensor recommendation
#   F. choose the sensor (your decision)
#   G. tune the sensor (toolkit slope tuners)
#   H. virtual gates, stage 1: sensor compensation
#   Z. all gates to 0 V
#
# Sample, lines, instruments, safety limits, tuning parameters: ge_autotuning/config.py
# New setup or new sample: run check_setup.py first (instruments, wiring, ohmics at 0 V).
# Data: every scan and live trace is saved for Qimchi in config.DATA_DIR (simulation: data_sim/),
# with the currents of ALL gates at every point (I_gate_<gate>): leakage can be checked afterwards.
# How each step works: ge_autotuning/bringup.py, single_dots.py, sensor.py
#
# SAFETY: every change of gate voltages has to be confirmed. One question covers
# one whole operation (a sweep, a scan, one tuner move). The control window shows
# every gate as a slider over its full range: blue dot = present voltage, orange ring =
# requested, band = planned sweep range (yellow: waiting for your answer, blue: running).
# Answers: Yes / All (until the end of the current step) / No (= abort, nothing changes).
# STOP aborts the running operation at the next gate change (also within a ramp), then ramps
# EVERY gate to 0 V without a further question (config.STOP_TO_ZERO; STOP during that ramp
# down is ignored). Until the next cell starts no other gate change is possible.
# "All gates to 0 V" (control window): asks, then ramps every gate to 0 V; while something runs:
# STOP first, then the ramp down (asked) when the step has ended.
# Switching the current readout to the other rail (QSwitch relays of the ohmics) is asked as well.
# After every confirmed operation the gate currents are checked (GATE_LEAK_LIMIT).
#
# Every step saves its results to the progress file, so a later step can run in
# a new session (e.g. step D on another day).

# %% 0. Settings
from pathlib import Path

INSTRUMENTS = "sim-always_on"  # "dc": QDAC + QSwitch + MFLI (config.SAMPLE, SAMPLES[...])
                               # or a simulation: "sim-always_on", "sim-clean", "sim-dirty"
CONFIRM_MODE = "ask"        # "ask": confirm every gate change, "log": only print (simulation without questions)
CONTROL_WINDOW = True       # control window with sliders and buttons (False: questions in the terminal)
LIVE_PLOT = True            # separate window that shows every measurement while it runs

from ge_autotuning import bringup, plots, sensor, single_dots
from ge_autotuning import config  # values can be changed here, e.g. config.TARGET_CURRENT = 80e-12
from ge_autotuning.instruments import connect
from ge_autotuning.session import Session

PROJECT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RUN_NAME = config.SAMPLE if INSTRUMENTS == "dc" else INSTRUMENTS
RESULTS_FILE = PROJECT_DIR / "results" / f"progress_{RUN_NAME}.json"  # never mixes real and simulated data

# %% 1. Connect the instruments and open the session
if globals().get("session") is not None:
    globals()["session"].close()  # cell re-run: close the old windows
session = Session(connect(INSTRUMENTS), RESULTS_FILE, confirm_mode=CONFIRM_MODE,
                  control_window=CONTROL_WINDOW, live_plot=LIVE_PLOT)
session.print_voltages("Present voltages (from the instrument):")

# %% A. Start state (asks for the screening voltages)
bringup.start_state(session)

# %% A2. Gate leakage test (stops with an error if a gate leaks; config.LEAK_TEST)
bringup.leakage_test(session)

# %% B. Turn-on of both rails (+ noise, hysteresis check and conditioning, see config.py)
bringup.find_turn_on(session)

# %% C. Pinch-off of every rail gate (needs the rails at their turn-on, step B)
pinch_results = bringup.pinch_off_all(session)
plots.pinch_offs(session, pinch_results)

# %% D. Single dot under every plunger (config.PLUNGERS_TO_TUNE)
dots = single_dots.characterise_all(session)
plots.single_dots(dots)

# %% E. Sensor recommendation
single_dots.recommend_sensor(session)

# %% F. Choose the sensor (your decision; the double dot goes into the other rail)
# None: buttons in the control window (recommendation in green). Or e.g. "UP1".
single_dots.choose_sensor(session, None)

# %% G. Tune the sensor
sensor_trace = sensor.tune_sensor(session)
plots.sensor_check(session, sensor_trace)

# %% H. Virtual gates, stage 1: sensor compensation
sensor.compensate_sensor(session)
checks = sensor.check_virtual_gates(session)
plots.virtual_gate_check(session, checks)

# %% Z. End: all gates to 0 V, then every line grounded (two confirmations)
# DC setup: after the ramp down the MFLI output is switched off, all 24 QSwitch lines are
# grounded (read back) and the instruments are closed: the sample can be unplugged.
# To measure again afterwards, run cell 1.
session.ground_all()

# %%
