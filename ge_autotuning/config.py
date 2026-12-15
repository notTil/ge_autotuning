"""Everything that is specific to our samples and our setup. Edit this file, not the scripts.

Sections
--------
1. Carrier and gate layout
2. Samples and wiring: instruments, bond map                         (TODO: fridge values)
3. Current readout: MFLI settings, sign                              (TODO: check)
4. Safety limits                                                     (TODO: check)
5. Tuning parameters, one block per step of ge_measurement.py
6. Derived values and small helpers                                  (no need to change)

All voltages are PHYSICAL voltages in V. Holes: accumulation at negative voltages,
depletion at positive voltages. The present samples are "always on": the hole gas
is accumulated at 0 V, the rails pinch off at positive voltages (~ +1.1 V at 4 K).

The other modules read these values when they need them (``config.NAME``), so a
value can also be changed in a running session, e.g. ``config.TARGET_CURRENT = 80e-12``.
"""

from typing import Dict, List, Optional, Tuple

# =============================================================================
# 1. Carrier and gate layout (names as in the 4 K measurements of 022_2_A2)
# =============================================================================
CARRIER = "holes"         # "holes" or "electrons"

# Per rail: top gate T (accumulation of the reservoirs; T1 and T2 are separate lines
# but are always set together -> one logical gate, see SAMPLES[...]["gate_pins"]),
# barriers B1, J (between the dots), B2 and plungers P1, P2.
# The top gates are NOT the ohmic contacts: every rail has its own two ohmics.
RAILS = {
    "u": {"top": "UT", "barriers": ["UB1", "UJ", "UB2"], "plungers": ["UP1", "UP2"]},
    "d": {"top": "DT", "barriers": ["DB1", "DJ", "DB2"], "plungers": ["DP1", "DP2"]},
}
# Screening gates (one electrode each; SU and SD have two bond pads, SM1 and SM2 are shorted
# on the chip). Order: above the u-rail, between the rails, below the d-rail.
SCREENING_GATES = ["SU", "SM", "SD"]
# Proposal for the question at the start of step A (from the 4 K pre-characterisation:
# at +0.4 V both rails still carry ~2 nA, at +0.5 V the u-rail is closed).
SCREENING_VOLTAGES = {"SU": 0.4, "SM": 0.4, "SD": 0.4}

# =============================================================================
# 2. Samples and wiring (DC setup: QDAC-II + QSwitch + MFLI, see hardware_dc.py)
# =============================================================================
# Wiring as in the 4 K dipper: carrier pin n = QSwitch line n = QDAC channel n.
# Every gate line is on the QDAC, ohmics and unbonded pins are grounded, the MFLI is
# connected to the two ohmics of one rail at a time.

# The sample that is measured now (key of SAMPLES).
SAMPLE = "022_2_A2"   # "11030_A3" before (2026-12-09/10)

# Instruments of the fridge measurement PC (checked: COM ports, MFLI serial, breakouts)
HARDWARE_FRIDGE = {
    "qdac_address": "ASRL4::INSTR",      # QDAC-II on COM4
    "qdac_visalib": None,                # None: NI-VISA (as on the dipper); "@py" if NI-VISA is not installed
    "qswitch_address": "ASRL3::INSTR",   # QSwitch on COM3
    "qswitch_visalib": "@py",            # pyvisa backend of the QSwitch
    "mfli_host": "localhost",            # LabOne data server
    "mfli_serial": "DEV7131",
    "mfli_input_breakout": 1,            # QSwitch breakout (BNC 1..8) -> MFLI Signal Input I (current)
    "mfli_output_breakout": 2,           # QSwitch breakout -> MFLI Signal Output +V
}

# Bond map of IHPCVD11030 A3 (in the fridge): name -> carrier pin. All 24 pins bonded;
# both pads of the middle screening gate (MS1, MS2) are bonded.
PINS_11030_A3 = {
    "DS2": 1, "DT2": 2, "DO2": 3, "MS2": 4, "UO2": 5,
    "UT2": 6, "US2": 7, "UB2": 8, "UP2": 9, "UJ": 10,
    "UP1": 11, "UB1": 12, "US1": 13, "UT1": 14, "UO1": 15,
    "MS1": 16, "DO1": 17, "DT1": 18, "DS1": 19, "DB1": 20,
    "DP2": 21, "DJ": 22, "DP1": 23, "DB2": 24,
}

# Bond map of IHPCVD17022 2_A2 (in the fridge, from the user 2026-12-11): name -> carrier pin.
# All 24 pins bonded; both pads of the middle screening gate (MS1, MS2) are bonded.
PINS_17022_2_A2 = {
    "DB2": 1, "DO2": 2, "MS2": 3, "DT2": 4,
    "UT2": 5, "UO2": 6,
    "UJ": 7, "US2": 8, "UB2": 9, "UP2": 10,
    "US1": 11, "UP1": 12, "UB1": 13, "UT1": 14, "MS1": 15, "DT1": 16,
    "UO1": 17, "DP1": 18, "DJ": 19, "DO1": 20, "DS2": 21, "DB1": 22, "DS1": 23, "DP2": 24,
}

# Per sample:
#   pins         bond map: name -> carrier pin. Pins that are not listed are grounded.
#   gate_pins    logical gate of the tuning -> names in "pins" (a gate that is not listed has
#                the same name). All names of one logical gate ALWAYS get the same voltage and
#                their QDAC currents are added (two pads of one electrode show opposite
#                currents, that is no leak).
#   ohmics       rail -> (MFLI input, MFLI output)
#   max_voltage  |V| hard limit of the gate lines, checked at every set, independent of the
#                bounds in section 4: screening gates / all other gates
SAMPLES = {
    "11030_A3": {
        "description": "IHPCVD11030 A3, always on (setup check: all ohmic pairs ~16 nA at 0 V)",
        "hardware": HARDWARE_FRIDGE,
        "pins": PINS_11030_A3,
        "gate_pins": {
            "UT": ["UT1", "UT2"], "DT": ["DT1", "DT2"],   # two top gates per rail, used as one
            "SU": ["US1", "US2"], "SD": ["DS1", "DS2"],   # two pads of one electrode
            "SM": ["MS1", "MS2"],                          # two pads of one electrode
        },
        "ohmics": {"u": ("UO1", "UO2"), "d": ("DO1", "DO2")},
        "max_voltage": {"screening": 1.0, "rail": 3.0},
        "wafer_id": "IHPCVD11030",     # metadata of the data files (Qimchi)
        "data_folder": r"IHPCVD11\DQD_v6\030_1_A3",  # in DATA_DIR: <wafer series>\<design>\<sample>
        "device_type": "DQD",
    },
    "022_2_A2": {
        "description": "IHPCVD17022 2_A2, always on; UJ-UB2 shorted (~100 Ohm), DS2 to ground (~50 Ohm), "
                       "pin 22 (DB1) ~6 kOhm to DO1 (2026-12-13; 975 kOhm on 2026-12-11), pin 17 (UO1) "
                       "open; two separate conducting islands: UO2-DO2 and DO1-pin 22",
        "hardware": HARDWARE_FRIDGE,
        "pins": PINS_17022_2_A2,
        "gate_pins": {
            "UT": ["UT1", "UT2"], "DT": ["DT1", "DT2"],   # two top gates per rail, used as one
            "SU": ["US1", "US2"],                          # two pads of one electrode
            "SD": ["DS1"],      # DS2 is ~50 Ohm to ground and isolated from DS1: not in a gate, so the
                                # QSwitch grounds it; SD only via DS1 (diag_ds1_022_2_A2.py tests if it acts)
            "SM": ["MS1", "MS2"],                          # two pads of one electrode
        },
        "ohmics": {"u": ("UO1", "UO2"), "d": ("DO1", "DO2")},
        "cross_pair": ("UO2", "DO2"),   # the only conducting ohmic pair (UO1, DO1 open)
        "max_voltage": {"screening": 1.0, "rail": 3.0},
        "wafer_id": "IHPCVD17022-2",   # metadata of the data files (Qimchi)                   TODO check
        "data_folder": r"IHPCVD17\DQD_v6\022_2_A2",  # in DATA_DIR: <wafer series>\<design>\<sample>
        # locked at 0 V (DCGates.set refuses anything else): UJ and UB2 are connected by ~100 Ohm
        # (diag_022_2_A2.py, 2026-12-11); different voltages on them drive mA through the short.
        # DB1 (pin 22) conducts ~6 kOhm to the ohmic DO1 (diag_lines.py, diag_ohmics.py, 2026-12-13):
        # as a gate it would drive ~170 uA per volt into DO1. Either pin 22 is really an ohmic (bond
        # map swapped with pin 17?) or the DB1 gate is shorted to DO1. diag_paths.py biases it on purpose.
        "fixed_zero": ["UJ", "UB2", "DB1"],
        "device_type": "DQD",
    },
    "sample_2": {                                                                  # TODO
        "description": "second sample in the fridge",
        "hardware": HARDWARE_FRIDGE,
        "pins": None,                                      # bond map of this sample
        "gate_pins": {"UT": ["UT1", "UT2"], "DT": ["DT1", "DT2"]},
        "ohmics": {"u": ("UO1", "UO2"), "d": ("DO1", "DO2")},
        "max_voltage": {"screening": 1.0, "rail": 3.0},
        "wafer_id": None,
        "device_type": None,
    },
}

# Measurement data for Qimchi (https://qimchi.squad-lab.org/, as with qanary in the dipper):
# every scan and every live trace is saved as a Zarr dataset in DATA_DIR/<data_folder>/<date>/
# (data_folder per sample, e.g. IHPCVD11/DQD_v6/052_1_A1)
# (simulation: <project>/data_sim/). Open DATA_DIR in Qimchi. QIMCHI_LIVE: running measurements
# in Qimchi's Live panel; needs the package qimchi-connect (Python >= 3.13), otherwise only files.
SAVE_DATA = True
DATA_DIR = r"C:\Data"           # measurement PC 2 (PC 1: E:\SQUAD\data)
CRYOSTAT = "eve"
QIMCHI_LIVE = True

# =============================================================================
# 3. Current readout (MFLI current input on the ohmics of one rail)
# =============================================================================
# Set when the DC setup is initialised (values of the dipper measurements).
MFLI_FREQUENCY = 168.0        # Hz
MFLI_AMPLITUDE = 100e-6       # V, AC excitation at the MFLI output (= bias at the sample)
MFLI_TIME_CONSTANT = 30e-3    # s
MFLI_FILTER_ORDER = 3
MFLI_SINC = True
MFLI_CURRENT_RANGE = 100e-9   # A, range of the current input
QDAC_CURRENT_RANGE = "low"    # current measurement range of every QDAC channel
# Noise of the gate currents (noise.py, check_setup.py cell 3b): every gate line recorded at
# once (one QDAC trigger), GATE_NOISE_SAMPLES consecutive readings of GATE_NOISE_APERTURE each.
GATE_NOISE_SAMPLES = 4000          # 4000 x 1 ms = 4 s: spectrum ~2 Hz ... 500 Hz
GATE_NOISE_APERTURE = 1e-3         # s, integration time per reading (= sample interval)
GATE_NOISE_BAND = (5.0, 45.0)      # Hz, "white" noise level = median spectrum in this band (below 50 Hz)
GATE_NOISE_CORRELATION = 0.7       # |r| above this: two lines are listed as correlated

MFLI_QUANTITY = "x"           # "x" (in phase, = R cos P) or "r"
BIAS_AT_SAMPLE = MFLI_AMPLITUDE  # V, only for the log
TO_AMPERE = 1.0               # reading -> A (1 for the MFLI current input)
CURRENT_SIGN = +1             # -1 if X reads negative while the rail conducts (step A warns)  TODO
SETTLE_TIME = 0.1             # s, wait before every reading (30 ms, 3rd order: ~0.1-0.2 s)    TODO

# =============================================================================
# 4. Safety limits
# =============================================================================
# Keep the bounds inside SAMPLES[...]["max_voltage"] (1 V screening, 3 V rail gates); the
# hardware code refuses every value beyond it.
DEFAULT_BOUNDS = (-0.5, 2.5)  # V, (min, max) for every gate                                 TODO
GATE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "SU": (-0.5, 1.0), "SM": (-0.5, 1.0), "SD": (-0.5, 1.0),                               # TODO
}
RAMP_STEP = 0.01          # V, larger changes are ramped in steps of this size              TODO
RAMP_DELAY = 0.02         # s, wait between two ramp steps (0 in the simulation)            TODO
CURRENT_ABORT = 50e-9     # A, stop everything if the rail current |I| exceeds this         TODO
# STOP button in the control window: True = stop the running operation, then ramp EVERY gate
# to 0 V (ramped as always, no extra question: pressing STOP is the confirmation; STOP during
# that ramp down is ignored). False = only stop, the gates stay where they are.
STOP_TO_ZERO = True
# Gate currents (QDAC): compared with their offsets at 0 V (measured in step A, the QDAC has
# offsets of up to a few nA). After a voltage step the lines carry a charging current that
# decays (fridge, 2026-12-09: several nA during the leakage sweeps): a current above the limit is
# read again every GATE_CURRENT_SETTLE for up to LEAK_RECHECK_TIME; only if it stays above, it is
# a leak. Used in the leakage test (A2) and after every confirmed operation.
GATE_LEAK_LIMIT = 20e-9   # A, |I_gate - offset| staying above this = leakage -> stop       TODO
GATE_CURRENT_SETTLE = 1.0 # s, wait before reading gate currents (cable charging after a step)
LEAK_RECHECK_TIME = 10.0  # s, a current above the limit gets this long to decay
# The currents of ALL gates (minus offsets) are saved with every point of every measurement
# (variables I_gate_<gate> in each data file): leakage can be found afterwards. DC: one QDAC
# query for all channels per point (~ tens of ms).
LOG_GATE_CURRENTS = True

# =============================================================================
# 5. Tuning parameters
# =============================================================================
# ---- noise -> current thresholds -------------------------------------------------
# The noise of each rail is measured with a closed rail (always-on samples: right after
# the turn-on search in step B). Every "no current" threshold (ZERO_LEVEL,
# CORNER_ZERO_LEVEL) is then at least NOISE_FACTOR x noise; the values here are the minimum.
NOISE_SAMPLES = 100       # current readings per rail
NOISE_FACTOR = 5

# ---- A2. gate leakage test (gate currents measured by the QDAC) ---------------------------
# Every gate alone: present value -> LEAK_TEST_RANGE[0] -> back -> LEAK_TEST_RANGE[1] -> back
# (clipped to its bounds), all other gates stay where they are. A gate current change above
# GATE_LEAK_LIMIT (after LEAK_RECHECK_TIME) stops that sweep. Without QDAC current measurement (simulation of an old
# setup) the rail currents are used instead (needs closed rails).
LEAK_TEST = True
LEAK_TEST_RANGE = (0.0, 2.0)   # V                                                            TODO
LEAK_TEST_STEP = 0.1      # V between two current readings

# ---- A. isolation of the rails (after the screening voltages are set) ---------------------
# The readout is connected between an ohmic of the u-rail and one of the d-rail (the other two
# grounded): current flows only if the hole gas connects the rails. Above ISOLATION_LIMIT,
# ISOLATION_GATE (the screening gate between the rails) is swept towards depletion (one
# confirmation, at most to its bound) until the current is below the limit, then
# ISOLATION_MARGIN further. 11030_A3 at 0 V: ~16 nA between the rails (100 uV).
ISOLATION_CHECK = True
ISOLATION_GATE = "SM"
ISOLATION_LIMIT = 100e-12 # A, "isolated" below this                                       TODO
ISOLATION_STEP = 0.01     # V between two readings of the sweep
ISOLATION_MARGIN = 0.05   # V further into depletion after the rails separated
ISOLATION_SAMPLES = 20    # readings for the mean before and after

# ---- B. turn-on ---------------------------------------------------------------------
# If a rail already conducts at the start (always-on sample), the turn-on is searched
# towards depletion: all rail gates together until the current falls below TARGET_CURRENT
# (never beyond TURN_ON_LIMIT). Otherwise the rail is accumulated from ACCUM_START with
# the toolkit's ScaledAccumulationTuner.
TARGET_CURRENT = 100e-12  # A                                                                 TODO
TURN_ON_LIMIT = 1.8       # V, the depletion search never goes beyond this                  TODO
TURN_ON_STEP = 0.005      # V between two readings of the depletion search
NOISE_MARGIN = 0.1        # V further into depletion after the turn-on to measure the noise
ACCUM_START = 0.0         # V, start of the accumulation (only for samples that are off at 0 V)
ACCUM_MAX_STEP = 0.2      # V, longest sweep per tuner step (= one confirmation)
ACCUM_RESOLUTION = 200    # points per V
ACCUM_MAX_STEPS = 20
# Hysteresis loop of all rail gates together: turn-on -> turn-on + OVERDRIVE (open) ->
# HYSTERESIS_DEPTH beyond the turn-on (closed) -> turn-on. Compares where the current crosses
# HYSTERESIS_LEVEL x TARGET_CURRENT on the way closed and on the way open.
# The loop also is the conditioning: the rail has seen turn-on + OVERDRIVE (the strongest
# accumulation that step D needs) BEFORE step C measures the pinch-offs.
HYSTERESIS_CHECK = True
HYSTERESIS_LEVEL = 0.5
HYSTERESIS_DEPTH = 0.1    # V into depletion beyond the turn-on (the turn-on search went there already)
HYSTERESIS_WARN = 0.02    # V, warn if the two crossings differ by more                     TODO
CONDITION_RAILS = True    # without hysteresis check: only the conditioning (turn-on + OVERDRIVE and back)

# ---- C. pinch-off -------------------------------------------------------------
# Measured at the working point of step D: all rail gates at turn-on + OVERDRIVE.
ZERO_LEVEL = 20e-12       # A, "pinched off" below this                                     TODO
PINCH_RESOLUTION = 200    # points per V
PINCH_LIMIT = 2.2         # V, a pinch-off sweep never goes beyond this voltage             TODO
                          # (depletion side: holes -> more positive; None = up to the gate bound)
PINCH_OFF_TOP_GATES = False  # the top gates do not pinch off (4 K: not up to 2 V)

# ---- D. single dots -----------------------------------------------------------
PLUNGERS_TO_TUNE = ["UP1", "UP2", "DP1", "DP2"]
OVERDRIVE = 0.2           # V, rail gates this far beyond turn-on (accumulation side)
OTHER_RAIL_VOLTAGE: Optional[float] = None  # V for the other rail's gates while a dot is tuned,
                          # None = leave them (always-on: 0 V would make the other rail fully conducting)
# The corner finder runs twice: coarse (find the corner roughly; pairs of barriers
# pinch off much earlier than single ones when there is a lot of cross talk), then
# fine. CORNER_SCAN_COARSE = None skips the coarse stage.
CORNER_SCAN_COARSE = dict(x_range=0.8, y_range=0.8, x_points=33, y_points=33)
CORNER_SCAN = dict(x_range=0.3, y_range=0.3, x_points=31, y_points=31)
CORNER_ZERO_LEVEL = 50e-12  # A, "conducting" above this
CORNER_STEPS = 10
OVERVIEW_SCAN = dict(x_range=0.4, y_range=0.4, x_points=41, y_points=41)
PLUNGER_RANGE = 0.5       # V, plunger sweep width, centred on the operating point
PLUNGER_POINTS = 401
# Plunger walk: the barriers' cross talk can deplete the region under the plunger, then
# the Coulomb peaks lie further in accumulation than the first sweep window. The window
# moves by PLUNGER_WALK_STEP into accumulation until it shows PLUNGER_WALK_GOOD_PEAKS
# regular peaks (at most PLUNGER_WALK_MAX windows, never beyond the gate bound).
PLUNGER_WALK_STEP = 0.25  # V
PLUNGER_WALK_MAX = 4
PLUNGER_WALK_GOOD_PEAKS = 5
DOT_RETRIES = 1           # no dot in any window -> corner finder again (plunger at the best window), walk again
USE_TOOLKIT_SCORE = False  # extra plunger sweep for the toolkit's sensor score
MIN_PEAKS = 3             # a dot counts as formed with at least this many Coulomb peaks ...
MAX_SPACING_CV = 0.35     # ... whose spacing varies by at most this (std / mean)

# ---- G. sensor tuning ---------------------------------------------------------
SENSOR_REFIND_CORNER = True  # corner finder on the sensor barriers first (the DQD rail changed)
SENSOR_SLOPE_2D = 2e-8     # A/V, target slope in the barrier-barrier scan                  TODO
SENSOR_SLOPE_1D = 2e-8     # A/V, target slope on the plunger flank (20 pA/mV)              TODO
SENSOR_2D_SCAN = dict(x_range=0.10, y_range=0.10, x_points=41, y_points=41)
SENSOR_1D_SCAN = dict(x_range=0.10, x_points=201)
SENSOR_STEPS = 5           # max tuner steps for the 2D and for the 1D slope tuner

# ---- H. virtual gates, stage 1 = sensor compensation ------------------------------
COMPENSATED_GATES: Optional[List[str]] = None  # None = both DQD plungers + middle barrier
LEVERARM_SCAN = dict(      # 2D scans sensor plunger (x) vs each compensated gate (y)
    basis_gate_rng=0.06, basis_gate_points=301,   # sensor plunger: range (V) / points
    other_gates_rng=0.04, other_gates_n_steps=9,  # compensated gate: range (V) / steps
)
COMPENSATION_SOURCE = "toolkit"  # "toolkit" (lever arm evaluators) or "own" (peak tracking)
VERIFY_SCAN = dict(x_range=0.06, x_points=121, y_range=0.1, y_points=21)  # check: lines vertical?

# ---- saving -------------------------------------------------------------------
SAVE_TOOLKIT_DATA = True  # toolkit DataItems -> <project>/tuning_framework/<date>/data

# =============================================================================
# 6. Derived values and helpers (no need to change)
# =============================================================================
POLARITY = -1 if CARRIER == "holes" else +1  # sign of the accumulation direction

# gates of each rail along the channel: top, B1, P1, J, P2, B2
RAIL_GATES = {r: [c["top"], c["barriers"][0], c["plungers"][0], c["barriers"][1], c["plungers"][1], c["barriers"][2]]
              for r, c in RAILS.items()}
GATE_NAMES = SCREENING_GATES + [g for r in RAILS for g in RAIL_GATES[r]]
PLUNGERS = [p for c in RAILS.values() for p in c["plungers"]]
TOP_GATES = [c["top"] for c in RAILS.values()]


def rail_of(gate: str) -> Optional[str]:
    """Rail of a gate (also for virtual gates "v<gate>"), None for screening gates."""
    if gate not in GATE_NAMES and gate[1:] in GATE_NAMES:
        gate = gate[1:]
    return next((r for r, gates in RAIL_GATES.items() if gate in gates), None)


def other_rail(rail: str) -> str:
    return next(r for r in RAILS if r != rail)


def neighbours(plunger: str) -> Tuple[str, str]:
    """The two barriers left and right of a plunger."""
    b = RAILS[rail_of(plunger)]["barriers"]
    return (b[0], b[1]) if plunger == RAILS[rail_of(plunger)]["plungers"][0] else (b[1], b[2])


def role_of(gate: str) -> str:
    """"screening", "top", "barrier" or "plunger"."""
    if gate in SCREENING_GATES:
        return "screening"
    rail = RAILS[rail_of(gate)]
    if gate == rail["top"]:
        return "top"
    return "barrier" if gate in rail["barriers"] else "plunger"


def bounds_of(gate: str) -> Tuple[float, float]:
    return GATE_BOUNDS.get(gate, DEFAULT_BOUNDS)


def pinch_off_gates(rail: str) -> List[str]:
    """Gates of `rail` whose pinch-off is measured in step C."""
    return [g for g in RAIL_GATES[rail] if PINCH_OFF_TOP_GATES or role_of(g) != "top"]
