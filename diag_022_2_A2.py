# %% [markdown]
# # Diagnosis of 17022 2_A2 in the fridge: resistance of every gate line
#
# Situation (setup check 2026-12-11, all gates at 0 V):
#   - QDAC high current range: UJ (pin 7) +104 uA, UB2 (pin 9) -88 uA, DS2 (pin 21) +134 uA
#     -> hard shorts (few Ohm) at 0 V; the low range (200 nA) was saturated on these lines
#   - ohmics: only UO2-DO2 conducts (19 nA); UO1 (pin 17) and DO1 (pin 20) open
#
# This script finds out, line by line, where each gate line is connected:
#   1. open the instruments; initialise if needed (asked): gate lines on the QDAC, rest grounded
#   2. baseline at 0 V of every gate line in the low and the high current range (read only)
#   3. resistance test (asked once): ONE gate line after the other is stepped
#      0 -> +0.1 -> +0.3 -> +1 -> +3 -> +10 mV (all other lines stay at 0 V), then back to 0.
#      The current change of the stepped line gives its resistance to everything else
#      (R = V / dI); the current changes of the OTHER lines show where the current goes:
#      a line with the opposite change is the partner of a short (or the other pad of the
#      same electrode), the rest flows to ground (ohmics, grounded lines, fridge).
#      A line stops stepping as soon as it draws DI_ENOUGH more than at 0 V (enough for R);
#      everything stops if any line draws more than I_ABORT.
#   4. summary: R of every line, partners, what is usable for tuning
#   5. end: every line grounded, instruments closed (asked)
#
# Voltages: at most V_STEPS[-1] = 10 mV on one line at a time, set directly on the QDAC line
# (not via the tuning session: the two pads of one electrode must be tested separately).
# Lines that draw more than the low range can show are measured in the high range.
# Power at the sample: at most 10 mV x DI_ENOUGH = 0.1 uW, only for a moment.
# The readings are saved for Qimchi in config.DATA_DIR/<data_folder of the sample>/<date>/.

# %% 0. Settings
import time

import numpy as np
import xarray as xr

from ge_autotuning import config, data, hardware_dc
from ge_autotuning.safety import GateGuard

SAMPLE = config.SAMPLE            # must be "022_2_A2"
V_STEPS = [0.1e-3, 0.3e-3, 1e-3, 3e-3, 10e-3]   # V, test voltages of one line (others at 0 V)
DI_ENOUGH = 10e-6                 # A, a line drawing this much more than at 0 V stops stepping
I_ABORT = 1e-3                    # A, any line above this: everything back to 0 V, stop
SETTLE = 0.3                      # s after every voltage step
READS = 10                        # readings averaged per point (NPLC 1 = 20 ms each)
LOW_MAX = 190e-9                  # A, |I| above this in the low range (200 nA): use the high range
PARTNER_SHARE = 0.1               # another line taking > 10 % of the current (opposite sign) = partner
R_SHORT = 1e6                     # Ohm, below this a line counts as shorted (not usable)

assert SAMPLE == "022_2_A2", f"This script is for 022_2_A2, config.SAMPLE = {SAMPLE!r}"
ask = GateGuard("ask", read=lambda gate: 0.0).confirm   # one question in the terminal: y / n
writer = data.writer_for("dc", parameters=lambda: {
    "v_max": {"label": "largest test voltage", "value": V_STEPS[-1], "unit": "V"}},
    extra=lambda: {"script": "diag_022_2_A2.py"})

# %% 1. Open the instruments; initialise if needed (asked)
setup = hardware_dc.open_setup(SAMPLE)
w = setup.wiring
q = setup.qdac
nonzero = setup.channels_not_at_zero()
print(f"Sample {SAMPLE}: {w.description}")
print("QSwitch relays:", setup.relay_state())
if nonzero:
    raise RuntimeError("QDAC channels not at 0 V: " + hardware_dc.channel_list(nonzero)
                       + ". This test starts from all lines at 0 V.")
if not setup.ready:
    ask("Initialise the DC setup", setup.initialise_plan())
    setup.initialise()
setup.connect_mfli(None)                 # MFLI output off, on no ohmics
setup.check_relays()

gate_of = {n: g for g, names in w.members.items() for n in names}
name_of = {w.pins[n]: n for n in gate_of}
lines = sorted(name_of)                  # every gate line (pin numbers)
rng = {n: config.QDAC_CURRENT_RANGE for n in lines}


def set_range(n: int, r: str):
    q.write(f"sens{n}:rang {r}")
    rng[n] = r


def read() -> dict:
    """Mean current (A) of every gate line over READS readings (one query per reading)."""
    acc = {n: 0.0 for n in lines}
    for _ in range(READS):
        for n, i in setup.read_line_currents(lines).items():
            acc[n] += i / READS
    return acc


def label(n: int) -> str:
    return f"{name_of[n]:4s} (pin {n:2d})"


# %% 2. Baseline at 0 V: low and high range (read only)
time.sleep(config.GATE_CURRENT_SETTLE)
base_low = read()
for n in lines:
    set_range(n, "high")
time.sleep(0.5)
base_high = read()
for n in lines:                           # back; lines beyond the low range stay in the high range
    set_range(n, "high" if abs(base_low[n]) > LOW_MAX else "low")
print(f"\n{'line':14s} {'low range':>12s} {'high range':>12s}   measured in")
for n in lines:
    print(f"{label(n):14s} {base_low[n] * 1e9:+10.2f} nA {base_high[n] * 1e6:+10.3f} uA   {rng[n]}"
          + ("   <- beyond the low range: short?" if rng[n] == "high" else ""))
writer.save_dataset("Diagnosis - gate line currents at 0 V, low and high range", xr.Dataset(
    {"current_low": ("line", [base_low[n] for n in lines], {"label": "QDAC current, low range", "unit": "A"}),
     "current_high": ("line", [base_high[n] for n in lines], {"label": "QDAC current, high range", "unit": "A"})},
    coords={"line": ("line", [name_of[n] for n in lines], {"label": "Bond-map name", "unit": ""}),
            "pin": ("line", lines, {"label": "Pin = QSwitch line = QDAC channel", "unit": ""})}))

# %% 3. Resistance test: one line after the other, up to 10 mV (asked once)
ask("Resistance test of every gate line",
    [f"one line after the other: 0 -> " + " -> ".join(f"+{v * 1e3:g}" for v in V_STEPS) + " mV -> 0, "
     f"all other lines stay at 0 V",
     f"a line stops stepping when it draws {DI_ENOUGH * 1e6:g} uA more than at 0 V; "
     f"any line above {I_ABORT * 1e3:g} mA: all back to 0 V, stop",
     f"lines: " + ", ".join(label(n).replace("  ", " ") for n in lines),
     "ohmics stay grounded, MFLI output off"])


def ladder(n: int):
    """Step line n up the voltage ladder. Returns (voltages, current changes {line: [dI]}, saturated)."""
    ch = setup.channel(n)
    i0 = read()
    volts, d_i, saturated = [], {m: [] for m in lines}, False
    try:
        for v in V_STEPS:
            ch.dc_constant_V(v)
            time.sleep(SETTLE)
            i = read()
            if max(abs(x) for x in i.values()) > I_ABORT:
                raise RuntimeError(f"{label(n)} at +{v * 1e3:g} mV: a line draws more than "
                                   f"{I_ABORT * 1e3:g} mA: "
                                   + ", ".join(f"{name_of[m]} {x * 1e6:+.1f} uA" for m, x in i.items() if abs(x) > I_ABORT))
            if rng[n] == "low" and abs(i[n]) > LOW_MAX:
                saturated = True              # beyond the low range: repeat in the high range
                break
            volts.append(v)
            for m in lines:
                d_i[m].append(i[m] - i0[m])
            if abs(i[n] - i0[n]) > DI_ENOUGH:
                break
    finally:
        ch.dc_constant_V(0.0)
        time.sleep(SETTLE)
    return volts, d_i, saturated


results = {}
try:
    for n in lines:
        volts, d_i, saturated = ladder(n)
        line_range = rng[n]
        if saturated:                         # repeat with EVERY line in the high range, so that
            print(f"  {label(n)}: beyond the low range, repeated with all lines in the high range")
            before = dict(rng)                # the partner lines are not clipped either
            for m in lines:
                set_range(m, "high")
            time.sleep(0.5)
            volts, d_i, saturated = ladder(n)
            line_range = "high"
            for m in lines:
                set_range(m, before[m])
            time.sleep(0.5)
        v = np.array(volts)
        di = np.array(d_i[n])
        slope = float(np.dot(v, di) / np.dot(v, v)) if len(v) else float("nan")   # dI/dV, fit through 0
        noise = float(np.std(di - slope * v)) if len(v) > 2 else 0.0
        threshold = max(5 * noise, 50e-12 if line_range == "low" else 50e-9)       # smallest dI counted
        resolved = bool(len(v)) and abs(di[-1]) > threshold
        r = 1.0 / slope if resolved and slope != 0 else float("inf")
        last = {m: d_i[m][-1] for m in lines if d_i[m]}
        partners = {m: x for m, x in last.items() if m != n and resolved and x * di[-1] < 0
                    and abs(x) > PARTNER_SHARE * abs(di[-1])}
        to_ground = (1 + sum(partners.values()) / di[-1]) if resolved else float("nan")
        results[n] = {"volts": volts, "d_i": d_i, "r": r, "partners": partners, "to_ground": to_ground,
                      "range": line_range, "v_max": volts[-1] if volts else 0.0}
        text = (f"R = {r:10.3g} Ohm" if np.isfinite(r) else f"R > {(volts[-1] if volts else V_STEPS[-1]) / threshold:.2g} Ohm (no current)")
        extra = "" if not partners else "   partners: " + ", ".join(
            f"{name_of[m]} {-x / di[-1] * 100:.0f} %" for m, x in partners.items())
        if resolved:
            extra += f"   to ground: {to_ground * 100:.0f} %"
        print(f"  {label(n)}  up to +{results[n]['v_max'] * 1e3:g} mV ({line_range} range): {text}{extra}")
finally:
    for n in lines:
        setup.channel(n).dc_constant_V(0.0)
    print("All gate lines at 0 V.")

# %% 4. Summary: what is usable
print("\nSummary (R = resistance of the line to everything else at mK):")
bad, pads = [], []
for n, res in results.items():
    g = gate_of[name_of[n]]
    partner_names = [name_of[m] for m in res["partners"]]
    same_gate = [p for p in partner_names if gate_of[p] == g]
    if np.isfinite(res["r"]) and res["r"] < R_SHORT:
        if partner_names and len(same_gate) == len(partner_names) and res["to_ground"] < 0.1:
            pads.append(name_of[n])
            verdict = f"OK: connected only to the other pad of {g} (expected)"
        else:
            bad.append(name_of[n])
            verdict = "SHORTED" + (f" to {', '.join(partner_names)}" if partner_names else "") + (
                f", {res['to_ground'] * 100:.0f} % to ground" if res["to_ground"] > 0.1 else "")
    else:
        verdict = "OK (isolated)"
    print(f"  {label(n)} [{g:3s}]  {verdict}")
bad_gates = sorted({gate_of[b] for b in bad})
print(f"\nShorted lines: {bad or 'none'}  -> logical gates that must stay at 0 V: {bad_gates or 'none'}")
print(f"Pads of one electrode connected to each other (fine): {pads or 'none'}")

names = [name_of[n] for n in lines]
d = np.full((len(lines), len(V_STEPS), len(lines)), np.nan)
for a, n in enumerate(lines):
    for k in range(len(results[n]["volts"])):
        for b, m in enumerate(lines):
            d[a, k, b] = results[n]["d_i"][m][k]
path = writer.save_dataset("Diagnosis - resistance test of the gate lines", xr.Dataset(
    {"d_current": (("stepped", "step", "line"), d, {"label": "Current change (stepped line at V_step, others 0 V)", "unit": "A"}),
     "resistance": ("stepped", [results[n]["r"] for n in lines], {"label": "Resistance of the stepped line", "unit": "Ohm"})},
    coords={"stepped": ("stepped", names, {"label": "Stepped line", "unit": ""}),
            "line": ("line", names, {"label": "Bond-map name", "unit": ""}),
            "step": ("step", np.array(V_STEPS), {"label": "Test voltage", "unit": "V"})}))
print(f"Saved: {path}")

# %% 5. End: every line grounded, instruments closed (asked)
for n in lines:
    set_range(n, config.QDAC_CURRENT_RANGE)
ask("MFLI output off, every line grounded", setup.shutdown_plan())
setup.shutdown()
