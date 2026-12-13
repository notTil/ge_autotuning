# %% [markdown]
# # Does DS1 reach the SD gate? Sweep of SD (only via DS1) against the current UO2 -> DO2
#
# 17022 2_A2, diagnosis of 2026-12-11: DS2 is ~50 Ohm to ground, DS1 is isolated from it
# (> 0.4 GOhm). Either the DS1 bond reaches the SD gate (then SD works via DS1 alone) or it does
# not (then the voltage never arrives). A gate current cannot tell these apart, so this script
# watches the only conducting ohmic pair, UO2 -> DO2 (MFLI, 100 uV), while SD is swept:
#   1. session: SD = DS1 only, DS2 grounded on the QSwitch (config), initialise if needed (asked)
#   2. offsets of the gate currents at 0 V; reference current UO2 -> DO2 (readout switch asked)
#   3. sweep (one question): SD 0 -> SWEEP_END -> 0 in SWEEP_STEP steps (ramped as always),
#      at every point the current UO2 -> DO2 and the gate currents; stops if the gate current of
#      SD stays above GATE_LEAK_LIMIT (20 nA) -> SD back to 0 V (asked)
#   4. result: does the current follow SD? (change against the noise of the reference)
#   5. end (optional): every gate to 0 V and every line grounded (asked)
# The control window works as usual: STOP stops and ramps every gate to 0 V.
# UJ and UB2 stay locked at 0 V (config fixed_zero); they are left out of the leakage check,
# their offset current through the short drifts by ~20 nA.
# Data: config.DATA_DIR/<data_folder>/<date>/ (Qimchi), a trace with all gate currents.

# %% 0. Settings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ge_autotuning import config
from ge_autotuning.instruments import connect
from ge_autotuning.session import Session

SWEEP_END = 1.0          # V, SD (DS1) up to here (towards depletion for holes; SD bound and max_voltage 1 V)
SWEEP_STEP = 0.02        # V between two points
REF_SAMPLES = 30         # readings of the reference current at SD = 0 V (noise)
EFFECT = 5.0             # SD "acts" if the current changes by more than EFFECT x noise (and > 2 %)

assert config.SAMPLE == "022_2_A2", f"This script is for 022_2_A2, config.SAMPLE = {config.SAMPLE!r}"
assert config.SAMPLES["022_2_A2"]["gate_pins"]["SD"] == ["DS1"], "config: SD must be DS1 only"
PROJECT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RESULTS_FILE = PROJECT_DIR / "results" / "progress_022_2_A2_ds1.json"

# %% 1. Session (control window, live plot); initialise if needed (asked)
s = Session(connect("dc"), RESULTS_FILE, confirm_mode="ask", control_window=True, live_plot=True)
locked = config.SAMPLES[config.SAMPLE].get("fixed_zero", [])
checked = [g for g in config.GATE_NAMES if g not in locked]
s.guard.after_operation = lambda: s.check_gate_leakage(checked)   # without the shorted UJ, UB2
s.print_voltages()
if any(abs(v) > 1e-9 for v in s.voltages().values()):
    raise RuntimeError("Every gate must be at 0 V for this test (control window: All gates to 0 V).")

# %% 2. Offsets at 0 V and the reference current UO2 -> DO2
s.measure_gate_current_offsets()
ref = np.array([s.read_cross_current() for _ in range(REF_SAMPLES)])
i0, noise = float(ref.mean()), float(ref.std())
print(f"UO2 -> DO2 at SD = 0 V: {i0 * 1e9:+.3f} nA, noise {noise * 1e12:.1f} pA ({REF_SAMPLES} readings)")
if abs(i0) < 10 * noise:
    print("WARNING: hardly any current UO2 -> DO2: a change with SD cannot be seen. Check cell 2.")

# %% 3. Sweep SD (= DS1) 0 -> SWEEP_END -> 0 (one question)
n = int(round(SWEEP_END / SWEEP_STEP))
up = np.linspace(0.0, SWEEP_END, n + 1)[1:]
path = np.concatenate([up, up[::-1][1:], [0.0]])
volts, currents, gate_i = [], [], []
if s.live is not None:
    s.live.new_plot("SD (DS1) sweep", "SD (V)", "I UO2 -> DO2 (pA)")
try:
    with s.step("DS1 test: SD sweep against the current UO2 -> DO2"):
        title = (f"SD (only DS1) 0 -> {SWEEP_END:+.2f} -> 0 V in {SWEEP_STEP * 1e3:.0f} mV steps, current "
                 f"UO2 -> DO2 and gate currents at every point; stops at {config.GATE_LEAK_LIMIT * 1e9:.0f} nA on SD")
        with s.guard.plan(title, {"SD": (0.0, SWEEP_END)}):
            with s.live_trace("SD (DS1) sweep, current UO2 -> DO2", "SD"):
                for v in path:
                    s.physical["SD"].value(float(v))
                    i = s.read_cross_current()
                    leak = s.check_gate_leakage(["SD"])    # raises if SD keeps drawing > the limit
                    volts.append(float(v)); currents.append(i)
                    gate_i.append(leak["SD"] if leak else np.nan)
finally:
    if abs(s.voltage("SD")) > 1e-9:
        print(f"SD is at {s.voltage('SD'):+.3f} V: back to 0 V (asked).")
        s.set_voltages({"SD": 0.0}, "SD back to 0 V")
    s.progress["ds1_test"] = {"volts": volts, "current": currents, "gate_current": gate_i,
                              "reference": i0, "noise": noise}
    s.progress.save()

# %% 4. Result: does the current follow SD?
v, i, ig = np.array(volts), np.array(currents), np.array(gate_i)
k_top = int(np.argmax(v)) if len(v) else 0
delta = i - i0
biggest = float(delta[np.argmax(abs(delta))]) if len(delta) else 0.0
threshold = max(EFFECT * noise, 0.02 * abs(i0))
back = float(i[-1] - i0) if len(i) else float("nan")
print(f"Largest change of UO2 -> DO2: {biggest * 1e9:+.3f} nA ({biggest / i0 * 100:+.1f} %), "
      f"threshold {threshold * 1e9:.3f} nA; back at 0 V: {back * 1e9:+.3f} nA")
print(f"Gate current of SD (minus offset): max {np.nanmax(abs(ig)) * 1e9:.2f} nA")
if abs(biggest) > threshold:
    print("-> The current follows SD: the DS1 bond reaches the SD gate. SD is usable via DS1.")
    if abs(back) > threshold:
        print("   (not back to the start value at 0 V: hysteresis / charge traps)")
else:
    print("-> No effect of SD on UO2 -> DO2. Either the DS1 bond does not reach the SD gate, or SD does "
          "not act on this path (it runs mainly under SM). Not decided by this test.")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
ax1.plot(v[:k_top + 1], i[:k_top + 1] * 1e9, "o-", ms=3, label="up")
ax1.plot(v[k_top:], i[k_top:] * 1e9, "o-", ms=3, label="down")
ax1.axhspan((i0 - threshold) * 1e9, (i0 + threshold) * 1e9, color="0.9", label="reference ± threshold")
ax1.set(ylabel="I UO2 -> DO2 (nA)", title="SD (only DS1) against the current UO2 -> DO2")
ax1.legend(frameon=False)
ax2.plot(v, ig * 1e9, "o-", ms=3, color="tab:red")
ax2.axhline(config.GATE_LEAK_LIMIT * 1e9, color="0.5", ls="--")
ax2.set(xlabel="SD = DS1 (V)", ylabel="gate current SD (nA)")
fig.tight_layout()
plt.show()

# %% 5. End (optional): every gate to 0 V, every line grounded (asked)
# s.ground_all()
