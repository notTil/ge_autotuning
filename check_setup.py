# %% [markdown]
# # Setup check: instruments, wiring, ohmics (all gates at 0 V)
#
# Run the cells one after another. No gate voltage is changed: every QDAC channel must be
# at 0 V and stays there. Switching QSwitch relays and the MFLI output (bias) is asked first.
#
#   1. open the instruments (nothing is switched): QDAC voltages, present relay state
#   2. initialise (asked): gate lines to the QDAC, ohmics grounded, MFLI set up, output off
#   3. QDAC current of every gate line at 0 V (read only)
#  3b. noise of the gate currents: all lines recorded at once, spectra, correlations (read only)
#   4. ohmic check (asked once): the MFLI between every pair of ohmics, output on
#   5. MFLI output off, ohmics grounded (asked), close the connections
# The readings of 3. and 4. are saved for Qimchi in config.DATA_DIR/<data_folder of the sample>/<date>/.
#
# Expected for the always-on samples (hole gas at 0 V):
#   - the ohmic pair of each rail (UO1-UO2, DO1-DO2) conducts: X well above the noise,
#     phase near 0 deg. Phase near 180 deg (X < 0): set config.CURRENT_SIGN = -1.
#   - open contact: X ~ 0, only Y (cable capacitance, phase near +-90 deg)
#   - pairs across the rails (UO-DO): with the screening gates at 0 V the hole gas may
#     connect the rails, so current there is possible and no error.
# The ohmics that are not measured stay grounded.
# Sample, pins, addresses, MFLI settings: ge_autotuning/config.py

# %% 0. Settings
import itertools
import time

import numpy as np
import xarray as xr

from ge_autotuning import config, data, hardware_dc
from ge_autotuning.safety import GateGuard

SAMPLE = config.SAMPLE   # key of config.SAMPLES
SETTLE = 1.0             # s after switching, before reading (MFLI time constant 30 ms)
SAMPLES = 20             # MFLI readings per pair (averaged as vectors)
INTERVAL = 0.1           # s between two readings
MIN_CURRENT = 50e-12     # A, "conducts" needs |X| above this and above 5 x its noise
LARGE_GATE_CURRENT = 10e-9  # A, QDAC current at 0 V above this is marked (offsets of a few nA are normal)

ask = GateGuard("ask", read=lambda gate: 0.0).confirm   # one question in the terminal: y / n
writer = data.writer_for("dc", parameters=lambda: {
    "gates": {"label": "all gate voltages", "value": 0.0, "unit": "V"},
    "mfli_amplitude": {"label": "MFLI amplitude (bias)", "value": config.MFLI_AMPLITUDE, "unit": "V"},
    "mfli_frequency": {"label": "MFLI frequency", "value": config.MFLI_FREQUENCY, "unit": "Hz"},
    "mfli_time_constant": {"label": "MFLI time constant", "value": config.MFLI_TIME_CONSTANT, "unit": "s"}},
    extra=lambda: {"script": "check_setup.py"})

# %% 1. Open the instruments (nothing is switched)
setup = hardware_dc.open_setup(SAMPLE)
w = setup.wiring
nonzero = setup.channels_not_at_zero()
print(f"Sample {SAMPLE}: {w.description}")
print("QDAC channels not at 0 V:", hardware_dc.channel_list(nonzero) if nonzero else "none")
print("QSwitch relays:", setup.relay_state())
if nonzero:
    raise RuntimeError("This check needs every QDAC channel at 0 V. Ramp them down first "
                       "(ge_measurement.py cell Z, or on the QDAC).")

# %% 2. Initialise: gate lines to the QDAC, ohmics grounded, MFLI set up (output off)
ask("Initialise the DC setup", setup.initialise_plan())
setup.initialise()
setup.print_mapping()

# %% 3. QDAC current of every gate line at 0 V (read only)
# Everything is at 0 V, so no current flows through the sample: what is read are the offsets
# of the QDAC current measurement (a few nA are normal).
setup.check_relays()
time.sleep(config.GATE_CURRENT_SETTLE)
gate_of = {n: g for g, names in w.members.items() for n in names}
gate_currents = {}
for name in sorted(gate_of, key=lambda n: w.pins[n]):
    ch = setup.channel(w.pins[name])
    gate_currents[name] = float(np.mean([float(ch.read_current_A()) for _ in range(5)]))
    i = gate_currents[name]
    print(f"  pin {w.pins[name]:2d}  {name:4s} ({gate_of[name]:3s})  {i * 1e9:+7.3f} nA"
          + ("   <- large, check this line" if abs(i) > LARGE_GATE_CURRENT else ""))
names = list(gate_currents)
path = writer.save_dataset("Setup check - QDAC currents at 0 V", xr.Dataset(
    {"current": ("line", [gate_currents[n] for n in names], {"label": "QDAC current", "unit": "A"})},
    coords={"line": ("line", names, {"label": "Bond-map name", "unit": ""}),
            "pin": ("line", [w.pins[n] for n in names], {"label": "Pin = QSwitch line = QDAC channel", "unit": ""})}))
print(f"Saved: {path}")

# %% 3b. Noise of the gate currents: all gate lines recorded at the same time (read only)
# Every gate line is recorded simultaneously (one QDAC trigger, config.GATE_NOISE_SAMPLES x
# config.GATE_NOISE_APERTURE), then: noise spectrum of every line, 50 Hz, and pairs of lines whose
# fluctuations are correlated (opposite sign: current flows from one line into the other).
# Nothing is switched, all gates stay at 0 V. Repeat this cell as often as you like.
from ge_autotuning import noise
setup.check_relays()
noise_data = noise.measure_gate_noise(setup, writer)

# %% 4. Ohmic check: the MFLI between every pair of ohmics
pairs = list(itertools.combinations(w.ohmic_names, 2))     # (input, output); the rail pairs as in config
ask(f"Ohmic check: MFLI output on ({config.MFLI_AMPLITUDE * 1e6:g} uV, {config.MFLI_FREQUENCY:g} Hz), "
    f"one pair of ohmics after the other",
    [f"{a} (pin {w.pins[a]}) -> MFLI input, {b} (pin {w.pins[b]}) -> MFLI output" for a, b in pairs]
    + ["other ohmics grounded, gates stay on the QDAC at 0 V, MFLI output off while switching"])

def read_pair(inp, out):
    setup.connect_mfli((inp, out))
    time.sleep(SETTLE)
    z = []
    for _ in range(SAMPLES):
        z.append(setup.read_mfli())
        time.sleep(INTERVAL)
    return np.array(z)


rows, raw = [], {}
print(f"\n{'input':>6} {'output':>6} {'X (nA)':>9} {'Y (nA)':>9} {'|I| (nA)':>9} {'phase':>6} {'noise X (pA)':>13}")
for inp, out in pairs:
    try:
        z = read_pair(inp, out)
    except BaseException:
        setup.mfli.on(False)    # error or interrupt: no bias left on the sample
        raise
    raw[f"{inp}-{out}"] = z
    mean = z.mean()
    noise = float(z.real.std())
    conducts = abs(mean.real) > max(5 * noise, MIN_CURRENT)
    rail = next((r for r, p in w.ohmics.items() if p == (inp, out)), None)
    row = dict(input=inp, output=out, rail=rail, X=mean.real, Y=mean.imag, R=abs(mean),
               phase=float(np.degrees(np.angle(mean))), noise_X=noise, conducts=bool(conducts))
    rows.append(row)
    note = ("conducts" if conducts else "open") + (f"  ({rail}-rail pair)" if rail else "")
    if abs(mean) > 0.8 * config.MFLI_CURRENT_RANGE:
        note += "  OVERLOAD? close to the input range (config.MFLI_CURRENT_RANGE)"
    print(f"{inp:>6} {out:>6} {mean.real * 1e9:9.3f} {mean.imag * 1e9:9.3f} {abs(mean) * 1e9:9.3f} "
          f"{row['phase']:6.0f} {noise * 1e12:13.1f}   {note}")

# Summary
print()
for r in [r for r in rows if r["rail"]]:
    if not r["conducts"]:
        print(f"{r['rail']}-rail: NO current between {r['input']} and {r['output']} -> check bonds / wiring.")
    elif r["X"] * config.CURRENT_SIGN < 0:
        print(f"{r['rail']}-rail conducts, but X < 0 (phase {r['phase']:.0f} deg) -> config.CURRENT_SIGN = "
              f"{-config.CURRENT_SIGN}.")
    else:
        print(f"{r['rail']}-rail conducts: {r['X'] * 1e9:.2f} nA, phase {r['phase']:.0f} deg. OK")
for name in w.ohmic_names:
    if not any(r["conducts"] for r in rows if name in (r["input"], r["output"])):
        print(f"{name} (pin {w.pins[name]}): no current with any other ohmic -> this contact / line is open "
              f"(or every partner it was measured with).")

labels = list(raw)
z = np.array([raw[k] for k in labels])          # (pair, reading)
path = writer.save_dataset("Setup check - ohmics at 0 V", xr.Dataset(
    {"X": (("pair", "reading"), z.real, {"label": "In-phase current X", "unit": "A"}),
     "Y": (("pair", "reading"), z.imag, {"label": "Quadrature current Y", "unit": "A"})},
    coords={"pair": ("pair", labels, {"label": "Ohmics (MFLI input-output)", "unit": ""}),
            "reading": ("reading", np.arange(z.shape[1]), {"label": "Reading", "unit": ""})}))
print(f"Saved: {path}")

# %% 5. MFLI output off, every line grounded, close the connections
# All gates are at 0 V during this check. Afterwards the sample can be unplugged;
# ge_measurement.py cell 1 connects the gate lines to the QDAC again (after a question).
ask("MFLI output off, every line grounded", setup.shutdown_plan())
setup.shutdown()

# %%
