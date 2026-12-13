# %% [markdown]
# # Where are the ohmics really? MFLI between every source ohmic and every other line
#
# Check of the bond map: a line that is really an ohmic contact conducts through the hole gas
# (always-on samples: conducting at 0 V) to the other ohmics - an IN-PHASE current (X, phase ~0).
# A gate line only couples capacitively (Y, phase ~90 deg, pA) or not at all.
#   pass 1: MFLI output on each configured ohmic ("source"), MFLI current input on EVERY other line
#           one after the other -> which lines conduct like ohmics?
#   pass 2 (optional, ALL_PAIRS): every pair of lines that conducted in pass 1, plus the
#           configured ohmics, against each other (who is connected to whom)
# Every other line stays as usual: gate lines on the QDAC at 0 V, ohmics / unused pins grounded.
# Excitation: config.MFLI_AMPLITUDE (100 uV) at config.MFLI_FREQUENCY, all gates at 0 V. A line with
# a short (e.g. ~100 Ohm) drives the MFLI input beyond its range: marked "beyond range", harmless.
#   1. open, initialise if needed (asked)    2. pass 1 (asked once)    3. pass 2 (asked once)
#   4. result: lines that conduct like ohmics vs. the bond map; dataset for Qimchi
#   5. back to the standard relays (safe to run at any time)

# %% 0. Settings
import itertools
import time

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from ge_autotuning import config, data, hardware_dc
from ge_autotuning.safety import GateGuard

SETTLE = 1.0             # s after switching, before reading (time constant 30 ms, 3rd order)
SAMPLES = 10             # readings per pair (averaged as vectors)
INTERVAL = 0.1           # s between readings
MIN_CURRENT = 50e-12     # A, "conducts" needs |X| above this and above 5 x its noise ...
MAX_PHASE = 45.0         # deg ... and a phase within +-45 deg (in phase: resistive, not capacitive)
BEYOND = 0.9 * config.MFLI_CURRENT_RANGE   # |I| above this: beyond the MFLI input range (short?)
ALL_PAIRS = True         # pass 2

ask = GateGuard("ask", read=lambda gate: 0.0).confirm
writer = data.writer_for("dc", parameters=lambda: {
    "mfli_amplitude": {"label": "MFLI amplitude (bias)", "value": config.MFLI_AMPLITUDE, "unit": "V"},
    "mfli_frequency": {"label": "MFLI frequency", "value": config.MFLI_FREQUENCY, "unit": "Hz"}},
    extra=lambda: {"script": "diag_ohmics.py"})

# %% 1. Open the instruments; initialise if needed (asked)
setup = hardware_dc.open_setup(config.SAMPLE)
w = setup.wiring
print(f"Sample {config.SAMPLE}: {w.description}")
print("QSwitch relays:", setup.relay_state())
at_v = {n: v for n, v in setup.channels_not_at_zero().items() if n in w.gate_lines}
if at_v:
    raise RuntimeError("Gate lines not at 0 V: " + hardware_dc.channel_list(at_v) + ". Start from 0 V.")
if not setup.ready:
    known, _ = setup._known_state()
    if not known:
        print("Relays not in the standard state (e.g. after an error in this script): cell 5 sets them back.")
    ask("Initialise the DC setup", setup.initialise_plan())
    setup.initialise()

name_of = {p: n for n, p in w.pins.items()}
gate_of = {n: g for g, names in w.members.items() for n in names}
bonded = sorted(name_of)
ohmic_pins = [w.pins[n] for n in w.ohmic_names]


def role(n: int) -> str:
    name = name_of.get(n)
    return ("not bonded" if name is None else f"gate {gate_of[name]}" if name in gate_of
            else "ohmic" if name in w.ohmic_names else "unused")


def label(n: int) -> str:
    return f"{name_of.get(n, '-'):4s} (pin {n:2d})"


results = {}     # (input line, output line) -> dict


def measure(inp: int, out: int) -> dict:
    setup.connect_mfli_lines(inp, out)
    time.sleep(SETTLE)
    z = []
    for _ in range(SAMPLES):
        z.append(setup.read_mfli())
        time.sleep(INTERVAL)
    z = np.array(z)
    mean = complex(z.mean())
    noise = float(np.std(z.real))
    phase = float(np.degrees(np.angle(mean))) if abs(mean) > 0 else 0.0
    beyond = bool(np.max(np.abs(z)) > BEYOND)
    conducts = (not beyond and abs(mean.real) > max(5 * noise, MIN_CURRENT)
                and (abs(phase) < MAX_PHASE or abs(abs(phase) - 180) < MAX_PHASE))
    r = {"X": mean.real, "Y": mean.imag, "phase": phase, "noise": noise, "beyond": beyond, "conducts": conducts}
    results[(inp, out)] = r
    return r


def verdict(r: dict) -> str:
    if r["beyond"]:
        return "BEYOND RANGE (short?)"
    if r["conducts"]:
        return "conducts (ohmic)"
    if abs(r["Y"]) > max(5 * r["noise"], MIN_CURRENT):
        return "capacitive only"
    return "-"


def show(inp: int, out: int, r: dict):
    print(f"  {label(out)} -> {label(inp)} [{role(inp):10s}]  X {r['X'] * 1e9:+9.3f} nA  Y {r['Y'] * 1e9:+8.3f} nA  "
          f"phase {r['phase']:+5.0f}  noise {r['noise'] * 1e12:6.1f} pA   {verdict(r)}")


# %% 2. Pass 1: MFLI output on each configured ohmic, input on every other line (asked once)
ask(f"Ohmic search, pass 1: MFLI output on each configured ohmic, input on every other bonded line",
    [f"sources: " + ", ".join(label(p) for p in ohmic_pins),
     f"{len(ohmic_pins) * (len(bonded) - 1)} pairs, one after the other; MFLI output on "
     f"({config.MFLI_AMPLITUDE * 1e6:g} uV, {config.MFLI_FREQUENCY:g} Hz) only while a pair is connected",
     "a gate line on the MFLI input leaves the QDAC (0 V) for the MFLI input (virtual ground, ~0 V)",
     "all other lines as usual; MFLI output off while switching; back with cell 5"])
try:
    for out in ohmic_pins:
        print(f"\nsource {label(out)} (MFLI output):")
        for inp in bonded:
            if inp != out:
                show(inp, out, measure(inp, out))
finally:
    setup.connect_mfli_lines(None, None)          # MFLI output off, on no line
    print("MFLI output off (the relays stay in the diagnosis state: cell 5 sets them back).")

# %% 3. Pass 2 (optional): every line that conducted in pass 1 against every other one (asked once)
found = sorted({inp for (inp, out), r in results.items() if r["conducts"]} | {out for (inp, out), r in results.items() if r["conducts"]})
candidates = sorted(set(found) | set(ohmic_pins))
pairs = [(a, b) for a, b in itertools.permutations(candidates, 2) if (a, b) not in results]
if ALL_PAIRS and pairs:
    ask("Ohmic search, pass 2: every candidate line against every other one",
        [f"candidates: " + ", ".join(label(p) for p in candidates), f"{len(pairs)} pairs (both directions)"])
    try:
        for inp, out in pairs:
            show(inp, out, measure(inp, out))
    finally:
        setup.connect_mfli_lines(None, None)

# %% 4. Result: which lines conduct like ohmics, compared with the bond map
conducting = {}
for (inp, out), r in results.items():
    if r["conducts"]:
        conducting.setdefault(inp, []).append(out)
        conducting.setdefault(out, []).append(inp)
print("\nLines that conduct like ohmic contacts (in-phase current through the hole gas):")
for n in sorted(conducting):
    partners = ", ".join(sorted({name_of.get(m, str(m)) for m in conducting[n]}))
    flag = "" if n in ohmic_pins else "   <- NOT an ohmic in the bond map: swapped / short to an ohmic?"
    print(f"  {label(n)} [{role(n)}] conducts with {partners}{flag}")
for p in ohmic_pins:
    if p not in conducting:
        print(f"  {label(p)} [ohmic in the bond map] conducts with NO line: contact or line open")
beyond = sorted({k for k, r in results.items() if r["beyond"]})
if beyond:
    print("Beyond the MFLI range (low-Ohm connection between the two lines or to ground): "
          + ", ".join(f"{label(b)} -> {label(a)}" for a, b in beyond))

# matrix plot (rows: MFLI output, columns: MFLI input), in-phase current
outs = sorted({o for _, o in results})
ins = sorted({i for i, _ in results})
X = np.full((len(outs), len(ins)), np.nan)
for (i, o), r in results.items():
    X[outs.index(o), ins.index(i)] = r["X"]
fig, ax = plt.subplots(figsize=(13, 0.5 * len(outs) + 2.5))
im = ax.imshow(np.log10(np.abs(X) + 1e-13), cmap="magma", vmin=-12, vmax=-7, aspect="auto")
for (i, o), r in results.items():
    if r["conducts"] or r["beyond"]:
        ax.text(ins.index(i), outs.index(o), ">" if r["beyond"] else "o", ha="center", va="center",
                color="cyan", fontsize=8)
ax.set_xticks(range(len(ins)), [f"{name_of.get(i, '-')} {i}" for i in ins], rotation=90, fontsize=7)
ax.set_yticks(range(len(outs)), [f"{name_of.get(o, '-')} {o}" for o in outs], fontsize=8)
ax.set(xlabel="MFLI input (line)", ylabel="MFLI output (line)",
       title="log10 |X| (A): o = conducts in phase, > = beyond the input range")
fig.colorbar(im, ax=ax)
fig.tight_layout()
plt.show()

keys = list(results)
path = writer.save_dataset("Diagnosis - ohmic search (MFLI between lines)", xr.Dataset(
    {"X": ("pair", [results[k]["X"] for k in keys], {"label": "In-phase current X", "unit": "A"}),
     "Y": ("pair", [results[k]["Y"] for k in keys], {"label": "Quadrature current Y", "unit": "A"}),
     "noise": ("pair", [results[k]["noise"] for k in keys], {"label": "Noise of X", "unit": "A"}),
     "conducts": ("pair", [int(results[k]["conducts"]) for k in keys], {"label": "Conducts in phase", "unit": ""}),
     "beyond": ("pair", [int(results[k]["beyond"]) for k in keys], {"label": "Beyond the input range", "unit": ""})},
    coords={"pair": ("pair", [f"{name_of.get(o, o)}({o}) -> {name_of.get(i, i)}({i})" for i, o in keys],
                     {"label": "MFLI output -> MFLI input", "unit": ""}),
            "input_pin": ("pair", [i for i, _ in keys], {"label": "MFLI input pin", "unit": ""}),
            "output_pin": ("pair", [o for _, o in keys], {"label": "MFLI output pin", "unit": ""})}))
print(f"Saved: {path}")

# %% 5. Back: MFLI on no line, standard relays (safe to run at any time)
setup.connect_mfli_lines(None, None)
setup.restore_relays()
print("Standard relays again:", setup.relay_state())
