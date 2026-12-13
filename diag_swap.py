# %% [markdown]
# # Bond-map check: is a line really what the bond map says? (e.g. pin 22 = UO1, pin 17 = DB1?)
#
# Hypothesis to test, set in SUSPECTS: {pin: what it might really be}. Default for 17022 2_A2:
#   pin 22 (bond map: DB1) might be the ohmic UO1 - its ~1 MOhm "leak to ground" of the
#          resistance test would then be the path through the hole gas to the grounded ohmics,
#   pin 17 (bond map: UO1) might be the gate DB1 - "UO1 open" in the ohmic test would then
#          simply be a gate line.
# An ohmic contact is connected to the hole gas (always on: conducting at 0 V), i.e. to the two
# working ohmics GAS = config cross_pair (UO2, DO2). A gate (or an open line) is not.
#   A. DC, every line on the QDAC (asked once, at most 10 mV on one line at a time):
#      A1 each suspect line stepped 0 -> +2 -> +5 -> +10 mV -> 0 and negative: does its current
#         arrive at the GAS ohmics (Kirchhoff) or somewhere else (ground, another line)?
#      A2 each GAS ohmic stepped by only +-0.05 .. 0.2 mV (it drives ~5 kOhm through the gas):
#         does a current arrive at the suspect lines? (the same connection, seen from the gas)
#   B. AC, MFLI between each suspect and each GAS ohmic, both directions, at 100 uV and 1 mV
#      (asked once): in-phase current = resistive connection through the gas
#   C. verdict per suspect line and for the swap hypothesis; plot; dataset for Qimchi
#   D. back: every line to 0 V, standard relays (safe to run at any time)
# Nothing here changes config.py: if the swap is confirmed, the bond map is corrected by hand.

# %% 0. Settings
import time

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from ge_autotuning import config, data, hardware_dc
from ge_autotuning.safety import GateGuard

SUSPECTS = {22: "UO1", 17: "DB1"}   # pin -> what it might really be (a name of the sample)
V_STEPS = [2e-3, 5e-3, 10e-3]        # V, test voltages of the suspect lines (A1)
V_GAS = [0.05e-3, 0.1e-3, 0.2e-3]    # V, test voltages of the GAS ohmics (A2, ~5 kOhm between them)
SETTLE = 0.3             # s after every voltage step
READS = 20               # readings averaged per point (NPLC 1, all lines in one query)
NOISE_READS = 8          # averaged points at 0 V for the noise of every line
I_ABORT = 1e-3           # A, any line beyond this: everything back to 0 V, stop
LOW_MAX = 190e-9         # A, a ladder stops when a low-range line goes beyond this (200 nA range)
SNR = 5.0                # a conductance counts if it is SNR x its uncertainty
GAS_SHARE = 0.5          # "into the gas": the GAS ohmics take at least this share of the current
AMPLITUDES = [config.MFLI_AMPLITUDE, 1e-3]   # V, MFLI amplitudes for the suspect pairs (B)
MFLI_SETTLE = 1.0        # s after switching
MFLI_SAMPLES = 30        # MFLI readings per pair
MFLI_INTERVAL = 0.1      # s
MIN_CURRENT = 20e-12     # A, "conducts in phase" needs |X| above this, above 5 x noise ...
MAX_PHASE = 45.0         # deg ... and a phase within +-45 deg (or 180 +-45)
BEYOND = 0.9 * config.MFLI_CURRENT_RANGE
LOW = config.QDAC_CURRENT_RANGE

ask = GateGuard("ask", read=lambda gate: 0.0).confirm   # questions in the terminal: y / n
writer = data.writer_for("dc", parameters=lambda: {
    "v_max": {"label": "largest test voltage", "value": V_STEPS[-1], "unit": "V"},
    "mfli_frequency": {"label": "MFLI frequency", "value": config.MFLI_FREQUENCY, "unit": "Hz"}},
    extra=lambda: {"script": "diag_swap.py", "suspects": {str(k): v for k, v in SUSPECTS.items()}})

# %% 1. Open the instruments; initialise if needed (asked)
setup = hardware_dc.open_setup(config.SAMPLE)
w, q = setup.wiring, setup.qdac
print(f"Sample {config.SAMPLE}: {w.description}")
print("QSwitch relays:", setup.relay_state())
nonzero = setup.channels_not_at_zero()
if nonzero:
    raise RuntimeError("QDAC channels not at 0 V: " + hardware_dc.channel_list(nonzero) + ". Start from 0 V.")
if not setup.ready:
    known, _ = setup._known_state()
    if not known:
        print("Relays not in the standard state (e.g. after another diagnosis script): initialising sets them.")
    ask("Initialise the DC setup", setup.initialise_plan())
    setup.initialise()

name_of = {p: n for n, p in w.pins.items()}
gate_of = {n: g for g, names in w.members.items() for n in names}
lines = list(range(1, hardware_dc.N_LINES + 1))
GAS = [w.pins[n] for n in w.cross_pair]        # the working ohmics (UO2, DO2)
suspects = sorted(SUSPECTS)
for p, guess in SUSPECTS.items():
    if p in GAS:
        raise ValueError(f"Pin {p} is a GAS ohmic ({name_of[p]}): it cannot be a suspect here.")
    if guess not in w.pins:
        raise ValueError(f"SUSPECTS[{p}] = {guess!r} is not a name of sample {config.SAMPLE}.")


def role_of_name(name) -> str:
    if name is None:
        return "not bonded"
    if name in gate_of:
        return f"gate {gate_of[name]}"
    if name in w.ohmic_names:
        return "ohmic"
    return "unused"


def role(n: int) -> str:
    return role_of_name(name_of.get(n))


def label(n: int) -> str:
    return f"{name_of.get(n, '-'):4s} (pin {n:2d})"


for p in suspects:
    print(f"suspect {label(p)}: bond map says {role(p)}, hypothesis: {SUSPECTS[p]} ({role_of_name(SUSPECTS[p])})")
print("GAS ohmics (known to conduct through the hole gas): " + ", ".join(label(g) for g in GAS))

rng = {n: LOW for n in lines}


def set_ranges(ranges: dict):
    for n, r in ranges.items():
        if rng[n] != r:
            q.write(f"sens{n}:rang {r}")
            rng[n] = r
    time.sleep(0.5)


def read() -> dict:
    """Mean current (A) of every line over READS readings (one query for all lines per reading)."""
    acc = {n: 0.0 for n in lines}
    for _ in range(READS):
        for n, i in setup.read_line_currents(lines).items():
            acc[n] += i / READS
    return acc


# %% 2. A: DC with every line on the QDAC (asked once)
ask("Bond-map check, DC part",
    ["QSwitch: ALL 24 lines to the QDAC at 0 V (QDAC relay closes before the ground relay opens: "
     "no line floats); MFLI output off",
     "A1: each suspect line " + ", ".join(label(p) for p in suspects) + ": 0 -> "
     + " -> ".join(f"{v * 1e3:g}" for v in V_STEPS) + " mV -> 0, then negative",
     "A2: each GAS ohmic " + ", ".join(label(g) for g in GAS) + ": 0 -> "
     + " -> ".join(f"{v * 1e3:g}" for v in V_GAS) + " mV -> 0, then negative",
     "one line at a time, all others at 0 V; a ladder stops when a line leaves the 200 nA range; "
     f"any line above {I_ABORT * 1e3:g} mA: all back to 0 V, stop"])
setup.all_lines_to_qdac()
time.sleep(config.GATE_CURRENT_SETTLE)
first = [read() for _ in range(NOISE_READS)]
base = {n: float(np.mean([r[n] for r in first])) for n in lines}
normal = {n: ("high" if abs(base[n]) > LOW_MAX / 2 else LOW) for n in lines}   # far from the clip
set_ranges(normal)
reads0 = [read() for _ in range(NOISE_READS)]
sigma = {n: float(np.std([r[n] for r in reads0])) for n in lines}
high = [n for n in lines if normal[n] != LOW]
if high:
    print("In the high range (offset > 95 nA, not used for the result): " + ", ".join(label(n) for n in high))


def ladder(n: int, steps: list, sign: int):
    """Step line n through sign x steps. Returns (points [(V, {line: dI})], stopped_because)."""
    ch = setup.channel(n)
    i0 = read()
    points, why = [], ""
    try:
        for v in steps:
            ch.dc_constant_V(sign * v)
            time.sleep(SETTLE)
            i = read()
            big = {m: x for m, x in i.items() if abs(x) > I_ABORT}
            if big:
                raise RuntimeError(f"{label(n)} at {sign * v * 1e3:+g} mV: " + ", ".join(
                    f"{label(m)} {x * 1e6:+.1f} uA" for m, x in big.items()) + f" > {I_ABORT * 1e3:g} mA. Stopped.")
            clip = [m for m in lines if rng[m] == LOW and abs(i[m]) > LOW_MAX]
            if clip:
                why = f"stopped at {sign * v * 1e3:+g} mV: " + ", ".join(label(m) for m in clip) + " beyond 190 nA"
                break
            points.append((sign * v, {m: i[m] - i0[m] for m in lines}))
    finally:
        ch.dc_constant_V(0.0)
        time.sleep(SETTLE)
    return points, why


runs = {}            # stepped line -> [(V, {line: dI})]
try:
    for n, steps in [(p, V_STEPS) for p in suspects] + [(g, V_GAS) for g in GAS]:
        runs[n] = []
        for sign in (+1, -1):
            points, why = ladder(n, steps, sign)
            runs[n] += points
            if why:
                print(f"  {label(n)}: {why}")
        top = max(runs[n], key=lambda p: abs(p[0])) if runs[n] else None
        print(f"  {label(n)} stepped: {len(runs[n])} points" + (
            f"; at {top[0] * 1e3:+g} mV: own {top[1][n] * 1e9:+.3f} nA, "
            + ", ".join(f"{name_of.get(m, m)} {top[1][m] * 1e9:+.3f} nA" for m in GAS + suspects if m != n)
            if top else ""))
finally:
    for n in lines:
        setup.channel(n).dc_constant_V(0.0)
    print("All lines at 0 V (relays still all on the QDAC).")


def fit(n: int, m: int, sign: int = 0):
    """dI_m / dV_n through the origin (S) and its uncertainty; sign +-1: one polarity only."""
    pts = [(v, d[m]) for v, d in runs.get(n, []) if sign == 0 or np.sign(v) == sign]
    if not pts or rng[m] != LOW:
        return np.nan, np.nan
    v = np.array([p[0] for p in pts])
    i = np.array([p[1] for p in pts])
    den = float(np.sum(v * v))
    return float(np.sum(v * i) / den), float(np.sqrt(2) * sigma[m] / np.sqrt(den))


def significant(g, dg) -> bool:
    return bool(np.isfinite(g) and abs(g) > SNR * dg)


def ohm(g) -> str:
    g = abs(g)
    if not np.isfinite(g) or g == 0:
        return "?"
    r = 1 / g
    return f"{r / 1e9:.2f} GOhm" if r >= 1e9 else f"{r / 1e6:.2f} MOhm" if r >= 1e6 else f"{r / 1e3:.1f} kOhm"


# %% 3. B: MFLI between each suspect and each GAS ohmic, both directions (asked once)
ac = {}      # (input, output, amplitude) -> dict


def measure(inp: int, out: int, amplitude: float) -> dict:
    setup.mfli.amplitude(amplitude)                      # output is off here (switched on after the relays)
    setup.connect_mfli_lines(inp, out)
    time.sleep(MFLI_SETTLE)
    z = []
    for _ in range(MFLI_SAMPLES):
        z.append(setup.read_mfli())
        time.sleep(MFLI_INTERVAL)
    setup.mfli.on(False)
    z = np.array(z)
    mean = complex(z.mean())
    noise = float(np.std(z.real) / np.sqrt(len(z)))       # of the mean (readings ~3 tc apart)
    phase = float(np.degrees(np.angle(mean))) if abs(mean) > 0 else 0.0
    beyond = bool(np.max(np.abs(z)) > BEYOND)
    conducts = (not beyond and abs(mean.real) > max(5 * noise, MIN_CURRENT)
                and (abs(phase) < MAX_PHASE or abs(abs(phase) - 180) < MAX_PHASE))
    r = {"X": mean.real, "Y": mean.imag, "phase": phase, "noise": noise, "beyond": beyond,
         "conducts": conducts, "R": amplitude / abs(mean.real) if mean.real else np.inf}
    ac[(inp, out, amplitude)] = r
    print(f"  {label(out)} -> {label(inp)} at {amplitude * 1e6:6.0f} uV: X {r['X'] * 1e9:+9.4f} nA  "
          f"Y {r['Y'] * 1e9:+8.4f} nA  phase {phase:+5.0f}  noise {noise * 1e12:5.1f} pA  "
          + ("BEYOND RANGE" if beyond else f"conducts, ~{ohm(1 / r['R'])}" if conducts else "-"))
    return r


pairs = [(GAS[1], GAS[0], config.MFLI_AMPLITUDE)]                                   # reference
pairs += [(a, b, amp) for p in suspects for g in GAS for (a, b) in ((p, g), (g, p)) for amp in AMPLITUDES]
ask("Bond-map check, AC part (MFLI between lines)",
    ["QSwitch: back to the usual state (gates on the QDAC at 0 V, ohmics grounded; ground relays close "
     "before the QDAC relays open), then the MFLI on one pair of lines after the other",
     f"reference {label(GAS[0])} -> {label(GAS[1])} at {config.MFLI_AMPLITUDE * 1e6:g} uV; each suspect "
     f"against each GAS ohmic, both directions, at " + " and ".join(f"{a * 1e6:g} uV" for a in AMPLITUDES)
     + f" ({config.MFLI_FREQUENCY:g} Hz)",
     f"{len(pairs)} pairs; MFLI output off while switching; a gate line on the MFLI input leaves the QDAC "
     "(0 V) for the input (virtual ground, ~0 V)"])
try:
    for inp, out, amp in pairs:
        measure(inp, out, amp)
finally:
    setup.mfli.on(False)
    setup.mfli.amplitude(config.MFLI_AMPLITUDE)
    setup.connect_mfli_lines(None, None)
    print(f"MFLI output off, amplitude back to {config.MFLI_AMPLITUDE * 1e6:g} uV (relays: cell 5 sets them back).")

# %% 4. C: verdict per suspect line and for the swap hypothesis
print("\nDC (every line on the QDAC):")
dc = {}
for p in suspects:
    g_self, dg_self = fit(p, p)
    g_gas = sum(-fit(p, g)[0] for g in GAS)
    dg_gas = float(np.sqrt(sum(fit(p, g)[1] ** 2 for g in GAS)))
    others = {m: -fit(p, m)[0] for m in lines if m != p and m not in GAS and significant(*fit(p, m))}
    g_rev = sum(-fit(g, p)[0] for g in GAS)                # current into p when a GAS ohmic is stepped
    dg_rev = float(np.sqrt(sum(fit(g, p)[1] ** 2 for g in GAS)))
    pol = [fit(p, p, s)[0] for s in (+1, -1)]
    dc[p] = {"g_self": g_self, "dg_self": dg_self, "g_gas": g_gas, "dg_gas": dg_gas, "g_rev": g_rev, "dg_rev": dg_rev}
    print(f"  {label(p)} stepped: conductance to everything {g_self * 1e9:+.3f} +- {dg_self * 1e9:.3f} nS"
          + (f" (R {ohm(g_self)}; + {ohm(pol[0])}, - {ohm(pol[1])})" if significant(g_self, dg_self) else ""))
    if significant(g_self, dg_self):
        share = g_gas / g_self
        print(f"      into the GAS ohmics: {g_gas * 1e9:+.3f} +- {dg_gas * 1e9:.3f} nS = {share * 100:.0f} %"
              + "".join(f", {label(m)} {gm / g_self * 100:.0f} %" for m, gm in others.items())
              + f", to ground (no line): {(g_self - g_gas - sum(others.values())) / g_self * 100:.0f} %")
    print(f"      seen from the gas (GAS ohmics stepped): {g_rev * 1e9:+.3f} +- {dg_rev * 1e9:.3f} nS"
          + (f" (R {ohm(g_rev)})" if significant(g_rev, dg_rev) else " (nothing)"))
g_ref = fit(GAS[0], GAS[1])
print(f"  reference {label(GAS[0])} -> {label(GAS[1])}: {-g_ref[0] * 1e9:+.1f} nS (R {ohm(g_ref[0])})")

print("\nVerdict:")
gas_connected = {}
for p in suspects:
    d = dc[p]
    via_dc = significant(d["g_gas"], d["dg_gas"]) and significant(d["g_self"], d["dg_self"]) \
        and d["g_gas"] / d["g_self"] > GAS_SHARE
    via_rev = significant(d["g_rev"], d["dg_rev"]) and d["g_rev"] > 0
    via_ac = any(r["conducts"] for (i, o, a), r in ac.items() if p in (i, o))
    beyond = any(r["beyond"] for (i, o, a), r in ac.items() if p in (i, o))
    isolated = not significant(d["g_self"], d["dg_self"])
    votes = int(via_dc) + int(via_rev) + int(via_ac)
    gas_connected[p] = votes >= 2 or beyond
    guess, guess_role = SUSPECTS[p], role_of_name(SUSPECTS[p])
    if gas_connected[p]:
        what = f"connected to the hole gas like an ohmic ({votes}/3 tests" + (", AC beyond range" if beyond else "") + ")"
        fits = guess_role == "ohmic"
    elif votes == 1:
        what = "unclear (only 1 of 3 tests sees a connection to the gas): repeat, or more READS / MFLI_SAMPLES"
        fits = None
    elif isolated:
        what = f"isolated (DC R > {ohm(SNR * d['dg_self'])}), no connection to the gas: a gate, or an open line"
        fits = guess_role != "ohmic"
    else:
        what = f"leaks ({ohm(d['g_self'])}) but NOT into the hole gas: to ground or another line, not an ohmic"
        fits = guess_role != "ohmic"
    print(f"  {label(p)}: {what}")
    print(f"      bond map: {role(p)} -> " + ("fits" if (role(p) == "ohmic") == gas_connected[p] else "does NOT fit")
          + f";  hypothesis {guess} ({guess_role}) -> "
          + ("fits" if fits else "unclear" if fits is None else "does NOT fit"))
if all(role_of_name(SUSPECTS[p]) == "ohmic" for p in suspects if gas_connected[p]) and any(gas_connected.values()):
    print("\nThe swap hypothesis fits: correct the bond map in config.py by hand, e.g. "
          + ", ".join(f'"{SUSPECTS[p]}": {p}' for p in suspects)
          + ". A gate cannot be proven by this test (a gate and an open line look the same).")

# plot: A1 (suspects stepped) and A2 (GAS ohmics stepped)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for p in suspects:
    v = np.array([x[0] for x in runs[p]]) * 1e3
    order = np.argsort(v)
    axs[0].plot(v[order], np.array([x[1][p] for x in runs[p]])[order] * 1e9, "o-", label=f"{label(p)} own")
    axs[0].plot(v[order], -np.array([sum(x[1][g] for g in GAS) for x in runs[p]])[order] * 1e9, "s--",
                label=f"{label(p)}: -(into GAS)")
axs[0].set(xlabel="voltage on the suspect line (mV)", ylabel="current change (nA)",
           title="A1: suspect stepped - does its current arrive at the GAS ohmics?")
for g in GAS:
    v = np.array([x[0] for x in runs[g]]) * 1e3
    order = np.argsort(v)
    for p in suspects:
        axs[1].plot(v[order], -np.array([x[1][p] for x in runs[g]])[order] * 1e12, "o-",
                    label=f"{name_of[g]} stepped -> into {label(p)}")
axs[1].set(xlabel="voltage on the GAS ohmic (mV)", ylabel="current into the suspect line (pA)",
           title="A2: GAS ohmic stepped - does current reach the suspect?")
for ax in axs:
    ax.axhline(0, color="0.7", lw=0.8)
    ax.legend(fontsize=7)
fig.tight_layout()
plt.show()

stepped = list(runs)
n_pts = max(len(runs[n]) for n in stepped)
V = np.full((len(stepped), n_pts), np.nan)
D = np.full((len(stepped), n_pts, len(lines)), np.nan)
for a, n in enumerate(stepped):
    for k, (v, d) in enumerate(runs[n]):
        V[a, k] = v
        D[a, k, :] = [d[m] for m in lines]
keys = list(ac)
path = writer.save_dataset("Diagnosis - bond-map check (suspect lines vs hole gas)", xr.Dataset(
    {"voltage": (("stepped", "point"), V, {"label": "Voltage of the stepped line", "unit": "V"}),
     "d_current": (("stepped", "point", "line"), D, {"label": "Current change of every line", "unit": "A"}),
     "ac_X": ("pair", [ac[k]["X"] for k in keys], {"label": "MFLI in-phase current X", "unit": "A"}),
     "ac_Y": ("pair", [ac[k]["Y"] for k in keys], {"label": "MFLI quadrature current Y", "unit": "A"}),
     "ac_amplitude": ("pair", [k[2] for k in keys], {"label": "MFLI amplitude", "unit": "V"})},
    coords={"stepped": ("stepped", [f"{name_of.get(n, '-')}({n})" for n in stepped], {"label": "Stepped line", "unit": ""}),
            "point": ("point", np.arange(n_pts), {"label": "Point", "unit": ""}),
            "line": ("line", [f"{name_of.get(n, '-')}({n})" for n in lines], {"label": "Measured line", "unit": ""}),
            "pair": ("pair", [f"{name_of.get(o, o)}({o}) -> {name_of.get(i, i)}({i}) {a * 1e6:g}uV" for i, o, a in keys],
                     {"label": "MFLI output -> input, amplitude", "unit": ""})}))
print(f"Saved: {path}")

# %% 5. D: back - every line to 0 V, MFLI on no line, standard relays (safe to run at any time)
setup.mfli.on(False)
setup.mfli.amplitude(config.MFLI_AMPLITUDE)
for n in lines:
    setup.channel(n).dc_constant_V(0.0)
time.sleep(SETTLE)
set_ranges({n: LOW for n in lines})
setup.connect_mfli_lines(None, None)
setup.restore_relays()
print("Standard relays again: gate lines on the QDAC, ohmics and unused pins grounded. Relays:",
      setup.relay_state())
