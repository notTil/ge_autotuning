# %% [markdown]
# # Where does the current flow? Every gate against every conducting path (path survey)
#
# 17022 2_A2 at 0 V (diagnosis 2026-12-13) has two separate conducting islands:
#   path A: UO2 (pin 6) <-> DO2 (pin 2), ~3.5 kOhm   -> MFLI (cross_pair, 100 uV)
#   path B: pin 22 ("DB1") <-> DO1 (pin 20), ~6 kOhm -> small DC bias on pin 22 (QDAC), DO1 is
#           grounded on the QSwitch as every ohmic: the QDAC current of pin 22 is the current of B
# Nothing conducts along the rails (UO2 - pin 17, DO1 - DO2). A gate above a path depletes it
# (holes: positive voltage) and its current drops; a gate elsewhere does nothing. So sweeping one
# gate after the other and watching BOTH paths shows under which gates each current flows.
# It also decides what pin 22 is: if a gate pinches path B, B runs through the hole gas (pin 22 is
# then an ohmic contact); if nothing changes B, pin 22 - DO1 is a metal short (DB1 gate on DO1).
#   1. session, initialise if needed (asked)
#   2. offsets; reference of both paths at 0 V; the bias of path B (asked)
#   3. survey (one question): each gate in GATES 0 -> V_MAX -> 0 (ramped as always), both paths and
#      the gate current at every point; turns back early once every path is pinched off;
#      stops if the gate current stays above GATE_LEAK_LIMIT
#   4. result: table gate x path (change at the top voltage, onset, hysteresis), plot, dataset
#   5. end (optional): every gate to 0 V and every line grounded (asked)
# The control window works as usual: STOP stops and ramps every gate to 0 V; the bias of path B
# goes back to 0 V in any case (finally). UJ, UB2, DB1 stay locked at 0 V (config fixed_zero).

# %% 0. Settings
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from ge_autotuning import config, data
from ge_autotuning.instruments import connect
from ge_autotuning.session import Session

GATES = ["SM", "SU", "SD", "UT", "DT", "UB1", "UP1", "UP2", "DP1", "DJ", "DP2", "DB2"]   # in this order
V_MAX = {"screening": 0.5, "rail": 1.0}   # V, top of the sweep (holes: positive = depleting)
STEP = 0.025             # V between two points
PINCH = 0.1              # turn back early when every path is below this fraction of its start
B_PIN = 22               # path B: this line gets B_BIAS on the QDAC (None: path A only)
B_BIAS = 0.2e-3          # V, ~33 nA through 6 kOhm (QDAC low range: 200 nA)
B_READS = 5              # QDAC readings averaged per point of path B
REF_SAMPLES = 20         # readings of both paths at 0 V (noise)
EFFECT = 5.0             # a gate "acts" on a path: change > EFFECT x noise and > MIN_CHANGE
MIN_CHANGE = 0.02        # (fraction of the start current)
STRONG = 0.5             # "pinches": the current drops by more than this fraction

assert config.SAMPLE == "022_2_A2", f"Settings are for 022_2_A2, config.SAMPLE = {config.SAMPLE!r}"
PROJECT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RESULTS_FILE = PROJECT_DIR / "results" / "progress_022_2_A2_paths.json"

# %% 1. Session (control window, live plot); initialise if needed (asked)
s = Session(connect("dc"), RESULTS_FILE, confirm_mode="ask", control_window=True, live_plot=True)
setup = s.instruments.gates.setup
w = setup.wiring
locked = w.fixed_zero
checked = [g for g in config.GATE_NAMES if g not in locked]
s.guard.after_operation = lambda: s.check_gate_leakage(checked)   # without the locked gates
gates = [g for g in GATES if g not in locked]
name_of = {p: n for n, p in w.pins.items()}
b_label = f"pin {B_PIN} ({name_of.get(B_PIN, '-')})" if B_PIN else None
if B_PIN is not None:
    b_gate = next((g for g, ns in w.members.items() if name_of.get(B_PIN) in ns), None)
    if b_gate is None or b_gate not in locked or len(w.members[b_gate]) != 1:
        raise RuntimeError(f"{b_label} must be the only line of a gate locked at 0 V (config fixed_zero), "
                           f"so that nothing else drives it: gate {b_gate}.")
s.print_voltages()
if any(abs(v) > 1e-9 for v in s.voltages().values()):
    raise RuntimeError("Every gate must be at 0 V for this survey (control window: All gates to 0 V).")
v_max = {g: V_MAX["screening" if g in config.SCREENING_GATES else "rail"] for g in gates}
for g in gates:
    lo, hi = config.bounds_of(g)
    if v_max[g] > hi:
        print(f"{g}: top {v_max[g]:+.2f} V above its bound {hi:+.2f} V -> {hi:+.2f} V")
        v_max[g] = hi


def read_b() -> float:
    """Current of path B (A): QDAC current of B_PIN minus its offset at 0 V bias."""
    vals = [setup.read_line_currents([B_PIN])[B_PIN] for _ in range(B_READS)]
    return float(np.mean(vals)) - b_offset


def set_b(v: float):
    setup.channel(B_PIN).dc_constant_V(float(v))
    time.sleep(config.GATE_CURRENT_SETTLE)


# %% 2. Offsets; both paths at 0 V; bias of path B (asked)
s.measure_gate_current_offsets()
ref_a = np.array([s.read_cross_current() for _ in range(REF_SAMPLES)])
a0, a_noise = float(ref_a.mean()), float(ref_a.std())
print(f"path A ({' -> '.join(w.cross_pair)}, MFLI): {a0 * 1e9:+.3f} nA, noise {a_noise * 1e12:.1f} pA")
b0 = b_noise = np.nan
if B_PIN is not None:
    s.guard.confirm(f"Path B: DC bias on {b_label}",
                    [f"QDAC channel {B_PIN}: 0 -> {B_BIAS * 1e3:g} mV, stays there during the survey "
                     f"(current through the ~6 kOhm path to the grounded DO1, expected ~{B_BIAS / 6e3 * 1e9:.0f} nA)",
                     "back to 0 V at the end, after STOP and after any error"])
    b_offset = 0.0
    time.sleep(config.GATE_CURRENT_SETTLE)
    b_offset = read_b()                                   # QDAC offset of the line at 0 V
    set_b(B_BIAS)
    first = read_b()
    if abs(first) > 150e-9:
        set_b(0.0)
        raise RuntimeError(f"Path B draws {first * 1e9:.0f} nA at {B_BIAS * 1e3:g} mV (R {B_BIAS / first:.0f} Ohm): "
                           "lower B_BIAS. Bias back at 0 V.")
    ref_b = np.array([read_b() for _ in range(REF_SAMPLES)])
    b0, b_noise = float(ref_b.mean()), float(ref_b.std())
    print(f"path B ({b_label} -> DO1, QDAC DC {B_BIAS * 1e3:g} mV): {b0 * 1e9:+.3f} nA, noise {b_noise * 1e12:.1f} pA "
          f"-> R {B_BIAS / b0 / 1e3:.2f} kOhm (2026-12-13: ~6 kOhm, 2026-12-11: 975 kOhm)")
paths = {"A": a0} | ({"B": b0} if B_PIN is not None else {})
noise = {"A": a_noise, "B": b_noise}
for p, i0 in paths.items():
    if abs(i0) < 10 * noise[p]:
        print(f"WARNING: hardly any current on path {p}: changes cannot be seen there.")

# %% 3. Survey: one gate after the other 0 -> top -> 0 (one question)
runs = {}        # gate -> {"v": [], "A": [], "B": [], "ig": []}
try:
    with s.step("Path survey: every gate against paths A and B"):
        title = (f"Path survey, one gate after the other: 0 -> top -> 0 V in {STEP * 1e3:.0f} mV steps, the "
                 f"others at 0 V; back early once every path is below {PINCH * 100:.0f} %; stops at "
                 f"{config.GATE_LEAK_LIMIT * 1e9:.0f} nA gate current")
        with s.guard.plan(title, {g: (0.0, v_max[g]) for g in gates}):
            for g in gates:
                run = runs[g] = {"v": [], "A": [], "B": [], "ig": []}
                n = int(round(v_max[g] / STEP))
                up = list(np.linspace(0.0, v_max[g], n + 1)[1:])
                if s.live is not None:
                    s.live.new_plot(f"{g} sweep", f"{g} (V)", "I path A (pA)")
                with s.live_trace(f"{g} sweep, paths A and B", g):
                    path, k, turned = list(up), 0, False
                    while k < len(path):
                        v = float(path[k])
                        s.physical[g].value(v)
                        ia = s.read_cross_current()
                        ib = read_b() if B_PIN is not None else np.nan
                        leak = s.check_gate_leakage([g])
                        run["v"].append(v); run["A"].append(ia); run["B"].append(ib)
                        run["ig"].append(leak[g] if leak else np.nan)
                        if not turned and v > 0:
                            pinched = all(abs(x) < PINCH * abs(paths[p]) for p, x in (("A", ia), ("B", ib)) if p in paths)
                            if pinched or k == len(up) - 1:
                                path = path[:k + 1] + [x for x in up[:k][::-1]] + [0.0]
                                turned = True
                                if pinched:
                                    print(f"  {g}: every path pinched off at {v:+.3f} V, back")
                        k += 1
                d = {p: (np.array(run[p]) - paths[p]) / paths[p] for p in paths}
                top = int(np.argmax(run["v"]))
                print(f"  {g}: top {run['v'][top]:+.3f} V: " + ", ".join(
                    f"path {p} {d[p][top] * 100:+.1f} %" for p in paths)
                      + f"; gate current max {np.nanmax(np.abs(run['ig'])) * 1e9:.2f} nA")
finally:
    if B_PIN is not None:
        setup.channel(B_PIN).dc_constant_V(0.0)
        print(f"Bias of path B ({b_label}) back at 0 V.")
    moved = {g: 0.0 for g in gates if abs(s.voltage(g)) > 1e-9}
    if moved:
        print("Not at 0 V: " + ", ".join(f"{g} {s.voltage(g):+.3f} V" for g in moved) + " -> 0 V (asked).")
        s.set_voltages(moved, "back to 0 V after the path survey")
    s.progress["path_survey"] = {"reference": paths, "noise": noise, "runs": runs}
    s.progress.save()

# %% 4. Result: which gate acts on which path
print(f"\n{'gate':5s} " + " ".join(f"{'path ' + p + ' at top':>16s} {'onset':>8s} {'back':>7s}" for p in paths)
      + "   verdict")
table = {}
for g, run in runs.items():
    v = np.array(run["v"])
    if not len(v):
        continue
    top = int(np.argmax(v))
    row, words = [], []
    for p, i0 in paths.items():
        i = np.array(run[p])
        rel = (i - i0) / i0
        acts = np.abs(i - i0) > max(EFFECT * noise[p], MIN_CHANGE * abs(i0))
        onset = next((v[k] for k in range(top + 1) if acts[k]), np.nan)
        back = rel[-1] if v[-1] == 0 else np.nan
        table[(g, p)] = {"top": rel[top], "onset": onset, "back": back, "v_top": v[top]}
        row.append(f"{rel[top] * 100:+15.1f}% {onset:+8.3f} {back * 100:+6.1f}%")
        if rel[top] < -STRONG:
            words.append(f"pinches {p}")
        elif np.isfinite(onset):
            words.append(f"acts on {p}")
    print(f"{g:5s} " + " ".join(row) + "   " + (", ".join(words) or "no effect"))
for p in paths:
    strong = [g for g in runs if table.get((g, p), {}).get("top", 0) < -STRONG]
    some = [g for g in runs if (g, p) in table and np.isfinite(table[(g, p)]["onset"]) and g not in strong]
    print(f"path {p}: pinched by {', '.join(strong) or 'no gate'}; weaker effect: {', '.join(some) or '-'}")
if "B" in paths:
    if any(np.isfinite(table.get((g, "B"), {}).get("onset", np.nan)) for g in runs):
        print(f"-> path B reacts to gates: it runs through the hole gas, {b_label} is in contact with the gas "
              "(an ohmic, or a gate shorted into the gas region).")
    else:
        print(f"-> path B reacts to no gate: {b_label} - DO1 is probably a metallic short (e.g. DB1 gate on DO1), "
              "not a path through the gas.")

n_g = len(runs)
cols = 4
fig, axs = plt.subplots(int(np.ceil(n_g / cols)), cols, figsize=(14, 3 * int(np.ceil(n_g / cols))), squeeze=False)
for ax, (g, run) in zip(axs.flat, runs.items()):
    v = np.array(run["v"])
    top = int(np.argmax(v)) if len(v) else 0
    for p, color in (("A", "tab:blue"), ("B", "tab:orange")):
        if p in paths and len(v):
            r = np.array(run[p]) / paths[p]
            ax.plot(v[:top + 1], r[:top + 1], "-", color=color, label=f"path {p} up")
            ax.plot(v[top:], r[top:], "--", color=color, label=f"path {p} down")
    ax.axhline(1, color="0.8", lw=0.8)
    ax.set(title=g, xlabel=f"{g} (V)", ylabel="I / I(0 V)", ylim=(-0.05, 1.15))
for ax in list(axs.flat)[n_g:]:
    ax.axis("off")
axs.flat[0].legend(fontsize=7, frameon=False)
fig.suptitle("Path survey: A = UO2 -> DO2 (MFLI), B = pin 22 -> DO1 (QDAC DC)")
fig.tight_layout()
plt.show()

names = list(runs)
n_pts = max((len(r["v"]) for r in runs.values()), default=0)
arr = {k: np.full((len(names), n_pts), np.nan) for k in ("v", "A", "B", "ig")}
for a, g in enumerate(names):
    for k in arr:
        arr[k][a, :len(runs[g][k])] = runs[g][k]
writer = data.writer_for("dc", parameters=lambda: {
    "b_bias": {"label": "DC bias of path B", "value": B_BIAS, "unit": "V"},
    "mfli_amplitude": {"label": "MFLI amplitude (path A)", "value": config.MFLI_AMPLITUDE, "unit": "V"}},
    extra=lambda: {"script": "diag_paths.py", "path_A": list(w.cross_pair), "path_B": f"{b_label} -> DO1"})
out = writer.save_dataset("Path survey - every gate against paths A and B", xr.Dataset(
    {"voltage": (("gate", "point"), arr["v"], {"label": "Voltage of the swept gate", "unit": "V"}),
     "I_A": (("gate", "point"), arr["A"], {"label": "Current path A (UO2 -> DO2)", "unit": "A"}),
     "I_B": (("gate", "point"), arr["B"], {"label": "Current path B (pin 22 -> DO1)", "unit": "A"}),
     "I_gate": (("gate", "point"), arr["ig"], {"label": "Current of the swept gate", "unit": "A"})},
    coords={"gate": ("gate", names, {"label": "Swept gate", "unit": ""}),
            "point": ("point", np.arange(n_pts), {"label": "Point", "unit": ""})}))
print(f"Saved: {out}")

# %% 5. End (optional): every gate to 0 V, every line grounded (asked)
# s.ground_all()
