# %% [markdown]
# # Every line of the sample: I-V in both polarities and partner search (conductance matrix)
#
# For any sample in config.SAMPLES (config.SAMPLE). Every one of the 24 lines - gates, ohmics
# and unused pins - is put on the QDAC at 0 V, so that the QDAC measures the current of EVERY
# line. Then one line after the other is stepped (all others stay at 0 V):
#     0 -> +0.1 -> +0.3 -> +1 -> +3 -> +10 mV -> 0, then the same negative
# A line stops stepping when it draws DI_ENOUGH more than at 0 V; everything stops above I_ABORT.
# From the current changes of all 24 lines follows the conductance matrix G[i, j] = dI_j / dV_i:
#   - G[i, i]: conductance of line i to everything (R = 1 / G)
#   - another line j with the opposite current change: connected to i (short, leak, or for two
#     ohmics the hole gas); both directions are used, the better resolved one counts
#     (a weak partner of a strongly conducting line is seen when the partner is stepped)
#   - what no line takes up flows to ground (sample holder / cryostat / QDAC ground)
#   - R at the single voltages: linear and symmetric = metallic contact (bond, solder);
#     nonlinear or different for + and - = e.g. breakdown in the chip
# Lines beyond the 200 nA range are measured in the high range (all lines then in the high range,
# so that no partner is clipped). Absolute values of the high range are offsets: only changes count.
#   1. open the instruments; initialise if needed (asked)
#   2. every line to the QDAC (asked), baseline and noise of every line in both ranges
#   3. I-V of every line (asked once)
#   4. results: table, partners, conductance matrix, I-V plot, dataset for Qimchi
#   5. back: every line to 0 V, standard relays (gates on the QDAC, rest grounded)
# Run cell 5 also after an error in cell 3 (it is safe to run at any time).
# Voltages: at most 10 mV on one line at a time; power at the sample at most 10 mV x 10 uA.

# %% 0. Settings
import time

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from ge_autotuning import config, data, hardware_dc
from ge_autotuning.safety import GateGuard

V_STEPS = [0.1e-3, 0.3e-3, 1e-3, 3e-3, 10e-3]    # V, magnitude of the test voltages
DI_ENOUGH = 10e-6        # A, a line drawing this much more than at 0 V stops stepping (enough for R)
I_ABORT = 1e-3           # A, any line beyond this: everything back to 0 V, stop
SETTLE = 0.3             # s after every voltage step
READS = 10               # readings averaged per point (NPLC 1 = 20 ms each, all lines in one query)
NOISE_READS = 8          # averaged points at 0 V for the noise of every line
LOW_MAX = 190e-9         # A, |I| above this in the low range (200 nA): the high range is needed
SNR = 5.0                # a conductance counts if it is SNR x its uncertainty
PARTNER_SHARE = 0.05     # a partner takes at least 5 % of the conductance of the stepped line
NONLINEAR = 1.3          # R at different voltages / polarities differs by more: nonlinear / asymmetric
LOW = config.QDAC_CURRENT_RANGE

ask = GateGuard("ask", read=lambda gate: 0.0).confirm   # questions in the terminal: y / n
writer = data.writer_for("dc", parameters=lambda: {
    "v_max": {"label": "largest test voltage", "value": V_STEPS[-1], "unit": "V"}},
    extra=lambda: {"script": "diag_lines.py"})

# %% 1. Open the instruments; initialise if needed (asked)
setup = hardware_dc.open_setup(config.SAMPLE)
w, q = setup.wiring, setup.qdac
print(f"Sample {config.SAMPLE}: {w.description}")
print("QSwitch relays:", setup.relay_state())
nonzero = setup.channels_not_at_zero()
if nonzero:
    raise RuntimeError("QDAC channels not at 0 V: " + hardware_dc.channel_list(nonzero) + ". Start from 0 V.")
diagnosis_state = setup.closed_relays() == {(n, hardware_dc.QDAC) for n in range(1, hardware_dc.N_LINES + 1)}
if diagnosis_state:
    print("Relays still in the diagnosis state (every line on the QDAC): fine for cell 2, or run cell 5 to go back.")
elif not setup.ready and setup.relay_state().startswith("not a state"):
    raise RuntimeError("Relays in an unknown state: check the QSwitch (nothing was switched).")
if not setup.ready and not diagnosis_state:
    ask("Initialise the DC setup", setup.initialise_plan())
    setup.initialise()

name_of = {p: n for n, p in w.pins.items()}
gate_of = {n: g for g, names in w.members.items() for n in names}
lines = list(range(1, hardware_dc.N_LINES + 1))


def role(n: int) -> str:
    name = name_of.get(n)
    if name is None:
        return "not bonded"
    if name in gate_of:
        return f"gate {gate_of[name]}"
    if name in w.ohmic_names:
        return "ohmic"
    return "unused"


def label(n: int) -> str:
    return f"{name_of.get(n, '-'):4s} (pin {n:2d})"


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


# %% 2. Every line to the QDAC (asked); baseline and noise in both ranges
ask("Every line on the QDAC (diagnosis)",
    ["QSwitch: ALL 24 lines to the QDAC at 0 V, also the ohmics and unused pins "
     "(their QDAC relay closes before the ground relay opens: no line floats)",
     "MFLI output off and on no line; nothing else changes. Back to normal with cell 5."])
setup.all_lines_to_qdac()
time.sleep(config.GATE_CURRENT_SETTLE)
reads_low = [read() for _ in range(NOISE_READS)]
set_ranges({n: "high" for n in lines})
reads_high = [read() for _ in range(NOISE_READS)]
base = {n: float(np.mean([r[n] for r in reads_low])) for n in lines}
sigma = {"low": {n: float(np.std([r[n] for r in reads_low])) for n in lines},
         "high": {n: float(np.std([r[n] for r in reads_high])) for n in lines}}
normal = {n: ("high" if abs(base[n]) > LOW_MAX else LOW) for n in lines}   # range of each line
set_ranges(normal)
print(f"\n{'line':16s} {'role':10s} {'I at 0 V':>12s} {'noise':>10s}  range")
for n in lines:
    r = normal[n]
    shown = f"{base[n] * 1e9:+9.2f} nA" if r == LOW else "  > 190 nA"
    print(f"{label(n):16s} {role(n):10s} {shown:>12s} {sigma[r][n] * (1e12 if r == LOW else 1e9):8.1f} "
          f"{'pA' if r == LOW else 'nA'}  {r}")

# %% 3. I-V of every line, both polarities (asked once)
ask("I-V of every line",
    [f"one line after the other: 0 -> " + " -> ".join(f"{v * 1e3:g}" for v in V_STEPS) + " mV -> 0, "
     f"then the same negative; all other lines stay at 0 V",
     f"a line stops stepping when it draws {DI_ENOUGH * 1e6:g} uA more than at 0 V; "
     f"any line above {I_ABORT * 1e3:g} mA: all back to 0 V, stop",
     "all 24 lines are measured at every point"])


def ladder(n: int, sign: int):
    """Step line n through sign x V_STEPS. Returns (points [(V, {line: dI})], clipped)."""
    ch = setup.channel(n)
    i0 = read()
    points, clipped = [], False
    try:
        for v in V_STEPS:
            ch.dc_constant_V(sign * v)
            time.sleep(SETTLE)
            i = read()
            big = {m: x for m, x in i.items() if abs(x) > I_ABORT}
            if big:
                raise RuntimeError(f"{label(n)} at {sign * v * 1e3:+g} mV: " + ", ".join(
                    f"{label(m)} {x * 1e6:+.1f} uA" for m, x in big.items()) + f" > {I_ABORT * 1e3:g} mA. Stopped.")
            if any(rng[m] == LOW and abs(i[m]) > LOW_MAX for m in lines):
                clipped = True                      # beyond the low range somewhere: repeat in the high range
                break
            points.append((sign * v, {m: i[m] - i0[m] for m in lines}))
            if abs(i[n] - i0[n]) > DI_ENOUGH:
                break
    finally:
        ch.dc_constant_V(0.0)
        time.sleep(SETTLE)
    return points, clipped


runs = {}            # line -> list of (V, {line: dI}, sigma dict used)
try:
    for n in lines:
        runs[n] = []
        for sign in (+1, -1):
            points, clipped = ladder(n, sign)
            used = {m: sigma[rng[m]][m] for m in lines}
            if clipped:
                set_ranges({m: "high" for m in lines})
                points, clipped = ladder(n, sign)
                used = {m: sigma["high"][m] for m in lines}
                set_ranges(normal)
            runs[n] += [(v, d, used) for v, d in points]
        top = runs[n][np.argmax([abs(v) for v, _, _ in runs[n]])] if runs[n] else None
        print(f"  {label(n)}: {len(runs[n])} points"
              + (f", at {top[0] * 1e3:+g} mV: {top[1][n] * 1e9:+.3f} nA" if top else ""))
finally:
    for n in lines:
        setup.channel(n).dc_constant_V(0.0)
    print("All lines at 0 V (the relays stay: run cell 5 when done).")

# %% 4. Results: conductance matrix, partners, linearity
def fit(pts, m):
    """Slope dI_m/dV and its uncertainty. All points of one polarity share the reading at 0 V,
    whose noise would look like a slope: with 3 or more points per polarity the fit gets its own
    offset per polarity; with fewer (strongly conducting lines) it goes through 0."""
    num = den = 0.0
    s = 0.0
    for sign in (+1, -1):
        grp = [p for p in pts if np.sign(p[0]) == sign]
        if not grp:
            continue
        v = np.array([p[0] for p in grp])
        di = np.array([p[1][m] for p in grp])
        if len(grp) >= 3:
            v, di = v - v.mean(), di - di.mean()
        num += float(np.dot(v, di))
        den += float(np.dot(v, v))
        s = max(s, max(p[2][m] for p in grp))
    if den == 0:
        return 0.0, np.inf
    return num / den, np.sqrt(2) * s / np.sqrt(den)       # sqrt(2): difference of two readings


N = len(lines)
G = np.zeros((N, N))         # G[i, j] = dI_j / dV_i (S)
dG = np.full((N, N), np.inf)
for a, n in enumerate(lines):
    for b, m in enumerate(lines):
        G[a, b], dG[a, b] = fit(runs.get(n, []), m)
snr = np.abs(G) / dG

# conductance between two lines: the better resolved direction; positive = connected
g_pair = np.zeros((N, N))
for a in range(N):
    for b in range(N):
        if a != b:
            best = (a, b) if snr[a, b] >= snr[b, a] else (b, a)
            if snr[best] > SNR and G[best] < 0:
                g_pair[a, b] = -G[best]


def r_of(n: int, sign: int):
    pts = [p for p in runs.get(n, []) if np.sign(p[0]) == sign]
    if not pts:
        return np.inf, np.array([])
    v = np.array([p[0] for p in pts])
    di = np.array([p[1][n] for p in pts])
    s = np.sqrt(2) * np.array([p[2][n] for p in pts])
    g, dg = fit(pts, n)
    resolved = g > SNR * dg                     # significant AND positive (a real conductance)
    ok = np.abs(di) > SNR * s
    single = v[ok] / di[ok] if resolved and ok.any() else np.array([])
    return (1.0 / g if resolved else np.inf), single


print(f"\n{'line':16s} {'role':10s} {'R(+)':>10s} {'R(-)':>10s}  behaviour / partners")
summary = {}
for a, n in enumerate(lines):
    rp, sp = r_of(n, +1)
    rm, sm = r_of(n, -1)
    resolved = np.isfinite(rp) or np.isfinite(rm)
    gself = G[a, a]
    partners = ({lines[b]: g_pair[a, b] for b in range(N) if g_pair[a, b] > PARTNER_SHARE * gself}
                if resolved and gself > 0 else {})
    to_ground = 1 - sum(partners.values()) / gself if resolved and gself > 0 else np.nan
    notes = []
    singles = np.concatenate([sp, sm])
    if len(singles) > 1 and singles.max() / singles.min() > NONLINEAR:
        notes.append(f"nonlinear (R {singles.min():.3g} ... {singles.max():.3g} Ohm)")
    if np.isfinite(rp) and np.isfinite(rm) and max(rp, rm) / min(rp, rm) > NONLINEAR:
        notes.append("asymmetric (+/-)")
    elif np.isfinite(rp) != np.isfinite(rm):
        notes.append(f"conducts only for {'+' if np.isfinite(rp) else '-'} (diode-like)")
    if resolved:
        notes += [f"{name_of.get(m, m)} {g / gself * 100:.0f} %" for m, g in sorted(partners.items(), key=lambda t: -t[1])]
        notes.append(f"ground {round(to_ground * 100)} %")
    else:
        vmax = max([abs(p[0]) for p in runs.get(n, [])] or [V_STEPS[-1]])
        s = max([p[2][n] for p in runs.get(n, [])] or [sigma[LOW][n]])
        notes.append(f"isolated: R > {vmax / (SNR * s):.2g} Ohm")
    fmt_r = lambda r: f"{r:10.3g}" if np.isfinite(r) else f"{'-':>10s}"
    print(f"{label(n):16s} {role(n):10s} {fmt_r(rp)} {fmt_r(rm)}  " + ", ".join(notes))
    summary[n] = {"r_plus": rp, "r_minus": rm, "partners": partners, "to_ground": to_ground}
print("(ground = what no other line takes up: sample holder, cryostat or QDAC ground)")

# conductance matrix plot and I-V of the conducting lines
names = [f"{name_of.get(n, '-')} {n}" for n in lines]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.1, 1]})
show = np.where(snr > SNR, np.log10(np.abs(G) + 1e-30), np.nan)
im = ax1.imshow(show, cmap="viridis", vmin=-12, vmax=-1)
for a in range(N):
    for b in range(N):
        if snr[a, b] > SNR and a != b and G[a, b] > 0:
            ax1.text(b, a, "+", ha="center", va="center", color="white", fontsize=7)
ax1.set_xticks(range(N), names, rotation=90, fontsize=7)
ax1.set_yticks(range(N), names, fontsize=7)
ax1.set(xlabel="measured line j", ylabel="stepped line i", title="log10 |dI_j / dV_i| (S), resolved entries")
fig.colorbar(im, ax=ax1, shrink=0.8)
for n in lines:
    if np.isfinite(summary[n]["r_plus"]) or np.isfinite(summary[n]["r_minus"]):
        pts = sorted(runs[n], key=lambda p: p[0])
        ax2.plot([p[0] * 1e3 for p in pts], [p[1][n] for p in pts], "o-", ms=4, label=label(n))
ax2.set_yscale("symlog", linthresh=1e-10)
ax2.set(xlabel="test voltage (mV)", ylabel="current change of the stepped line (A)", title="I-V of the conducting lines")
ax2.axhline(0, color="0.6", lw=0.8)
ax2.axvline(0, color="0.6", lw=0.8)
ax2.legend(fontsize=7, frameon=False)
fig.tight_layout()
plt.show()

# dataset: every point of every line
steps = [s * v for s in (+1, -1) for v in V_STEPS]
D = np.full((N, len(steps), N), np.nan)
for a, n in enumerate(lines):
    for v, d, _ in runs.get(n, []):
        k = steps.index(v)
        D[a, k, :] = [d[m] for m in lines]
path = writer.save_dataset("Diagnosis - I-V and conductance matrix of all lines", xr.Dataset(
    {"d_current": (("stepped", "step", "line"), D, {"label": "Current change (stepped line at V, others 0 V)", "unit": "A"}),
     "conductance": (("stepped", "line"), G, {"label": "dI_line / dV_stepped", "unit": "S"}),
     "conductance_error": (("stepped", "line"), np.where(np.isfinite(dG), dG, np.nan), {"label": "Uncertainty", "unit": "S"}),
     "baseline": ("line", [base[n] for n in lines], {"label": "Current at 0 V, low range", "unit": "A"})},
    coords={"stepped": ("stepped", names, {"label": "Stepped line", "unit": ""}),
            "line": ("line", names, {"label": "Measured line", "unit": ""}),
            "step": ("step", np.array(steps), {"label": "Test voltage", "unit": "V"})}))
print(f"Saved: {path}")

# %% 5. Back: every line to 0 V, standard relays, low range (safe to run at any time)
for n in lines:
    setup.channel(n).dc_constant_V(0.0)
time.sleep(SETTLE)
set_ranges({n: LOW for n in lines})
setup.restore_relays()
print("Standard relays again: gate lines on the QDAC, ohmics and unused pins grounded. Relays:",
      setup.relay_state())
