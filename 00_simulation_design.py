# %% [markdown]
# # Step 0: make the simulation look like our device
#
# Workflow: change parameters in the "Parameters" cell -> re-run the cells
# below -> compare with the SEM image / with real measurements. Once you are
# happy, copy the values into ge_autotuning/simulation.py (SIMULATION_PRESETS)
# so that ge_measurement.py with INSTRUMENTS = "sim-..." uses them.
#
# 1. geometry on top of the SEM image
# 2. gate cross talk (lever arms)
# 3. 1D characterisation of both rails (turn-on, pinch-offs)
# 4. single dot under every plunger
# 5. charge sensing: double dot in the u-rail, sensed by a dot in the d-rail
#
# This works directly on the simulation model (no confirmation, no elicit).

# %% Setup
from dataclasses import replace

import matplotlib.pyplot as plt

from ge_autotuning import config
from ge_autotuning import sim_design as sd
from ge_autotuning.simulation import SIMULATION_PRESETS, GeTwoRailSimulation

# %% Parameters
sim_config = replace(
    SIMULATION_PRESETS["clean"],
    seed=1234,                    # random realisation (turn-on spread, charging energies)
    noise=True,
    noise_level=2e-12,            # A
    current_amplitude=1e-9,       # A, fully open rail
    # electrostatics
    depth_nm=40.0,                # cross-talk range
    cross_talk_exponent=1.5,      # larger = less cross talk between neighbouring gates
    cross_rail_screening=0.3,     # how much mS screens the other rail
    # turn-on voltages per gate role (physical V, all gates of a rail together)
    turn_on={"top": -0.45, "barrier": -0.65, "plunger": -0.5},
    turn_on_spread=0.04,
    transition_width=0.025,
    # dots
    charging_voltage=0.025,       # Coulomb peak spacing in plunger voltage (V)
    peak_width=0.002,
    peak_broadening=0.012,
    interdot_coupling=0.3,
    cross_rail_coupling=0.12,     # charge sensing strength between the rails
)
ACCUMULATED = -0.9  # physical V used as "rail fully on"

# %% 1. Geometry on the SEM image
sd.plot_layout()
plt.show()

# %% 2. Build the simulation and look at the cross talk
sim = GeTwoRailSimulation(sim_config)
sd.plot_cross_talk(sim)
plt.show()

# %% 3. 1D characterisation of both rails
sd.reset(sim)
for rail in config.RAILS:
    sd.plot_rail_sweeps(sim, rail, accumulated=ACCUMULATED)
plt.show()

pinch_offs = sd.estimate_all_pinch_offs(sim, accumulated=ACCUMULATED)
print("Pinch-off per gate (others accumulated):")
for g, v in pinch_offs.items():
    print(f"  {g:5s} {v:+.3f} V")

# %% 4. Single dot under every plunger
fig, axs = plt.subplots(2, len(config.PLUNGERS), figsize=(4 * len(config.PLUNGERS), 7))
for k, plunger in enumerate(config.PLUNGERS):
    sd.reset(sim)
    rail = config.rail_of(plunger)
    bl, br = sd.form_dot(sim, plunger, pinch_offs, accumulated=ACCUMULATED)
    sd.plot_scan(sd.scan(sim, plunger, x_range=0.3, x_points=601), f"I_{rail}", ax=axs[0, k],
                 title=f"SQD {plunger}: plunger sweep")
    sd.plot_scan(sd.scan(sim, bl, br, x_range=0.25, y_range=0.25, x_points=121, y_points=121),
                 f"I_{rail}", ax=axs[1, k], title=f"SQD {plunger}: {bl} vs {br}")
fig.tight_layout()
plt.show()

# %% 5. Charge sensing: DQD in the u-rail, sensor dot under the first d-rail plunger
SENSOR = config.RAILS["d"]["plungers"][0]
P1, P2 = config.RAILS["u"]["plungers"]
sd.reset(sim)
sd.form_double_dot(sim, "u", pinch_offs, accumulated=ACCUMULATED)
sd.form_dot(sim, SENSOR, pinch_offs, accumulated=ACCUMULATED)
sd.put_on_flank(sim, SENSOR)
sd.print_voltages(sim, "Operating point (physical):")

csd = sd.scan(sim, P1, P2, x_range=0.3, y_range=0.3, x_points=151, y_points=151)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
sd.plot_scan(csd, "I_d", ax=axs[0], title="Sensor current I_d")
sd.plot_scan(csd, "I_d", ax=axs[1], title=f"dI_d / d {P1} (charge transitions)", derivative=True)
fig.tight_layout()
plt.show()

# %%
