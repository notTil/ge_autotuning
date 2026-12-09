"""Auto-tuning of the Ge two-rail device with the tuning_toolkit.

Modules (what you edit is marked with *)
-------
* config            device, wiring, safety limits, tuning parameters of every step
  instruments       gates + readout interfaces; connect the DC setup or the simulated one
  hardware_dc       DC setup (QDAC-II + QSwitch + MFLI): drivers, relays, logical gates -> pins
  session          gates (ramped, every change confirmed), current, scans, virtual gates, progress file
  data              every scan / live trace as a Zarr dataset for Qimchi (+ Live panel via qimchi-connect)
  safety            GateGuard: the confirmation logic
  ui                control window (voltages as sliders, buttons, STOP), live plot window
  toolkit_adapters  how the toolkit is plugged in: tuning gates u = -V, ScanSystem, one question per operation
  analysis          Coulomb peaks, sensor score, pattern shift
  bringup           steps A-C: start state, accumulation, pinch-offs
  single_dots       steps D-F: single dots, sensor recommendation, sensor choice
  sensor            steps G-H: sensor tuning, virtual gates stage 1
  plots             result figures
  simulation        two-rail device model, "always_on" / "clean" / "dirty" presets, SEM geometry
  sim_design        helpers for 00_simulation_design.py

The toolkit reads its settings from environment variables when it is imported.
Our defaults are set here, before any submodule imports the toolkit. To change
one, set it in os.environ BEFORE importing ge_autotuning.
"""

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

os.environ.setdefault("LOG_TO_FILE", "False")
os.environ.setdefault("LOGLEVEL", "CRITICAL")
os.environ.setdefault("TTF_BASEPATH", str(PROJECT_DIR))  # toolkit data -> <project>/tuning_framework/<date>/data
