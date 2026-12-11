# autotuning_Ge

## Structure
- `ge_measurement.py`: the measurement as a short sequence of cells (A-H, Z). `INSTRUMENTS = "dc" | "sim-always_on" | ...` switches between the DC setup and the simulated device behind the same interfaces.
- `00_simulation_design.py`: tune the simulation model to resemble the device.
- `check_setup.py`: setup check on the measurement PC (all gates at 0 V): instruments, QDAC currents, MFLI between every pair of ohmics. Needs no tuning_toolkit. `SETUP.md`: how to set up a PC (git, venv from `requirements.txt`, Python >= 3.13, Qimchi).
- Data: the user views measurements in Qimchi (https://qimchi.squad-lab.org/), as with qanary in the dipper. `data.py` saves every `Session.scan` and `Session.live_trace` as a Zarr dataset in the Qimchi/qanary layout (coords = swept gates, label/unit attrs, Measurement ID, Sample Name, Parameters Snapshot, ...) in `config.DATA_DIR/<SAMPLES[...]["data_folder"]>` (user's layout: `<wafer series>/<design>/<sample>`, e.g. `IHPCVD11/DQD_v6/052_1_A1`); live via `qimchi-connect` if installed. Every point also stores the currents of all gates (`I_gate_<gate>`, minus offsets; `config.LOG_GATE_CURRENTS`, user wants leakage visible afterwards). New measurement code must go through `scan` / `live_trace` (or `DataWriter.record`) so it is saved.
- `ge_autotuning/`: the module map is in `ge_autotuning/__init__.py`. `config.py` is the single source for gates, wiring, limits and tuning parameters. The steps are in `bringup.py` (A-C), `single_dots.py` (D-F) and `sensor.py` (G-H).
- Instruments are split into `gates` (GateSource) and `readout` (Readout) in `instruments.py`; a later RF readout is a new Readout class. The DC setup (QDAC-II + QSwitch + MFLI) is self-contained in `hardware_dc.py` (only the drivers qcdrivers QDac2/MFLI (older qcdrivers: Lockin) and qcodes_contrib_drivers QSwitch are imported; the user does NOT want their dipper script `quantum_dot_qswitch.py` imported). Its driver calls and relay logic (break before make, read-back) follow that tested dipper script; bond maps and MFLI settings are in `config.py`.
- Logical gates (config) map to bond-map names (`SAMPLES[...]["gate_pins"]`, pins in `SAMPLES[...]["pins"]`): UT = UT1+UT2, SU = US1+US2, SM = MS1+MS2 (two pads of one electrode, shorted on the chip; on 022_2_A2 at 4 K (old bonding DQD_A1) only MS2 was bonded). Samples in the fridge: 11030_A3 (IHPCVD11030 A3, bond map PINS_11030_A3, measured first) and 022_2_A2 = IHPCVD17022 2_A2 (PINS_17022_2_A2, all 24 pins, from 2026-12-11); `config.SAMPLE` selects one. Their gate currents are summed (pads of one electrode show opposite currents).
- Every gate change must go through `Session` (ramping + `GateGuard` confirmation). Never set elicit channels or simulation gates directly in tuning code. The only gate change without a question: STOP in the control window (`STOP_TO_ZERO`) ramps every gate to 0 V (`GateGuard.preapproved`), then `ControlWindow.halted` blocks all gate changes until the next notebook cell.
- Toolkit objects must reference the session only through closures (the toolkit deep-copies operations when saving).
- `tuning_toolkit` (separate repo) must not be modified.

## Shared research doc
Research on automated quantum dot tuning is collected in the Claude Doc
"Dot Tuning – Research Notes": https://claude.ai/artifact/43cq1Q9xAwQ1wRj3qgMnoT

- Read it (via the Claude Docs connector) before changing tuning algorithms or measurement strategies.
- After implementing something, update its section "Umsetzungsstand im Code" (step, file, status, method/paper it is based on).
- Add open questions that come up while coding to "Offene Fragen & nächste Schritte".
