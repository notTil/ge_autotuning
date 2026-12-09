# Setting up a PC (measurement PC or office PC)

The code comes from git; the Python environment (`.venv`) is made on every PC from
`requirements.txt` and is never copied or committed (it contains compiled packages and absolute
paths of that PC). Data and results stay on the PC that measured them (`.gitignore`).

## 1. Code

Both repositories side by side in one folder (e.g. `C:\Users\<user>\`):

```
git clone https://github.com/notTil/ge_autotuning.git autotuning_Ge
git clone https://git-ce.rwth-aachen.de/qutech/frameworks/tuning_toolkit
cd tuning_toolkit
git checkout 6867087
cd ..\autotuning_Ge
git config user.email "202861623+notTil@users.noreply.github.com"
```

`6867087` is the tuning_toolkit version autotuning_Ge was tested with; move to a newer one only
deliberately (run the simulation first). The `user.email` line is GitHub's private address
(GitHub refuses pushes that contain the real one).

After changes on one PC: `git commit` + `git push` there, `git pull` on the other.

## 2. Python environment

Python 3.13 (qimchi-connect needs >= 3.13), then in the project folder:

```
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell refuses `activate` ("running scripts is disabled"), once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. After a `git pull` that changed
`requirements.txt`, run `pip install -r requirements.txt` again. A broken `.venv` is simply
deleted and made again.

Two packages are not on PyPI:

- `qcdrivers` (group package: `QDac2`, `Lockin`): install it as on the dipper PC. To see where it
  came from and which versions work together, on the dipper PC: `pip show qcdrivers` and
  `pip freeze > dipper_requirements.txt`; use the same versions of qcdrivers, qcodes,
  qcodes_contrib_drivers and zhinst.
- `tuning_toolkit` (only for `ge_measurement.py`, not for `check_setup.py`):

  cloned in section 1, installed into the venv from the autotuning_Ge folder:

  ```
  pip install -e ..\tuning_toolkit
  ```

  It pulls `scannd` (git-ce.rwth-aachen.de) and `simcats` (GitHub) during the install.

## 3. Qimchi

Install Qimchi (https://qimchi.squad-lab.org/#download, Windows installer; SmartScreen:
"More info" -> "Run anyway"). Every scan and live trace is saved as a Zarr dataset in
`config.DATA_DIR/<sample>/<date>/` (simulation: `data_sim/`); open `config.DATA_DIR` in
Qimchi's Explorer. With `qimchi-connect` installed, running measurements appear in Qimchi's
Live panel (Qimchi on the same PC, same Windows user).

## 4. Instruments (measurement PC)

1. MFLI: `mfli_host = "localhost"` needs a LabOne data server on this PC (LabOne installed,
   MFLI connected via USB or LAN). Otherwise enter the IP address of the MFLI as `mfli_host`.
2. COM ports of QDAC-II and QSwitch (Device Manager, or):

   ```
   python -c "import pyvisa; print(pyvisa.ResourceManager('@py').list_resources())"
   ```

   COM5 is `ASRL5::INSTR`.
3. `ge_autotuning/config.py`, section 2: `HARDWARE_FRIDGE` (QDAC / QSwitch addresses, MFLI serial,
   the two QSwitch breakouts of the MFLI input and output), `SAMPLE`, `pins` of the sample,
   `DATA_DIR`.

Only one program can have the QDAC and the QSwitch open at a time: close other Python kernels
that use them (e.g. the dipper scripts) before cell 1. `check_setup.py` closes them at its end.

## 5. Run

VS Code with the Python and Jupyter extensions, `.venv` as the interpreter, run the cells one
after another (Shift+Enter):

1. `check_setup.py`: instruments, wiring, ohmics, all gates at 0 V
2. `ge_measurement.py`: first `INSTRUMENTS = "sim-always_on"` (no hardware), then `"dc"`
