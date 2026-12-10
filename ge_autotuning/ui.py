"""Windows: the control window (gate voltages as sliders, confirm buttons, STOP) and the live plot.

Both are separate Qt windows (PySide6) and do not use pyplot, so the inline
plots of the VS Code interactive window keep working.

ControlWindow
    One row per gate: a horizontal scale between the gate's bounds with
      - a filled blue dot at the present voltage,
      - an orange ring at the requested voltage (arrow from present to requested),
      - a band for a planned sweep range: yellow = waiting for your answer, blue = running.
    Questions of the GateGuard are asked here with buttons (Yes / All in this step / No);
    STOP aborts the running operation at the next gate change.
LiveWindow
    Shows a measurement while it runs (1D traces or a 2D image filled row by row).
"""

import time
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PySide6.QtCore import QEventLoop, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QApplication, QGridLayout, QHBoxLayout, QLabel, QListWidget,
                               QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

TOL = 1e-6

# colours (fixed light theme: in the Windows dark mode text would otherwise turn white)
PRESENT = QColor("#1565c0")       # present voltage
REQUESTED = QColor("#e65100")     # requested voltage
WAITING = QColor(255, 202, 40, 150)   # planned range, waiting for the answer
RUNNING = QColor(66, 165, 245, 120)   # planned range, running
TRACK = QColor("#c8c8c8")


def qt_app() -> QApplication:
    """The QApplication (created once). In IPython / VS Code the Qt event loop also runs between cells."""
    app = QApplication.instance() or QApplication([])
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            get_ipython().enable_gui("qt")
    except Exception:
        pass
    return app


def show_plots():
    """Show the result figures without stopping the run.

    Run as a script, plt.show() would wait until every figure window is closed.
    Inline (VS Code interactive / Jupyter) the figures are simply drawn.
    """
    backend = plt.get_backend().lower()
    if "inline" in backend or backend == "agg":
        plt.show()
    else:
        plt.show(block=False)
        plt.pause(0.3)


# =============================================================================
# one gate as a slider
# =============================================================================
class GateSlider(QWidget):
    """Horizontal scale over the gate's full bounds with the present value,
    a requested value or a planned range."""

    def __init__(self, lo: float, hi: float, scale: float = 1.0, unit: str = "V"):
        super().__init__()
        self.lo, self.hi, self.scale, self.unit = lo, hi, scale, unit
        self.value: Optional[float] = None
        self.plan: Optional[Tuple[float, float]] = None   # (start, end); start == end: a single target
        self.state = "waiting"                            # "waiting" or "running"
        self.setMinimumSize(260, 36)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_value(self, v: float):
        self.value = v
        self.update()

    def set_plan(self, plan: Optional[Tuple[float, float]], state: str = "waiting"):
        self.plan, self.state = plan, state
        self.update()

    # ---- drawing ---------------------------------------------------------------------
    def _x(self, v: float) -> float:
        m = 10.0
        f = (np.clip(v, self.lo, self.hi) - self.lo) / (self.hi - self.lo)
        return m + f * (self.width() - 2 * m)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        y = 13.0
        small = QFont()
        small.setPointSize(7)
        p.setFont(small)
        lo, hi = self.lo, self.hi

        # track with its end values and 0 V
        p.setPen(QPen(TRACK, 4, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(self._x(lo), y), QPointF(self._x(hi), y))
        labels = [(lo, Qt.AlignLeft), (hi, Qt.AlignRight)]
        p.setPen(QPen(QColor("#777777"), 1))
        if lo < 0 < hi:
            p.drawLine(QPointF(self._x(0), y - 6), QPointF(self._x(0), y + 6))
            labels.append((0.0, Qt.AlignHCenter))
        for v, align in labels:
            x = self._x(v)
            box = QRectF(x - 30, y + 9, 60, 12) if align == Qt.AlignHCenter else (
                QRectF(x - 4, y + 9, 60, 12) if align == Qt.AlignLeft else QRectF(x - 56, y + 9, 60, 12))
            p.drawText(box, align, f"{v * self.scale:+g}")

        # planned sweep range: band (below the markers)
        target = None
        if self.plan is not None:
            a, b = self.plan
            if abs(a - b) > TOL:
                colour = WAITING if self.state == "waiting" else RUNNING
                x0, x1 = sorted((self._x(a), self._x(b)))
                p.setPen(Qt.NoPen)
                p.setBrush(QBrush(colour))
                p.drawRoundedRect(QRectF(x0, y - 7, max(x1 - x0, 3), 14), 4, 4)
            elif self.value is not None and abs(b - self.value) > TOL:
                target = b
                p.setPen(QPen(REQUESTED, 2, Qt.DashLine))  # arrow from present to requested
                p.drawLine(QPointF(self._x(self.value), y), QPointF(self._x(b), y))

        # present value
        if self.value is not None:
            p.setPen(QPen(QColor("white"), 1.5))
            p.setBrush(QBrush(PRESENT))
            p.drawEllipse(QPointF(self._x(self.value), y), 6, 6)

        # requested value: ring on top, larger than the dot, so it stays visible for small moves
        if target is not None:
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(REQUESTED, 2.5))
            p.drawEllipse(QPointF(self._x(target), y), 9, 9)
        p.end()


# =============================================================================
# control window
# =============================================================================
class ControlWindow:
    """Present step, all voltages as sliders, planned changes, confirm buttons, STOP.

    Connected to the GateGuard (guard.ui = window): every question of the guard is
    asked here with buttons instead of in the terminal (the terminal still logs it).
    Keys: Y = yes, A = all in this step, N / Esc = no.
    STOP: the next gate change raises GateChangeRejected (the running operation stops).
    With stop_to_zero, every gate is then ramped to 0 V (on_zero(True), no further question);
    until that ramp down no other gate may change.
    Closing the window while a question is open answers "no".
    """
    UPDATE_INTERVAL = 0.05  # s, minimum time between two redraws during ramps / scans

    def __init__(self, groups: Dict[str, List[str]], read: Callable[[str], float],
                 bounds: Dict[str, Tuple[float, float]], scale: Dict[str, Tuple[float, str]],
                 title: str = "Ge tuning: control", on_zero: Optional[Callable[[bool], None]] = None,
                 stop_to_zero: bool = False):
        self.app = qt_app()
        self.read = read
        self.on_zero = on_zero             # on_zero(confirmed): ramp every gate to 0 V
        self.stop_to_zero = stop_to_zero and on_zero is not None
        self._zero_requested, self._zero_confirmed, self._in_zero = False, False, False
        self._halted = False               # see halted; released when the next notebook cell starts
        self._ipython = None
        try:
            from IPython import get_ipython
            self._ipython = get_ipython()
            if self._ipython is not None:
                self._ipython.events.register("pre_run_cell", self.release_stop)
        except Exception:
            self._ipython = None
        self._step_active, self._op_active = False, False
        self.scale = scale                 # name -> (factor, unit) for display, e.g. bias in mV
        self._answer, self._loop, self._stop, self._last_draw = None, None, False, 0.0
        self._choosing = False
        window = self

        class _Widget(QWidget):
            def closeEvent(self, event):  # closing = "no" while a question is open
                if window._loop is not None:
                    window._reply("n")
                event.accept()

        self.w = _Widget()
        self.w.setWindowTitle(title)
        self.w.resize(760, 1000)
        self.w.setStyleSheet(
            "QWidget { color: black; background: #f2f2f2; }"
            "QListWidget { background: white; color: black; }"
            "QPushButton:disabled { color: #888888; }"
        )
        lay = QVBoxLayout(self.w)

        big = QFont()
        big.setPointSize(13)
        big.setBold(True)
        mono = QFont("Consolas")
        mono.setPointSize(10)
        numbers = QFont("Consolas")
        numbers.setPointSize(11)
        numbers.setBold(True)

        # --- step / operation / status ---
        self.step_label = QLabel()
        self.step_label.setFont(big)
        self.op_label = QLabel()
        self.op_label.setWordWrap(True)
        self.status_label = QLabel()
        for widget in (self.step_label, self.op_label, self.status_label):
            lay.addWidget(widget)
        legend = QLabel('<span style="color:#1565c0">●</span> present &nbsp;&nbsp; '
                        '<span style="color:#e65100">○</span> requested &nbsp;&nbsp; '
                        '<span style="background:#ffd54f">&nbsp;&nbsp;&nbsp;</span> range waiting for your answer &nbsp;&nbsp; '
                        '<span style="background:#90caf9">&nbsp;&nbsp;&nbsp;</span> range running')
        legend.setStyleSheet("color:#444444")
        lay.addWidget(legend)

        # --- one row per gate: name | slider | present | requested ---
        grid_widget = QWidget()
        grid = QGridLayout(grid_widget)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(2)
        grid.setColumnStretch(1, 1)
        self.sliders: Dict[str, GateSlider] = {}
        self.now_labels: Dict[str, QLabel] = {}
        self.plan_labels: Dict[str, QLabel] = {}
        row = 0
        for group, names in groups.items():
            head = QLabel(group)
            head.setFont(big)
            grid.addWidget(head, row, 0, 1, 4)
            row += 1
            for n in names:
                factor, unit = self.scale.get(n, (1.0, "V"))
                name_label = QLabel(n)
                name_label.setFont(mono)
                self.sliders[n] = GateSlider(*bounds[n], scale=factor, unit=unit)
                self.now_labels[n] = QLabel()
                self.now_labels[n].setFont(numbers)
                self.now_labels[n].setMinimumWidth(110)
                self.plan_labels[n] = QLabel()
                self.plan_labels[n].setFont(mono)
                self.plan_labels[n].setMinimumWidth(170)
                for col, widget in enumerate((name_label, self.sliders[n], self.now_labels[n], self.plan_labels[n])):
                    grid.addWidget(widget, row, col)
                row += 1
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(grid_widget)
        lay.addWidget(scroll, stretch=3)

        # --- question + buttons ---
        self.question = QLabel()
        self.question.setWordWrap(True)
        self.question.setFont(mono)
        lay.addWidget(self.question)
        buttons = QHBoxLayout()
        self.btn_yes = QPushButton("Yes  [Y]")
        self.btn_all = QPushButton("Yes to all in this step  [A]")
        self.btn_no = QPushButton("No  [N]")
        self.btn_stop = QPushButton("STOP  (-> all gates 0 V)" if self.stop_to_zero else "STOP")
        self.btn_yes.setStyleSheet("background:#bfe6bf; padding:8px")
        self.btn_all.setStyleSheet("background:#d6ecd6; padding:8px")
        self.btn_no.setStyleSheet("background:#f2c4c4; padding:8px")
        self.btn_stop.setStyleSheet("background:#c62828; color:white; font-weight:bold; padding:8px")
        self.btn_stop.setToolTip("Stop the running operation at the next gate change"
                                 + (", then ramp every gate to 0 V (no further question)" if self.stop_to_zero else ""))
        for b, a in [(self.btn_yes, "y"), (self.btn_all, "a"), (self.btn_no, "n")]:
            b.clicked.connect(lambda _=False, _a=a: self._reply(_a))
            buttons.addWidget(b)
        self.btn_stop.clicked.connect(self._press_stop)
        buttons.addWidget(self.btn_stop)
        self.btn_zero = QPushButton("All gates to 0 V")
        self.btn_zero.setStyleSheet("background:#ef6c00; color:white; font-weight:bold; padding:8px")
        self.btn_zero.setToolTip("Ramp every gate to 0 V after a confirmation. While an operation runs: "
                                 "STOP first, then the ramp down (also asked).")
        self.btn_zero.clicked.connect(self._press_zero)
        self.btn_zero.setEnabled(on_zero is not None)
        buttons.addWidget(self.btn_zero)
        lay.addLayout(buttons)
        for key, a in [("Y", "y"), ("A", "a"), ("N", "n"), ("Esc", "n")]:
            QShortcut(QKeySequence(key), self.w,
                      activated=lambda _a=a: self._reply(_a) if self._loop and not self._choosing else None)

        # --- choice buttons (e.g. the sensor dot), filled by choose() ---
        self.choice_row = QHBoxLayout()
        lay.addLayout(self.choice_row)

        # --- log ---
        self.log_list = QListWidget()
        self.log_list.setFont(mono)
        self.log_list.setMaximumHeight(100)
        lay.addWidget(QLabel("log:"))
        lay.addWidget(self.log_list, stretch=1)

        self.set_step(None)
        self._set_question(None)
        self.refresh_all()
        self.w.show()
        self.app.processEvents()

    # ---- display helpers ---------------------------------------------------------------
    def _fmt(self, name: str, v: float) -> str:
        f, unit = self.scale.get(name, (1.0, "V"))
        return f"{v * f:+.4f} {unit}"

    def _set_question(self, text: Optional[str]):
        waiting = text is not None
        self.question.setText(text or "no question open")
        self.question.setStyleSheet("background:#ffe680; color:black; padding:8px; font-weight:bold" if waiting
                                    else "color:gray; padding:8px")
        for b in (self.btn_yes, self.btn_all, self.btn_no):
            b.setEnabled(waiting)

    def _set_status(self, text: str, style: str):
        self.status_label.setText(text)
        self.status_label.setStyleSheet(style)

    def _clear_plans(self):
        for n in self.sliders:
            self.sliders[n].set_plan(None)
            self.plan_labels[n].setText("")

    def refresh_all(self):
        for n in self.sliders:
            self._show_value(n)

    def _show_value(self, n: str):
        v = self.read(n)
        self.sliders[n].set_value(v)
        self.now_labels[n].setText(self._fmt(n, v))

    def _process(self, force: bool = False):
        now = time.time()
        if force or now - self._last_draw > self.UPDATE_INTERVAL:
            self._last_draw = now
            if not self.w.isVisible():
                self.w.show()
            self.app.processEvents()

    # ---- called by the GateGuard / the gate setters ---------------------------------------
    def set_step(self, title: Optional[str]):
        self._stop = False  # a STOP only acts inside the step in which it was pressed
        self._step_active = title is not None
        self.step_label.setText(f"Step: {title}" if title else "Step: - (no step running)")
        self.log(f"=== {title} ===" if title else "--- step finished ---")
        if title is None:
            self._show_idle()   # a pending ramp down is started by Session.step at the step end
        self._process(force=True)

    def show_operation(self, title: str, ranges: Dict[str, Tuple[float, float]], waiting: bool):
        self._op_active = True
        self.op_label.setText(f"Operation: {title}")
        if waiting:
            self._set_status("WAITING FOR CONFIRMATION", "color:#b26a00; font-weight:bold")
        else:
            self._set_status("running", "color:#2e7d32")
        self._clear_plans()
        for n, (a, b) in ranges.items():
            if n not in self.sliders:
                continue
            now = self.read(n)
            f, _ = self.scale.get(n, (1.0, "V"))
            if abs(a - b) <= TOL:
                text = f"-> {self._fmt(n, b)}  ({(b - now) * f:+.4f})"
            else:
                text = f"{self._fmt(n, a)} ... {self._fmt(n, b)}"
            self.plan_labels[n].setText(text)
            self.plan_labels[n].setStyleSheet("color:#b26a00" if waiting else "color:#1565c0")
            self.sliders[n].set_plan((a, b), "waiting" if waiting else "running")
        self.refresh_all()
        self._process(force=True)

    def end_operation(self):
        self._show_idle()
        if self._zero_requested and not self._step_active and not self._in_zero:
            self._schedule_zero()   # operation outside a step: ramp down once it has ended
        self._process(force=True)

    def _show_idle(self):
        self._op_active = False
        self._set_status("idle", "color:gray")
        self._clear_plans()

    def value_changed(self, name: str):
        """A gate was set: move its marker (throttled redraw, keeps STOP clickable)."""
        if name in self.sliders:
            self._show_value(name)
        self._process()

    def ask(self, title: str, lines: List[str]) -> str:
        """Block until a button is pressed; returns 'y', 'a' or 'n'."""
        # the marked gate rows show the planned changes; extra text only for other lines and for notes ("<-")
        in_rows = all(any(line.startswith(n + " ") for n in self.sliders) for line in lines)
        shown = lines if not in_rows else [line for line in lines if "<-" in line]
        details = "\n" + "\n".join(shown) if shown else ""
        self._set_question(f"{title}{details}\nApply the changes marked in the gate rows?")
        self._raise()
        self._answer = None
        self._loop = QEventLoop()
        self._loop.exec()                          # runs until _reply() quits it
        self._loop = None
        answer = self._answer or "n"
        self._set_question(None)
        self.log(f"{title}: " + {"y": "yes", "a": "yes to all in this step", "n": "NO -> aborted"}[answer])
        if answer != "n":
            self._set_status("running", "color:#2e7d32")
            for n, s in self.sliders.items():
                if s.plan is not None:
                    s.set_plan(s.plan, "running")
                    self.plan_labels[n].setStyleSheet("color:#1565c0")
        self._process(force=True)
        return answer

    def choose(self, title: str, options: Dict[str, str], highlight: Optional[str] = None) -> Optional[str]:
        """One button per option {key: text}; blocks until one is clicked.

        Returns the key, or None for "cancel" (also: window closed, STOP).
        `highlight` (e.g. the recommendation) is shown in green.
        """
        self._set_question(f"{title}\nClick your choice:")
        for b in (self.btn_yes, self.btn_all, self.btn_no):
            b.setEnabled(False)
        buttons = []
        for key, text in {**options, "__cancel__": "cancel"}.items():
            b = QPushButton(text)
            style = "padding:10px; font-size:11pt; color:black; "
            style += "background:#9fd89f; font-weight:bold" if key == highlight else (
                "background:#e0e0e0" if key == "__cancel__" else "background:#ffffff")
            b.setStyleSheet(style)
            b.clicked.connect(lambda _=False, _k=key: self._reply(_k))
            self.choice_row.addWidget(b)
            buttons.append(b)
        self._raise()
        self._answer, self._choosing = None, True
        self._loop = QEventLoop()
        self._loop.exec()
        self._loop, self._choosing = None, False
        for b in buttons:
            self.choice_row.removeWidget(b)
            b.deleteLater()
        self._set_question(None)
        choice = self._answer if self._answer in options else None
        self.log(f"{title}: {choice if choice else 'cancelled'}")
        self._process(force=True)
        return choice

    def ask_values(self, title: str, values: Dict[str, float], bounds: Dict[str, Tuple[float, float]],
                   unit: str = "V") -> Optional[Dict[str, float]]:
        """Input fields for several values (e.g. the screening voltages); blocks until OK or cancel.
        Returns the entered values, or None for cancel."""
        from PySide6.QtWidgets import QDoubleSpinBox

        self._set_question(f"{title}\nEnter the values and click OK:")
        for b in (self.btn_yes, self.btn_all, self.btn_no):
            b.setEnabled(False)
        widgets = []
        boxes = {}
        for name, v in values.items():
            label = QLabel(name)
            box = QDoubleSpinBox()
            box.setDecimals(3)
            box.setSingleStep(0.01)
            box.setRange(*bounds[name])
            box.setValue(v)
            box.setSuffix(f" {unit}")
            self.choice_row.addWidget(label)
            self.choice_row.addWidget(box)
            widgets += [label, box]
            boxes[name] = box
        for key, text, style in (("ok", "OK", "background:#9fd89f; font-weight:bold"), ("__cancel__", "cancel", "background:#e0e0e0")):
            b = QPushButton(text)
            b.setStyleSheet("padding:8px; color:black; " + style)
            b.clicked.connect(lambda _=False, _k=key: self._reply(_k))
            self.choice_row.addWidget(b)
            widgets.append(b)
        self._raise()
        self._answer, self._choosing = None, True
        self._loop = QEventLoop()
        self._loop.exec()
        self._loop, self._choosing = None, False
        result = {n: float(b.value()) for n, b in boxes.items()} if self._answer == "ok" else None
        for w in widgets:
            self.choice_row.removeWidget(w)
            w.deleteLater()
        self._set_question(None)
        self.log(f"{title}: " + (", ".join(f"{n}={v:+.3f}" for n, v in result.items()) if result else "cancelled"))
        self._process(force=True)
        return result

    def take_zero_request(self) -> bool:
        """True once after "All gates to 0 V" was pressed while something was running."""
        request, self._zero_requested = self._zero_requested, False
        return request

    def take_stop(self) -> bool:
        """True if STOP was pressed, and always while halted (see halted)."""
        stop, self._stop = self._stop, False
        return stop or self.halted

    @property
    def halted(self) -> bool:
        """After STOP / "All gates to 0 V" while something ran: no gate may change (except by the
        ramp down to 0 V) until the next notebook cell starts. So a step that follows in the
        same cell, or code that caught the first GateChangeRejected, cannot move gates again."""
        return self._halted and not self._in_zero

    def release_stop(self, *args):
        """Release the STOP lock (called automatically when the next notebook cell starts)."""
        if self._halted:
            self.log("new cell: STOP lock released")
        self._halted = False

    def log(self, text: str):
        self.log_list.addItem(f"{datetime.now():%H:%M:%S}  {text}")
        if self.log_list.count() > 500:
            self.log_list.takeItem(0)
        self.log_list.scrollToBottom()

    def close(self):
        if self._ipython is not None:
            try:
                self._ipython.events.unregister("pre_run_cell", self.release_stop)
            except ValueError:
                pass
            self._ipython = None
        self.w.close()

    # ---- buttons ---------------------------------------------------------------------------
    def _raise(self):
        self.w.show()
        self.w.raise_()
        self.w.activateWindow()

    def _reply(self, answer: str):
        if self._loop is not None:
            self._answer = answer
            self._loop.quit()

    def _press_stop(self):
        if not self.stop_to_zero:
            if self._loop is not None:   # a question is open: STOP = no
                self._reply("n")
                return
            self._stop = True
            self._set_status("STOP requested: stops at the next gate change", "color:#c62828; font-weight:bold")
            self.log("STOP pressed")
            return
        if self._in_zero:                # the ramp down to 0 V is what STOP asks for
            if self._loop is not None:
                self._reply("y")
            else:
                self.log("STOP pressed: ramp down to 0 V is running, it goes on")
            return
        self._request_zero(confirmed=True, source="STOP")

    def _press_zero(self):
        """Idle: ramp down now (asked). A question open: answer it with no, then ramp down.
        Running: STOP, then ramp down when the step has ended (asked)."""
        if self.on_zero is None or self._in_zero:
            return
        self._request_zero(confirmed=False, source="All gates to 0 V")

    def _request_zero(self, confirmed: bool, source: str):
        """Stop what runs, then ramp every gate to 0 V: at once if idle, otherwise when the
        running step has ended (outside a step: when the operation has ended)."""
        busy = self._loop is not None or self._op_active or self._step_active
        if not busy:
            self.log(f"{source} pressed: all gates to 0 V")
            self.run_zero(confirmed)
            return
        self._zero_requested, self._stop, self._halted = True, True, True
        self._zero_confirmed = self._zero_confirmed or confirmed
        then = "all gates to 0 V" + ("" if self._zero_confirmed else " (asked)")
        self._set_status(f"{source}: stops at the next gate change, then {then}", "color:#c62828; font-weight:bold")
        if self._loop is not None:       # a question is open: answer it with no
            self.log(f"{source} pressed: open question answered with no, then {then}")
            self._reply("n")
            if not self._step_active:    # (a step runs the ramp down at its end)
                self._schedule_zero()
        else:
            self.log(f"{source} pressed: stop, then {then}")

    def _schedule_zero(self):
        QTimer.singleShot(0, self._run_requested_zero)

    def _run_requested_zero(self):
        if self._loop is not None:       # a question is still open: try again later
            QTimer.singleShot(100, self._run_requested_zero)
            return
        if self.take_zero_request():
            self.run_zero()

    def run_zero(self, confirmed: Optional[bool] = None):
        """Ramp every gate to 0 V via on_zero. confirmed=None: as requested (STOP = confirmed)."""
        if confirmed is None:
            confirmed = self._zero_confirmed
        self._zero_confirmed, self._zero_requested, self._stop = False, False, False
        self._in_zero = True
        try:
            self.on_zero(confirmed)
        except Exception as e:   # never let an exception escape into the Qt event loop
            print(f"Ramp down from the control window failed: {e!r}")
            self.log(f"ramp down failed: {e}")
        finally:
            self._in_zero = False


# =============================================================================
# live plot
# =============================================================================
class LiveWindow:
    """Separate Qt window that shows a measurement while it runs."""

    def __init__(self, title: str = "Ge tuning: live"):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        self.app = qt_app()
        self.fig = Figure(figsize=(8, 5), layout="tight")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setWindowTitle(title)
        self.canvas.resize(900, 560)
        self._new_axes()

    def _new_axes(self):
        self.fig.clear()
        self.ax = self.fig.add_subplot()
        self._line, self._x, self._y, self._n, self._img = None, [], [], 0, None

    def new_plot(self, title: str, xlabel: str, ylabel: str = "I (pA)"):
        """Empty the window for a new set of traces."""
        self._new_axes()
        self.ax.set_title(title)
        self.ax.set_xlabel(xlabel)
        self.ax.set_ylabel(ylabel)
        self.ax.grid(alpha=0.3)
        self.refresh()

    def new_trace(self, label: str):
        self._x, self._y = [], []
        (self._line,) = self.ax.plot([], [], label=label)
        self.ax.legend(fontsize=8, loc="best")
        self.refresh()

    def add(self, x: float, y: float, every: int = 3):
        if self._line is None:
            self.new_trace("trace")
        self._x.append(float(x))
        self._y.append(float(y))
        self._n += 1
        if self._n % every == 0:
            self.refresh(rescale=True)

    def new_image(self, title: str, xs, ys, xlabel: str, ylabel: str):
        self._new_axes()
        self._img_data = np.full((len(ys), len(xs)), np.nan)
        extent = [xs[0], xs[-1], ys[0], ys[-1]]
        self._img = self.ax.imshow(self._img_data, origin="lower", aspect="auto", extent=extent, cmap="viridis")
        self.fig.colorbar(self._img, ax=self.ax, label="I (pA)")
        self.ax.set_title(title)
        self.ax.set_xlabel(xlabel)
        self.ax.set_ylabel(ylabel)
        self.refresh()

    def set_row(self, i: int, row_pA):
        self._img_data[i] = row_pA
        finite = self._img_data[np.isfinite(self._img_data)]
        if finite.size:
            self._img.set_clim(finite.min(), max(finite.max(), finite.min() + 1e-3))
        self._img.set_data(self._img_data)
        self.refresh()

    def mark(self, x=None, y=None, label: str = "", **kw):
        kw.setdefault("ls", "--")
        if x is not None:
            self.ax.axvline(x, label=label or None, **kw)
        if y is not None:
            self.ax.axhline(y, label=None if x is not None else (label or None), **kw)
        self.ax.legend(fontsize=8, loc="best")
        self.refresh()

    def refresh(self, rescale: bool = False):
        if self._line is not None:
            self._line.set_data(self._x, self._y)
        if rescale:
            self.ax.relim()
            self.ax.autoscale_view()
        if not self.canvas.isVisible():
            self.canvas.show()
        self.canvas.draw()
        self.app.processEvents()

    def close(self):
        self.canvas.close()
