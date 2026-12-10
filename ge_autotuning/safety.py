"""Confirmation before gate voltages change.

Every physical gate calls ``GateGuard.check`` before it is set. To avoid one
question per ramp step, a whole operation (a sweep, a scan, one tuner move) is
announced with ``GateGuard.plan(title, ranges)``: ONE question that lists every
gate with its present value and planned range. While the block runs, the gates
may move inside the confirmed ranges without further questions.

Answers: y = yes, a = yes to everything until the end of the current step,
n (or anything else) = no -> GateChangeRejected, nothing is changed.
"""

import contextlib
import sys
from typing import Callable, Dict, List, Optional, Tuple

Ranges = Dict[str, Tuple[float, float]]


class GateChangeRejected(RuntimeError):
    """A gate change was not confirmed. The operation was aborted before anything changed."""


class GateGuard:
    """Asks for confirmation before gate voltages change.

    mode
        "ask": confirm every change, "log": only print (no questions, e.g. in the simulation).
    read
        function gate name -> present value (physical V).
    ui
        ControlWindow or None. With a window, questions are asked with buttons
        there (the terminal still logs them); without, in the terminal.
    annotate
        optional function (gate, start, end) -> note appended to the question line
        (e.g. "beyond the strongest accumulation so far").
    after_operation
        optional function called after every successfully finished plan (e.g. gate leakage check).

    plan(title, ranges)   one question for a whole operation (context manager)
    allow(window)         silently allow a range that a confirmed plan already showed
    check(gate, old, new) called by every physical gate before it is set
    step(title)           groups operations; the answer "a" is valid until the step ends
    """
    TOL = 1e-6

    def __init__(self, mode: str, read: Callable[[str], float]):
        assert mode in ("ask", "log"), mode
        self.mode = mode
        self.read = read
        self.ui = None
        self.annotate: Optional[Callable[[str, float, float], str]] = None
        self.after_operation: Optional[Callable[[], object]] = None  # e.g. gate leakage check
        self._windows: List[Ranges] = []
        self._yes_all = False
        self._preapproved: Optional[str] = None
        self._out = sys.stdout  # questions always go here, even while toolkit output is hidden

    # ---- grouping ---------------------------------------------------------------
    @contextlib.contextmanager
    def step(self, title: str):
        print(f"\n=== {title} ===")
        self._yes_all = False
        if self.ui is not None:
            self.ui.set_step(title)
        try:
            yield
        finally:
            self._yes_all = False
            if self.ui is not None:
                self.ui.set_step(None)

    # ---- confirmed ranges ---------------------------------------------------------
    @contextlib.contextmanager
    def plan(self, title: str, ranges: Ranges):
        """ranges: gate -> (start, end) in physical V. The present value is always allowed."""
        self._refuse_if_halted(title)
        lines, window = [], {}
        for g, (a, b) in ranges.items():
            now = self.read(g)
            if abs(a - b) <= self.TOL:
                line = f"{g:5s} {now:+.4f} -> {b:+.4f} V   (change {b - now:+.4f} V)"
            else:
                line = f"{g:5s} now {now:+.4f} V, moves within {a:+.4f} ... {b:+.4f} V"
            lines.append(line + self._note(g, a, b))
            window[g] = (min(now, a, b), max(now, a, b))
        self._confirm(title, lines, ranges)
        try:
            with self.allow(window):
                yield
            if self.after_operation is not None:  # only after a successful operation
                self.after_operation()
        finally:
            if self.ui is not None:
                self.ui.end_operation()

    @contextlib.contextmanager
    def preapproved(self, reason: str):
        """The user already confirmed this block by a button (e.g. STOP -> all gates to 0 V):
        its plans are applied without a question (still printed and logged)."""
        old, self._preapproved = self._preapproved, reason
        try:
            yield
        finally:
            self._preapproved = old

    def confirm(self, title: str, lines: List[str]):
        """Ask once for an action that is not a gate move (e.g. switching relays)."""
        self._refuse_if_halted(title)
        self._confirm(title, lines)

    def _refuse_if_halted(self, title: str):
        """After STOP nothing new starts (no question either) until the next notebook cell."""
        if self.ui is not None and getattr(self.ui, "halted", False):
            raise GateChangeRejected(f"STOP was pressed: {title!r} not started "
                                     f"(gate changes are blocked until the next cell)")

    @contextlib.contextmanager
    def allow(self, window: Ranges):
        """Silently allow a range (only for moves already shown in a confirmed plan)."""
        self._windows.append(window)
        try:
            yield
        finally:
            self._windows.remove(window)

    def is_allowed(self, gate: str, value: float) -> bool:
        return any(gate in w and w[gate][0] - self.TOL <= value <= w[gate][1] + self.TOL for w in self._windows)

    # ---- called by every gate setter -------------------------------------------------
    def check(self, gate: str, old: float, new: float):
        if self.ui is not None and self.ui.take_stop():  # STOP button in the control window
            raise GateChangeRejected("STOP pressed in the control window")
        if abs(new - old) <= self.TOL or self.is_allowed(gate, new):
            return
        self._confirm(f"single change of {gate}",
                      [f"{gate:5s} {old:+.4f} -> {new:+.4f} V   (change {new - old:+.4f} V)" + self._note(gate, new, new)],
                      {gate: (new, new)})

    def _note(self, gate: str, a: float, b: float) -> str:
        return self.annotate(gate, a, b) if self.annotate is not None else ""

    # ---- the question ------------------------------------------------------------------
    def _confirm(self, title: str, lines: List[str], ranges: Optional[Ranges] = None):
        auto = ("log mode" if self.mode == "log" else self._preapproved
                or ("all in this step" if self._yes_all else None))
        with contextlib.redirect_stdout(self._out):
            print(f"\n[gate change] {title}")
            for line in lines:
                print("    " + line)
            if self.ui is not None:
                self.ui.show_operation(title, ranges or {}, waiting=auto is None)
            if auto is not None:
                if self.ui is not None:
                    self.ui.log(f"{title}: applied automatically ({auto})")
                return
            if self.ui is not None:
                print(f"{title} -> waiting for the answer in the control window ...")
                answer = self.ui.ask(title, lines)
                print(f"    answer: {answer}")
            else:
                answer = input(f"{title} -> apply? [y]es / [a]ll in this step / [n]o: ").strip().lower()
        if answer in ("y", "yes", "j", "ja"):
            return
        if answer in ("a", "all", "alle"):
            self._yes_all = True
            return
        raise GateChangeRejected(f"Not confirmed: {title}")
