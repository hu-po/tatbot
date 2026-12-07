"""The end-effector light, driven by the session (config/lights.json `session`, docs/lights.md).

While a goal runs, and for `linger_s` after so back-to-back holds do not flicker, the light is at its configured
white, so the wrist cameras read under the same light every time. While an arm is stopped (e-stop, latch,
controller error, a latched wait) it shows the `stopped` colour, and while the executor waits on any other
decision the `waiting` colour: inside a decision wait the executor only polls for the answer, and takes no reading.
Otherwise, and when the stack stops, the light is dark.

Display only. A thread of its own polls the executors at 10 Hz and sends a change over one held Bluetooth
connection (tatbot_light_driver.NeewerLink), so a change reaches the light in about a tenth of a second and
nothing in a goal waits on it: a slow, missing or failed light never delays or fails anything. The first failure
is one warning event; it is tried again every RETRY_S, and its return is one more event. Real hardware only.
"""
from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

from tatbot_session import machine

POLL_S = 0.1
RETRY_S = 30.0
CLOSE_S = 3.0      # how long stopping the stack waits for an unfinished send before it darkens the light
SESSION_ROLE = "ros"


def wanted(goal: bool, stopped: bool, waiting: bool, idle_s: float, linger_s: float) -> str:
    """The light's state: off | white | stopped | waiting."""
    if not goal and idle_s >= linger_s:
        return "off"
    if stopped:
        return "stopped"
    return "waiting" if waiting else "white"


def observe(executors) -> tuple[bool, bool, bool]:
    """(a goal runs, an arm is stopped, an executor waits on a decision) across every arm."""
    exs = list(executors)
    goal = any(ex.busy.locked() for ex in exs)
    stopped = any(ex.waiting == "latched" or machine.blocked(ex.io) is not None for ex in exs)
    return goal, stopped, any(ex.waiting is not None for ex in exs)


class SessionLight:
    def __init__(self, entry: dict, executors, event, link, clock=time.monotonic):
        from tatbot_light_driver import neewer_frames

        self.executors, self.event, self.link, self.clock = executors, event, link, clock
        session, white = entry["session"], entry["white"]
        self.linger_s = float(session["linger_s"])
        self.frames = {"off": neewer_frames(False),
                       "white": neewer_frames(True, white["brightness"], white["kelvin"]),
                       **{state: neewer_frames(True, c["brightness"], hue=c["hue"], sat=c["sat"])
                          for state in ("stopped", "waiting") for c in (session[state],)}}
        self.sent: str | None = None
        self.last_goal = -math.inf
        self.failed_at: float | None = None
        self._stop = threading.Event()
        self._sending = threading.Lock()
        self.thread = threading.Thread(target=self._run, name="tatbot-light", daemon=True)

    def start(self) -> SessionLight:
        self.thread.start()
        return self

    def step(self, now: float) -> None:
        goal, stopped, waiting = observe(self.executors)
        if goal:
            self.last_goal = now
        want = wanted(goal, stopped, waiting, now - self.last_goal, self.linger_s)
        if want == self.sent or (self.failed_at is not None and now - self.failed_at < RETRY_S):
            return
        self._send(want, now)

    def _send(self, want: str, now: float, tries: int | None = None) -> None:
        from tatbot_light_driver import LightError

        with self._sending:
            try:
                self.link.send(self.frames[want], *(() if tries is None else (tries,)))
            except LightError as exc:
                if self.failed_at is None:
                    self.event(f"end-effector light unreachable, retried every {RETRY_S:.0f} s: {exc}")
                self.failed_at = now
                return
        if self.failed_at is not None:
            self.event(f"end-effector light reachable again ({want})")
        self.sent, self.failed_at = want, None

    def _run(self) -> None:
        while not self._stop.wait(POLL_S):
            self.step(self.clock())

    def close(self) -> None:
        """Darken the light as the stack stops: one attempt, after any unfinished send or CLOSE_S."""
        self._stop.set()
        if self.thread.ident is not None:
            self.thread.join(CLOSE_S)
        if not self.thread.is_alive() and self.sent not in (None, "off"):
            self._send("off", self.clock(), tries=1)
        self.link.close()


def session_entry(repo: Path) -> dict | None:
    """The light config/lights.json gives the session: role `ros` with a `session` block. None without one."""
    path = repo / "config" / "lights.json"
    if not path.is_file():
        return None
    lights = [v for k, v in json.loads(path.read_text()).items()
              if not k.startswith("//") and v.get("role") == SESSION_ROLE and "session" in v]
    if len(lights) > 1:
        raise ValueError(f"config/lights.json gives the session {len(lights)} lights; it drives one")
    return lights[0] if lights else None


def from_stack(repo: Path, stack: dict, executors, event) -> SessionLight | None:
    """The session's light, started; None off real hardware or without one configured."""
    entry = session_entry(repo)
    if stack.get("hardware") != "real" or entry is None:
        return None
    if entry["model"] != "neewer-rgb62":
        raise ValueError(f"the session drives a Bluetooth light; config/lights.json gives it a {entry['model']}")
    from tatbot_light_driver import NeewerLink

    return SessionLight(entry, executors, event, NeewerLink(entry["ble_name"])).start()
