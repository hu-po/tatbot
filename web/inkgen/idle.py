"""Idle stop: a locally hosted generator that goes away when nobody is using it.

The model takes ~13 GB of VRAM on a shared GPU node, and a warm start is
about half a minute, so the generator is meant to be started on demand and
to leave by itself. Only real work counts as use: generation requests (the
HTTP API and the page) hold the timer, health probes and page loads do not.

Disabled (`timeout_s == 0`) on a Space, where the Hub owns the lifecycle.

Stdlib only, and no model import, so `web/inkgen/tests/test_idle.py` can drive
the whole thing with an injected clock on any node.
"""
from __future__ import annotations

import os
import signal
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

DEFAULT_IDLE_STOP_S = 900
POLL_S = 5.0


def idle_stop_seconds(env: dict[str, str] | os._Environ = os.environ, *, hosted: bool = False) -> int:
    """Seconds of idleness before the process stops; 0 never stops.

    On a Space (`hosted=True`), the Hub owns the lifecycle and this timer is off.
    """
    if hosted:
        return 0
    raw = (env.get("INKGEN_IDLE_STOP_S") or "").strip()
    if not raw:
        return DEFAULT_IDLE_STOP_S
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"INKGEN_IDLE_STOP_S must be an integer number of seconds, got {raw!r}") from None
    if value < 0:
        raise ValueError(f"INKGEN_IDLE_STOP_S must not be negative, got {value}")
    return value


def _terminate() -> None:
    """Ask this process to shut down the way `inkgen_ctl.sh stop` would."""
    os.kill(os.getpid(), signal.SIGTERM)


class IdleStop:
    """Stop the process after `timeout_s` with no generation.

    Work in flight holds the timer open, so a render slower than the timeout is
    never cut in half. The clocks are injectable: `monotonic` drives expiry (no
    wall-clock jumps), `wall` is only reported to callers.
    """

    def __init__(self, timeout_s: int, *, monotonic: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time, stop: Callable[[], None] = _terminate,
                 poll_s: float = POLL_S) -> None:
        if timeout_s < 0:
            raise ValueError(f"idle timeout must not be negative, got {timeout_s}")
        if poll_s <= 0:
            raise ValueError(f"poll interval must be positive, got {poll_s}")
        self.timeout_s = int(timeout_s)
        self.poll_s = float(poll_s)
        self._monotonic = monotonic
        self._wall = wall
        self._stop = stop
        self._lock = threading.Lock()
        self._last = monotonic()
        self._last_wall: float | None = None
        self._busy = 0
        self._fired = False
        self._thread: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        return self.timeout_s > 0

    @contextmanager
    def hold(self) -> Iterator[None]:
        """Keep the generator alive for the length of one request."""
        with self._lock:
            self._busy += 1
        try:
            yield
        finally:
            with self._lock:
                self._busy -= 1
                self._last = self._monotonic()
                self._last_wall = self._wall()

    def state(self) -> dict[str, object]:
        """The health document's idle fields."""
        with self._lock:
            remaining = None
            if self.enabled:
                idle = 0.0 if self._busy else max(0.0, self._monotonic() - self._last)
                remaining = round(max(0.0, self.timeout_s - idle), 1)
            return {"idle_stop_s": self.timeout_s if self.enabled else None,
                    "idle_stop_in_s": remaining,
                    "last_request_unix": round(self._last_wall, 1) if self._last_wall is not None else None,
                    "requests_in_flight": self._busy}

    def check(self) -> bool:
        """Stop once when idle long enough. Returns whether it fired."""
        with self._lock:
            if (not self.enabled or self._fired or self._busy
                    or max(0.0, self._monotonic() - self._last) < self.timeout_s):
                return False
            self._fired = True
        print(f"inkgen: idle for {self.timeout_s} s — stopping (INKGEN_IDLE_STOP_S=0 keeps it running)", flush=True)
        self._stop()
        return True

    def start(self) -> threading.Thread | None:
        """Run the watchdog in the background. A disabled timer starts nothing."""
        if not self.enabled or self._thread is not None:
            return self._thread
        thread = threading.Thread(target=self._run, name="inkgen-idle-stop", daemon=True)
        self._thread = thread
        thread.start()
        return thread

    def _run(self) -> None:  # pragma: no cover - exercised through check() in tests
        while not self.check():
            time.sleep(self.poll_s)
