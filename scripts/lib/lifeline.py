"""Detached processes that end with the process that started them.

A harness that brings up a stack of its own starts each process in a session of its own, so that stopping one
does not take the others with it. No signal sent to the harness or its process group then reaches the stack:
the harness has to stop it, and a harness that is killed stops nothing. A cancelled check, a timeout that
kills the runner and the SIGTERM a check sends its tests on the way out each left a whole stack running, and
one recorded for four days.

A Lifeline closes that gap. Every process started with its `env` carries a token in its environment, and so
does everything those processes start, in whatever session. A watcher in a session of its own reads a pipe
from the owner. The pipe closes when the owner cuts the lifeline, and also when the owner is gone, however it
went; the watcher then kills every process that still carries the token.

    line = Lifeline(logs / "lifeline.log")
    stack = subprocess.Popen(argv, env=dict(os.environ, **line.env), start_new_session=True)
    ...                 # stop the stack as before
    line.cut()          # and nothing it started is left

A process is found by the environment it was started with, read from /proc: Linux only, and blind to a
process that hides its environment, as a set-uid program does.
"""
from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

TOKEN = "TATBOT_LIFELINE"


def carriers(token: str) -> list[int]:
    """The live processes that were started with this token in their environment."""
    wanted = f"{TOKEN}={token}".encode()
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            started_with = (entry / "environ").read_bytes()
        except OSError:   # it ended since the listing, or it belongs to another user
            continue
        if wanted in started_with.split(b"\0"):
            found.append(int(entry.name))
    return found


def kill_carriers(token: str, patience_s: float = 10.0) -> list[int]:
    """SIGKILL every carrier, over again until a scan finds none: a carrier can start another between a scan
    and its signal. Returns the ones still there when the patience ran out.

    No polite signal comes first. Whoever stops a stack properly has sent it one already, and what is left
    after that, or after its owner died, has nothing to finish: a recorder asked to stop would index its bag.
    """
    deadline = time.monotonic() + patience_s
    while (left := carriers(token)) and time.monotonic() < deadline:
        for pid in left:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        time.sleep(0.05)
    return left


class Lifeline:
    """One lifeline: `env` goes in the environment of every process it covers, and `cut()` ends them."""

    def __init__(self, log: Path):
        self.log = Path(log)
        self.token = uuid.uuid4().hex
        self.env = {TOKEN: self.token}
        # The watcher answers to this owner alone: started with an outer lifeline's token, it would be
        # killed with the owner it has to outlive.
        apart = {name: value for name, value in os.environ.items() if name != TOKEN}
        with open(self.log, "w") as stream:
            self.watcher = subprocess.Popen([sys.executable, __file__, self.token], env=apart,
                                            stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT,
                                            start_new_session=True)

    def carriers(self) -> list[int]:
        return carriers(self.token)

    def cut(self, timeout_s: float = 30.0) -> None:
        """End whatever still carries the token, and return once nothing does."""
        self.watcher.stdin.close()
        if self.watcher.wait(timeout=timeout_s):
            raise RuntimeError(f"processes outlived their lifeline: {self.log.read_text().strip()}")


def watch(token: str) -> int:
    """The watcher's whole life: wait for the owner's pipe to close, then end the token's carriers."""
    sys.stdin.buffer.read()   # returns when the owner closes its end, by cut() or by ending
    left = kill_carriers(token)
    if left:
        print(f"still running after SIGKILL: {left}")
    return 1 if left else 0


if __name__ == "__main__":
    raise SystemExit(watch(sys.argv[1]))
