"""What the session tells the light service (scripts/lib/tatbot_light_service.py, docs/lights.md).

The session drives no lamp. A thread of its own reads the executors ten times a second and sends what it finds
as one datagram to the light service on this node, the whole set each time and good for TTL_S:

    goal          a goal runs
    waiting       the kind of decision an executor waits on
    stopped       why an arm is stopped: its latch reason's name, `controller_error` or `estop` when it is blocked
                  without a latch, `latched` while a latched wait outlives its latch
    latch_reason  that latch's number (SafetyState.LATCH_*), 0 with none
    sheet_away    an executor waits for the sheet or limb to come back
    run_id        the open run

The service's rules choose the lamp's look from them (config/lights.json). When the stack stops the session
says goodbye, so the lamp darkens at once rather than lingering as it does after a goal.

Display only: the socket never blocks, a send that fails is ignored, and nothing in a goal waits on one, so a
missing or stopped service changes nothing here. Real hardware only, or wherever TATBOT_LIGHT_ADDR (host:port)
names a service: a test's, or a sim lane's dry run.
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import threading
from pathlib import Path

POLL_S = 0.1
TTL_S = 2.0         # the service drops these facts when the session has been silent this long
JOIN_S = 1.0
SCHEMA = "tatbot.light/1"
SOURCE = "session"
ADDR_ENV = "TATBOT_LIGHT_ADDR"


def stopped(ex) -> str | None:
    """Why this arm is stopped, or None."""
    io = ex.io
    if io.latched:
        return io.latch_text()
    if io.flag("controller_error"):
        return "controller_error"
    if not io.estop_ok:
        return "estop"
    return "latched" if ex.waiting == "latched" else None


def facts(executors: dict, runs: dict) -> dict:
    """The session's facts now, across every arm: the first stopped arm's reason, the first wait's kind."""
    exs = list(executors.values())
    halted, why = next(((ex, why) for ex in exs if (why := stopped(ex)) is not None), (None, None))
    return {"goal": any(ex.busy.locked() for ex in exs),
            "waiting": next((ex.waiting for ex in exs if ex.waiting is not None), None),
            "stopped": why,
            "latch_reason": halted.io.latch_reason if halted is not None and halted.io.latched else 0,
            "sheet_away": any(ex.waiting_sheet for ex in exs),
            "run_id": next((run.run_id for run in list(runs.values())), None)}


class FactSender:
    """`read()`'s facts to the light service at `addr`, every POLL_S, from a thread of its own."""

    def __init__(self, addr: tuple[str, int], read, sock: socket.socket | None = None):
        self.addr, self.read = addr, read
        self.sock = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="tatbot-light-facts", daemon=True)

    def start(self) -> FactSender:
        self.thread.start()
        return self

    def send(self, **report) -> None:
        """One datagram to the service; whether it arrives is not this side's concern."""
        message = {"schema": SCHEMA, "op": "facts", "source": SOURCE, **report}
        with contextlib.suppress(OSError):
            self.sock.sendto(json.dumps(message).encode(), self.addr)

    def step(self) -> None:
        self.send(facts=self.read(), ttl_s=TTL_S)

    def _run(self) -> None:
        while not self._stop.wait(POLL_S):
            with contextlib.suppress(Exception):   # display only: a reading that fails is one report missed
                self.step()

    def close(self) -> None:
        """As the stack stops: no more reports, and a goodbye."""
        self._stop.set()
        if self.thread.ident is not None:
            self.thread.join(JOIN_S)
        self.send(bye=True)
        self.sock.close()


def service_addr(repo: Path, stack: dict) -> tuple[str, int] | None:
    """Where the light service listens: TATBOT_LIGHT_ADDR's host:port, else on real hardware this node's own
    (config/lights.json service.port). None off real hardware with no address stated."""
    stated = os.environ.get(ADDR_ENV)
    if stated:
        host, _, port = stated.rpartition(":")
        return host or "127.0.0.1", int(port)
    if stack.get("hardware") != "real":
        return None
    return "127.0.0.1", int(json.loads((repo / "config" / "lights.json").read_text())["service"]["port"])


def from_stack(repo: Path, stack: dict, executors: dict, runs: dict) -> FactSender | None:
    """The sender, started; None where no light service is to be told."""
    addr = service_addr(repo, stack)
    return None if addr is None else FactSender(addr, lambda: facts(executors, runs)).start()
