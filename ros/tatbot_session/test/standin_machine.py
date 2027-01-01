"""The tattoo machine's switch on the palette, as the session's MachineLink meets it: `MCH1 <seq> <on>` in, `MCS1 <seq>
<on> <powered> <estop>` back, by the rules of rust/tatbot-relay (protocol.rs `Machine`). It powers nothing and records
every order it gets, so that a judge can say when the machine was on whatever the session claims.

    with standin_machine.running(env, folder) as machine:
        stack["machine"].update(switch="pi", addr="127.0.0.1", port=machine.ready["port"])

Orders: `fault none|silent|refuse|stuck` and `estop released|pressed|silent`.
  silent  the relay is dead: it hears nothing, answers nothing, its line is off
  refuse  it answers every order, and never confirms on
  stuck   once on it never goes off, and says so
"""
from __future__ import annotations

import argparse
import contextlib
import math
import select
import socket
import threading
import time

import standin

COMMAND_S, ESTOP_S = 0.2, 0.15          # tatbot-relay's --timeout and its ESTOP_AGE
FAULTS = ("none", "silent", "refuse", "stuck")
ESTOP = {"pressed": 0, "released": 1, "silent": 2}


@contextlib.contextmanager
def running(env, folder, *, port: int = 0, estop_port: int | None = None, fault: str = "none"):
    """The switch on 127.0.0.1:`port` (0: any free one, in `ready["port"]`). It reads the e-stop released unless
    `estop_port` names where the test's own EST1 frames come."""
    with standin.running("standin_machine.py", {"port": port, "estop_port": estop_port, "fault": fault}, env,
                         folder) as machine:
        yield machine


def powered(rows) -> list[tuple[float, float]]:
    """[(utc on, utc off)] of the machine by a record's rows (`machine.rows()`); still on ends at infinity."""
    spans = []
    for row in rows:
        if row["event"] == "power" and row["on"]:
            spans.append((row["utc"], math.inf))
        elif row["event"] == "power" and spans:
            spans[-1] = spans[-1][0], row["utc"]
    return spans


def off_during(rows, start: float, end: float) -> bool:
    """Whether the machine stood still from `start` to `end` (utc) because it was asked to: no power at any time in
    between, and every order heard then said off. Nothing heard proves nothing: False."""
    heard = [row["on"] for row in rows if row["event"] == "order" and start <= row["utc"] <= end]
    return bool(heard) and not any(heard) and not any(on < end and off > start for on, off in powered(rows))


class Switch:
    def __init__(self, record: standin.Record, port: int, estop_port: int | None, fault: str):
        self.record, self.fault = record, fault
        self.orders = self._socket(port)
        self.heartbeat = None if estop_port is None else self._socket(estop_port)
        self.estop_state = ESTOP["released"] if estop_port is None else ESTOP["silent"]
        self.estop_at = math.inf if estop_port is None else -math.inf   # an order's e-stop never grows old
        self.seq, self.asked, self.asked_at = -1, False, -math.inf
        self.armed = self.on = False

    @staticmethod
    def _socket(port: int) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", port))
        return sock

    def estop(self, now: float) -> int:
        return self.estop_state if now - self.estop_at <= ESTOP_S else ESTOP["silent"]

    def step(self, now: float) -> None:
        """The line as it must stand now: on only while fresh orders ask for it and the e-stop reads released, and
        after anything else only once it was asked off."""
        self.armed &= self.estop(now) == ESTOP["released"]
        on = self.armed and self.asked and now - self.asked_at <= COMMAND_S and self.fault not in ("silent", "refuse")
        on |= self.on and self.fault == "stuck"
        if on != self.on:
            self.on = on
            self.record("power", on=on)

    def hear(self, frame: bytes, now: float) -> bytes | None:
        words = frame.decode("ascii", "replace").split()
        if self.fault == "silent" or len(words) != 3 or words[0] != "MCH1" or not words[1].isdigit() or words[2] not in "01":
            return None
        seq, on = int(words[1]), words[2] == "1"
        if now - self.asked_at <= COMMAND_S and seq <= self.seq:
            return None
        self.seq, self.asked, self.asked_at = seq, on, now
        self.armed = (self.armed or not on) and self.estop(now) == ESTOP["released"]
        self.step(now)
        self.record("order", seq=seq, on=on, powered=self.on, estop=self.estop(now))
        return b"MCS1 %d %d %d %d\n" % (seq, on, self.on, self.estop(now))

    def run(self) -> None:
        socks = [s for s in (self.heartbeat, self.orders) if s is not None]
        while True:
            ready = select.select(socks, [], [], 0.005)[0]
            now = time.monotonic()
            if self.heartbeat in ready:
                words = self.heartbeat.recv(256).split()
                if len(words) == 3 and words[0] == b"EST1":
                    self.estop_state, self.estop_at = int(words[2]), now
            self.step(now)
            if self.orders in ready:
                frame, sender = self.orders.recvfrom(256)
                if (answer := self.hear(frame, now)) is not None:
                    self.orders.sendto(answer, sender)

    def take(self, what: str, value: str) -> None:
        if what == "fault" and value in FAULTS:
            self.fault = value
        elif what == "estop" and value in ESTOP:
            self.estop_state, self.estop_at = ESTOP[value], math.inf
        else:
            raise ValueError(f"fault {'|'.join(FAULTS)}, estop {'|'.join(ESTOP)}")
        self.record(what, value=value)

    def state(self) -> dict:
        return {"on": self.on, "asked": self.asked, "seq": self.seq, "fault": self.fault,
                "estop": self.estop(time.monotonic())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--estop-port", type=int)
    parser.add_argument("--fault", choices=FAULTS, default="none")
    parser.add_argument("--record", required=True)
    args = parser.parse_args()
    switch = Switch(standin.Record(args.record), args.port, args.estop_port, args.fault)
    threading.Thread(target=switch.run, daemon=True).start()
    standin.serve({"port": switch.orders.getsockname()[1]}, switch.take, switch.state)


if __name__ == "__main__":
    main()
