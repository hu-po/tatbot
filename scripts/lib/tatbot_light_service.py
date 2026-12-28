#!/usr/bin/env python3
"""The light service: the ruled lamps on this node, each shown the look its rules choose
(config/lights.json, docs/lights.md).

    tatbot_light_service.py [--dry-run] [--port PORT]

One per node, for the lamps that have `rules` and whose role this node holds; with none it exits 3. Ten times
a second it reads its own facts, tries each lamp's rules in order (tatbot_light_rules.py) and hands the tone its
look shows at that instant (tatbot_light_looks.py) to the lamp's worker: a thread that owns the lamp's link and
is its only writer. The lamp is sent only what changes (tatbot_light_driver.py). While nothing changes the
worker looks at the link every CHECK_S and asks the lamp whether it is on: a switch that is not where the last
tone left it (a frame that never arrived) has the tone written again. A link that fails is one note and a retry
every RETRY_S. Stopping the service darkens its lamps.

It listens on 127.0.0.1:<service.port> for JSON datagrams, each with `"schema": "tatbot.light/1"`:

    {"op": "facts", "source": S, "facts": {...}, "ttl_s": 2}    S's whole set of facts; never answered.
                                                                 `"bye": true` in place of the facts: S is
                                                                 gone on purpose
    {"op": "claim", "lamp": L, "name": N, "look": {...}, "for_s": 600}
                                                                 show that look where L's rules place a claim,
                                                                 until released or for that long
    {"op": "release", "lamp": L}                                 end L's claim
    {"op": "status"}                                             each lamp's look, rule, link, claim and what
                                                                 the lamp last said of its own switch

Unknown keys are ignored and a datagram that cannot be read is dropped. The facts it reads itself, as source
`service`: `reading` (a wrist camera is claimed, wrist_claim.py), `hour` (the local hour, in the config's
`timezone`) and, where tatbot_sysmon.py is installed, `node.temp_c` and `robot.temp_c` as that monitor reads
them.

Its run log is workflow `light`: one event for each change of look (lamp, look, layer, rule, the session's
run_id), of link and of claim, one as the session opens a run and one when a tone is written again, never
one a frame. `--dry-run` drives no lamp: the frames each would be sent go to frames.jsonl in the run's
directory.

Display only: nothing moves when a lamp changes, and nothing waits on this service. Stdlib, and python3-dbus
for a Bluetooth lamp, so it runs under the system interpreter.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/lib"))
import tatbot_light_driver as driver  # noqa: E402
import tatbot_light_looks as looks_  # noqa: E402
import tatbot_light_rules as rules  # noqa: E402
import tatbot_runlog  # noqa: E402
import wrist_claim  # noqa: E402
from tatbot_cli import nodes  # noqa: E402

try:
    import tatbot_sysmon  # the fleet's load monitor: where it is not shipped, no temperature is a fact
except ImportError:
    tatbot_sysmon = None

TICK_S = 0.1
RETRY_S = 30.0          # a lamp that could not be reached is tried again this often
CHECK_S = 5.0           # a lamp showing what is wanted has its link and its switch looked at this often
STOP_S = 3.0            # stopping waits this long for a worker to darken its lamp
FACTS_TTL_S = 2.0       # a source that states no expiry, and the service's own facts
SLOW_FACTS_S = 1.0      # the temperatures are read this often
OWN_SOURCE = "service"
EXIT_NO_LAMPS = 3
log = logging.getLogger("tatbot.light")


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Worker:
    """One lamp and the thread that owns its link. `want` hands it the tone for now; the thread writes the
    newest one whenever the lamp does not show it, and looks at the lamp every CHECK_S in between."""

    def __init__(self, name: str, lamp, event, clock=time.monotonic):
        self.name, self.lamp, self.event, self.clock = name, lamp, event, clock
        self.wanted: dict = looks_.DARK
        self.link, self.error = "unknown", None
        self.reads: bool | None = None      # what the lamp last said of its switch; None since the last write
        self.contrary = False               # that answer went against the tone it was sent
        self.failed_at: float | None = None
        self._wake, self._stop = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"lamp-{name}", daemon=True)

    def start(self) -> Worker:
        self.thread.start()
        return self

    def want(self, tone: dict) -> None:
        if tone != self.wanted:
            self.wanted, self.reads = tone, None
            self._wake.set()

    def step(self, now: float) -> None:
        """Write the wanted tone if the lamp does not show it, else look at the lamp. After a failure nothing
        is tried for RETRY_S."""
        self._wake.clear()
        if self.failed_at is not None and now - self.failed_at < RETRY_S:
            return
        tone = self.wanted
        try:
            if self.lamp.shown == tone:
                self._look(tone)
            if self.lamp.shown != tone:
                self.lamp.show(tone)
                self.reads = None
        except driver.LightError as error:
            self._lost(str(error))
            self.failed_at = now
            return
        self.failed_at = None
        if self.link != "sound":
            self.link, self.error = "sound", None
            self.event("link", lamp=self.name, state="sound")

    def _look(self, tone: dict) -> None:
        """Nothing to write: look at the link, and ask the lamp whether it is on. A link that dropped, or a
        switch that is not where this tone left it, leaves the lamp's state unknown, so the tone is written
        again. A new tone that arrives meanwhile is not kept waiting for the answer."""
        if not self.lamp.linked():
            self._lost("the link dropped")
            return
        said = self.lamp.power(cancelled=self._wake.is_set)
        if self._wake.is_set():
            return
        self.reads = said
        wrong = said is not None and said == bool(tone.get("off"))
        if wrong and not self.contrary:
            self.event("resend", lamp=self.name, reads="on" if said else "off", shows=looks_.text(tone))
        self.contrary = wrong
        if wrong:
            self.lamp.shown = None

    def _lost(self, error: str) -> None:
        if self.link != "lost":
            self.link, self.error = "lost", error
            self.event("link", lamp=self.name, state="lost", error=error, retry_s=RETRY_S)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.step(self.clock())
            except Exception as error:      # display only: whatever a link's library raises, the loop goes on
                self._lost(f"{type(error).__name__}: {error}")
                self.failed_at = self.clock()
            if not self._stop.is_set():
                self._wake.wait(CHECK_S)
        with contextlib.suppress(driver.LightError):
            if self.lamp.shown not in (None, looks_.DARK):   # lit, and reachable when last written
                self.lamp.show(looks_.DARK)
        self.lamp.close()

    def stop(self) -> None:
        """Darken the lamp and let go of its link: one attempt, given STOP_S."""
        self._stop.set()
        self._wake.set()
        if self.thread.ident is not None:
            self.thread.join(STOP_S)


@dataclass
class Shown:
    """What one lamp shows and why, as of the last tick."""
    choice: rules.Choice | None = None
    began: float = 0.0              # when its look began, on the service's clock: the look's own time runs from here
    since: str = ""                 # when its rule or look last changed, UTC
    claim: rules.Claim | None = None


class OwnFacts:
    """The facts the service reads itself: `reading` and `hour` each time, the temperatures every SLOW_FACTS_S."""

    def __init__(self, timezone_name: str | None, clock=time.monotonic):
        self.timezone, self.clock = timezone_name, clock
        self._slow: dict = {}
        self._slow_at: float | None = None
        self._zones = tatbot_sysmon.soc_zones() if tatbot_sysmon else []
        self._stack_runs = tatbot_runlog.log_root() / "ros-stack"

    def __call__(self) -> dict:
        now = self.clock()
        if self._slow_at is None or now - self._slow_at >= SLOW_FACTS_S:
            self._slow, self._slow_at = self.temperatures(), now
        return {"reading": wrist_claim.watched(), "hour": round(rules.local_hour(self.timezone), 4), **self._slow}

    def temperatures(self) -> dict:
        """The hottest thermal zone of this node and the hottest motor of the arm, each left out when unread."""
        if tatbot_sysmon is None:
            return {}
        read = {"node.temp_c": tatbot_sysmon.hottest_c(self._zones),
                "robot.temp_c": tatbot_sysmon.hottest_motor_c(self._stack_runs / "latest", time.time())}
        return {name: round(value, 1) for name, value in read.items() if value is not None}


class Service:
    """The lamps, the facts, and what each lamp shows. `lamps` are the driver's, by their name in the config;
    `event(kind, **fields)` is the run log's; `own_facts()` returns the facts this service reads itself."""

    def __init__(self, config: rules.Config, lamps: dict, *, event, own_facts, about: dict | None = None,
                 clock=time.monotonic):
        self.config, self.event, self.own_facts, self.clock = config, event, own_facts, clock
        self.about = about or {}
        self.entries = {name: config.lamps[name] for name in lamps}
        self.facts = rules.Facts()
        self.shown = {name: Shown(since=_utc()) for name in lamps}
        self.workers = {name: Worker(name, lamp, event, clock) for name, lamp in lamps.items()}
        self.session_run = None
        self.stopping = threading.Event()

    # --- what each lamp shows -------------------------------------------------------------------
    def tick(self, now: float) -> None:
        """Read the service's own facts, then for each lamp end a claim that ran out, choose its rule and hand
        the look's tone for this instant to its worker."""
        self.facts.put(OWN_SOURCE, self.own_facts(), now, ttl_s=FACTS_TTL_S)
        values = self.facts.values(now)
        self._note_run(values.get("run_id"))
        for name, entry in self.entries.items():
            state = self.shown[name]
            if state.claim is not None and state.claim.until is not None and now >= state.claim.until:
                self._end_claim(name, "ran out")
            choice = rules.choose(entry["rules"], self.config.looks, self.facts, now, state.claim)
            if choice != state.choice:
                self._changed(name, choice, now)
            tone = looks_.DARK if choice is None else looks_.tone_at(
                choice.look, now - state.began, values, entry["white"], driver.RANGES[entry["model"]]["effects"])
            self.workers[name].want(tone)

    def _changed(self, name: str, choice: rules.Choice | None, now: float) -> None:
        """A lamp's rule or look changed: one event. Its look's own time restarts only when the look does, so a
        blink carries on across two rules that show it."""
        state = self.shown[name]
        before = state.choice
        if choice is None or before is None or (choice.name, choice.look) != (before.name, before.look):
            state.began = now
        state.choice, state.since = choice, _utc()
        told = {"look": "dark"} if choice is None else {"look": choice.name, "layer": choice.layer,
                                                         "rule": choice.rule, "when": choice.when}
        self.event("look", lamp=name, **told, run_id=self.facts.value("run_id", now))

    def _note_run(self, run_id) -> None:
        """One event as the session opens a run. A goal's first look comes an instant before its run is open, so
        that look's own run_id is empty: this names the run the looks after it belong to."""
        if run_id != self.session_run:
            self.session_run = run_id
            if run_id is not None:
                self.event("run", run_id=run_id)

    def _end_claim(self, name: str, why: str) -> None:
        state = self.shown[name]
        if state.claim is not None:
            self.event("release", lamp=name, look=state.claim.name, why=why)
            state.claim = None

    # --- datagrams -------------------------------------------------------------------------------
    def handle(self, data: bytes, now: float) -> dict | None:
        """One datagram: the answer, or None for a report of facts and for one that cannot be read."""
        try:
            message = json.loads(data)
        except ValueError:
            return None
        if not isinstance(message, dict) or message.get("schema") != driver.SCHEMA:
            return None
        op = message.get("op")
        if op == "facts":
            self._facts(message, now)
            return None
        if op == "status":
            return self.status(now)
        if op not in ("claim", "release"):
            return None
        name = message.get("lamp")
        if not isinstance(name, str) or name not in self.entries:
            return self._refusal(f"this node's light service does not drive {name!r} (it drives "
                                 f"{', '.join(self.entries)})")
        return self._claim(name, message, now) if op == "claim" else self._release(name, now)

    def _facts(self, message: dict, now: float) -> None:
        source, ttl_s = message.get("source"), message.get("ttl_s", FACTS_TTL_S)
        if not isinstance(source, str) or not source or source == OWN_SOURCE:
            return
        if message.get("bye") is True:
            self.facts.bye(source)
        elif isinstance(message.get("facts"), dict) and isinstance(ttl_s, (int, float)) and ttl_s > 0:
            self.facts.put(source, message["facts"], now, ttl_s=float(ttl_s))

    def _claim(self, name: str, message: dict, now: float) -> dict:
        look, for_s = message.get("look"), message.get("for_s")
        label = message.get("name") if isinstance(message.get("name"), str) else "claimed"
        try:
            if not isinstance(look, dict):
                raise looks_.LookError("a claim is of a look")
            if for_s is not None and (isinstance(for_s, bool) or not isinstance(for_s, (int, float))
                                      or not math.isfinite(for_s) or for_s <= 0):
                raise looks_.LookError(f"for_s {for_s!r} is not a time in seconds")
            looks_.check(label, look)
            rules.check_look_for(label, look, self.entries[name])
        except ValueError as error:      # a look that cannot be shown, or that this lamp's model cannot take
            return self._refusal(str(error))
        self._end_claim(name, "replaced")
        self.shown[name].claim = rules.Claim(label, look, None if for_s is None else now + for_s)
        self.event("claim", lamp=name, look=label, for_s=for_s)
        self.tick(now)
        return self.status(now)

    def _release(self, name: str, now: float) -> dict:
        self._end_claim(name, "released")
        self.tick(now)
        return self.status(now)

    def _refusal(self, error: str) -> dict:
        return {"schema": driver.SCHEMA, "ok": False, "error": error, "service": self.about}

    def status(self, now: float) -> dict:
        return {"schema": driver.SCHEMA, "ok": True, "service": self.about,
                "lamps": {name: self.lamp_status(name, now) for name in self.entries},
                "facts": self.facts.values(now)}

    def lamp_status(self, name: str, now: float) -> dict:
        state, worker = self.shown[name], self.workers[name]
        choice, claim = state.choice, state.claim
        chosen = {"look": "dark", "layer": None, "rule": None, "when": "no rule holds"} if choice is None else {
            "look": choice.name, "layer": choice.layer, "rule": choice.rule, "when": choice.when}
        held = None if claim is None else {
            "look": claim.name, "ends_in_s": None if claim.until is None else round(claim.until - now, 1)}
        return {"model": self.entries[name]["model"], **chosen, "since": state.since,
                "shows": looks_.text(worker.wanted), "link": worker.link, "link_error": worker.error,
                "reads": {True: "on", False: "off"}.get(worker.reads), "claim": held}

    # --- running ---------------------------------------------------------------------------------
    def run(self, sock: socket.socket) -> None:
        """Until stopped: answer datagrams as they arrive, and tick every TICK_S."""
        for worker in self.workers.values():
            worker.start()
        due = self.clock()
        while not self.stopping.is_set():
            now = self.clock()
            if now >= due:
                self.tick(now)
                due = max(due + TICK_S, now)      # late ticks are dropped, never run in a burst
            if select.select([sock], [], [], max(0.0, due - self.clock()))[0]:
                self._receive(sock)

    def _receive(self, sock: socket.socket) -> None:
        try:
            data, sender = sock.recvfrom(65535)
        except OSError:
            return
        try:
            reply = self.handle(data, self.clock())
        except (TypeError, ValueError, KeyError) as error:      # a shape nothing above expected: dropped like any other
            log.warning("dropped a datagram from %s: %s: %s", sender, type(error).__name__, error)
            return
        if reply is not None:
            with contextlib.suppress(OSError):
                sock.sendto(json.dumps(reply).encode(), sender)

    def close(self) -> None:
        """Stop every worker: each darkens its lamp."""
        self.stopping.set()
        for worker in self.workers.values():
            worker.stop()


def revision(repo: Path = REPO) -> dict:
    """The revision this service runs: a deployed tree's REVISION file (`tatbot ros deploy` writes it), else git's."""
    stamp = repo / "REVISION"
    if stamp.is_file():
        words = stamp.read_text().split()
        return {"revision": words[0] if words else "unknown", "dirty": "dirty=1" in words}

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()

    return {"revision": git("rev-parse", "HEAD") or "unknown", "dirty": bool(git("status", "--porcelain"))}


def frame_recorder(path: Path, name: str):
    """What a dry run's lamp does with the frames it would have been sent: one line each time, to `path`."""
    def record(tone: dict, frames: list[bytes]) -> None:
        with open(path, "a") as out:
            out.write(json.dumps({"t": _utc(), "lamp": name, "shows": looks_.text(tone),
                                  "frames": [frame.hex(" ") for frame in frames]}) + "\n")
    return record


def ruled_here(config: rules.Config) -> dict[str, dict]:
    """The ruled lamps whose role this node holds."""
    nmap = nodes.load(REPO)
    return config.ruled(nodes.roles_of(nmap, nodes.this_node(nmap)))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dry-run", action="store_true",
                   help="drive no lamp: record the frames each would be sent, and serve every ruled lamp")
    p.add_argument("--port", type=int, help="listen here on 127.0.0.1 (default: service.port in config/lights.json)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = rules.load()
    # A dry run is a rehearsal of the config, on any node: it serves every ruled lamp, whoever holds its role.
    entries = config.ruled() if args.dry_run else ruled_here(config)
    if not entries:
        print("tatbot light service: config/lights.json gives this node no lamp with rules", file=sys.stderr)
        return EXIT_NO_LAMPS
    port = config.port if args.port is None else args.port
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError as error:
        print(f"tatbot light service: 127.0.0.1:{port}: {error} (is one running already?)", file=sys.stderr)
        return 1
    about = {**revision(), "dry_run": args.dry_run, "port": sock.getsockname()[1]}
    run = tatbot_runlog.init("light", meta={"light": {"lamps": sorted(entries), **about}})
    about.update(run_id=run.run_id, started=_utc())
    if args.dry_run:
        lamps = {name: driver.RecordingLamp(entry["model"], frame_recorder(run.dir / "frames.jsonl", name))
                 for name, entry in entries.items()}
    else:
        lamps = {name: driver.lamp(entry) for name, entry in entries.items()}

    def event(kind: str, **fields) -> None:
        run.event(kind, **fields)
        log.info("%s %s", kind, " ".join(f"{key}={value}" for key, value in fields.items() if value is not None))

    service = Service(config, lamps, event=event, own_facts=OwnFacts(config.timezone), about=about)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: service.stopping.set())
    log.info("serving %s on 127.0.0.1:%s at %s%s", ", ".join(entries), about["port"], about["revision"][:12],
             " (dry run)" if args.dry_run else "")
    try:
        service.run(sock)
    finally:
        service.close()
        sock.close()
        run.finalize(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
