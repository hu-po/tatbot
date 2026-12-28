"""The light service (scripts/lib/tatbot_light_service.py): facts, claims, a lost link and a stop through a real
loopback socket against a recording lamp, read back from `status` and the run log; and the same pieces one at a
time against a clock the test holds. No radio."""

from __future__ import annotations

import dataclasses
import json
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/lib"))
import tatbot_light as light  # noqa: E402
import tatbot_light_driver as driver  # noqa: E402
import tatbot_light_rules as rules  # noqa: E402
import tatbot_light_service as service  # noqa: E402
import tatbot_runlog  # noqa: E402

CONFIG = rules.load()


def place(layer: str, show: str | None = None) -> int:
    """Where the shipped rule of that layer and look sits in the end-effector lamp's list, from 1."""
    listed = CONFIG.lamps["ee"]["rules"]
    return next(i for i, rule in enumerate(listed, 1) if rule["layer"] == layer and rule.get("show") == show)


WORK, MANUAL = place("work", "white"), place("manual")
ON, OFF = "78 81 01 01 fb", "78 81 01 02 fc"
WHITE, RED, BLUE = "78 87 05 0a 38 32 00 00 78", "78 86 04 00 00 64 28 8e", "78 86 04 f0 00 64 1e 74"
BEACON = {"hue": 240, "sat": 100, "brightness": 30, "pattern": "blink", "period_s": 0.4}


def until(condition, timeout_s: float = 5.0):
    deadline = time.monotonic() + timeout_s
    while not (found := condition()):
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)
    return found


class Rig:
    """A service on an ephemeral loopback port over one recording lamp, its run log under the test's directory."""

    def __init__(self, tmp_path: Path):
        self.run = tatbot_runlog.init("light", root=tmp_path / "logs", attach_logging=False, emit_banner=False,
                                      prune_first=False)
        self.lamp = driver.RecordingLamp("neewer-rgb62")
        self.own = {"hour": 12.0, "reading": False}
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.service = service.Service(CONFIG, {"ee": self.lamp}, event=self.run.event, own_facts=lambda: dict(self.own),
                                       about={"revision": "abc123", "run_id": self.run.run_id})
        self.thread = threading.Thread(target=self.service.run, args=(self.sock,), daemon=True)
        self.thread.start()

    def ask(self, **request) -> dict:
        reply = driver.ask_service(self.port, request)
        assert reply is not None, "the service did not answer"
        return reply

    def tell(self, **report) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(json.dumps({"schema": driver.SCHEMA, "op": "facts", "source": "session", **report}).encode(),
                        ("127.0.0.1", self.port))

    def ee(self) -> dict:
        return self.ask(op="status")["lamps"]["ee"]

    def sent(self) -> list[str]:
        return [frame.hex(" ") for frame in self.lamp.frames]

    def events(self, *kinds: str) -> list[dict]:
        rows = [json.loads(line) for line in (self.run.dir / "run.jsonl").read_text().splitlines()]
        return [row for row in rows if row["kind"] in kinds]

    def stop(self) -> None:
        self.service.stopping.set()
        self.thread.join(5.0)
        self.service.close()
        self.sock.close()
        self.run.finalize(0)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "RETRY_S", 0.3)
    monkeypatch.setattr(service, "CHECK_S", 0.05)
    rig = Rig(tmp_path)
    yield rig
    if rig.thread.is_alive():
        rig.stop()


def look(rig: Rig) -> tuple:
    said = rig.ee()
    return said["look"], said["layer"], said["rule"]


def test_facts_claims_a_lost_link_and_a_stop_over_a_loopback_socket(rig):
    # At rest: dark, by no rule, and the worker has darkened a lamp whose state it did not know.
    until(lambda: rig.ee()["link"] == "sound")
    assert look(rig) == ("dark", None, None) and rig.sent() == [OFF]
    assert rig.ask(op="status")["service"] == {"revision": "abc123", "run_id": rig.run.run_id}

    # The session reports a goal: the work rule's white. A reading takes over without a frame, both being white.
    rig.tell(facts={"goal": True, "run_id": "20261211T000000Z-node-0001"}, ttl_s=60)
    until(lambda: look(rig) == ("white", "work", WORK))
    until(lambda: rig.sent() == [OFF, ON, WHITE])
    rig.own["reading"] = True
    until(lambda: look(rig) == ("white", "reading", 1))
    rig.own["reading"] = False
    until(lambda: look(rig) == ("white", "work", WORK))
    assert rig.sent() == [OFF, ON, WHITE]

    # A claim with an expiry sits over the work rule, and ends itself.
    claimed = rig.ask(op="claim", lamp="ee", name="stopped", look=CONFIG.looks["stopped"], for_s=0.4)["lamps"]["ee"]
    assert (claimed["look"], claimed["layer"], claimed["rule"]) == ("stopped", "manual", MANUAL)
    assert claimed["claim"]["look"] == "stopped" and 0 < claimed["claim"]["ends_in_s"] <= 0.4
    until(lambda: rig.sent()[-1] == RED)
    until(lambda: look(rig) == ("white", "work", WORK) and rig.sent()[-2:] == [RED, WHITE])
    assert rig.ee()["claim"] is None

    # A claim of a look of more than one tone is played until it is released.
    assert rig.ask(op="claim", lamp="ee", name="beacon", look=BEACON)["lamps"]["ee"]["claim"] == {
        "look": "beacon", "ends_in_s": None}
    until(lambda: rig.sent().count(BLUE) >= 2 and rig.sent().count(OFF) >= 3)
    assert rig.ask(op="release", lamp="ee")["lamps"]["ee"]["claim"] is None
    until(lambda: look(rig) == ("white", "work", WORK) and rig.sent()[-1] == WHITE)

    # The link is lost: one note, and it is tried again until it is back.
    rig.lamp.fail = True
    said = until(lambda: (said := rig.ee())["link"] == "lost" and said)
    assert said["link_error"] and said["look"] == "white"        # what it should show does not change
    rig.lamp.fail = False
    until(lambda: rig.ee()["link"] == "sound")
    assert rig.sent()[-2:] == [ON, WHITE]                        # its state was unknown: the whole tone again

    # The session says goodbye: dark at once, no linger. Then a stop darkens a lit lamp.
    rig.tell(bye=True)
    until(lambda: look(rig) == ("dark", None, None) and rig.sent()[-1] == OFF)
    rig.tell(facts={"goal": True}, ttl_s=60)
    until(lambda: rig.sent()[-1] == WHITE)
    rig.stop()
    assert rig.sent()[-1] == OFF and rig.lamp.shown is None

    # The run log holds each change of look, link and claim, and never a frame.
    looks_logged = [(e["look"], e.get("layer"), e.get("rule")) for e in rig.events("look")]
    assert looks_logged == [("white", "work", WORK), ("white", "reading", 1), ("white", "work", WORK),
                            ("stopped", "manual", MANUAL), ("white", "work", WORK), ("beacon", "manual", MANUAL),
                            ("white", "work", WORK), ("dark", None, None), ("white", "work", WORK)]
    assert {e["run_id"] for e in rig.events("look")[:7]} == {"20261211T000000Z-node-0001"}
    assert rig.events("look")[0]["when"] == "goal within 60 s" and rig.events("look")[0]["lamp"] == "ee"
    assert [(e["kind"], e["look"], e.get("why")) for e in rig.events("claim", "release")] == [
        ("claim", "stopped", None), ("release", "stopped", "ran out"),
        ("claim", "beacon", None), ("release", "beacon", "released")]
    assert [e["state"] for e in rig.events("link")] == ["sound", "lost", "sound"]
    assert [e["run_id"] for e in rig.events("run")] == ["20261211T000000Z-node-0001"]
    assert len(rig.events("look", "link", "claim", "release")) < len(rig.sent())


def test_the_cli_reaches_the_service_through_the_driver(rig, monkeypatch, capsys):
    monkeypatch.setattr(light.rules, "load", lambda: dataclasses.replace(CONFIG, port=rig.port))
    monkeypatch.setattr(light.nodes, "load", lambda repo: {"here": {"roles": ["ros", "station"]}})
    monkeypatch.setattr(light.nodes, "this_node", lambda nmap: "here")
    monkeypatch.setattr(light, "PYTHON", sys.executable)

    def tatbot_light(*args: str) -> dict:
        assert light.main(["--json", *args]) == 0
        return json.loads(capsys.readouterr().out)["ee"]

    until(lambda: rig.ee()["link"] == "sound")
    said = tatbot_light("status", "ee")
    assert (said["look"], said["rule"], said["link"], said["service"]["revision"]) == ("dark", None, "sound", "abc123")
    assert said["facts"] == {"hour": 12.0, "reading": False}

    shown = tatbot_light("show", "stopped", "ee", "--for", "10m")
    assert (shown["look"], shown["layer"], shown["claim"]["look"]) == ("stopped", "manual", "stopped")
    assert 590 < shown["claim"]["ends_in_s"] <= 600
    until(lambda: rig.sent()[-1] == RED)

    assert tatbot_light("show", "white-blink", "ee")["look"] == "white-blink"         # the look itself went over
    assert tatbot_light("on", "ee", "--brightness", "80")["claim"] == {"look": "on", "ends_in_s": None}
    until(lambda: rig.sent()[-1] == "78 87 05 50 38 32 00 00 be")
    assert tatbot_light("off", "ee")["look"] == "off"
    until(lambda: rig.sent()[-1] == OFF)
    assert tatbot_light("auto")["claim"] is None

    until(lambda: rig.ee()["reads"] == "off")                   # the worker has asked the lamp since it went dark
    assert light.main(["status", "ee"]) == 0
    assert capsys.readouterr().out.strip() == "ee       neewer-rgb62  dark, no rule holds; link sound, lamp says off"
    assert light.main(["show", "stopped", "ee"]) == 0
    assert capsys.readouterr().out.strip() == (f"ee       neewer-rgb62  stopped, rule {MANUAL} (manual): claimed; "
                                               "link sound; claimed: stopped until released")


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def quiet(config=CONFIG, own=None, lamp=None):
    """A service that is ticked by hand: no thread, no socket, a clock the test holds."""
    events, clock = [], Clock()
    lamp = lamp or driver.RecordingLamp("neewer-rgb62")
    made = service.Service(config, {"ee": lamp}, event=lambda kind, **fields: events.append((kind, fields)),
                           own_facts=lambda: own if own is not None else {"hour": 12.0}, clock=clock)
    return made, lamp, events, clock


def datagram(**message) -> bytes:
    return json.dumps({"schema": driver.SCHEMA, **message}).encode()


def step(made, lamp, now: float) -> str:
    """One tick and one pass of the worker: what the lamp was shown."""
    made.tick(now)
    made.workers["ee"].step(now)
    return service.looks_.text(lamp.shown)


def test_a_goal_lingers_a_minute_after_a_session_that_died_and_not_after_a_goodbye():
    made, lamp, _, _ = quiet()
    made.handle(datagram(op="facts", source="session", facts={"goal": True}, ttl_s=2), 0.0)
    assert step(made, lamp, 1.0) == "white 5600 K at 10%"
    assert step(made, lamp, 59.9) == "white 5600 K at 10%"       # its facts expired at 2 s; the linger holds
    assert step(made, lamp, 60.0) == "dark"
    made.handle(datagram(op="facts", source="session", facts={"goal": True}, ttl_s=2), 100.0)
    assert step(made, lamp, 100.1) == "white 5600 K at 10%"
    made.handle(datagram(op="facts", source="session", bye=True), 100.2)
    assert step(made, lamp, 100.3) == "dark"


def test_the_sessions_run_is_named_once_as_it_opens():
    made, lamp, events, _ = quiet()
    made.handle(datagram(op="facts", source="session", facts={"goal": True, "run_id": None}, ttl_s=2), 0.0)
    step(made, lamp, 0.0)                                        # the goal's first instant: no run is open yet
    for now, run_id in ((0.1, "run-a"), (0.2, "run-a"), (0.3, None), (0.4, "run-b")):
        made.handle(datagram(op="facts", source="session", facts={"goal": True, "run_id": run_id}, ttl_s=2), now)
        step(made, lamp, now)
    assert [(kind, fields.get("run_id")) for kind, fields in events if kind in ("look", "run")] == [
        ("look", None), ("run", "run-a"), ("run", "run-b")]


def test_a_look_keeps_its_own_time_across_two_rules_that_show_it():
    blink = {"hue": 0, "sat": 100, "brightness": 40, "pattern": "blink", "period_s": 2}
    config = dataclasses.replace(CONFIG, looks={**CONFIG.looks, "blink": blink}, lamps={"ee": {**CONFIG.lamps["ee"], "rules": [
        {"layer": "a", "when": {"fact": "first"}, "show": "blink"}, {"layer": "b", "when": {"fact": "second"}, "show": "blink"}]}})
    made, lamp, events, _ = quiet(config, own={"first": True, "second": True})
    assert step(made, lamp, 0.0) != "dark"
    made.own_facts = lambda: {"second": True}
    assert step(made, lamp, 1.5) == "dark"                       # 1.5 s into the blink, not a fresh one
    assert [(fields["layer"], fields["rule"]) for kind, fields in events if kind == "look"] == [("a", 1), ("b", 2)]


@pytest.mark.parametrize("data", [
    b"not json", b"[1, 2]", json.dumps({"op": "status"}).encode(), datagram(op="dance"),
    json.dumps({"schema": "tatbot.light/9", "op": "status"}).encode(),
])
def test_a_datagram_that_cannot_be_read_is_dropped(data):
    made, _, events, _ = quiet()
    assert made.handle(data, 0.0) is None and events == []


@pytest.mark.parametrize("report", [
    {"source": "service", "facts": {"reading": True}},           # the service's own facts are not a sender's
    {"facts": {"reading": True}},
    {"source": "session", "facts": ["reading"]},
    {"source": "session", "facts": {"reading": True}, "ttl_s": -1},
])
def test_a_report_of_facts_that_cannot_be_read_changes_nothing(report):
    made, _, _, _ = quiet()
    assert made.handle(datagram(op="facts", **report), 0.0) is None
    assert made.facts.values(0.0) == {}


def test_unknown_keys_are_ignored():
    made, lamp, _, _ = quiet()
    made.handle(datagram(op="facts", source="session", facts={"goal": True}, ttl_s=2, colour="mauve"), 0.0)
    assert step(made, lamp, 0.1) == "white 5600 K at 10%"
    assert made.handle(datagram(op="status", verbose=True), 0.2)["ok"] is True


@pytest.mark.parametrize(("claim", "why"), [
    ({"lamp": "porch", "look": {"white": True}}, "does not drive 'porch' \\(it drives ee\\)"),
    ({"lamp": ["ee"], "look": {"white": True}}, "does not drive \\['ee'\\]"),
    ({"lamp": "ee", "look": {"pattern": "cycle", "step_s": 1, "tones": [5, 6]}}, "a tone is an object, not 5"),
    ({"lamp": "ee"}, "a claim is of a look"),
    ({"lamp": "ee", "look": {"kelvin": 900, "brightness": 50}}, "900 K is outside"),
    ({"lamp": "ee", "look": {"hue": 0, "brightness": 40, "pattern": "strobe"}}, "no pattern 'strobe'"),
    ({"lamp": "ee", "look": {"white": True}, "for_s": 0}, "for_s 0 is not a time"),
    ({"lamp": "ee", "look": {"white": True}, "for_s": "10m"}, "for_s '10m' is not a time"),
    ({"lamp": "ee", "look": {"white": True}, "for_s": float("nan")}, "for_s nan is not a time"),
    ({"lamp": "ee", "look": {"white": True}, "for_s": float("inf")}, "for_s inf is not a time"),
])
def test_a_claim_that_cannot_be_shown_is_refused_and_says_why(claim, why):
    made, _, events, _ = quiet()
    reply = made.handle(datagram(op="claim", **claim), 0.0)
    assert reply["ok"] is False and __import__("re").search(why, reply["error"])
    assert made.shown["ee"].claim is None and events == []


def test_a_new_claim_replaces_the_one_before_it():
    made, lamp, events, _ = quiet()
    made.handle(datagram(op="claim", lamp="ee", name="stopped", look=CONFIG.looks["stopped"]), 0.0)
    made.handle(datagram(op="claim", lamp="ee", name="waiting", look=CONFIG.looks["waiting"]), 1.0)
    assert step(made, lamp, 1.1) == "hue 35 sat 100 at 40%"
    assert [(kind, fields["look"], fields.get("why")) for kind, fields in events if kind in ("claim", "release")] == [
        ("claim", "stopped", None), ("release", "stopped", "replaced"), ("claim", "waiting", None)]


def test_a_worker_notes_a_lost_link_once_and_tries_again_after_the_wait():
    notes = []
    lamp = driver.RecordingLamp("neewer-rgb62")
    worker = service.Worker("ee", lamp, lambda kind, **fields: notes.append((fields["state"], fields.get("error"))))
    lamp.fail = True
    worker.want({"kelvin": 5600, "brightness": 10})
    worker.step(0.0)
    worker.step(1.0)
    worker.step(service.RETRY_S - 0.1)
    assert notes == [("lost", "the recording lamp is set to fail")] and worker.link == "lost"
    lamp.fail = False
    worker.step(service.RETRY_S - 0.1)                           # still inside the wait from the try at 0 s
    assert lamp.frames == []
    worker.step(service.RETRY_S)
    assert [f.hex(" ") for f in lamp.frames] == [ON, WHITE] and notes[-1] == ("sound", None)


def test_a_worker_outlives_whatever_its_link_raises(monkeypatch):
    monkeypatch.setattr(service, "CHECK_S", 0.01)
    notes = []

    class Broken(driver.RecordingLamp):
        def show(self, tone):
            raise AttributeError("a library's own failure")

    worker = service.Worker("ee", Broken("neewer-rgb62"), lambda kind, **fields: notes.append(fields)).start()
    until(lambda: notes)
    worker.stop()
    assert notes == [{"lamp": "ee", "state": "lost", "error": "AttributeError: a library's own failure",
                      "retry_s": service.RETRY_S}]
    assert not worker.thread.is_alive()


def test_a_worker_asks_the_lamp_whether_it_is_on_and_writes_again_what_did_not_arrive():
    notes = []
    lamp = driver.RecordingLamp("neewer-rgb62")
    worker = service.Worker("ee", lamp, lambda kind, **fields: notes.append((kind, fields)))
    white = {"kelvin": 5600, "brightness": 10}
    worker.want(white)
    worker.step(0.0)
    assert worker.reads is None                                  # just written: not asked yet
    worker.step(5.0)
    assert worker.reads is True and [f.hex(" ") for f in lamp.frames] == [ON, WHITE]
    lamp.reads = False                                           # the lamp says off: the power frame was lost
    worker.step(10.0)
    assert [f.hex(" ") for f in lamp.frames] == [ON, WHITE, ON, WHITE] and worker.reads is None
    worker.step(15.0)                                            # still off: written again, said once
    lamp.reads = None
    worker.step(20.0)
    assert worker.reads is True and not worker.contrary
    assert [(kind, fields.get("reads"), fields.get("shows")) for kind, fields in notes if kind == "resend"] == [
        ("resend", "off", "white 5600 K at 10%")]
    worker.want({"off": True})
    assert worker.reads is None                                  # a new tone: the old answer says nothing of it


def test_a_lamp_that_does_not_answer_is_left_as_it_is():
    class Silent(driver.RecordingLamp):
        def power(self, cancelled=lambda: False):
            return None

    notes, lamp = [], Silent("neewer-rgb62")
    worker = service.Worker("ee", lamp, lambda kind, **fields: notes.append(kind))
    worker.step(0.0)
    worker.step(5.0)
    assert worker.reads is None and [f.hex(" ") for f in lamp.frames] == [OFF] and notes == ["link"]


def test_a_new_tone_is_not_kept_waiting_for_the_lamps_answer():
    lamp = driver.RecordingLamp("neewer-rgb62")
    worker = service.Worker("ee", lamp, lambda kind, **fields: None)
    worker.step(0.0)

    def slow_power(cancelled=lambda: False):
        worker.want({"kelvin": 5600, "brightness": 10})          # a reading begins while the lamp is being asked
        assert cancelled()
        return None

    lamp.power = slow_power
    worker.step(5.0)
    assert worker.reads is None and worker._wake.is_set()        # the loop goes straight round again
    worker.step(5.0)
    assert [f.hex(" ") for f in lamp.frames] == [OFF, ON, WHITE]


def test_a_worker_sees_a_link_that_drops_while_nothing_changes():
    notes = []
    lamp = driver.RecordingLamp("neewer-rgb62")
    worker = service.Worker("ee", lamp, lambda kind, **fields: notes.append(fields["state"]))
    worker.step(0.0)
    lamp.fail = True
    worker.step(5.0)                                             # nothing new to show: it looks at the link
    lamp.fail = False
    worker.step(5.0 + service.RETRY_S)
    assert notes == ["sound", "lost", "sound"] and [f.hex(" ") for f in lamp.frames] == [OFF, OFF]


def test_the_services_own_facts_are_a_reading_the_hour_and_what_the_monitor_reads(monkeypatch):
    own = service.OwnFacts("UTC")()
    assert own["reading"] is False and 0 <= own["hour"] < 24
    assert set(own) <= {"reading", "hour", "node.temp_c", "robot.temp_c"}
    monkeypatch.setattr(service, "tatbot_sysmon", None)          # where the monitor is not shipped
    assert set(service.OwnFacts(None)()) == {"reading", "hour"}


def test_the_revision_is_the_deployed_trees_own(tmp_path):
    (tmp_path / "REVISION").write_text("0123abcd\ndirty=0\n")
    assert service.revision(tmp_path) == {"revision": "0123abcd", "dirty": False}
    (tmp_path / "REVISION").write_text("0123abcd\ndirty=1\n")
    assert service.revision(tmp_path)["dirty"] is True
    assert len(service.revision()["revision"]) == 40            # a checkout: git's


def test_a_dry_run_serves_every_ruled_lamp_and_a_node_with_none_exits_3(monkeypatch, capsys):
    monkeypatch.setattr(service.nodes, "load", lambda repo: {"here": {"roles": ["station"]}})
    monkeypatch.setattr(service.nodes, "this_node", lambda nmap: "here")
    assert service.ruled_here(CONFIG) == {}
    assert service.main([]) == service.EXIT_NO_LAMPS
    assert "no lamp with rules" in capsys.readouterr().err
    monkeypatch.setattr(service.nodes, "load", lambda repo: {"here": {"roles": ["ros"]}})
    assert list(service.ruled_here(CONFIG)) == ["ee"]


def test_a_dry_run_records_the_frames_it_would_send(tmp_path):
    record = service.frame_recorder(tmp_path / "frames.jsonl", "ee")
    lamp = driver.RecordingLamp("neewer-rgb62", record)
    lamp.show({"kelvin": 5600, "brightness": 10})
    lamp.show({"kelvin": 5600, "brightness": 10})                # no change: nothing sent, nothing recorded
    lamp.show({"off": True})
    rows = [json.loads(line) for line in (tmp_path / "frames.jsonl").read_text().splitlines()]
    assert [(row["lamp"], row["shows"], row["frames"]) for row in rows] == [
        ("ee", "white 5600 K at 10%", [ON, WHITE]), ("ee", "dark", [OFF])]
