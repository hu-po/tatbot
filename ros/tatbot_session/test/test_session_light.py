"""What the session tells the light service (tatbot_session/light.py): the facts each executor state gives, that
they go out as datagrams nothing waits on, and that the shipped rules turn them into the looks the session's
own light code showed. No ROS, no radio."""
import json
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import tatbot_description  # noqa: F401  (it puts scripts/lib, the light service's home, on the path)
import tatbot_light_driver as driver
import tatbot_light_rules as rules
import tatbot_light_service as service
from tatbot_session import light

REPO = Path(__file__).resolve().parents[3]
CONFIG = rules.load()
WHITE = {"kelvin": 5600, "brightness": 10}
EVENING = {"hue": 38, "sat": 85, "brightness": 25}
RED = {"hue": 0, "sat": 100, "brightness": 40}
AMBER = {"hue": 35, "sat": 100, "brightness": 40}
DARK = {"off": True}


class FakeIO:
    def __init__(self):
        self.latched, self.estop_ok, self.errors, self.latch_reason = False, True, set(), 0

    def flag(self, name):
        return name in self.errors

    def latch_text(self):
        return {4: "stall", 11: "guard_snag"}[self.latch_reason]


def executor():
    return SimpleNamespace(busy=threading.Lock(), waiting=None, waiting_sheet=False, io=FakeIO())


def told(ex, runs=None) -> dict:
    return light.facts({"xarm": ex}, runs or {})


def test_an_idle_session_reports_nothing_true():
    assert told(executor()) == {"goal": False, "waiting": None, "stopped": None, "latch_reason": 0,
                                "sheet_away": False, "run_id": None}


def test_a_goal_its_run_and_a_wait_are_reported():
    ex = executor()
    ex.busy.acquire()
    ex.waiting, ex.waiting_sheet = "uncertain", True
    said = told(ex, {"xarm": SimpleNamespace(run_id="20261211T000000Z-node-0001")})
    assert said == {"goal": True, "waiting": "uncertain", "stopped": None, "latch_reason": 0, "sheet_away": True,
                    "run_id": "20261211T000000Z-node-0001"}


def test_a_stop_is_named_by_its_latch_or_by_what_blocks_the_arm():
    ex = executor()
    ex.io.latched, ex.io.latch_reason = True, 4
    assert (told(ex)["stopped"], told(ex)["latch_reason"]) == ("stall", 4)
    ex.io.errors.add("controller_error")                 # the latch names the stop while there is one
    assert told(ex)["stopped"] == "stall"
    ex.io.latched = False
    assert (told(ex)["stopped"], told(ex)["latch_reason"]) == ("controller_error", 0)
    ex.io.errors.clear()
    ex.io.estop_ok = False
    assert told(ex)["stopped"] == "estop"
    ex.io.estop_ok, ex.waiting = True, "latched"         # a latched wait is a stop, not a question
    assert (told(ex)["stopped"], told(ex)["waiting"]) == ("latched", "latched")


def test_the_first_stopped_arm_speaks_for_the_session():
    moving, halted = executor(), executor()
    halted.io.latched, halted.io.latch_reason = True, 11
    moving.busy.acquire()
    said = light.facts({"left": moving, "right": halted}, {})
    assert (said["goal"], said["stopped"], said["latch_reason"]) == (True, "guard_snag", 11)


@pytest.fixture
def listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(5.0)
    yield sock
    sock.close()


def test_the_sender_reports_ten_times_a_second_and_says_goodbye(listener):
    ex = executor()
    ex.busy.acquire()
    sender = light.FactSender(listener.getsockname(), lambda: told(ex)).start()
    first = json.loads(listener.recv(65535))
    assert first == {"schema": driver.SCHEMA, "op": "facts", "source": "session", "ttl_s": light.TTL_S, "facts": told(ex)}
    began = time.monotonic()
    for _ in range(5):
        listener.recv(65535)
    assert 0.3 < time.monotonic() - began < 2.0          # five more reports at about POLL_S each
    sender.close()
    last = None
    listener.settimeout(0.3)
    with pytest.raises(socket.timeout):
        while True:
            last = json.loads(listener.recv(65535))
    assert last == {"schema": driver.SCHEMA, "op": "facts", "source": "session", "bye": True}
    assert not sender.thread.is_alive()


def test_nothing_listening_is_not_the_sessions_concern(listener):
    addr = listener.getsockname()
    listener.close()
    sender = light.FactSender(addr, lambda: {"goal": True})
    for _ in range(3):
        sender.step()                                    # no service: each report goes nowhere, quietly
    sender.close()


def test_a_reading_that_fails_is_one_report_missed(listener):
    calls = []

    def read():
        calls.append(None)
        if len(calls) == 1:
            raise RuntimeError("an executor mid-change")
        return {"goal": True}

    sender = light.FactSender(listener.getsockname(), read).start()
    assert json.loads(listener.recv(65535))["facts"] == {"goal": True}
    sender.close()


def test_only_real_hardware_tells_this_nodes_service(monkeypatch):
    monkeypatch.delenv(light.ADDR_ENV, raising=False)
    assert light.service_addr(REPO, {"hardware": "real"}) == ("127.0.0.1", CONFIG.port)
    assert light.service_addr(REPO, {"hardware": "mock"}) is None
    assert light.from_stack(REPO, {"hardware": "mock"}, {}, {}) is None


def test_a_stated_address_is_told_on_any_hardware(monkeypatch):
    monkeypatch.setenv(light.ADDR_ENV, "127.0.0.1:17646")
    assert light.service_addr(REPO, {"hardware": "mock"}) == ("127.0.0.1", 17646)
    monkeypatch.setenv(light.ADDR_ENV, ":17647")
    assert light.service_addr(REPO, {"hardware": "sim"}) == ("127.0.0.1", 17647)
    monkeypatch.setenv(light.ADDR_ENV, "nowhere")
    with pytest.raises(ValueError):
        light.service_addr(REPO, {"hardware": "mock"})


class Rig:
    """An executor, and the light service's own code told its facts: what the shipped rules show the lamp."""

    def __init__(self, hour: float = 12.0):
        self.ex, self.lamp = executor(), driver.RecordingLamp("neewer-rgb62")
        self.service = service.Service(CONFIG, {"ee": self.lamp}, event=lambda *a, **k: None,
                                       own_facts=lambda: {"hour": hour})

    def at(self, now: float) -> dict:
        """The session reports, the service ticks and the lamp's worker writes: what the lamp then shows."""
        report = {"schema": light.SCHEMA, "op": "facts", "source": light.SOURCE, "ttl_s": light.TTL_S, "facts": told(self.ex)}
        self.service.handle(json.dumps(report).encode(), now)
        self.service.tick(now)
        self.service.workers["ee"].step(now)
        return self.lamp.shown


def test_a_goal_lights_white_and_the_lamp_darkens_after_the_linger():
    rig = Rig()
    assert rig.at(0.0) == DARK
    rig.ex.busy.acquire()
    assert rig.at(1.0) == rig.at(1.1) == WHITE
    assert len(rig.lamp.frames) == 3                     # off, then on and white; unchanged, nothing more is sent
    rig.ex.busy.release()
    assert rig.at(30.0) == WHITE and rig.at(61.0) == WHITE     # 60 s from the last report of the goal, at 1.1 s
    assert rig.at(61.2) == DARK


def test_a_stop_and_a_question_show_their_colours_then_white_again():
    rig = Rig()
    rig.ex.busy.acquire()
    assert rig.at(0.0) == WHITE
    rig.ex.io.estop_ok = False
    assert rig.at(0.1) == RED
    rig.ex.io.estop_ok, rig.ex.waiting = True, "uncertain"
    assert rig.at(0.2) == AMBER                          # the breath begins at the amber's own brightness
    assert rig.at(1.7)["hue"] == AMBER["hue"] and rig.at(1.7)["brightness"] < AMBER["brightness"]
    rig.ex.waiting = "latched"
    assert rig.at(1.8) == RED
    rig.ex.waiting = None
    assert rig.at(1.9) == WHITE


def test_a_latched_stall_flashes_its_number_on_the_lamp():
    rig = Rig()
    rig.ex.busy.acquire()
    rig.ex.io.latched, rig.ex.io.latch_reason = True, 4
    seen = "".join("." if rig.at(round(i * 0.1, 6)) == DARK else "#" for i in range(36))
    assert seen == "###...###...###...###..............."


def test_an_estop_pressed_overnight_does_not_keep_the_lamp_lit():
    rig = Rig()
    rig.ex.io.estop_ok = False
    assert rig.at(0.0) == DARK and rig.at(600.0) == DARK


def test_waiting_for_the_sheet_blinks_the_work_light():
    rig = Rig()
    rig.ex.busy.acquire()
    assert rig.at(0.0) == WHITE
    rig.ex.waiting_sheet = True
    assert rig.at(10.0) == WHITE                         # the blink begins lit
    assert rig.at(11.1) == DARK and rig.at(12.1) == WHITE
    rig.ex.waiting_sheet = False
    assert rig.at(12.2) == WHITE


def test_in_the_evening_the_work_light_and_its_blink_are_the_evening_tone():
    rig = Rig(hour=19.0)
    rig.ex.busy.acquire()
    assert rig.at(0.0) == EVENING
    rig.ex.waiting_sheet = True
    assert rig.at(10.0) == EVENING and rig.at(11.1) == DARK and rig.at(12.1) == EVENING
    rig.ex.waiting_sheet = False
    assert rig.at(12.2) == EVENING


def test_the_stack_stopping_darkens_the_lamp_at_once():
    rig = Rig()
    rig.ex.busy.acquire()
    assert rig.at(0.0) == WHITE
    rig.service.handle(json.dumps({"schema": light.SCHEMA, "op": "facts", "source": light.SOURCE, "bye": True}).encode(), 0.1)
    rig.service.tick(0.2)
    rig.service.workers["ee"].step(0.2)
    assert rig.lamp.shown == DARK


def test_the_session_and_the_service_speak_the_same_schema():
    assert light.SCHEMA == driver.SCHEMA
