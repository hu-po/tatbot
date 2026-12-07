"""The session's end-effector light (tatbot_session/light.py): which state each moment asks for, that it sends only
changes, that a missing light is one note and a retry, and that stopping the stack darkens it. No ROS, no radio."""
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import tatbot_description  # noqa: F401  (it puts scripts/lib, the light driver's home, on the path)
from tatbot_light_driver import LightError, neewer_frames
from tatbot_session import light

REPO = Path(__file__).resolve().parents[3]
ENTRY = {"model": "neewer-rgb62", "role": "ros", "ble_name": "N", "white": {"brightness": 50, "kelvin": 5600},
         "session": {"linger_s": 60, "stopped": {"hue": 0, "sat": 100, "brightness": 40},
                     "waiting": {"hue": 35, "sat": 100, "brightness": 40}}}


@pytest.mark.parametrize(("goal", "stopped", "waiting", "idle_s", "state"), [
    (True, False, False, 0.0, "white"),
    (False, False, False, 59.0, "white"),        # lingers between back-to-back goals
    (False, False, False, 60.0, "off"),
    (True, True, True, 0.0, "stopped"),          # a latched wait is a stop, not a question
    (True, False, True, 0.0, "waiting"),
    (False, True, False, 600.0, "off"),          # an e-stop pressed overnight does not keep it lit
])
def test_wanted(goal, stopped, waiting, idle_s, state):
    assert light.wanted(goal, stopped, waiting, idle_s, 60.0) == state


class FakeIO:
    def __init__(self):
        self.latched, self.estop_ok, self.errors = False, True, set()

    def flag(self, name):
        return name in self.errors

    def latch_text(self):
        return "latched"


def executor():
    return SimpleNamespace(busy=threading.Lock(), waiting=None, io=FakeIO())


class FakeLink:
    def __init__(self):
        self.sent, self.fail, self.closed = [], False, False

    def send(self, frames, tries=4):
        if self.fail:
            raise LightError("not advertising")
        self.sent.append(frames)
        return 1

    def close(self):
        self.closed = True


def rig():
    ex, link, notes = executor(), FakeLink(), []
    return ex, link, notes, light.SessionLight(ENTRY, [ex], notes.append, link)


def test_a_goal_lights_white_and_the_light_darkens_after_the_linger():
    ex, link, _, lamp = rig()
    lamp.step(0.0)
    assert link.sent == [neewer_frames(False)]
    ex.busy.acquire()
    lamp.step(1.0)
    lamp.step(1.1)                                   # unchanged: nothing sent
    assert link.sent[1:] == [neewer_frames(True, 50, 5600)]
    ex.busy.release()
    lamp.step(30.0)
    assert len(link.sent) == 2
    lamp.step(61.1)
    assert link.sent[-1] == neewer_frames(False)


def test_a_stop_and_a_question_show_their_colours_then_white_again():
    ex, link, _, lamp = rig()
    ex.busy.acquire()
    lamp.step(0.0)
    ex.io.estop_ok = False
    lamp.step(0.1)
    assert link.sent[-1] == neewer_frames(True, 40, hue=0, sat=100)
    ex.io.estop_ok, ex.waiting = True, "uncertain"
    lamp.step(0.2)
    assert link.sent[-1] == neewer_frames(True, 40, hue=35, sat=100)
    ex.waiting = None
    lamp.step(0.3)
    assert link.sent[-1] == neewer_frames(True, 50, 5600)


def test_a_missing_light_is_one_note_and_a_retry():
    ex, link, notes, lamp = rig()
    link.fail = True
    ex.busy.acquire()
    lamp.step(0.0)
    lamp.step(1.0)
    assert len(notes) == 1 and "unreachable" in notes[0]
    link.fail = False
    lamp.step(light.RETRY_S - 1)
    assert link.sent == []
    lamp.step(light.RETRY_S + 0.1)
    assert link.sent == [neewer_frames(True, 50, 5600)] and "reachable again" in notes[-1]


def test_stopping_the_stack_darkens_a_lit_light():
    ex, link, _, lamp = rig()
    ex.busy.acquire()
    lamp.step(0.0)
    lamp.close()
    assert link.sent[-1] == neewer_frames(False) and link.closed


def test_the_rig_config_gives_the_session_its_light():
    entry = light.session_entry(REPO)
    assert entry is not None and entry["model"] == "neewer-rgb62"
    light.SessionLight(entry, [], print, FakeLink())   # every colour builds


def test_only_real_hardware_drives_a_light():
    assert light.from_stack(REPO, {"hardware": "mock"}, [], print) is None
