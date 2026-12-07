"""The bench's hold on the machine switch, against a switch that answers as the Pi's does. Stdlib + pytest:

    python3 -m pytest -q ros/tatbot_machine_supply/test
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[1] / "machine_hold.py"
spec = importlib.util.spec_from_file_location("machine_hold", SCRIPT)
mh = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mh
spec.loader.exec_module(mh)


class Switch:
    def __init__(self, starts=True):
        self.starts, self.on, self.closed, self.t = starts, False, False, 0.0
        self.answer = None

    def wait(self, on, timeout_s):
        self.on = on and self.starts
        self.answer = SimpleNamespace(powered=self.on, at=self.t)
        return self.on

    def why_off(self):
        return "the e-stop is pressed"

    def close(self):
        self.on, self.closed = False, True


def run(switch, polls, seconds=10.0, each=lambda switch, n: None):
    said, count = [], iter(range(1000))

    def closed():
        n = next(count)
        switch.t += 0.1
        if switch.answer and switch.answer.powered:
            switch.answer.at = switch.t         # the Pi answers every command
        each(switch, n)
        return n >= polls

    code = mh.hold(switch, confirm_s=2.0, seconds=seconds, closed=closed, clock=lambda: switch.t, say=said.append)
    return code, said


def test_it_holds_until_the_caller_lets_go_then_asks_off():
    switch = Switch()
    assert run(switch, polls=5) == (0, ["powered", "off"])
    assert switch.closed and not switch.on


def test_it_lets_go_by_itself_when_its_time_is_up():
    switch = Switch()
    assert run(switch, polls=999, seconds=1.0) == (0, ["powered", "off"])
    assert switch.t < 2.0 and switch.closed


def test_a_machine_that_does_not_start_is_refused_with_the_switchs_reason():
    switch = Switch(starts=False)
    assert run(switch, polls=5) == (mh.EXIT_REFUSED, ["refused: the e-stop is pressed", "off"])
    assert switch.closed


def test_a_machine_that_stops_while_held_ends_the_hold():
    def pressed(switch, n):
        if n == 2:
            switch.answer.powered = False

    code, said = run(Switch(), polls=50, each=pressed)
    assert code == mh.EXIT_REFUSED and said == ["powered", "stopped: the e-stop is pressed", "off"]


def test_a_switch_gone_silent_ends_the_hold():
    def silent(switch, n):
        if n >= 2:
            switch.answer.at = 0.2              # no answer since

    code, said = run(Switch(), polls=50, each=silent)
    assert code == mh.EXIT_REFUSED and said[1].startswith("stopped")
