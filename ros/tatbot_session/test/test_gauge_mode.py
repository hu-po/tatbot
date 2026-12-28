"""The page's wrist gauge follows the fitted tool: a datasheet that says the gauge cannot pin it takes touches."""
from __future__ import annotations

import shutil
from types import SimpleNamespace

import pytest
from tatbot_description import repo_root
from tatbot_session.executor_page import _PageMixin


@pytest.mark.parametrize(("tool", "mode"), [("eagleview-dual-convex", "off"), ("kasimir-felt-marker", "use")])
def test_a_tool_the_wrist_gauge_cannot_pin_takes_the_page_from_touches(tmp_path, tool, mode):
    (tmp_path / "config" / "tools").mkdir(parents=True)
    shutil.copy(repo_root() / "config" / "tools" / f"{tool}.yaml", tmp_path / "config" / "tools")
    (tmp_path / "config" / "workspace.yaml").write_text(f"xarm:\n  tool_id: {tool}\n")
    ex = SimpleNamespace(repo=tmp_path, arm="xarm", stack={"page": {"height": {"gauge": "use"}}})
    ex._ungaugeable = lambda: _PageMixin._ungaugeable(ex)
    assert _PageMixin._gauge_mode(ex) == mode


def test_a_hold_for_a_tool_the_gauge_cannot_pin_is_a_touch_there():
    """A probe's stroke hold is a guarded touch at the hold's point (page_touches), numbered as the hold."""
    calls = []
    ex = SimpleNamespace(_ungaugeable=lambda: True, _untouched_hover=lambda: False,
                         page_touches=lambda points, ledger, first=0: calls.append((points, first)) or ["contact"])
    assert _PageMixin._hold_once(ex, 3, (0.01, -0.02), None) == ["contact"]
    assert calls == [([(0.01, -0.02)], 3)]



def test_a_tool_the_gauge_cannot_pin_is_not_tracked_by_the_wrist():
    """The tracker reads the print by the pen's tip; a probe hides it, so none starts and no hover stops."""
    from tatbot_session.executor_track import _TrackMixin

    events = []
    ex = SimpleNamespace(tracker="before", _ungaugeable=lambda: True, event=lambda kind, text, *rest: events.append(text))
    _TrackMixin._start_tracking(ex, {}, None, 0.0)
    assert ex.tracker is None and "not tracking" in events[0]


def test_a_tool_the_gauge_cannot_pin_does_not_take_the_missing_hover_skin_stop_lift():
    """Ungaugeable tools never run hover stops, so _rides_measured must stay False (no +2.5 mm skin_stop_m lift)."""
    from tatbot_session.executor_track import _TrackMixin

    base = {
        "_curved": lambda: True,
        "pen": object(),
        "motion": {"pen": {"mode": "press"}},
        "_corrects": lambda: True,
        "stack": {"page": {"track": {"hover_stop": True}}},
    }
    assert _TrackMixin._rides_measured(SimpleNamespace(**base, _ungaugeable=lambda: False)) is True
    assert _TrackMixin._rides_measured(SimpleNamespace(**base, _ungaugeable=lambda: True)) is False


def test_confirm_off_skips_unreachable_switch_for_non_tattooing_tools():
    """An unpowered non-tattooing tool (probe/marker) skips switch confirmation, while a rotary pen still enforces it."""
    from tatbot_session.executor import ArmExecutor
    from tatbot_session.executor_track import _TrackMixin

    class DeadSwitch:
        on = False
        waits: list[float]

        def __init__(self) -> None:
            self.waits = []

        def wait(self, _want: bool, timeout: float) -> bool:
            self.waits.append(timeout)
            return False

        def is_off(self) -> bool:
            return False

        def why_off(self) -> str:
            return "switch unreachable"

    sw = DeadSwitch()
    probe_ex = SimpleNamespace(
        machine=sw,
        resource={"tool": {"id": "eagleview-dual-convex", "stroke_mm": None}},
        pen=SimpleNamespace(machine=False),
        machine_off=lambda: None,
        _confirm_s=lambda: 0.2,
    )
    probe_ex._machine_powered = lambda: ArmExecutor._machine_powered(probe_ex)
    _TrackMixin._confirm_off(probe_ex, "moved")
    assert sw.waits == []

    pen_ex = SimpleNamespace(
        machine=sw,
        resource={"tool": {"id": "lutin-7rl", "stroke_mm": 3.5}},
        pen=SimpleNamespace(machine=True),
        machine_off=lambda: None,
        _confirm_s=lambda: 0.2,
    )
    pen_ex._machine_powered = lambda: ArmExecutor._machine_powered(pen_ex)
    with pytest.raises(RuntimeError, match="did not confirm it off"):
        _TrackMixin._confirm_off(pen_ex, "moved")
    assert sw.waits == [0.2]
