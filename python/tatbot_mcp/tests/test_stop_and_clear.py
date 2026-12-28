"""A stop or a clear reaches a drawing at every point of its start, and says what the arm really did."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from tatbot_mcp.backends.real import CmdResult, RealBackend
from tatbot_mcp.ui.scene import SITE_STATE_FILE, VISITOR_STATE_FILE, save_site_state, save_visitor_reset

REPO_ROOT = Path(__file__).resolve().parents[3]


class Rig:
    """The commands the backend runs, with a drawing that takes its goal only on the `goal_at`th cancel."""

    def __init__(self, station: Path, goal_at: int = 1) -> None:
        self.station, self.goal_at = station, goal_at
        self.run: dict | None = None
        self.launched = self.cancels = 0
        self.after_cancel: list[dict] = [{"status": "fail", "ended": "cancelled", "held": None}]
        self.during: dict[str, Callable[[], None]] = {}
        design = station / "designs" / "sun-1"
        (design / "acq").mkdir(parents=True)
        (design / "acq" / "artwork.json").write_text("{}")
        (design / "job.json").write_text(json.dumps({"size_mm": [30]}))
        save_site_state(station / SITE_STATE_FILE, "forearm:left", False)
        self.backend = RealBackend(repo_root=REPO_ROOT, station_dir=station, runner=self, cancel_poll_s=0.0,
                                   cancel_wait_polls=4)

    def __call__(self, argv: list[str], _timeout: float) -> CmdResult:
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"tool_id": "kasimir-felt-marker"}))
        if "compile" in argv:
            self.during.pop("compile", lambda: None)()
            out = Path(argv[argv.index("-o") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "program.json").write_text(json.dumps({
                "resources": [{"tool": {"id": "kasimir-felt-marker"}}], "placement": {"site": "forearm:left"}}))
            return CmdResult(0, json.dumps({"est_s": 60.0}))
        if argv[1:3] == ["ros", "draw"]:
            self.launched += 1
            self.start()
            self.during.pop("launch", lambda: None)()
            return CmdResult(0, "started")
        if argv[1:3] == ["ros", "cancel"]:
            self.cancels += 1
            if self.run and self.run["status"] == "running" and self.cancels >= self.goal_at:
                self.pending = list(self.after_cancel)
                return CmdResult(0, json.dumps({"ok": True, "canceling": 1}))
            return CmdResult(0, json.dumps({"ok": True, "canceling": 0, "message": "no goal running"}))
        if argv[0].endswith("station-progress") and argv[1] == "draw" and self.run:
            if self.pending:
                self.run.update(self.pending.pop(0))
            return CmdResult(0, json.dumps(self.run))
        if "status" in argv:
            return CmdResult(0, json.dumps({
                "arm": "xarm", "units": {"session": "active"}, "page": {"summary": {"measured": 5}},
                "stack": {"safety": {"xarm": {"estop_ok": True, "latched": False, "landed": True}}}}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    def start(self, held: str | None = None) -> None:
        self.pending: list[dict] = []
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        program = self.station / "designs" / "sun-1" / "prepared" / "program.json"
        self.run = {"run": f"{stamp}-station-a", "status": "running", "held": held, "program": str(program)}

    def press_stop(self):
        early, needs_land, _ = self.backend.prepare_stop_or_land()
        return early or self.backend.execute_stop_or_land(land=needs_land)

    def clear(self) -> None:
        save_visitor_reset(self.station / VISITOR_STATE_FILE)


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


@pytest.mark.parametrize("act", ["press_stop", "clear"])
@pytest.mark.parametrize("when", ["preparing", "approving", "compiling again"])
def test_a_stop_or_a_clear_before_the_drawing_starts_keeps_it_from_starting(rig: Rig, act: str, when: str):
    said = []
    if when == "preparing":
        rig.during["compile"] = lambda: said.append(getattr(rig, act)())
    early, _, plan = rig.backend.prepare_draw("sun-1")
    if when == "preparing":
        assert early is not None and plan is None and "before it started" in early.message
    else:
        assert early is None and plan is not None
        if when == "approving":
            said.append(getattr(rig, act)())
        else:
            (rig.station / "designs" / "sun-1" / "prepared" / "summary.json").unlink()   # so it compiles once more
            rig.during["compile"] = lambda: said.append(getattr(rig, act)())
        res = rig.backend.execute_draw("sun-1", plan=plan)
        assert not res.ok and "did not draw" in res.message
    assert rig.launched == 0
    if act == "press_stop":
        assert said[0].ok and said[0].status == "cancelled" and "will not start" in said[0].message
    early, _, plan = rig.backend.prepare_draw("sun-1")          # and the next one asked for does start
    assert early is None and rig.backend.execute_draw("sun-1", plan=plan).ok and rig.launched == 1


def test_a_stop_while_the_drawing_is_being_sent_is_passed_on_to_it(rig: Rig):
    _, _, plan = rig.backend.prepare_draw("sun-1")
    rig.during["launch"] = lambda: setattr(rig.backend, "_stops", rig.backend._stops + 1)
    res = rig.backend.execute_draw("sun-1", plan=plan)
    assert not res.ok and rig.cancels == 1 and rig.run["status"] == "fail"


def test_a_stop_is_sent_again_until_the_starting_drawing_takes_it(tmp_path: Path):
    rig = Rig(tmp_path, goal_at=3)
    rig.start()
    res = rig.press_stop()
    assert res.ok and res.status == "cancelled" and rig.cancels == 3 and res.task.status == "cancelled"

    rig = Rig(tmp_path / "never", goal_at=99)
    rig.start()
    res = rig.press_stop()
    assert not res.ok and res.status == "failed" and "emergency stop" in res.message


def test_a_stop_at_the_depth_hold_says_landed_only_once_the_run_has_ended(rig: Rig):
    rig.start(held="depth hold")
    rig.after_cancel = [{}, {}, {"status": "fail", "ended": "cancelled", "held": None}]
    res = rig.press_stop()
    assert res.ok and res.task.status == "cancelled" and "landed" in res.message

    rig.start(held="depth hold")
    rig.after_cancel = []
    res = rig.press_stop()
    assert res.status == "cancelled" and "has not landed yet" in res.message

    rig.start(held="depth hold")
    rig.after_cancel = [{}, {"status": "fail", "ended": "cancelled", "held": None, "not_landed": "no lift found"}]
    assert rig.press_stop().status == "held_over_skin"


def test_how_a_drawing_ends_is_told_after_a_clear_in_the_middle_of_it(rig: Rig):
    rig.start()
    rig.run["run"] = "20200101T000000Z-station-a"
    rig.backend.live_state()
    rig.clear()
    rig.backend.live_state()
    rig.run.update(status="fail", ended="error: the sheet moved", error="the sheet moved")
    state = rig.backend.live_state()
    assert state.active_draw is not None and "the sheet moved" in state.faults
    events = rig.backend.task_status(0).events
    assert any(e.kind == "task_failed" and "the sheet moved" in e.message for e in events)
    refused, _, _ = rig.backend.prepare_draw(resume=True)       # it stays the last visitor's to go on with
    assert refused is not None and "before the chat was cleared" in refused.message
    rig.clear()
    assert rig.backend.live_state().active_draw is None


def test_a_restarted_daemons_notices_come_after_the_ones_already_read(rig: Rig):
    rig.start(held="depth hold")
    rig.backend.live_state()
    read = rig.backend.task_status(0).event_cursor
    time.sleep(1.1)
    again = RealBackend(repo_root=REPO_ROOT, station_dir=rig.station, runner=rig)
    again.live_state()
    assert [e.kind for e in again.task_status(read).events] == ["task_held"]


def test_a_clear_is_not_dated_after_it_happened(tmp_path: Path):
    from tatbot_mcp.ui.scene import load_visitor_reset, save_visitor_reset

    save_visitor_reset(tmp_path / "visitor.json", now_unix_s=1000.0007)
    assert load_visitor_reset(tmp_path / "visitor.json") <= 1000.0007   # rounded up, it hid how a drawing ended


def test_a_draw_that_failed_to_prepare_does_not_take_the_next_land(rig: Rig, monkeypatch):
    def _broken(*_args, **_kwargs):
        raise RuntimeError("unreadable program")

    monkeypatch.setattr(rig.backend, "_prepare_draw", _broken)
    with pytest.raises(RuntimeError):
        rig.backend.prepare_draw("any")
    assert rig.backend._draw_pending is False
