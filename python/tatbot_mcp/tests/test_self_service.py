"""Calibration started by voice: its approval, and what it waits for."""

from __future__ import annotations

import json
from pathlib import Path

from tatbot_mcp import calibration
from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backends.real import CmdResult, RealBackend
from tatbot_mcp.server import build_mcp_server

REPO_ROOT = Path(__file__).resolve().parents[3]


async def test_a_pens_out_of_date_steps_need_approval_and_an_unread_tool_starts_none_of_them(tmp_path: Path):
    answers = [CmdResult(0, json.dumps({"tool_id": "lutin-7rl", "next": ["tatbot ros calib gauge"]}))]
    seen: list[list[str]] = []

    def runner(argv: list[str], _timeout: float) -> CmdResult:
        seen.append(argv[1:])
        if "cartridge" in argv:
            return answers[0]
        if "status" in argv:
            return CmdResult(0, json.dumps({
                "arm": "xarm", "units": {"session": "active"}, "page": {"summary": {"measured": 5}},
                "stack": {"safety": {"xarm": {"estop_ok": True, "latched": False, "landed": True}}}}))
        return CmdResult(5, "", "ssh timeout")

    def server(mode: str):
        real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=runner)
        return build_mcp_server(real, profile="station", approval=ApprovalGate(mode=mode)).server

    denied = (await server("deny").call_tool("calibrate", {})).structured_content
    assert denied["status"] == "approval_declined" and _setups(seen) == []
    answers[0] = CmdResult(5, "", "ssh timeout")          # which tool is on is not known: no pen's step is taken for it
    unread = (await server("auto").call_tool("calibrate", {})).structured_content
    assert unread["status"] == "failed" and _setups(seen) == []


DUE = {"part": "overhead", "name": "overhead camera", "minutes": 8, "state": "due", "why": "the camera or the arm has moved"}
FRESH = {"part": "wrist", "name": "wrist cameras", "minutes": 7, "state": "current", "why": "they were measured 6 days ago"}
PROBE = {"part": "tool", "name": "ultrasound probe", "minutes": 10, "state": "due", "why": "it was never measured"}


def _probe_rig(tmp_path: Path, *rows: dict, setup: CmdResult | None = None, progress: dict | None = None):
    """A probe fitted, the stack down and no sticker in view: the rig as the kiosk was asked to calibrate it."""
    seen: list[list[str]] = []

    def runner(argv: list[str], _timeout: float) -> CmdResult:
        seen.append(argv[1:])
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"tool_id": "eagleview-dual-linear"}))
        if argv[1:4] == ["ros", "setup", "--due"]:
            return CmdResult(0, json.dumps({"parts": rows})) if rows else CmdResult(5, "", "no answer from the arm's node")
        if argv[1:3] == ["ros", "setup"]:
            return setup or CmdResult(0, "setup started")
        if "ros" in argv and "status" in argv:
            return CmdResult(0, json.dumps({"arm": "xarm", "units": {"tatbot-ros.service": "inactive"}, "stack": {},
                                            "page": {"summary": {"measured": 0}}}))
        return CmdResult(0, json.dumps(progress if progress and argv[-1] == "setup" else {"status": "no_run"}))

    return RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=runner), seen


def _setups(seen: list[list[str]]) -> list[list[str]]:
    return [cmd for cmd in seen if cmd[:2] == ["ros", "setup"] and "--due" not in cmd]


def _asked(backend, what: str = "due", action: str = "calibrate"):
    chosen = calibration.plan(backend, action, what, None)
    return calibration.run(backend, chosen) if isinstance(chosen, calibration.CalibrationPlan) else chosen


def test_a_tool_that_has_to_find_the_touch_probe_waits_for_an_overhead_camera_that_moved(tmp_path: Path):
    """2026-12-28: the camera had turned on its mount, and the marker felt for the touch probe 5 cm beside it."""
    marker = {**PROBE, "name": "marker", "touches": True}
    real, seen = _probe_rig(tmp_path, {**DUE, "moved": True}, FRESH, marker)
    ran = _asked(real, "tool")
    assert ran.ran_steps == ["overhead", "tool"] and ran.skipped_steps == ["wrist"]
    assert _setups(seen)[-1][-4:] == ["--only", "overhead", "tool", "--detach"]
    assert ran.spoken.startswith("I started calibrating the overhead camera and the marker") and "about 18 minutes" in ran.spoken
    assert ("Overhead camera: the camera or the arm has moved, and the marker finds the palette's touch probe by it."
            in ran.spoken)
    for overhead, tool, what, parts in (
            (DUE, marker, "tool", ["tool"]),                                      # only old: it still points true
            ({**DUE, "moved": True}, {**marker, "touches": False}, "tool", ["tool"]),   # the palette's camera measures it
            ({**DUE, "moved": True}, marker, "wrist_cameras", ["wrist"]),
            ({**DUE, "moved": True}, marker, "everything", ["overhead", "wrist", "tool"])):
        assert _asked(_probe_rig(tmp_path, overhead, FRESH, tool)[0], what).ran_steps == parts


def test_with_the_software_down_the_red_button_shows_and_the_palettes_stop_is_not_called_fine(tmp_path: Path):
    """`estop_ok` is only its default then, and the chat told a visitor of it as a reading (2026-12-31)."""
    def runner(argv: list[str], _timeout: float) -> CmdResult:
        if "status" in argv and "cartridge" not in argv:
            return CmdResult(0, json.dumps({"arm": "xarm", "units": {"tatbot-ros.service": "inactive"}, "stack": None,
                                            "control_box_stop": True}))
        return CmdResult(5, "", "")

    arm = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=runner).live_state(force_ros=True).arm
    assert not arm.stack_up and arm.control_box_stop and not arm.ready_to_draw and arm.calibration_blockers == []
    assert "red button" in arm.blockers[0] and "palette" in arm.blockers[1]
