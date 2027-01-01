"""The kiosk against the native C++ session's faults, as a visitor meets them: a fake session answers the commands the real
backend runs, in the words the session and its client print, and what reaches the screen and the chat is read back.
Nothing moves. Each case is one the kiosk got wrong on the new session (2026-12-31 and after)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.real import CmdResult, RealBackend
from tatbot_mcp.ui.session import KioskSession
from tatbot_mcp.ui.stop_words import says_stop
from tatbot_mcp.ui.turn_guard import TurnGuard

REPO_ROOT = Path(__file__).resolve().parents[3]
PRESSED = {"estop_ok": False, "latched": True, "latch_reason": "estop", "landed": False}
AT_REST = {"estop_ok": True, "latched": False, "landed": True}
# What the client prints of its landing when the session refused it for the button (client_actions.cpp land()).
ESTOP_NOT_LANDED = "xarm: not landing: the e-stop is pressed or silent"
OVER_SKIN_WORDS = ("over the skin", "over skin", "needle")


class NativeSession:
    """What `tatbot ros ...` and `station-progress` answer. `run` is the newest draw run's progress record."""

    def __init__(self, station: Path) -> None:
        self.station = station
        self.safety: dict = dict(AT_REST)
        self.reachable = True
        self.tool = "kasimir-felt-marker"
        self.run: dict = {"status": "no_run"}
        self.on_cancel: dict = {"status": "fail", "ended": "cancelled"}
        self.land = CmdResult(0, json.dumps({"ok": True, "landed": [True], "message": "xarm: landed"}))
        self.launch = CmdResult(0, "started")
        self.cancel: CmdResult | None = None   # what `ros cancel` answers, when not the session's own reply

    def __call__(self, argv: list[str], _timeout: float) -> CmdResult:
        words = argv[1:]
        if argv[0].endswith("station-progress"):
            return CmdResult(0, json.dumps(self.run if words == ["draw"] else {"status": "no_run"}))
        if "cartridge" in words:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": self.tool}))
        if words[:2] == ["ros", "status"]:
            if not self.reachable:
                return CmdResult(255, "", "ssh: connect to host port 22: No route to host")
            return CmdResult(0, json.dumps({"arm": "xarm", "units": {"session": "active"}, "stack": {"safety": {"xarm": self.safety}},
                                            "page": {"summary": {"measured": 5}}}))
        if words[:2] == ["ros", "cancel"] and self.cancel is not None:
            return self.cancel
        if words[:2] == ["ros", "cancel"]:
            going = self.run.get("status") == "running"
            if going:   # the run's end clears its hold (ros_progress)
                self.run |= {"held": None, **self.on_cancel}
            return CmdResult(0, json.dumps({"ok": True, "canceling": int(going)}))
        if words[:3] == ["ros", "decide", "land"]:
            return self.land
        if words[:3] == ["ros", "constellation", "status"]:
            return CmdResult(0, json.dumps({"ok": True, "sites": {site: {"limb_deg": 0.0, "stickers_deg": 0.0} for site in ("forearm:right", "block")},
                                            "watch": {"site": "forearm:right", "running": True}}))
        if words[:2] == ["ros", "draw"]:
            if self.launch.code == 0:
                self.run = {"run": _run_id(), "status": "running", "ops": 2, "ops_done": 0, "program": words[2]}
            return self.launch
        return CmdResult(0, "{}")

    def drawing(self, **more) -> None:
        program = self.station / "designs" / "sun-1" / "prepared" / "program.json"
        self.run = {"run": _run_id(), "status": "running", "program": str(program), "ops": 9, "ops_done": 3, **more}


def _run_id() -> str:
    return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-node-ab12"


@pytest.fixture
def session(tmp_path: Path) -> NativeSession:
    return NativeSession(tmp_path)


@pytest.fixture
def backend(session: NativeSession, tmp_path: Path) -> RealBackend:
    return RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=session, cancel_poll_s=0.0, cancel_wait_polls=3,
                       ultrasound_status={"link": "streaming", "contact": 0.0, "source": "probe"})


def _press(backend: RealBackend, *, land: bool = True):
    early, needs_land, prompt = backend.prepare_stop_or_land(land=land)
    return early or backend.execute_stop_or_land(land=needs_land), prompt


def _over_skin(text: str) -> bool:
    return any(words in text.casefold() for words in OVER_SKIN_WORDS)


def test_the_emergency_stop_during_a_drawing_is_never_said_to_leave_the_arm_over_skin(backend: RealBackend, session: NativeSession):
    """The button stopped the drawing and kept its landing: the arm may stand anywhere, and the button is what to see to."""
    session.safety, session.on_cancel = dict(PRESSED), {"status": "fail", "ended": "cancelled", "not_landed": ESTOP_NOT_LANDED}
    session.drawing(held="latched: estop")
    backend.live_state(force_ros=True)

    stopped, _ = _press(backend, land=False)
    assert stopped.status != "held_over_skin" and not _over_skin(stopped.message), stopped.message
    assert "emergency stop" in stopped.message

    state = backend.live_state(force_ros=True)
    assert state.arm.held_over_skin_reason is None and "held_over_skin" not in state.faults
    assert not any(_over_skin(blocker) for blocker in state.arm.blockers)
    told = [event.message for event in backend.unread_events()[0]]
    assert told and not any(_over_skin(words) for words in told), told
    explained = backend.explain_fault().spoken or ""
    assert "emergency stop" in explained and not _over_skin(explained), explained

    session.land = CmdResult(1, json.dumps({"ok": False, "landed": [False], "message": ESTOP_NOT_LANDED}))
    landing, prompt = _press(backend)
    assert not _over_skin(prompt) and not _over_skin(landing.message) and "emergency stop" in landing.message, landing.message

    # pressed while it landed: the move stops where it is, latched (arm.cpp)
    session.land = CmdResult(1, json.dumps({"ok": False, "landed": [False], "message": "xarm: not landing: latched: estop"}))
    landing, prompt = _press(backend)
    assert not _over_skin(prompt) and not _over_skin(landing.message) and "emergency stop" in landing.message, landing.message
    assert backend.live_state(force_ros=True).arm.held_over_skin_reason is None


def test_a_drawing_that_could_not_land_over_skin_says_so_without_the_sessions_own_words(backend: RealBackend, session: NativeSession):
    why = ("xarm: not landed: the tip would come within 4 mm of the page, or over skin that nobody measured. The arm holds "
           "there and does not land, because the landing swings the arm and turns the wrist")
    session.safety = {"estop_ok": True, "latched": True, "latch_reason": "guard_force", "landed": False}
    session.drawing()
    backend.live_state(force_ros=True)
    session.run |= {"status": "fail", "ended": "error: latched: guard_force", "not_landed": why}

    state = backend.live_state(force_ros=True)
    reason = state.arm.held_over_skin_reason or ""
    assert "nobody measured" in reason and not any(words in reason for words in ("xarm:", "not land", "holds there")), reason
    said = [event.message for event in backend.unread_events()[0]] + [backend.explain_fault().spoken or ""]
    assert not any("xarm:" in words or "not landing" in words for words in said), said

    session.land = CmdResult(1, json.dumps({"ok": False, "landed": [False], "message": why.replace("not landed", "not landing")}))
    landed, prompt = _press(backend)
    assert landed.status == "held_over_skin" and "over the skin" in prompt
    assert "xarm:" not in landed.message and "not landing" not in landed.message, landed.message

    # as the arm's run logs have it since 2026-12-30, with the command that lands it
    session.land = CmdResult(1, json.dumps({"ok": False, "landed": [False], "message": "xarm: not landing: the needle is held "
                                            "(latched: guard_snag): free it, then `tatbot ros decide land`. The arm holds there"}))
    landed, _ = _press(backend)
    assert landed.status == "held_over_skin" and "needle is held" in landed.message, landed.message
    assert not any(words in landed.message for words in ("`", "tatbot", "latched:")), landed.message
    controller = "xarm: not landing: the controller reports an error: `tatbot ros up` starts the stack again and lands the arm"
    session.land = CmdResult(1, json.dumps({"ok": False, "landed": [False], "message": controller}))
    landed, _ = _press(backend)
    assert "fault of its own" in landed.message and "`" not in landed.message, landed.message
    # after a dip (touch.cpp): the tool is in the palette's cap, not over skin
    session.land = CmdResult(1, json.dumps({"ok": False, "landed": [False], "message": (
        "xarm: not landing: the tool may be in the cap inkcap_large_2: `tatbot ros draw <program> --resume r1` takes it out. Or "
        "take the cap from under it by hand, on the ros node remove ~/.local/state/tatbot/in-cap-xarm.json, then `tatbot ros "
        "decide land`")}))
    landed, _ = _press(backend)
    assert landed.status != "held_over_skin" and not _over_skin(landed.message) and "ink cap" in landed.message, landed.message
    assert not any(words in landed.message for words in ("`", "~/", "ros node")), landed.message

    session.safety, session.land = dict(AT_REST), CmdResult(0, json.dumps({"ok": True, "landed": [True], "message": "xarm: landed"}))
    assert backend.live_state(force_ros=True).arm.held_over_skin_reason is None   # landed since: the old refusal is gone


def test_a_landing_or_a_stop_that_failed_shows_no_command_line(backend: RealBackend, session: NativeSession):
    """The page puts the answer to LAND and Stop in the chat as it is (web/kiosk topbar.ts stopNotice)."""
    session.safety = {"estop_ok": True, "latched": False, "landed": False}
    for code, said in ((6, "tatbot ros decide: the rig is held by another-session since 09:12 (tatbot ros turn)"),
                       (5, "ssh: connect to host port 22: No route to host"), (1, "Traceback (most recent call last):")):
        session.land = CmdResult(code, "", said)
        landed, _ = _press(backend)
        assert landed.ok is False and said not in landed.message and "tatbot" not in landed.message, landed.message
        assert "did not land" in landed.message
    session.drawing()
    session.cancel = CmdResult(5, "", "ssh: connect to host port 22: No route to host")
    stopped, _ = _press(backend, land=False)
    assert stopped.ok is False and "ssh" not in stopped.message and "emergency stop" in stopped.message, stopped.message


def test_a_scan_stopped_by_the_emergency_stop_never_says_the_probe_is_off_the_skin_or_over_it(backend: RealBackend, session: NativeSession):
    backend.forearm_layout = None
    session.tool = "eagleview-dual-convex"
    started = backend.ultrasound_scan("start", "forearm:right")
    assert started.status == "started", started.message
    session.safety = dict(PRESSED)
    session.on_cancel = {"status": "fail", "ended": "cancelled", "not_landed": ESTOP_NOT_LANDED}

    stopped = backend.execute_stop_or_land(land=False)
    words = stopped.message
    assert stopped.status != "held_over_skin" and not _over_skin(words) and "moved away" not in words, words
    assert "emergency stop" in words
    assert backend.live_state(force_ros=True).arm.held_over_skin_reason is None


def test_a_scan_the_session_refused_to_start_says_why_in_plain_words(backend: RealBackend, session: NativeSession):
    session.tool = "eagleview-dual-convex"
    session.launch = CmdResult(3, "", "tatbot ros draw: goal refused: the e-stop is pressed or silent")
    refused = backend.ultrasound_scan("start", "forearm:right")
    assert refused.ok is False and "goal refused" not in refused.message and "e-stop" not in refused.message, refused.message
    assert "emergency stop" in refused.message


def test_an_unreachable_robot_is_never_told_as_landed_or_with_its_stop_out(backend: RealBackend, session: NativeSession):
    session.reachable = False
    state = backend.live_state(force_ros=True)
    assert state.reachable is False and state.arm.landed is None
    told = KioskSession("http://unused")._visitor_message("is the arm ok?", state.model_dump(mode="json"))["content"]
    for field in ("estop_ok", "landed", "latched", "controller_error", "stack_up"):
        assert f'"{field}": true' not in told and f'"{field}": false' not in told, (field, told)


def test_the_arms_software_off_leaves_its_latch_and_controller_unread_not_clear():
    told = KioskSession("http://unused")._visitor_message("is it broken?", {
        "reachable": True, "arm": {"stack_up": False, "estop_ok": True, "latched": False, "controller_error": False}})["content"]
    assert '"latched": false' not in told and '"controller_error": false' not in told, told
    running = KioskSession("http://unused")._visitor_message("ok?", {
        "reachable": True, "arm": {"stack_up": True, "estop_ok": True, "latched": False, "controller_error": False}})["content"]
    assert '"latched": false' in running and '"controller_error": false' in running


def test_the_practice_block_is_never_said_to_show_bone(backend: RealBackend, session: NativeSession):
    mock = MockBackend(fitted_tool="eagleview-dual-convex")
    for action in ("start", "status", "status", "status", "status"):
        said = mock.ultrasound_scan(action, "block")
        assert "bone" not in said.message.casefold() and said.bone_visible is None, said.message
    assert mock.ultrasound_scan("start", "forearm:right").bone_visible is not None   # an arm has one

    backend.probe_bone_visible = True
    session.tool = "eagleview-dual-convex"
    assert backend._scan_result("status", None).bone_visible is True
    scanned = backend.ultrasound_scan("start", "block")
    assert scanned.bone_visible is None, scanned


def test_putting_the_marker_on_takes_up_no_scan_refused_for_the_probe():
    places = ("forearm:left", "forearm:right", "block")
    guard = TurnGuard(None).next_turn("scan my right forearm", places)
    guard.attempted = True
    guard.answered("ultrasound_scan", {"action": "start", "status": "refused", "exit_code": 2})
    guard.reply("The robot has the marker recorded on its arm, and a scan needs the ultrasound probe. Put the probe on, and say "
                "when it is on.")
    assert guard.held_up
    assert guard.next_turn("the probe is on now", places).site == "forearm:right"
    for words in ("I put the marker back on", "the marker is on the arm now", "never mind, I attached the pen"):
        assert guard.next_turn(words, places).site is None, words


def test_saying_the_emergency_stop_is_out_and_to_go_on_is_no_stop():
    """A stop said with it ends every start of that turn, so the drawing the visitor asked to go on with did not."""
    for words in ("I reset the e-stop, go on", "the e-stop is reset now, continue", "e-stop is up again, please continue",
                  "I unlocked the emergency stop, continue", "e-stop is not pressed anymore, go on", "e stop is fine now, go on",
                  "emergency stop released, continue", "I twisted the e-stop out, go on"):
        assert not says_stop(words), words
    for words in ("stop", "stop the scan", "stop, the e-stop is fine", "please stop now", "reset the arm and stop"):
        assert says_stop(words), words


def test_a_landing_the_estop_kept_on_the_way_down_is_not_over_skin_and_a_plain_reason_keeps_its_words():
    """Bugs that reached a review: the native landing's own e-stop string fell through to "over the skin", and a reason with a
    backtick but no ':' '.' ';' lost its last character or came out empty."""
    from tatbot_mcp.backends.real_scan import landing_kept, over_skin
    for words in ("xarm: not landing: latched on the way down: estop", "xarm: not landed: latched on the way down: estop_stale"):
        assert landing_kept(words) and "emergency stop" in landing_kept(words) and over_skin(words) is None, words
    assert over_skin("xarm: not landing: error in `cmd`") == "error in"
    assert over_skin("xarm: not landing: foo`cmd`") == "foo"
    assert over_skin("xarm: not landing: `tatbot ros up` needed") == "needed"
    bare = over_skin("xarm: not landing: `tatbot ros up`")
    assert bare and "`" not in bare
