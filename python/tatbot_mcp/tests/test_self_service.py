"""Kiosk voice self-service: explain a fault, restart the stack, stale-only calib, tool-swap guide."""

from __future__ import annotations

import json
from pathlib import Path

from tatbot_mcp import calibration
from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backend import calibration_refusal, explain_fault_from_state, steps_from_cartridge_next
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.real import CmdResult, RealBackend, _failed_error
from tatbot_mcp.backends.sim2 import Sim2Backend
from tatbot_mcp.models import DisruptionConfig, TaskSnapshot
from tatbot_mcp.server import build_mcp_server, inspect_schema_budget

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_schema_budget_still_holds_with_self_service_on_calibrate():
    sta = inspect_schema_budget(build_mcp_server(MockBackend(), profile="station"))
    sim = inspect_schema_budget(build_mcp_server(Sim2Backend(repo_root=REPO_ROOT), profile="sim"))
    assert sta["tool_count"] <= 14
    assert sta["est_schema_tokens"] < 2200
    assert sim["tool_count"] == 16
    assert sim["est_schema_tokens"] < 2700
    assert "self_service" not in sta["tools"]


def test_explain_fault_when_none_and_when_estop_or_collision():
    idle = MockBackend()
    none = idle.explain_fault()
    assert none.ok and none.status == "explained"
    assert "no fault" in none.spoken.lower()

    stopped = MockBackend(disruptions=DisruptionConfig(estop_pressed=True))
    estop = stopped.explain_fault()
    assert "emergency stop" in estop.spoken.lower()
    assert "palette's" in estop.spoken and "restart" not in estop.spoken   # a restart clears no stop

    hit = MockBackend(disruptions=DisruptionConfig(arm_latched_reason="collision trip"))
    collision = hit.explain_fault()
    assert "hit something" in collision.spoken.lower()
    assert "latch" in collision.spoken.lower()


def test_explain_fault_tracking_stale_calib_and_unlinked_probe():
    lost = MockBackend(disruptions=DisruptionConfig(page_lost=True))
    assert "stickers" in lost.explain_fault().spoken.lower()

    stale = MockBackend()
    stale.calib_stale.add("gauge")
    assert "calibration" in stale.explain_fault().spoken.lower()

    probe = MockBackend(fitted_tool="eagleview-dual-linear", probe_link="off")
    assert "probe" in probe.explain_fault().spoken.lower()


def test_restart_stack_resets_sim_and_refuses_busy_or_estop():
    mock = MockBackend()
    mock.stack_up = False
    ready = mock.restart_stack()
    assert ready.ok and ready.status == "restarted"
    assert mock.stack_up is True

    drawing = MockBackend()
    drawing.active_draw = TaskSnapshot(task_id="d1", verb="draw", status="running")
    refused = drawing.restart_stack()
    assert not refused.ok and refused.exit_code == 3
    assert "drawing" in refused.spoken.lower()

    scanning = MockBackend()
    scanning.active_scan = TaskSnapshot(task_id="s1", verb="ultrasound_scan", status="running")
    assert scanning.restart_stack().ok is False

    estop = MockBackend(disruptions=DisruptionConfig(estop_pressed=True))
    blocked = estop.restart_stack()
    assert not blocked.ok
    assert "emergency stop" in blocked.spoken.lower()
    assert estop.disruptions.estop_pressed is True

    latched = MockBackend(disruptions=DisruptionConfig(arm_latched_reason="collision trip"))
    held = latched.restart_stack()
    assert not held.ok
    assert latched.disruptions.arm_latched_reason == "collision trip"


def test_calibrate_stale_runs_nothing_when_current_and_only_stale_steps_otherwise():
    current = MockBackend()
    up = current.calibrate_stale()
    assert up.ok and up.status == "up_to_date"
    assert current.active_calibrate is None

    stale = MockBackend()
    stale.calib_stale.update({"gauge", "page"})
    ran = stale.calibrate_stale()
    assert ran.ok and ran.status == "started"
    assert ran.ran_steps == ["gauge", "page"]
    assert "register" in ran.skipped_steps
    assert ran.resume_from == "gauge"
    assert stale.calib_stale == set()


def test_guide_tool_swap_checklist_already_fitted_apply_and_mid_draw_refusal():
    mock = MockBackend(fitted_tool="kasimir-felt-marker")
    already = mock.guide_tool_swap("marker")
    assert already.ok and "already fitted" in already.spoken.lower()

    guide = mock.guide_tool_swap("ultrasound_probe")
    assert guide.ok and guide.status == "guided"
    assert len(guide.checklist) == 4
    assert "gel" in guide.checklist[1].lower()
    assert mock.fitted_tool == "kasimir-felt-marker"

    swapped = mock.guide_tool_swap("ultrasound_probe", apply=True)
    assert swapped.ok and swapped.status == "swapped"
    assert mock.fitted_tool_kind == "ultrasound_probe"
    assert mock.calib_stale == set() and "gauge" not in guide.spoken   # a probe has no wrist gauge to measure

    busy = MockBackend()
    busy.active_draw = TaskSnapshot(task_id="d1", verb="draw", status="running")
    refused = busy.guide_tool_swap("marker")
    assert not refused.ok and refused.exit_code == 6


def test_sim2_backend_runs_all_four_self_service_flows():
    sim = Sim2Backend(repo_root=REPO_ROOT, fitted_tool="kasimir-felt-marker")
    explained = sim.explain_fault()
    assert explained.ok and explained.spoken

    sim.stack_up = False
    restarted = sim.restart_stack()
    assert restarted.ok and sim.stack_up is True

    current = sim.calibrate_stale()
    assert current.status == "up_to_date"

    guided = sim.guide_tool_swap("ultrasound_probe")
    assert guided.status == "guided"
    applied = sim.guide_tool_swap("ultrasound_probe", apply=True)
    assert applied.status == "swapped"
    stale = sim.calibrate_stale()
    assert stale.ok and stale.status == "up_to_date"


def test_real_backend_self_service_uses_live_verbs_and_survives_no_fault(tmp_path: Path):
    seen: list[list[str]] = []

    def runner(argv: list[str], _timeout: float) -> CmdResult:
        seen.append(list(argv))
        if argv[-2:] == ["status", "--json"] and "cartridge" in argv:
            return CmdResult(0, json.dumps({"tool_id": "kasimir-felt-marker", "next": []}))
        if "status" in argv and "--json" in argv and "ros" in argv:
            payload = {
                "arm": "xarm",
                "units": {"session": "active"},
                "stack": {"safety": {"xarm": {"estop_ok": True, "latched": False, "landed": True}}},
                "page": {"summary": {"measured": 5}},
            }
            return CmdResult(0, json.dumps(payload))
        if "cartridge" in argv and "fit" in argv:
            return CmdResult(0, "fitted")
        if "up" in argv:
            return CmdResult(0, "stack ready")
        if "setup" in argv:
            return CmdResult(0, "setup started")
        return CmdResult(0, "ok")

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=runner)
    explained = real.explain_fault()
    assert explained.ok and explained.status == "explained"

    restarted = real.restart_stack()
    assert restarted.ok
    assert any(cmd[1:4] == ["ros", "up", "--hardware"] or ("ros" in cmd and "up" in cmd) for cmd in seen)

    current = real.calibrate_stale()
    assert current.status == "up_to_date"

    guided = real.guide_tool_swap("ultrasound_probe")
    assert guided.status == "guided"
    fitted = real.guide_tool_swap("ultrasound_probe", apply=True)
    assert fitted.ok
    assert any("cartridge" in cmd and "fit" in cmd and "eagleview-dual-convex" in cmd for cmd in seen)


def test_real_stale_maps_cartridge_next_and_starts_from_that_step(tmp_path: Path):
    seen: list[list[str]] = []

    def runner(argv: list[str], _timeout: float) -> CmdResult:
        seen.append(list(argv))
        if "cartridge" in argv and "status" in argv:
            nxt = ["tatbot ros calib cartridge: the tip across its axis"]
            return CmdResult(0, json.dumps({"tool_id": "lutin-7rl", "next": nxt}))
        if "status" in argv and "--json" in argv:
            payload = {
                "arm": "xarm",
                "units": {"session": "active"},
                "stack": {"safety": {"xarm": {"estop_ok": True, "latched": False, "landed": True}}},
                "page": {"summary": {"measured": 5}},
            }
            return CmdResult(0, json.dumps(payload))
        if "setup" in argv:
            return CmdResult(0, "setup started")
        return CmdResult(0, "ok")

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=runner)
    ran = real.calibrate_stale()
    assert ran.ok
    assert ran.ran_steps == ["cartridge"]
    assert any("setup" in cmd and "--cartridge-only" in cmd and "--from" not in cmd for cmd in seen)


# `tatbot ros cartridge status`'s next lines after the marker took the probe's place on the rig (2026-12-22).
MARKER_NEXT = [
    "tatbot ros calib run --station-only, then tatbot ros calib height (the station was touched with "
    "eagleview-dual-convex, another machine than kasimir-felt-marker)",
    "tatbot ros calib cartridge: the tip across its axis from the palette camera's sweep, then every wrist gauge "
    "pinned at it; when it refuses, the step it names",
]


def test_a_swapped_pens_next_lines_never_start_the_whole_chain():
    assert steps_from_cartridge_next(MARKER_NEXT[1:]) == ["cartridge"]
    assert steps_from_cartridge_next(MARKER_NEXT) == ["station", "height", "gauge"]   # a needle's dips need the touch
    assert steps_from_cartridge_next([]) == []


def test_a_recorded_marker_swap_leaves_only_its_short_step_out_of_date():
    mock = MockBackend(fitted_tool="eagleview-dual-linear")
    assert "keeps its last calibration" in mock.guide_tool_swap("marker").checklist[3]
    assert mock.guide_tool_swap("marker", apply=True).skipped_steps == ["cartridge"]
    ran = calibration.run(mock, calibration.plan(mock, "calibrate", "due", None))
    assert ran.ran_steps == ["tool"] and "the marker" in ran.spoken and mock.calib_due == set()


def test_a_closeup_flies_the_camera_and_names_why_it_cannot(tmp_path: Path):
    asked: list[list[str]] = []

    def backend(photo: CmdResult, picture: bytes = b"jpeg", landed: bool = True):
        def runner(argv: list[str], _timeout: float) -> CmdResult:
            if "inspect" in argv:
                asked.append(argv)
                if photo.code == 0:
                    Path(argv[argv.index("--photo") + 1]).write_bytes(picture)
                return photo
            if "status" in argv and "ros" in argv:
                return CmdResult(0, json.dumps({
                    "arm": "xarm", "units": {"session": "active"}, "page": {"summary": {"measured": 5}},
                    "stack": {"safety": {"xarm": {"estop_ok": landed, "latched": False, "landed": True}}}}))
            return CmdResult(1, "")
        return RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=runner)

    meta, raw = backend(CmdResult(0, "")).drawing_closeup()
    assert meta.ok and meta.camera == "drawing" and raw == b"jpeg" and len(asked) == 1
    meta, raw = backend(CmdResult(3, "photo: the overhead camera sees 1 of the drawing's 5 stickers")).drawing_closeup()
    assert not meta.ok and raw is None and meta.message.startswith("No picture: the overhead camera sees 1")
    meta, raw = backend(CmdResult(0, ""), landed=False).drawing_closeup()
    assert not meta.ok and "emergency stop" in meta.message and len(asked) == 2      # the arm was not asked to move


async def test_mcp_calibrate_self_service_actions_and_restart_approval():
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from tatbot_mcp.eval.runner import ephemeral_mcp_http_server

    backend = MockBackend()
    with ephemeral_mcp_http_server(backend, profile="station", approval_mode="auto") as (url, _bundle):
        async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            explained = await session.call_tool("calibrate", {"action": "explain_fault"})
            assert explained.structured_content["status"] == "explained"
            restarted = await session.call_tool("calibrate", {"action": "restart_stack"})
            assert restarted.structured_content["status"] == "restarted"
            current = await session.call_tool("calibrate", {})
            assert current.structured_content["status"] == "up_to_date"
            guided = await session.call_tool(
                "calibrate", {"action": "guide_tool_swap", "target": "ultrasound_probe"},
            )
            assert guided.structured_content["status"] == "guided"

    with ephemeral_mcp_http_server(MockBackend(), profile="station", approval_mode="deny") as (url, _bundle):
        async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            refused = await session.call_tool("calibrate", {"action": "restart_stack"})
            assert refused.structured_content["status"] == "approval_declined"


def test_real_stale_reports_error_when_cartridge_status_or_setup_fails(tmp_path: Path):
    def unreachable(_argv: list[str], _timeout: float) -> CmdResult:
        return CmdResult(5, "", "ros node unreachable")

    down = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=unreachable)
    res = down.calibrate_stale()
    assert not res.ok and res.status == "failed"
    assert "could not check" in res.spoken.lower()

    def setup_refused(argv: list[str], _timeout: float) -> CmdResult:
        if "cartridge" in argv and "status" in argv:
            return CmdResult(0, json.dumps({"tool_id": "lutin-7rl", "next": ["tatbot ros calib gauge"]}))
        if "setup" in argv:
            return CmdResult(3, "", "e-stop pressed")
        return CmdResult(0, json.dumps({
            "arm": "xarm",
            "units": {"session": "active"},
            "stack": {"safety": {"xarm": {"estop_ok": True, "latched": False, "landed": True}}},
            "page": {"summary": {"measured": 5}},
        }))

    blocked = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=setup_refused)
    failed = blocked.calibrate_stale()
    assert not failed.ok
    assert failed.ran_steps == []
    assert "started only" not in failed.spoken.lower()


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


def _rig(tmp_path: Path, safety: dict | None = None, tool: str = "eagleview-dual-convex", **answers: CmdResult):
    """A real backend whose arm reports `safety`; `answers` are the results of `fit`, `up` and the like."""
    state = {"safety": {"estop_ok": True, "latched": False, "landed": True} if safety is None else safety, "tool": tool}
    seen: list[list[str]] = []

    def runner(argv: list[str], _timeout: float) -> CmdResult:
        seen.append(argv)
        if "cartridge" in argv and "status" in argv:
            return CmdResult(0, json.dumps({"tool_id": state["tool"], "next": ["tatbot ros calib run --convex-tilts"]}))
        if "fit" in argv:
            state["tool"] = argv[-1]                       # the record is written before the arm lands
        for word, answer in answers.items():
            if word in argv:
                return answer
        if "status" in argv and "ros" in argv:
            return CmdResult(0, json.dumps({
                "arm": "xarm", "units": {"tatbot-ros.service": "active", "tatbot-light.service": state.get("light", "active")},
                "stack": {"safety": {"xarm": state["safety"]} if state["safety"] else {}},
                "page": {"summary": {"measured": 5}}}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    return RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=runner), state, seen


def test_a_released_estop_is_explained_by_the_landing_that_clears_it(tmp_path: Path):
    for reason in ("estop", "stall", "guard_probe", "over_velocity"):
        real, _, seen = _rig(tmp_path, {"estop_ok": True, "latched": True, "latch_reason": reason, "landed": False})
        said = real.explain_fault().spoken
        assert "press LAND" in said and "is pressed" not in said and "ultrasound" not in said, reason
        refused = real.restart_stack()
        assert not refused.ok and "press LAND" in refused.spoken and not any("up" in cmd for cmd in seen)
    pressed, _, _ = _rig(tmp_path, {"estop_ok": False, "latched": True, "latch_reason": "estop", "landed": False})
    assert "is pressed" in pressed.explain_fault().spoken


def test_a_released_stop_does_not_keep_a_calibration_from_starting(tmp_path: Path):
    """Its start lands the arm the stop left latched; 2026-12-28 the person had to ask for that landing first."""
    for safety, blocked in (({"estop_ok": True, "latched": True, "latch_reason": "estop", "landed": False}, []),
                            ({"estop_ok": True, "latched": True, "latch_reason": "stall", "landed": False}, ["arm is latched (stall)"]),
                            ({"estop_ok": False, "latched": True, "latch_reason": "estop", "landed": False}, ["e-stop is pressed"])):
        arm = _rig(tmp_path, safety)[0].live_state().arm
        assert arm.calibration_blockers == blocked and "arm is latched" in " ".join(arm.blockers) and not arm.ready_to_draw
    pressed = calibration_refusal(_rig(tmp_path, safety)[0].live_state())
    assert pressed.spoken.startswith("Can you release the palette's emergency stop button?") and pressed.exit_code == 3


def test_a_controller_error_is_not_answered_with_a_restart_that_is_refused(tmp_path: Path):
    real, _, _ = _rig(tmp_path, {"estop_ok": True, "latched": True, "latch_reason": "controller_error",
                                 "controller_error": True, "landed": False})
    assert "operator" in real.explain_fault().spoken and "Ask to restart" not in real.explain_fault().spoken
    refused = real.restart_stack()
    assert not refused.ok and "operator" in refused.spoken and "LAND" not in refused.spoken


def test_a_design_over_a_sticker_is_not_explained_as_lost_stickers(tmp_path: Path):
    real, _, _ = _rig(tmp_path)
    state = real.live_state()
    state.faults = ["constellation placement refused: stroke s0004 overlaps fiducial sticker 137"]
    said = explain_fault_from_state(state).spoken
    assert "cover one of the stickers" in said and "smaller design" in said and "Hold still" not in said


def test_a_restart_says_running_only_when_the_arm_answers(tmp_path: Path):
    silent, state, _ = _rig(tmp_path, {})
    res = silent.restart_stack()
    assert not res.ok and "not answering" in res.spoken
    live = silent.live_state()
    assert not live.arm.ready_to_draw and "stack_down" in live.faults      # no reading is not a healthy one
    state["safety"] = {"estop_ok": True, "latched": False, "landed": True}
    state["light"] = "inactive"                                            # the lights are not the stack
    assert silent.restart_stack().ok and silent.live_state().arm.ready_to_draw


def test_a_tool_change_cut_off_half_way_is_finished_not_called_done(tmp_path: Path):
    answers = {"fit": CmdResult(124, "", "command timed out")}
    real, _, seen = _rig(tmp_path, **answers)
    failed = real.guide_tool_swap("marker", apply=True)
    assert not failed.ok and "tell me again" in failed.spoken
    early, _, plan = real.prepare_draw("sun-1")                # the stack still has the probe's shape
    assert early is not None and plan is None and "did not finish" in early.message
    again = real.guide_tool_swap("marker", apply=True)
    assert again.ok and again.status == "swapped" and any(cmd[1:3] == ["ros", "up"] for cmd in seen)
    assert "already fitted" in real.guide_tool_swap("marker", apply=True).spoken


def test_a_tool_is_not_recorded_while_the_arm_cannot_land(tmp_path: Path):
    real, state, seen = _rig(tmp_path, {"estop_ok": False, "latched": True, "latch_reason": "estop", "landed": False})
    refused = real.guide_tool_swap("marker", apply=True)
    assert not refused.ok and "LAND" in refused.spoken and not any("fit" in cmd for cmd in seen)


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


def test_a_plain_request_runs_only_what_is_due_with_the_stack_down_and_no_sticker_in_view(tmp_path: Path):
    real, seen = _probe_rig(tmp_path, DUE, FRESH, PROBE)
    arm = real.live_state().arm
    assert len(arm.blockers) == 2 and arm.calibration_blockers == [] and not arm.ready_to_draw
    ran = _asked(real)
    assert ran.ok and ran.ran_steps == ["overhead", "tool"] and ran.skipped_steps == ["wrist"]
    assert ran.spoken.startswith("I started calibrating the overhead camera and the ultrasound probe, so stay clear of the arm.")
    assert "about 18 minutes" in ran.spoken and "Left as they are: Wrist cameras: they were measured 6 days ago." in ran.spoken
    assert _setups(seen) == [["ros", "setup", "--hardware", "real", "--estop", "udp", "--rerun", "--only", "overhead", "tool",
                              "--detach"]]


def test_nothing_due_runs_nothing_and_a_named_part_runs_however_recent(tmp_path: Path):
    current = [{**row, "state": "current"} for row in (DUE, FRESH, PROBE)]
    real, seen = _probe_rig(tmp_path, *current)
    idle = _asked(real)
    assert idle.ok and idle.status == "up_to_date" and idle.spoken.startswith("Nothing needs calibrating now.")
    assert _setups(seen) == []
    for what, parts in (("wrist_cameras", ["wrist"]), ("cameras", ["overhead", "wrist"]), ("tool", ["tool"]),
                        ("everything", ["overhead", "wrist", "tool"])):
        ran = _asked(real, what)
        assert ran.ran_steps == parts and "Why:" not in ran.spoken
        assert _setups(seen)[-1][-len(parts) - 2:] == ["--only", *parts, "--detach"]


def test_a_question_says_what_is_due_and_starts_nothing(tmp_path: Path):
    real, seen = _probe_rig(tmp_path, DUE, FRESH, PROBE)
    told = _asked(real, action="check")
    assert told.status == "explained" and told.action == "check" and _setups(seen) == []
    assert told.spoken.startswith("The overhead camera and the ultrasound probe should be calibrated, about 18 minutes. Shall I start?")
    unread, seen = _probe_rig(tmp_path)
    failed = _asked(unread)
    assert not failed.ok and failed.spoken == "I could not check which calibrations are due." and _setups(seen) == []


def test_a_start_that_is_refused_says_why_in_the_commands_own_words(tmp_path: Path):
    """The stack is down, so no live field shows the button or the covered palette: the start finds them."""
    cli = (REPO_ROOT / "scripts/lib/tatbot_cli/tatbot_ros.py").read_text().splitlines()
    said = {name: next(line for line in cli if line.startswith(f"{name} = ")).split('"')[1]
            for name in ("STOP_PRESSED", "BUTTON_PRESSED", "BUTTON_SILENT", "PALETTE_HIDDEN", "OVERHEAD_SILENT")}
    said["BOTH"] = f"{said['STOP_PRESSED']}; {said['BUTTON_PRESSED']}"
    for name, code, opening in (("STOP_PRESSED", 3, "Can you twist out the red button on the arm's control box?"),
                                ("BUTTON_PRESSED", 3, "Can you release the palette's emergency stop button?"),
                                ("BOTH", 3, "Can you release both emergency stops, on the arm's control box and the palette?"),
                                ("BUTTON_SILENT", 3, "The palette's emergency stop button does not answer: check that"),
                                ("PALETTE_HIDDEN", 3, "The overhead camera can't fully see the palette's fiducial, so check that"),
                                ("OVERHEAD_SILENT", 5, "The overhead camera is not sending pictures")):
        real, _ = _probe_rig(
            tmp_path, DUE, FRESH, PROBE, progress={"run": "older", "status": "fail", "error": "an earlier run's failure"},
            setup=CmdResult(code, "[fix] ssh x", "tatbot ros setup: this session has no name on the rig (X=<name>)\n"
                                                 f"tatbot ros setup: {said[name]}"))
        ran = _asked(real)
        assert not ran.ok and ran.task is None and ran.ran_steps == [] and ran.spoken == ran.message
        assert ran.message.startswith(opening) and "have not started" in ran.message and "ssh" not in ran.message
    busy, _ = _probe_rig(tmp_path, PROBE, setup=CmdResult(6, "", "tatbot ros setup: a draw is already running (r1): tatbot ros x"))
    assert _asked(busy).message.startswith("The arm is busy with something else")


def test_a_tool_that_cannot_be_measured_here_is_refused_by_name_and_left_out_of_everything(tmp_path: Path):
    curved = {**PROBE, "state": "blocked", "why": "a curved probe's first measurement is the operator's to run"}
    real, seen = _probe_rig(tmp_path, DUE, FRESH, curved)
    refused = _asked(real, "tool")
    assert not refused.ok and "the operator's to run" in refused.spoken and "is kept" in refused.spoken and _setups(seen) == []
    assert _asked(real, "everything").ran_steps == ["overhead", "wrist"]


def test_a_failed_calibration_says_why_and_is_not_explained_as_an_unlinked_probe(tmp_path: Path):
    real, _ = _probe_rig(tmp_path, PROBE, progress={
        "run": "r1", "status": "fail", "error": "calibrate failed (exit 1)",
        "step": "touch the palette's touch probe with the ultrasound probe",
        "last": "16:24:06 flat lens measurement refused: no contact with the touch probe"})
    task = real.live_state().active_calibrate
    assert task.status == "failed"
    assert task.error == ("could not touch the palette's touch probe with the ultrasound probe: "
                          "flat lens measurement refused: no contact with the touch probe")
    faults = MockBackend(active_calibrate=task).live_state()
    faults.faults = [task.error]
    said = explain_fault_from_state(faults).spoken
    assert said.startswith("The last calibration could not touch the palette") and "not linked" not in said


def test_a_failed_step_names_the_camera_at_fault_and_no_program_or_exit_code():
    looked = {"step": "look at the palette's touch probe with wrist camera 1", "error": "wristcam failed (exit 1)"}
    for change, words in (
            ({"last": "09:52:50 stopped: no safety state for the xarm arm: is the stack up with it?"}, "the drawing software is not running"),
            ({"last": "09:52:50 stopped: optical reference: missing palette tag at optical reference step 22"},
             "wrist camera 1 lost sight of the palette's fiducial, so check that nothing is covering it"),
            ({"last": "09:52:50 stopped: No device connected: D405 23 is not on USB"},
             "wrist camera 1 is not connected, so check its USB cable"),
            ({"error": "the overhead camera can't fully see the palette's fiducial, so check that nothing is covering it"},
             "the overhead camera can't fully see the palette's fiducial, so check that nothing is covering it"),
            ({"last": "09:52:50 the fit leaves 3 px"}, f"could not {looked['step']}: the fit leaves 3 px"),
            ({"last": None, "error": "wristcam failed (exit 1); once fixed, resume from this step: x"},
             f"could not {looked['step']}: its program ended without saying why, so the operator has to read its log"),
            ({"last": "the emergency stop was pressed"}, "the emergency stop was pressed"),
            ({"last": "09:52:50 stopped: the Touch goal ended with status 6, not succeeded: 'error: move: latched: estop'"},
             "the emergency stop was pressed"),
            ({"last": "the arm stopped itself and is latched (stall)"},
             f"could not {looked['step']}: the arm stopped itself and is latched (stall)"),
            ({"error": "the stack stopped as it started: no report"},
             f"could not {looked['step']}: the stack stopped as it started: no report")):
        assert _failed_error("setup", {**looked, **change}) == words
    assert _failed_error("draw", looked) == "wristcam failed (exit 1)"


def test_a_refused_overhead_calibration_says_what_to_check_and_never_its_fits_own_numbers():
    """2026-12-28: the kiosk gave "# fit: 47 holds at 46 distinct poses, ..." as the reason."""
    failed = {"step": "calibrate the overhead camera", "error": "register failed (exit 3)"}
    unsaid = "could not calibrate the overhead camera: its program ended without saying why, so the operator has to read its log"
    for last, words in (
            ("# fit: 47 holds at 46 distinct poses, 111 tag sightings (0 dropped)", unsaid),
            ("hold 47: tags [255, 263]", unsaid),
            ("9 holds at 8 distinct poses saw tags (need 12 poses, 3 cm or 15 deg apart)",
             "the overhead camera saw too few of the stickers on the arm's wrist, so check that nothing stands between them"),
            ("one view moves the registration 9.1 mm / 0.6 deg (at most 5.0 / 0.5)",
             "the overhead camera's views of the arm's wrist do not agree with each other, so check that the camera is held "
             "firmly and that no sticker on the wrist has come loose")):
        assert _failed_error("setup", {**failed, "last": last}) == words


async def test_the_calibrate_tool_chooses_what_is_due_and_refuses_a_pens_step_with_a_probe():
    mock = MockBackend(fitted_tool="eagleview-dual-linear", stack_up=False, disruptions=DisruptionConfig(page_lost=True),
                       calib_due={"overhead", "tool"})
    server = build_mcp_server(mock, profile="station", approval=ApprovalGate(mode="auto")).server
    pens = (await server.call_tool("calibrate", {"resume_from": "gauge"})).structured_content
    assert pens["status"] == "refused" and "for a tattoo pen" in pens["spoken"] and mock.active_calibrate is None
    told = (await server.call_tool("calibrate", {"action": "check"})).structured_content
    assert told["status"] == "explained" and mock.active_calibrate is None
    done = (await server.call_tool("calibrate", {})).structured_content
    assert done["status"] == "started" and done["ran_steps"] == ["overhead", "tool"] and mock.calib_due == set()
    again = (await server.call_tool("calibrate", {"what": "tool"})).structured_content
    assert again["status"] == "refused" and "calibration is running" in again["spoken"]


async def test_what_went_wrong_after_a_refused_start_is_the_refusal_until_a_start_succeeds():
    mock = MockBackend(fitted_tool="eagleview-dual-linear", stack_up=False, calib_due={"tool"}, palette_covered=True)
    server = build_mcp_server(mock, profile="station", approval=ApprovalGate(mode="auto")).server

    async def ask(**args) -> dict:
        return (await server.call_tool("calibrate", args)).structured_content

    assert (await ask())["status"] == "refused"
    assert "palette's fiducial" in (await ask(action="explain_fault"))["spoken"]
    mock.palette_covered = False
    assert (await ask())["status"] == "started"
    assert "fiducial" not in (await ask(action="explain_fault"))["spoken"]


async def test_the_calibrate_tool_asks_for_approval_of_the_parts_it_would_run():
    mock = MockBackend(fitted_tool="eagleview-dual-linear", calib_due={"tool"})
    server = build_mcp_server(mock, profile="station", approval=ApprovalGate(mode="deny")).server
    denied = (await server.call_tool("calibrate", {})).structured_content
    assert denied["status"] == "approval_declined" and mock.active_calibrate is None
    parts, _ = mock.calibration_parts()
    assert calibration.CalibrationPlan(parts=parts[::2]).label == (
        "calibrate the overhead camera and the ultrasound probe (the arm moves for about 18 minutes)")


def test_a_calibration_waits_for_what_stops_the_arm_and_a_pen_keeps_its_own_chain():
    pressed = MockBackend(fitted_tool="eagleview-dual-linear", disruptions=DisruptionConfig(estop_pressed=True))
    refused = _asked(pressed, "tool")
    assert not refused.ok and "palette's emergency stop button" in refused.spoken and pressed.active_calibrate is None
    pen = MockBackend(fitted_tool="lutin-7rl", calib_stale={"gauge"})
    assert _asked(pen).ran_steps == ["gauge"]                                   # what of its chain is out of date
    assert _asked(MockBackend(fitted_tool="lutin-7rl"), "everything").task.step == "register"
    assert _asked(MockBackend(fitted_tool="lutin-7rl"), "tool").ran_steps == ["tool"]
