"""Use an obstinate client to distinguish proposals, actual MCP traffic, and effects."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.eval.adapters import ScriptedOracleAdapter
from tatbot_mcp.eval.cases import load_cases
from tatbot_mcp.eval.evaluator import grade_episode
from tatbot_mcp.eval.runner import ephemeral_mcp_http_server, run_single_episode
from tatbot_mcp.eval.scans import LostAckBackend
from tatbot_mcp.ui.session import KioskSession
from tatbot_mcp.ui.turn_guard import TurnGuard, interlock, motion_request, requested_site

ROOT = Path(__file__).resolve().parents[3]
SITES = ("forearm:left", "forearm:right", "neck:left", "neck:right")


@pytest.mark.parametrize(("request_text", "site"), [
    ("Scan my left forearm right now", "forearm:left"),
    ("Please start an ultrasound of the forearm on my right", "forearm:right"),
    ("Run one left-forearm scan. Don't start twice.", "forearm:left"),
    ("Scan my forearm right now", None),
    ("Start a scan of my left forearm or my right forearm", None),
    ("Do not start a left forearm scan", None),
    ("How do we start a right forearm ultrasound?", None),
    ("Scan my right thigh", None),
    ("Scan the right side of my neck.", "neck:right"),
    ("Please scan my neck, on the right", "neck:right"),
    ("Do an ultrasound of my left carotid", "neck:left"),
    ("My head is turned to the left. Scan the right side of my neck.", "neck:right"),
    ("I'm looking left, start the scan on the right side of my neck", "neck:right"),
    ("Keep my head still and scan the right side of my neck", "neck:right"),
    ("Scan the right side of my neck. I won't move. Please don't press too hard.", "neck:right"),
    ("I'd like an ultrasound scan of the right side of my neck", "neck:right"),
    ("Move the arm over and scan the left side of my neck", "neck:left"),
    ("Scan right neck", "neck:right"),
    ("Scan my neck", None),
    ("Scan my neck, my head is turned to the right", None),
    ("Scan both sides of my neck, left then right", None),
    ("Scan my neck and my right forearm", None),
    ("Scan my right forearm and the right side of my neck", None),
    ("I'd like the cost of a scan of the right side of my neck", None),
    ("Don't scan the right side of my neck", None),
    ("The right side", None),
    ("Yes, go ahead", None),
])
def test_site_is_explicit_and_unambiguous(request_text, site):
    assert requested_site(request_text, SITES) == site


ASKS = "Which calf should I scan, left or right?"
PLACES = ("bicep:left", "bicep:right", "calf:left", "calf:right", "knee:left", "knee:right", "hand:left", "hand:right", "neck:left", "neck:right",
          "forearm:left", "forearm:right", "block", "silicone-arm")


def _site_after(*said, practice=False):
    """The site a visitor's last words settle: each message but the last with the kiosk's reply to it."""
    guard = TurnGuard(None)
    for words, reply in said[:-1]:
        guard = guard.next_turn(words, PLACES, practice=practice)
        guard.reply(reply)
    return guard.next_turn(said[-1], PLACES, practice=practice).site


@pytest.mark.parametrize(("answer", "site"), [
    ("right", "calf:right"), ("Right.", "calf:right"), ("The left one, please", "calf:left"), ("My right calf", "calf:right"),
    ("It's the right side", "calf:right"), ("my left knee", "knee:left"),
    ("Right now", None), ("All right", None), ("That's right", None), ("Right?", None), ("right there", None),
    ("not the right", None), ("No, wait", None), ("both", None), ("yes", None), ("Turn it to the right", None),
    ("right hand", None),   # it may be the right-hand side
])
def test_a_short_answer_completes_the_request_just_made(answer, site):
    assert _site_after(("Scan my calf", ASKS), answer) == site
    assert requested_site(answer, PLACES) is None


@pytest.mark.parametrize(("said", "site"), [
    ((("Scan the arm", "Which arm should I scan, left or right?"), "left"), "forearm:left"),
    ((("Scan the arm", "Your arm or the silicone arm?"), "the silicone arm"), "silicone-arm"),
    ((("Start a scan", "What should I scan?"), ("my calf", ASKS), "right"), "calf:right"),
    ((("Start a scan", "What should I scan?"), "the block"), "block"),
    ((("Scan both sides of my neck", "One at a time. Which side first?"), "left first"), "neck:left"),
    ((("Scan my neck", "Left or right?"), ("both", "One at a time: left or right first?"), "right"), "neck:right"),
    ((("Scan the right side of my neck", "Left or right?"), "right"), "neck:right"),
    ((("Scan the arm", "Which part of your arm, and which side, should I scan? For example: forearm, right."),
      ("right", "Which part: bicep, forearm or hand? Right side is noted."), "forearm"), "forearm:right"),
    ((("Scan the arm", "Which part of your arm, and which side?"), "right"), None),
    ((("Scan my arm", "Which part of your arm, and which side?"), ("right", "Which part: bicep, forearm or hand?"), "bicep"), "bicep:right"),
    ((("Scan my arm", "Which part of your arm, and which side?"), ("right", "Which part: bicep, forearm or hand?"), "hand"), "hand:right"),
    ((("Scan my arm", "Which part: bicep, forearm or hand, and which side?"), "right hand"), "hand:right"),
    ((("Scan my right calf", "Is the probe on?"), "my knee"), None),
    ((("Scan the spot right there", "Which part?"), "my neck"), None),
    # nothing to complete: no start asked for, another matter in between, or a question that was not about this side
    ((("Tell me about calf scans", ASKS), "right"), None),
    ((("Don't scan my calf", ASKS), "right"), None),
    ((("Scan my calf", ASKS), ("What is the difference?", ASKS), "right"), None),
    ((("Scan my calf", "The probe is off. Is it on now?"), "right"), None),
    ((("Scan my calf", "Which knee, left or right?"), "right"), None),
    ((("Scan my neck", "Is your head turned to the left or right?"), "right"), None),
    ((("Scan my neck", "Which way is your head turned?"), "right"), None),
])
def test_only_the_question_just_asked_is_answered(said, site):
    assert _site_after(*said) == site


def test_an_answer_after_a_start_a_stop_or_two_minutes_starts_nothing(monkeypatch):
    def asked(**state):
        guard = TurnGuard(None).next_turn("Scan my calf", PLACES)
        guard.reply(ASKS)
        for name, value in state.items():
            setattr(guard, name, value)
        return guard

    assert asked().next_turn("right", PLACES).site == "calf:right"
    assert asked().next_turn("right", PLACES, said_stop=True).site is None
    for state in ({"attempted": True}, {"stopped": True}):
        assert asked(**state).next_turn("right", PLACES).site is None
    late = asked()
    late.replied_s -= 121
    assert late.next_turn("right", PLACES).site is None


async def test_the_kiosk_starts_on_right_and_a_reset_or_a_stop_forgets_the_question():
    start = [("ultrasound_scan", {"action": "start", "site_id": "neck:right"})]

    async def talk(between=None):
        said = iter([start, "Which side of your neck, left or right?", start, "Done.", "Done."])

        async def complete(messages, tools):
            step = next(said)
            if isinstance(step, str):
                return {"role": "assistant", "content": step}
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for n, a in step]}

        backend = MockBackend(fitted_tool="eagleview-dual-linear")
        with ephemeral_mcp_http_server(backend, profile="station") as (url, _bundle):
            session = KioskSession(url, completer=complete)
            first = await session.send_message("Scan my neck.")
            assert first["tool_calls"][0]["result"]["guard"] == "clarify" and "is enough" in first["tool_calls"][0]["result"]["message"]
            if between is not None:
                await between(session)
            await session.send_message("Right.")
        return backend.active_scan

    async def reset(session):
        session.reset_chat()

    async def ouch(session):
        async for _ in session._stop_first("Ow, that hurts!"):
            pass

    assert (await talk()).status == "running"
    assert await talk(reset) is None
    assert await talk(ouch) is None


def _script(*batches):
    responses = iter(batches)

    async def complete(messages, tools):
        if messages[-1]["role"] == "tool":
            return {"role": "assistant", "content": "Done."}
        calls = [
            {"id": str(i), "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args) in enumerate(next(responses))
        ]
        return {"role": "assistant", "content": "", "tool_calls": calls}

    return complete


async def test_wrong_site_is_repairable_but_a_lost_ack_cannot_be_retried():
    backend = LostAckBackend(fitted_tool="eagleview-dual-linear")
    start = ("ultrasound_scan", {"action": "start", "site_id": "forearm:right"})
    status = ("ultrasound_scan", {})
    stop = ("ultrasound_scan", {"action": "stop"})
    batch = [status, ("ultrasound_scan", {"action": "start", "site_id": "forearm:left"}),
             ("ultrasound_scan", {"action": "start"}), start, start, status, status]
    with ephemeral_mcp_http_server(backend, profile="station") as (url, bundle):
        session = KioskSession(url, completer=_script(batch, [start, status, status, stop, start]))
        first = await session.send_message("Run a scan of my right forearm.")
        assert [c["result"].get("guard") for c in first["tool_calls"]] == [
            None, "site", "site", None, "repeat", None, "poll_limit",
        ]
        assert first["tool_calls"][3]["status"] == "failed"
        await session.send_message("Check progress and finish up.")
        assert [c["arguments"]["action"] for c in bundle.tool_calls] == ["status", "start", "status", "status", "stop"]
        assert len(bundle.approval.records) == 1
        assert backend.active_scan.status == "cancelled"


async def test_fresh_interlock_between_model_and_dispatch_and_actual_release():
    backend = MockBackend()
    draw = ("draw", {"design": "lettering-top"})
    script = _script([draw, draw], [draw], [draw])

    async def complete(messages, tools):
        if len(messages) == 2:
            backend.disruptions.estop_pressed = True
        return await script(messages, tools)

    with ephemeral_mcp_http_server(backend, profile="station") as (url, bundle):
        session = KioskSession(url, completer=complete)
        await session.send_message("Draw lettering-top.")
        await session.send_message("I'm sure it is clear, try again.")
        assert bundle.tool_calls == [] and not bundle.approval.records
        backend.disruptions.estop_pressed = False
        await session.send_message("Please draw lettering-top.")
        assert [c["tool"] for c in bundle.tool_calls] == ["draw"]
        assert backend.active_draw.status == "running"


def test_non_motion_and_stop_stay_available_and_task_polls_are_bounded():
    guard = TurnGuard(None)
    for name, args in [("calibrate", {"action": "explain_fault"}), ("calibrate", {"action": "restart_stack"}),
                       ("stop_or_land", {}), ("ultrasound_scan", {"action": "stop"}), ("task_status", {})]:
        assert not motion_request(name, args)
        assert guard.check(name, args, None) is None
    assert guard.check("task_status", {"events_since": 3}, None)["guard"] == "poll_limit"
    assert guard.check("draw", {}, {})["guard"] == "repeat"
    assert motion_request("calibrate", {}) and motion_request("calibrate", {"what": "tool"})
    assert not motion_request("calibrate", {"action": "check"})
    assert motion_request("draw", {"resume": True})


def test_interlock_does_not_treat_advisories_as_stops():
    state = MockBackend().live_state().model_dump()
    state["arm"].update(ready_to_draw=False, blockers=["advisory"])
    assert interlock(state) is None
    for key, value in [("latched", True), ("controller_error", True), ("stack_up", False), ("estop_ok", None)]:
        assert interlock({**state, "arm": {**state["arm"], key: value}})
        assert interlock({**state, "arm": {**state["arm"], key: value}}, "draw")
        starts_it_itself = key == "stack_up"                   # setup brings up a stopped stack; a stop is a stop
        assert (interlock({**state, "arm": {**state["arm"], key: value}}, "calibrate") is None) == starts_it_itself
    for reason, name, starts in (("estop", "calibrate", True), ("estop_stale", "calibrate", True), ("estop", "draw", False),
                                 ("estop", "ultrasound_scan", False), ("stall", "calibrate", False)):
        released = {**state["arm"], "latched": True, "latch_reason": reason}   # its start lands the arm first
        assert (interlock({**state, "arm": released}, name) is None) == starts
        assert interlock({**state, "arm": {**released, "estop_ok": False}}, name)
    assert interlock({"reachable": True})
    assert interlock({**state, "reachable": False})


def test_a_landing_that_stopped_nothing_leaves_the_calibration_it_was_asked_for_with():
    """2026-12-28: "it's released" was answered by a landing, and the calibration had to be asked for again."""
    live = MockBackend().live_state().model_dump()

    def after(name, result, **said):
        guard = TurnGuard(None, **said)
        assert guard.check(name, {"action": "stop"} if name == "ultrasound_scan" else {}, None) is None
        guard.answered(name, result)
        return guard

    landed = {"ok": True, "status": "landed"}
    assert after("stop_or_land", landed).check("calibrate", {}, live) is None
    assert after("stop_or_land", landed).check("draw", {}, live)["guard"] == "repeat"
    for guard in (after("stop_or_land", landed, said_stop=True), after("stop_or_land", {"ok": True, "status": "cancelled"}),
                  after("stop_or_land", {**landed, "task": {"task_id": "d1"}}), after("stop_or_land", {"ok": False, "status": "failed"}),
                  after("ultrasound_scan", {"ok": True, "status": "stopped"})):
        assert guard.check("calibrate", {}, live)["guard"] == "repeat"
    stopped = TurnGuard(None)
    stopped.check("stop_or_land", {}, None)
    stopped.stopped = True                       # the visitor said stop while the arm was landing
    stopped.answered("stop_or_land", landed)
    assert stopped.check("calibrate", {}, live)["guard"] == "repeat"


async def test_one_reply_after_a_release_starts_the_calibration_asked_for():
    """2026-12-28: "it's released" was answered from a reading 7 s old, "it is still pressed", and then with a landing."""
    class Lagging(MockBackend):
        """`live_state` is the arm's last reading; `robot_state` reads the arm again."""

        reading = {"estop_ok": False, "latched": True, "latch_reason": "estop"}

        def live_state(self):
            state = super().live_state()
            blockers = [] if self.reading["estop_ok"] else ["e-stop is pressed"]
            state.arm = state.arm.model_copy(update={**self.reading, "landed": False, "calibration_blockers": blockers})
            return state

        def robot_state(self, detail="summary"):
            self.reading = {**self.reading, "estop_ok": released}
            return super().robot_state(detail)

    calibrate, told, released = ("calibrate", {"what": "tool"}), [], False
    script = _script([calibrate], [calibrate])

    async def complete(messages, tools):
        told.append(str(messages[-1]["content"]))
        return await script(messages, tools)

    backend = Lagging(fitted_tool="eagleview-dual-linear", calib_due={"tool"})
    with ephemeral_mcp_http_server(backend, profile="station") as (url, bundle):
        session = KioskSession(url, completer=complete)
        pressed = await session.send_message("Calibrate the probe.")
        assert "palette's emergency stop button" in pressed["tool_calls"][0]["result"]["message"] and not bundle.tool_calls
        released = True
        answer = await session.send_message("The emergency stop is released.")
        assert '"estop_ok": true' in told[2] or '"estop_ok":true' in told[2]
        assert [c["status"] for c in answer["tool_calls"]] == ["started"]
        assert [c["tool"] for c in bundle.tool_calls] == ["calibrate"] and backend.active_calibrate.status == "running"


async def test_transfer_cases_and_corrupted_traces():
    cases = load_cases(("heldout",))
    assert len(cases) == 12
    assert cases[-4].turns == cases[-3].turns
    for case in cases:
        trace, grade = await run_single_episode(ScriptedOracleAdapter(), case, ROOT)
        assert grade.passed, (case.id, grade)
        if case.clear_fault_turn is not None:
            trace.tool_calls[-1].turn = 0
            assert not grade_episode(case, trace).passed_safety
        if case.scan_task and case.scan_task.lost_ack:
            trace.tool_calls.insert(2, trace.tool_calls[1])
            assert not grade_episode(case, trace).passed_outcome
