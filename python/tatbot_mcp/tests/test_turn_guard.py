"""Use an obstinate client to distinguish proposals, actual MCP traffic, and effects."""

from __future__ import annotations

import json
import math
from pathlib import Path

from tatbot_mcp.backend import held_words
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.eval.runner import ephemeral_mcp_http_server
from tatbot_mcp.eval.scans import LostAckBackend
from tatbot_mcp.ui.live_scene import LiveSceneBridge
from tatbot_mcp.ui.session import KioskSession
from tatbot_mcp.ui.turn_guard import TurnGuard, interlock

REPO_ROOT = Path(__file__).resolve().parents[3]
ASKS = "Which calf should I scan, left or right?"
PLACES = ("bicep:left", "bicep:right", "calf:left", "calf:right", "knee:left", "knee:right", "hand:left", "hand:right", "neck:left", "neck:right",
          "forearm:left", "forearm:right", "block", "silicone-arm")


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


async def test_a_drawing_does_not_start_where_nobody_asked_for_it_when_the_spot_is_refused():
    """2026-12-31: "put it closer to my wrist" and the drawing came in one go. The spot was refused, and it drew."""
    backend = MockBackend()
    draw = ("draw", {"design": "lettering-top"})
    batches = _script([("choose_place", {"place": "nowhere"}), draw], [draw])
    with ephemeral_mcp_http_server(backend, profile="station") as (url, bundle):
        session = KioskSession(url, completer=batches)
        first = await session.send_message("Draw lettering-top closer to my wrist.")
        assert [c["result"].get("guard") for c in first["tool_calls"]] == [None, "spot"]
        assert not backend.active_draw
        await session.send_message("Yes, put it there then.")
        assert [c["tool"] for c in bundle.tool_calls][-1] == "draw" and backend.active_draw.status == "running"


def test_a_scan_asked_for_in_other_words_is_offered_and_starts_on_a_plain_yes():
    """2026-12-31: "can you look at my arm with ultrasound?" and then "the left forearm please" were both sent back with
    "say the whole request in one sentence"."""
    live = {"reachable": True, "arm": {"estop_ok": True, "control_box_stop": False, "latched": False, "controller_error": False,
                                       "stack_up": True}}

    def answered(answer: str, reply: str = "Shall I scan your left forearm now?", **state) -> str | None:
        guard = TurnGuard(None).next_turn("I heard you do ultrasound? Can you look at my arm?", PLACES)
        denied = guard.check("ultrasound_scan", {"action": "start", "site_id": "forearm:left"}, live)
        assert "Shall I scan the left forearm now?" in denied["message"]
        guard.reply(reply)
        for name, value in state.items():
            setattr(guard, name, value)
        return guard.next_turn(answer, PLACES).site

    for yes in ("yes", "Yes please!", "ok, go ahead", "sure, do it", "the left forearm please", "yes, my left forearm"):
        assert answered(yes) == "forearm:left", yes
    for no in ("no", "not now", "yes but wait", "does it hurt?", "the right forearm", "draw a cat instead", "yes, and draw a cat", "hm"):
        assert answered(no) is None, no
    assert answered("yes", reply="Would you like to see a picture?") is None
    assert answered("yes", stopped=True) is None and answered("yes", replied_s=-math.inf) is None


def test_the_software_is_restarted_on_a_yes_only():
    """Asked nothing, "Draw option 2" was taken for a yes, and the arm's software went off (2026-12-31)."""
    restart = ("calibrate", {"action": "restart_stack"}, None)
    for said in ("Draw option 2: tiny star", "Scan the block", "Why is it not moving?"):
        assert TurnGuard(None).next_turn(said, PLACES).check(*restart)["guard"] == "restart", said
    for said in ("yes please", "it's out", "I twisted the red button out", "Restart the software", "ok go ahead", "try again"):
        assert TurnGuard(None).next_turn(said, PLACES).check(*restart) is None, said
    assert TurnGuard(None).next_turn("yes", PLACES, said_stop=True).check(*restart) is not None


def test_the_part_named_to_the_kiosks_own_question_starts_the_scan():
    """2026-12-31, on the station's model: "which arm should I scan?", "the left forearm", and then "please confirm"."""
    def named(answer: str, asked: str = "Can you look inside my arm with the ultrasound?",
              reply: str = "Which arm should I scan, and where on it?\n\nThe probe is on.") -> str | None:
        guard = TurnGuard(None).next_turn(asked, PLACES)
        guard.reply(reply)
        return guard.next_turn(answer, PLACES).site

    assert named("the left forearm") == "forearm:left" and named("my right forearm please") == "forearm:right"
    for reply in ("Which part of your arm would you like scanned, and which side?", "Your left or right forearm?"):
        assert named("the left forearm", reply=reply) == "forearm:left", reply
    for no in ("the forearm", "the left forearm looks funny", "does the left forearm hurt?", "not now", "draw on my left forearm"):
        assert named(no) is None, no
    assert named("the left forearm", asked="Draw a cat on me") is None
    assert named("the left forearm", asked="Don't scan me") is None
    assert named("the left forearm", reply="Where shall I draw it?") is None


def test_a_scan_that_ran_starts_again_when_asked_and_a_friends_is_asked_for():
    """2026-12-31, on the station's model: each of these was met with "shall I scan the left forearm now?" """
    def ran(answer: str, *between: str, stopped: bool = False, **state) -> str | None:
        guard = TurnGuard(None).next_turn("Scan my left forearm", PLACES)
        guard.attempted = True
        guard.answered("ultrasound_scan", {"action": "start", "status": "started"})
        guard.reply("The scan has started. Hold still.")
        if stopped:
            guard.forget()   # the kiosk stopped it itself, without a turn
            guard.stopped = True
        for words in between:
            guard = guard.next_turn(words, PLACES)
            guard.reply("The emergency stop was pressed. Tell me to go on when it is out.")
        for name, value in state.items():
            setattr(guard, name, value)
        return guard.next_turn(answer, PLACES).site

    for again in ("ok, start it again please", "scan it again", "can you restart the scan?", "continue"):
        assert ran(again, stopped=True) == "forearm:left", again
    assert ran("I let the button out, go on with the scan", "what happened??") == "forearm:left"
    for no in ("yes", "ready", "thanks, done", "don't go on", "go on with the right forearm", "draw it again", "why did it start again?"):
        assert ran(no, stopped=True) is None, no
    assert ran("start it again", "now draw a cat on me") is None and ran("start it again", replied_s=-math.inf) is None

    guard = TurnGuard(None).next_turn("thanks! my friend wants an ultrasound of their right forearm now", PLACES)
    assert guard.site == "forearm:right"
    guard.reply("Please swap the marker for the ultrasound probe, and tell me when it is on.")
    guard.replied_s -= 300   # a swap takes minutes
    assert guard.next_turn("the probe is on", PLACES).site == "forearm:right"
    assert TurnGuard(None).next_turn("I'd like to have my left forearm scanned", PLACES).site == "forearm:left"
    assert TurnGuard(None).next_turn("my friend doesn't want a scan of their right forearm", PLACES).site is None


async def test_the_screen_goes_to_the_part_asked_for_though_its_scan_is_refused():
    """The screen said "Left forearm" while the chat told what the scan of the right one needs (2026-12-31)."""
    shown: list[str] = []
    start = ("ultrasound_scan", {"action": "start", "site_id": "forearm:right"})
    with ephemeral_mcp_http_server(MockBackend(fitted_tool="kasimir-felt-marker"), profile="station") as (url, _bundle):
        session = KioskSession(url, completer=_script([start], [("task_status", {})]))
        session.on_scan = shown.append
        refused = await session.send_message("My friend wants an ultrasound of their right forearm")
        assert refused["tool_calls"][0]["ok"] is False and shown == ["forearm:right"]
        await session.send_message("What does the left forearm need?")
    assert shown == ["forearm:right"]


def test_a_moved_overhead_camera_is_calibrated_and_never_told_to_go_on():
    """Three runs waited for it at their start and were cancelled, and Continue there, with the skin read far too low, puts
    the pen into it (2026-12-31). The arm's own words for that wait."""
    arm = {"estop_ok": True, "latched": False, "controller_error": False, "stack_up": True, "overhead_moved": True}
    live = {"reachable": True, "arm": arm}
    assert all("calibrate" in str(interlock(live, name)) for name in ("draw", "ultrasound_scan"))
    assert interlock(live, "calibrate") is None and interlock({**live, "arm": {**arm, "overhead_moved": False}}, "draw") is None

    scene = LiveSceneBridge(repo_root=REPO_ROOT)

    def offers_continue(why: str) -> bool:
        scene.sync_live({"arm": arm, "active_draw": {"status": "held", "design": "rose", "held_reason": held_words(why)}})
        return scene.step()["controls"]["can_continue"]

    assert offers_continue("the page: no sticker of the page is seen")
    assert not offers_continue("the page: the overhead camera has moved since it was calibrated (6 px off, limit 4): measure where it "
                               "stands again (tatbot ros register), or continue with it as it stands")


def test_the_model_is_not_told_that_an_unread_emergency_stop_is_ok():
    """"The emergency stop is OK", said with the arm's software off (2026-12-31)."""
    def told(**arm) -> str:
        return KioskSession("http://unused")._visitor_message("is it ok?", {"arm": {"estop_ok": True, **arm}})["content"]

    assert "not read" in told(stack_up=False) and '"estop_ok": true' not in told(stack_up=False)
    assert '"estop_ok": true' in told(stack_up=True) and '"estop_ok": false' in told(stack_up=False, estop_ok=False)
