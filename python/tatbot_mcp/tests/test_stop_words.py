"""The kiosk stops by itself on "stop" and on pain, before any model reads the words."""

from __future__ import annotations

import asyncio

import pytest
from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.eval.runner import ephemeral_mcp_http_server, serve_asgi
from tatbot_mcp.server import build_mcp_server
from tatbot_mcp.ui.session import STOP_LOST, KioskSession
from tatbot_mcp.ui.stop_words import says_it_hurts, says_stop

PROBE = {"fitted_tool": "eagleview-dual-linear", "scan_by_reads": False}


@pytest.mark.parametrize("words", [
    "Stop!", "stop the scan", "Please stop now", "no no stop", "Can you stop it?", "OK, that's enough, stop.",
    "Stop, that's the wrong side!", "I want you to stop", "cancel the scan", "I can't stand it, stop", "Halt!",
    "STOP STOP STOP", "wait, stop", "Emergency stop!", "The emergency stop is released, but stop!", "Hit the stop button",
    "The emergency stop is not released",
])
def test_a_command_to_stop(words):
    assert says_stop(words)


@pytest.mark.parametrize("words", [
    "Don't stop", "please do not stop the scan", "When does it stop?", "What happens if I say stop?",
    "I don't want you to stop", "How do I stop it?", "Draw a stop sign", "Will it stop by itself?",
    "Keep going until it stops", "no need to stop", "Scan the right side of my neck.", "Tell me when it stops",
    "The emergency stop is released, start the calibration", "I released the emergency stop button", "The e-stop is out now",
    "OK, both emergency stops are released", "I've twisted the red stop button out, go on",
])
def test_not_a_command_to_stop(words):
    assert not says_stop(words)


@pytest.mark.parametrize("words", [
    "Ow, that hurts!", "Ouch", "It hurts a little", "that's too hard", "I can't breathe", "It's hard to swallow",
    "Get it off me", "Take that off", "you're pinching me", "I feel dizzy", "aaah", "too much pressure",
])
def test_pain(words):
    assert says_it_hurts(words)


@pytest.mark.parametrize("words", [
    "It doesn't hurt", "no pain", "Will it hurt?", "Does this hurt people?", "It's not too hard", "Not painful at all",
    "I'll tell you if it hurts", "How are you?", "Now go on", "What if it hurts?", "How far along are you?",
])
def test_not_pain(words):
    assert not says_it_hurts(words)


def _session(url: str, model) -> KioskSession:
    return KioskSession(mcp_url=url, completer=model)


async def _never(_messages, _tools):
    raise AssertionError("the model was asked")


async def _say(content: str):
    return {"role": "assistant", "content": content}


@pytest.mark.parametrize("words", ["Stop!", "Ow, that hurts!"])
def test_a_running_scan_is_stopped_without_the_model_and_the_model_hears_of_it(words):
    robot, seen = MockBackend(**PROBE), []

    async def model(messages, _tools):
        seen.append(messages)
        return await _say("It stopped.")

    with ephemeral_mcp_http_server(robot, profile="station", approval_mode="auto") as (url, _):
        robot.ultrasound_scan("start", "neck:right")
        kiosk = _session(url, _never)
        out = asyncio.run(kiosk.send_message(words))
        assert robot.active_scan.status == "cancelled" and robot.landed
        assert "Stopped the scan of the right side of the neck" in out["reply"] and "off the skin" in out["reply"]
        assert out["tool_calls"][0]["arguments"] == {"action": "stop"}
        assert out["live"]["active_scan"]["status"] == "cancelled"
        kiosk.completer = model
        asyncio.run(kiosk.send_message("Is it off?"))
    assert [m["content"] for m in seen[0][1:3]] == [words, out["reply"]]


def test_a_stop_does_not_wait_for_the_answer_being_written_and_nothing_starts_after_it():
    robot = MockBackend(**PROBE)

    async def visit(url: str):
        writing, finish = asyncio.Event(), asyncio.Event()

        async def model(messages, _tools):
            if messages[-1]["role"] == "tool":
                return await _say(messages[-1]["content"])
            writing.set()
            await finish.wait()
            return {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
                "name": "ultrasound_scan", "arguments": '{"action": "start", "site_id": "neck:left"}'}}]}

        kiosk = _session(url, model)
        first = asyncio.create_task(kiosk.send_message("Scan the left side of my neck."))
        await writing.wait()
        robot.ultrasound_scan("start", "neck:right")
        stopped = await asyncio.wait_for(kiosk.send_message("Stop!"), 5)
        assert robot.active_scan.status == "cancelled" and "Stopped the scan" in stopped["reply"] and not first.done()
        finish.set()
        answer = await first
        assert robot.active_scan.status == "cancelled" and "No further starts" in answer["reply"]

    with ephemeral_mcp_http_server(robot, profile="station", approval_mode="auto") as (url, _):
        asyncio.run(visit(url))


@pytest.mark.parametrize("mode", ["elicit", "operator"])
def test_a_stop_turns_down_a_start_that_waits_for_approval(mode):
    robot = MockBackend(**PROBE)
    server = build_mcp_server(robot, profile="station", approval=ApprovalGate(mode=mode)).server

    async def visit(url: str):
        async def model(messages, _tools):
            if messages[-1]["role"] == "tool":
                return await _say("It did not start.")
            return {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
                "name": "ultrasound_scan", "arguments": '{"action": "start", "site_id": "neck:left"}'}}]}

        kiosk = _session(url, model)
        first = asyncio.create_task(kiosk.send_message("Scan the left side of my neck."))
        while not await kiosk.fetch_pending_approvals():
            await asyncio.sleep(0.01)
        assert "did not start" in (await kiosk.send_message("Stop!"))["reply"]
        await first
        assert robot.active_scan is None

    with serve_asgi(server.streamable_http_app()) as url:
        asyncio.run(asyncio.wait_for(visit(f"{url}/mcp"), 10))


def test_with_nothing_to_stop_the_model_answers():
    async def model(_messages, _tools):
        return await _say("Nothing is running.")

    robot = MockBackend(**PROBE)
    with ephemeral_mcp_http_server(robot, profile="station", approval_mode="auto") as (url, _):
        assert asyncio.run(_session(url, model).send_message("Stop!"))["reply"] == "Nothing is running."
        # Pain is part of being tattooed: the words alone do not end a drawing.
        robot.active_draw = robot.active_draw or None
        assert asyncio.run(_session(url, model).send_message("Ow, that hurts!"))["reply"] == "Nothing is running."


def test_a_stop_that_cannot_reach_the_robot_says_press_the_emergency_stop():
    assert asyncio.run(_session("http://127.0.0.1:9/mcp", _never).send_message("Stop!"))["reply"] == STOP_LOST
