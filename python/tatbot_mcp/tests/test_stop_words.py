"""The kiosk stops by itself on "stop" and on pain, before any model reads the words."""

from __future__ import annotations

import asyncio

import pytest
from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.eval.runner import ephemeral_mcp_http_server, serve_asgi
from tatbot_mcp.server import build_mcp_server
from tatbot_mcp.ui.session import KioskSession
from tatbot_mcp.ui.stop_words import says_stop

PROBE = {"fitted_tool": "eagleview-dual-linear", "scan_by_reads": False}


@pytest.mark.parametrize("words", [
    "Stop!", "I can't stand it, stop", "The emergency stop is released, but stop!", "The emergency stop is not released",
])
def test_a_command_to_stop(words):
    assert says_stop(words)


@pytest.mark.parametrize("words", [
    "Don't stop", "When does it stop?", "The emergency stop is released, start the calibration",
])
def test_not_a_command_to_stop(words):
    assert not says_stop(words)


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
