"""The kiosk streams the model's answer: a timeout after an action has started never repeats it."""

from __future__ import annotations

import json

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import StreamingResponse
from starlette.routing import Route
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.eval.runner import ephemeral_mcp_http_server, serve_asgi
from tatbot_mcp.ui.session import KioskSession, root_cause


async def test_stream_timeout_after_dispatch_preserves_result_without_repeating_action():
    import asyncio

    requests = []
    start = {"index": 0, "id": "s1", "type": "function",
             "function": {"name": "ultrasound_scan", "arguments": '{"action":"start","site_id":"forearm:right"}'}}

    async def chat(request: Request) -> StreamingResponse:
        requests.append(await request.json())
        number = len(requests)

        async def sse():
            if number == 1:
                chunks = [{"choices": [{"delta": {"tool_calls": [start]}, "finish_reason": "tool_calls"}]}]
            elif number == 2:
                yield 'data: {"choices":[{"delta":{"content":"Checking"}}]}\n\n'
                await asyncio.sleep(1)
                return
            else:
                chunks = [{"choices": [{"delta": {"content": "Scan started."}, "finish_reason": "stop"}]}]
            for chunk in chunks:
                yield f"data: {json.dumps(chunk)}\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    backend = MockBackend(fitted_tool="eagleview-dual-linear")
    app = Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])])
    with ephemeral_mcp_http_server(backend, profile="station") as (url, bundle), serve_asgi(app) as base:
        session = KioskSession(mcp_url=url, model_url=f"{base}/v1", model="fake", stream=True, timeout_s=0.4)
        with pytest.raises(Exception) as failure:
            await session.send_message("Start one right forearm scan")
        assert "did not answer" in str(root_cause(failure.value))
        assert session.messages[-1]["role"] == "tool"
        assert json.loads(session.messages[-1]["content"])["status"] == "started"
        assert (await session.send_message("What happened?"))["reply"] == "Scan started."
    assert [entry["tool"] for entry in bundle.tool_calls] == ["ultrasound_scan"]
    assert "Checking" not in json.dumps(requests[-1]["messages"])
