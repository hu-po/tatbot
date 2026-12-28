"""The kiosk streams the model's answer: its thinking and words reach the page as they are written."""

from __future__ import annotations

import json
from typing import Any

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import StreamingResponse
from starlette.routing import Route
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.eval.runner import ephemeral_mcp_http_server, serve_asgi
from tatbot_mcp.ui.session import ANSWER_CUT_OFF, KioskSession, StreamedAnswer, root_cause

# The chunk shapes llama-server sent the station's kiosk on 2026-12-16 for a tool call.
TOOL_CALL_CHUNKS = [
    {"choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}]},
    {"choices": [{"index": 0, "delta": {"reasoning_content": "The visitor "}}]},
    {"choices": [{"index": 0, "delta": {"reasoning_content": "wants the list."}}]},
    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                                        "function": {"name": "designs", "arguments": "{"}}]}}]},
    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"action": "list"}'}}]}}]},
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    {"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 20}},
]
REPLY_CHUNKS = [
    {"choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}]},
    {"choices": [{"index": 0, "delta": {"reasoning_content": "Answer briefly."}}]},
    {"choices": [{"index": 0, "delta": {"content": "I can draw "}}]},
    {"choices": [{"index": 0, "delta": {"content": "lettering-top."}}]},
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1000, "completion_tokens": 15}},
]


def test_a_streamed_answer_is_put_back_together_as_the_whole_answer_would_be():
    answer = StreamedAnswer()
    events = [event for chunk in TOOL_CALL_CHUNKS for event in answer.feed(chunk)]
    assert events == [{"type": "thinking", "text": "The visitor "}, {"type": "thinking", "text": "wants the list."}]
    assert answer.message() == {
        "role": "assistant", "content": "", "reasoning_content": "The visitor wants the list.",
        "tool_calls": [{"type": "function", "id": "c1", "function": {"name": "designs", "arguments": '{"action": "list"}'}}],
    }
    assert answer.usage == {"prompt_tokens": 900, "completion_tokens": 20}

    reply = StreamedAnswer()
    texts = [e["text"] for chunk in REPLY_CHUNKS for e in reply.feed(chunk) if e["type"] == "text"]
    assert texts == ["I can draw ", "lettering-top."] and "tool_calls" not in reply.message()


async def test_a_kiosk_turn_streams_the_thinking_and_the_words_to_the_page():
    requests: list[dict[str, Any]] = []

    async def chat(request: Request) -> StreamingResponse:
        requests.append(await request.json())
        chunks = TOOL_CALL_CHUNKS if len(requests) == 1 else REPLY_CHUNKS

        async def sse():
            for chunk in chunks:
                yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    model_app = Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])])
    with ephemeral_mcp_http_server(MockBackend(), profile="station") as (mcp_url, _), serve_asgi(model_app) as base_url:
        session = KioskSession(mcp_url=mcp_url, model_url=f"{base_url}/v1", model="fake", stream=True)
        events = [event async for event in session.stream_message("What can you draw?")]

    kinds = [e["type"] for e in events]
    assert kinds == ["thinking", "thinking", "tool_start", "tool_done", "thinking", "text", "text", "reply"]
    assert events[-1]["reply"] == "I can draw lettering-top."
    assert all(body.get("stream") is True for body in requests)
    # The model re-reads its own tool call as the whole answer carried it.
    assert requests[1]["messages"][-2]["tool_calls"][0]["function"] == {"name": "designs", "arguments": '{"action": "list"}'}
    assert requests[1]["messages"][-1]["role"] == "tool"
    assert (session.prompt_tokens, session.completion_tokens) == (1900, 35)


def _serve_tool_then_reply(requests: list[dict[str, Any]]):
    async def chat(request: Request) -> StreamingResponse:
        requests.append(await request.json())
        chunks = TOOL_CALL_CHUNKS if len(requests) == 1 else REPLY_CHUNKS

        async def sse():
            for chunk in chunks:
                yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    return Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])])


def _slow_tools(monkeypatch, seconds: float) -> None:
    import asyncio

    from tatbot_mcp.ui import session as session_module

    monkeypatch.setattr(session_module, "TOOL_WAIT_TICK_S", 0.02)
    original = KioskSession._execute_tool_call

    async def slow(self, session, tc, tool_log):
        await asyncio.sleep(seconds)
        return await original(self, session, tc, tool_log)

    monkeypatch.setattr(KioskSession, "_execute_tool_call", slow)


async def test_a_running_tool_keeps_the_page_stream_alive(monkeypatch):
    _slow_tools(monkeypatch, 0.15)
    requests: list[dict[str, Any]] = []
    with ephemeral_mcp_http_server(MockBackend(), profile="station") as (mcp_url, _), \
            serve_asgi(_serve_tool_then_reply(requests)) as base_url:
        session = KioskSession(mcp_url=mcp_url, model_url=f"{base_url}/v1", model="fake", stream=True)
        events = [event async for event in session.stream_message("What can you draw?")]
    kinds = [e["type"] for e in events]
    waits = [e for e in events if e["type"] == "tool_wait"]
    assert waits and all(e["tool"] == "designs" for e in waits)
    assert kinds.index("tool_start") < kinds.index("tool_wait") < kinds.index("tool_done")
    assert kinds[-1] == "reply"


async def test_a_turn_cut_off_mid_tool_leaves_the_call_answered(monkeypatch):
    import asyncio

    _slow_tools(monkeypatch, 5.0)
    requests: list[dict[str, Any]] = []
    waiting = asyncio.Event()
    with ephemeral_mcp_http_server(MockBackend(), profile="station") as (mcp_url, _), \
            serve_asgi(_serve_tool_then_reply(requests)) as base_url:
        session = KioskSession(mcp_url=mcp_url, model_url=f"{base_url}/v1", model="fake", stream=True)

        async def page() -> None:
            async for event in session.stream_message("What can you draw?"):
                if event["type"] == "tool_wait":
                    waiting.set()

        turn = asyncio.ensure_future(page())
        await asyncio.wait_for(waiting.wait(), 5)
        turn.cancel()                           # the screen's connection dropped: the kiosk cancels the turn
        await asyncio.gather(turn, return_exceptions=True)
    call, result = session.messages[-2], session.messages[-1]
    assert call["role"] == "assistant" and call["tool_calls"][0]["id"] == "c1"
    assert result["role"] == "tool" and result["tool_call_id"] == "c1"
    assert json.loads(result["content"])["status"] == "interrupted"
    assert not session._chat_lock.locked()      # the next visitor's turn is not kept waiting


def test_the_pages_errors_reach_the_kiosks_log(capsys):
    from pathlib import Path as _Path

    from starlette.testclient import TestClient
    from tatbot_mcp.ui.app import create_ui_app

    app = create_ui_app(KioskSession(mcp_url="http://127.0.0.1:1/mcp", model="mock"),
                        repo_root=_Path(__file__).resolve().parents[3], backend_kind="mock")
    with TestClient(app) as client:
        detail = "TypeError: Error in input stream\nafter 26.0 s; the last event was tool_start (make_design)"
        assert client.post("/api/page-error", json={"what": "chat stream", "detail": detail}).json() == {"ok": True}
    logged = capsys.readouterr().err
    assert "kiosk page error: chat stream: TypeError: Error in input stream after 26.0 s" in logged


async def test_the_model_is_told_it_cannot_see_a_snapshot():
    import base64

    from mcp.types import CallToolResult, ImageContent, TextContent

    class OneSnapshot:
        async def call_tool(self, name, args):
            return CallToolResult(content=[TextContent(type="text", text="{}"),
                                           ImageContent(type="image", data=base64.b64encode(b"jpeg").decode(),
                                                        mimeType="image/jpeg")],
                                  structuredContent={"ok": True, "message": "Captured wrist_1 frame"})

    session = KioskSession(mcp_url="http://127.0.0.1:1/mcp", model="fake", vision_enabled=False)
    tc = {"id": "c1", "function": {"name": "camera_snapshot", "arguments": '{"camera": "wrist_1"}'}}
    entry = await session._execute_tool_call(OneSnapshot(), tc, [])
    told = json.loads(session.messages[-1]["content"])
    assert entry["snapshot_url"] and "you cannot see it" in told["picture"]


def test_ui_handlers_starts_limb_watch_fresh_on_launch(monkeypatch, tmp_path):
    import threading
    from pathlib import Path as _Path

    from tatbot_mcp.ui import app as app_mod

    called = threading.Event()
    seen: list[list[str]] = []

    def _fake_run(argv: list[str], _timeout: float) -> None:
        seen.append(argv)
        called.set()

    monkeypatch.setattr(app_mod, "_run_logged", _fake_run)
    handlers = app_mod._UIHandlers(
        session=KioskSession(mcp_url="http://127.0.0.1:9/mcp", model="mock"),
        repo_root=_Path(__file__).resolve().parents[3],
        station_dir=tmp_path,
        backend_kind="real",
        limb_watch=True,
    )
    try:
        assert called.wait(1.0), "limb watch was not started on launch"
        assert "--fresh" in seen[0]
        assert handlers._watch_site == getattr(handlers.scene, "site_id", None)
    finally:
        handlers.shutdown()


async def test_reset_chat_during_inflight_tool_does_not_leak_orphaned_tool_message():
    import asyncio
    import threading

    from tatbot_mcp.backends.mock import MockBackend
    from tatbot_mcp.eval.runner import ephemeral_mcp_http_server

    entered = threading.Event()
    release = threading.Event()

    class SlowDesignsBackend(MockBackend):
        def designs(self, *args, **kwargs):
            entered.set()
            release.wait(2.0)
            return super().designs(*args, **kwargs)

    seen_roles: list[list[str]] = []

    async def _completer(messages, _tools):
        seen_roles.append([m["role"] for m in messages])
        if len(seen_roles) == 1:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "designs", "arguments": "{}"}}],
            }
        return {"role": "assistant", "content": "Done."}

    with ephemeral_mcp_http_server(SlowDesignsBackend(), profile="station", approval_mode="auto") as (url, _b):
        session = KioskSession(mcp_url=url, model="fake", completer=_completer)
        task = asyncio.create_task(session.send_message("what can you draw?"))
        assert await asyncio.to_thread(entered.wait, 2.0)
        session.reset_chat()
        release.set()
        await task
    assert len(seen_roles) == 1
    assert [m["role"] for m in session.messages] == ["system"]


async def test_vision_multi_tool_turn_keeps_all_tool_messages_contiguous():
    from tatbot_mcp.backends.mock import MockBackend
    from tatbot_mcp.eval.runner import ephemeral_mcp_http_server

    seen_roles: list[list[str]] = []

    async def _completer(messages, _tools):
        seen_roles.append([m["role"] for m in messages])
        if len(seen_roles) == 1:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "camera_snapshot", "arguments": '{"camera": "overhead"}'},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "robot_state", "arguments": '{"detail": "summary"}'},
                    },
                ],
            }
        return {"role": "assistant", "content": "Checked both."}

    with ephemeral_mcp_http_server(MockBackend(), profile="station", approval_mode="auto") as (url, _b):
        session = KioskSession(mcp_url=url, model="fake", vision_enabled=True, completer=_completer)
        res = await session.send_message("look overhead and check state")
    assert res["reply"] == "Checked both."
    assert seen_roles[1] == ["system", "user", "assistant", "tool", "tool", "user"]



def _calls(arguments: str, finish: str) -> list[dict[str, Any]]:
    good = {"index": 0, "id": "c0", "type": "function", "function": {"name": "designs", "arguments": '{"action": "list"}'}}
    cut = {"index": 1, "id": "c1", "type": "function", "function": {"name": "draw", "arguments": arguments}}
    return [{"choices": [{"index": 0, "delta": {"tool_calls": [good, cut]}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]


@pytest.mark.parametrize("broken", [
    pytest.param(_calls('{}', 'length'), id="valid-json-cut-off"),
    pytest.param(_calls('{}', 'content_filter'), id="filtered"),
    pytest.param(_calls('{}', 'stop')[:-1], id="done-without-finish"),
    pytest.param(_calls('', 'tool_calls'), id="missing-arguments"),
    pytest.param([REPLY_CHUNKS[2]], id="unfinished-words"),
    pytest.param(_calls('{"design": "lett', "length"), id="tool-call-cut-off"),
    pytest.param(_calls('"lettering-top"', "tool_calls"), id="arguments-not-an-object"),
    pytest.param([REPLY_CHUNKS[1], {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}], id="only-thinking"),
    pytest.param([REPLY_CHUNKS[2], {"error": {"code": 500, "message": "context is full"}}], id="error-in-the-stream"),
    pytest.param([REPLY_CHUNKS[2], None], id="connection-dropped"),
])
async def test_an_answer_that_breaks_off_is_said_in_words_and_leaves_the_next_turn_clean(broken):
    requests: list[dict[str, Any]] = []

    async def chat(request: Request) -> StreamingResponse:
        requests.append(await request.json())
        chunks = broken if len(requests) == 1 else REPLY_CHUNKS

        async def sse():
            for chunk in chunks:
                if chunk is None:
                    raise ConnectionResetError("the model server died")
                yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    model_app = Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])])
    events: list[dict[str, Any]] = []
    with ephemeral_mcp_http_server(MockBackend(), profile="station") as (mcp_url, _), serve_asgi(model_app) as base_url:
        session = KioskSession(mcp_url=mcp_url, model_url=f"{base_url}/v1", model="fake", stream=True)
        with pytest.raises(Exception) as failure:
            async for event in session.stream_message("Draw the lettering"):
                events.append(event)
        assert str(root_cause(failure.value)).startswith(ANSWER_CUT_OFF)
        assert not {"tool_start", "reply"} & {e["type"] for e in events}   # no tool ran from half an answer
        assert [m["role"] for m in session.messages] == ["system", "user"]
        again = [event async for event in session.stream_message("Try again")]
    assert again[-1]["reply"] == "I can draw lettering-top."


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


@pytest.mark.parametrize("broken", [
    [{"choices": [{"delta": {"content": "a"}, "finish_reason": "stop"}]}, REPLY_CHUNKS[2]],
    [{"choices": [{"index": 1, "delta": {"content": "b"}, "finish_reason": "stop"}]}],
    [{"choices": [{"delta": {"content": "no call"}, "finish_reason": "tool_calls"}]}],
])
def test_stream_requires_a_single_complete_choice(broken):
    answer = StreamedAnswer()
    with pytest.raises(RuntimeError, match=ANSWER_CUT_OFF):
        for chunk in broken:
            answer.feed(chunk)
        answer.message()


async def test_stream_eval_measures_text_and_completion_separately():
    from pathlib import Path

    from tatbot_mcp.eval.adapters import adapter_from_spec
    from tatbot_mcp.eval.runner import run_benchmark

    requests = []
    with serve_asgi(_serve_tool_then_reply(requests)) as url:
        adapter = adapter_from_spec(f"kiosk-sim-fast-stream:{url}/v1::fake")
        result = await run_benchmark([adapter], repo_root=Path.cwd(), suites=("station",),
                                     case_ids={"station-list-designs"})
    arm = result.arms[0]
    trace = arm.episodes[0]["trace"]
    assert trace["first_text_s"] == [arm.median_first_text_s]
    assert 0 < arm.median_first_text_s <= arm.median_turn_s
    assert all(r["stream"] and "chat_template_kwargs" not in r for r in requests)
    assert trace["replies"] == ["I can draw lettering-top."]
