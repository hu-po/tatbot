"""Headless integration tests for the station UI and native MCP Elicitation."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.server import build_mcp_server
from tatbot_mcp.ui.app import create_ui_app
from tatbot_mcp.ui.session import KioskSession

REPO_ROOT = Path(__file__).resolve().parents[3]


@contextmanager
def _mcp_server(backend: MockBackend, *, approval_mode: str = "elicit"):
    bundle = build_mcp_server(backend, profile="station", approval=ApprovalGate(mode=approval_mode))  # type: ignore[arg-type]
    app = bundle.server.streamable_http_app(stateless_http=False, json_response=False)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    deadline = time.time() + 10.0
    while not srv.started and time.time() < deadline:
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}/mcp", bundle
    finally:
        srv.should_exit = True
        th.join(timeout=5.0)


def _scripted_draw_completer():
    """Minimal mock LLM that calls draw(lettering-top, in_air=True) then reports the tool result."""

    async def complete(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
        last = messages[-1]
        if last["role"] == "tool":
            payload = json.loads(last["content"])
            return {"role": "assistant", "content": payload.get("message", "Done.")}
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-draw-1",
                    "type": "function",
                    "function": {
                        "name": "draw",
                        "arguments": json.dumps({"design": "lettering-top", "in_air": True}),
                    },
                }
            ],
        }

    return complete


async def test_ui_native_mcp_elicitation_deny_then_allow(tmp_path: Path):
    backend = MockBackend()
    (tmp_path / "designs" / "sample-1").mkdir(parents=True)
    (tmp_path / "designs" / "sample-1" / "source.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    with _mcp_server(backend, approval_mode="elicit") as (mcp_url, bundle):
        session = KioskSession(mcp_url=mcp_url, model="mock-llm", completer=_scripted_draw_completer())
        ui_app = create_ui_app(session, station_dir=tmp_path)
        assert (tmp_path / "kiosk-visitor.json").is_file()   # a started kiosk's empty chat leaves the last visitor's run
        transport = httpx.ASGITransport(app=ui_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://kiosk.local") as client:
            home = await client.get("/")
            assert home.status_code == 200 and "Tatbot Operator" in home.text
            # A relaunched kiosk browser asks again instead of reopening the build it stored.
            assert home.headers["cache-control"] == "no-cache"

            # Preview serves valid file and blocks traversal.
            ok_img = await client.get("/api/preview/sample-1")
            assert ok_img.status_code == 200
            bad_img = await client.get("/api/preview/..%2Fetc")
            assert bad_img.status_code == 404

            # 1) Turn triggers MCP Elicitation; operator taps DENY -> zero motion!
            chat_task = asyncio.create_task(client.post("/api/chat", json={"message": "Rehearse lettering-top"}))
            approval = await _wait_for_approval(client)
            assert "lettering-top" in approval["message"]
            dec = await client.post(f"/api/approvals/{approval['id']}", json={"approve": False})
            assert dec.status_code == 200 and dec.json()["ok"] is True
            resp_deny = await chat_task
            assert resp_deny.status_code == 200
            assert backend.active_draw is None
            assert resp_deny.json()["tool_calls"][0]["status"] == "approval_declined"

            # 2) Next turn triggers MCP Elicitation; operator taps ALLOW -> draw starts!
            chat_task_2 = asyncio.create_task(client.post("/api/chat", json={"message": "Rehearse lettering-top"}))
            approval_2 = await _wait_for_approval(client)
            dec_2 = await client.post(f"/api/approvals/{approval_2['id']}", json={"approve": True, "note": "ok"})
            assert dec_2.status_code == 200 and dec_2.json()["ok"] is True
            resp_allow = await chat_task_2
            assert resp_allow.status_code == 200
            assert backend.active_draw is not None and backend.active_draw.status == "running"
            assert len(bundle.approval.records) == 2
            assert [r.approved for r in bundle.approval.records] == [False, True]

            # Async robot notice flows cleanly via /api/state event cursor without promptAsync hacks.
            backend.advance_draw(status="completed", ops_done=120)
            st = await client.get("/api/state")
            assert st.status_code == 200
            assert any(e["kind"] == "task_finished" for e in st.json()["events"])
            assert st.json()["voice"] is False  # no speech-to-text: the page shows no talk button

            # The conversation can be read back on the station, without its system prompt.
            history = (await client.get("/api/history")).json()["messages"]
            assert history and not any(m["role"] == "system" for m in history)
            assert any(m["role"] == "user" and "Rehearse lettering-top" in str(m["content"]) for m in history)
            assert any(m["role"] == "tool" for m in history)

            async def visit() -> dict[str, Any]:
                sse = (await client.get("/api/scene/stream?max_frames=1")).text
                return next(json.loads(row[6:]) for row in sse.splitlines() if row.startswith("data: ") and '"fiducials"' in row)["visit"]

            # Reset clears chat cleanly, and the 3D view is told of it.
            before = await visit()
            assert before["open"] is True
            rst = await client.post("/api/reset")
            assert rst.status_code == 200 and rst.json()["ok"] is True
            assert (await client.get("/api/history")).json()["messages"] == []
            assert await visit() == {"id": before["id"] + 1, "open": False}


async def _wait_for_approval(client: httpx.AsyncClient) -> dict[str, Any]:
    for _ in range(100):
        resp = await client.get("/api/approvals")
        pending = resp.json().get("pending") or []
        if pending:
            return pending[0]
        await asyncio.sleep(0.03)
    raise AssertionError("Timed out waiting for MCP approval prompt")


async def test_a_stop_that_was_not_confirmed_says_so_and_names_the_estop(monkeypatch):
    session = KioskSession(mcp_url="http://127.0.0.1:9/mcp", model="mock")
    ui_app = create_ui_app(session, repo_root=REPO_ROOT, backend_kind="mock")
    transport = httpx.ASGITransport(app=ui_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://kiosk.local") as client:
        for failure, words in ((TimeoutError(), "not confirmed"), (ConnectionError("refused"), "refused")):
            async def _stop_now(land=False, failure=failure):
                raise failure
            monkeypatch.setattr(session, "stop_now", _stop_now)
            answer = await client.post("/api/stop")
            assert answer.status_code >= 500 and answer.json()["ok"] is False
            assert words in answer.json()["error"] and "e-stop" in answer.json()["error"]
