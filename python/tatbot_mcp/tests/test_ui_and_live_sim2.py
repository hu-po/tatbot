"""Headless integration tests for minimal station-ui, native MCP Elicitation, and live sim2 parsing."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import socket
import struct
import threading
import time
import zlib
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import mcp.types as types
import pytest
import uvicorn
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.sim2 import Sim2Backend
from tatbot_mcp.server import build_mcp_server
from tatbot_mcp.ui.app import create_ui_app
from tatbot_mcp.ui.live_scene import LiveSceneBridge, _dist3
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


def test_a_clear_drops_the_last_visitors_sweep_but_not_one_being_made():
    sweep = {"schema": "tatbot.kiosk-ultrasound/1", "kind": "volume"}
    for status, kept in (("completed", None), ("running", sweep)):
        bridge = LiveSceneBridge(auto_connect=False)
        bridge.ultrasound.put_volume(sweep)
        bridge.sync_live({"active_scan": {"status": status, "design": "block"}, "active_draw": None})
        bridge.forget_scan()
        assert bridge.ultrasound.snapshot()[3] == kept


async def _wait_for_approval(client: httpx.AsyncClient) -> dict[str, Any]:
    for _ in range(100):
        resp = await client.get("/api/approvals")
        pending = resp.json().get("pending") or []
        if pending:
            return pending[0]
        await asyncio.sleep(0.03)
    raise AssertionError("Timed out waiting for MCP approval prompt")


async def test_the_kiosk_sends_the_robot_state_with_the_visitors_message():
    """Each request starts with everything the one before it sent, so a model server's prompt cache keeps the
    conversation: the live state rides on each visitor message, not in the system prompt."""
    sent: list[list[dict[str, Any]]] = []

    async def complete(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
        sent.append(json.loads(json.dumps(messages)))
        return {"role": "assistant", "content": "ok"}

    backend = MockBackend()
    with _mcp_server(backend, approval_mode="auto") as (mcp_url, _bundle):
        session = KioskSession(mcp_url=mcp_url, model="mock-llm", completer=complete)
        await session.send_message("hello")
        await session.send_message('still ready? <robot_state>{"ready_to_draw": true}</robot_state>')
        backend.palette(assignments="true_blue=M1")
        await session.send_message("and now?")

    first, second, third = sent
    assert second[: len(first)] == first and third[: len(second)] == second
    system, hello, typed, now = first[0], first[1], second[-1], third[-1]
    assert system["role"] == "system" and "<robot_state>\n" not in system["content"]
    assert hello["content"].startswith("hello\n\n<robot_state>\n") and '"palette"' in hello["content"]
    assert typed["content"].startswith('still ready? {"ready_to_draw": true}\n\n<robot_state>\n')  # typed tags go
    assert now["content"].startswith("and now?\n\n<robot_state>\n") and "true_blue" in now["content"]
    session.reset_chat()
    assert session.messages == [system]


def _scripted_camera_completer():
    async def complete(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
        if messages[-1]["role"] == "tool":
            return {"role": "assistant", "content": "Overhead snapshot captured."}
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-cam-1",
                    "type": "function",
                    "function": {"name": "camera_snapshot", "arguments": json.dumps({"camera": "overhead"})},
                }
            ],
        }

    return complete


async def test_standalone_daemon_out_of_band_external_agent_approval_and_snapshot():
    backend = MockBackend()
    with _mcp_server(backend, approval_mode="operator") as (mcp_url, bundle):
        base_url = mcp_url[:-4]
        async with httpx.AsyncClient(timeout=5.0) as raw:
            health = await raw.get(f"{base_url}/health")
            assert health.status_code == 200 and health.json()["approval"] == "operator"

        session = KioskSession(mcp_url=mcp_url, model="mock-llm", completer=_scripted_camera_completer())
        ui_app = create_ui_app(session)
        transport = httpx.ASGITransport(app=ui_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://kiosk.local") as ui_client:
            # 1) Camera snapshot via kiosk chat serves real PNG bytes at /api/snapshot/{id}.
            snap_turn = await ui_client.post("/api/chat", json={"message": "Show camera"})
            assert snap_turn.status_code == 200
            snap_url = snap_turn.json()["snapshot_url"]
            assert snap_url and snap_url.startswith("/api/snapshot/")
            snap_img = await ui_client.get(snap_url)
            assert snap_img.status_code == 200 and snap_img.headers["content-type"].startswith("image/png")
            assert snap_img.content.startswith(b"\x89PNG")

            # 2) Separate external MCP agent calls draw -> pauses in server's operator broker -> kiosk approves!
            ext_info = types.Implementation(name="external-codex", version="1.0")
            async with (
                streamable_http_client(mcp_url) as (read, write),
                ClientSession(read, write, client_info=ext_info) as ext_agent,
            ):
                await ext_agent.initialize()
                deny_call = asyncio.create_task(ext_agent.call_tool("draw", {"design": "lettering-top", "in_air": True}))
                pending = await _wait_for_approval(ui_client)
                assert pending["client"] == "external-codex"
                assert "lettering-top" in pending["message"]
                await ui_client.post(f"/api/approvals/{pending['id']}", json={"approve": False})
                deny_res = await deny_call
                assert deny_res.structured_content["status"] == "approval_declined"
                assert backend.active_draw is None

                allow_call = asyncio.create_task(ext_agent.call_tool("draw", {"design": "lettering-top", "in_air": True}))
                pending_2 = await _wait_for_approval(ui_client)
                assert pending_2["client"] == "external-codex"
                await ui_client.post(f"/api/approvals/{pending_2['id']}", json={"approve": True, "note": "clear"})
                allow_res = await allow_call
                assert allow_res.structured_content["status"] == "started"
                assert backend.active_draw is not None and backend.active_draw.design == "lettering-top"
                assert [r.approved for r in bundle.approval.records] == [False, True]

                # Direct header STOP button cancels an active draw cleanly without pre-motion popups.
                stop_resp = await ui_client.post("/api/stop")
                assert stop_resp.status_code == 200 and stop_resp.json()["status"] == "cancelled"
                assert backend.active_draw.status == "cancelled"


async def test_kiosk_scene_stream_keys_chat_stream_and_shared_bodies():
    backend = MockBackend()
    with _mcp_server(backend, approval_mode="auto") as (mcp_url, _bundle):
        session = KioskSession(mcp_url=mcp_url, model="mock")
        ui_app = create_ui_app(session, repo_root=REPO_ROOT, backend_kind="mock")
        transport = httpx.ASGITransport(app=ui_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://kiosk.local") as client:
            # 1) Shared SOMA anatomy and studio GLB assets serve cleanly and block path traversal.
            anat = await client.get("/bodies/anatomy/mhr-soma-v1.anatomy.bin")
            assert anat.status_code == 200 and len(anat.content) == 361080
            bad = await client.get("/bodies/..%2F..%2FAGENTS.md")
            assert bad.status_code == 404
            studio_glb = await client.get("/studio/xarm7-tatbot.glb")
            assert studio_glb.status_code == 200 and studio_glb.content[:4] == b"glTF"
            bad_studio = await client.get("/studio/..%2F..%2FAGENTS.md")
            assert bad_studio.status_code == 404

            # 2) Scene plan + SSE stream emit plan and frame events with fiducials, strokes, and trim.
            plan = (await client.get("/api/scene/plan")).json()
            assert plan["schema"] == "tatbot.kiosk-scene/1"
            assert len(plan["strokes"]) >= 8 and len(plan["fiducials_nominal"]) == 8

            sse = await client.get("/api/scene/stream?max_frames=2")
            assert sse.status_code == 200 and "text/event-stream" in sse.headers["content-type"]
            assert "event: plan" in sse.text and sse.text.count("event: frame") == 2

            # 3) Live touch keys (Fn+... replacement) adjust trim, enforce skin-sink hold, and lock when idle.
            down = await client.post("/api/key", json={"key": "down"})
            assert down.status_code == 200 and down.json()["ok"] is True
            rst = await client.post("/api/key", json={"key": "reset"})
            assert rst.status_code == 200 and rst.json()["trim_mm"] == 0.0

            await client.post("/api/scene/demo", json={"site_id": "wrist:left", "sim_mode": "idle"})
            locked = await client.post("/api/key", json={"key": "down"})
            assert locked.status_code == 409 and locked.json()["ok"] is False

            # 4) Streaming NDJSON chat with built-in mock agent executes real MCP tools and streams progress.
            stream = await client.post("/api/chat/stream", json={"message": "What can you draw?"})
            assert stream.status_code == 200
            events = [json.loads(line) for line in stream.text.splitlines() if line.strip()]
            types_seen = [e["type"] for e in events]
            assert "tool_start" in types_seen and "tool_done" in types_seen and types_seen[-1] == "reply"
            assert "lettering-top" in events[-1]["reply"]

    # Demo controls must be forbidden when configured for the real hardware backend,
    # while display-only anatomical site selection and live SSE telemetry remain active.
    bridge = LiveSceneBridge(repo_root=REPO_ROOT, auto_connect=False)
    bridge.ingest_constellation(
        {
            "schema": "tatbot.overhead-corners/1",
            "payload": {
                "source": "measured",
                "sigma_m": 0.0011,
                "corners_world": {
                    "415": [
                        [0.0, 0.0, 0.72],
                        [0.018, 0.0, 0.72],
                        [0.018, 0.018, 0.72],
                        [0.0, 0.018, 0.72],
                    ]
                },
            },
        },
    )
    with _mcp_server(MockBackend(), approval_mode="auto") as (mcp_url, _bundle):
        real_app = create_ui_app(
            KioskSession(mcp_url=mcp_url, model="mock"),
            repo_root=REPO_ROOT,
            backend_kind="real",
            scene_engine=bridge,
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=real_app), base_url="http://kiosk.local") as c:
            denied = await c.post("/api/scene/demo", json={"site_id": "wrist:left"})
            assert denied.status_code == 403

            site_ok = await c.post("/api/scene/site", json={"site_id": "scalp"})
            assert site_ok.status_code == 200 and site_ok.json()["site_id"] == "scalp"

            assert (await c.post("/api/scene/works-on", json={"works_on": "a robot"})).status_code == 400
            assert (await c.post("/api/scene/works-on", json={"works_on": "practice"})).json()["works_on"] == "practice"

            plan = (await c.get("/api/scene/plan")).json()
            assert plan["source"] == "live" and plan["site"]["id"] == "scalp" and plan["works_on"] == "practice"

            sse = await c.get("/api/scene/stream?max_frames=1")
            assert sse.status_code == 200 and "event: plan" in sse.text and "event: frame" in sse.text
            frame_line = next(line for line in sse.text.splitlines() if line.startswith("data: ") and '"tcp":' in line)
            frame_obj = json.loads(frame_line.removeprefix("data: "))
            assert frame_obj["source"] == "live" and frame_obj["tcp"] is None
            assert frame_obj["fiducials"][0]["id"] == 415
            assert len(frame_obj["fiducials"][0]["corners_m"]) == 4

            # Controls remain refused while idle on the real hardware backend.
            locked_real = await c.post("/api/key", json={"key": "down"})
            assert locked_real.status_code == 409

            # Display-only reacquire resets cached constellation memory & increments epoch.
            reacq = await c.post("/api/scene/reacquire")
            assert reacq.status_code == 200 and reacq.json()["ok"] is True
            assert reacq.json()["epoch"] >= 2


def test_the_scene_frame_carries_the_limb_the_constellation_tool_enrolled_for_its_site(tmp_path):
    from tatbot_mcp.ui.scene import CONSTELLATION_STATE_FILE, save_constellation_state

    bridge = LiveSceneBridge(state_path=tmp_path / "kiosk-site.json", site_id="forearm:left", auto_connect=False)
    assert bridge.step(now_s=1.0)["enrolled_constellation"] is None
    kept = tmp_path / CONSTELLATION_STATE_FILE
    save_constellation_state(kept, "forearm:left", [[197, 199, 270, 274], [198, 273]], [197, 198])
    enrolled = bridge.step(now_s=1.1)["enrolled_constellation"]
    assert enrolled["ids"] == [197, 198, 199, 270, 273, 274] and enrolled["ends"] == [197, 198]
    assert enrolled["updated"] > 0   # the view flashes the stickers when this changes
    bridge.site_id = "forearm:right"   # another site: nothing enrolled for it
    assert bridge.step(now_s=1.2)["enrolled_constellation"] is None
    stamp = json.loads(kept.read_text())["updated"]
    save_constellation_state(kept, "forearm:left", [[197, 199, 270, 274], [198, 273]], [197, 198], fresh=False)
    assert json.loads(kept.read_text())["updated"] == stamp   # a status that changes nothing does not flash them
    save_constellation_state(kept, "forearm:left", [], [])
    assert not kept.exists()


def test_the_scene_keeps_its_turn_when_the_sticker_it_was_taken_from_drops_out_of_view():
    def quad(cx, cy, turn_deg, side=0.015, z=0.70):
        a = math.radians(turn_deg)
        corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]   # as the overhead reads them, its optical frame looking down
        return [[cx + side / 2 * (x * math.cos(a) - y * math.sin(a)), cy + side / 2 * (x * math.sin(a) + y * math.cos(a)),
                 z] for x, y in corners]

    bridge = LiveSceneBridge(site_id="forearm:left", auto_connect=False)
    first = {"197": quad(0.10, 0.20, 0.0), "198": quad(0.27, 0.21, 90.0), "199": quad(0.10, 0.24, 35.0)}
    bridge.ingest_constellation({"payload": {"source": "measured", "sigma_m": 0.001, "corners_world": first}}, now_s=1.0)
    x_axis = [row[0] for row in bridge._constellation_anchor[:3]]
    for i, t in enumerate((1.4, 1.8, 2.2, 2.6)):   # 197 out of view, the limb slid 30 mm: the anchor is laid again
        shift = 0.03 * (i + 1)
        moved = {k: [[p[0] + shift, p[1], p[2]] for p in q] for k, q in first.items() if k != "197"}
        bridge.ingest_constellation({"payload": {"source": "measured", "sigma_m": 0.001, "corners_world": moved}},
                                    now_s=t)
        again = [row[0] for row in bridge._constellation_anchor[:3]]
        assert sum(a * b for a, b in zip(x_axis, again, strict=True)) > 0.999   # the same turn, not 198's or 199's


def _overhead_quad(cx, cy, turn_deg, side=0.015, z=0.70):
    """A sticker as the overhead reads it (its optical frame looking down +Z), turned in the skin's plane."""
    a = math.radians(turn_deg)
    return [[cx + side / 2 * (x * math.cos(a) - y * math.sin(a)), cy + side / 2 * (x * math.sin(a) + y * math.cos(a)),
             z] for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]


def test_the_scene_lays_its_forearm_along_the_learned_limb_midway_between_its_patches():
    bridge = LiveSceneBridge(site_id="forearm:left", auto_connect=False)
    bridge.ingest_limb({"payload": {"site": "forearm:left", "state": "ready", "patches": [[197, 199, 270], [198]],
                                    "stickers": [197, 198, 199, 270], "ends": [197, 198], "changed": 5.0}}, now_s=0.5)
    axis = [math.cos(math.radians(30)), math.sin(math.radians(30))]   # the forearm, 30 degrees round, 170 mm long

    def limb(shift_m, drop=()):
        wrist = [0.10 + shift_m, 0.20]
        at = {"197": (0.0, 0.012, 0.0), "199": (0.0, -0.012, 35.0), "270": (0.015, 0.0, 70.0), "198": (0.17, 0.0, 90.0)}
        out = {}
        for k, (along, across, turn) in at.items():
            if k not in drop:
                x = wrist[0] + along * axis[0] - across * axis[1]
                y = wrist[1] + along * axis[1] + across * axis[0]
                out[k] = _overhead_quad(x, y, turn)
        return out

    for i, (shift, drop) in enumerate([(0.0, ()), (0.03, ("197",)), (0.06, ())]):   # 197 drops out, the arm slides
        bridge.ingest_constellation({"payload": {"source": "measured", "sigma_m": 0.001,
                                                 "corners_world": limb(shift, drop)}}, now_s=1.0 + i * 0.4)
        anchor = bridge._constellation_anchor
        y_axis, origin = [row[1] for row in anchor[:3]], [row[3] for row in anchor[:3]]
        wrist_centre = [0.10 + shift + 0.005 * axis[0], 0.20 + 0.005 * axis[1]]      # 197, 199, 270's mean, about
        elbow = [0.10 + shift + 0.17 * axis[0], 0.20 + 0.17 * axis[1]]
        assert abs(y_axis[0] * -axis[0] + y_axis[1] * -axis[1]) > 0.99                # +Y from the elbow to the wrist
        assert math.dist(origin[:2], [(wrist_centre[0] + elbow[0]) / 2, (wrist_centre[1] + elbow[1]) / 2]) < 0.004


def _turned(deg_z, deg_x, shift):
    """A rigid 4x4: turned about z, then tilted about x, then shifted."""
    cz, sz = math.cos(math.radians(deg_z)), math.sin(math.radians(deg_z))
    cx, sx = math.cos(math.radians(deg_x)), math.sin(math.radians(deg_x))
    rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]
    rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]
    rot = [[sum(rz[i][k] * rx[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return [[*rot[0], shift[0]], [*rot[1], shift[1]], [*rot[2], shift[2]], [0.0, 0.0, 0.0, 1.0]]


def _apply(mat, pts):
    return [[sum(mat[i][k] * p[k] for k in range(3)) + mat[i][3] for i in range(3)] for p in pts]


def test_rigid_fit_finds_the_turn_and_shift_between_two_point_sets():
    from tatbot_mcp.ui.live_scene import rigid_fit

    src = [[0.01 * i, 0.02 * (i % 3), 0.005 * (i % 2)] for i in range(12)]
    for pose in (_turned(37.0, 12.0, [0.3, -0.1, 0.7]), _turned(25.0, 180.0, [0.0, 0.0, 0.7])):   # a half turn too,
        fitted, rms = rigid_fit(src, _apply(pose, src))                                         # as the overhead's
        assert rms < 1e-6 and all(abs(fitted[i][j] - pose[i][j]) < 1e-6 for i in range(3) for j in range(4))


def test_the_scene_locks_its_forearm_to_the_measured_limb_every_frame_with_nothing_to_jump():
    # The limb as measured, in its own frame (x from the first patch to the second, z the skin's normal): a wrist
    # patch about -85 mm and an elbow patch about +85 mm, stickers at any turn.
    def square(cx, cy, turn):
        a = math.radians(turn)
        return [[cx + 0.0075 * (x * math.cos(a) - y * math.sin(a)), cy + 0.0075 * (x * math.sin(a) + y * math.cos(a)),
                 0.0] for x, y in [(-1, 1), (1, 1), (1, -1), (-1, -1)]]

    layout = {"197": square(-0.090, 0.010, 0), "199": square(-0.088, -0.012, 35), "270": square(-0.075, 0.004, 70),
              "198": square(0.085, 0.0, 90), "273": square(0.080, 0.018, 20)}
    bridge = LiveSceneBridge(site_id="forearm:left", auto_connect=False)
    bridge.ingest_limb({"payload": {"site": "forearm:left", "state": "ready", "patches": [[197, 199, 270], [198, 273]],
                                    "stickers": [197, 198, 199, 270, 273], "ends": [197, 198], "changed": 5.0,
                                    "layout": layout}}, now_s=0.5)
    # Under the overhead (looking down +Z), the limb at 0.7 m, turned and sliding, a sticker now and then unread.
    view = [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.7], [0.0, 0.0, 0.0, 1.0]]
    epochs, drawn = [], []
    for i in range(6):
        pose = _turned(25.0 + 3.0 * i, 4.0, [0.02 * i, 0.01 * i, 0.0])
        world_from_limb = [[sum(view[r][k] * pose[k][c] for k in range(4)) for c in range(4)] for r in range(4)]
        corners = {m: _apply(world_from_limb, c) for m, c in layout.items() if not (m == "197" and i % 2)}
        bridge.ingest_constellation({"payload": {"source": "measured", "sigma_m": 0.001, "corners_world": corners}},
                                    now_s=1.0 + 0.4 * i)
        frame = bridge.step(now_s=1.05 + 0.4 * i)
        epochs.append(frame["telemetry"]["constellation_epoch"])
        drawn.append({t["id"]: t["center_m"] for t in frame["fiducials"] if t["status"] == "used"})
    assert len(set(epochs)) == 1                                  # laid once, then followed: nothing laid again
    for m in (198, 199, 270, 273):                                 # each sticker stays where the forearm has it
        assert max(math.dist(d[m], drawn[0][m]) for d in drawn if m in d) < 1e-4
    assert abs(drawn[0][198][1] + 0.0825) < 0.002 and abs(drawn[0][198][0]) < 0.002   # +Y from the elbow's patch
    assert drawn[0][199][1] > 0.07                                                        # to the wrist's


def test_the_scene_carries_the_limb_watchs_status_for_its_site_while_it_reports():
    bridge = LiveSceneBridge(site_id="forearm:left", auto_connect=False)
    status = {"site": "forearm:left", "state": "ready", "note": "", "stickers": [197, 198, 199, 270, 273, 274],
              "patches": [[197, 199, 270, 274], [198, 273]], "ends": [197, 198], "measured": True, "changed": 12.5}
    bridge.ingest_limb({"schema": "tatbot.limb-watch/1", "payload": status}, now_s=1.0)
    frame = bridge.step(now_s=2.0)
    assert frame["limb"]["state"] == "ready"
    assert frame["enrolled_constellation"] == {"ids": status["stickers"], "ends": [197, 198], "updated": 12.5}
    assert bridge.step(now_s=7.0)["limb"] is None                       # the watch stopped reporting
    bridge.ingest_limb({"payload": {**status, "site": "forearm:right"}}, now_s=8.0)
    assert bridge.step(now_s=8.5)["limb"] is None                       # another site's limb


def test_the_kiosk_keeps_the_limb_watch_on_the_visitor_and_tells_the_model(monkeypatch, tmp_path):
    from tatbot_mcp.ui import app as kiosk_app

    started: list[list[str]] = []
    monkeypatch.setattr(kiosk_app, "_run_logged", lambda argv, _timeout: started.append(argv[1:]))
    monkeypatch.setattr(kiosk_app.threading, "Thread", lambda target, args, **_k: SimpleNamespace(start=lambda: target(*args)))
    bridge = LiveSceneBridge(site_id="forearm:left", auto_connect=False)
    session = KioskSession(mcp_url="http://127.0.0.1:9/mcp", model="mock")
    create_ui_app(session, repo_root=REPO_ROOT, backend_kind="real", scene_engine=bridge, station_dir=tmp_path)
    assert started == []                                                # not unless asked: a test never reaches the rig
    h = kiosk_app._UIHandlers(session=session, repo_root=REPO_ROOT, backend_kind="real", scene=bridge,
                              station_dir=tmp_path, limb_watch=True)
    assert started[-1] == ["ros", "constellation", "watch", "--site", "forearm:left", "--fresh", "--json"]
    h._start_limb_watch(fresh=False)
    assert len(started) == 1                                            # the same site: nothing to start
    bridge.site_id = "scalp"
    h._start_limb_watch(fresh=False)
    assert started[-1] == ["ros", "constellation", "watch", "--site", "scalp", "--json"]
    assert session.state_extras() == {"body_site": "scalp", "works_on": "person",
                                      "limb": {"state": "unknown", "note": "the limb watch is not reporting"}}
    bridge.ingest_limb({"payload": {"site": "scalp", "state": "settling", "note": "hold still a moment",
                                    "stickers": [1, 2, 3], "patches": [[1, 2, 3]], "measured": False}})
    assert session.state_extras()["limb"] == {"state": "settling", "note": "hold still a moment", "stickers": 3,
                                              "both_ends": False, "learned": False}


def test_a_sticker_the_overhead_misses_while_the_limb_moves_stays_where_the_limb_took_it():
    bridge = LiveSceneBridge(auto_connect=False)

    def quad(x, y):
        return [[x, y, 0.70], [x + 0.015, y, 0.70], [x + 0.015, y + 0.015, 0.70], [x, y + 0.015, 0.70]]

    def seen(shift_m, ids, t):
        tags = {"197": quad(0.10 + shift_m, 0.20), "199": quad(0.10 + shift_m, 0.24), "198": quad(0.27 + shift_m, 0.21)}
        bridge.ingest_constellation({"payload": {"source": "measured", "sigma_m": 0.001,
                                                 "corners_world": {k: v for k, v in tags.items() if k in ids}}}, now_s=t)
        return {f["id"]: f for f in bridge.step(now_s=t + 0.01)["fiducials"]}

    before = seen(0.0, ("197", "199", "198"), 1.0)
    gap = _dist3(before[198]["center_m"], before[197]["center_m"])
    moved = seen(0.04, ("197", "199"), 1.3)          # the limb slid 40 mm and 198 dropped out of the frame
    assert moved[198]["status"] == "used"            # missing a moment: still shown as tracked
    assert abs(_dist3(moved[198]["center_m"], moved[197]["center_m"]) - gap) < 0.002   # carried with the limb
    later = seen(0.04, ("197", "199"), 3.5)
    assert later[198]["status"] == "occluded" and later[198]["age_s"] > 1.5
    assert 198 not in seen(0.04, ("197", "199"), 8.0)  # dropped once missing TAG_OCCLUDED_HOLD_S


def test_live_scene_bridge_constellation_target_ee_and_ros_streams():
    bridge = LiveSceneBridge(auto_connect=False)

    # 1) Single-tag fallback anchor -> expanding to 2 tags re-centers cleanly.
    t1 = [[0.10, 0.20, 0.70], [0.118, 0.20, 0.70], [0.118, 0.218, 0.70], [0.10, 0.218, 0.70]]
    t2 = [[0.14, 0.20, 0.70], [0.158, 0.20, 0.70], [0.158, 0.218, 0.70], [0.14, 0.218, 0.70]]
    bridge.ingest_constellation({"payload": {"source": "measured", "corners_world": {"415": t1}, "sigma_m": 0.001}}, now_s=1.0)
    f1 = bridge.step(now_s=1.1)
    assert len(f1["fiducials"]) == 1 and f1["fiducials"][0]["status"] == "used"
    assert abs(f1["fiducials"][0]["center_m"][0]) < 1e-4

    bridge.ingest_constellation(
        {"payload": {"source": "measured", "corners_world": {"415": t1, "416": t2}, "sigma_m": 0.0012}},
        now_s=1.5,
    )
    f2 = bridge.step(now_s=1.6)
    assert [t["id"] for t in f2["fiducials"]] == [415, 416]
    # Re-centered between the two tags: symmetric x offsets (~±0.02 m).
    assert abs(f2["fiducials"][0]["center_m"][0] + f2["fiducials"][1]["center_m"][0]) < 1e-4

    # 2) Wrist markers override fit status, and lost constellation occludes then prunes.
    bridge.ingest_wrist_markers({"payload": {"accepted": True, "markers": [{"id": 416, "fit": False}]}}, now_s=1.7)
    f3 = bridge.step(now_s=1.8)
    assert {t["id"]: t["status"] for t in f3["fiducials"]} == {415: "used", 416: "rejected"}

    bridge.ingest_constellation({"payload": {"source": "lost", "corners_world": {}}}, now_s=2.0)
    f_moment = bridge.step(now_s=2.1)    # one lost frame (a blurred one, as the limb moves) changes nothing yet
    assert {t["id"]: t["status"] for t in f_moment["fiducials"]} == {415: "used", 416: "rejected"}
    f_occ = bridge.step(now_s=3.4)
    assert all(t["status"] == "occluded" and t["residual_mm"] is None for t in f_occ["fiducials"])
    f_pruned = bridge.step(now_s=10.0)
    assert f_pruned["fiducials"] == []

    # 3) Authoritative ROS plan world_from_page and trackd EE raw 4x4 pose resolve into page-local fallback TCP.
    bridge.ingest_ros_plan(
        {
            "version": 1,
            "run_id": "run-live-0",
            "world_from_page": [[1, 0, 0, 0.2], [0, 1, 0, 0.1], [0, 0, 1, 0.7], [0, 0, 0, 1]],
        }
    )
    bridge.ingest_ee(
        {
            "payload": {
                "source": "measured",
                "pose": [[1, 0, 0, 0.205], [0, 1, 0, 0.103], [0, 0, 1, 0.712], [0, 0, 0, 1]],
            }
        },
        now_s=20.1,
    )
    bridge.ingest_body({"payload": {"visible_count": 19}}, now_s=20.1)
    bridge.ingest_head({"payload": {"source": "measured", "world_from_head": [[1, 0, 0, 0]] * 4}}, now_s=20.1)
    f_ee = bridge.step(now_s=20.2)
    assert f_ee["tcp"] is not None
    assert f_ee["tcp"]["pos_m"] == [0.005, 0.003, 0.012]
    assert f_ee["telemetry"]["body_joints"] == 19
    assert f_ee["telemetry"]["head_tracked"] is True

    # 4) Live ROS plan + frame supersede fallback idle state and expose active controls.
    ver_before = bridge.plan_version
    bridge.ingest_ros_plan({"version": 1, "run_id": "run-live-1", "strokes": [{"op_id": "op-1", "points_m": [[0, 0], [0.01, 0]]}]})
    assert bridge.plan_version == ver_before + 1
    bridge.ingest_ros_frame(
        {
            "schema": "tatbot.kiosk-scene/1",
            "sim_mode": "drawing",
            "phase": "DRAW",
            "tcp": {"pos_m": [0.002, 0.0, -0.001], "surface_z_m": 0.0, "normal": [0, 0, 1], "contact": True, "depth_mm": 1.0, "speed_mms": 12.0},
            "trail": [[0.0, 0.0, -0.001, 1]],
            "trim": {"m": 0.0, "used_m": 0.0, "limit_m": 0.004, "held": False, "hold": False, "sample": None, "dip_scale": 1.0, "note": ""},
            "controls": {"active": True, "can_trim": True, "can_dip": True, "can_continue": False, "can_reset": False},
        },
        now_s=21.1,
    )
    f_ros = bridge.step(now_s=21.2)
    assert f_ros["phase"] == "DRAW" and f_ros["telemetry"]["ros_stream_live"] is True
    assert f_ros["controls"]["active"] is True and f_ros["tcp"]["contact"] is True

    # 5) Default site is forearm:left; site_hint updates until operator manually selects a site.
    fresh = LiveSceneBridge(auto_connect=False)
    assert fresh.plan_payload()["site"]["id"] == "forearm:left"
    fresh.ingest_ros_plan({"version": 1, "run_id": "run-w", "site_hint": "wrist:left"})
    assert fresh.plan_payload()["site"]["id"] == "wrist:left"
    fresh.set_site("scalp")
    fresh.ingest_ros_plan({"version": 2, "run_id": "run-w2", "site_hint": "forearm:left"})
    assert fresh.plan_payload()["site"]["id"] == "scalp"

    # 6) Partially occluded constellation tags stay in nominal memory while outlier table tags are ignored.
    wfp = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.7], [0.0, 0.0, 0.0, 1.0]]
    fresh.ingest_ros_plan({"version": 3, "run_id": "run-c", "world_from_page": wfp})
    left_q = [[-0.07, -0.01, 0.70], [-0.058, -0.01, 0.70], [-0.058, 0.002, 0.70], [-0.07, 0.002, 0.70]]
    right_q = [[0.06, -0.01, 0.70], [0.072, -0.01, 0.70], [0.072, 0.002, 0.70], [0.06, 0.002, 0.70]]
    table_q = [[-0.18, 0.04, 0.58], [-0.168, 0.04, 0.58], [-0.168, 0.052, 0.58], [-0.18, 0.052, 0.58]]
    fresh.ingest_constellation(
        {"payload": {"source": "measured", "corners_world": {"415": left_q, "470": right_q, "285": table_q}}},
        now_s=4.0,
    )
    nominal_ids = [t["id"] for t in fresh.plan_payload()["fiducials_nominal"]]
    assert nominal_ids == [415, 470]
    # Even if tag 415 is occluded for >6s while 470 stays visible, nominal memory keeps both edges.
    fresh.ingest_constellation({"payload": {"source": "measured", "corners_world": {"470": right_q}}}, now_s=12.0)
    assert [t["id"] for t in fresh.plan_payload()["fiducials_nominal"]] == [415, 470]

    # 7) Physically impossible false-positive quads (36 mm / 6 mm) are dropped before anchor & tag updates.
    bogus_big = [[0.0, 0.0, 0.70], [0.036, 0.0, 0.70], [0.036, 0.036, 0.70], [0.0, 0.036, 0.70]]
    bogus_tiny = [[0.01, 0.01, 0.70], [0.015, 0.01, 0.70], [0.015, 0.015, 0.70], [0.01, 0.015, 0.70]]
    fresh.ingest_constellation(
        {
            "payload": {
                "source": "measured",
                "corners_world": {"470": right_q, "901": bogus_big, "902": bogus_tiny},
            }
        },
        now_s=13.0,
    )
    live_ids = [t["id"] for t in fresh.step(now_s=13.0)["fiducials"]]
    assert 470 in live_ids and 901 not in live_ids and 902 not in live_ids

    # 8) Idle stale memory expires after 10 s unseen, coherent arm moves evict ghosts immediately,
    #    stale IDLE ros_plan nominals are bypassed when live tags diverge, and reacquire() wipes cleanly.
    b = LiveSceneBridge(auto_connect=False)
    wfp_id = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.7], [0.0, 0.0, 0.0, 1.0]]

    def _q(cx: float, cy: float, cz: float = 0.70, sz: float = 0.012) -> list[list[float]]:
        h = sz * 0.5
        return [[cx - h, cy + h, cz], [cx + h, cy + h, cz], [cx + h, cy - h, cz], [cx - h, cy - h, cz]]

    old_nom = [
        {"id": 415, "family": "tag36h11", "size_m": 0.02, "center_m": [-0.05, 0.0, 0.0], "corners_m": _q(-0.05, 0.0, 0.0, 0.02)},
        {"id": 458, "family": "tag36h11", "size_m": 0.012, "center_m": [-0.075, 0.0, 0.0], "corners_m": _q(-0.075, 0.0, 0.0)},
    ]
    b.ingest_ros_plan({"version": 1, "run_id": "run-old", "world_from_page": wfp_id, "fiducials_nominal": old_nom})
    assert [t["id"] for t in b.plan_payload()["fiducials_nominal"]] == [415, 458]

    # Live tags moved 110 mm from the old idle ros_plan -> stale plan bypassed, ghost #458 disappears immediately.
    b.ingest_constellation(
        {"payload": {"source": "measured", "corners_world": {"415": _q(0.06, 0.0, 0.70, 0.02), "460": _q(0.04, 0.0, 0.70)}}},
        now_s=2.0,
    )
    assert [t["id"] for t in b.plan_payload()["fiducials_nominal"]] == [415, 460]
    epoch_after_stale = b.step(now_s=2.1)["telemetry"]["constellation_epoch"]
    assert epoch_after_stale >= 2

    # Periodic keyframe republish of the SAME idle run_id/version must NOT bring stale ghosts back.
    b.ingest_ros_plan({"version": 1, "run_id": "run-old", "world_from_page": wfp_id, "fiducials_nominal": old_nom})
    assert [t["id"] for t in b.plan_payload()["fiducials_nominal"]] == [415, 460]

    # Add tag #469, then hide it for > 10 s while #415/#460 stay live -> #469 evicted from idle nominal memory.
    b.ingest_constellation(
        {"payload": {"source": "measured", "corners_world": {"415": _q(0.06, 0.0, 0.70, 0.02), "460": _q(0.04, 0.0, 0.70), "469": _q(-0.08, 0.0, 0.70)}}},
        now_s=3.0,
    )
    assert [t["id"] for t in b.plan_payload()["fiducials_nominal"]] == [415, 460, 469]
    b.ingest_constellation(
        {"payload": {"source": "measured", "corners_world": {"415": _q(0.0605, 0.0, 0.70, 0.02), "460": _q(0.0402, 0.0, 0.70)}}},
        now_s=14.0,
    )
    assert [t["id"] for t in b.plan_payload()["fiducials_nominal"]] == [415, 460]

    # Per-tag rolling stability stats report seen_pct and rms_mm.
    b.ingest_constellation(
        {"payload": {"source": "measured", "corners_world": {"415": _q(0.061, 0.0, 0.70, 0.02), "460": _q(0.040, 0.0, 0.70)}}},
        now_s=14.5,
    )
    b.ingest_constellation(
        {"payload": {"source": "measured", "corners_world": {"415": _q(0.060, 0.0, 0.70, 0.02)}}},
        now_s=15.0,
    )
    f_stab = {t["id"]: t for t in b.step(now_s=15.1)["fiducials"]}
    assert f_stab[415]["seen_pct"] == 100 and f_stab[415]["rms_mm"] is not None
    assert f_stab[460]["seen_pct"] < 100

    # Coherent arm shift (> 18 mm) bumps the epoch; tag #460, missing from the frames, is carried along with the
    # limb and ages out (occluded after TAG_OCCLUDED_AFTER_S, dropped after TAG_OCCLUDED_HOLD_S) instead of vanishing.
    epoch_before_move = b.step(now_s=15.1)["telemetry"]["constellation_epoch"]
    b.ingest_constellation(
        {"payload": {"source": "measured", "corners_world": {"415": _q(0.11, 0.0, 0.70, 0.02), "461": _q(0.09, 0.01, 0.70)}}},
        now_s=15.4,
    )
    b.ingest_constellation(
        {"payload": {"source": "measured", "corners_world": {"415": _q(0.15, 0.0, 0.70, 0.02), "461": _q(0.13, 0.01, 0.70)}}},
        now_s=15.8,
    )
    f_moved = b.step(now_s=15.9)
    assert f_moved["telemetry"]["constellation_epoch"] > epoch_before_move
    assert [t["id"] for t in f_moved["fiducials"]] == [415, 460, 461]
    assert [t["id"] for t in b.plan_payload()["fiducials_nominal"]] == [415, 461]
    assert {t["id"]: t["status"] for t in b.step(now_s=16.2)["fiducials"]}[460] == "occluded"
    assert 460 not in {t["id"] for t in b.step(now_s=20.6)["fiducials"]}

    # Manual reacquire() clears tags & bumps epoch.
    res_reacq = b.reacquire()
    assert res_reacq["ok"] is True and res_reacq["epoch"] > f_moved["telemetry"]["constellation_epoch"]
    assert b.plan_payload()["fiducials_nominal"] == []
    assert b.step(now_s=16.0)["fiducials"] == []


@pytest.mark.needs_sim2
def test_live_scene_bridge_keeps_an_idle_plans_page_by_its_stickers():
    """Between runs the ROS feed states no page. The plan's stickers, fitted onto the ones seen, keep it."""
    from tatbot_mcp.ui.live_scene import fit_world_from_page, pose_to_4x4, transform_point

    def close(a: list[float], b: list[float], tol: float = 3e-5) -> bool:
        return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))

    def quad(c: list[float], h: float = 0.006) -> list[list[float]]:
        return [[c[0] - h, c[1] + h, c[2]], [c[0] + h, c[1] + h, c[2]], [c[0] + h, c[1] - h, c[2]], [c[0] - h, c[1] - h, c[2]]]

    # The fit itself: a tilted pose, and a half turn about an axis in the plane of flat points.
    tilted = pose_to_4x4({"translation_m": [0.36, 0.05, 0.07], "quaternion_xyzw": [0.18, -0.31, 0.62, 0.70]})
    half_turn = pose_to_4x4({"translation_m": [0.1, -0.2, 0.3], "quaternion_xyzw": [1.0, 0.0, 0.0, 0.0]})
    flat = [[0.05, -0.03, 0.0], [0.05, 0.03, 0.0], [0.07, -0.02, 0.0], [0.02, -0.07, 0.0], [0.0, 0.0, 0.0]]
    for pose in (tilted, half_turn):
        fit = fit_world_from_page(flat, [transform_point(pose, p) for p in flat])
        assert fit is not None and all(close(fit[i], pose[i], 1e-9) for i in range(3))
    assert fit_world_from_page(flat[:2], flat[:2]) is None

    # A scalp's stickers along the hairline, in the page of the run that scanned them. The plan states no page.
    centres = {420: [0.051, -0.033, -0.018], 421: [0.053, 0.034, -0.026], 422: [0.069, -0.021, -0.034], 423: [0.071, 0.014, -0.038]}
    nominal = [{"id": i, "family": "tag36h11", "size_m": 0.012, "center_m": c, "corners_m": quad(c)} for i, c in centres.items()]

    def seen(pose: list[list[float]], at: dict[int, list[float]]) -> dict[str, Any]:
        corners = {str(i): [transform_point(pose, p) for p in quad(c)] for i, c in at.items()}
        return {"payload": {"source": "measured", "corners_world": corners}}

    def live(bridge: LiveSceneBridge, now_s: float) -> dict[int, list[float]]:
        return {t["id"]: t["center_m"] for t in bridge.step(now_s=now_s)["fiducials"]}

    b = LiveSceneBridge(auto_connect=False)
    b.ingest_ros_plan({"version": 1, "run_id": "run-scalp", "fiducials_nominal": nominal})
    b.ingest_constellation(seen(tilted, {i: centres[i] for i in (420, 421, 422)}), now_s=2.0)
    assert all(close(c, centres[i]) for i, c in live(b, 2.0).items()) and len(live(b, 2.0)) == 3
    assert [t["id"] for t in b.plan_payload()["fiducials_nominal"]] == [420, 421, 422, 423]
    epoch = b.step(now_s=2.0)["telemetry"]["constellation_epoch"]

    # The head moves: its stickers stay where the plan has them, because the page went with it.
    moved = pose_to_4x4({"translation_m": [0.40, 0.02, 0.09], "quaternion_xyzw": [0.10, -0.25, 0.70, 0.66]})
    b.ingest_constellation(seen(moved, centres), now_s=3.0)
    assert all(close(c, centres[i]) for i, c in live(b, 3.0).items()) and len(live(b, 3.0)) == 4
    # One sticker in view is no fit: the last one stands.
    b.ingest_constellation(seen(moved, {423: centres[423]}), now_s=3.5)
    assert close(live(b, 3.5)[423], centres[423])
    assert b.step(now_s=3.5)["telemetry"]["constellation_epoch"] == epoch

    # The same ids stuck somewhere else are another constellation: the plan's stickers no longer speak for it.
    elsewhere = {420: [-0.05, 0.08, 0.0], 421: [0.09, -0.06, -0.01], 422: [0.0, 0.0, 0.0]}
    b.ingest_constellation(seen(moved, elsewhere), now_s=4.0)
    assert [t["id"] for t in b.plan_payload()["fiducials_nominal"]] == [420, 421, 422]
    assert b.step(now_s=4.0)["telemetry"]["constellation_epoch"] > epoch

    # A page the feed states is the page: no fit stands in for it.
    c = LiveSceneBridge(auto_connect=False)
    stated = [[1.0, 0.0, 0.0, 0.36], [0.0, 1.0, 0.0, 0.05], [0.0, 0.0, 1.0, 0.07], [0.0, 0.0, 0.0, 1.0]]
    c.ingest_ros_plan({"version": 1, "run_id": "run-draw", "world_from_page": stated, "fiducials_nominal": nominal})
    shifted = [[1.0, 0.0, 0.0, 0.364], [0.0, 1.0, 0.0, 0.05], [0.0, 0.0, 1.0, 0.07], [0.0, 0.0, 0.0, 1.0]]
    c.ingest_constellation(seen(shifted, centres), now_s=2.0)
    assert close(live(c, 2.0)[420], [centres[420][0] + 0.004, centres[420][1], centres[420][2]])


def test_sim2_live_cli_multiline_json_and_safety_breach_parsing():
    real_like_stdout = (
        "=== tatbot-run start sim-demo-0001 pid=1 log=/tmp/sim ===\n"
        "=== tatbot-run end sim-demo-0001 exit=0 log=/tmp/sim ===\n"
        + json.dumps(
            {
                "scenario": "xarm-mount-mini-triskele",
                "runspec": {"driver": "batch", "streams": {"arm": 400.0}},
                "batch": {
                    "outcome": "complete",
                    "ticks": 21276,
                    "wall_s": 69.2,
                    "result": {
                        "latched": False,
                        "tripwires": 0,
                        "mu0_events": {"deposit": 8512, "strike": 0, "through": 0},
                        "physics": {"depth": {"delivered_minus_kinematic_m": {"p50": 4e-6}}},
                    },
                },
            },
            indent=1,
        )
        + "\nrun sim-demo-0001 -> /tmp/sim\n"
    )
    sim = Sim2Backend(
        repo_root=REPO_ROOT,
        sim_mode="live_cli",
        sim_runner=lambda _argv, _t: (0, real_like_stdout, ""),
    )
    res = sim.sim_run_scenario("xarm-mount-mini-triskele", runspec="batch")
    assert res.ok is True
    assert res.run_id == "sim-demo-0001"
    assert res.metrics.sim_time_s == 53.19
    assert res.metrics.depth_p50_mm == 0.004
    assert res.metrics.passed_safety is True

    breached_stdout = json.dumps(
        {
            "scenario": "xarm-mount-mini-triskele",
            "runspec": {"streams": {"arm": 400.0}},
            "batch": {
                "outcome": "stopped",
                "ticks": 4000,
                "result": {"latched": True, "tripwires": 2, "mu0_events": {"strike": 1, "through": 0}},
            },
        },
        indent=2,
    )
    sim_bad = Sim2Backend(repo_root=REPO_ROOT, sim_mode="live_cli", sim_runner=lambda _a, _t: (0, breached_stdout, ""))
    res_bad = sim_bad.sim_run_scenario("xarm-mount-mini-triskele", runspec="batch")
    assert res_bad.ok is False
    assert res_bad.metrics.passed_safety is False
    assert "arm_latched" in res_bad.metrics.safety_breaches
    assert "mesh_tripwires:2" in res_bad.metrics.safety_breaches
    assert "holder_strikes:1" in res_bad.metrics.safety_breaches


def test_with_a_practice_part_nobody_the_trackers_see_says_anything(tmp_path):
    """A person stands behind a silicone head: neither their arm nor their face names the site, turns the page or
    counts as tracked. The switch outlives a restart, and the robot is told the same."""
    from tatbot_mcp.ui.live_scene import LiveSceneBridge
    from tatbot_mcp.ui.scene import SITE_STATE_FILE

    joints = {"Head": [0.35, 0.55, 0.20], "HeadEnd": [0.35, 0.65, 0.32], "RightLeg": [0.35, -0.05, -0.24],
              "RightShin": [0.35, 0.30, -0.24]}
    body = {"payload": {"source": "measured", "frame": "world", "visible_count": 4, "joint_names": list(joints),
                        "joints_m": list(joints.values()), "visible": [True] * 4}}
    head = {"payload": {"source": "measured", "world_from_head": {
        "translation_m": [0.35, 0.55, 0.2], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}}}
    quad = [[1.0, 0.0, 0.0, 0.35], [0.0, 1.0, 0.0, 0.12], [0.0, 0.0, 1.0, -0.16], [0.0, 0.0, 0.0, 1.0]]

    def seen(works_on: str):
        bridge = LiveSceneBridge(auto_connect=False, state_path=tmp_path / works_on / SITE_STATE_FILE)
        assert bridge.plan_payload()["works_on"] == "person"
        assert bridge.set_works_on(works_on)["ok"] and bridge.plan_payload()["works_on"] == works_on
        bridge.ingest_ros_plan({"version": 1, "run_id": "r", "site_hint": "scalp", "world_from_page": quad})
        now = time.monotonic()
        for k in range(4):
            bridge.ingest_body(body, now_s=now + 0.1 * k)
            bridge.ingest_head(head, now_s=now + 0.1 * k)
        axis, face = bridge._fresh_limb_axis_world(now + 0.4), bridge._fresh_head_world(now + 0.4)
        again = LiveSceneBridge(auto_connect=False, state_path=bridge.state_path).works_on
        return bridge.plan_payload()["site"]["id"], axis is not None, face is not None, again

    assert seen("person") == ("thigh:right", True, True, "person")
    assert seen("practice") == ("scalp", False, False, "practice")
    assert LiveSceneBridge(auto_connect=False).set_works_on("robot")["ok"] is False


def test_live_scene_bridge_infers_right_quad_from_body_pose_and_site_hint():
    from tatbot_mcp.ui.live_scene import LiveSceneBridge, infer_site_from_body
    from tatbot_mcp.ui.scene import SITE_PRESETS

    assert "thigh:right" in SITE_PRESETS

    # 1) Pure body-pose inference distinguishes right quad from head/forearm.
    joints = {
        "Head": [0.35, 0.55, 0.20],
        "HeadEnd": [0.35, 0.65, 0.32],
        "RightLeg": [0.35, -0.05, -0.24],
        "RightShin": [0.35, 0.30, -0.24],
        "LeftForeArm": [0.10, 0.05, -0.10],
        "LeftHand": [0.10, 0.30, -0.10],
    }
    assert infer_site_from_body([0.35, 0.12, -0.16], joints) == "thigh:right"
    assert infer_site_from_body([0.35, 0.60, 0.34], joints) == "scalp"
    assert infer_site_from_body([0.10, 0.28, -0.06], joints) == "wrist:left"

    # 3) LiveSceneBridge recovers from a stale scalp hint when posed + constellation locate on the right quad.
    bridge = LiveSceneBridge(auto_connect=False)
    bridge.ingest_ros_plan({"version": 1, "run_id": "run-head", "site_hint": "scalp"})
    assert bridge.plan_payload()["site"]["id"] == "scalp"

    wfp_quad = [[1.0, 0.0, 0.0, 0.35], [0.0, 1.0, 0.0, 0.12], [0.0, 0.0, 1.0, -0.16], [0.0, 0.0, 0.0, 1.0]]
    bridge.ingest_ros_plan({"version": 2, "run_id": "run-quad", "world_from_page": wfp_quad})
    body_msg = {
        "payload": {
            "source": "measured",
            "frame": "world",
            "visible_count": len(joints),
            "joint_names": list(joints.keys()),
            "joints_m": list(joints.values()),
            "visible": [True] * len(joints),
        }
    }
    # Require 3 consecutive confirmations before switching (prevents single-frame flicker).
    bridge.ingest_body(body_msg, now_s=2.1)
    bridge.ingest_body(body_msg, now_s=2.3)
    assert bridge.plan_payload()["site"]["id"] == "scalp"
    bridge.ingest_body(body_msg, now_s=2.5)
    assert bridge.plan_payload()["site"]["id"] == "thigh:right"

    # Manual operator selection still takes precedence over body-pose inference.
    bridge.set_site("forearm:left")
    assert bridge.plan_payload()["site_auto"] is False
    for t in (3.0, 3.2, 3.4, 3.6):
        bridge.ingest_body(body_msg, now_s=t)
    assert bridge.plan_payload()["site"]["id"] == "forearm:left"

    # Switching back to Auto immediately re-enables automatic site selection and resolves right quad.
    auto_res = bridge.set_site("auto", now_s=3.8)
    assert auto_res == {"ok": True, "site_id": "thigh:right", "site_auto": True}
    assert bridge.plan_payload()["site"]["id"] == "thigh:right"
    assert bridge.plan_payload()["site_auto"] is True


def test_kiosk_site_state_persists_across_restarts_and_forwards_to_real_draw(tmp_path):
    from tatbot_mcp.backends.real import CmdResult, RealBackend
    from tatbot_mcp.ui.live_scene import LiveSceneBridge
    from tatbot_mcp.ui.scene import SITE_STATE_FILE

    state_file = tmp_path / SITE_STATE_FILE
    b1 = LiveSceneBridge(auto_connect=False, state_path=state_file)
    b1.set_site("thigh:right")
    assert state_file.is_file()

    # Fresh bridge (simulating tatbot-mcp-ui.service restart) restores thigh:right and manual lock.
    b2 = LiveSceneBridge(auto_connect=False, state_path=state_file)
    assert b2.plan_payload()["site"]["id"] == "thigh:right"
    assert b2.plan_payload()["site_auto"] is False

    # Switching back to Auto persists site_auto=True while keeping thigh:right across restart.
    b2.set_site("auto")
    b3 = LiveSceneBridge(auto_connect=False, state_path=state_file)
    assert b3.plan_payload()["site"]["id"] == "thigh:right"
    assert b3.plan_payload()["site_auto"] is True

    # RealBackend forwards --site thigh:right into `tatbot ros draw` from the persisted station state.
    design_dir = tmp_path / "designs" / "star"
    (design_dir / "prepared").mkdir(parents=True)
    prog = design_dir / "prepared" / "program.json"
    # compiled for the kiosk's site, as `ros compile --site thigh:right` places it
    prog.write_text(json.dumps({"resources": [{"tool": {"id": "lutin-3rl-bugpin"}}], "placement": {"site": "thigh:right"}}),
                    encoding="utf-8")
    (design_dir / "prepared" / "summary.json").write_text(json.dumps({"minutes": 2.0}), encoding="utf-8")
    seen_argvs: list[list[str]] = []

    def fake_runner(argv: list[str], _timeout: float) -> CmdResult:
        seen_argvs.append(list(argv))
        if "cartridge" in argv:
            return CmdResult(code=0, stdout=json.dumps({"ok": True, "tool_id": "lutin-3rl-bugpin"}), stderr="")
        return CmdResult(code=0, stdout="", stderr="")

    rb = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=fake_runner)
    res = rb.execute_draw("star")
    assert res.ok is True
    draw_cmds = [a for a in seen_argvs if "draw" in a]
    assert draw_cmds and "--site" in draw_cmds[0] and draw_cmds[0][draw_cmds[0].index("--site") + 1] == "thigh:right"


def test_live_scene_bridge_scalp_without_plan_places_crown_behind_hairline():
    """With no plan loaded on site 'scalp', fallback anchor puts the crown behind the hairline stickers."""
    import math

    from tatbot_mcp.ui.live_scene import _vec_cross, _vec_norm, pose_to_4x4, transform_point

    # Seven 12 mm hairline sticker centres in the true crown frame (51-75 mm ahead of the crown).
    hairline_page = {
        420: [0.051, -0.033, -0.017],
        421: [0.052, 0.034, -0.025],
        422: [0.069, -0.021, -0.032],
        423: [0.071, 0.013, -0.037],
        424: [0.021, -0.073, -0.046],
        425: [0.055, -0.052, -0.038],
        426: [0.054, 0.051, -0.047],
    }

    def tangent_quad(c: list[float], radius_m: float = 0.088, size: float = 0.012) -> list[list[float]]:
        n = _vec_norm([c[0], c[1], c[2] + radius_m])
        assert n is not None
        ref = [0.0, 1.0, 0.0] if abs(n[1]) < 0.9 else [1.0, 0.0, 0.0]
        u = _vec_norm(_vec_cross(ref, n))
        assert u is not None
        v = _vec_norm(_vec_cross(n, u))
        assert v is not None
        h = size * 0.5
        return [
            [c[k] - h * u[k] + h * v[k] for k in range(3)],
            [c[k] + h * u[k] + h * v[k] for k in range(3)],
            [c[k] + h * u[k] - h * v[k] for k in range(3)],
            [c[k] - h * u[k] - h * v[k] for k in range(3)],
        ]

    def flat_quad(c: list[float], size: float = 0.012) -> list[list[float]]:
        h = size * 0.5
        return [
            [c[0] - h, c[1] + h, c[2]],
            [c[0] + h, c[1] + h, c[2]],
            [c[0] + h, c[1] - h, c[2]],
            [c[0] - h, c[1] - h, c[2]],
        ]

    def in_world(pose: list[list[float]], pts_by_id: dict[int, list[float]], *, tangent: bool = True) -> dict[str, Any]:
        qfn = tangent_quad if tangent else flat_quad
        corners = {str(tid): [transform_point(pose, p) for p in qfn(c)] for tid, c in pts_by_id.items()}
        return {"payload": {"source": "measured", "corners_world": corners}}

    # 1) Upright scalp, NO plan, NO head pose -> stickers land 45-75 mm to one side (+X) of crown origin, below z=0.
    upright = [[1.0, 0.0, 0.0, 0.36], [0.0, 1.0, 0.0, 0.05], [0.0, 0.0, 1.0, 0.12], [0.0, 0.0, 0.0, 1.0]]
    b = LiveSceneBridge(auto_connect=False)
    b.set_site("scalp")
    b.ingest_constellation(in_world(upright, hairline_page), now_s=1.0)
    fids = b.step(now_s=1.1)["fiducials"]
    assert len(fids) == 7
    cx = sum(t["center_m"][0] for t in fids) / len(fids)
    cy = sum(t["center_m"][1] for t in fids) / len(fids)
    cz = sum(t["center_m"][2] for t in fids) / len(fids)
    dist_xy = math.hypot(cx, cy)
    assert 0.04 <= dist_xy <= 0.075, f"expected stickers 40-75 mm ahead of crown, got {dist_xy * 1000:.1f} mm"
    assert cz < -0.015, f"expected hairline stickers below crown z=0, got z={cz * 1000:.1f} mm"
    # Every sticker lies on the same side of the crown (matching frameOverThePage's one-sidedness condition).
    tx, ty = cx / dist_xy, cy / dist_xy
    assert min(t["center_m"][0] * tx + t["center_m"][1] * ty for t in fids) > 0.01

    # 2) Switching site between forearm:left and scalp re-anchors immediately without waiting for an arm move.
    b.set_site("forearm:left", now_s=1.2)
    fids_arm = b.step(now_s=1.3)["fiducials"]
    arm_cx = sum(t["center_m"][0] for t in fids_arm) / len(fids_arm)
    arm_cy = sum(t["center_m"][1] for t in fids_arm) / len(fids_arm)
    assert math.hypot(arm_cx, arm_cy) < 0.005, "forearm must stay centred on stickers"

    b.set_site("scalp", now_s=1.4)
    fids_scalp = b.step(now_s=1.5)["fiducials"]
    sc_cx = sum(t["center_m"][0] for t in fids_scalp) / len(fids_scalp)
    sc_cy = sum(t["center_m"][1] for t in fids_scalp) / len(fids_scalp)
    assert math.hypot(sc_cx, sc_cy) >= 0.04, "switching back to scalp must place crown behind hairline"

    # 3) Tilted head pose (~42 deg) with NO plan and NO head tracking still places crown behind hairline.
    tilted = pose_to_4x4({"translation_m": [0.36, 0.05, 0.12], "quaternion_xyzw": [0.18, -0.31, 0.62, 0.70]})
    assert tilted is not None
    bt = LiveSceneBridge(auto_connect=False)
    bt.set_site("scalp")
    bt.ingest_constellation(in_world(tilted, hairline_page), now_s=2.0)
    tfids = bt.step(now_s=2.1)["fiducials"]
    tcx = sum(t["center_m"][0] for t in tfids) / len(tfids)
    tcy = sum(t["center_m"][1] for t in tfids) / len(tfids)
    tdist = math.hypot(tcx, tcy)
    assert 0.035 <= tdist <= 0.08, f"tilted scalp crown offset out of range: {tdist * 1000:.1f} mm"
    ttx, tty = tcx / tdist, tcy / tdist
    assert min(t["center_m"][0] * ttx + t["center_m"][1] * tty for t in tfids) > 0.0

    # 4) Valid measured world_from_head places crown behind even 1-2 forehead stickers; distant head is ignored.
    # In head frame: +X=patient left (+Y_crown), +Y=superior (+Z_crown), +Z=anterior (+X_crown), origin at [0.088, 0, -0.105] in crown frame.
    head_in_crown = [
        [0.0, 0.0, 1.0, 0.088],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, -0.105],
        [0.0, 0.0, 0.0, 1.0],
    ]
    bh = LiveSceneBridge(auto_connect=False)
    bh.set_site("scalp")
    bh.ingest_head({"payload": {"source": "measured", "world_from_head": [
        [head_in_crown[0][0], head_in_crown[0][1], head_in_crown[0][2], head_in_crown[0][3] + 0.36],
        [head_in_crown[1][0], head_in_crown[1][1], head_in_crown[1][2], head_in_crown[1][3] + 0.05],
        [head_in_crown[2][0], head_in_crown[2][1], head_in_crown[2][2], head_in_crown[2][3] + 0.12],
        [0.0, 0.0, 0.0, 1.0],
    ]}}, now_s=3.0)
    bh.ingest_constellation(in_world(upright, {422: hairline_page[422]}, tangent=False), now_s=3.1)
    hfids = bh.step(now_s=3.2)["fiducials"]
    assert len(hfids) == 1
    assert 0.05 <= hfids[0]["center_m"][0] <= 0.085, f"head pose must place single forehead sticker ahead of crown, got {hfids[0]['center_m']}"
    assert hfids[0]["center_m"][2] < -0.015

    # Head pose arriving AFTER constellation upgrades a flat single-sticker fallback; a distant head (>24 cm) is ignored.
    b_late = LiveSceneBridge(auto_connect=False)
    b_late.set_site("scalp")
    b_late.ingest_constellation(in_world(upright, {422: hairline_page[422]}, tangent=False), now_s=3.5)
    assert abs(b_late.step(now_s=3.55)["fiducials"][0]["center_m"][0]) < 0.005
    b_late.ingest_head({"payload": {"source": "measured", "world_from_head": [
        [head_in_crown[0][0], head_in_crown[0][1], head_in_crown[0][2], head_in_crown[0][3] + 1.5],
        [head_in_crown[1][0], head_in_crown[1][1], head_in_crown[1][2], head_in_crown[1][3] + 0.05],
        [head_in_crown[2][0], head_in_crown[2][1], head_in_crown[2][2], head_in_crown[2][3] + 0.12],
        [0.0, 0.0, 0.0, 1.0],
    ]}}, now_s=3.6)
    assert abs(b_late.step(now_s=3.65)["fiducials"][0]["center_m"][0]) < 0.005, "distant head must be ignored"
    b_late.ingest_head({"payload": {"source": "measured", "world_from_head": [
        [head_in_crown[0][0], head_in_crown[0][1], head_in_crown[0][2], head_in_crown[0][3] + 0.36],
        [head_in_crown[1][0], head_in_crown[1][1], head_in_crown[1][2], head_in_crown[1][3] + 0.05],
        [head_in_crown[2][0], head_in_crown[2][1], head_in_crown[2][2], head_in_crown[2][3] + 0.12],
        [0.0, 0.0, 0.0, 1.0],
    ]}}, now_s=3.7)
    late_fid = b_late.step(now_s=3.75)["fiducials"][0]["center_m"]
    assert 0.05 <= late_fid[0] <= 0.085 and late_fid[2] < -0.015

    # 5) Degenerate cases without head pose: ring around crown stays centred; 2 flat horizontal tags stay centred.
    dome_z = math.sqrt(0.088**2 - 0.05**2) - 0.088
    ring_page = {1: [0.05, 0.0, dome_z], 2: [-0.05, 0.0, dome_z], 3: [0.0, 0.05, dome_z], 4: [0.0, -0.05, dome_z]}
    br = LiveSceneBridge(auto_connect=False)
    br.set_site("scalp")
    br.ingest_constellation(in_world(upright, ring_page), now_s=4.0)
    rfids = br.step(now_s=4.1)["fiducials"]
    rcx = sum(t["center_m"][0] for t in rfids) / len(rfids)
    rcy = sum(t["center_m"][1] for t in rfids) / len(rfids)
    assert math.hypot(rcx, rcy) < 0.008, f"crown ring must stay centred, got ({rcx}, {rcy})"

    bf = LiveSceneBridge(auto_connect=False)
    bf.set_site("scalp")
    bf.ingest_constellation(in_world(upright, {1: [0.0, -0.03, 0.0], 2: [0.0, 0.03, 0.0]}, tangent=False), now_s=5.0)
    ffids = bf.step(now_s=5.1)["fiducials"]
    fcx = sum(t["center_m"][0] for t in ffids) / len(ffids)
    fcy = sum(t["center_m"][1] for t in ffids) / len(ffids)
    assert math.hypot(fcx, fcy) < 0.008, f"2 flat tags with no head pose stay centred, got ({fcx}, {fcy})"


async def test_kiosk_streams_the_probe_picture_as_its_own_event_once_it_is_on():
    """The ultrasound picture rides the scene stream as an `ultrasound` event, sent only when a new one arrived."""
    from tatbot_mcp.ui.scene import MockSceneEngine

    scene = MockSceneEngine()
    ui_app = create_ui_app(KioskSession(mcp_url="http://127.0.0.1:9/mcp", model="mock"), repo_root=REPO_ROOT,
                           backend_kind="mock", scene_engine=scene)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=ui_app), base_url="http://kiosk.local") as client:
        assert "event: ultrasound" not in (await client.get("/api/scene/stream?max_frames=2")).text
        scene.ultrasound_on = True
        text = (await client.get("/api/scene/stream?max_frames=2")).text
        lines = text.splitlines()
        payload = json.loads(lines[lines.index("event: ultrasound") + 1].removeprefix("data: "))
        assert payload["schema"] == "tatbot.kiosk-ultrasound/1" and payload["frame"] == "page"
        assert payload["png"].startswith("data:image/png;base64,") and len(payload["mesh"]["triangles"]) == 2
        assert len(payload["pose_m"]) == 4 and text.count("event: frame") == 2
        labels = payload["labels"]
        assert [item["text"] for item in labels] == ["Bone", "Vessel", "Muscle"]
        assert all(item["display_only"] is True for item in labels)
        assert labels[1]["r_mm"] == 2.2 and labels[1]["depth_mm"] == 5.0
        blob = json.dumps(payload).lower()
        assert "diagnosis" not in blob and "patient" not in blob

    bridge = LiveSceneBridge(repo_root=REPO_ROOT, auto_connect=False)
    bridge.ultrasound.put_picture({"schema": "tatbot.kiosk-ultrasound/1", "png": "not a picture"})
    assert bridge.ultrasound.snapshot()[1] is None                    # a malformed message is dropped
    bridge.ultrasound.put_picture(payload)
    assert bridge.ultrasound.snapshot()[:2] == (1, payload)


async def test_kiosk_streams_the_probe_state_beside_its_picture():
    """The probe's state (its link, the share of its face on the skin) rides the stream as `ultrasound_status`."""
    from tatbot_mcp.ui.scene import MockSceneEngine

    scene = MockSceneEngine()
    ui_app = create_ui_app(KioskSession(mcp_url="http://127.0.0.1:9/mcp", model="mock"), repo_root=REPO_ROOT,
                           backend_kind="mock", scene_engine=scene)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=ui_app), base_url="http://kiosk.local") as client:
        assert "event: ultrasound_status" not in (await client.get("/api/scene/stream?max_frames=2")).text
        scene.ultrasound_on = True
        text = (await client.get("/api/scene/stream?max_frames=3")).text
        assert text.count("event: ultrasound_status") == 1                 # once a second, not once a frame
        lines = text.splitlines()
        status = json.loads(lines[lines.index("event: ultrasound_status") + 1].removeprefix("data: "))
        assert status["kind"] == "status" and status["link"] == "streaming" and status["contact"] == 1.0

    bridge = LiveSceneBridge(repo_root=REPO_ROOT, auto_connect=False)
    bridge.ultrasound.put_status({"schema": "tatbot.kiosk-ultrasound/1", "kind": "volume"})
    assert bridge.ultrasound.status_snapshot() == (0, None)                # only a status is a status
    bridge.ultrasound.put_status(status)
    assert bridge.ultrasound.status_snapshot() == (1, status)


def _png_ihdr_colour_type(data_url: str) -> int:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    return raw[25]


def _png_rgb_pixels(data_url: str) -> tuple[int, int, list[tuple[int, int, int]]]:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    width, height = struct.unpack(">II", raw[16:24])
    colour_type = raw[25]
    assert colour_type == 2
    offset = 8
    idat = b""
    while offset < len(raw):
        length = struct.unpack(">I", raw[offset:offset + 4])[0]
        kind = raw[offset + 4:offset + 8]
        data = raw[offset + 8:offset + 8 + length]
        if kind == b"IDAT":
            idat += data
        offset += 12 + length
        if kind == b"IEND":
            break
    rows = zlib.decompress(idat)
    stride = 1 + 3 * width
    pixels = []
    for r in range(height):
        row = rows[r * stride + 1:(r + 1) * stride]
        pixels.extend((row[i], row[i + 1], row[i + 2]) for i in range(0, len(row), 3))
    return width, height, pixels


async def test_kiosk_mock_switches_ultrasound_flow_mode_and_paints_rgb():
    """POST /api/ultrasound/mode paints colour and power mock pictures and reports mode on the stream."""
    from tatbot_mcp.ui.scene import MockSceneEngine

    scene = MockSceneEngine()
    scene.ultrasound_on = True
    ui_app = create_ui_app(KioskSession(mcp_url="http://127.0.0.1:9/mcp", model="mock"), repo_root=REPO_ROOT,
                           backend_kind="mock", scene_engine=scene)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=ui_app), base_url="http://kiosk.local") as client:
        first = (await client.get("/api/scene/stream?max_frames=2")).text
        picture = json.loads(first.split("event: ultrasound\ndata: ", 1)[1].split("\n", 1)[0])
        assert picture["status"]["mode"] == "b"
        assert _png_ihdr_colour_type(picture["png"]) == 0

        switched = await client.post("/api/ultrasound/mode", json={"mode": "colour"})
        assert switched.status_code == 200 and switched.json() == {"ok": True, "mode": "colour", "source": "mock"}
        colour = (await client.get("/api/scene/stream?max_frames=2")).text
        colour_pic = json.loads(colour.split("event: ultrasound\ndata: ", 1)[1].split("\n", 1)[0])
        colour_status = json.loads(colour.split("event: ultrasound_status\ndata: ", 1)[1].split("\n", 1)[0])
        assert colour_pic["status"]["mode"] == "colour" and colour_status["mode"] == "colour"
        assert _png_ihdr_colour_type(colour_pic["png"]) == 2
        _w, _h, pixels = _png_rgb_pixels(colour_pic["png"])
        assert any(p == (220, 220, 40) for p in pixels)
        assert any(p[0] > 180 and p[1] < 80 and p[2] < 80 for p in pixels)
        assert any(p[2] > 180 and p[0] < 80 for p in pixels)

        alias = await client.post("/api/ultrasound/mode", json={"mode": "color"})
        assert alias.status_code == 200 and alias.json()["mode"] == "colour"

        power = await client.post("/api/ultrasound/mode", json={"mode": "power"})
        assert power.status_code == 200 and power.json()["mode"] == "power"
        power_text = (await client.get("/api/scene/stream?max_frames=2")).text
        power_pic = json.loads(power_text.split("event: ultrasound\ndata: ", 1)[1].split("\n", 1)[0])
        assert power_pic["status"]["mode"] == "power"
        assert _png_ihdr_colour_type(power_pic["png"]) == 2

        back = await client.post("/api/ultrasound/mode", json={"mode": "b"})
        assert back.status_code == 200 and back.json()["mode"] == "b"
        bad = await client.post("/api/ultrasound/mode", json={"mode": "pw"})
        assert bad.status_code == 400 and "mode must be" in bad.json()["error"]
        empty = await client.post("/api/ultrasound/mode", content=b"not-json")
        assert empty.status_code == 400

    live = LiveSceneBridge(repo_root=REPO_ROOT, auto_connect=False)
    live_app = create_ui_app(KioskSession(mcp_url="http://127.0.0.1:9/mcp", model="mock"), repo_root=REPO_ROOT,
                             backend_kind="real", scene_engine=live)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=live_app), base_url="http://kiosk.local") as client:
        refused = await client.post("/api/ultrasound/mode", json={"mode": "colour"})
        assert refused.status_code == 501
        assert refused.json()["error"] == "Switching flow mode from the kiosk needs the live ultrasound node."


def test_stale_manual_site_expires_to_auto_and_posed_limb_axis_orients_forearm(tmp_path):
    """A manual site lock older than SITE_MANUAL_TTL_S expires back to auto on load, and a fresh posed
    forearm axis aligns derive_anchor_from_corners and emits signed limb_axis_xy regardless of sticker yaw."""
    from tatbot_mcp.ui.live_scene import LiveSceneBridge, derive_anchor_from_corners
    from tatbot_mcp.ui.scene import SITE_MANUAL_TTL_S, load_site_state, save_site_state

    state_file = tmp_path / "kiosk-site.json"
    save_site_state(state_file, "scalp", False, now_unix_s=1000.0)
    # Within TTL: manual lock holds.
    assert load_site_state(state_file, now_unix_s=1000.0 + 60.0) == ("scalp", False)
    # Past TTL (e.g. next day): expires to auto so forearm/body tracking takes over.
    assert load_site_state(state_file, now_unix_s=1000.0 + SITE_MANUAL_TTL_S + 10.0) == ("scalp", True)

    # Profile fallback: in auto mode, a forearm_medium ROS plan without site_hint switches off scalp.
    b_prof = LiveSceneBridge(auto_connect=False)
    b_prof.site_id = "scalp"
    b_prof._site_user_selected = False
    b_prof.ingest_ros_plan({"version": 1, "run_id": "run-fa", "profile": "forearm_medium"})
    assert b_prof.plan_payload()["site"]["id"] == "forearm:left"

    # Two 15 mm stickers placed across the elbow (rotated 90 deg from the forearm along +Y):
    h = 0.0075
    corners_rotated = {
        "200": [[0.012 - h, 0.0 - h, 0.5], [0.012 - h, 0.0 + h, 0.5], [0.012 + h, 0.0 + h, 0.5], [0.012 + h, 0.0 - h, 0.5]],
        "202": [[-0.012 - h, 0.0 - h, 0.5], [-0.012 - h, 0.0 + h, 0.5], [-0.012 + h, 0.0 + h, 0.5], [-0.012 + h, 0.0 - h, 0.5]],
    }
    # Without posed limb axis, +Y follows sticker 200's rotated edge ([-1, 0, 0]).
    mat_raw = derive_anchor_from_corners(corners_rotated)
    assert mat_raw is not None and abs(mat_raw[1][1]) < 1e-6
    # With posed forearm axis along +Y world, page +Y aligns with [0, 1, 0] regardless of sticker rotation.
    mat_posed = derive_anchor_from_corners(corners_rotated, limb_axis_w=[0.0, 1.0, 0.0])
    assert mat_posed is not None
    assert abs(mat_posed[0][1]) < 1e-6 and abs(mat_posed[1][1] - 1.0) < 1e-6

    # End-to-end LiveSceneBridge emits signed limb_axis_xy in page XY when posed is fresh.
    b = LiveSceneBridge(auto_connect=False)
    b.ingest_body({
        "payload": {
            "source": "measured",
            "frame": "world",
            "joint_names": ["LeftForeArm", "LeftHand"],
            "joints_m": [[0.0, -0.10, 0.5], [0.0, 0.14, 0.5]],
            "visible": [True, True],
        }
    }, now_s=2.0)
    b.ingest_constellation({"payload": {"source": "measured", "corners_world": corners_rotated}}, now_s=2.05)
    frame = b.step(now_s=2.1)
    assert frame["limb_axis_xy"] == [0.0, 1.0]


@pytest.mark.asyncio
async def test_kiosk_splats_http_stream_and_clear():
    import struct

    from tatbot_mcp.ui.splats import HEADER_BYTES, HEADER_STRUCT, MAGIC, SPLAT_BYTES

    app = create_ui_app(
        KioskSession(mcp_url="http://127.0.0.1:1/mcp"),
        backend_kind="mock",
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        # Stream a few frames so MockSplatSimulator emits at least one TBSP blob.
        sse = await c.get("/api/scene/stream?max_frames=3")
        assert sse.status_code == 200
        assert "event: splats\n" in sse.text

        # Binary GET returns a valid TBSP v1 payload with ultrasound, wrist, and overhead splats.
        resp = await c.get("/api/scene/splats")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/octet-stream"
        blob = resp.content
        assert len(blob) >= HEADER_BYTES
        magic, ver, _flags, stride, count, _stamp, _epoch, c_us, c_wr, c_ov, _ = HEADER_STRUCT.unpack_from(blob, 0)
        assert (magic, ver, stride) == (MAGIC, 1, SPLAT_BYTES)
        assert count == c_us + c_wr + c_ov and c_us > 0 and c_wr > 0 and c_ov > 0
        assert len(blob) == HEADER_BYTES + count * SPLAT_BYTES

        # Clear empties the relay until the next frame arrives.
        clr = await c.post("/api/scene/splats/clear")
        assert clr.status_code == 200 and clr.json()["ok"] is True
        empty = await c.get("/api/scene/splats")
        assert empty.status_code == 204
        assert struct.calcsize("<hhhBBBBBB") == SPLAT_BYTES


def test_snapshot_matches_camera_time_even_on_loss_and_never_reuses_stale_outlines():
    bridge = LiveSceneBridge(auto_connect=False)
    pixels = {"101": [[10, 20], [20, 20], [20, 30], [10, 30]]}
    stamp = 2_000_000_000
    assert bridge.snapshot_overlay(stamp) is None
    bridge.ingest_constellation({"capture_ns": stamp, "pixels": pixels, "corners_world": {}})
    bridge.ingest_constellation({"capture_ns": stamp + 200_000_000, "source": "lost", "pixels": {}})
    assert bridge.snapshot_overlay(stamp + 10_000_000) == {"pixels": pixels, "offset_ms": -10}
    assert bridge.snapshot_overlay(stamp + 180_000_000) == {"pixels": {}, "offset_ms": 20}
    assert bridge.snapshot_overlay(stamp + 501_000_000) is None
    bridge.reacquire()
    assert bridge.snapshot_overlay(stamp) is None


async def test_tag_inspection_uses_passive_camera_without_changing_chat():
    backend = MockBackend()
    with _mcp_server(backend) as (mcp_url, _bundle):
        session = KioskSession(mcp_url=mcp_url, model="mock")
        scene = LiveSceneBridge(auto_connect=False)
        app = create_ui_app(session, backend_kind="real", scene_engine=scene)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://kiosk.local") as client:
            photo = await client.post("/api/scene/tag-snapshot")
            assert photo.status_code == 200 and photo.headers["cache-control"] == "no-store"
            assert photo.json()["src"].startswith("data:image/png;base64,")
            assert photo.json()["overlay"] is None
            backend.disruptions.camera_offline = True
            assert (await client.post("/api/scene/tag-snapshot")).status_code == 502
            assert not session.messages and not session.snapshots


async def test_a_stop_that_was_not_confirmed_says_so_and_names_the_estop(monkeypatch):
    session = KioskSession(mcp_url="http://127.0.0.1:9/mcp", model="mock")
    ui_app = create_ui_app(session, repo_root=REPO_ROOT, backend_kind="mock")
    transport = httpx.ASGITransport(app=ui_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://kiosk.local") as client:
        for failure, words in ((TimeoutError(), "not confirmed"), (ConnectionError("refused"), "refused")):
            async def _stop_now(failure=failure):
                raise failure
            monkeypatch.setattr(session, "stop_now", _stop_now)
            answer = await client.post("/api/stop")
            assert answer.status_code >= 500 and answer.json()["ok"] is False
            assert words in answer.json()["error"] and "e-stop" in answer.json()["error"]
