"""Headless integration tests for minimal station-ui, native MCP Elicitation, and live sim2 parsing."""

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
from tatbot_mcp.ui.live_scene import LiveSceneBridge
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
        transport = httpx.ASGITransport(app=ui_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://kiosk.local") as client:
            home = await client.get("/")
            assert home.status_code == 200 and "Tatbot Operator" in home.text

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

            # Reset clears chat cleanly.
            rst = await client.post("/api/reset")
            assert rst.status_code == 200 and rst.json()["ok"] is True


async def _wait_for_approval(client: httpx.AsyncClient) -> dict[str, Any]:
    for _ in range(100):
        resp = await client.get("/api/approvals")
        pending = resp.json().get("pending") or []
        if pending:
            return pending[0]
        await asyncio.sleep(0.03)
    raise AssertionError("Timed out waiting for MCP approval prompt")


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
            # 1) Shared SOMA anatomy asset serves cleanly and blocks path traversal.
            anat = await client.get("/bodies/anatomy/mhr-soma-v1.anatomy.bin")
            assert anat.status_code == 200 and len(anat.content) == 361080
            bad = await client.get("/bodies/..%2F..%2FAGENTS.md")
            assert bad.status_code == 404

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

            plan = (await c.get("/api/scene/plan")).json()
            assert plan["source"] == "live" and plan["site"]["id"] == "scalp"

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
    f_occ = bridge.step(now_s=2.1)
    assert all(t["status"] == "occluded" and t["residual_mm"] is None for t in f_occ["fiducials"])
    f_pruned = bridge.step(now_s=10.0)
    assert f_pruned["fiducials"] == []

    # 3) Authoritative ROS plan world_from_page and trackd EE raw 4x4 pose resolve into page-local fallback TCP.
    bridge.ingest_ros_plan(
        {
            "version": 1,
            "run_id": "run-live-0",
            "world_from_page": [[1, 0, 0, 0.2], [0, 1, 0, 0.1], [0, 0, 1, 0.7], [0, 0, 0, 1]],
        },
        now_s=20.0,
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
    bridge.ingest_ros_plan({"version": 1, "run_id": "run-live-1", "strokes": [{"op_id": "op-1", "points_m": [[0, 0], [0.01, 0]]}]}, now_s=21.0)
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
    fresh.ingest_ros_plan({"version": 1, "run_id": "run-w", "site_hint": "wrist:left"}, now_s=1.0)
    assert fresh.plan_payload()["site"]["id"] == "wrist:left"
    fresh.set_site("scalp")
    fresh.ingest_ros_plan({"version": 2, "run_id": "run-w2", "site_hint": "forearm:left"}, now_s=2.0)
    assert fresh.plan_payload()["site"]["id"] == "scalp"

    # 6) Partially occluded constellation tags stay in nominal memory while outlier table tags are ignored.
    wfp = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.7], [0.0, 0.0, 0.0, 1.0]]
    fresh.ingest_ros_plan({"version": 3, "run_id": "run-c", "world_from_page": wfp}, now_s=3.0)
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
    b.ingest_ros_plan({"version": 1, "run_id": "run-old", "world_from_page": wfp_id, "fiducials_nominal": old_nom}, now_s=1.0)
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
    b.ingest_ros_plan({"version": 1, "run_id": "run-old", "world_from_page": wfp_id, "fiducials_nominal": old_nom}, now_s=2.5)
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

    # Coherent arm shift (> 18 mm) immediately evicts occluded tag #460 and bumps epoch.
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
    assert [t["id"] for t in f_moved["fiducials"]] == [415, 461]
    assert [t["id"] for t in b.plan_payload()["fiducials_nominal"]] == [415, 461]

    # Manual reacquire() clears tags & bumps epoch.
    res_reacq = b.reacquire()
    assert res_reacq["ok"] is True and res_reacq["epoch"] > f_moved["telemetry"]["constellation_epoch"]
    assert b.plan_payload()["fiducials_nominal"] == []
    assert b.step(now_s=16.0)["fiducials"] == []


@pytest.mark.needs_sim2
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
