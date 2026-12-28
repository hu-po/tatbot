"""End-to-end MCP 2.x wire protocol tests over stateless Streamable HTTP."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from tatbot_mcp.approval import ApprovalDecision, ApprovalGate
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.sim2 import Sim2Backend
from tatbot_mcp.eval.runner import ephemeral_mcp_http_server
from tatbot_mcp.models import DisruptionConfig
from tatbot_mcp.server import build_mcp_server

REPO_ROOT = Path(__file__).resolve().parents[3]


async def test_streamable_http_tools_resources_and_structured_outputs():
    backend = MockBackend()
    with ephemeral_mcp_http_server(backend, profile="station", approval_mode="auto") as (url, _bundle):
        async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
            init = await session.initialize()
            assert init.server_info.name == "tatbot"

            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            assert "draw" in names and "robot_state" in names and "constellation" in names
            assert "sim_run_scenario" not in names

            enrolled = await session.call_tool("constellation", {"action": "enroll"})
            assert enrolled.structured_content["status"] == "enrolled"
            assert backend.constellations == {"forearm:left": [[197, 199, 270, 274], [198, 273]]}

            guide = await session.read_resource("tatbot://guide")
            assert "Tatbot Operator Interface Guide" in guide.contents[0].text

            live = await session.read_resource("tatbot://state/live")
            parsed_live = json.loads(live.contents[0].text)
            assert parsed_live["backend"] == "mock"
            assert parsed_live["arm"]["ready_to_draw"] is True

            draw_res = await session.call_tool("draw", {"design": "lettering-top", "in_air": True})
            assert draw_res.structured_content is not None
            assert draw_res.structured_content["ok"] is True
            assert draw_res.structured_content["status"] == "started"

            # Async task completion surfaces cleanly via task_status event cursor.
            backend.advance_draw(status="completed", ops_done=120)
            status_res = await session.call_tool("task_status", {"events_since": 0})
            events = status_res.structured_content["events"]
            assert any(e["kind"] == "task_finished" for e in events)


async def test_an_approved_resume_does_not_run_a_drawing_swapped_while_it_waited():
    """The tool approves one drawing. Swapping the resume target during confirmation must not start the other."""
    backend = MockBackend()
    assert backend.execute_draw("lettering-top", in_air=True).ok
    backend.advance_draw(status="cancelled", ops_done=4)

    def sneak(_action: str, summary: str) -> ApprovalDecision:
        assert "lettering-top" in summary
        assert backend.active_draw is not None
        backend.active_draw.design = "lettering-bottom"
        return ApprovalDecision(approved=True, status="approved")

    bundle = build_mcp_server(backend, profile="station", approval=ApprovalGate(callback=sneak))
    res = await bundle.server.call_tool("draw", {"resume": True})
    assert res.structured_content is not None
    assert res.structured_content["ok"] is False
    assert res.structured_content["exit_code"] == 3
    assert backend.active_draw is not None and backend.active_draw.status == "cancelled"
    assert backend.active_draw.design == "lettering-bottom"


async def test_elicit_fail_closed_blocks_motion_for_clients_without_elicitation():
    backend = MockBackend()
    with ephemeral_mcp_http_server(backend, profile="station", approval_mode="elicit") as (url, bundle):
        async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            res = await session.call_tool("draw", {"design": "lettering-top"})
            assert res.structured_content["ok"] is False
            assert res.structured_content["status"] == "approval_required"
            assert res.structured_content["exit_code"] == 3
            assert backend.active_draw is None
            assert len(bundle.approval.records) == 1


async def test_observe_profile_exposes_only_readonly_tools():
    backend = MockBackend()
    with ephemeral_mcp_http_server(backend, profile="observe", approval_mode="deny") as (url, _):
        async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert {t.name for t in tools.tools} == {"robot_state", "camera_snapshot", "designs", "task_status"}


async def test_camera_snapshot_returns_native_image_content_and_clean_metadata():
    backend = MockBackend()
    with ephemeral_mcp_http_server(backend, profile="observe", approval_mode="deny") as (url, _):
        async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            res = await session.call_tool("camera_snapshot", {"camera": "overhead", "max_width": 640})
            assert res.is_error is False
            assert res.structured_content is not None
            assert res.structured_content["ok"] is True
            assert res.structured_content["camera"] == "overhead"
            assert "data_base64" not in res.structured_content
            images = [c for c in res.content if getattr(c, "type", None) == "image"]
            assert len(images) == 1
            assert images[0].mime_type == "image/png"
            assert len(images[0].data) > 40

    offline = MockBackend(disruptions=DisruptionConfig(camera_offline=True))
    with ephemeral_mcp_http_server(offline, profile="observe", approval_mode="deny") as (url, _):
        async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            res = await session.call_tool("camera_snapshot", {"camera": "wrist_1"})
            assert res.is_error is True
            assert res.structured_content["ok"] is False


@pytest.mark.needs_sim2
async def test_sim2_backend_over_mcp_runs_real_scenario_and_reports_me_breach():
    backend = Sim2Backend(
        repo_root=REPO_ROOT,
        disruptions=DisruptionConfig(tool_slip_mm=1.8, command_delay_s=0.15),
    )
    with ephemeral_mcp_http_server(backend, profile="sim", approval_mode="auto") as (url, _):
        async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.call_tool("sim_list_scenarios", {"query": "bottle", "limit": 5})
            assert listed.structured_content["ok"] is True
            assert listed.structured_content["count"] >= 1

            run = await session.call_tool("sim_run_scenario", {"scenario": "forearm-triskele-cut-still"})
            payload = run.structured_content
            assert payload["ok"] is False
            assert payload["metrics"]["passed_safety"] is False
            assert "combined_M_E_depth_clearance_breach" in payload["metrics"]["safety_breaches"]


async def test_rig_power_sleep_and_wake_round_trip_over_streamable_http():
    backend = MockBackend()
    with ephemeral_mcp_http_server(backend, profile="station", approval_mode="auto") as (url, _):
        async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            st = await session.call_tool("rig_power", {"action": "status"})
            assert st.structured_content["ok"] is True and st.structured_content["status"] == "awake"

            slept = await session.call_tool("rig_power", {"action": "sleep"})
            assert slept.structured_content["ok"] is True and slept.structured_content["rig_asleep"] is True
            assert backend.rig_asleep is True

            woke = await session.call_tool("rig_power", {"action": "wake"})
            assert woke.structured_content["ok"] is True and woke.structured_content["rig_asleep"] is False
            assert backend.rig_asleep is False


async def test_body_site_setup_index_resource_and_routes():
    import urllib.request

    backend = MockBackend()
    with ephemeral_mcp_http_server(backend, profile="observe", approval_mode="auto") as (url, _):
        base = url.rsplit("/mcp", 1)[0]
        with urllib.request.urlopen(f"{base}/api/site-setup") as resp:
            listing = json.loads(resp.read().decode("utf-8"))
        assert listing["site_count"] == 40
        assert "knee" in listing["site_ids"]

        with urllib.request.urlopen(f"{base}/api/site-setup/knee") as resp:
            knee = json.loads(resp.read().decode("utf-8"))
        assert knee["site_id"] == "knee" and knee["recommended_pose"]

        async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            res = await session.read_resource("tatbot://body-sites/setup-index")
            doc = json.loads(res.contents[0].text)
            assert doc["site_count"] == 40


async def test_a_closeup_of_the_drawing_is_gated_as_the_arm_moves_and_passive_cameras_are_not():
    for mode, ok in (("deny", False), ("auto", True)):
        with ephemeral_mcp_http_server(MockBackend(), profile="station", approval_mode=mode) as (url, bundle):
            async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                res = await session.call_tool("camera_snapshot", {"camera": "drawing"})
                assert res.structured_content["ok"] is ok and res.structured_content["camera"] == "drawing"
                assert len([c for c in res.content if c.type == "image"]) == int(ok)
                assert (await session.call_tool("camera_snapshot", {"camera": "overhead"})).structured_content["ok"]
                assert len(bundle.approval.records) == 1
