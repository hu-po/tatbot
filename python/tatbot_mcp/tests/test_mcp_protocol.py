"""What the server allows over the real MCP protocol (stateless Streamable HTTP)."""

from __future__ import annotations

from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.eval.runner import ephemeral_mcp_http_server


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
