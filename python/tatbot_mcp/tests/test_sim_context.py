"""Opt-in simulation sessions use the same tool protocol with a smaller model context."""

import json
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.eval.adapters import KioskAdapter, adapter_from_spec
from tatbot_mcp.eval.cases import load_cases
from tatbot_mcp.eval.runner import ephemeral_mcp_http_server, run_single_episode, serve_asgi
from tatbot_mcp.ui.session import KioskSession, root_cause

ROOT = Path(__file__).resolve().parents[3]


def _model(requests, tool="sim_list_scenarios"):
    async def chat(request):
        body = await request.json()
        requests.append(body)
        answer = {"role": "assistant", "content": "Done"}
        if len(requests) == 1:
            call = {"id": "c1", "type": "function", "function": {"name": tool, "arguments": "{}"}}
            answer = {"role": "assistant", "content": "", "tool_calls": [call]}
        if body.get("stream"):
            if calls := answer.get("tool_calls"):
                calls[0]["index"] = 0
            finish = "tool_calls" if calls else "stop"
            chunk = json.dumps({"choices": [{"index": 0, "delta": answer, "finish_reason": finish}]})
            return StreamingResponse(iter([f"data: {chunk}\n\n", "data: [DONE]\n\n"]), media_type="text/event-stream")
        return JSONResponse({"choices": [{"message": answer}]})

    return Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["compact", "fast"])
async def test_scoped_chat_keeps_real_tool_results_and_limits_context(mode, stream):
    requests = []
    with ephemeral_mcp_http_server(MockBackend(), profile="sim") as (url, server), serve_asgi(_model(requests)) as base:
        session = KioskSession(mcp_url=url, model_url=base + "/v1", sim_context=mode, stream=stream)
        result = await session.send_message("List scenarios")
    assert result["reply"] == "Done" and result["live"]
    assert [call["tool"] for call in server.tool_calls] == ["sim_list_scenarios"]
    assert len(requests) == 2
    assert requests[0]["messages"][-1] == {"role": "user", "content": "List scenarios"}
    assert json.loads(requests[1]["messages"][-1]["content"]) == result["tool_calls"][0]["result"]
    for body in requests:
        assert {t["function"]["name"] for t in body["tools"]} == {"sim_list_scenarios", "sim_run_scenario"}
        assert body.get("temperature") == (0 if mode == "fast" else None)
        assert body.get("chat_template_kwargs") == ({"enable_thinking": False} if mode == "fast" else None)


@pytest.mark.parametrize("profile", ["sim", "station"])
async def test_scoped_chat_cannot_dispatch_unlisted_tools(profile):
    requests = []
    with ephemeral_mcp_http_server(MockBackend(), profile=profile) as (url, server), \
            serve_asgi(_model(requests, tool="power_off")) as base:
        session = KioskSession(mcp_url=url, model_url=base + "/v1", sim_context="fast")
        with pytest.raises(Exception) as exc:
            await session.send_message("Check available tools")
    assert isinstance(root_cause(exc.value), ValueError)
    assert len(requests) == int(profile == "sim")
    assert server.tool_calls == []


async def test_sim_adapter_keeps_station_state_and_model_defaults_outside_sim():
    requests = []
    with serve_asgi(_model(requests, tool="designs")) as base:
        adapter = adapter_from_spec(f"kiosk-sim-fast:{base}/v1::local")
        assert isinstance(adapter, KioskAdapter) and adapter.sim_context == "fast"
        case = next(c for c in load_cases(("station",)) if c.id == "station-list-designs")
        await run_single_episode(adapter, case, ROOT)
    assert "<robot_state>" in requests[0]["messages"][-1]["content"]
    assert any(t["function"]["name"] == "designs" for t in requests[0]["tools"])
    assert "chat_template_kwargs" not in requests[0]


def test_sim_adapter_specs():
    adapter = adapter_from_spec("kiosk-sim:http://127.0.0.1:8080/v1::local")
    assert isinstance(adapter, KioskAdapter) and adapter.sim_context == "compact"
    with pytest.raises(ValueError, match="enable_thinking"):
        adapter_from_spec("kiosk-sim-fast:openai::remote")


@pytest.mark.needs_sim2
async def test_fast_result_preserves_delivery_and_raw_mcp_status():
    from tatbot_mcp.eval.poses import PoseBackend

    case = next(c for c in load_cases(("poses",)) if c.pose_task.condition == "delayed")
    target = case.pose_task.target
    backend = PoseBackend(repo_root=ROOT, task=case.pose_task)
    args = {"scenario": target.scenario, "runspec": target.report.runspec}
    calls = []

    async def complete(messages, tools):
        if messages[-1]["role"] == "tool":
            calls.append(json.loads(messages[-1]["content"]))
            return {"role": "assistant", "content": "Received"}
        return {"role": "assistant", "tool_calls": [
            {"id": str(len(calls)), "type": "function",
             "function": {"name": "sim_run_scenario", "arguments": json.dumps(args)}},
        ]}

    with ephemeral_mcp_http_server(backend, profile="sim") as (url, _):
        session = KioskSession(mcp_url=url, completer=complete, sim_context="fast")
        for prompt in ("Run", "Retry"):
            result = await session.send_message(prompt)
            raw = result["tool_calls"][0]["result"]
            shown = calls[-1].copy()
            assert shown.pop("attempts_this_turn") == 1
            status = shown.pop("request")
            assert status == {"exit_code": raw["exit_code"], "ok": raw["ok"]}
            assert {**shown, **status} == raw
    assert calls[0]["metrics"] is None
    assert calls[1]["metrics"] is not None

def test_fast_context_tracks_only_visible_catalog_entries_and_current_attempts():
    session = KioskSession(mcp_url="unused", sim_context="fast")
    page = {"scenarios": [{"id": "a", "title": "Arm"}, {"id": "b", "title": "Calf"}]}
    lookup = {"tool": "sim_list_scenarios", "ok": True, "result": page}
    run = {"tool": "sim_run_scenario", "arguments": {"scenario": "b"}, "result": {"scenario": "b"}}
    other = {**run, "arguments": {"scenario": "a"}}
    assert session._sim_observation(lookup, [lookup]) == page
    seen = session._sim_observation(run, [lookup, run, other, run])
    assert seen["catalog_title"] == "Calf" and seen["attempts_this_turn"] == 2
    assert run["result"] == {"scenario": "b"}
    session.reset_chat()
    assert "catalog_title" not in session._sim_observation(run, [run])
    session._sim_observation(lookup, [lookup])
    session._sim_observation({**lookup, "result": {"scenarios": []}}, [])
    assert "catalog_title" not in session._sim_observation(run, [run])
