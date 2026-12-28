"""Contract and anti-bloat tests for Tatbot MCP schemas, guide, and approval policy."""

from __future__ import annotations

from pathlib import Path

import pytest
from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.real import RealBackend
from tatbot_mcp.backends.sim2 import Sim2Backend
from tatbot_mcp.guide import build_interface_guide
from tatbot_mcp.server import build_mcp_server, inspect_schema_budget

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_anti_bloat_schema_budgets():
    obs = inspect_schema_budget(build_mcp_server(MockBackend(), profile="observe"))
    assert obs["tool_count"] == 4
    assert obs["est_schema_tokens"] < 700

    sta = inspect_schema_budget(build_mcp_server(MockBackend(), profile="station"))
    assert sta["tool_count"] <= 14
    assert sta["est_schema_tokens"] < 2200

    sim = inspect_schema_budget(build_mcp_server(Sim2Backend(repo_root=REPO_ROOT), profile="sim"))
    assert sim["tool_count"] == 16
    assert sim["est_schema_tokens"] < 2700


def test_sim_profile_forbidden_on_real_backend():
    real = RealBackend(repo_root=REPO_ROOT)
    with pytest.raises(ValueError, match="forbidden on the real hardware backend"):
        build_mcp_server(real, profile="sim")


def test_interface_guide_is_model_and_host_agnostic():
    for profile in ("observe", "station", "sim"):
        text = build_interface_guide(profile).lower()  # type: ignore[arg-type]
        for forbidden in ("qwen", "inkling", "claude", "gpt-", "gemini", "opencode"):
            assert forbidden not in text, f"Guide leaked model/harness name: {forbidden}"


async def test_approval_gate_fails_closed_without_elicitation_capability():
    gate = ApprovalGate(mode="elicit")
    decision = await gate.request("draw", "lettering-top", ctx=None)
    assert not decision.approved
    assert decision.status == "approval_required"
    assert len(gate.records) == 1
    assert gate.records[0].approved is False


async def test_approval_gate_deny_and_auto_audit_records():
    deny_gate = ApprovalGate(mode="deny")
    res_deny = await deny_gate.request("power_off", "shutdown")
    assert not res_deny.approved
    assert res_deny.status == "approval_declined"

    auto_gate = ApprovalGate(mode="auto")
    res_auto = await auto_gate.request("draw", "lettering-top")
    assert res_auto.approved
    assert len(auto_gate.records) == 1
    assert auto_gate.records[0].action == "draw"


def test_kiosk_default_and_explicit_model():
    from tatbot_mcp.__main__ import build_parser
    from tatbot_mcp.ui.session import KioskSession

    parser = build_parser()
    assert parser.parse_args(["ui"]).model == KioskSession("http://localhost/mcp").model == "qwen4-35b-a3b"
    assert parser.parse_args(["ui", "--model", "custom"]).model == "custom"
