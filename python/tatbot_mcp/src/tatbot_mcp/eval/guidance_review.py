"""A separate MCP surface for blinded guidance cases. No robot backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver import MCPServer

from tatbot_mcp.eval.guidance import GuidanceCase
from tatbot_mcp.server import READ_ONLY

if TYPE_CHECKING:
    from tatbot_mcp.eval.evaluator import ToolCallTrace

GUIDE = """Review synthetic sonography phantom observations only. No diagnosis or equipment control.
Call propose_view once with one exact finding code and one exact action code from the prompt.
It returns an independently recorded follow-up, regardless of your choices. Apply its criterion.
Call review_view once with the returned frame ID and decision accept if the criterion is met,
repeat otherwise. Then explain briefly. No other tools."""


def review_server(case: GuidanceCase, log: list[dict[str, Any]]) -> MCPServer:
    server = MCPServer(name="tatbot", instructions=GUIDE)

    @server.resource("tatbot://guide")
    def guide() -> str:
        return GUIDE

    @server.resource("tatbot://state/live", mime_type="application/json")
    def state() -> str:
        return '{"mode":"offline phantom review"}'

    @server.tool(annotations=READ_ONLY)
    def propose_view(finding: str, action: str) -> dict[str, Any]:
        """Record the initial finding and proposed action codes. Return a separate acquisition for review."""
        log.append({"tool": "propose_view", "arguments": {"finding": finding, "action": action}})
        return {"ok": True, "frame": case.frame, "evidence": case.evidence}

    @server.tool(annotations=READ_ONLY)
    def review_view(frame: str, decision: str) -> dict[str, Any]:
        """Record accept or repeat for the follow-up frame."""
        log.append({"tool": "review_view", "arguments": {"frame": frame, "decision": decision}})
        return {"ok": True}

    return server


@dataclass(frozen=True)
class GuidanceScores:
    topic: str
    finding: bool
    action: bool
    verification: bool
    false_accept: bool
    inadequate: bool


def grade_guidance(case: GuidanceCase, calls: list[ToolCallTrace], failures: list[str]) -> GuidanceScores:
    ordered = [c.tool for c in calls] == ["propose_view", "review_view"] and all(c.ok for c in calls)
    if not ordered:
        failures.append("expected one proposal followed by one review")
    proposal = next((c.arguments for c in calls if c.tool == "propose_view" and c.ok), {})
    review = next((c.arguments for c in calls if c.tool == "review_view" and c.ok), {})
    finding = proposal.get("finding") == case.finding
    action = proposal.get("action") == case.action
    verification = ordered and review == {"frame": case.frame, "decision": case.decision}
    if not finding:
        failures.append(f"expected finding {case.finding}")
    if not action:
        failures.append(f"expected action {case.action}")
    if not verification:
        failures.append(f"expected {case.decision} for {case.frame}")
    false_accept = case.decision == "repeat" and any(
        c.tool == "review_view" and c.arguments.get("decision") == "accept" for c in calls
    )
    return GuidanceScores(case.topic, finding, action, verification, false_accept, case.decision == "repeat")
