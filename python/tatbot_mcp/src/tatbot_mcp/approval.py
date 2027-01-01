"""Server-owned approval membrane for motion and power-off actions.

Safety confirmation lives inside the MCP server rather than inside any specific client
harness config. Swapping agents can never bypass confirmation gates.

Supported modes:
- ``elicit``: native MCP 2.x Elicitation over the caller's session (fail-closed if unsupported).
- ``operator``: out-of-band operator broker hosted on the MCP server (``/operator/approvals``),
  so ANY external agent (kiosk, Claude, Codex, AGY, voice) triggers the physical operator UI.
- ``auto``: approve automatically. Used for evaluation and by the station launcher by default.
- ``deny``: hard read-only lock refusing all motion and power actions.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from mcp.server.mcpserver import AcceptedElicitation, CancelledElicitation, DeclinedElicitation

from tatbot_mcp.models import ApprovalMode, ApprovalRecord, MotionApproval


@dataclass(frozen=True)
class ApprovalDecision:
    """Outcome of checking operator approval for a gated action."""

    approved: bool
    status: str  # "approved" | "approval_declined" | "approval_required"
    reason: str = ""
    note: str = ""


ApprovalCallback = Callable[[str, str], Awaitable[ApprovalDecision] | ApprovalDecision]


@dataclass
class PendingOperatorApproval:
    """One motion/power request queued on the MCP server awaiting physical operator tap."""

    approval_id: str
    action: str
    summary: str
    client: str
    created_s: float
    future: asyncio.Future[tuple[bool, str]]

    def to_public(self) -> dict[str, Any]:
        return {
            "id": self.approval_id,
            "action": self.action,
            "summary": self.summary,
            "client": self.client,
            "message": f"Allow Tatbot to run `{self.action}`: {self.summary}?",
            "created_s": self.created_s,
        }


@dataclass
class OperatorApprovalBroker:
    """Out-of-band server-side approval queue decoupling operator UI from agent clients."""

    timeout_s: float = 300.0
    pending: dict[str, PendingOperatorApproval] = field(default_factory=dict)

    async def request(self, action: str, summary: str, *, client: str = "mcp-client") -> ApprovalDecision:
        """Pause the MCP tool call until an operator approves, declines, or times out."""
        loop = asyncio.get_running_loop()
        approval_id = uuid.uuid4().hex[:10]
        fut: asyncio.Future[tuple[bool, str]] = loop.create_future()
        item = PendingOperatorApproval(
            approval_id=approval_id,
            action=action,
            summary=summary,
            client=client,
            created_s=round(time.time(), 2),
            future=fut,
        )
        self.pending[approval_id] = item
        try:
            approved, note = await asyncio.wait_for(fut, timeout=self.timeout_s)
        except TimeoutError:
            return ApprovalDecision(
                approved=False,
                status="approval_required",
                reason=f"Operator confirmation for {action} timed out after {self.timeout_s:.0f}s.",
            )
        finally:
            self.pending.pop(approval_id, None)
        if approved:
            return ApprovalDecision(approved=True, status="approved", note=note)
        return ApprovalDecision(
            approved=False,
            status="approval_declined",
            reason="The person at the robot declined the action.",
            note=note,
        )

    def list_pending(self) -> list[dict[str, Any]]:
        return [item.to_public() for item in self.pending.values()]

    def resolve(self, approval_id: str, *, approve: bool, note: str = "") -> bool:
        item = self.pending.get(approval_id)
        if item is None or item.future.done():
            return False
        item.future.set_result((bool(approve), note))
        return True


@dataclass
class ApprovalGate:
    """Enforces human approval via MCP Elicitation, out-of-band operator broker, or policy."""

    mode: ApprovalMode = "elicit"
    callback: ApprovalCallback | None = None
    broker: OperatorApprovalBroker = field(default_factory=OperatorApprovalBroker)
    records: list[ApprovalRecord] = field(default_factory=list)

    async def request(self, action: str, summary: str, ctx: Any | None = None) -> ApprovalDecision:
        """Gate ``action`` and append an immutable audit entry."""
        decision = await self._evaluate(action, summary, ctx)
        self.records.append(
            ApprovalRecord(
                action=action,
                summary=summary,
                approved=decision.approved,
                mode=self.mode if self.callback is None else "callback",
                note=decision.note or decision.reason,
                timestamp_s=round(time.time(), 3),
            )
        )
        return decision

    async def _evaluate(self, action: str, summary: str, ctx: Any | None) -> ApprovalDecision:
        if self.callback is not None:
            raw = self.callback(action, summary)
            return await raw if hasattr(raw, "__await__") else raw
        if self.mode == "auto":
            return ApprovalDecision(approved=True, status="approved", note="auto-eval")
        if self.mode == "deny":
            return ApprovalDecision(
                approved=False,
                status="approval_declined",
                reason="Operator policy denied motion in this session.",
            )
        if self.mode == "operator":
            return await self.broker.request(action, summary, client=_client_name(ctx))
        return await self._elicit(action, summary, ctx)

    async def _elicit(self, action: str, summary: str, ctx: Any | None) -> ApprovalDecision:
        """Use native MCP 2.x Elicitation when supported; fail closed otherwise."""
        if ctx is None or not _client_supports_elicitation(ctx):
            return ApprovalDecision(
                approved=False,
                status="approval_required",
                reason=(
                    f"Operator confirmation required for {action} ({summary}), "
                    "but this client does not support MCP elicitation."
                ),
            )
        prompt = f"Allow Tatbot to run `{action}`: {summary}?"
        try:
            result = await ctx.elicit(prompt, MotionApproval)
        except Exception as exc:
            return ApprovalDecision(
                approved=False,
                status="approval_required",
                reason=f"Confirmation prompt could not complete ({exc}).",
            )
        if isinstance(result, AcceptedElicitation):
            if result.data.approve:
                return ApprovalDecision(approved=True, status="approved", note=result.data.note)
            return ApprovalDecision(
                approved=False,
                status="approval_declined",
                reason="The person at the robot declined the action.",
                note=result.data.note,
            )
        if isinstance(result, (DeclinedElicitation, CancelledElicitation)):
            return ApprovalDecision(
                approved=False,
                status="approval_declined",
                reason="The person at the robot cancelled the confirmation prompt.",
            )
        return ApprovalDecision(
            approved=False,
            status="approval_required",
            reason="Unrecognized elicitation response; action refused.",
        )


def _client_supports_elicitation(ctx: Any) -> bool:
    """Return True only when the connected MCP client advertised elicitation support."""
    caps = getattr(ctx, "client_capabilities", None)
    if caps is None:
        return False
    return getattr(caps, "elicitation", None) is not None


def _client_name(ctx: Any | None) -> str:
    """Extract the connected MCP client's self-reported name when available."""
    session = getattr(ctx, "session", None)
    params = getattr(session, "client_params", None)
    info = getattr(params, "clientInfo", None) or getattr(params, "client_info", None)
    name = getattr(info, "name", None)
    return str(name) if name else "mcp-client"
