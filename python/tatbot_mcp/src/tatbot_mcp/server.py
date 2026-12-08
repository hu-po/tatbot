"""Modern MCP 2.x server for Tatbot (Streamable HTTP + stdio, Tasks, Elicitation, multimodal snapshots).

Anti-bloat guarantees:
- ``observe`` profile: 4 read-only tools (including multimodal ``camera_snapshot``).
- ``station`` profile: 12 compact, intent-driven tools (~1.2k schema tokens total).
- ``sim`` profile: adds 2 simulation tools; architecture-blocked on ``backend=real``.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from starlette.requests import Request
from starlette.responses import JSONResponse

from tatbot_mcp import __version__
from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backend import RobotBackend
from tatbot_mcp.guide import build_interface_guide
from tatbot_mcp.models import (
    CalibrateResult,
    CameraKind,
    DesignsResult,
    DrawResult,
    MakeDesignResult,
    MilestoneResult,
    PaletteResult,
    PowerOffResult,
    ProfileKind,
    RigPowerAction,
    RigPowerResult,
    RobotStateResult,
    SimRunResult,
    SimScenariosResult,
    StopOrLandResult,
    TaskStatusResult,
)

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
MUTATING = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False)

CALIBRATE_STEPS = Literal["register", "overhead", "station", "height", "gauge", "page"]


@dataclass
class TatbotMCPBundle:
    """Bundled MCPServer, backend, approval gate, and server-side tool call log."""

    server: MCPServer
    backend: RobotBackend
    approval: ApprovalGate
    profile: ProfileKind
    tool_calls: list[dict[str, Any]]


def _record_call(log: list[dict[str, Any]], tool: str, args: dict[str, Any], result: Any) -> Any:
    log.append(
        {
            "tool": tool,
            "arguments": args,
            "ok": bool(getattr(result, "ok", True)),
            "exit_code": int(getattr(result, "exit_code", 0) or 0),
            "status": str(getattr(result, "status", "") or ""),
        }
    )
    return result


def build_mcp_server(
    backend: RobotBackend,
    *,
    profile: ProfileKind = "station",
    approval: ApprovalGate | None = None,
) -> TatbotMCPBundle:
    """Construct a modern MCP 2.x server bound to ``backend`` and ``profile``."""
    if profile == "sim" and backend.kind == "real":
        raise ValueError("The 'sim' capability profile is forbidden on the real hardware backend.")
    backend.profile = profile
    gate = approval if approval is not None else ApprovalGate(mode="elicit")
    tool_calls: list[dict[str, Any]] = []
    server = MCPServer(
        name="tatbot",
        title="Tatbot Robot MCP Server",
        description="Compact, safety-gated MCP interface for Tatbot robot operations and simulation.",
        instructions=build_interface_guide(profile),
        version=__version__,
    )
    _register_resources(server, backend, profile)
    _register_operator_routes(server, backend, gate, profile)
    _register_observe_tools(server, backend, tool_calls)
    if profile in ("station", "sim"):
        _register_station_tools(server, backend, gate, tool_calls)
    if profile == "sim":
        _register_sim_tools(server, backend, tool_calls)
    return TatbotMCPBundle(server=server, backend=backend, approval=gate, profile=profile, tool_calls=tool_calls)


def _register_resources(server: MCPServer, backend: RobotBackend, profile: ProfileKind) -> None:
    @server.resource("tatbot://guide", name="interface_guide", description="Shared model-agnostic operator guide", mime_type="text/markdown")
    def read_guide() -> str:
        return build_interface_guide(profile)

    @server.resource("tatbot://state/live", name="live_state", description="Canonical live robot and task state", mime_type="application/json")
    def read_live_state() -> str:
        return backend.live_state().model_dump_json(indent=2)

    @server.resource("tatbot://profile", name="active_profile", description="Active capability profile and backend type", mime_type="application/json")
    def read_profile() -> str:
        return json.dumps({"version": __version__, "profile": profile, "backend": backend.kind}, indent=2)


def _register_operator_routes(
    server: MCPServer,
    backend: RobotBackend,
    gate: ApprovalGate,
    profile: ProfileKind,
) -> None:
    """Mount localhost health & out-of-band operator approval routes alongside ``/mcp``."""

    @server.custom_route("/health", methods=["GET"])
    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "ok": True,
                "version": __version__,
                "backend": backend.kind,
                "profile": profile,
                "approval": gate.mode,
                "pending_approvals": len(gate.broker.pending),
            }
        )

    @server.custom_route("/operator/approvals", methods=["GET"])
    async def list_approvals(_request: Request) -> JSONResponse:
        return JSONResponse({"pending": gate.broker.list_pending()})

    @server.custom_route("/operator/approvals/{approval_id}", methods=["POST"])
    async def decide_approval(request: Request) -> JSONResponse:
        approval_id = request.path_params["approval_id"]
        body = await request.json()
        approve = bool(body.get("approve", False))
        note = str(body.get("note") or "")
        ok = gate.broker.resolve(approval_id, approve=approve, note=note)
        return JSONResponse({"ok": ok, "id": approval_id, "approved": approve}, status_code=200 if ok else 404)


def _register_observe_tools(server: MCPServer, backend: RobotBackend, log: list[dict[str, Any]]) -> None:
    @server.tool(
        name="robot_state",
        description="Read arm/e-stop/constellation/run state ('summary'), full hardware check ('hardware'), or 5s constellation page track ('page'). Moves nothing.",
        annotations=READ_ONLY,
        structured_output=True,
    )
    def robot_state(detail: Literal["summary", "hardware", "page"] = "summary") -> RobotStateResult:
        return _record_call(log, "robot_state", {"detail": detail}, backend.robot_state(detail=detail))

    @server.tool(
        name="camera_snapshot",
        description="Capture one passive camera image ('overhead', 'wrist_1', or 'wrist_2') for visual inspection. Moves nothing.",
        annotations=READ_ONLY,
    )
    def camera_snapshot(camera: CameraKind = "overhead", max_width: int = 768) -> CallToolResult:
        meta, raw = backend.camera_snapshot(camera=camera, max_width=max_width)
        _record_call(log, "camera_snapshot", {"camera": camera, "max_width": max_width}, meta)
        content: list[TextContent | ImageContent] = [TextContent(type="text", text=meta.model_dump_json())]
        if meta.ok and raw:
            b64 = base64.b64encode(raw).decode("ascii")
            content.append(ImageContent(type="image", data=b64, mime_type=meta.mime_type))
        return CallToolResult(content=content, structured_content=meta.model_dump(), is_error=not meta.ok)

    @server.tool(
        name="designs",
        description="List available event and generated designs ('list'), or preview a named design on screen ('show').",
        annotations=READ_ONLY,
        structured_output=True,
    )
    def designs(action: Literal["list", "show"] = "list", design: str | None = None) -> DesignsResult:
        return _record_call(log, "designs", {"action": action, "design": design}, backend.designs(action=action, design=design))

    @server.tool(
        name="task_status",
        description="Read durable status of active draw/calibration tasks and unread robot events since events_since.",
        annotations=READ_ONLY,
        structured_output=True,
    )
    def task_status(events_since: int = 0) -> TaskStatusResult:
        return _record_call(log, "task_status", {"events_since": events_since}, backend.task_status(events_since=events_since))


def _register_station_tools(
    server: MCPServer,
    backend: RobotBackend,
    gate: ApprovalGate,
    log: list[dict[str, Any]],
) -> None:
    _register_design_and_palette_tools(server, backend, log)
    _register_motion_tools(server, backend, gate, log)


def _register_design_and_palette_tools(
    server: MCPServer,
    backend: RobotBackend,
    log: list[dict[str, Any]],
) -> None:
    @server.tool(
        name="make_design",
        description="Generate a new tattoo design from a short subject description (20-60 mm; colour=True uses palette inks).",
        annotations=MUTATING,
        structured_output=True,
    )
    def make_design(subject: str, size_mm: int = 35, colour: bool = False) -> MakeDesignResult:
        res = backend.make_design(subject=subject, size_mm=size_mm, colour=colour)
        return _record_call(log, "make_design", {"subject": subject, "size_mm": size_mm, "colour": colour}, res)

    @server.tool(
        name="palette",
        description="Read palette ink caps (no args) or update changed caps (e.g. assignments='water=CUP black=L2 red=M2@6', drop='S1').",
        annotations=MUTATING,
        structured_output=True,
    )
    def palette(assignments: str | None = None, drop: str | None = None) -> PaletteResult:
        res = backend.palette(assignments=assignments, drop=drop)
        return _record_call(log, "palette", {"assignments": assignments, "drop": drop}, res)

    @server.tool(
        name="milestone",
        description="Record a setup/demo timing milestone (name, optional note, optional HH:MM at) or show timeline with no name.",
        annotations=MUTATING,
        structured_output=True,
    )
    def milestone(name: str | None = None, note: str | None = None, at: str | None = None) -> MilestoneResult:
        res = backend.milestone(name=name, note=note, at=at)
        return _record_call(log, "milestone", {"name": name, "note": note, "at": at}, res)


def _register_motion_tools(
    server: MCPServer,
    backend: RobotBackend,
    gate: ApprovalGate,
    log: list[dict[str, Any]],
) -> None:
    _register_draw_and_stop_tools(server, backend, gate, log)
    _register_calibrate_and_power_tools(server, backend, gate, log)


def _register_draw_and_stop_tools(
    server: MCPServer,
    backend: RobotBackend,
    gate: ApprovalGate,
    log: list[dict[str, Any]],
) -> None:
    @server.tool(
        name="draw",
        description="Start, rehearse (in_air=True, optional dry_dips='L1'), or resume (resume=True, optional from_stroke) a drawing. Requires operator approval.",
        annotations=MUTATING,
        structured_output=True,
    )
    async def draw(
        design: str | None = None,
        in_air: bool = False,
        dry_dips: str | None = None,
        long_ok: bool = False,
        resume: bool = False,
        from_stroke: str | None = None,
        ctx: Context | None = None,
    ) -> DrawResult:
        args = {
            "design": design,
            "in_air": in_air,
            "dry_dips": dry_dips,
            "long_ok": long_ok,
            "resume": resume,
            "from_stroke": from_stroke,
        }
        early, summary = backend.prepare_draw(
            design, in_air=in_air, dry_dips=dry_dips, long_ok=long_ok, resume=resume, from_stroke=from_stroke
        )
        if early is not None:
            return _record_call(log, "draw", args, early)
        decision = await gate.request("draw", summary, ctx)
        if not decision.approved:
            refused = DrawResult(ok=False, status=decision.status, design=design, message=decision.reason, exit_code=3)  # type: ignore[arg-type]
            return _record_call(log, "draw", args, refused)
        res = backend.execute_draw(
            design, in_air=in_air, dry_dips=dry_dips, long_ok=long_ok, resume=resume, from_stroke=from_stroke
        )
        return _record_call(log, "draw", args, res)

    @server.tool(
        name="stop_or_land",
        description="Immediately stop an active drawing (lifts & lands), or land an awake/held arm (requires approval).",
        annotations=MUTATING,
        structured_output=True,
    )
    async def stop_or_land(ctx: Context | None = None) -> StopOrLandResult:
        early, needs_approval, summary = backend.prepare_stop_or_land()
        if early is not None:
            return _record_call(log, "stop_or_land", {}, early)
        if needs_approval:
            decision = await gate.request("land", summary, ctx)
            if not decision.approved:
                refused = StopOrLandResult(ok=False, status=decision.status, message=decision.reason, exit_code=3)  # type: ignore[arg-type]
                return _record_call(log, "stop_or_land", {}, refused)
        return _record_call(log, "stop_or_land", {}, backend.execute_stop_or_land(land=needs_approval))


def _register_calibrate_and_power_tools(
    server: MCPServer,
    backend: RobotBackend,
    gate: ApprovalGate,
    log: list[dict[str, Any]],
) -> None:
    @server.tool(
        name="calibrate",
        description="Run full rig calibration (~45 min) or resume from a failed step. Requires operator approval.",
        annotations=MUTATING,
        structured_output=True,
    )
    async def calibrate(resume_from: CALIBRATE_STEPS | None = None, ctx: Context | None = None) -> CalibrateResult:
        label = f"resume calibration from {resume_from}" if resume_from else "full calibration (~45 min)"
        decision = await gate.request("calibrate", label, ctx)
        if not decision.approved:
            refused = CalibrateResult(
                ok=False,
                status=decision.status,  # type: ignore[arg-type]
                resume_from=resume_from,
                message=decision.reason,
                exit_code=3,
            )
            return _record_call(log, "calibrate", {"resume_from": resume_from}, refused)
        return _record_call(log, "calibrate", {"resume_from": resume_from}, backend.execute_calibrate(resume_from=resume_from))

    @server.tool(
        name="rig_power",
        description=(
            "Check rig power state ('status'), sleep camera/tracker services and demo window for idle/overnight "
            "('sleep'), or wake them back up ('wake'). Never moves the arm or cuts power; MCP stays online."
        ),
        annotations=MUTATING,
        structured_output=True,
    )
    async def rig_power(action: RigPowerAction = "status", ctx: Context | None = None) -> RigPowerResult:
        if action in ("sleep", "wake"):
            decision = await gate.request("rig_power", f"{action} rig camera/tracker services and demo window", ctx)
            if not decision.approved:
                refused = RigPowerResult(
                    ok=False,
                    action=action,
                    status=decision.status,  # type: ignore[arg-type]
                    message=decision.reason,
                    exit_code=3,
                )
                return _record_call(log, "rig_power", {"action": action}, refused)
        return _record_call(log, "rig_power", {"action": action}, backend.rig_power(action=action))

    @server.tool(
        name="power_off",
        description="Land arm, stop drawing stack, and power off rig computers. Destructive; requires operator approval.",
        annotations=DESTRUCTIVE,
        structured_output=True,
    )
    async def power_off(ctx: Context | None = None) -> PowerOffResult:
        decision = await gate.request("power_off", "land arm and power off all rig computers", ctx)
        if not decision.approved:
            refused = PowerOffResult(ok=False, status=decision.status, message=decision.reason, exit_code=3)  # type: ignore[arg-type]
            return _record_call(log, "power_off", {}, refused)
        return _record_call(log, "power_off", {}, backend.execute_power_off())


def _register_sim_tools(server: MCPServer, backend: RobotBackend, log: list[dict[str, Any]]) -> None:
    @server.tool(
        name="sim_list_scenarios",
        description="List available sim2 scenarios (optional substring query, limit).",
        annotations=READ_ONLY,
        structured_output=True,
    )
    def sim_list_scenarios(query: str | None = None, limit: int = 25) -> SimScenariosResult:
        res = backend.sim_list_scenarios(query=query, limit=limit)
        return _record_call(log, "sim_list_scenarios", {"query": query, "limit": limit}, res)

    @server.tool(
        name="sim_run_scenario",
        description="Run a sim2 scenario and return Tatbot's four unbundled objectives (Time, Accuracy, Robustness, Safety).",
        annotations=MUTATING,
        structured_output=True,
    )
    def sim_run_scenario(
        scenario: str,
        runspec: str = "acceptance",
        seed: int | None = None,
        driver: Literal["batch", "ros"] = "batch",
    ) -> SimRunResult:
        res = backend.sim_run_scenario(scenario=scenario, runspec=runspec, seed=seed, driver=driver)
        return _record_call(log, "sim_run_scenario", {"scenario": scenario, "runspec": runspec, "seed": seed, "driver": driver}, res)


def inspect_schema_budget(bundle: TatbotMCPBundle) -> dict[str, Any]:
    """Measure tool count, exact serialized JSON bytes, and approximate schema token cost."""
    tools = bundle.server._tool_manager.list_tools()  # noqa: SLF001
    specs = [
        {
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters,
        }
        for t in tools
    ]
    serialized = json.dumps(specs, sort_keys=True)
    return {
        "profile": bundle.profile,
        "backend": bundle.backend.kind,
        "tool_count": len(specs),
        "tools": [s["name"] for s in specs],
        "schema_bytes": len(serialized.encode("utf-8")),
        "est_schema_tokens": round(len(serialized) / 4),
    }
