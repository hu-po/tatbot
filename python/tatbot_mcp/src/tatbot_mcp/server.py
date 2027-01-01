"""Modern MCP 2.x server for Tatbot (Streamable HTTP + stdio, Tasks, Elicitation, multimodal snapshots).

Anti-bloat guarantees:
- ``observe`` profile: 4 read-only tools (including multimodal ``camera_snapshot``).
- ``station`` profile: 14 compact, intent-driven tools (about 1.8k schema tokens).
- ``sim`` profile: adds 2 simulation tools; architecture-blocked on ``backend=real``.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from pydantic import WithJsonSchema
from starlette.requests import Request
from starlette.responses import JSONResponse

from tatbot_mcp import __version__, calibration
from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backend import (
    RobotBackend,
    closeup_failed,
)
from tatbot_mcp.guide import build_interface_guide
from tatbot_mcp.models import (
    CalibrateAction,
    CalibrateResult,
    CalibrateWhat,
    CameraKind,
    CameraSnapshotResult,
    ConstellationAction,
    ConstellationResult,
    DrawResult,
    LiveState,
    MakeDesignResult,
    MilestoneResult,
    PaletteResult,
    PictureKind,
    PlaceResult,
    PowerOffResult,
    ProfileKind,
    RigPowerAction,
    RigPowerResult,
    RobotEvent,
    RobotStateResult,
    SimRunResult,
    SimScenariosResult,
    StopOrLandResult,
    TaskStatusResult,
    ToolSwapTarget,
    UltrasoundScanAction,
    UltrasoundScanResult,
)
from tatbot_mcp.placement import drawing_places
from tatbot_mcp.scan_desk import ScanDesk
from tatbot_mcp.spots import SPOT_WORDS, SpotWord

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
        instructions=operator_guide(backend, profile),
        version=__version__,
    )
    _register_resources(server, backend, profile)
    _register_operator_routes(server, backend, gate, profile)
    _register_observe_tools(server, backend, tool_calls)
    _register_camera_tool(server, backend, gate, tool_calls, profile)
    if profile in ("station", "sim"):
        desk = ScanDesk(backend, gate)
        _register_screen_routes(server, backend, desk)
        _register_station_tools(server, backend, gate, tool_calls, desk)
    if profile == "sim":
        _register_sim_tools(server, backend, tool_calls)
    return TatbotMCPBundle(server=server, backend=backend, approval=gate, profile=profile, tool_calls=tool_calls)


def _repo_root() -> Any:
    from pathlib import Path

    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config" / "body-site-setup-index.json").is_file():
            return parent
    raise FileNotFoundError("config/body-site-setup-index.json not found")


def _contracts_modules() -> tuple[Any, Any]:
    import sys

    root = _repo_root()
    src = str(root / "python" / "tatbot_contracts" / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from tatbot_contracts import body_sites, surface_task  # type: ignore[import-not-found]

    return body_sites, surface_task


def _load_site_setup_index() -> dict[str, Any]:
    body_sites, _ = _contracts_modules()
    return body_sites.load_site_setup_index(_repo_root())


def _lookup_site_setup(site_id: str) -> dict[str, Any] | None:
    body_sites, _ = _contracts_modules()
    return body_sites.lookup_site_setup(site_id, repo=_repo_root())


def operator_guide(backend: RobotBackend, profile: ProfileKind) -> str:
    return build_interface_guide(profile, getattr(backend, "scan_sites", None))


def _register_resources(server: MCPServer, backend: RobotBackend, profile: ProfileKind) -> None:
    @server.resource("tatbot://guide", name="interface_guide", description="Shared model-agnostic operator guide", mime_type="text/markdown")
    def read_guide() -> str:
        return operator_guide(backend, profile)

    @server.resource("tatbot://state/live", name="live_state", description="Canonical live robot and task state", mime_type="application/json")
    def read_live_state() -> str:
        return backend.live_state().model_dump_json(indent=2)

    @server.resource("tatbot://state/fresh", name="fresh_state",
                     description="The live state read from the arm now, not its last reading (about 5 s)", mime_type="application/json")
    def read_fresh_state() -> str:
        return backend.robot_state().state.model_dump_json(indent=2)

    @server.resource("tatbot://profile", name="active_profile", description="Active capability profile and backend type", mime_type="application/json")
    def read_profile() -> str:
        return json.dumps({"version": __version__, "profile": profile, "backend": backend.kind}, indent=2)

    @server.resource(
        "tatbot://body-sites/setup-index",
        name="body_site_setup_index",
        description="Sim-optimized body-site to resting-pose, camera-pole, and constellation setup index (40 sites)",
        mime_type="application/json",
    )
    def read_body_site_setup_index() -> str:
        return json.dumps(_load_site_setup_index(), indent=2)


class _SharedStateRead:
    """The robot's state for every page that polls it. A read takes seconds on the rig (ssh and subprocesses), so it
    runs off the event loop, and a request that comes while one is under way takes that one's answer."""

    def __init__(self, backend: RobotBackend) -> None:
        self._backend = backend
        self._reading: asyncio.Task[tuple[LiveState, tuple[list[RobotEvent], int]]] | None = None

    async def read(self) -> tuple[LiveState, tuple[list[RobotEvent], int]]:
        if self._reading is None or self._reading.done():
            self._reading = asyncio.create_task(asyncio.to_thread(self._read))
        return await asyncio.shield(self._reading)   # one page giving up does not cancel the others' read

    def _read(self) -> tuple[LiveState, tuple[list[RobotEvent], int]]:
        return self._backend.live_state(), self._backend.unread_events()


def _register_operator_routes(
    server: MCPServer,
    backend: RobotBackend,
    gate: ApprovalGate,
    profile: ProfileKind,
) -> None:
    """Mount localhost health & out-of-band operator approval routes alongside ``/mcp``."""

    reader = _SharedStateRead(backend)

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

    @server.custom_route("/operator/state", methods=["GET"])
    async def operator_state(request: Request) -> JSONResponse:
        raw_since = request.query_params.get("events_since", "0")
        events_since = int(raw_since) if raw_since.isdigit() else 0
        live, (events, cursor) = await reader.read()
        return JSONResponse(
            {
                "live": live.model_dump(mode="json"),
                "events": [e.model_dump(mode="json") for e in events if e.seq > events_since],
                "event_cursor": cursor or events_since,
                "pending_approvals": gate.broker.list_pending(),
            }
        )

    @server.custom_route("/operator/approvals/{approval_id}", methods=["POST"])
    async def decide_approval(request: Request) -> JSONResponse:
        approval_id = request.path_params["approval_id"]
        body = await request.json()
        approve = bool(body.get("approve", False))
        note = str(body.get("note") or "")
        ok = gate.broker.resolve(approval_id, approve=approve, note=note)
        return JSONResponse({"ok": ok, "id": approval_id, "approved": approve}, status_code=200 if ok else 404)

    @server.custom_route("/api/site-setup", methods=["GET"])
    async def list_site_setups(_request: Request) -> JSONResponse:
        idx = _load_site_setup_index()
        return JSONResponse({"schema": idx["schema"], "site_count": idx["site_count"], "summary": idx["summary"], "site_ids": sorted(idx["sites"])})

    @server.custom_route("/api/site-setup/{site_id}", methods=["GET"])
    async def get_site_setup(request: Request) -> JSONResponse:
        rec = _lookup_site_setup(request.path_params["site_id"])
        if rec is None:
            return JSONResponse({"ok": False, "error": f"unknown body site: {request.path_params['site_id']}"}, status_code=404)
        return JSONResponse(rec)

    @server.custom_route("/api/surface-task/evaluate", methods=["POST"])
    async def evaluate_surface_task_route(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            _, surface_task = _contracts_modules()
            result = surface_task.evaluate_surface_task(body, repo=_repo_root())
            return JSONResponse(result)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


def _register_screen_routes(server: MCPServer, backend: RobotBackend, desk: ScanDesk) -> None:
    """What the kiosk's own buttons and taps ask for: a scan, on the MCP tool's start/status/stop contract, and a spot."""

    @server.custom_route("/operator/spot", methods=["POST"])
    async def operator_spot(request: Request) -> JSONResponse:
        """A tap on the 3D limb (`at_mm`, in the limb's frame), or the middle again."""
        body = await _json_body(request)
        at = body.get("at_mm")
        try:
            point = None if at is None else (float(at[0]), float(at[1]))
        except (IndexError, KeyError, TypeError, ValueError):
            return JSONResponse({"ok": False, "message": "at_mm must be two numbers"}, status_code=400)
        result = await asyncio.to_thread(lambda: backend.choose_spot(None if point else "middle", point_mm=point))
        return JSONResponse(result.model_dump(mode="json"))

    @server.custom_route("/operator/ultrasound-scan", methods=["POST"])
    async def operator_ultrasound_scan(request: Request) -> JSONResponse:
        body = await _json_body(request)
        action = str(body.get("action") or "status")
        if action not in ("start", "status", "stop"):
            return JSONResponse({"ok": False, "error": "action must be start, status, or stop"}, status_code=400)
        site_id = body.get("site_id")
        if action == "start":
            result = await desk.start(None if site_id is None else str(site_id), by_button=True)
        else:
            result = await (desk.stop(by_button=True) if action == "stop" else desk.status())
        return JSONResponse(result.model_dump(mode="json"))


async def _json_body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def _picture_result(meta: CameraSnapshotResult, raw: bytes | None) -> CallToolResult:
    content: list[TextContent | ImageContent] = [TextContent(type="text", text=meta.model_dump_json())]
    if meta.ok and raw:
        b64 = base64.b64encode(raw).decode("ascii")
        content.append(ImageContent(type="image", data=b64, mime_type=meta.mime_type))
    return CallToolResult(content=content, structured_content=meta.model_dump(), is_error=not meta.ok)


def _register_camera_tool(
    server: MCPServer, backend: RobotBackend, gate: ApprovalGate, log: list[dict[str, Any]], profile: ProfileKind,
) -> None:
    """`camera_snapshot`: passive for an observer. Where the arm may move it also takes 'drawing', the wrist camera
    flown over the newest drawing, behind the approval gate; one tool either way, for the schema budget."""
    def snapshot(camera: PictureKind, max_width: int) -> CallToolResult:
        meta, raw = (backend.drawing_closeup() if camera == "drawing" else
                     backend.camera_snapshot(camera=camera, max_width=max_width))
        _record_call(log, "camera_snapshot", {"camera": camera, "max_width": max_width}, meta)
        return _picture_result(meta, raw)

    if profile == "observe":
        @server.tool(
            name="camera_snapshot",
            description="Capture one passive camera image ('overhead', 'wrist_1', or 'wrist_2') for visual inspection. Moves nothing.",
            annotations=READ_ONLY,
        )
        def passive(camera: CameraKind = "overhead", max_width: int = 768) -> CallToolResult:
            return snapshot(camera, max_width)
        return

    @server.tool(
        name="camera_snapshot",
        description="One camera image: 'overhead', 'wrist_1' or 'wrist_2' move nothing; 'drawing' flies the arm's camera "
                    "over the newest drawing for a close-up and lands (~1 min).",
        annotations=MUTATING,
    )
    async def with_closeup(
        camera: PictureKind = "overhead", max_width: int = 768, ctx: Context | None = None,
    ) -> CallToolResult:
        if camera == "drawing":
            decision = await gate.request("camera_snapshot", "move the arm's camera over the drawing for a picture", ctx)
            if not decision.approved:
                refused = closeup_failed(decision.reason, 3)
                _record_call(log, "camera_snapshot", {"camera": camera}, refused)
                return _picture_result(refused, None)
        return await asyncio.to_thread(snapshot, camera, max_width)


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
        name="designs",
        description=("List designs ('list'), show a design's strokes ('show'), or render an advisory on-skin visual preview "
                     "('preview_skin'). in_air=True lists what can be traced in the air: with a marker, the ink designs too."),
        annotations=READ_ONLY,
    )
    def designs(
        action: Literal["list", "show", "preview_skin"] = "list",
        design: str | None = None,
        placement: str = "center of the inner forearm",
        width_mm: int = 50,
        site_id: str | None = None,
        in_air: bool = False,
    ) -> CallToolResult:
        if action == "preview_skin":
            meta, raw = backend.preview_on_skin(
                design=design or "", placement=placement, width_mm=width_mm, site_id=site_id
            )
            _record_call(
                log, "designs",
                {"action": action, "design": design, "placement": placement, "width_mm": width_mm, "site_id": site_id},
                meta,
            )
            content: list[TextContent | ImageContent] = [TextContent(type="text", text=meta.model_dump_json())]
            if meta.ok and raw:
                b64 = base64.b64encode(raw).decode("ascii")
                content.append(ImageContent(type="image", data=b64, mime_type=meta.mime_type))
            return CallToolResult(content=content, structured_content=meta.model_dump(), is_error=not meta.ok)
        res = _record_call(log, "designs", {"action": action, "design": design, "in_air": in_air},
                           backend.designs(action=action, design=design, in_air=in_air))
        return CallToolResult(
            content=[TextContent(type="text", text=res.model_dump_json())],
            structured_content=res.model_dump(),
            is_error=not res.ok,
        )

    @server.tool(
        name="task_status",
        description="Read status of active draw/calibration tasks and unread robot events since events_since.",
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
    desk: ScanDesk,
) -> None:
    _register_design_and_palette_tools(server, backend, log)
    _register_motion_tools(server, backend, gate, log, desk)


def _register_design_and_palette_tools(
    server: MCPServer,
    backend: RobotBackend,
    log: list[dict[str, Any]],
) -> None:
    @server.tool(
        name="make_design",
        description="Generate a tattoo design (20-100 mm across its longer side; leave size_mm out unless they give a measurement, and pass 40 for 'small' and 25 for 'tiny'; an edit keeps its size; colour=True uses palette inks; decompose=True uses AI layer separation), or set edit_design to tweak an existing design. subject is the visitor's own few words (e.g. 'parrot', or the change they want): the station adds a simple drawable style, and added detail only makes the drawing denser and slower. A new design may come as several `options`, shown side by side for the person to pick from.",
        annotations=MUTATING,
        structured_output=True,
    )
    def make_design(
        subject: str,
        size_mm: int | None = None,
        colour: bool = False,
        decompose: bool = False,
        edit_design: str | None = None,
        site_id: str | None = None,
    ) -> MakeDesignResult:
        if edit_design:
            res = backend.edit_design(design=edit_design, instruction=subject, size_mm=size_mm, colour=colour or None)
        else:
            res = backend.make_design(
                subject=subject, size_mm=size_mm, colour=colour, decompose=decompose, site_id=site_id
            )
        return _record_call(
            log, "make_design",
            {"subject": subject, "size_mm": size_mm, "colour": colour, "decompose": decompose,
             "edit_design": edit_design, "site_id": site_id},
            res,
        )

    @server.tool(
        name="palette",
        description=(
            "Read palette ink caps (no args) or update changed caps. Caps are L1-L3, M1-M4, S1-S10 and CUP "
            "(e.g. assignments='water=CUP black=L2 red=M2@6', drop='S1'). "
            "drop is for a cap taken off the rig; the ink none marks a cap left in place but empty."
        ),
        annotations=MUTATING,
        structured_output=True,
    )
    def palette(assignments: str | None = None, drop: str | None = None) -> PaletteResult:
        res = backend.palette(assignments=assignments, drop=drop)
        return _record_call(log, "palette", {"assignments": assignments, "drop": drop}, res)

    @server.tool(
        name="milestone",
        description="Record a setup/demo milestone (name, optional note, optional HH:MM at) or show timeline with no name.",
        annotations=MUTATING,
        structured_output=True,
    )
    def milestone(name: str | None = None, note: str | None = None, at: str | None = None) -> MilestoneResult:
        res = backend.milestone(name=name, note=note, at=at)
        return _record_call(log, "milestone", {"name": name, "note": note, "at": at}, res)

    def choose_place(place: str | None = None, spot: SpotWord | None = None) -> PlaceResult:
        return _record_call(log, "choose_place", {"place": place, "spot": spot}, backend.choose_place(place, spot))

    # The schema lists the places. The backend checks them, so a wrong one is refused in plain words.
    choose_place.__annotations__.update(
        place=Annotated[str | None, WithJsonSchema({"type": "string", "enum": list(drawing_places())})],
        spot=Annotated[SpotWord | None, WithJsonSchema({"type": "string", "enum": list(SPOT_WORDS)})],
    )
    server.tool(
        name="choose_place",
        description=(
            "Choose the place drawings go, or the `spot` on the arm or leg for the next drawing or scan. "
            "The screen follows. Moves nothing."
        ),
        annotations=MUTATING,
        structured_output=True,
    )(choose_place)

    @server.tool(
        name="constellation",
        description=(
            "The sticker patches on the person's arm or leg, which the robot learns by itself (the robot state's limb); "
            "moves nothing. An operator's: 'status' for what is learned and in view, 'forget' when the person changes; "
            "'enroll' (about 20 s) and 'measure' (about 5 s, the arm landed) redo the learning."
        ),
        annotations=MUTATING,
        structured_output=True,
    )
    def constellation(action: ConstellationAction = "status") -> ConstellationResult:
        return _record_call(log, "constellation", {"action": action}, backend.constellation(action=action))


def _register_motion_tools(
    server: MCPServer,
    backend: RobotBackend,
    gate: ApprovalGate,
    log: list[dict[str, Any]],
    desk: ScanDesk,
) -> None:
    _register_draw_and_stop_tools(server, backend, gate, log, desk)
    _register_ultrasound_scan_tool(server, desk, log)
    _register_calibrate_and_power_tools(server, backend, gate, log)


def _register_ultrasound_scan_tool(server: MCPServer, desk: ScanDesk, log: list[dict[str, Any]]) -> None:
    async def ultrasound_scan(
        action: UltrasoundScanAction = "status",
        site_id: str | None = None,
        ctx: Context | None = None,
    ) -> UltrasoundScanResult:
        if action == "start":
            result = await desk.start(site_id, ctx=ctx)
        else:
            result = await (desk.stop() if action == "stop" else desk.status())
        return _record_call(log, "ultrasound_scan", {"action": action, "site_id": site_id}, result)

    # The schema lists the sites that have a scan plan. The desk checks them, so a wrong one is refused in plain words.
    ultrasound_scan.__annotations__["site_id"] = Annotated[
        str | None, WithJsonSchema({"anyOf": [{"type": "string", "enum": list(desk.sites)}, {"type": "null"}]}),
    ]
    server.tool(
        name="ultrasound_scan",
        description=(
            "Start (site_id required: the part the person named; the probe presses it; operator approval), narrate, or "
            "stop an ultrasound scan. It takes minutes: read the status once, then answer. No medical claims."
        ),
        annotations=MUTATING,
        structured_output=True,
    )(ultrasound_scan)


def _register_draw_and_stop_tools(
    server: MCPServer,
    backend: RobotBackend,
    gate: ApprovalGate,
    log: list[dict[str, Any]],
    desk: ScanDesk,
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
        early, summary, plan = await asyncio.to_thread(
            backend.prepare_draw, design, in_air=in_air, dry_dips=dry_dips, long_ok=long_ok, resume=resume,
            from_stroke=from_stroke,
        )
        if early is not None:
            return _record_call(log, "draw", args, early)
        if plan is None:
            unprepared = DrawResult(
                ok=False, status="refused", design=design, message="The drawing was not prepared.", exit_code=3,
            )
            return _record_call(log, "draw", args, unprepared)
        decision = await gate.request("draw", summary, ctx)
        if not decision.approved:
            backend.discard_draw_plan(plan)
            refused = DrawResult(ok=False, status=decision.status, design=design, message=decision.reason, exit_code=3)  # type: ignore[arg-type]
            return _record_call(log, "draw", args, refused)
        res = await asyncio.to_thread(
            backend.execute_draw, design, in_air=in_air, dry_dips=dry_dips, long_ok=long_ok, resume=resume,
            from_stroke=from_stroke, plan=plan,
        )
        return _record_call(log, "draw", args, res)

    @server.tool(
        name="stop_or_land",
        description="Stop an active drawing (lifts & lands), or land an awake/held arm (requires approval). "
        "land=false only stops: with nothing running it answers at once and lands nothing.",
        annotations=MUTATING,
        structured_output=True,
    )
    async def stop_or_land(land: bool = True, ctx: Context | None = None) -> StopOrLandResult:
        args = {} if land else {"land": False}
        if desk.starting:
            return _record_call(log, "stop_or_land", args, await desk.stop_start())
        early, needs_approval, summary = await asyncio.to_thread(backend.prepare_stop_or_land, land=land)
        if early is not None:
            return _record_call(log, "stop_or_land", args, early)
        if needs_approval:
            decision = await gate.request("land", summary, ctx)
            if not decision.approved:
                refused = StopOrLandResult(ok=False, status=decision.status, message=decision.reason, exit_code=3)  # type: ignore[arg-type]
                return _record_call(log, "stop_or_land", args, refused)
        res = await asyncio.to_thread(backend.execute_stop_or_land, land=needs_approval)
        return _record_call(log, "stop_or_land", args, res)


def _register_calibrate_and_power_tools(
    server: MCPServer,
    backend: RobotBackend,
    gate: ApprovalGate,
    log: list[dict[str, Any]],
) -> None:
    refused = calibration.LastRefusal()

    @server.tool(
        name="calibrate",
        description=(
            "Calibrate. By default it runs only what is due and says why; what= names one part to redo. check: what is "
            "due and when each was measured, moving nothing. Self-service: explain_fault, restart_stack, guide_tool_swap "
            "(target marker, or pen, or ultrasound_probe; apply=True records it once they say it is mounted). "
            "resume_from: a tattoo pen's own steps. Motion needs approval."
        ),
        annotations=MUTATING,
        structured_output=True,
    )
    async def calibrate(
        action: CalibrateAction = "calibrate",
        what: CalibrateWhat = "due",
        resume_from: CALIBRATE_STEPS | None = None,
        target: ToolSwapTarget | None = None,
        apply: bool = False,
        ctx: Context | None = None,
    ) -> CalibrateResult:
        args = {"action": action, "what": what, "resume_from": resume_from, "target": target, "apply": apply}
        ready = await asyncio.to_thread(_calibrate_or_answer, backend, refused, action, what, resume_from, target, apply)
        if isinstance(ready, CalibrateResult):
            return _record_call(log, "calibrate", args, ready)
        decision = await gate.request("calibrate", ready[0], ctx)
        if not decision.approved:
            declined = CalibrateResult(
                ok=False,
                status=decision.status,  # type: ignore[arg-type]
                resume_from=resume_from,
                action=action,
                message=decision.reason,
                spoken=decision.reason,
                exit_code=3,
            )
            return _record_call(log, "calibrate", args, declined)
        return _record_call(log, "calibrate", args, await asyncio.to_thread(ready[1]))

    _register_rig_power_and_off_tools(server, gate, backend, log)


def _calibrate_or_answer(
    backend: RobotBackend,
    refused: calibration.LastRefusal,
    action: CalibrateAction,
    what: CalibrateWhat,
    resume_from: str | None,
    target: ToolSwapTarget | None,
    apply: bool,
) -> CalibrateResult | tuple[str, Callable[[], CalibrateResult]]:
    """The answer, when nothing is to be approved; else what a person approves, and what then runs."""
    if action == "explain_fault":
        return refused.explained() or backend.explain_fault()
    if action == "restart_stack":
        return "restart the drawing software", backend.restart_stack
    if action == "guide_tool_swap":
        return _tool_swap(backend, target, apply)
    chosen = calibration.plan(backend, action, what, resume_from)
    return chosen if isinstance(chosen, CalibrateResult) else (chosen.label, lambda: refused.note(calibration.run(backend, chosen)))


def _tool_swap(
    backend: RobotBackend, target: ToolSwapTarget | None, apply: bool,
) -> CalibrateResult | tuple[str, Callable[[], CalibrateResult]]:
    if target is None:
        spoken = "Say whether to fit the marker or the ultrasound probe."
        return CalibrateResult(
            ok=False, status="refused", action="guide_tool_swap", spoken=spoken, message=spoken, exit_code=2,
        )
    if not apply:
        return backend.guide_tool_swap(target, apply=False)
    return f"record the fitted {target} after the swap", lambda: backend.guide_tool_swap(target, apply=True)


def _register_rig_power_and_off_tools(
    server: MCPServer,
    gate: ApprovalGate,
    backend: RobotBackend,
    log: list[dict[str, Any]],
) -> None:
    @server.tool(
        name="rig_power",
        description=(
            "Check rig power state ('status'), sleep camera/tracker services and demo window for idle/overnight "
            "('sleep'), or wake them back up ('wake'). Never moves the arm or cuts power."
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
        return _record_call(log, "rig_power", {"action": action}, await asyncio.to_thread(backend.rig_power, action=action))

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
        return _record_call(log, "power_off", {}, await asyncio.to_thread(backend.execute_power_off))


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
    ) -> SimRunResult:
        res = backend.sim_run_scenario(scenario=scenario, runspec=runspec, seed=seed)
        return _record_call(log, "sim_run_scenario", {"scenario": scenario, "runspec": runspec, "seed": seed}, res)


def inspect_schema_budget(bundle: TatbotMCPBundle) -> dict[str, Any]:
    """Measure tool count, exact serialized JSON bytes, and approximate schema token cost."""
    tools = bundle.server._tool_manager.list_tools()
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
