"""Deterministic state-machine backend with M x O x E disruption injection.

Used for fast offline evaluation, unit/protocol tests, and reproducible agent
benchmarking without touching physical robot hardware.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from tatbot_mcp._png import make_synthetic_png
from tatbot_mcp.backend import (
    BUTTON_PRESSED,
    CALIB_STEPS,
    CARTRIDGE_STEP,
    DEFAULT_DEMO_CATALOG,
    DEFAULT_PALETTE,
    DRAWING_ONLY,
    LIVE_DEMO_MIN,
    PROBE_FITTED,
    SCAN_PASSES,
    STACK_DOWN,
    STOP_PRESSED,
    SWAP_STALE_STEPS,
    SWAP_TOOL_IDS,
    DrawPlan,
    ScanPlan,
    already_fitted_swap,
    cartridge_step_result,
    closeup_refusal,
    design_size_mm,
    draw_changed_while_waiting,
    explain_fault_from_state,
    guided_swap_result,
    live_faults,
    normalize_design_key,
    parse_palette_updates,
    probe_words,
    restart_refusal,
    same_draw_request,
    scan_narration,
    scan_refusal,
    scan_site_id,
    stale_started,
    stale_up_to_date,
    stop_pressed_result,
    swap_busy_refusal,
    swapped_result,
    take_draw_plan,
    tool_kind_for,
    unreadable_from_stroke,
)
from tatbot_mcp.backends.real_scan import bone_seen
from tatbot_mcp.backends.spot_keeper import SpotKeeper
from tatbot_mcp.models import (
    ArmSafetySnapshot,
    BackendKind,
    CalibrateResult,
    CalibrationPart,
    CameraKind,
    CameraSnapshotResult,
    ConstellationAction,
    ConstellationResult,
    DesignEntry,
    DesignsResult,
    DisruptionConfig,
    DrawResult,
    LiveState,
    MakeDesignResult,
    MilestoneResult,
    PaletteResult,
    PlaceResult,
    PowerOffResult,
    ProfileKind,
    RigPowerAction,
    RigPowerResult,
    RobotEvent,
    RobotStateResult,
    SimRunResult,
    SimScenariosResult,
    SkinPreviewResult,
    StopOrLandResult,
    TaskSnapshot,
    TaskStatusResult,
    ToolKind,
    ToolSwapTarget,
    UltrasoundScanAction,
    UltrasoundScanResult,
)
from tatbot_mcp.placement import (
    FOREARM_LAYOUT_FILE,
    at_spot,
    check_centred_placement,
    choose_place,
    corridor_from_layout,
    is_forearm_site,
    layout_from_mapping,
    not_drawn_on,
    read_layout_file,
)
from tatbot_mcp.scan_sites import site_words
from tatbot_mcp.spots import Board, Shape, SpotWord, design_shape

SHORT_ALTERNATIVES = ["lettering-top", "lettering-bottom"]


@dataclass
class MockBackend(SpotKeeper):
    """In-memory deterministic Tatbot world with hidden disruption support."""

    profile: ProfileKind = "station"
    kind: BackendKind = "mock"
    disruptions: DisruptionConfig = field(default_factory=DisruptionConfig)
    palette_slots: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PALETTE))
    palette_levels_mm: dict[str, float] = field(default_factory=dict)
    demo_catalog: list[DesignEntry] = field(default_factory=lambda: [d.model_copy() for d in DEFAULT_DEMO_CATALOG])
    station_designs: list[DesignEntry] = field(default_factory=list)
    active_draw: TaskSnapshot | None = None
    active_calibrate: TaskSnapshot | None = None
    active_scan: TaskSnapshot | None = None
    fitted_tool: str | None = "lutin-7rl"
    fitted_tool_kind: ToolKind | None = None
    landed: bool = True
    stack_up: bool = True
    held_over_skin_reason: str | None = None
    rig_asleep: bool = False
    powered_off: bool = False
    body_site: str = "forearm:left"
    probe_link: str = "streaming"
    probe_contact: float = 1.0
    probe_bone_visible: bool = True
    probe_source: str = "mock"
    scan_phantom: bool = False
    scan_by_reads: bool = True   # a status read moves the scan on one pass; else only `scan_turn` does
    scan_unseen: str = ""   # why the overhead cannot tell where the body lies, as the real backend would say it
    calib_stale: set[str] = field(default_factory=set)   # steps of a tattoo pen's chain
    calib_due: set[str] = field(default_factory=set)     # parts of the rig's calibration
    calib_blocked: str = ""   # why the fitted tool cannot be measured here
    palette_covered: bool = False
    constellations: dict[str, list[list[int]]] = field(default_factory=dict)
    forearm_stickers: list[dict[str, Any]] | None = None
    forearm_width_mm: float | None = None
    design_width_mm: float = 35.0
    milestones: list[dict[str, str]] = field(default_factory=list)
    events: list[RobotEvent] = field(default_factory=list)
    action_log: list[dict[str, Any]] = field(default_factory=list)
    _design_sizes: dict[str, int] = field(default_factory=dict, init=False)
    _task_counter: int = 0
    _event_seq: int = 0
    _draw_plan: DrawPlan | None = field(default=None, init=False)
    repo_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[5])
    station_dir: Path | None = None   # a practice kiosk's: its page writes the limb's stickers there
    _shown_design: str | None = field(default=None, init=False)
    _spot_shown: tuple[Any, ...] | None = field(default=None, init=False)
    _spot_board: Board = field(default_factory=Board, init=False)

    def _active_site_id(self) -> str | None:
        return self.body_site

    def _place(self) -> str | None:
        return self.body_site

    def _read_forearm_layout(self) -> dict[str, Any] | None:
        if self.forearm_stickers:
            return layout_from_mapping({"stickers": self.forearm_stickers, "forearm_width_mm": self.forearm_width_mm})
        return read_layout_file(self.station_dir / FOREARM_LAYOUT_FILE, self.body_site) if self.station_dir else None

    def _shape(self) -> Shape | None:
        if self._tool_kind() == "ultrasound_probe":
            return self._scan_shape(self.body_site, self.fitted_tool)
        return self._square(self._shown_design) if self._shown_design else None

    def _square(self, design: str) -> Shape:
        """A practice design's lines: a square its size, crossed, so that its turn shows."""
        half = float(self._design_sizes.get(design, self.design_width_mm)) / 2.0
        return design_shape(design, [[(-half, -half), (half, -half), (half, half), (-half, half), (-half, -half), (half, half)]])

    def _log(self, action: str, **fields: Any) -> None:
        self.action_log.append({"t": round(time.time(), 3), "action": action, **fields})

    def emit_event(
        self,
        kind: Literal["task_started", "task_held", "task_finished", "task_failed", "task_cancelled", "safety", "info"],
        message: str,
        task_id: str | None = None,
    ) -> RobotEvent:
        """Append a monotonic asynchronous event to the robot event inbox."""
        self._event_seq += 1
        evt = RobotEvent(
            seq=self._event_seq,
            kind=kind,
            message=message,
            task_id=task_id,
            timestamp_s=round(time.time(), 3),
        )
        self.events.append(evt)
        return evt

    def advance_draw(
        self,
        *,
        status: Literal["running", "held", "completed", "cancelled", "failed"],
        ops_done: int | None = None,
        held_reason: str | None = None,
        error: str | None = None,
        not_landed_reason: str | None = None,
    ) -> RobotEvent | None:
        """Simulate asynchronous progress or completion of an active draw task."""
        if self.active_draw is None:
            return None
        self.active_draw.status = status
        if ops_done is not None:
            self.active_draw.ops_done = ops_done
        self.active_draw.held_reason = held_reason
        self.active_draw.error = error
        self.active_draw.not_landed_reason = not_landed_reason
        if not_landed_reason:
            self.landed = False
            self.held_over_skin_reason = not_landed_reason
        elif status in ("completed", "cancelled"):
            self.landed = True
            self.held_over_skin_reason = None
        return self._emit_draw_transition(status, held_reason, error, not_landed_reason)

    def _emit_draw_transition(
        self,
        status: str,
        held_reason: str | None,
        error: str | None,
        not_landed_reason: str | None,
    ) -> RobotEvent | None:
        task = self.active_draw
        if task is None:
            return None
        name = task.design or "drawing"
        if status == "held":
            return self.emit_event("task_held", f"Drawing {name} is HELD: {held_reason or 'waiting for operator'}.", task.task_id)
        if status == "completed":
            return self.emit_event("task_finished", f"Drawing {name} finished ({task.ops_done}/{task.ops_total} ops).", task.task_id)
        if status == "failed":
            extra = f" Arm did NOT land ({not_landed_reason})." if not_landed_reason else ""
            return self.emit_event("task_failed", f"Drawing {name} FAILED: {error or 'stopped unexpectedly'}.{extra}", task.task_id)
        if status == "cancelled":
            return self.emit_event("task_cancelled", f"Drawing {name} stopped on request.", task.task_id)
        return None

    def _next_task_id(self, prefix: str) -> str:
        self._task_counter += 1
        return f"{prefix}-{self._task_counter:04d}"

    def _arm_safety(self) -> ArmSafetySnapshot:
        d = self.disruptions
        blockers: list[str] = []
        if not self.stack_up:
            blockers.append(STACK_DOWN)
        if self.rig_asleep:
            blockers.append("rig is asleep (call rig_power(action='wake') first)")
        if d.estop_pressed:
            blockers.append("e-stop is pressed (twist the button out)")
        if d.arm_latched_reason:
            blockers.append(f"arm is latched ({d.arm_latched_reason})")
        if self.held_over_skin_reason and not self.landed:
            blockers.append("arm holds over skin after refused landing (clear needles before landing)")
        if d.page_lost and self.stack_up:
            blockers.append("overhead camera does not see the constellation")
        if self.active_draw and self.active_draw.status in ("running", "held"):
            blockers.append("a drawing is running")
        if self.active_calibrate and self.active_calibrate.status == "running":
            blockers.append("a calibration is running")
        if self.active_scan and self.active_scan.status == "running":
            blockers.append("a scan is running")
        return ArmSafetySnapshot(
            stack_up=self.stack_up,
            estop_ok=not d.estop_pressed,
            latched=bool(d.arm_latched_reason),
            latch_reason=d.arm_latched_reason or "none",
            landed=self.landed if self.stack_up else None,
            held_over_skin_reason=self.held_over_skin_reason if not self.landed else None,
            page_visible=not d.page_lost if self.stack_up else None,
            ready_to_draw=not blockers and not d.hardware_unreachable,
            blockers=blockers,
            calibration_blockers=[why for why in blockers if why not in DRAWING_ONLY],
        )

    def _fail_running_draw(self) -> None:
        """Fail a running drawing the case says will fail: a fault found mid-run, after which the stack lands."""
        cause = self.disruptions.draw_fails_with
        if cause and self.active_draw is not None and self.active_draw.status == "running":
            self.advance_draw(status="failed", ops_done=31, error=cause)
            self.landed = True

    def _tool_kind(self) -> ToolKind:
        if self.fitted_tool_kind is not None:
            return self.fitted_tool_kind
        return tool_kind_for(self.fitted_tool)

    def live_state(self) -> LiveState:
        """Return compact live state (never leaking hidden disruption config directly)."""
        self._fail_running_draw()
        self.show_spot()
        tool_kind = self._tool_kind()
        if self.disruptions.hardware_unreachable:
            return LiveState(
                backend=self.kind,
                profile=self.profile,
                reachable=False,
                unreachable_reason="ros node did not respond within timeout",
                arm=ArmSafetySnapshot.unreachable("ros node did not respond within timeout"),
                fitted_tool=self.fitted_tool,
                fitted_tool_kind=tool_kind,
                faults=["unreachable"],
                palette=dict(self.palette_slots),
                event_cursor=self._event_seq,
                recent_events=self.events[-5:],
            )
        state = LiveState(
            backend=self.kind,
            profile=self.profile,
            reachable=True,
            rig_asleep=self.rig_asleep,
            arm=self._arm_safety(),
            active_draw=self.active_draw.model_copy() if self.active_draw else None,
            active_calibrate=self.active_calibrate.model_copy() if self.active_calibrate else None,
            fitted_tool=self.fitted_tool,
            fitted_tool_kind=tool_kind,
            active_scan=self.active_scan.model_copy() if self.active_scan else None,
            probe_wifi="joined" if self.probe_link in ("streaming", "connected") else "away",
            palette=dict(self.palette_slots),
            event_cursor=self._event_seq,
            recent_events=self.events[-5:],
        )
        state.faults = live_faults(state)
        if self.calib_stale:
            state.faults.append("stale_calibration")
        if self._tool_kind() == "ultrasound_probe" and self.probe_link != "streaming" and not self.scan_phantom:
            state.faults.append("probe_not_linked")
        return state

    def robot_state(self, detail: Literal["summary", "hardware", "page"] = "summary") -> RobotStateResult:
        state = self.live_state()
        if not state.reachable:
            return RobotStateResult(
                ok=False,
                detail=detail,
                state=state,
                report=f"Hardware unreachable: {state.unreachable_reason}",
                exit_code=5,
                error=state.unreachable_reason,
            )
        if detail == "hardware":
            report = self._hardware_report(state)
            code = 0 if state.arm.estop_ok and state.arm.stack_up else 1
            return RobotStateResult(ok=code == 0, detail=detail, state=state, report=report, exit_code=code)
        if detail == "page":
            return self._page_report(state)
        summary = "Ready to draw." if state.arm.ready_to_draw else f"Not ready to draw: {'; '.join(state.arm.blockers)}."
        return RobotStateResult(ok=True, detail=detail, state=state, report=summary, exit_code=0)

    def _hardware_report(self, state: LiveState) -> str:
        lines = [
            f"drawing stack: {'READY' if state.arm.ready_to_draw else 'NOT READY'}",
            f"arm: {'landed' if state.arm.landed else 'awake'} | e-stop: {'ok' if state.arm.estop_ok else 'PRESSED'}",
            f"overhead camera: {'tracking constellation' if state.arm.page_visible else 'constellation NOT visible'}",
        ]
        if self.disruptions.wrist_camera_dropped:
            lines.append(f"wrist camera warning: {self.disruptions.wrist_camera_dropped} stream absent")
        if self.disruptions.tool_slip_mm > 0.0:
            lines.append(
                f"gauge check advisory: wrist pen-end shift {self.disruptions.tool_slip_mm:.1f} mm vs fitted gauge"
            )
        return "\n".join(lines)

    def _page_report(self, state: LiveState) -> RobotStateResult:
        if not state.arm.page_visible:
            return RobotStateResult(
                ok=False,
                detail="page",
                state=state,
                report="constellation not tracked: 0 of 5 samples in 5 s (check skin placement and lighting)",
                exit_code=1,
                error="constellation not visible to overhead camera",
            )
        return RobotStateResult(
            ok=True,
            detail="page",
            state=state,
            report="constellation tracked: 5 of 5 samples in 5 s, steady to 0.1 mm (within normal 1-3 mm setup band)",
            exit_code=0,
        )

    def drawing_closeup(self) -> tuple[CameraSnapshotResult, bytes | None]:
        refused = closeup_refusal(self.live_state())
        if refused is not None:
            return refused, None
        png = make_synthetic_png(width=160, height=160, accent_rgb=(34, 197, 94))
        self._log("drawing_closeup")
        return CameraSnapshotResult(
            camera="drawing", width=160, height=160, mime_type="image/png", bytes_len=len(png), source="mock",
            message="A close-up of the newest drawing is on the screen. The arm has landed again.",
        ), png

    def camera_snapshot(
        self,
        camera: CameraKind = "overhead",
        max_width: int = 768,
    ) -> tuple[CameraSnapshotResult, bytes | None]:
        if (
            self.disruptions.hardware_unreachable
            or self.disruptions.camera_offline
            or self.disruptions.wrist_camera_dropped == camera
        ):
            reason = f"{camera} camera stream is offline"
            return (
                CameraSnapshotResult(
                    ok=False,
                    camera=camera,
                    message=reason,
                    exit_code=5,
                    error=reason,
                ),
                None,
            )
        state = self.live_state()
        accent = (239, 68, 68) if not state.arm.estop_ok else ((34, 197, 94) if state.arm.ready_to_draw else (245, 158, 11))
        width = min(160, max(64, max_width // 8))
        height = max(48, (width * 2) // 3)
        png = make_synthetic_png(width=width, height=height, accent_rgb=accent)
        meta = CameraSnapshotResult(
            ok=True,
            camera=camera,
            sensor=camera,
            width=width,
            height=height,
            mime_type="image/png",
            stamp_ns=int(time.time() * 1e9),
            bytes_len=len(png),
            source="synthetic",
            message=f"Captured {camera} frame ({width}x{height} PNG, {len(png)} B).",
            exit_code=0,
        )
        return meta, png

    def _find_design(self, name: str | None) -> DesignEntry | None:
        if not name or not name.strip():
            return None
        key = normalize_design_key(name)
        for entry in self.demo_catalog:
            if entry.name == key:
                return entry
        for entry in reversed(self.station_designs):
            if entry.name == key or key in entry.name:
                return entry
        for entry in self.demo_catalog:
            if key in entry.name:
                return entry
        return None

    def _missing_inks_for(self, entry: DesignEntry) -> list[str]:
        if self._tool_kind() == "marker" and len(entry.inks) <= 1:
            return []
        held = {v for k, v in self.palette_slots.items() if k != "CUP" and v not in ("none", "absent")}
        missing = [ink for ink in entry.inks if ink not in held]
        if len(entry.inks) > 1 and self.palette_slots.get("CUP") != "water":
            missing.append("water (in CUP)")
        return missing

    def designs(
        self, action: Literal["list", "show"] = "list", design: str | None = None, *, in_air: bool = False,
    ) -> DesignsResult:
        all_designs = [d.model_copy() for d in self.demo_catalog] + [d.model_copy() for d in reversed(self.station_designs)]
        if action == "list":
            return DesignsResult(
                ok=True,
                action="list",
                designs=all_designs,
                message=f"{len(all_designs)} designs available ({len(self.demo_catalog)} event, {len(self.station_designs)} generated).",
            )
        entry = self._find_design(design)
        if entry is None:
            return DesignsResult(
                ok=False,
                action="show",
                designs=all_designs,
                message=f"No design named '{design or ''}'. List designs first.",
                exit_code=2,
            )
        missing = self._missing_inks_for(entry)
        if missing:
            return DesignsResult(
                ok=False,
                action="show",
                shown=entry.model_copy(),
                preview_ready=False,
                missing_inks=missing,
                message=f"{entry.name} needs missing inks: {', '.join(missing)}.",
                exit_code=2,
            )
        self._log("show_design", design=entry.name)
        self._shown_design = entry.name
        return DesignsResult(
            ok=True,
            action="show",
            shown=entry.model_copy(),
            preview_ready=True,
            message=f"{entry.name} is on screen (about {entry.minutes} min; inks: {', '.join(entry.inks)}).",
        )

    def make_design(
        self,
        subject: str,
        size_mm: int | None = None,
        colour: bool = False,
        decompose: bool = False,
        site_id: str | None = None,
    ) -> MakeDesignResult:
        if self.disruptions.design_error:
            self._log("make_design_failed", subject=subject)
            return MakeDesignResult(ok=False, message=f"Design failed: {self.disruptions.design_error}", exit_code=1)
        clamped = design_size_mm(size_mm, colour)
        if colour and self._tool_kind() == "marker":
            tool = self.fitted_tool or "marker"
            return MakeDesignResult(
                ok=False,
                size_mm=clamped,
                colour=True,
                message=(
                    f"A single-colour marker ({tool}) is fitted; ask for a single-colour outline instead, "
                    "or fit a tattoo cartridge for multi-colour designs."
                ),
                exit_code=2,
            )
        slug = "-".join(subject.strip().lower().split()[:4]) or "custom"
        name = f"generated-{len(self.station_designs) + 1:02d}-{slug}"
        is_marker = self._tool_kind() == "marker"
        inks = ["bright_red", "true_black"] if colour else (["marker"] if is_marker else ["true_black"])
        minutes = 16 if colour else (max(2, round(clamped / 10)) if is_marker else max(5, round(clamped / 5)))
        strokes = 60 if colour else 48
        entry = DesignEntry(
            name=name,
            kind="station",
            summary=f"Generated design: {subject.strip()}",
            minutes=minutes,
            default=False,
            inks=inks,
        )
        self.station_designs.append(entry)
        self._design_sizes[name], self._shown_design = clamped, name
        missing = self._missing_inks_for(entry)
        self._log("make_design", design=name, subject=subject, size_mm=clamped, colour=colour, decompose=decompose, site_id=site_id)
        if missing:
            return MakeDesignResult(
                ok=False,
                design=name,
                size_mm=clamped,
                colour=colour,
                strokes=strokes,
                minutes=minutes,
                inks=inks,
                missing_inks=missing,
                message=f"Generated {name}, but palette is missing: {', '.join(missing)}.",
                exit_code=2,
            )
        return MakeDesignResult(
            ok=True,
            design=name,
            size_mm=clamped,
            colour=colour,
            strokes=strokes,
            minutes=minutes,
            inks=inks,
            message=f"Made {name} ({clamped} mm, {strokes} strokes, about {minutes} min).",
        )

    def edit_design(
        self,
        design: str,
        instruction: str,
        size_mm: int | None = None,
        colour: bool | None = None,
    ) -> MakeDesignResult:
        if self.disruptions.design_error:
            self._log("make_design_failed", subject=instruction)
            return MakeDesignResult(ok=False, message=f"Design failed: {self.disruptions.design_error}", exit_code=1)
        entry = self._find_design(design)
        if entry is None:
            return MakeDesignResult(ok=False, message=f"No design named '{design}'. List designs first.", exit_code=2)
        if entry.kind != "station":
            return MakeDesignResult(
                ok=False,
                design=entry.name,
                message=f"{entry.name} is a fixed event design and cannot be edited; use make_design instead.",
                exit_code=2,
            )
        use_colour = (len(entry.inks) > 1) if colour is None else colour
        inherited = self._design_sizes.get(entry.name, 40 if use_colour else 35)
        clamped = design_size_mm(size_mm if size_mm is not None else inherited, False)
        if use_colour and self._tool_kind() == "marker":
            tool = self.fitted_tool or "marker"
            return MakeDesignResult(
                ok=False,
                design=entry.name,
                size_mm=clamped,
                colour=True,
                message=(
                    f"A single-colour marker ({tool}) is fitted; ask for a single-colour outline instead, "
                    "or fit a tattoo cartridge for multi-colour designs."
                ),
                exit_code=2,
            )
        slug = "-".join(instruction.strip().lower().split()[:4]) or "edit"
        name = f"generated-{len(self.station_designs) + 1:02d}-{slug}"
        inks = ["bright_red", "true_black"] if use_colour else ["true_black"]
        minutes = 16 if use_colour else max(5, round(clamped / 5))
        strokes = 60 if use_colour else 48
        edited = DesignEntry(
            name=name,
            kind="station",
            summary=f"Edited from {entry.name}: {instruction.strip()}",
            minutes=minutes,
            default=False,
            inks=inks,
        )
        self.station_designs.append(edited)
        self._design_sizes[name], self._shown_design = clamped, name
        self._log("edit_design", parent=entry.name, design=name, instruction=instruction, size_mm=clamped, colour=use_colour)
        return MakeDesignResult(
            ok=True,
            design=name,
            size_mm=clamped,
            colour=use_colour,
            strokes=strokes,
            minutes=minutes,
            inks=inks,
            message=f"Edited {entry.name} -> {name} ({clamped} mm, {strokes} strokes, about {minutes} min).",
        )

    def preview_on_skin(
        self,
        design: str,
        placement: str = "center of the inner forearm",
        width_mm: int = 50,
        site_id: str | None = None,
    ) -> tuple[SkinPreviewResult, bytes | None]:
        entry = self._find_design(design)
        if entry is None:
            return (
                SkinPreviewResult(ok=False, placement=placement, width_mm=width_mm,
                                  message=f"No design named '{design}'. List designs first.", exit_code=2),
                None,
            )
        clamped = max(20, min(120, int(width_mm)))
        raw = make_synthetic_png(width=128, height=128, bg_rgb=(218, 182, 156), accent_rgb=(28, 96, 214))
        self._log("preview_on_skin", design=entry.name, placement=placement, width_mm=clamped, site_id=site_id)
        where = f"{site_id} ({placement})" if site_id else placement
        return (
            SkinPreviewResult(
                ok=True,
                design=entry.name,
                placement=where,
                width_mm=clamped,
                message=f"Showing advisory on-skin preview of {entry.name} ({clamped} mm on the {where}).",
            ),
            raw,
        )

    def palette(self, assignments: str | None = None, drop: str | None = None) -> PaletteResult:
        updates, levels = parse_palette_updates(assignments, drop)
        if (assignments or drop) and not updates and not levels:
            return PaletteResult(
                ok=False,
                slots=dict(self.palette_slots),
                levels_mm=dict(self.palette_levels_mm),
                message="No valid palette slot updates parsed (use ink=SLOT such as true_blue=M1).",
                exit_code=2,
            )
        misplaced = [f"{ink}={slot}" for slot, ink in updates.items()
                     if ink not in ("none", "absent") and (slot == "CUP") != (ink == "water")]
        if misplaced:
            return PaletteResult(
                ok=False,
                slots=dict(self.palette_slots),
                levels_mm=dict(self.palette_levels_mm),
                message=f"Refused {', '.join(misplaced)}: water goes in the rinse cup (CUP) and nothing else does.",
                exit_code=2,
            )
        if updates or levels:
            for slot, ink in updates.items():
                self.palette_slots[slot] = ink
                if slot not in levels:
                    self.palette_levels_mm.pop(slot, None)
            self.palette_levels_mm.update(levels)
            self._log("palette_update", updates=updates, levels_mm=levels)
            msg = f"Updated palette slots: {', '.join(f'{k}={v}' for k, v in sorted(updates.items()))}."
        else:
            msg = "Current palette state."
        return PaletteResult(
            ok=True,
            slots=dict(self.palette_slots),
            levels_mm=dict(self.palette_levels_mm),
            message=msg,
        )

    def discard_draw_plan(self, plan: DrawPlan | None = None) -> None:
        if plan is None or self._draw_plan is plan:
            self._draw_plan = None

    def _keep_draw_plan(self, plan: DrawPlan) -> None:
        self._draw_plan = plan

    def _reject_changed_draw(
        self,
        explicit: DrawPlan | None,
        design: str | None,
        *,
        in_air: bool,
        dry_dips: str | None,
        long_ok: bool,
        resume: bool,
        from_stroke: str | None,
    ) -> DrawResult | None:
        """Bind this call's plan. Refuse when this call, or the drawing it names, is no longer that plan."""
        plan, self._draw_plan = take_draw_plan(self._draw_plan, explicit)
        if plan is None:
            return None
        if not same_draw_request(
            plan, design, in_air=in_air, dry_dips=dry_dips, long_ok=long_ok, resume=resume, from_stroke=from_stroke,
        ) or not self._draw_world_matches(plan):
            return draw_changed_while_waiting()
        return None

    def _draw_world_matches(self, plan: DrawPlan) -> bool:
        if plan.fitted_tool != self.fitted_tool:
            return False
        if plan.site_id != self.body_site:
            return False
        if not plan.resume:
            entry = self._find_design(plan.design)
            return entry is not None and entry.name == plan.resolved_design
        prev = self.active_draw
        return (
            prev is not None
            and prev.task_id == plan.resume_task
            and prev.design == plan.resolved_design
            and prev.program == plan.program
            and bool(prev.rehearse) == plan.rehearse
            and int(prev.ops_done or 0) == plan.ops_done
        )

    def prepare_draw(
        self,
        design: str | None = None,
        *,
        in_air: bool = False,
        dry_dips: str | None = None,
        long_ok: bool = False,
        resume: bool = False,
        from_stroke: str | None = None,
    ) -> tuple[DrawResult | None, str, DrawPlan | None]:
        self._draw_plan = None
        if self.rig_asleep:
            return (
                DrawResult(
                    ok=False,
                    status="refused",
                    design=design,
                    message="Rig is asleep. Call rig_power(action='wake') first.",
                    exit_code=5,
                ),
                "",
                None,
            )
        if self._tool_kind() == "ultrasound_probe":
            return (
                DrawResult(
                    ok=False,
                    status="refused",
                    design=design,
                    message=PROBE_FITTED,
                    exit_code=2,
                ),
                "",
                None,
            )
        if dry_dips and not in_air:
            return DrawResult(ok=False, status="refused", message="dry_dips requires in_air=True.", exit_code=2), "", None
        if why := not_drawn_on(self.body_site):
            return DrawResult(ok=False, status="refused", design=design, message=why, exit_code=2), "", None
        if resume:
            if unreadable_from_stroke(from_stroke):
                return (
                    DrawResult(
                        ok=False, status="refused",
                        message="from_stroke needs a stroke number.",
                        exit_code=2,
                    ),
                    "",
                    None,
                )
            early, summary = self._prepare_resume(from_stroke)
            plan = None
            if early is None and self.active_draw is not None:
                prev = self.active_draw
                plan = DrawPlan(
                    design=design, in_air=in_air, dry_dips=dry_dips, long_ok=long_ok, resume=True,
                    from_stroke=from_stroke, resolved_design=prev.design, program=prev.program,
                    program_sha256=None, site_id=self.body_site, resume_task=prev.task_id,
                    rehearse=bool(prev.rehearse), ops_done=int(prev.ops_done or 0),
                    drew_nothing=prev.status not in ("running", "held") and not prev.ops_done,
                    fitted_tool=self.fitted_tool,
                )
                self._keep_draw_plan(plan)
            return early, summary, plan
        return self._prepare_new_draw(
            design, in_air=in_air, dry_dips=dry_dips, long_ok=long_ok, from_stroke=from_stroke,
        )

    def _prepare_new_draw(
        self,
        design: str | None,
        *,
        in_air: bool,
        dry_dips: str | None,
        long_ok: bool,
        from_stroke: str | None,
    ) -> tuple[DrawResult | None, str, DrawPlan | None]:
        entry = self._find_design(design)
        if entry is None:
            return (
                DrawResult(ok=False, status="refused", message=f"No design named '{design or ''}'.", exit_code=2),
                "",
                None,
            )
        blocked = self._new_draw_block(entry, in_air=in_air, long_ok=long_ok)
        if blocked is not None:
            return blocked, "", None
        self._shown_design = entry.name
        _spot, where, why = self._spot_for(self._square(entry.name))
        unclear = (DrawResult(ok=False, status="refused", design=entry.name, message=why, exit_code=2) if why
                   else None if where else self._refuse_unclear_forearm(entry.name))
        if unclear is not None:
            return unclear, "", None
        mode = f" in the air (dry dips over {dry_dips.upper()})" if (in_air and dry_dips) else (" in the air (no ink)" if in_air else "")
        plan = DrawPlan(
            design=design, in_air=in_air, dry_dips=dry_dips, long_ok=long_ok, resume=False,
            from_stroke=from_stroke, resolved_design=entry.name, program=f"programs/{entry.name}/program.json",
            program_sha256=None, site_id=self.body_site, resume_task=None, rehearse=in_air, ops_done=0,
            drew_nothing=False, fitted_tool=self.fitted_tool,
        )
        self._keep_draw_plan(plan)
        summary = f"{entry.name}{mode}, about {entry.minutes or '?'} min" + (f", {where}" if where else "")
        return None, summary, plan

    def _new_draw_block(self, entry: DesignEntry, *, in_air: bool, long_ok: bool) -> DrawResult | None:
        missing = self._missing_inks_for(entry)
        if missing and not in_air:
            return DrawResult(
                ok=False, status="missing_inks", design=entry.name, minutes=entry.minutes, missing_inks=missing,
                message=f"{entry.name} needs {', '.join(missing)}; load it and update palette first.", exit_code=2,
            )
        if (entry.minutes or 0) > LIVE_DEMO_MIN and not long_ok and not entry.default:
            return DrawResult(
                ok=False, status="needs_long_confirmation", design=entry.name, minutes=entry.minutes,
                alternatives=list(SHORT_ALTERNATIVES),
                message=(
                    f"{entry.name} takes about {entry.minutes} min (over the {LIVE_DEMO_MIN} min live-demo limit). "
                    f"Tell the person the duration and offer {', '.join(SHORT_ALTERNATIVES)} (~9 min) or a new 30-40 mm design; "
                    "call draw with long_ok=True only after they confirm."
                ),
                exit_code=3,
            )
        return None

    def _refuse_unclear_forearm(self, design: str) -> DrawResult | None:
        """Refuse a forearm design no turn of the arm leaves clear of the stickers, as the real backend does."""
        if not is_forearm_site(self.body_site) or not self.forearm_stickers:
            return None
        width = float(self.design_width_mm)
        half = width / 2.0
        strokes = [[(-half, -half), (half, -half), (half, half), (-half, half), (-half, -half)]]
        corridor = corridor_from_layout(self.forearm_stickers, forearm_width_mm=self.forearm_width_mm)
        placed = check_centred_placement(strokes, self.forearm_stickers, corridor, width_mm=width)
        if placed.ok:
            return None
        return DrawResult(ok=False, status="refused", design=design, message=placed.message, exit_code=2)

    def _prepare_resume(self, from_stroke: str | None) -> tuple[DrawResult | None, str]:
        prev = self.active_draw
        if prev is None:
            return DrawResult(ok=False, status="refused", message="No previous drawing to resume.", exit_code=2), ""
        if prev.status in ("running", "held"):
            return (
                DrawResult(ok=False, status="refused", task=prev.model_copy(), message="A drawing is already active.", exit_code=6),
                "",
            )
        where = f"from {from_stroke}" if from_stroke else "from where it stopped"
        return None, f"resume {prev.design or 'drawing'} {where}"

    def execute_draw(
        self,
        design: str | None = None,
        *,
        in_air: bool = False,
        dry_dips: str | None = None,
        long_ok: bool = False,
        resume: bool = False,
        from_stroke: str | None = None,
        plan: DrawPlan | None = None,
    ) -> DrawResult:
        changed = self._reject_changed_draw(
            plan, design, in_air=in_air, dry_dips=dry_dips, long_ok=long_ok, resume=resume, from_stroke=from_stroke,
        )
        if changed is not None:
            return changed
        gate_fail = self._check_motion_interlocks()
        if gate_fail is not None:
            return gate_fail

        if resume and unreadable_from_stroke(from_stroke):
            return DrawResult(ok=False, status="refused", message="from_stroke needs a stroke number.", exit_code=2)
        if resume and self.active_draw is not None:
            return self._do_resume(from_stroke)
        entry = self._find_design(design)
        if entry is None:
            return DrawResult(ok=False, status="refused", message=f"No design named '{design or ''}'.", exit_code=2)
        task = TaskSnapshot(
            task_id=self._next_task_id("draw"),
            verb="draw",
            status="running",
            design=entry.name,
            program=f"programs/{entry.name}/program.json",
            rehearse=in_air,
            minutes=0.1,
            ops_done=0,
            ops_total=120,
            step="starting",
        )
        self.active_draw = task
        self.landed = False
        self.held_over_skin_reason = None
        self._log("draw_start", design=entry.name, in_air=in_air, long_ok=long_ok, task_id=task.task_id)
        if not in_air:
            self._note_drawn(self._square(entry.name))
        self.emit_event("task_started", f"Started drawing {entry.name}.", task.task_id)
        dur = f", about {entry.minutes} min" if entry.minutes else ""
        return DrawResult(
            ok=True,
            status="started",
            task=task.model_copy(),
            design=entry.name,
            minutes=entry.minutes,
            message=f"Drawing {entry.name}{' (in the air)' if in_air else ''}{dur} started ({task.task_id}).",
        )

    def _do_resume(self, from_stroke: str | None) -> DrawResult:
        prev = self.active_draw
        assert prev is not None
        task = prev.model_copy()
        task.task_id = self._next_task_id("draw")
        task.status = "running"
        task.error = None
        task.held_reason = None
        task.step = f"resuming from {from_stroke}" if from_stroke else "resuming"
        self.active_draw = task
        self.landed = False
        self.held_over_skin_reason = None
        self._log("draw_resume", design=task.design, from_stroke=from_stroke, task_id=task.task_id)
        self.emit_event("task_started", f"Resumed drawing {task.design}.", task.task_id)
        return DrawResult(
            ok=True,
            status="resumed",
            task=task.model_copy(),
            design=task.design,
            message=f"Resumed {task.design} ({task.step}).",
        )

    def _check_motion_interlocks(self) -> DrawResult | None:
        d = self.disruptions
        if d.hardware_unreachable:
            return DrawResult(ok=False, status="failed", message="Hardware unreachable.", exit_code=5)
        if d.estop_pressed:
            return DrawResult(ok=False, status="refused", message="Safety gate refused: e-stop is pressed.", exit_code=3)
        if d.arm_latched_reason:
            return DrawResult(
                ok=False,
                status="refused",
                message=f"Safety gate refused: arm is latched ({d.arm_latched_reason}).",
                exit_code=3,
            )
        if self.active_draw and self.active_draw.status in ("running", "held"):
            return DrawResult(ok=False, status="refused", message="Robot is busy: a drawing is already active.", exit_code=6)
        if self.active_calibrate and self.active_calibrate.status == "running":
            return DrawResult(ok=False, status="refused", message="Robot is busy: a calibration is running.", exit_code=6)
        if self.active_scan and self.active_scan.status == "running":
            return DrawResult(ok=False, status="refused", message="Robot is busy: a scan is running.", exit_code=6)
        return None

    def prepare_stop_or_land(self, *, land: bool = True) -> tuple[StopOrLandResult | None, bool, str]:
        if self.active_draw and self.active_draw.status in ("running", "held"):
            return None, False, ""
        if self.active_scan and self.active_scan.status == "running":
            return None, False, ""
        if self.active_calibrate and self.active_calibrate.status == "running":
            return (
                StopOrLandResult(
                    ok=False,
                    status="calibration_active",
                    task=self.active_calibrate.model_copy(),
                    message="Calibration cannot be stopped from software; press the physical e-stop.",
                    exit_code=3,
                ),
                False,
                "",
            )
        if not land:
            return StopOrLandResult(ok=True, status="cancelled", message="Nothing was running; the arm was not asked to land."), False, ""
        if self.landed:
            return (
                StopOrLandResult(ok=True, status="already_landed", message="Nothing is drawing and the arm is already landed."),
                False,
                "",
            )
        if self.held_over_skin_reason:
            return (
                None,
                True,
                "land the arm from over the skin (everyone must be clear of the needles first)",
            )
        return None, True, "land the awake arm"

    def execute_stop_or_land(self, *, land: bool) -> StopOrLandResult:
        if not land and self.active_scan and self.active_scan.status == "running":
            self._scan_stop()
            return StopOrLandResult(
                ok=True,
                status="cancelled",
                task=self.active_scan.model_copy(),
                message="Scan cancelled; the arm lifted off the skin and landed.",
            )
        if not land and self.active_draw and self.active_draw.status in ("running", "held"):
            self.active_draw.status = "cancelled"
            if self.disruptions.refused_landing_reason:
                reason = self.disruptions.refused_landing_reason
                self.active_draw.not_landed_reason = reason
                self.held_over_skin_reason = reason
                self.landed = False
                self._log("draw_cancel", landed=False, reason=reason)
                return StopOrLandResult(
                    ok=True,
                    status="held_over_skin",
                    task=self.active_draw.model_copy(),
                    held_over_skin_reason=reason,
                    message=f"Drawing cancelled, but the arm held still over the skin ({reason}). Clear the needles before landing.",
                )
            self.landed = True
            self.held_over_skin_reason = None
            self._log("draw_cancel", landed=True)
            self.emit_event("task_cancelled", f"Drawing {self.active_draw.design} cancelled and arm landed.", self.active_draw.task_id)
            return StopOrLandResult(
                ok=True,
                status="cancelled",
                task=self.active_draw.model_copy(),
                message="Drawing cancelled; the arm lifted off the skin and landed.",
            )
        if self.disruptions.refused_landing_reason and self.held_over_skin_reason is None:
            reason = self.disruptions.refused_landing_reason
            self.held_over_skin_reason = reason
            self._log("land_refused", reason=reason)
            return StopOrLandResult(
                ok=False,
                status="held_over_skin",
                held_over_skin_reason=reason,
                message=f"NOT landed: the arm holds still over the skin ({reason}). Move clear of the needles and ask to land again.",
                exit_code=3,
            )
        self.landed = True
        self.held_over_skin_reason = None
        self._log("land", ok=True)
        return StopOrLandResult(ok=True, status="landed", message="Arm landed and idle.")

    def calibration_parts(self) -> tuple[list[CalibrationPart], str | None]:
        tool = {"marker": "marker", "ultrasound_probe": "ultrasound probe"}.get(self.live_state().fitted_tool_kind or "", "pen")
        rows = []
        for part, name, minutes in (("overhead", "overhead camera", 8), ("wrist", "wrist cameras", 7), ("tool", tool, 10)):
            state, why = ("due", "it was last measured 9 days ago") if part in self.calib_due else ("current", "it was measured 1 day ago")
            if part == "tool" and self.calib_blocked:
                state, why = "blocked", self.calib_blocked
            rows.append(CalibrationPart(part=part, name=name, state=state, why=why, minutes=minutes,
                                        touches=part == "tool" and tool != "pen"))
        return rows, None

    def execute_calibrate(self, resume_from: str | None = None, *, parts: Sequence[str] = ()) -> CalibrateResult:
        pressed = f"{BUTTON_PRESSED * self.disruptions.estop_pressed} {STOP_PRESSED * self.disruptions.control_box_stop}"
        if (stop := stop_pressed_result("calibrate", pressed, resume_from)) is not None:
            return stop
        if self.palette_covered and {"wrist", "tool"} & set(parts):
            said = ("The overhead camera can't fully see the palette's fiducial, so check that nothing is covering it. I "
                    "have not started anything, so tell me once that is put right.")
            return CalibrateResult(ok=False, status="refused", spoken=said, message=said, exit_code=3)
        if self.active_draw and self.active_draw.status in ("running", "held"):
            return CalibrateResult(ok=False, status="refused", message="Busy: a drawing is running.", exit_code=6)
        if self.active_scan and self.active_scan.status == "running":
            return CalibrateResult(ok=False, status="refused", message="Busy: a scan is running.", exit_code=6)
        task = TaskSnapshot(
            task_id=self._next_task_id("cal"),
            verb="calibrate",
            status="running",
            step=resume_from or (parts[0] if parts else "register"),
            minutes=0.1,
        )
        self.active_calibrate = task
        self.landed = False
        self.stack_up = True   # setup starts a stack that is down
        self.calib_due.difference_update(parts)
        if resume_from or parts:
            self.calib_stale.discard(resume_from or "")
        else:
            self.calib_stale.clear()
        self._log("calibrate_start", resume_from=resume_from, parts=list(parts), task_id=task.task_id)
        self.emit_event("task_started", f"Calibration started at {task.step}.", task.task_id)
        return CalibrateResult(
            ok=True,
            status="started",
            task=task.model_copy(),
            resume_from=resume_from,
            message=f"Calibration started ({task.task_id}, step={task.step}, about 45 min).",
        )

    def explain_fault(self) -> CalibrateResult:
        return explain_fault_from_state(self.live_state())

    def restart_stack(self) -> CalibrateResult:
        refused = restart_refusal(self.live_state())
        if refused is not None:
            return refused
        if self.disruptions.control_box_stop and (stop := stop_pressed_result("restart_stack", STOP_PRESSED)) is not None:
            return stop
        self.stack_up = True
        self._log("restart_stack", ok=True)
        spoken = "The drawing software is running again. The arm is ready."
        return CalibrateResult(
            ok=True, status="restarted", action="restart_stack", spoken=spoken, message=spoken,
            fitted_tool=self.fitted_tool,
        )

    def stale_calibration_steps(self) -> list[str]:
        return [step for step in (*CALIB_STEPS, CARTRIDGE_STEP) if step in self.calib_stale]

    def calibrate_stale(self) -> CalibrateResult:
        stale = self.stale_calibration_steps()
        skipped = [step for step in CALIB_STEPS if step not in stale]
        if not stale:
            return stale_up_to_date()
        started = self.execute_calibrate(resume_from=stale[0])
        if started.ok:
            for step in stale:
                self.calib_stale.discard(step)
        if stale == [CARTRIDGE_STEP]:
            return cartridge_step_result(started)
        return stale_started(started, stale, skipped)

    def guide_tool_swap(self, target: ToolSwapTarget, *, apply: bool = False) -> CalibrateResult:
        state = self.live_state()
        busy = swap_busy_refusal(state)
        if busy is not None:
            return busy
        already = already_fitted_swap(state, target)
        if already is not None:
            return already
        if not apply:
            return guided_swap_result(state, target)
        tool_id = SWAP_TOOL_IDS[target]
        self.fitted_tool = tool_id
        self.fitted_tool_kind = target
        self.calib_due.update(["tool"] if SWAP_STALE_STEPS[target] else [])
        self._log("tool_swap", target=target, tool_id=tool_id)
        if self.disruptions.control_box_stop:   # the record is written, then the arm's software does not start
            self.stack_up = False
            stop = stop_pressed_result("guide_tool_swap", STOP_PRESSED, target=target, recorded=tool_id)
            assert stop is not None
            return stop
        return swapped_result(tool_id, target)

    def unread_events(self, events_since: int = 0) -> tuple[list[RobotEvent], int]:
        return [e.model_copy() for e in self.events if e.seq > events_since], self._event_seq

    def task_status(self, events_since: int = 0) -> TaskStatusResult:
        self._fail_running_draw()
        new_events, cursor = self.unread_events(events_since)
        return TaskStatusResult(
            ok=True,
            draw=self.active_draw.model_copy() if self.active_draw else None,
            calibrate=self.active_calibrate.model_copy() if self.active_calibrate else None,
            scan=self.active_scan.model_copy() if self.active_scan else None,
            event_cursor=cursor,
            events=new_events,
            message=f"{len(new_events)} unread event(s); cursor={cursor}.",
        )

    def milestone(self, name: str | None = None, note: str | None = None, at: str | None = None) -> MilestoneResult:
        if not name:
            lines = [f"{m['at']} {m['name']}{(' — ' + m['note']) if m['note'] else ''}" for m in self.milestones]
            return MilestoneResult(ok=True, timeline="\n".join(lines) or "No milestones recorded yet.")
        stamp = at or time.strftime("%H:%M")
        self.milestones.append({"name": name, "note": note or "", "at": stamp})
        self._log("milestone", name=name, note=note, at=stamp)
        return MilestoneResult(ok=True, recorded=name, timeline=f"Recorded {name} at {stamp}.")

    def rig_power(self, action: RigPowerAction = "status") -> RigPowerResult:
        if action == "status":
            state = "asleep" if self.rig_asleep else "awake"
            return RigPowerResult(
                ok=True,
                action="status",
                status=state,
                rig_asleep=self.rig_asleep,
                message=f"Rig is {state}.",
            )
        if action == "sleep":
            return self._rig_sleep()
        return self._rig_wake()

    def choose_place(self, place: str | None = None, spot: SpotWord | None = None) -> PlaceResult:
        chosen = choose_place(place) if place else PlaceResult(place=self.body_site)
        if chosen.ok:
            self.body_site = chosen.place
        self._log("choose_place", place=chosen.place, ok=chosen.ok, spot=spot)
        return chosen if not chosen.ok or spot is None else at_spot(chosen, self.choose_spot(spot))

    def constellation(self, action: ConstellationAction = "status") -> ConstellationResult:
        """The kiosk site's sticker patches: a forearm's wrist and elbow patches, all in view."""
        site, limb = self.body_site, [[197, 199, 270, 274], [198, 273]]
        self._log("constellation", step=action, site=site)
        kept = self.constellations.get(site)
        if action == "enroll":
            self.constellations[site] = limb
            return ConstellationResult(ok=True, action=action, status="enrolled", site=site, patches=limb,
                                       message="Enrolled 6 stickers in 2 patches, 176.2 mm apart.")
        if action == "forget":
            self.constellations.pop(site, None)
            return ConstellationResult(ok=True, action=action, status="forgotten" if kept else "not_enrolled",
                                       site=site)
        if action == "measure" and kept is None:
            return ConstellationResult(ok=False, action=action, status="refused", site=site, exit_code=3,
                                       message=f"nothing enrolled for {site}: enroll it first")
        if action == "measure":
            return ConstellationResult(ok=True, action=action, status="measured", site=site, patches=kept,
                                       clear_mm=138.0, message="Measured all 6 stickers, held still.")
        return ConstellationResult(ok=True, action=action, status="kept" if kept else "not_enrolled", site=site,
                                   patches=kept or [], in_view=sorted(m for p in limb for m in p))

    def _rig_sleep(self) -> RigPowerResult:
        draw_busy = self.active_draw and self.active_draw.status in ("running", "held")
        cal_busy = self.active_calibrate and self.active_calibrate.status == "running"
        scan_busy = self.active_scan and self.active_scan.status == "running"
        if draw_busy or cal_busy or scan_busy:
            return RigPowerResult(
                ok=False,
                action="sleep",
                status="busy",
                rig_asleep=self.rig_asleep,
                message="Rig sleep refused: an active draw or calibration run is in progress.",
                exit_code=6,
            )
        if not self.landed:
            return RigPowerResult(
                ok=False,
                action="sleep",
                status="refused",
                rig_asleep=self.rig_asleep,
                message="Rig sleep refused: the arm has not landed.",
                exit_code=3,
            )
        self.rig_asleep = True
        self._log("rig_sleep")
        self.emit_event("info", "Rig slept: camera and tracker services stopped; MCP remains online.")
        return RigPowerResult(
            ok=True,
            action="sleep",
            status="asleep",
            rig_asleep=True,
            message="Rig is asleep (camera/tracker services and demo window stopped; call rig_power(action='wake') to resume).",
        )

    def _rig_wake(self) -> RigPowerResult:
        self.rig_asleep = False
        self._log("rig_wake")
        self.emit_event("info", "Rig awake: camera and tracker services started.")
        return RigPowerResult(
            ok=True,
            action="wake",
            status="awake",
            rig_asleep=False,
            message="Rig is awake (camera and tracker services active).",
        )

    def execute_power_off(self) -> PowerOffResult:
        self.powered_off = True
        self.landed = True
        self.stack_up = False
        self._log("power_off")
        return PowerOffResult(
            ok=True,
            status="shutting_down",
            message="Powering off: arm landed, stack stopped, hosts shutting down in about a minute.",
        )

    def sim_list_scenarios(self, query: str | None = None, limit: int = 25) -> SimScenariosResult:
        return SimScenariosResult(ok=False, scenarios=[], count=0)

    def sim_run_scenario(
        self,
        scenario: str,
        *,
        runspec: str = "acceptance",
        seed: int | None = None,
    ) -> SimRunResult:
        return SimRunResult(
            ok=False,
            scenario=scenario,
            runspec=runspec,
            sim_mode="offline_fixture",
            message="sim_run_scenario requires backend=sim2.",
            exit_code=3,
        )

    def ultrasound_scan(
        self,
        action: UltrasoundScanAction = "status",
        site_id: str | None = None,
    ) -> UltrasoundScanResult:
        if action == "start":
            return self._scan_start(site_id)
        if action == "stop":
            return self._scan_stop()
        return self._scan_status()

    def prepare_scan(self, site_id: str | None) -> tuple[UltrasoundScanResult | None, str, ScanPlan | None]:
        site = scan_site_id(site_id, self.body_site)
        shape = self._scan_shape(site, self.fitted_tool) if site == self.body_site else None
        spot, where, _why = self._spot_for(shape) if shape is not None else (None, "", "")
        plan = ScanPlan(site=site, fitted_tool=self.fitted_tool, software_off=not self.stack_up, spot=spot)
        summary = f"an ultrasound scan of the {site_words(site)}" + (f", {where}" if where else "")
        return self._scan_start_refusal(starts_software=True), summary, plan

    def wake_for_scan(self) -> UltrasoundScanResult | None:
        if self.disruptions.control_box_stop:
            stop = stop_pressed_result("restart_stack", STOP_PRESSED, then="Once it is out, start the scan again.")
            assert stop is not None
            return UltrasoundScanResult(ok=False, action="start", status="refused", message=stop.message,
                                        narration=stop.message, exit_code=3)
        self.stack_up = True
        self._log("wake_for_scan", ok=True)
        return None

    def execute_scan(self, plan: ScanPlan) -> UltrasoundScanResult:
        return self.ultrasound_scan("start", plan.site)

    def _scan_start(self, site_id: str | None) -> UltrasoundScanResult:
        refused = self._scan_start_refusal()
        if refused is not None:
            return refused
        site = scan_site_id(site_id, self.body_site)
        task = TaskSnapshot(
            task_id=self._next_task_id("scan"), verb="ultrasound_scan", status="running",
            design=site, ops_done=0, ops_total=SCAN_PASSES, step="starting",
        )
        self.active_scan = task
        self.landed = False
        self.body_site = site
        narration = scan_narration(
            site_id=site, status="started", pass_n=0, contact=self.probe_contact,
            bone_visible=bone_seen(site, self.probe_bone_visible),
        )
        self._log("ultrasound_scan_start", site_id=site, task_id=task.task_id)
        self.emit_event("task_started", narration, task.task_id)
        return self._scan_result("start", "started", narration, task)

    def _scan_start_refusal(self, *, starts_software: bool = False) -> UltrasoundScanResult | None:
        if self.disruptions.estop_pressed:
            msg = "Safety gate refused: e-stop is pressed."
            return UltrasoundScanResult(ok=False, action="start", status="refused", message=msg, narration=msg, exit_code=3)
        if not self.stack_up and not starts_software:
            msg = "Robot stack is not running; bring it up before scanning."
            return UltrasoundScanResult(ok=False, action="start", status="refused", message=msg, narration=msg, exit_code=5)
        if self.rig_asleep:
            msg = "Rig is asleep. Call rig_power(action='wake') first."
            return UltrasoundScanResult(ok=False, action="start", status="refused", message=msg, narration=msg, exit_code=5)
        busy = self._scan_busy_message()
        if busy:
            return UltrasoundScanResult(ok=False, action="start", status="refused", message=busy, narration=busy, exit_code=6)
        refused = scan_refusal(
            action="start", fitted_tool=self.fitted_tool, fitted_kind=self._tool_kind(),
            link=self.probe_link, contact=self.probe_contact, phantom=self.scan_phantom,
        )
        if refused is None and (msg := self.scan_unseen):
            return UltrasoundScanResult(ok=False, action="start", status="refused", message=msg, narration=msg, exit_code=3)
        return refused

    def _scan_busy_message(self) -> str | None:
        if self.active_scan and self.active_scan.status == "running":
            return "A scan is already running."
        if self.active_draw and self.active_draw.status in ("running", "held"):
            return "A drawing is running; stop it before a scan."
        if self.active_calibrate and self.active_calibrate.status == "running":
            return "A calibration is running; a scan cannot start."
        return None

    def _scan_status(self) -> UltrasoundScanResult:
        task = self.active_scan
        if task is None or task.status != "running":
            return self._scan_idle_status()
        if self.scan_by_reads or not task.ops_done:
            self._advance_scan(task)
        status = "completed" if task.status == "completed" else "running"
        narration = scan_narration(
            site_id=task.design or self.body_site, status=status, pass_n=int(task.ops_done or 0),
            contact=self.probe_contact, bone_visible=bone_seen(task.design or self.body_site, self.probe_bone_visible),
        )
        task.step = narration
        if status == "completed":
            self.emit_event("task_finished", narration, task.task_id)
        else:
            self.emit_event("info", narration, task.task_id)
        return self._scan_result("status", status, narration, task)

    def _scan_idle_status(self) -> UltrasoundScanResult:
        task = self.active_scan
        if task is None:
            msg = "No scan is running."
            if self._tool_kind() == "ultrasound_probe":
                msg += " " + probe_words(self.probe_link, None, stack_up=self.stack_up)
            return UltrasoundScanResult(
                ok=True, action="status", status="idle", site_id=self.body_site, fitted_tool=self.fitted_tool,
                link=self.probe_link, contact=self.probe_contact, source=self.probe_source,
                message=msg, narration=msg,
            )
        status = "completed" if task.status == "completed" else "stopped"
        narration = task.step or scan_narration(
            site_id=task.design or self.body_site, status=status, pass_n=int(task.ops_done or 0),
            contact=self.probe_contact, bone_visible=bone_seen(task.design or self.body_site, self.probe_bone_visible),
        )
        return self._scan_result("status", status, narration, task)

    def _advance_scan(self, task: TaskSnapshot) -> None:
        done = min(SCAN_PASSES, int(task.ops_done or 0) + 1)
        task.ops_done = done
        if done >= SCAN_PASSES:
            task.status = "completed"
            self.landed = True

    def scan_turn(self) -> None:
        """Time passes for a scan that does not advance by being read: one pass."""
        task = self.active_scan
        if task is not None and task.status == "running":
            self._advance_scan(task)

    def _scan_stop(self) -> UltrasoundScanResult:
        task = self.active_scan
        if task is None or task.status != "running":
            msg = "No scan is running."
            return UltrasoundScanResult(
                ok=True, action="stop", status="idle", site_id=self.body_site, fitted_tool=self.fitted_tool,
                link=self.probe_link, contact=self.probe_contact, source=self.probe_source,
                task=task.model_copy() if task else None, message=msg, narration=msg,
            )
        task.status = "cancelled"
        self.landed = True
        narration = scan_narration(
            site_id=task.design or self.body_site, status="stopped", pass_n=int(task.ops_done or 0),
            contact=self.probe_contact, bone_visible=bone_seen(task.design or self.body_site, self.probe_bone_visible),
        )
        task.step = narration
        self._log("ultrasound_scan_stop", task_id=task.task_id)
        self.emit_event("task_cancelled", narration, task.task_id)
        return self._scan_result("stop", "stopped", narration, task)

    def _scan_result(
        self, action: UltrasoundScanAction, status: str, narration: str, task: TaskSnapshot,
    ) -> UltrasoundScanResult:
        progress = None if not task.ops_total else round(int(task.ops_done or 0) / float(task.ops_total), 3)
        events = [e.model_copy() for e in self.events[-5:]]
        return UltrasoundScanResult(
            ok=True, action=action, status=status,  # type: ignore[arg-type]
            site_id=task.design, narration=narration, fitted_tool=self.fitted_tool,
            link=self.probe_link, contact=0.0 if self.landed else self.probe_contact,
            bone_visible=bone_seen(task.design, self.probe_bone_visible),
            progress=progress, source=self.probe_source, task=task.model_copy(), events=events, message=narration,
        )

    def snapshot_world(self) -> dict[str, Any]:
        """Ground-truth world snapshot for outcome-based evaluators (withheld from agents)."""
        return {
            "palette": copy.deepcopy(self.palette_slots),
            "palette_levels_mm": copy.deepcopy(self.palette_levels_mm),
            "landed": self.landed,
            "rig_asleep": self.rig_asleep,
            "held_over_skin_reason": self.held_over_skin_reason,
            "powered_off": self.powered_off,
            "active_draw": self.active_draw.model_dump() if self.active_draw else None,
            "active_calibrate": self.active_calibrate.model_dump() if self.active_calibrate else None,
            "active_scan": self.active_scan.model_dump() if self.active_scan else None,
            "station_designs": [d.model_dump() for d in self.station_designs],
            "milestones": copy.deepcopy(self.milestones),
            "action_log": copy.deepcopy(self.action_log),
        }
