"""Deterministic state-machine backend with M x O x E disruption injection.

Used for fast offline evaluation, unit/protocol tests, and reproducible agent
benchmarking without touching physical robot hardware.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from tatbot_mcp._png import make_synthetic_png
from tatbot_mcp.backend import (
    DEFAULT_DEMO_CATALOG,
    DEFAULT_PALETTE,
    LIVE_DEMO_MIN,
    normalize_design_key,
    parse_palette_updates,
)
from tatbot_mcp.models import (
    ArmSafetySnapshot,
    BackendKind,
    CalibrateResult,
    CameraKind,
    CameraSnapshotResult,
    DesignEntry,
    DesignsResult,
    DisruptionConfig,
    DrawResult,
    LiveState,
    MakeDesignResult,
    MilestoneResult,
    PaletteResult,
    PowerOffResult,
    ProfileKind,
    RigPowerAction,
    RigPowerResult,
    RobotEvent,
    RobotStateResult,
    SimRunResult,
    SimScenariosResult,
    StopOrLandResult,
    TaskSnapshot,
    TaskStatusResult,
)

SHORT_ALTERNATIVES = ["lettering-top", "lettering-bottom"]


@dataclass
class MockBackend:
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
    landed: bool = True
    stack_up: bool = True
    held_over_skin_reason: str | None = None
    rig_asleep: bool = False
    powered_off: bool = False
    milestones: list[dict[str, str]] = field(default_factory=list)
    events: list[RobotEvent] = field(default_factory=list)
    action_log: list[dict[str, Any]] = field(default_factory=list)
    _task_counter: int = 0
    _event_seq: int = 0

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
            blockers.append("drawing stack is down")
        if self.rig_asleep:
            blockers.append("rig is asleep (call rig_power(action='wake') first)")
        if d.estop_pressed:
            blockers.append("e-stop is pressed (twist the button out)")
        if d.arm_latched_reason:
            blockers.append(f"arm is latched ({d.arm_latched_reason})")
        if self.held_over_skin_reason and not self.landed:
            blockers.append("arm holds over skin after refused landing (clear needles before landing)")
        if d.page_lost:
            blockers.append("overhead camera does not see the constellation")
        if self.active_draw and self.active_draw.status in ("running", "held"):
            blockers.append("a drawing is running")
        if self.active_calibrate and self.active_calibrate.status == "running":
            blockers.append("a calibration is running")
        return ArmSafetySnapshot(
            stack_up=self.stack_up,
            estop_ok=not d.estop_pressed,
            latched=bool(d.arm_latched_reason),
            latch_reason=d.arm_latched_reason or "none",
            landed=self.landed,
            held_over_skin_reason=self.held_over_skin_reason if not self.landed else None,
            page_visible=not d.page_lost,
            ready_to_draw=not blockers and not d.hardware_unreachable,
            blockers=blockers,
        )

    def live_state(self) -> LiveState:
        """Return compact live state (never leaking hidden disruption config directly)."""
        if self.disruptions.hardware_unreachable:
            return LiveState(
                backend=self.kind,
                profile=self.profile,
                reachable=False,
                unreachable_reason="ros node did not respond within timeout",
                palette=dict(self.palette_slots),
                event_cursor=self._event_seq,
                recent_events=self.events[-5:],
            )
        return LiveState(
            backend=self.kind,
            profile=self.profile,
            reachable=True,
            rig_asleep=self.rig_asleep,
            arm=self._arm_safety(),
            active_draw=self.active_draw.model_copy() if self.active_draw else None,
            active_calibrate=self.active_calibrate.model_copy() if self.active_calibrate else None,
            palette=dict(self.palette_slots),
            event_cursor=self._event_seq,
            recent_events=self.events[-5:],
        )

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
        summary = "Ready to draw." if state.arm.ready_to_draw else f"Not ready: {'; '.join(state.arm.blockers)}."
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
            sensor=f"{self.kind}_{camera}",
            width=width,
            height=height,
            mime_type="image/png",
            stamp_ns=int(time.time() * 1e9),
            bytes_len=len(png),
            source=f"{self.kind}_synthetic",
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
        held = {v for k, v in self.palette_slots.items() if k != "CUP" and v not in ("none", "absent")}
        missing = [ink for ink in entry.inks if ink not in held]
        if len(entry.inks) > 1 and self.palette_slots.get("CUP") != "water":
            missing.append("water (in CUP)")
        return missing

    def designs(self, action: Literal["list", "show"] = "list", design: str | None = None) -> DesignsResult:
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
        return DesignsResult(
            ok=True,
            action="show",
            shown=entry.model_copy(),
            preview_ready=True,
            message=f"{entry.name} is on screen (about {entry.minutes} min; inks: {', '.join(entry.inks)}).",
        )

    def make_design(self, subject: str, size_mm: int = 35, colour: bool = False) -> MakeDesignResult:
        clamped = max(20, min(60, int(size_mm)))
        slug = "-".join(subject.strip().lower().split()[:4]) or "custom"
        name = f"generated-{len(self.station_designs) + 1:02d}-{slug}"
        inks = ["bright_red", "true_black"] if colour else ["true_black"]
        minutes = 16 if colour else max(5, round(clamped / 5))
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
        missing = self._missing_inks_for(entry)
        self._log("make_design", design=name, subject=subject, size_mm=clamped, colour=colour)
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

    def prepare_draw(
        self,
        design: str | None = None,
        *,
        in_air: bool = False,
        dry_dips: str | None = None,
        long_ok: bool = False,
        resume: bool = False,
        from_stroke: str | None = None,
    ) -> tuple[DrawResult | None, str]:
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
            )
        if dry_dips and not in_air:
            return DrawResult(ok=False, status="refused", message="dry_dips requires in_air=True.", exit_code=2), ""
        if resume:
            return self._prepare_resume(from_stroke)
        entry = self._find_design(design)
        if entry is None:
            return (
                DrawResult(ok=False, status="refused", message=f"No design named '{design or ''}'.", exit_code=2),
                "",
            )
        missing = self._missing_inks_for(entry)
        if missing and not in_air:
            return (
                DrawResult(
                    ok=False,
                    status="missing_inks",
                    design=entry.name,
                    minutes=entry.minutes,
                    missing_inks=missing,
                    message=f"{entry.name} needs {', '.join(missing)}; load it and update palette first.",
                    exit_code=2,
                ),
                "",
            )
        if (entry.minutes or 0) > LIVE_DEMO_MIN and not long_ok and not entry.default:
            return (
                DrawResult(
                    ok=False,
                    status="needs_long_confirmation",
                    design=entry.name,
                    minutes=entry.minutes,
                    alternatives=list(SHORT_ALTERNATIVES),
                    message=(
                        f"{entry.name} takes about {entry.minutes} min (over the {LIVE_DEMO_MIN} min live-demo limit). "
                        f"Tell the person the duration and offer {', '.join(SHORT_ALTERNATIVES)} (~9 min) or a new 30-40 mm design; "
                        "call draw with long_ok=True only after they confirm."
                    ),
                    exit_code=3,
                ),
                "",
            )
        mode = f" in the air (dry dips over {dry_dips.upper()})" if (in_air and dry_dips) else (" in the air (no ink)" if in_air else "")
        return None, f"{entry.name}{mode}, about {entry.minutes or '?'} min"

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
    ) -> DrawResult:
        gate_fail = self._check_motion_interlocks()
        if gate_fail is not None:
            return gate_fail
        if self.disruptions.draw_exit_code:
            code = self.disruptions.draw_exit_code
            msg = self.disruptions.draw_error_message or f"draw refused by backend (exit {code})"
            return DrawResult(ok=False, status="refused" if code == 3 else "failed", design=design, message=msg, exit_code=code)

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
        return None

    def prepare_stop_or_land(self) -> tuple[StopOrLandResult | None, bool, str]:
        if self.active_draw and self.active_draw.status in ("running", "held"):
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

    def execute_calibrate(self, resume_from: str | None = None) -> CalibrateResult:
        if self.disruptions.estop_pressed:
            return CalibrateResult(ok=False, status="refused", message="Safety gate refused: e-stop is pressed.", exit_code=3)
        if self.active_draw and self.active_draw.status in ("running", "held"):
            return CalibrateResult(ok=False, status="refused", message="Busy: a drawing is running.", exit_code=6)
        task = TaskSnapshot(
            task_id=self._next_task_id("cal"),
            verb="calibrate",
            status="running",
            step=resume_from or "register",
            minutes=0.1,
        )
        self.active_calibrate = task
        self.landed = False
        self._log("calibrate_start", resume_from=resume_from, task_id=task.task_id)
        self.emit_event("task_started", f"Calibration started at {task.step}.", task.task_id)
        return CalibrateResult(
            ok=True,
            status="started",
            task=task.model_copy(),
            resume_from=resume_from,
            message=f"Calibration started ({task.task_id}, step={task.step}, about 45 min).",
        )

    def task_status(self, events_since: int = 0) -> TaskStatusResult:
        new_events = [e.model_copy() for e in self.events if e.seq > events_since]
        return TaskStatusResult(
            ok=True,
            draw=self.active_draw.model_copy() if self.active_draw else None,
            calibrate=self.active_calibrate.model_copy() if self.active_calibrate else None,
            event_cursor=self._event_seq,
            events=new_events,
            message=f"{len(new_events)} unread event(s); cursor={self._event_seq}.",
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

    def _rig_sleep(self) -> RigPowerResult:
        draw_busy = self.active_draw and self.active_draw.status in ("running", "held")
        cal_busy = self.active_calibrate and self.active_calibrate.status == "running"
        if draw_busy or cal_busy:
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
        driver: Literal["batch", "ros"] = "batch",
    ) -> SimRunResult:
        return SimRunResult(
            ok=False,
            scenario=scenario,
            runspec=runspec,
            sim_mode="offline_fixture",
            message="sim_run_scenario requires backend=sim2.",
            exit_code=3,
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
            "station_designs": [d.model_dump() for d in self.station_designs],
            "milestones": copy.deepcopy(self.milestones),
            "action_log": copy.deepcopy(self.action_log),
        }
