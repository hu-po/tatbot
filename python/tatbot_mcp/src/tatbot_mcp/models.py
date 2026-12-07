"""Structured Pydantic v2 models for the Tatbot MCP contract.

Every tool returns a typed model so MCP 2.x emits strict ``outputSchema`` definitions
and clients never parse brittle terminal strings.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ProfileKind = Literal["observe", "station", "sim"]
BackendKind = Literal["mock", "real", "sim2"]
ApprovalMode = Literal["elicit", "operator", "auto", "deny"]
CameraKind = Literal["overhead", "wrist_1", "wrist_2"]
RigPowerAction = Literal["status", "sleep", "wake"]
TaskVerb = Literal["draw", "calibrate", "sim_run"]
TaskStatusKind = Literal["none", "running", "held", "completed", "cancelled", "failed"]


class MotionApproval(BaseModel):
    """Structured MCP Elicitation schema for human confirmation of motion/power actions."""

    approve: bool = Field(description="True to authorize the robot action; False to refuse.")
    note: str = Field(default="", description="Optional operator note.")


class ApprovalRecord(BaseModel):
    """Immutable audit record of every motion/power approval decision."""

    action: str
    summary: str
    approved: bool
    mode: str
    note: str = ""
    timestamp_s: float = 0.0


class ArmSafetySnapshot(BaseModel):
    """Current safety and landing posture of the active drawing arm."""

    arm: str = "xarm"
    stack_up: bool = True
    estop_ok: bool = True
    latched: bool = False
    latch_reason: str = "none"
    controller_error: bool = False
    landed: bool = True
    held_over_skin_reason: str | None = None
    stencil_visible: bool = True
    ready_to_draw: bool = True
    blockers: list[str] = Field(default_factory=list)


class TaskSnapshot(BaseModel):
    """Durable state for a long-running robot or simulation task (MCP Tasks pattern)."""

    task_id: str | None = None
    verb: TaskVerb = "draw"
    status: TaskStatusKind = "none"
    design: str | None = None
    program: str | None = None
    rehearse: bool = False
    minutes: float = 0.0
    ops_done: int = 0
    ops_total: int | None = None
    step: str | None = None
    held_reason: str | None = None
    error: str | None = None
    not_landed_reason: str | None = None


class RobotEvent(BaseModel):
    """Monotonically sequenced asynchronous event (run ended, held, e-stop, move)."""

    seq: int
    kind: Literal["task_started", "task_held", "task_finished", "task_failed", "task_cancelled", "safety", "info"]
    message: str
    task_id: str | None = None
    timestamp_s: float = 0.0


class LiveState(BaseModel):
    """Canonical compact live-state envelope shared by tools and ``tatbot://state/live``."""

    backend: BackendKind
    profile: ProfileKind
    reachable: bool = True
    unreachable_reason: str | None = None
    rig_asleep: bool = False
    arm: ArmSafetySnapshot = Field(default_factory=ArmSafetySnapshot)
    active_draw: TaskSnapshot | None = None
    active_calibrate: TaskSnapshot | None = None
    palette: dict[str, str] = Field(default_factory=dict)
    event_cursor: int = 0
    recent_events: list[RobotEvent] = Field(default_factory=list)


class RobotStateResult(BaseModel):
    """Structured output for ``robot_state``."""

    ok: bool = True
    detail: Literal["summary", "hardware", "stencil"] = "summary"
    state: LiveState
    report: str = ""
    exit_code: int = 0
    error: str | None = None


class CameraSnapshotResult(BaseModel):
    """Structured metadata paired with native MCP ``ImageContent`` from ``camera_snapshot``."""

    ok: bool = True
    camera: CameraKind = "overhead"
    sensor: str = ""
    width: int = 0
    height: int = 0
    mime_type: str = "image/jpeg"
    stamp_ns: int = 0
    bytes_len: int = 0
    source: str = ""
    message: str = ""
    exit_code: int = 0
    error: str | None = None


class DesignEntry(BaseModel):
    """One drawable event or generated station design."""

    name: str
    kind: Literal["demo", "station"]
    summary: str = ""
    minutes: int | None = None
    default: bool = False
    inks: list[str] = Field(default_factory=list)


class DesignsResult(BaseModel):
    """Structured output for ``designs`` (list or show)."""

    ok: bool = True
    action: Literal["list", "show"] = "list"
    designs: list[DesignEntry] = Field(default_factory=list)
    shown: DesignEntry | None = None
    preview_ready: bool = False
    missing_inks: list[str] = Field(default_factory=list)
    message: str = ""
    exit_code: int = 0


class MakeDesignResult(BaseModel):
    """Structured output for ``make_design``."""

    ok: bool = True
    design: str | None = None
    size_mm: int = 35
    colour: bool = False
    strokes: int | None = None
    minutes: int | None = None
    inks: list[str] = Field(default_factory=list)
    missing_inks: list[str] = Field(default_factory=list)
    message: str = ""
    exit_code: int = 0


class PaletteResult(BaseModel):
    """Structured output for ``palette`` read/update."""

    ok: bool = True
    slots: dict[str, str] = Field(default_factory=dict)
    levels_mm: dict[str, float] = Field(default_factory=dict)
    message: str = ""
    exit_code: int = 0


class DrawResult(BaseModel):
    """Structured output for ``draw`` (start, rehearse, or resume)."""

    ok: bool
    status: Literal[
        "started",
        "resumed",
        "needs_long_confirmation",
        "missing_inks",
        "approval_declined",
        "approval_required",
        "refused",
        "failed",
    ]
    task: TaskSnapshot | None = None
    design: str | None = None
    minutes: int | None = None
    missing_inks: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)
    message: str = ""
    exit_code: int = 0


class StopOrLandResult(BaseModel):
    """Structured output for ``stop_or_land``."""

    ok: bool
    status: Literal[
        "cancelled",
        "landed",
        "already_landed",
        "held_over_skin",
        "calibration_active",
        "approval_declined",
        "approval_required",
        "failed",
    ]
    task: TaskSnapshot | None = None
    held_over_skin_reason: str | None = None
    message: str = ""
    exit_code: int = 0


class CalibrateResult(BaseModel):
    """Structured output for ``calibrate``."""

    ok: bool
    status: Literal["started", "approval_declined", "approval_required", "refused", "failed"]
    task: TaskSnapshot | None = None
    resume_from: str | None = None
    message: str = ""
    exit_code: int = 0


class TaskStatusResult(BaseModel):
    """Structured output for ``task_status`` (durable Tasks + event inbox)."""

    ok: bool = True
    draw: TaskSnapshot | None = None
    calibrate: TaskSnapshot | None = None
    event_cursor: int = 0
    events: list[RobotEvent] = Field(default_factory=list)
    message: str = ""


class MilestoneResult(BaseModel):
    """Structured output for ``milestone``."""

    ok: bool = True
    recorded: str | None = None
    timeline: str = ""
    warning: str | None = None
    exit_code: int = 0


class RigPowerResult(BaseModel):
    """Structured output for ``rig_power`` (status, sleep, or wake)."""

    ok: bool
    action: RigPowerAction = "status"
    status: Literal[
        "awake",
        "asleep",
        "unknown",
        "approval_declined",
        "approval_required",
        "refused",
        "busy",
        "failed",
    ]
    rig_asleep: bool = False
    nodes: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    message: str = ""
    exit_code: int = 0


class PowerOffResult(BaseModel):
    """Structured output for ``power_off``."""

    ok: bool
    status: Literal["shutting_down", "approval_declined", "approval_required", "refused", "failed"]
    message: str = ""
    exit_code: int = 0


class SimScenarioEntry(BaseModel):
    """One discoverable simulation scenario in ``config/sim2/scenarios/``."""

    id: str
    path: str
    title: str = ""
    tool_id: str = "fitted"
    max_sim_s: float | None = None
    moving: bool = False


class SimScenariosResult(BaseModel):
    """Structured output for ``sim_list_scenarios`` (``sim`` profile only)."""

    ok: bool = True
    scenarios: list[SimScenarioEntry] = Field(default_factory=list)
    count: int = 0
    sim_mode: Literal["offline_fixture", "live_cli"] = "offline_fixture"


class SimMetrics(BaseModel):
    """Tatbot's four unbundled sim-bench objectives (Time, Accuracy, Robustness, Safety)."""

    sim_time_s: float = 0.0
    holds_share: float | None = None
    lateral_p50_mm: float | None = None
    lateral_p90_mm: float | None = None
    depth_p50_mm: float | None = None
    false_stops: int = 0
    recovered_move: bool | None = None
    safety_breaches: list[str] = Field(default_factory=list)
    passed_safety: bool = True


class SimRunResult(BaseModel):
    """Structured output for ``sim_run_scenario`` (``sim`` profile only)."""

    ok: bool
    scenario: str
    runspec: str
    sim_mode: Literal["offline_fixture", "live_cli"]
    run_id: str | None = None
    disruptions_active: dict[str, Any] = Field(default_factory=dict)
    metrics: SimMetrics = Field(default_factory=SimMetrics)
    message: str = ""
    exit_code: int = 0


class DisruptionConfig(BaseModel):
    """EmbodiVerse-style M x O x E hidden operational disruption specification.

    The backend applies these faults without exposing the disruption config to the agent.
    """

    # M (Model / kinematic / tool state mismatches)
    tool_slip_mm: float = 0.0
    refused_landing_reason: str | None = None
    # O (Observation / perception / telemetry degradations)
    stencil_lost: bool = False
    wrist_camera_dropped: str | None = None
    hardware_unreachable: bool = False
    camera_offline: bool = False
    # E (Execution / interlock / command faults)
    estop_pressed: bool = False
    arm_latched_reason: str | None = None
    draw_exit_code: int = 0
    draw_error_message: str | None = None
    command_delay_s: float = 0.0
