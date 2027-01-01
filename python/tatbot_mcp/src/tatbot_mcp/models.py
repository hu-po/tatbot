"""Structured Pydantic v2 models for the Tatbot MCP contract.

A tool whose return annotation is one of these models gets a strict MCP ``outputSchema``.
``camera_snapshot`` and ``designs`` put the same models in ``structured_content`` and may
attach an image, so they advertise no ``outputSchema``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ProfileKind = Literal["observe", "station", "sim"]
BackendKind = Literal["mock", "real", "sim2"]
ApprovalMode = Literal["elicit", "operator", "auto", "deny"]
CameraKind = Literal["overhead", "wrist_1", "wrist_2"]
PictureKind = Literal["overhead", "wrist_1", "wrist_2", "drawing"]   # drawing: the wrist camera flown over it
RigPowerAction = Literal["status", "sleep", "wake"]
ConstellationAction = Literal["status", "enroll", "measure", "forget"]
UltrasoundScanAction = Literal["start", "status", "stop"]
UltrasoundScanRefusal = Literal["probe_not_fitted", "probe_not_linked", "probe_not_touching"]
CalibrateAction = Literal["calibrate", "check", "explain_fault", "restart_stack", "guide_tool_swap"]
CalibrateWhat = Literal["due", "tool", "overhead_camera", "wrist_cameras", "cameras", "everything"]
ToolSwapTarget = Literal["marker", "ultrasound_probe"]
TaskVerb = Literal["draw", "calibrate", "sim_run", "ultrasound_scan"]
TaskStatusKind = Literal["none", "running", "held", "completed", "cancelled", "failed"]
ToolKind = Literal["rotary_pen", "marker", "ultrasound_probe", "laser", "unknown"]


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
    control_box_stop: bool = False   # that error is the red button on the arm's control box, in or since released
    landed: bool | None = True   # None: the arm's program is off, so nobody knows
    held_over_skin_reason: str | None = None
    page_visible: bool | None = True   # None: as above
    overhead_moved: bool = False   # since it was calibrated: a run holds for it as it starts, so the chat starts none
    ready_to_draw: bool = False  # only a computed snapshot says ready
    blockers: list[str] = Field(default_factory=list)   # what stops a drawing
    calibration_blockers: list[str] = Field(default_factory=list)   # what stops a calibration: it needs no stickers
    # in view, and starts a stack that is down

    @classmethod
    def unreachable(cls, reason: str) -> ArmSafetySnapshot:
        """The robot did not answer: nothing about the arm is known, so it is not ready."""
        why = [f"robot unreachable ({reason}); the arm's state is unknown"]
        return cls(blockers=why, calibration_blockers=list(why))


class TaskSnapshot(BaseModel):
    """Durable state for a long-running robot or simulation task (MCP Tasks pattern)."""

    task_id: str | None = None
    verb: TaskVerb = "draw"
    status: TaskStatusKind = "none"
    design: str | None = None
    program: str | None = None
    rehearse: bool = False
    minutes: float = 0.0
    ops_done: int = 0   # strokes, or a scan's passes: no change of tool and no dip. A resumed run counts the earlier ones too
    ops_total: int | None = None
    drew: bool = False   # its lines, or part of one, are on the skin: also those of the run it went on with
    step: str | None = None
    held_reason: str | None = None
    error: str | None = None
    not_landed_reason: str | None = None
    refused: bool = False   # it failed before it did anything it was asked to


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
    fitted_tool: str | None = None
    fitted_tool_kind: ToolKind = "unknown"
    faults: list[str] = Field(default_factory=list)
    active_scan: TaskSnapshot | None = None
    # The arm computer's Wi-Fi link to the ultrasound probe, which is on when joined: known with the arm's software off too.
    probe_wifi: Literal["joined", "away"] | None = None
    palette: dict[str, str] = Field(default_factory=dict)
    event_cursor: int = 0
    recent_events: list[RobotEvent] = Field(default_factory=list)


class RobotStateResult(BaseModel):
    """Structured output for ``robot_state``."""

    ok: bool = True
    detail: Literal["summary", "hardware", "page"] = "summary"
    state: LiveState
    report: str = ""
    exit_code: int = 0
    error: str | None = None


class CameraSnapshotResult(BaseModel):
    """Structured metadata paired with native MCP ``ImageContent`` from ``camera_snapshot``."""

    ok: bool = True
    camera: PictureKind = "overhead"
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
    # A new design's pictures to pick from, each a design of its own (the first is `design`); empty for one.
    options: list[str] = Field(default_factory=list)
    message: str = ""
    exit_code: int = 0


class SkinPreviewResult(BaseModel):
    """Structured output for ``preview_on_skin`` (advisory visual preview only)."""

    ok: bool = True
    design: str | None = None
    placement: str = "center of the inner forearm"
    width_mm: int = 50
    mime_type: str = "image/png"
    advisory_only: bool = True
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


class CalibrationPart(BaseModel):
    """One part of the rig's calibration, as `tatbot ros setup --due` reports it."""

    part: Literal["overhead", "wrist", "tool"]
    name: str
    state: Literal["due", "current", "blocked"]
    why: str
    minutes: int
    touches: bool = False   # the tool meets the palette's touch probe
    moved: bool = False     # the overhead camera no longer stands where its calibration has it


class CalibrateResult(BaseModel):
    """Structured output for ``calibrate``, including kiosk self-service actions."""

    ok: bool
    status: Literal[
        "started",
        "explained",
        "restarted",
        "up_to_date",
        "guided",
        "swapped",
        "approval_declined",
        "approval_required",
        "refused",
        "failed",
    ]
    task: TaskSnapshot | None = None
    resume_from: str | None = None
    action: CalibrateAction = "calibrate"
    spoken: str = ""
    ran_steps: list[str] = Field(default_factory=list)
    skipped_steps: list[str] = Field(default_factory=list)
    checklist: list[str] = Field(default_factory=list)
    faults: list[str] = Field(default_factory=list)
    fitted_tool: str | None = None
    target: ToolSwapTarget | None = None
    message: str = ""
    exit_code: int = 0


class TaskStatusResult(BaseModel):
    """Structured output for ``task_status`` (durable Tasks + event inbox)."""

    ok: bool = True
    draw: TaskSnapshot | None = None
    calibrate: TaskSnapshot | None = None
    scan: TaskSnapshot | None = None
    event_cursor: int = 0
    events: list[RobotEvent] = Field(default_factory=list)
    message: str = ""


class UltrasoundScanResult(BaseModel):
    """Structured output for ``ultrasound_scan`` (start, narrate, or stop a scan)."""

    ok: bool
    action: UltrasoundScanAction = "status"
    status: Literal["idle", "started", "running", "completed", "stopped", "refused", "failed"]
    site_id: str | None = None
    refusal_reason: UltrasoundScanRefusal | None = None
    narration: str = ""
    fitted_tool: str | None = None
    link: str | None = None
    contact: float | None = None
    bone_visible: bool | None = None
    progress: float | None = None
    source: str | None = None
    task: TaskSnapshot | None = None
    events: list[RobotEvent] = Field(default_factory=list)
    message: str = ""
    exit_code: int = 0


class MilestoneResult(BaseModel):
    """Structured output for ``milestone``."""

    ok: bool = True
    recorded: str | None = None
    timeline: str = ""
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


class PlaceResult(BaseModel):
    """Structured output for ``choose_place``: where drawings go from now on."""

    ok: bool = True
    place: str
    body_site: str | None = None   # the part of a body it is drawn as; None for the block
    works_on: Literal["person", "practice"] | None = None
    spot: str | None = None        # where on it, in words, when one was asked for
    message: str = ""
    exit_code: int = 0


class SpotResult(BaseModel):
    """Where on the limb the next drawing or scan goes."""

    ok: bool = True
    spot: str = ""        # in words, from the middle: "35 mm toward the wrist"
    message: str = ""
    exit_code: int = 0


class ConstellationResult(BaseModel):
    """Structured output for ``constellation``: the sticker patches kept for the kiosk's body site."""

    ok: bool
    action: ConstellationAction = "status"
    status: Literal["enrolled", "measured", "kept", "not_enrolled", "forgotten", "refused", "failed"]
    site: str | None = None
    patches: list[list[int]] = Field(default_factory=list)
    in_view: list[int] | None = None   # None: not read (a refusal's empty list read as "no sticker in view")
    clear_mm: float | None = None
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
    sim_mode: Literal["offline_fixture", "live_cli", "replay"] = "offline_fixture"


class SimMetrics(BaseModel):
    """Tatbot's four unbundled sim-bench objectives (Time, Accuracy, Robustness, Safety)."""

    sim_time_s: float = 0.0
    holds_share: float | None = None
    lateral_p50_mm: float | None = None
    lateral_p90_mm: float | None = None
    depth_p50_mm: float | None = None
    false_stops: int | None = 0
    recovered_move: bool | None = None
    safety_breaches: list[str] = Field(default_factory=list)
    passed_safety: bool = True


class SimRunResult(BaseModel):
    """Structured output for ``sim_run_scenario`` (``sim`` profile only)."""

    ok: bool
    scenario: str
    runspec: str
    sim_mode: Literal["offline_fixture", "live_cli", "replay"]
    run_id: str | None = None
    metrics: SimMetrics | None = Field(default_factory=SimMetrics)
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
    page_lost: bool = False
    wrist_camera_dropped: str | None = None
    hardware_unreachable: bool = False
    camera_offline: bool = False
    # E (Execution / interlock / command faults)
    estop_pressed: bool = False
    control_box_stop: bool = False  # the arm's own red button is in: no live field shows it, and a start is refused
    arm_latched_reason: str | None = None
    draw_fails_with: str | None = None  # a started drawing fails with this cause, found at the next look at the robot
    design_error: str | None = None  # the picture service is down: making or editing a design fails with this
    command_delay_s: float = 0.0
