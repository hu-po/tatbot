"""Backend protocol and shared domain constants for Tatbot MCP.

All backends (``mock``, ``real``, ``sim2``) implement the exact same ``RobotBackend``
protocol so any agent harness can swap between fast offline evaluation, physics
simulation, and the live rig with zero prompt or tool-schema changes.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from tatbot_mcp.models import (
    BackendKind,
    CalibrateAction,
    CalibrateResult,
    CalibrationPart,
    CameraKind,
    CameraSnapshotResult,
    ConstellationAction,
    ConstellationResult,
    DesignEntry,
    DesignsResult,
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
    SpotResult,
    StopOrLandResult,
    TaskSnapshot,
    TaskStatusResult,
    ToolKind,
    ToolSwapTarget,
    UltrasoundScanAction,
    UltrasoundScanResult,
)
from tatbot_mcp.scan_sites import site_words
from tatbot_mcp.spots import SpotWord

_TOOL_KIND_RE = re.compile(r"^kind:\s*([a-z_]+)\s*$", re.MULTILINE)
_KNOWN_TOOL_KINDS: frozenset[str] = frozenset({"rotary_pen", "marker", "ultrasound_probe", "laser"})


def tool_kind_for(tool_id: str | None, repo_root: Path | None = None) -> ToolKind:
    """Resolve a fitted tool's canonical kind from ``config/tools/<id>.yaml`` (with safe fallback)."""
    if not tool_id:
        return "unknown"
    if repo_root is not None:
        datasheet = repo_root / "config" / "tools" / f"{tool_id}.yaml"
        if datasheet.is_file():
            with contextlib.suppress(OSError):
                match = _TOOL_KIND_RE.search(datasheet.read_text(encoding="utf-8"))
                if match and match.group(1) in _KNOWN_TOOL_KINDS:
                    return match.group(1)  # type: ignore[return-value]
    low = tool_id.lower()
    if "marker" in low or "paint-stick" in low or "paint_stick" in low:
        return "marker"
    if "ultrasound" in low or "eagleview" in low:
        return "ultrasound_probe"
    if "laser" in low:
        return "laser"
    if low.startswith("lutin-"):
        return "rotary_pen"
    return "unknown"

LIVE_DEMO_MIN = 10
# Same share the kiosk uses: below this the probe reads as in air.
IN_AIR_CONTACT = 0.05
SCAN_PASSES = 4
DEFAULT_SCAN_SITE = "forearm:right"
LIFTED = " The probe is off the skin and the arm has moved away."

CALIB_STEPS: tuple[str, ...] = ("register", "overhead", "station", "height", "gauge", "page")
SWAP_TOOL_IDS: dict[str, str] = {
    "marker": "kasimir-felt-marker",
    "ultrasound_probe": "eagleview-dual-linear",   # until the kiosk has seen which head the arm had last
}
CARTRIDGE_STEP = "cartridge"   # `tatbot ros setup --cartridge-only`: the fitted pen's short calibration
SWAP_STALE_STEPS: dict[str, tuple[str, ...]] = {"marker": (CARTRIDGE_STEP,), "ultrasound_probe": ()}   # a probe has no wrist gauge

DEFAULT_PALETTE: dict[str, str] = {
    "CUP": "water",
    "L1": "none",
    "L2": "true_black",
    "M1": "none",
    "M2": "bright_red",
    "S1": "none",
    "S2": "none",
}

# Short names of the installed palette (config/palette.yaml): three large, four medium,
# ten small, and the rinse cup. A dip names the same caps, without the cup.
_PALETTE_CAP_RE = re.compile(r"L[1-3]|M[1-4]|S(?:[1-9]|10)")


def is_palette_slot(name: str) -> bool:
    """True for a cap the palette has, or the rinse cup (CUP)."""
    token = name.strip().upper()
    return token == "CUP" or _PALETTE_CAP_RE.fullmatch(token) is not None

# Short names in the mock world. The real palette write does not use this table:
# ``station-inks`` maps the same words onto catalog ids in config/inks.yaml.
INK_ALIASES: dict[str, str] = {
    "black": "true_black",
    "kuro": "kuro_sumi_black",
    "red": "bright_red",
    "white": "snow_white",
    "blue": "true_blue",
    "green": "bright_green",
    "pink": "bright_pink",
    "water": "water",
    "empty": "none",
    "none": "none",
    "absent": "absent",
}

DEFAULT_DEMO_CATALOG: tuple[DesignEntry, ...] = (
    DesignEntry(
        name="antler-tatbot",
        kind="demo",
        summary=(
            "DEFAULT for Antler: tatbot self-portrait drawing a red heart, badge, "
            "hello AntlerVC in red outlined in black"
        ),
        minutes=140,
        default=True,
        inks=["bright_red", "true_black"],
    ),
    DesignEntry(
        name="austin-skyline",
        kind="demo",
        summary=(
            "DEFAULT for Austin Robotics: AR badge in blue, bats over Austin skyline and bridge, "
            "hello AustinRobotics in blue outlined in black"
        ),
        minutes=150,
        default=True,
        inks=["true_blue", "true_black"],
    ),
    DesignEntry(
        name="lettering-top",
        kind="demo",
        summary="short: hello and AntlerVC in red, top half of lettering",
        minutes=9,
        default=False,
        inks=["bright_red", "true_black"],
    ),
    DesignEntry(
        name="lettering-bottom",
        kind="demo",
        summary="short: i am tatbot and a red heart, bottom half of lettering",
        minutes=9,
        default=False,
        inks=["bright_red", "true_black"],
    ),
    DesignEntry(
        name="antler-logo",
        kind="demo",
        summary="Antler lettering: framed badge, hello, AntlerVC in red, i am tatbot, red heart",
        minutes=32,
        default=False,
        inks=["bright_red", "true_black"],
    ),
    DesignEntry(
        name="austin-logo",
        kind="demo",
        summary="Austin Robotics lettering: AR triangle badge, hello, AustinRobotics in blue, heart",
        minutes=34,
        default=False,
        inks=["true_blue", "true_black"],
    ),
    DesignEntry(
        name="seigaiha-red",
        kind="demo",
        summary="Seigaiha wave background in red and black",
        minutes=25,
        default=False,
        inks=["bright_red", "true_black"],
    ),
    DesignEntry(
        name="truchet-blue",
        kind="demo",
        summary="Truchet arc background in blue and black",
        minutes=22,
        default=False,
        inks=["true_blue", "true_black"],
    ),
    DesignEntry(
        name="antler-lattice",
        kind="demo",
        summary="legacy lattice design with white line (not a default)",
        minutes=28,
        default=False,
        inks=["snow_white", "bright_red", "true_black"],
    ),
)


def normalize_design_key(name: str) -> str:
    """Normalize user-supplied design name for lookup."""
    return "-".join(name.strip().lower().split())


def resolve_ink_id(raw: str) -> str:
    """Map a short ink name through ``INK_ALIASES``. A name that is not listed is returned as typed."""
    return INK_ALIASES.get(_ink_key(raw), _ink_key(raw))


def station_ink_word(raw: str) -> str:
    """One ink word for ``station-inks``.

    Plain colour words stay words, because that command maps them onto catalog ids.
    ``none`` is the empty cap it spells ``empty``. A catalog id only has its case,
    spaces and hyphens folded.
    """
    key = _ink_key(raw)
    return "empty" if key == "none" else key


def _ink_key(raw: str) -> str:
    return raw.strip().lower().replace("-", "_").replace(" ", "_")


def parse_palette_updates(
    assignments: str | None,
    drop: str | None,
    *,
    resolve_inks: bool = True,
) -> tuple[dict[str, str], dict[str, float]]:
    """Parse ``black=L2 red=M2@6`` (or ``L2=black M2=red@6``) and ``drop="M2 S1"`` into slot and level maps.

    ``resolve_inks`` stores the mock world's ids. The real backend leaves words for ``station-inks``.
    """
    updates: dict[str, str] = {}
    levels: dict[str, float] = {}
    failed = False
    for token in (assignments or "").replace(",", " ").split():
        if "=" not in token:
            failed = True
            continue
        left, right = token.split("=", 1)
        slot, ink_raw, level_part = _split_slot_and_ink(left, right)
        if slot is None:
            failed = True
            continue
        updates[slot] = resolve_ink_id(ink_raw) if resolve_inks else station_ink_word(ink_raw)
        if level_part:
            fill = _parse_fill_mm(level_part)
            if fill is None:
                failed = True
                continue
            levels[slot] = fill
    for token in (drop or "").replace(",", " ").split():
        slot = token.strip().upper()
        if not is_palette_slot(slot):
            failed = True
            continue
        if slot not in updates:
            updates[slot] = "absent"
    if failed:
        return {}, {}
    return updates, levels


def _split_slot_and_ink(left: str, right: str) -> tuple[str | None, str, str | None]:
    """Accept both canonical ``ink=SLOT[@mm]`` and reversed ``SLOT[@mm]=ink`` or ``SLOT=ink[@mm]``."""
    left_base, left_lvl = _split_level(left)
    right_base, right_lvl = _split_level(right)
    if is_palette_slot(right_base):
        return right_base.upper(), left_base, right_lvl or left_lvl
    if is_palette_slot(left_base):
        return left_base.upper(), right_base, left_lvl or right_lvl
    return None, "", None


def _split_level(raw: str) -> tuple[str, str | None]:
    if "@" in raw:
        base, lvl = raw.split("@", 1)
        return base.strip(), lvl.strip() or None
    return raw.strip(), None


def _parse_fill_mm(raw: str) -> float | None:
    """A fill depth ``station-inks`` accepts: a finite millimetre count above zero."""
    try:
        mm = float(raw)
    except ValueError:
        return None
    return mm if math.isfinite(mm) and mm > 0 else None


def unreadable_from_stroke(from_stroke: str | None) -> bool:
    """True when a resume names a stroke and that name holds no stroke number."""
    text = (from_stroke or "").strip()
    return bool(text) and re.search(r"\d+", text) is None


class RobotBackend(Protocol):
    """Protocol every Tatbot MCP world backend implements."""

    kind: BackendKind
    profile: ProfileKind

    def live_state(self) -> LiveState: ...
    def robot_state(self, detail: Literal["summary", "hardware", "page"] = "summary") -> RobotStateResult: ...
    def camera_snapshot(
        self,
        camera: CameraKind = "overhead",
        max_width: int = 768,
    ) -> tuple[CameraSnapshotResult, bytes | None]: ...
    def drawing_closeup(self) -> tuple[CameraSnapshotResult, bytes | None]: ...
    def designs(
        self, action: Literal["list", "show"] = "list", design: str | None = None, *, in_air: bool = False,
    ) -> DesignsResult: ...
    def make_design(
        self,
        subject: str,
        size_mm: int | None = None,
        colour: bool = False,
        decompose: bool = False,
        site_id: str | None = None,
    ) -> MakeDesignResult: ...
    def edit_design(
        self,
        design: str,
        instruction: str,
        size_mm: int | None = None,
        colour: bool | None = None,
    ) -> MakeDesignResult: ...
    def preview_on_skin(
        self,
        design: str,
        placement: str = "center of the inner forearm",
        width_mm: int = 50,
        site_id: str | None = None,
    ) -> tuple[SkinPreviewResult, bytes | None]: ...
    def palette(self, assignments: str | None = None, drop: str | None = None) -> PaletteResult: ...
    def prepare_draw(
        self,
        design: str | None = None,
        *,
        in_air: bool = False,
        dry_dips: str | None = None,
        long_ok: bool = False,
        resume: bool = False,
        from_stroke: str | None = None,
    ) -> tuple[DrawResult | None, str, DrawPlan | None]: ...
    def discard_draw_plan(self, plan: DrawPlan | None = None) -> None:
        """Drop a draw prepared for approval so a declined call cannot be executed later.

        The plan is the one ``prepare_draw`` returned for this call. Another call's plan stays.
        """
        ...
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
    ) -> DrawResult: ...
    def prepare_stop_or_land(self, *, land: bool = True) -> tuple[StopOrLandResult | None, bool, str]:
        """What a stop does now: stop a run, or land an arm at rest (``land=False``: answer at once instead)."""
        ...
    def execute_stop_or_land(self, *, land: bool) -> StopOrLandResult: ...
    def execute_calibrate(self, resume_from: str | None = None, *, parts: Sequence[str] = ()) -> CalibrateResult:
        """Start a pen's own chain, whole or from `resume_from`, or `parts` alone (calibration_parts' names)."""
        ...
    def calibration_parts(self) -> tuple[list[CalibrationPart], str | None]:
        """Each part of the rig's calibration and whether it is due, or why that could not be read."""
        ...
    def explain_fault(self) -> CalibrateResult: ...
    def restart_stack(self) -> CalibrateResult: ...
    def stale_calibration_steps(self) -> list[str]: ...
    def calibrate_stale(self) -> CalibrateResult: ...
    def guide_tool_swap(self, target: ToolSwapTarget, *, apply: bool = False) -> CalibrateResult: ...
    def task_status(self, events_since: int = 0) -> TaskStatusResult: ...
    def unread_events(self, events_since: int = 0) -> tuple[list[RobotEvent], int]:
        """The events after `events_since`, and the newest one's number. `live_state` records them, so a caller that
        has just read that needs no second look at the runs."""
        ...
    def milestone(self, name: str | None = None, note: str | None = None, at: str | None = None) -> MilestoneResult: ...
    def rig_power(self, action: RigPowerAction = "status") -> RigPowerResult: ...
    def constellation(self, action: ConstellationAction = "status") -> ConstellationResult: ...
    def choose_place(self, place: str | None = None, spot: SpotWord | None = None) -> PlaceResult:
        """Make `place` where drawings go, the way a tap on its name on the screen does, and `spot` where on that arm
        or leg. Moves nothing."""
        ...
    def choose_spot(self, word: SpotWord | None = None, *, point_mm: tuple[float, float] | None = None) -> SpotResult:
        """Where on the limb the next drawing or scan goes: said, or tapped on the 3D limb (in the limb's frame)."""
        ...
    def execute_power_off(self) -> PowerOffResult: ...
    def sim_list_scenarios(self, query: str | None = None, limit: int = 25) -> SimScenariosResult: ...
    def sim_run_scenario(
        self,
        scenario: str,
        *,
        runspec: str = "acceptance",
        seed: int | None = None,
    ) -> SimRunResult: ...
    def ultrasound_scan(
        self,
        action: UltrasoundScanAction = "status",
        site_id: str | None = None,
    ) -> UltrasoundScanResult: ...
    def prepare_scan(self, site_id: str | None) -> tuple[UltrasoundScanResult | None, str, ScanPlan | None]: ...
    def wake_for_scan(self) -> UltrasoundScanResult | None:
        """Start the arm's software for an approved scan, or say why it did not start. Moves nothing over the skin."""
        ...
    def execute_scan(self, plan: ScanPlan) -> UltrasoundScanResult: ...


@dataclass(frozen=True)
class DrawPlan:
    """One draw ``prepare_draw`` resolved, passed back into that call's ``execute_draw``.

    Approval waits between the two. The MCP tool holds this object for its own call: another
    ``draw`` can clear the backend's slot and still cannot unbind it. The call that runs has to
    be this one — the same arguments, the same design (that key must still resolve to it), the
    same program, the same fitted tool, and the same resume target. A swap in that wait is a refusal.
    """

    design: str | None
    in_air: bool
    dry_dips: str | None
    long_ok: bool
    resume: bool
    from_stroke: str | None
    resolved_design: str | None
    program: str | None
    program_sha256: str | None
    site_id: str | None
    resume_task: str | None
    rehearse: bool
    ops_done: int
    drew_nothing: bool
    fitted_tool: str | None = None
    stop_mark: tuple[int, float | None] | None = None   # the real backend's stops and clears when it was prepared


def program_sha256(path: str | None) -> str | None:
    """SHA-256 of a compiled program file, or None when there is nothing on disk to pin."""
    if not path:
        return None
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    return hashlib.sha256(data).hexdigest()


def _blank(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.strip()
    return text or None


def same_draw_request(
    plan: DrawPlan,
    design: str | None,
    *,
    in_air: bool,
    dry_dips: str | None,
    long_ok: bool,
    resume: bool,
    from_stroke: str | None,
) -> bool:
    """Whether ``execute_draw`` was asked for the same call ``prepare_draw`` bound."""

    def dip(value: str | None) -> str | None:
        text = _blank(value)
        return text.upper() if text else None

    return (
        _blank(plan.design) == _blank(design)
        and plan.in_air == bool(in_air)
        and dip(plan.dry_dips) == dip(dry_dips)
        and plan.long_ok == bool(long_ok)
        and plan.resume == bool(resume)
        and _blank(plan.from_stroke) == _blank(from_stroke)
    )


def take_draw_plan(slot: DrawPlan | None, explicit: DrawPlan | None) -> tuple[DrawPlan | None, DrawPlan | None]:
    """The plan this call must match, and the slot left for other calls.

    An explicit plan stays bound after another call clears the slot. The slot is cleared only
    when this call was the one using it, so a declined call cannot drop someone else's plan.
    """
    if explicit is not None:
        return explicit, None if slot is explicit else slot
    return slot, None


@dataclass
class ScanPlan:
    """One scan ``prepare_scan`` checked, passed into ``execute_scan`` once approved. ``stopped`` reaches a scan whose
    command is still starting it."""

    site: str
    fitted_tool: str | None = None
    limb_deg: float = 0.0
    note: str = ""   # what the person should know of how it was laid out
    spot: dict[str, Any] | None = None   # where on the limb, as its program states it; None: the middle
    software_off: bool = False   # the arm's software starts first (`wake_for_scan`), and then everything is checked again
    checked_at: float = field(default_factory=time.monotonic)
    stopped: threading.Event = field(default_factory=threading.Event)


def scan_site_id(requested: str | None, active: str | None) -> str:
    """The site a scan uses: the caller's, else the active site, else the right forearm."""
    for value in (requested, active, DEFAULT_SCAN_SITE):
        text = (value or "").strip()
        if text:
            return text
    return DEFAULT_SCAN_SITE


def probe_link_streaming(link: str | None, *, phantom: bool = False) -> bool:
    """True when pictures are arriving. The phantom source has no Wi-Fi link and still streams."""
    if phantom:
        return True
    return (link or "") == "streaming"


def probe_touching(contact: float | None) -> bool:
    """True when the coupled share of the face is at least the kiosk's in-air line."""
    return contact is not None and float(contact) >= IN_AIR_CONTACT


TOOL_WORDS = {"marker": "marker", "ultrasound_probe": "ultrasound probe", "rotary_pen": "tattoo pen", "laser": "laser"}
PROBE_FITTED = ("The robot has the ultrasound probe recorded on its arm, and a drawing needs the marker. Put the marker on, and "
                "say when it is on.")


def scan_refusal(
    *,
    action: UltrasoundScanAction,
    fitted_tool: str | None,
    fitted_kind: str,
    link: str | None,
    contact: float | None,
    phantom: bool = False,
    must_touch: bool = True,
    software_off: bool = False,
) -> UltrasoundScanResult | None:
    """Plain-word refusal before any arm motion, or None when a start may proceed. `must_touch` is for a probe no arm
    will bring to the skin. With `software_off` nothing reads the probe, so an unknown link is no reason yet."""
    if fitted_kind != "ultrasound_probe":
        tool = f"the {TOOL_WORDS[fitted_kind]}" if fitted_kind in TOOL_WORDS else "no tool"
        words = (f"The robot has {tool} recorded on its arm, and a scan needs the ultrasound probe. Put the probe on, and say when "
                 "it is on.")
        return UltrasoundScanResult(
            ok=False, action=action, status="refused", refusal_reason="probe_not_fitted",
            fitted_tool=fitted_tool, link=link, contact=contact, exit_code=2,
            message=words, narration=words,
        )
    if not probe_link_streaming(link, phantom=phantom) and not (software_off and link is None):
        why = _link_refusal_words(link)
        return UltrasoundScanResult(
            ok=False, action=action, status="refused", refusal_reason="probe_not_linked",
            fitted_tool=fitted_tool, link=link, contact=contact, exit_code=2,
            message=why, narration=why,
        )
    if must_touch and not probe_touching(contact):
        msg = "The ultrasound probe is not touching the skin yet."
        return UltrasoundScanResult(
            ok=False, action=action, status="refused", refusal_reason="probe_not_touching",
            fitted_tool=fitted_tool, link=link, contact=contact, exit_code=2,
            message=msg, narration=msg,
        )
    return None


PROBE_OFF = "The ultrasound probe is off, or has not joined the robot's Wi-Fi yet."


def _link_refusal_words(link: str | None) -> str:
    if link == "connected":
        return "The ultrasound probe is frozen: press its button, or turn it back on."
    if link == "connecting":
        return "The ultrasound probe is not linked yet: it is still connecting over Wi-Fi."
    if link is None:   # nobody has said that it is off
        return ("The arm's software is not reading the ultrasound probe, so I cannot tell whether it is on. Ask me to restart "
                "the drawing software.")
    return f"{PROBE_OFF} Turn it on, give it half a minute, and start again."


def probe_words(link: str | None, wifi: str | None, *, stack_up: bool) -> str:
    """Whether the probe is on, for a person who asks: by its link, which only the arm's software reads, and with that
    off by whether the arm computer has joined the probe's own Wi-Fi."""
    if link == "streaming":
        return "The ultrasound probe is on and sending pictures."
    if link in ("connected", "connecting"):
        return _link_refusal_words(link)
    if link is not None or wifi == "away":
        return PROBE_OFF
    if wifi == "joined":
        return "The ultrasound probe is on. " + (
            "The arm's software does not read it yet." if stack_up else
            "Its pictures come once the arm's software runs, which a scan starts by itself.")
    return "I cannot tell whether the ultrasound probe is on" + ("." if stack_up else ": the arm's software, which reads it, is off.")


def scan_narration(
    *,
    site_id: str,
    status: str,
    pass_n: int,
    contact: float | None,
    bone_visible: bool | None,
) -> str:
    """Plain-word scan progress. Names what the picture shows; makes no medical claim."""
    coupled = "unknown" if contact is None else f"{round(float(contact) * 100)}%"
    bone = " Bone line visible." if bone_visible else (" Bone line not visible." if bone_visible is False else "")
    where = site_words(site_id)
    if status == "started":
        return f"Probe ready. Starting the scan of the {where}."
    if status == "completed":
        return f"The scan of the {where} is finished. Face on skin {coupled}.{bone}"
    if status == "stopped":
        after = f" after pass {pass_n} of {SCAN_PASSES}" if pass_n > 0 else ""
        return f"Stopped the scan of the {where}{after}.{LIFTED}"
    if pass_n <= 0:
        return f"Scanning the {where}: live probe active. Face on skin {coupled}.{bone}"
    return f"Scanning the {where}: pass {pass_n} of {SCAN_PASSES}. Face on skin {coupled}.{bone}"


def live_faults(state: LiveState) -> list[str]:
    """Fault names from live arm state and the latest failed run, without inventing extras."""
    found: list[str] = []
    arm = state.arm
    if not state.reachable:
        found.append("unreachable")
    if not arm.stack_up:
        found.append("stack_down")
    if not arm.estop_ok:
        found.append("estop")
    if arm.latched:
        found.append(arm.latch_reason or "latched")
    if arm.controller_error:
        found.append("controller_error")
    if arm.held_over_skin_reason:
        found.append("held_over_skin")
    # The newest run first, and before the stickers: the person may have left the camera's view since.
    runs = [task for task in (state.active_draw, state.active_calibrate, state.active_scan) if task is not None]
    for task in sorted(runs, key=lambda task: task.task_id or "", reverse=True):
        if task.status == "failed" and task.error:
            found.append(task.error)
    if arm.page_visible is False:
        found.append("tracking_loss")
    return found


def explain_fault_from_state(state: LiveState) -> CalibrateResult:
    """Plain-language last-fault explanation suitable for speaking aloud."""
    faults = list(state.faults) or live_faults(state)
    if not faults:
        spoken = "There is no fault. The arm is idle."
        return CalibrateResult(ok=True, status="explained", action="explain_fault", spoken=spoken, message=spoken)
    arm = state.arm
    landable = arm.latched and arm.estop_ok and not arm.controller_error
    spoken, nxt = _latch_words(arm.latch_reason or "latched") if landable else _fault_words(faults[0], state)
    text = f"{spoken} {nxt}".strip()
    return CalibrateResult(
        ok=True, status="explained", action="explain_fault", spoken=text, message=text,
        faults=faults, fitted_tool=state.fitted_tool,
    )


# What the arm's own log says of a move or a camera, in words for the people at the kiosk.
_LOG_WORDS = (
    (r"obstacle clearance; not sent\. The overhead camera has not seen the palette",
     "the arm kept off the place where the overhead camera last saw the palette, and it does not see it now: lay the palette's "
     "sticker open to the camera, away from the part you draw on, then start again"),
    (r"brings its \w+ -?\d+ mm from (?P<what>\w+), under the (?P<keeps>\d+) mm obstacle clearance",
     "the arm would have come closer to {what} than the {keeps} mm it keeps, so it did not go there: make a few "
     "centimetres more room there"),
    (r"kept clear round sticker",
     "the design would run into one of the stickers, so choose a smaller design, or move the stickers farther apart"),
    (r"^(dip \w+: )?latched: estop$", "the emergency stop was pressed"),
    (r"^(dip \w+: )?latched: estop_stale$",
     "the palette's emergency stop button stopped answering, so check that the palette is plugged in"),
    (r"Frame didn't arrive", "a wrist camera sent no picture"),
    (r"overhead camera has moved since it was calibrated",   # by the arm's stickers: its stand may have turned instead
     "{camera}, so once this is stopped ask me to calibrate the overhead camera"),
    (r"lines on skin with the lens held in the air",
     "the ultrasound probe seems to rest on something already, so the arm did not go down: see that nothing lies on it, wipe it, "
     "then start the scan again"),
    (r"touch \d+ was stopped twice -?[\d.]+ mm over",
     "the arm felt something twice before it reached the skin, so it went back up: see that nothing lies there, then start "
     "the scan again"),
    # The log's height is the one the hold began at, wrong from the first press on. The screen shows the live one.
    (r"depth hold at the start of ", "{hold} just over its first line, for its depth to be set by hand"),
    (r"was being drawn when the session ended: ",   # while it waits for that: a run that has ended says no more than this
     "the drawing broke off within a line: look at the skin, then press Draw again or Skip line on the screen"),
    (r"depth sample (?P<k>\d+) of (?P<n>\d+)", "{hold} over the skin, for its depth to be set by hand ({k} of {n})"),
    # Of the limb and its stickers (tatbot_session native: sheet, page, follow).
    (r"stopped again and again at one place",
     "the arm could not settle on where the skin lies, so it stopped: rest it so that it lies still, then ask me to go on"),
    (r"it has not lain still for \d+ s|does not lie still yet", "the skin with the stickers does not lie still"),
    (r"the sheet (slid|jumped|sank|rose)", "the skin moved under the arm"),
    (r"no camera has seen two of its stickers", "the cameras do not see the stickers"),
    (r"at one end of the limb: turn it so that both ends show", "the overhead camera sees the stickers at one end only"),
    (r"which the record of \S+ does not hold", "these are not the stickers the robot learned"),
    (r"sees none of its stickers|sees of its stickers only|no sticker of the page is seen|one sticker seen from above does not "
     r"place|none of them could be placed", "the overhead camera does not see all the stickers"),
    (r"its stickers do not lie as they were measured",
     "the stickers do not lie as the robot learned them: hold still a moment while it learns them again, then ask me again"),
    (r"they do not lie as they did, so the drawing cannot go where it belongs",
     "the stickers are not where they were when the drawing began, so it cannot go on where it stopped"),
    (r"the limb's shape is not measured",
     "the robot has not learned the shape of this arm or leg yet: hold it still where the overhead camera sees both sticker "
     "patches, then ask me again"),
    (r"cannot be reached clear of what stands around|no posture (over the drawing|reaches the whole drawing)|neither way along it "
     r"reaches|the arm does not reach there|no way there over the page",
     "the arm cannot reach the whole design there: move a little closer to the arm, or choose a smaller design or another "
     "spot"),
    # Of the skin under the tool (native: touch, probe, stroke).
    (r"met nothing down to -?[\d.]+ mm",
     "the probe came down and met no skin where it should be: check that it sits all the way in its holder and that nobody "
     "moved, then start the scan again"),
    (r"guard is tripping in the air",
     "the arm felt something again and again before it reached the skin, so it went back up: see that nothing lies there, "
     "then start the scan again"),
    (r"past the depth bound", "the arm would have had to press deeper than it is allowed to, so it stopped"),
    (r"the controller reports an error|latched: controller_error$",
     "the arm reported a fault of its own, which the operator has to look at"),
    (r"the e-stop is pressed or silent", "the emergency stop is pressed, or its button does not answer"),
    (r"^(dip \w+: )?latched: (stall|guard_\w+)$", "the arm met something it could not push past, so it stopped"),
    (r"^(dip \w+: )?latched: \w+$|stopped while it waited", "the arm stopped itself"),
    (r"^e-stop released: landing", "the emergency stop was pressed, so the arm landed when it was released. Ask me to go on "
                                   "when you are ready"),
    (r"^no decision [\d.]+ s after release: landing", "nobody answered for some minutes, so the arm landed. Ask me to go on "
                                                      "when you are ready"),
    (r"no server \(is the stack up\?\)", "the arm's software is not running: ask me to restart it"),
)
DEPTH_HOLD_WORDS = "the pen waits"
# The kiosk never answers this wait with "continue": where the camera reads the skin far too low, the pen would go into it.
CAMERA_MOVED_WORDS = "the arm or the overhead camera has moved a little since the calibration"

# A design's width when nobody gave one. The owner, of a 20 mm sailboat drawn with a marker (2026-12-29): two to three
# times larger. Colour takes some four times as long at twice the size, so it keeps the size it had.
DESIGN_MM, COLOUR_DESIGN_MM = 70, 35
LEAST_DESIGN_MM, MOST_DESIGN_MM = 20, 100


def design_size_mm(asked: float | None, colour: bool, fits_mm: float | None = None) -> int:
    """The width a design is made at: what was asked, else the usual one, or what fits the place where that is less."""
    if asked is None:
        asked = COLOUR_DESIGN_MM if colour else min(DESIGN_MM, fits_mm or DESIGN_MM)
    return max(LEAST_DESIGN_MM, min(MOST_DESIGN_MM, int(asked)))


def log_words(why: str) -> str:
    """A run's own reason, said plainly where it is one a person cannot read; any other stands as it is."""
    for pattern, words in _LOG_WORDS:
        if found := re.search(pattern, why):
            named = found.groupdict()
            what = named.get("what") or ""
            place = ("a place no camera sees" if what.startswith("unseen") else "the palette's touch probe"
                     if what.startswith("probe") else f"the {what.replace('_', ' ')}")
            return words.format(**{**named, "what": place, "hold": DEPTH_HOLD_WORDS, "camera": CAMERA_MOVED_WORDS})
    return re.sub(r"^[a-z]\d{4}: ", "", why)   # the log's name for the line it was at


# What to do about a drawing that waits, by the log's own words for it. The depth hold's buttons are real.py HOLD_BUTTONS.
_HELD_NEXT = (
    (r"latched: estop$", "Move away from the arm before the button is released: it then lifts off and lands by itself"),
    (r"latched: controller_error$|overhead camera has moved", "Press STOP to end the drawing"),
    (r"latched: |stopped while it waited",
     "See what is in its way, move clear of it, then press STOP to end the drawing"),   # a latched arm gets no Continue key
    (r"^the page(: | was set up)", "Lie still with the stickers in the camera's view, then hold Continue on the "
                                   "screen, or press STOP to end the drawing"),
    (r"^waiting for the limb's other", "Turn it so that both ends show, and the drawing goes on by itself"),
    (r"^waiting for the sheet: ", "Lie still with the stickers in the camera's view, and the drawing goes on by itself"),
)


def held_words(why: str, otherwise: str = "") -> str:
    """Why a drawing or a scan waits, and what somebody at the screen does about it, or `otherwise`."""
    todo = next((words for pattern, words in _HELD_NEXT if re.search(pattern, why)), otherwise)
    return f"{log_words(why)}. {todo}" if todo else log_words(why)


def _latch_words(reason: str) -> tuple[str, str]:
    """A safety latch with the emergency stop out: landing the arm is what clears it."""
    low = reason.lower()
    if low.startswith("estop"):
        cause = "The emergency stop was used and is released now, and the arm is still latched."
    elif "collision" in low or low == "stall":
        cause = "The arm stopped because it hit something, and it is latched."
    else:
        cause = f"The arm stopped itself and is latched ({reason.replace('_', ' ')})."
    return cause, LAND_NEXT


LAND_NEXT = "Move clear of the arm, then press LAND on the screen."

# A start clears it, and is refused while the button is still in.
BOX_STOP_WORDS = ("The red button on the arm's control box was pressed, and the arm's software has not restarted since.",
                  "Twist it out, then ask me to calibrate or to restart the drawing software.")

# By the state's own names. A run that failed says itself why.
_FAULT_WORDS = (
    ("unreachable", "I cannot reach the robot right now.", "Wait a moment and ask again."),
    ("estop", "The palette's emergency stop button is pressed.", "Release it, then tell me."),
    ("collision", "The arm stopped because it hit something.",
     "Clear the space around the arm; a person must reset the safety latch."),
    ("tracking_loss", "The overhead camera lost the stickers.", "Hold still so both sticker patches show."),
    ("stale_calibration", "A calibration step is out of date.",
     "Ask me to calibrate, and I will run only what is due."),
    ("stack_down", "The drawing software is not running.", "Ask to restart the drawing software."),
    ("controller_error", "The arm controller reported an error.",
     "It cannot land until the operator brings the arm back up; I cannot do that from this screen."),
    ("probe_not_linked", "The ultrasound probe is not linked.", "Turn the probe on and wait until it connects."),
)


def calibration_stopped(error: str, which: str = "The calibration") -> str:
    """A failed calibration's error as a sentence. One that is a sentence of its own ("the overhead camera can't ...")
    needs no more than that said before it."""
    return f"{which} {error}." if error.startswith("could not ") else f"{which} stopped: {error}."


def _fault_words(fault: str, state: LiveState) -> tuple[str, str]:
    if state.active_calibrate is not None and fault == state.active_calibrate.error:
        return calibration_stopped(fault, "The last calibration"), "Ask me to calibrate again when that is put right."
    if state.active_draw is not None and fault == state.active_draw.error:
        return f"The last drawing stopped: {fault.rstrip('.')}.", "Ask me to go on with it when that is put right."
    if state.active_scan is not None and fault == state.active_scan.error:
        began = "The arm did not do the last scan" if state.active_scan.refused else "The last scan stopped"
        return f"{began}: {fault.rstrip('.')}.", "Ask me to scan again when that is put right."
    if fault == "controller_error" and state.arm.control_box_stop:
        return BOX_STOP_WORDS
    for name, spoken, nxt in _FAULT_WORDS:
        if name in fault:
            return spoken, nxt
    if fault == "held_over_skin":
        reason = state.arm.held_over_skin_reason or "it is holding over the skin"
        return f"The arm is holding still over the skin ({reason}).", "Move clear of the needles, then ask to land."
    if fault == "latched" or state.arm.latched:
        return f"The arm is latched ({fault}).", "A person must clear the latch; I will not reset it."
    return f"The last fault was {fault}.", "Ask to restart the drawing software if the arm is landed and idle."


def restart_refusal(state: LiveState) -> CalibrateResult | None:
    """Refuse a stack restart in plain words; never clears an e-stop or latch."""
    if run_busy(state.active_draw):
        return _restart_refused("A drawing is running, so I will not restart the drawing software.")
    if run_busy(state.active_scan):
        return _restart_refused("A scan is running, so I will not restart the drawing software.")
    if state.active_calibrate is not None and state.active_calibrate.status == "running":
        return _restart_refused("A calibration is running, so I will not restart the drawing software.")
    if not state.arm.estop_ok:
        return _restart_refused("The emergency stop is pressed. I will not restart or clear it.")
    if state.arm.latched and not state.arm.control_box_stop:
        reason = state.arm.latch_reason or "latched"
        nxt = LAND_NEXT if not state.arm.controller_error else "The operator must bring the arm back up."
        return _restart_refused(f"The arm is latched ({reason}). I will not clear a safety latch. {nxt}")
    return None


def run_busy(task: TaskSnapshot | None) -> bool:
    return task is not None and task.status in ("running", "held")


def _restart_refused(spoken: str) -> CalibrateResult:
    return CalibrateResult(
        ok=False, status="refused", action="restart_stack", spoken=spoken, message=spoken, exit_code=3,
    )


def closeup_refusal(state: LiveState) -> CameraSnapshotResult | None:
    """Why the arm does not take a picture of the drawing now, in plain words, or None."""
    if any(run_busy(task) for task in (state.active_draw, state.active_scan, state.active_calibrate)):
        why = "The robot is busy. I can take the picture once it has finished."
    elif not state.reachable:
        why = "I cannot reach the robot to take the picture."
    elif not state.arm.estop_ok:
        why = "The emergency stop is pressed, so the arm cannot take the picture."
    elif state.arm.latched or state.arm.held_over_skin_reason:
        why = "The arm has stopped and needs help before it can take a picture."
    else:
        return None
    return closeup_failed(why, 6 if why.startswith("The robot is busy") else 3)


def closeup_failed(why: str, code: int) -> CameraSnapshotResult:
    return CameraSnapshotResult(ok=False, camera="drawing", message=why, error=why, exit_code=code)


def swap_busy_refusal(state: LiveState) -> CalibrateResult | None:
    """Refuse a tool-swap guide while a draw, scan, or calibration is running."""
    if run_busy(state.active_draw):
        return _swap_refused("A drawing is running, so I will not guide a tool swap.")
    if run_busy(state.active_scan):
        return _swap_refused("A scan is running, so I will not guide a tool swap.")
    if state.active_calibrate is not None and state.active_calibrate.status == "running":
        return _swap_refused("A calibration is running, so I will not guide a tool swap.")
    return None


def _swap_refused(spoken: str) -> CalibrateResult:
    return CalibrateResult(
        ok=False, status="refused", action="guide_tool_swap", spoken=spoken, message=spoken, exit_code=6,
    )


def already_fitted_swap(state: LiveState, target: ToolSwapTarget) -> CalibrateResult | None:
    if state.fitted_tool_kind == target:
        spoken = (f"I have the {target.replace('_', ' ')} on record already. I cannot sense which tool is on the arm, so "
                  "tell me if it is another one.")
        return CalibrateResult(
            ok=True, status="guided", action="guide_tool_swap", spoken=spoken, message=spoken,
            fitted_tool=state.fitted_tool, target=target,
        )
    return None


def swap_checklist(state: LiveState, target: ToolSwapTarget) -> list[str]:
    """Numbered speakable steps for a marker/probe swap. No shell commands."""
    current = (state.fitted_tool_kind or "unknown").replace("_", " ")
    wanted = target.replace("_", " ")
    gel = " Do not put gel on the ultrasound probe." if target == "ultrasound_probe" else ""
    park = "Confirm the arm is parked and idle." if state.arm.landed else "Park and land the arm, then confirm it is idle."
    after = ("After the swap the marker keeps its last calibration and can draw; I can measure it again if you ask."
             if target == "marker" else
             "After the swap the probe can scan; I can calibrate it on the palette's touch probe if you ask.")
    return [
        f"1. {park}",
        f"2. Swap the {current} for the {wanted} on the wrist mount.{gel}",
        "3. Tell me when the new tool is on so I can record it.",
        f"4. {after}",
    ]


def guided_swap_result(state: LiveState, target: ToolSwapTarget) -> CalibrateResult:
    steps = swap_checklist(state, target)
    spoken = " ".join(steps)
    return CalibrateResult(
        ok=True, status="guided", action="guide_tool_swap", spoken=spoken, message=spoken,
        checklist=steps, fitted_tool=state.fitted_tool, target=target, skipped_steps=list(SWAP_STALE_STEPS[target]),
    )


def swapped_result(tool_id: str, target: ToolSwapTarget) -> CalibrateResult:
    if target == "marker":   # as a draw's own marker swap: the type's last calibration, and the depth set by hand
        spoken = ("The marker is fitted and its last calibration is kept. It is ready to draw: each drawing starts by "
                  "setting the pen's depth by hand.")
    else:
        head = "curved" if tool_id.endswith("convex") else "flat"
        spoken = (f"The {target.replace('_', ' ')} is recorded with its {head} head, the last one used. I can calibrate "
                  "it on the palette's touch probe if you ask.")
    return CalibrateResult(
        ok=True, status="swapped", action="guide_tool_swap", spoken=spoken, message=spoken,
        fitted_tool=tool_id, target=target, ran_steps=[], skipped_steps=list(SWAP_STALE_STEPS[target]),
    )


def stale_up_to_date() -> CalibrateResult:
    spoken = "There is no calibration for me to run now. I ran nothing."
    return CalibrateResult(
        ok=True, status="up_to_date", spoken=spoken, message=spoken, skipped_steps=list(CALIB_STEPS),
    )


def stale_started(task_result: CalibrateResult, ran: list[str], skipped: list[str]) -> CalibrateResult:
    ran_txt = ", ".join(ran)
    skip_txt = ", ".join(skipped) if skipped else "none"
    started_spoken = f"I started only the out-of-date calibration steps: {ran_txt}. Skipped as current: {skip_txt}."
    spoken = started_spoken if task_result.ok else (task_result.spoken or task_result.message or "Starting calibration failed.")
    return task_result.model_copy(update={
        "spoken": spoken,
        "message": spoken if task_result.ok else task_result.message,
        "ran_steps": ran if task_result.ok else [],
        "skipped_steps": skipped,
        "resume_from": ran[0] if ran else task_result.resume_from,
    })


def steps_from_cartridge_next(todo: list[str]) -> list[str]:
    """The steps `cartridge status`'s next lines ask for a pen: setup's step names, or CARTRIDGE_STEP alone when the
    short contact-free step is all it takes. That line's own words ("sweep", "gauge") once mapped onto the whole
    45-minute chain."""
    others = [line for line in todo if not line.startswith("tatbot ros calib cartridge")]
    text = " ".join(others).lower()
    found: list[str] = []
    mapping = (
        ("sweep", "register"),
        ("never measured", "register"),
        ("overhead", "overhead"),
        ("station", "station"),
        ("height", "height"),
        ("wristcam", "gauge"),
        ("gauge", "gauge"),
        ("page", "page"),
    )
    for needle, step in mapping:
        if needle in text and step not in found:
            found.append(step)
    if len(others) < len(todo):
        if not found:
            return [CARTRIDGE_STEP]
        if "gauge" not in found:
            found.append("gauge")
    if todo and not found:
        found.append("gauge")
    return found


def cartridge_step_result(started: CalibrateResult) -> CalibrateResult:
    """The short step's answer in plain words, for `calibrate_stale` on either backend."""
    if started.ok:
        spoken = "I started the pen's own short calibration. It takes a few minutes and touches nothing."
    elif "carries no camera" in started.message:
        spoken = ("The ink palette on the table has no camera, and the pen is measured with it, so I cannot measure the "
                  "pen again now. Its last calibration is kept.")
    else:
        spoken = started.message or "Starting the pen's calibration failed."
    return started.model_copy(update={
        "spoken": spoken, "message": spoken, "resume_from": CARTRIDGE_STEP,
        "ran_steps": [CARTRIDGE_STEP] if started.ok else [], "skipped_steps": list(CALIB_STEPS),
    })


# Reasons not to draw that do not stop a calibration: setup starts a stack that is down, measures against the palette
# with no page, and lands an arm that a stop, released since, left latched: the palette's button, or the red one on the
# control box, whose latch only the start clears (2026-12-29: released, it still kept a calibration from starting). With the stack down `estop_ok` is only its
# default, which a visitor was told as a reading.
STACK_DOWN = "drawing stack is down, so the emergency stop is not being read: it may be pressed or not"
ESTOP_LATCHES = ("estop", "estop_stale")   # tatbot_session arm.py LATCH_TEXT
BOX_STOPPED = "the red button on the arm's control box was pressed, and the arm's software has not restarted since"
# Beside BOX_STOPPED with the software down: without it the chat said the palette's emergency stop was fine (2026-12-31).
PALETTE_UNREAD = "nothing reads the palette's emergency stop until that software runs, so it may be pressed too"
DRAWING_ONLY = (STACK_DOWN, "overhead camera does not see the constellation",
                BOX_STOPPED, PALETTE_UNREAD, *(f"arm is latched ({reason})" for reason in ESTOP_LATCHES))


def calibration_refusal(state: LiveState) -> CalibrateResult | None:
    """Why the fitted tool cannot be calibrated now, or None. Stickers out of view and a stopped stack are no reason."""
    if not state.arm.calibration_blockers:
        return None
    busy = any(run_busy(task) for task in (state.active_draw, state.active_scan, state.active_calibrate))
    if not state.arm.estop_ok and not busy:
        return stop_pressed_result("calibrate", BUTTON_PRESSED)
    spoken = f"I cannot calibrate now: {'; '.join(state.arm.calibration_blockers)}."
    return CalibrateResult(
        ok=False, status="refused", spoken=spoken, message=spoken, fitted_tool=state.fitted_tool,
        exit_code=6 if busy else 3 if state.reachable else 5,
    )


def pen_step_refusal(state: LiveState, resume_from: str) -> CalibrateResult:
    """A step of the full setup asked for with another tool fitted: those steps measure a tattoo pen."""
    fitted = {"marker": "the marker", "ultrasound_probe": "the ultrasound probe"}.get(state.fitted_tool_kind or "", "another tool")
    spoken = f"The {resume_from} step is for a tattoo pen, and {fitted} is fitted. I can calibrate {fitted} on the palette."
    return CalibrateResult(
        ok=False, status="refused", resume_from=resume_from, spoken=spoken, message=spoken,
        fitted_tool=state.fitted_tool, exit_code=3,
    )


# tatbot_cli tatbot_ros.py STOP_PRESSED, BUTTON_PRESSED: what a start is refused with while a stop is in. There are two.
STOP_PRESSED = "the emergency stop on the arm's control box is pressed"
BUTTON_PRESSED = "the palette's emergency stop button is pressed"


def stop_pressed_result(action: CalibrateAction, said: str, resume_from: str | None = None, *,
                        then: str = "Tell me when it is out, and I will start.", target: ToolSwapTarget | None = None,
                        recorded: str | None = None) -> CalibrateResult | None:
    """Ask for the release of each stop a refused start names in `said`, in the first sentence, the one the voice reads
    ("release the emergency stop" was answered by releasing the other one); None when it names none. Both are looked at
    again on every start, so the person only has to say that it is out. `recorded` is the tool a change of tool has
    already put on record: with nothing said of it, the kiosk told them that it was not."""
    ask = {(True, False): "Can you twist out the red button on the arm's control box?",
           (False, True): "Can you release the palette's emergency stop button?",
           (True, True): "Can you release both emergency stops, on the arm's control box and the palette?",
           }.get((STOP_PRESSED in said, BUTTON_PRESSED in said))
    if ask is None:
        return None
    held = "so I have not started anything."
    if recorded and target:
        held = f"so the arm's software has not started. The {target.replace('_', ' ')} is recorded as mounted."
    spoken = f"{ask} An emergency stop is pressed, {held} {then}"
    return CalibrateResult(ok=False, status="refused", action=action, resume_from=resume_from, spoken=spoken,
                           message=spoken, exit_code=3, target=target, fitted_tool=recorded)


def draw_changed_while_waiting() -> DrawResult:
    """Refusal when the draw that would run is not the one prepared for approval."""
    return DrawResult(
        ok=False,
        status="refused",
        message="The drawing changed while waiting for approval; it was not started.",
        exit_code=3,
    )
