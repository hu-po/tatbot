"""Backend protocol and shared domain constants for Tatbot MCP.

All backends (``mock``, ``real``, ``sim2``) implement the exact same ``RobotBackend``
protocol so any agent harness can swap between fast offline evaluation, physics
simulation, and the live rig with zero prompt or tool-schema changes.
"""

from __future__ import annotations

import contextlib
from typing import Literal, Protocol

from tatbot_mcp.models import (
    BackendKind,
    CalibrateResult,
    CameraKind,
    CameraSnapshotResult,
    DesignEntry,
    DesignsResult,
    DrawResult,
    LiveState,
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

LIVE_DEMO_MIN = 10

DEFAULT_PALETTE: dict[str, str] = {
    "CUP": "water",
    "L1": "none",
    "L2": "true_black",
    "M1": "none",
    "M2": "bright_red",
    "S1": "none",
    "S2": "none",
}

SLOT_TO_CAP: dict[str, str] = {
    "L1": "inkcap_large_1",
    "L2": "inkcap_large_2",
    "M1": "inkcap_medium_1",
    "M2": "inkcap_medium_2",
    "S1": "inkcap_small_1",
    "S2": "inkcap_small_2",
    "CUP": "rinse_cup",
}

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
    """Resolve friendly ink alias into canonical catalog ink ID."""
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return INK_ALIASES.get(key, key)


def parse_palette_updates(assignments: str | None, drop: str | None) -> tuple[dict[str, str], dict[str, float]]:
    """Parse ``black=L2 red=M2@6`` (or ``L2=black M2=red@6``) and ``drop="M2 S1"`` into slot and level maps."""
    updates: dict[str, str] = {}
    levels: dict[str, float] = {}
    for token in (assignments or "").replace(",", " ").split():
        if "=" not in token:
            continue
        left, right = token.split("=", 1)
        slot, ink_raw, level_part = _split_slot_and_ink(left, right)
        if slot is None:
            continue
        updates[slot] = resolve_ink_id(ink_raw)
        if level_part:
            with contextlib.suppress(ValueError):
                levels[slot] = float(level_part)
    for token in (drop or "").replace(",", " ").split():
        slot = token.strip().upper()
        if slot in SLOT_TO_CAP and slot not in updates:
            updates[slot] = "absent"
    return updates, levels


def _split_slot_and_ink(left: str, right: str) -> tuple[str | None, str, str | None]:
    """Accept both canonical ``ink=SLOT[@mm]`` and reversed ``SLOT[@mm]=ink`` or ``SLOT=ink[@mm]``."""
    left_base, left_lvl = _split_level(left)
    right_base, right_lvl = _split_level(right)
    if right_base.upper() in SLOT_TO_CAP:
        return right_base.upper(), left_base, right_lvl or left_lvl
    if left_base.upper() in SLOT_TO_CAP:
        return left_base.upper(), right_base, left_lvl or right_lvl
    return None, "", None


def _split_level(raw: str) -> tuple[str, str | None]:
    if "@" in raw:
        base, lvl = raw.split("@", 1)
        return base.strip(), lvl.strip() or None
    return raw.strip(), None


class RobotBackend(Protocol):
    """Protocol every Tatbot MCP world backend implements."""

    kind: BackendKind
    profile: ProfileKind

    def live_state(self) -> LiveState: ...
    def robot_state(self, detail: Literal["summary", "hardware", "stencil"] = "summary") -> RobotStateResult: ...
    def camera_snapshot(
        self,
        camera: CameraKind = "overhead",
        max_width: int = 768,
    ) -> tuple[CameraSnapshotResult, bytes | None]: ...
    def designs(self, action: Literal["list", "show"] = "list", design: str | None = None) -> DesignsResult: ...
    def make_design(self, subject: str, size_mm: int = 35, colour: bool = False) -> MakeDesignResult: ...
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
    ) -> tuple[DrawResult | None, str]: ...
    def execute_draw(
        self,
        design: str | None = None,
        *,
        in_air: bool = False,
        dry_dips: str | None = None,
        long_ok: bool = False,
        resume: bool = False,
        from_stroke: str | None = None,
    ) -> DrawResult: ...
    def prepare_stop_or_land(self) -> tuple[StopOrLandResult | None, bool, str]: ...
    def execute_stop_or_land(self, *, land: bool) -> StopOrLandResult: ...
    def execute_calibrate(self, resume_from: str | None = None) -> CalibrateResult: ...
    def task_status(self, events_since: int = 0) -> TaskStatusResult: ...
    def milestone(self, name: str | None = None, note: str | None = None, at: str | None = None) -> MilestoneResult: ...
    def rig_power(self, action: RigPowerAction = "status") -> RigPowerResult: ...
    def execute_power_off(self) -> PowerOffResult: ...
    def sim_list_scenarios(self, query: str | None = None, limit: int = 25) -> SimScenariosResult: ...
    def sim_run_scenario(
        self,
        scenario: str,
        *,
        runspec: str = "acceptance",
        seed: int | None = None,
        driver: Literal["batch", "ros"] = "batch",
    ) -> SimRunResult: ...
