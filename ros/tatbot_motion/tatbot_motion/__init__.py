"""Native Cartesian time laws, CLIK and drawing choreography; no ROS imports.
Frames are <arm>/base_link <- X in metres, with seven revolute joints in radians.
The loaded TCP's +z points along the tool; drawing holds tcp z = -page z on a flat page, or opposite each
point's PenLean axis on a curved surface (ros/README.md).
"""
from __future__ import annotations

import math
from pathlib import Path

from tatbot_motion.clik import Kinematics, PlanError
from tatbot_motion.plan import (
    FLY,
    HOVER,
    PHASE_DESCEND,
    PHASE_DRAW,
    PHASE_LIFT,
    PHASE_SETTLE,
    PHASE_TOUCH,
    PHASE_TRAVEL,
    PRESS,
    RIDE,
    STOP,
    PenDown,
    PenLean,
    Trajectory,
    blend_start,
    dispatch_drift,
    guard_arm_time_s,
    hop_via,
    joins,
    pen_down,
    plan_hover,
    plan_lift,
    plan_op,
    plan_touch,
    plan_travel,
    probe_travel_m,
    to_knots,
)
from tatbot_motion.trim import Trim, compose, dwell, slow_from_s

MOTION_FORMAT = "tatbot-motion"
MOTION_VERSION = 1

__all__ = [
    "Kinematics", "PlanError", "Trajectory", "load_motion", "motion_path", "plan_op", "plan_travel", "hop_via", "plan_hover",
    "plan_lift", "plan_touch",
    "probe_travel_m", "to_knots", "blend_start", "dispatch_drift", "guard_arm_time_s", "joins", "PenDown", "PenLean", "pen_down", "PRESS", "RIDE", "HOVER",
    "PHASE_TRAVEL", "PHASE_DESCEND", "PHASE_SETTLE", "PHASE_DRAW", "PHASE_LIFT", "PHASE_TOUCH",
    "Trim", "compose", "dwell", "slow_from_s",
]


def motion_path() -> Path:
    """The motion.yaml load_motion reads by default: the source tree's, else the installed share's."""
    path = Path(__file__).resolve().parents[1] / "config" / "motion.yaml"
    if not path.is_file():
        from ament_index_python.packages import get_package_share_directory

        path = Path(get_package_share_directory("tatbot_motion")) / "config" / "motion.yaml"
    return path


def load_motion(path: str | Path | None = None) -> dict:
    """motion.yaml (format tatbot-motion, version 1): the source tree's config/motion.yaml by default."""
    import yaml

    path = Path(path) if path else motion_path()
    motion = yaml.safe_load(path.read_text())
    if (motion.get("format"), motion.get("version")) != (MOTION_FORMAT, MOTION_VERSION):
        raise ValueError(f"{path}: not {MOTION_FORMAT} version {MOTION_VERSION}")
    _check_pen(motion["pen"], path)
    _check_draw(motion, path)
    return motion


def _check_draw(motion: dict, path) -> None:
    """motion.yaml `draw.ends` and its `fly` block, `corners.blend_radius_m` and `machine.rate_hz`, where present."""
    draw = motion["draw"]
    if draw.get("ends", STOP) not in (STOP, FLY):
        raise ValueError(f"{path}: draw.ends must be {STOP} or {FLY}, got {draw.get('ends')!r}")
    if draw.get("ends") == FLY or "fly" in draw:
        fly = draw.get("fly") or {}
        values = [float(fly.get(key, math.nan)) for key in ("band_m", "clear_m", "glide_m", "inset_m", "ease_s")]
        band, clear, glide, inset, ease = values
        standoff = float(motion["approach"]["standoff_m"])
        # over the band and under the standoff the pen lifts to; the glide long enough to come down in
        if not (all(math.isfinite(v) for v in values) and band > 0.0 and clear > 0.0 and band + clear < standoff
                and 0.0 < glide <= 0.020 and 0.0 <= inset <= glide and 0.0 < ease <= 5.0):
            raise ValueError(f"{path}: draw.fly needs 0 < band_m, 0 < clear_m, band_m + clear_m under approach.standoff_m, "
                             "0 < glide_m <= 0.020, 0 <= inset_m <= glide_m and 0 < ease_s <= 5")
    radius = float(motion["corners"].get("blend_radius_m", 0.0))
    if not 0.0 <= radius <= 0.002:
        raise ValueError(f"{path}: corners.blend_radius_m must be in [0, 0.002], got {radius}")
    if "machine" in motion and not 10.0 <= float(motion["machine"].get("rate_hz", math.nan)) <= 200.0:
        raise ValueError(f"{path}: machine.rate_hz must be in [10, 200]")


def _check_pen(pen: dict, path) -> None:
    """motion.yaml `pen`: a mode naming one of its blocks, each block's numbers in range."""
    if pen.get("mode") not in (PRESS, RIDE, HOVER):
        raise ValueError(f"{path}: pen.mode must be {PRESS}, {RIDE} or {HOVER}, got {pen.get('mode')!r}")
    lift, fraction, hover = float(pen[PRESS]["lift_m"]), float(pen[RIDE]["fraction"]), float(pen[HOVER]["height_m"])
    if not (math.isfinite(lift) and abs(lift) <= 0.003):
        raise ValueError(f"{path}: pen.press.lift_m must be within +-0.003, got {lift}")
    if not 0.0 < fraction < 2.0:
        # Over 1 is in use: the running ball reaches further than one stroke below the touched page
        # (0.5 and 0.95 pressed it in, operator 2026-10-02), so the touch does not find the top of its stroke.
        raise ValueError(f"{path}: pen.ride.fraction must be in (0, 2), got {fraction}")
    if not 0.0 < hover <= 0.010:
        # under the stroke's 10 mm standoff, over any tip's reach past its touched end
        raise ValueError(f"{path}: pen.hover.height_m must be in (0, 0.010], got {hover}")
    if not all(float(pen[mode]["settle_s"]) >= 0.0 for mode in (PRESS, RIDE, HOVER)):
        raise ValueError(f"{path}: pen.press, pen.ride and pen.hover settle_s must be >= 0")
    trim = pen["trim"]
    if not 0.0 < float(trim["step_m"]) <= float(trim["limit_m"]) or not all(
            float(trim[key]) > 0.0 for key in ("speed_m_s", "min_s", "lead_s")):
        raise ValueError(f"{path}: pen.trim needs 0 < step_m <= limit_m and positive speed_m_s, min_s and lead_s")
    if (hold := trim.get("hold")) is not None:
        _check_hold(hold, float(trim["limit_m"]), path)


def _check_hold(hold: dict, limit: float, path) -> None:
    """Validate dry sample selection and the dimensions used for a preview."""
    if hold.get("mode", "preview") not in ("preview", "tactile"):
        raise ValueError(f"{path}: pen.trim.hold.mode must be preview or tactile")
    lift, clearance = hold.get("preview_lift_m"), hold.get("preview_clearance_m")
    if type(lift) not in (int, float) or not 0.0 <= lift <= 0.010:
        raise ValueError(f"{path}: pen.trim.hold.preview_lift_m must be in [0, 0.010]")
    if type(clearance) not in (int, float) or not 0.0 < clearance <= 0.010:
        raise ValueError(f"{path}: pen.trim.hold.preview_clearance_m must be in (0, 0.010]")
    if not (abs(float(hold["start_m"])) <= limit and float(hold["window_s"]) > 0.0
            and isinstance(hold["substrates"], list)):
        raise ValueError(f"{path}: pen.trim.hold needs substrates, a start_m within limit_m and a positive window_s")
    if (int(hold.get("samples", 1)) < 1 or int(hold.get("samples", 1)) > 1
            and not 0.0 <= float(hold.get("lead_m", -1.0)) <= 2 * limit):
        raise ValueError(f"{path}: pen.trim.hold samples must be 1 or more, and more than 1 needs a lead_m within the trim's span")
