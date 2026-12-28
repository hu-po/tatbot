"""What ArmExecutor reaches outside itself, as ports: the arm (ArmPort, tatbot_session.arm.ArmIO under ROS), the node
(NodePort), the clock (Clock) and the wrist's sensing of the page (Sensing). The rig and fake hardware run them on
ROS and the wall clock; a run that is not ROS drives the same executor through its own ports. Pure Python: no ROS,
no OpenCV.

Event and Phase carry tatbot_interfaces' Event.KIND_* and Draw.Feedback.PHASE_* values, which a ROS-suite test pins
to the generated messages (test_ports.py).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from tatbot_description import arm_model, names

from tatbot_session import rules


class Event:
    """tatbot_interfaces/msg/Event KIND_*."""
    KIND_RUN_START, KIND_RUN_END = "run_start", "run_end"
    KIND_OP_SENT, KIND_OP_DONE, KIND_OP_ABORTED = "op_sent", "op_done", "op_aborted"
    KIND_REPLAN, KIND_PAUSE, KIND_LATCHED, KIND_RELEASED = "replan", "pause", "latched", "released"
    KIND_UNCERTAIN, KIND_DECISION, KIND_TOUCH, KIND_PAGE = "uncertain", "decision", "touch", "page"
    KIND_LANDED, KIND_MACHINE, KIND_PEN_TRIM, KIND_DIP, KIND_ERROR = "landed", "machine", "pen_trim", "dip", "error"


class Phase:
    """tatbot_interfaces/action/Draw Feedback PHASE_*."""
    PHASE_PLAN, PHASE_TRAVEL, PHASE_DESCEND, PHASE_SETTLE, PHASE_DRAW = 1, 2, 3, 4, 5
    PHASE_LIFT, PHASE_TOUCH, PHASE_PAUSED, PHASE_LATCHED, PHASE_LANDING = 6, 7, 8, 9, 10


class Clock(Protocol):
    """The session's time: now() in seconds on its own base, utc() in Unix seconds, sleep, and a wait on a held
    threading.Condition until `predicate` or `timeout_s`, polling every `poll_s` where the clock cannot be woken."""
    def now(self) -> float: ...
    def utc(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...
    def wait(self, cv, predicate, timeout_s: float, poll_s: float = 0.05) -> bool: ...


class WallClock:
    """The rig's and fake hardware's clock: monotonic now, Unix utc, the condition's own timed wait."""

    def now(self) -> float:
        return time.monotonic()

    def utc(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def wait(self, cv, predicate, timeout_s: float, poll_s: float = 0.05) -> bool:
        return cv.wait_for(predicate, timeout=timeout_s)


WALL = WallClock()


@dataclass(frozen=True)
class GaugeRead:
    """One gauge hold's reading: each frame's height of the tip over the surface along normal_base (m), the surface's
    point under the tip and its normal (base), the skin about it (N x 3 base; empty on a flat page), the raw
    frames (real wrist only; None otherwise): ((colours, depths, meta[, every colour taken]), the gauge's frames, its
    calibration), and each further camera's
    (page.locate.cameras: {view, camera, shots, frames, heights_m, used}, used when its heights joined these)."""
    heights_m: list
    point_base: np.ndarray
    normal_base: np.ndarray
    patch_base: np.ndarray
    raw: tuple | None = None
    further: tuple = ()
    pen_seen: bool = True   # False: no frame showed the pen; read at its fitted place (gauge.measure fitted_pen)
    # When the surface estimate excludes a median-matched camera, the move watch and hold steps still see its frames.
    motion_heights_m: list | None = None
    normal_spread_rad: float = 0.0   # the frames' normals' largest angle from normal_base (their mean)
    # (role, how far the session camera's frames disagreed, m): the further camera this hold was read by instead
    by: tuple | None = None
    # diagnostic shares over skin pixels inside the hold's gauge patch (gauge.hold_skin_stats); None when unavailable
    skin_saturated_share: float | None = None
    skin_no_depth_share: float | None = None
    # sticker-anchored PnP orientation turn applied when no calibrated wrist-turn file is present
    pnp_turn: dict | None = None
    # calibrated hand-eye mount_from_camera orientation applied when no explicit wrist-turn file is present
    hand_eye_turned: bool = False


class Sensing(Protocol):
    """The wrist's sensing of the page: `wrist` real (the D405, gauge.WristGauge), sim (a truth surface) or none."""
    wrist: str
    def ready(self, arm: str) -> bool: ...
    def gauge(self, q, tcp, prior, *, curved: bool, count: int, name: str = "") -> GaugeRead | None: ...


class WristPort(Protocol):
    """A simulator or other session-camera provider for track.Tracker.
    `open` supplies grab_frames and close. Single-threaded ports can supply grab_both with raw_depth,
    depth_metadata and capture_timestamps. `calibration` supplies the wrist gauge calibration for that camera.
    `readers` and `grabber` supply executors for the full fit and moving camera capture. The optional
    `depth_reader` supplies a separate executor for the RGB-masked skin gauge without sticker decoding.
    `turn` is the camera's calibrated turn, or None at the modelled pose."""
    turn: object
    def open(self, ex): ...
    def calibration(self, arm: str) -> dict | None: ...
    def readers(self, ex): ...
    def grabber(self): ...


class NoSensing:
    """No wrist sensing: no gauge, no wrist camera."""
    wrist = "none"

    def ready(self, arm: str) -> bool:
        return False

    def gauge(self, q, tcp, prior, *, curved: bool, count: int, name: str = "") -> GaugeRead | None:
        return None


class NodePort(Protocol):
    """`page_pose_live` (optional, False when absent): camera_page follows the sheet, an overhead reading the page;
    a constellation page set up without it stands at its configured frame (ArmExecutor._setup_constellation_page)."""
    guard: object
    def wait_camera_page(self, arm: str, timeout: float, max_lost_s=None, should_stop=None, since=None): ...
    def measured_pages(self, arm: str, since: float) -> list: ...
    def measured_marks(self, since: float) -> list: ...
    def lone_sheet(self, arm: str, since: float, count: int) -> np.ndarray | None: ...
    def sheets_seen(self, arm: str, since: float) -> list: ...
    def choose_sheet(self, arm: str, xy_m) -> None: ...
    def base_from_world(self, arm: str) -> np.ndarray | None: ...
    def camera_page(self, arm: str): ...
    def constellation_overhead(self, arm: str, *, max_age_s: float | None = None): ...
    def constellation_cursor(self) -> float: ...
    def retire_constellation(self) -> None: ...
    def first_constellation_after_retirement(self) -> float: ...
    def constellation_last_seen_at(self, since: float = -math.inf, *,
                                   active_ids: set[int] | frozenset[int] | None = None,
                                   min_markers: int = 1) -> float | None: ...
    def measured_constellations(self, arm: str, since: float) -> list: ...
    def event(self, kind: str, *, arm: str = "", op_id: str = "", text: str = "") -> None: ...


class ArmPort(Protocol):
    """The arm members ArmExecutor uses (ArmIO's), and goal_log: the run's goals.jsonl writer, or None."""
    arm: str
    clock: Clock
    q: np.ndarray | None
    safety: dict
    active: object
    active_start_s: float | None   # start of the active goal in clock.now() seconds (including after a retarget)
    op_id: str
    goal_log: object
    latched: bool        # read-only (properties on ArmIO)
    estop_ok: bool
    latch_reason: int
    def latch_text(self) -> str: ...
    def flag(self, name: str, default: float = 0.0) -> bool: ...
    def trip_joints(self) -> np.ndarray | None: ...
    def measured(self, timeout: float = 5.0) -> np.ndarray: ...
    def seed(self) -> np.ndarray: ...
    def record(self, on: bool) -> list: ...
    def wait(self, predicate, timeout: float) -> bool: ...
    def write(self, **values: float) -> None: ...
    def unlatch(self) -> tuple[bool, str]: ...
    def land(self, budget_s: float, on_text=None) -> tuple[bool, str]: ...
    def execute(self, traj, *, watch_latch: bool = True, on_tick=None, should_stop=None, poll: float = 0.02,
                retarget=None): ...


class SafetyReadings:
    """The ArmPort members read off its <arm>_safety states (`safety`), and the seed: ArmIO's and the batch driver's."""

    def flag(self, name: str, default: float = 0.0) -> bool:
        value = self.safety.get(name, default)
        return bool(value) and not math.isnan(value) and value >= 0.5

    @property
    def latched(self) -> bool:
        return self.flag("latched")

    @property
    def estop_ok(self) -> bool:
        return self.flag("estop_ok", 1.0)

    @property
    def latch_reason(self) -> int:
        value = self.safety.get("latch_reason", 0.0)
        return 0 if math.isnan(value) else int(value)

    def trip_joints(self) -> np.ndarray | None:
        q = np.array([self.safety.get(name, math.nan) for name in names.TRIP_JOINTS])
        return None if np.isnan(q).any() else q

    def seed(self) -> np.ndarray:
        return self.measured()


def goal_tag(op_id: str, traj, first: int = 0) -> str:
    """The /tatbot/goals header.frame_id: JSON of the op and where each planned phase starts, in s on the goal's
    time base (the Draw PHASE_* numbers), so a bag splits the goal into travel, descent, drawing and lift."""
    phase = np.asarray(traj.phase)[first:]
    t = np.asarray(traj.t)[first:]
    starts = np.flatnonzero(np.r_[True, phase[1:] != phase[:-1]]) if len(phase) else []
    return json.dumps({"op": op_id, "phases": [[round(float(t[i]), 4), int(phase[i])] for i in starts]},
                      separators=(",", ":"))


# A goal sent from its start sends no knot before this (but its last): JTC splines from the measured state to the
# first knot sent, and an arm one encoder count (0.38 mrad) off its seed crossed it in the 10 ms to the first 100 Hz
# knot at 0.06 rad/s, a step on 20-40% of calibration goals and up to 0.4 rad/s on joint 3 (2026-10-22). A goal
# starts at rest, so its first 50 ms hardly move.
START_BRIDGE_S = 0.05


def goal_points(traj, first: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The knots a goal sends (t s, q, qd) from `first` on: the seed knot (t <= 0) is dropped, the controller starts
    from its own state; from the start, the knots before START_BRIDGE_S too."""
    t = np.asarray(traj.t, float)[first:]
    keep = t > (START_BRIDGE_S if first == 0 else 0.0)
    keep[-1:] = t[-1:] > 0.0
    return t[keep], np.asarray(traj.q, float)[first:][keep], np.asarray(traj.qd, float)[first:][keep]


# A goal that may be replaced mid-way (a pen trim) starts on an explicit stamp this far ahead and its replacements
# share it, each starting this far in the past: JTC runs one from the knot that holds now, never from the measured
# pose, which lags the command ~70 ms while tracking (README section 1).
STAMP_AHEAD_S = REPLACE_BACK_S = 0.05


def stop_reason(io, watch_latch: bool, should_stop) -> str | None:
    """Why a running goal stops now: the arm latched (when watched), a stop requested, or None."""
    if watch_latch and io.latched:
        return "latched"
    return "cancelled" if should_stop and should_stop() else None


def splice_trajectory(active, next_traj, splice_idx: int, t_offset: float = 0.0):
    """Build a single Trajectory on `active`'s timebase (+ `t_offset`) that follows `active` up to
    `splice_idx` (exclusive) and then seamlessly continues along `next_traj` starting at `active.t[splice_idx]`."""
    from tatbot_motion import Trajectory

    t_splice = float(active.t[splice_idx])
    t_a = np.asarray(active.t[:splice_idx], float) + t_offset
    t_b = np.asarray(next_traj.t, float) + t_offset + t_splice
    t = np.concatenate([t_a, t_b])
    q = np.vstack([np.asarray(active.q[:splice_idx], float), np.asarray(next_traj.q, float)])
    qd = np.vstack([np.asarray(active.qd[:splice_idx], float), np.asarray(next_traj.qd, float)])
    tip = np.vstack([np.asarray(active.tip[:splice_idx], float), np.asarray(next_traj.tip, float)])
    arc = np.concatenate([np.asarray(active.arc_m[:splice_idx], float), np.asarray(next_traj.arc_m, float)])
    phase = np.concatenate([np.asarray(active.phase[:splice_idx], np.uint8), np.asarray(next_traj.phase, np.uint8)])
    axis = (np.vstack([np.asarray(active.axis[:splice_idx], float), np.asarray(next_traj.axis, float)])
            if active.axis is not None and next_traj.axis is not None else None)
    dq_dh = (np.vstack([np.asarray(active.dq_dh[:splice_idx], float), np.asarray(next_traj.dq_dh, float)])
             if active.dq_dh is not None and next_traj.dq_dh is not None else None)
    return Trajectory(active.joint_names, t, q, qd, tip, arc, phase, axis=axis, dq_dh=dq_dh)


def shift_trajectory(traj, t_offset: float):
    """Return a shallow copy of `traj` with its timestamps shifted by `+t_offset` (for same-stamp JTC replacements)."""
    if t_offset == 0.0:
        return traj
    from tatbot_motion import Trajectory

    out = Trajectory(traj.joint_names, np.asarray(traj.t, float) + t_offset, traj.q, traj.qd, traj.tip,
                     traj.arc_m, traj.phase, axis=traj.axis, dq_dh=traj.dq_dh)
    out.info = traj.info
    return out


def execute(io, traj, run, refused=None):
    """ArmPort.execute around `run()`, the goal itself: a landed arm is sent nothing (failed; its driver would ignore
    the goal and JTC report a success), nor a way io.clearance refuses (the node's collision guard; `refused(why)`
    hears it). io.active is the goal's from here. A goal done waits out the arm model's command_delay_s, so the
    measured joints read next answer its last command: the xArm's arrive 95 ms late, and a dip's dwell seeded from
    them held the tool 0.95 mm over its dwell height after a 10 mm/s descent (2026-11-09). A goal
    that ends drawing does not wait: a `continues` op goes on pen-down from its end, and a pause there would dot."""
    io.active = traj
    if io.flag("landed"):
        return "failed", 0, rules.landed_refusal(io.arm)
    if io.clearance is None:
        why = None
    elif hasattr(guard := getattr(io.clearance, "__self__", None), "refusal_for_trajectory"):
        why = guard.refusal_for_trajectory(io.arm, traj)
    else:
        why = io.clearance(io.arm, traj.q)
    if why is not None:
        if refused is not None:
            refused(why)
        return "failed", 0, why
    result = run()
    if (result[0] == "ok" and (delay := arm_model.for_arm(io.arm).command_delay_s) > 0
            and int(traj.phase[-1]) != Phase.PHASE_DRAW):
        io.clock.sleep(delay)
    return result


class SurfaceSource(Protocol):
    """Optional observation provider for planning: an immutable surface per plan.

    A snapshot has the tatbot_motion.surface.PageSurface interface (base, flat,
    lift, foot and height_over). Acquisition belongs to the provider. The
    optional op identifies continuation chains that must share a surface; the
    provider freezes them as the tracker freezes its correction. A call without
    an op is the newest surface: the executor reads it again at dispatch and
    through a stroke's goal for the skin's rise since the plan
    (page.surface.source_follow).
    When absent, the existing camera/gauge path is unchanged.
    """
    def snapshot(self, op=None): ...
