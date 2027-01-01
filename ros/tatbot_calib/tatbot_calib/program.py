"""The fitted tool's tip across its axis, from opposed side touches on the station probe (ros/README.md section 7).

A tool without a probe contact model is refused (exit 3) before anything moves.
S0 takes the station fix and sets the floor; S1 searches for the stylus from the fix, bisects the ball's top and
centres opposed pairs on the tool's wall at its side height; S4 does the same at further upright yaws. Turning the
tool about its own axis turns a tip error with it while the ball stands still, so the fit gives the tip across the
axis (x, y in the tool mount). The tip along the axis, the axis's tilt and the joint offsets are held: from one ball
and upright yaws they trade off with each other and the tip (2026-10-01: fitted tips 64-81 mm long, joint offsets
of either sign), and page touches cancel the tip's length. S1 installs the station touch used for dips.
The whole run works square to the palette, whose lean its fiducial shows (square): upright, down and the ball's top
below are along the palette's own up, and only what the arm is sent is turned into its base.
`--station-only` ends there. A completed tip fit writes candidate.json and report.md for review before
`tatbot ros calib apply --run ID` adopts the tip.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from tatbot_contracts import flat_calibration
from tatbot_motion import dip as cap_motion
from tatbot_motion import rinse
from tatbot_motion.collision import PALETTE_BODY_MARGIN_M
from tatbot_motion.station import station_world_parts

from tatbot_calib import (
    convex_lens,
    convex_reference,
    convex_tilt,
    flat_lens,
    geometry,
    halo,
    moved,
    reach,
    solve,
    square,
    station,
)
from tatbot_calib.tool import ToolRefusedError, fitted_tool

WORKFLOW = "ros-calib"
# The run ends landed: every Cartesian park pose over the ball drove joint 3 into its limit.
RETREAT_LIFT_M = 0.06
HOME_STEP_RAD = 0.02   # home checks the landing's joint line in steps no joint turns more than this across
PART_UP_M = (0.15, 0.20)   # home's parting heights, tried in turn: 150 mm up from a swap's last hold keeps its
                           # landing line 58 mm high or more (2026-11-20)
SIDE_RETRIES = (0.0, 0.0025, 0.0050)   # a missing side trigger expects the ball one cap farther
# The arm travels this far past first contact, unseen by its encoders, before a side touch trips: the trips of
# 2026-10-02 lay on circles of 1.76-1.89 mm about the stylus where the body and ball reach 3.03 mm. Planned without
# it, every pair's second touch stopped short of the stylus by about this much.
SIDE_GIVE_M = 0.0012
HOLE_MARGIN_M = 0.0003         # an edge pass stops with the ball this far clear of the hole's edge
# An edge pass stops this far inside the side radius. Near the ring's end the wall meets the ball too shallowly to
# trip: a pass that ended 0.8 mm inside it deflected the stylus with no trigger, which read triggered only after
# the pass had stopped (2026-09-28). A ball on the wall at the side touches' height trips before this.
EDGE_SHORT_M = 0.0004
# The floor: no way the run plans takes the tool's lowest point more than FLOOR_UNDER_TOP_M under the ball's top
# (operator, 2026-09-29, after a search pass 11 mm under the fix's ball came down beside the probe onto its base).
# It is square to the palette over the palette itself, PALETTE_REACH_M about the ball, and level past it, where the
# palette's plane drawn on would run into the air on one side and under the table on the other.
# Until S1 has touched the top, the top is the station fix's, good to FIX_HEIGHT_M in height (the D555's depth
# through the arm's registration, and the tool's nominal tip: 0.7 mm apart on the palette camera, 2026-10-02), and
# the floor stands that much higher.
FLOOR_UNDER_TOP_M = 0.010
PALETTE_REACH_M = 0.16         # the ultrasound palette's far corner stands 154 mm from its ball
FIX_HEIGHT_M = 0.002
# The search's end plane under the fix's ball, over the floor: the stylus (ball, shaft, cone: 22.6 mm over the
# collar) stands in the tool's way there for a fix up to 5 mm high and FIX_HEIGHT_M low. A tool whose side height is
# lower searches SEARCH_OVER_SIDE_M over it: a narrow tip touched 0.8 mm up passes over the ball at its side height
# from a fix 2 mm high, and 1 mm higher it meets the tip or the body's end from a fix 2 mm off either way.
SEARCH_BELOW_M = 0.004
SEARCH_STEP_DOWN_M = 0.003     # a search that met nothing goes once more this much lower (Calibration.s1)
SEARCH_OVER_SIDE_M = 0.001
# A search starts where no ball within SEARCH_ACROSS_M of the estimate lies under the tool coming down onto the
# start: the stylus reaches the search's height, a fix FIX_HEIGHT_M low and the ball's radius over its end plane, and
# the tool's envelope is widest there (Calibration.search_standoff).
SEARCH_ACROSS_M = 0.012
# When the way from where the arm stands to over the ball is not planned, a staging pose on the way in: the tool
# upright, this far along from the tool toward the station (nearest the middle first), at the tool's height and this
# much over it, turned these degrees from the base heading.
STAGING_ALONG = (0.5, 0.3, 0.7)
STAGING_OVER_M = (0.0, 0.05)
STAGING_TURN_DEG = (-30.0, 0.0, 30.0, -60.0, 60.0)
SEARCH_MARGIN_M = 0.002
# A seed from the arm's last touch (search_seed) is used only within these of it: the tip's error across the axis
# turns with the heading.
SEED_TURN_DEG = 5.0
SEED_MAX_M = 0.02
# Across another registration the touched ball itself starts the search (across_seed) when the fix stands within this
# of it: twice the 3.0-3.3 mm the overhead put the fix off the touched ball through two setups (2026-10-23, 10-25)
SEED_ACROSS_M = 0.006
# When nothing meets the search's line, further lines run this many side radii apart: a pass meets the stylus
# within about the tool's side radius across its line (the wall and the ball, the tool widening above them), so
# the lines leave no gap. The laser's reach covers the prior's 12 mm from one line; a cartridge's tube needs more.
SEARCH_LINE_SPACING = 1.8
TOP_OVER_M = 0.012             # the top search's upper end over the fix's top
# The top the edge passes leave room for: a pass trips only with more than EDGE_TRIGGER_M of the ball over its end
# plane where the ring meets it, and it stops with the ring's edge up to its planned distance plus the executor's lag
# (EDGE_LAG_M) off the ball's centre, so over a laser's ring the passes read the ball 0.6-1 mm under its top. Round 8
# (2026-09-29) read the blue top at 73.8-74.1 mm, its sides met the wall at the ball about a millimetre higher, and
# the floor set from the reading stood 11 mm under the ball's top. The floor stands under the highest top the passes
# allow.
EDGE_TRIGGER_M = 0.0004
EDGE_LAG_M = 0.0003
TOP_RESOLUTION_M = 0.0005
# S4's upright yaws, degrees about the base heading, farthest apart first: the tip across the axis turns with the
# yaw, so the wider the fan the better it is told from the ball. The run takes the first ATTITUDES_WANTED the
# executor plans from where the last left the arm (reach.choose_heading keeps the most it can). Tilted attitudes
# measured nothing the fit can use (2026-10-01: the axis came out 5 +- 6 deg).
DEFAULT_ATTITUDES = "-60/0,60/0,-30/0,30/0,-90/0,90/0,-45/0,45/0,-15/0,15/0"
ATTITUDES_WANTED = 3




def landed_refusal(arm: str) -> str:
    """Why a landed arm takes no goal, and what wakes it."""
    return (f"the {arm} arm has landed and stays idle until it is woken: `tatbot ros draw` and `tatbot ros calib run` "
            "wake it, or `ros2 run tatbot_session client wake` on the ros node")


LOOK_S = 0.5   # how often a running goal asks Rig.moved: the watch writes a row a second


class Rig:
    """The running stack's Touch action, the arm's joints and its safety state, for one arm."""

    moved = None   # asked before and during each goal: why what it is aimed by no longer stands (moved.Since)
    base_from_here = None   # the arm's base <- the frame this rig's goals and contacts are in (square); None: the base

    def __init__(self, arm: str):
        import rclpy
        from rclpy.action import ActionClient
        from sensor_msgs.msg import JointState
        from tatbot_description import names
        from tatbot_interfaces.action import Touch
        from tatbot_interfaces.msg import SafetyState

        rclpy.init()
        self.rclpy, self.Touch, self.arm, self.names = rclpy, Touch, arm, names
        self.node = rclpy.create_node("tatbot_calib")
        self.client = ActionClient(self.node, Touch, names.TOUCH_ACTION)
        self.safety, self.q = None, None
        self.node.create_subscription(SafetyState, names.SAFETY_TOPIC, self._on_safety, 10)
        self.node.create_subscription(JointState, "/joint_states", self._on_joints, 10)

    def _on_safety(self, msg):
        if msg.arm == self.arm:
            self.safety = msg

    def _on_joints(self, msg):
        index = {name: i for i, name in enumerate(msg.name)}
        wanted = self.names.joint_names(self.arm)
        if all(name in index for name in wanted):
            self.q = np.array([msg.position[index[name]] for name in wanted])
            if (trace := getattr(self, "joint_trace", None)) is not None:
                trace.append([time.monotonic(), *self.q.tolist()])

    def spin(self, seconds: float):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def joints(self) -> np.ndarray:
        self.q = None
        while self.q is None:
            self.spin(0.05)
        return self.q.copy()

    def page(self, timeout_s: float = 5.0):
        """The bridge's latest Page (constellationd's or the fixed one), or None within timeout_s."""
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from tatbot_interfaces.msg import Page

        got = []
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        sub = self.node.create_subscription(Page, self.names.PAGE_TOPIC, got.append, qos)
        end = time.monotonic() + timeout_s
        while not got and time.monotonic() < end:
            self.spin(0.1)
        self.node.destroy_subscription(sub)
        return got[-1] if got else None

    def goal(self, start: np.ndarray, *, move=False, direction=(0.0, 0.0, -1.0), prior=0.0, guard=None,
             speed=0.0, view=False, travel=0.0) -> dict:
        """One Touch goal from `start` (the tcp in base_from_here's frame, as `direction` and the contacts returned).
        The station's probe guard unless `guard` says otherwise: a view far from the station (a registration hold) moves
        with guard 0, none. `speed` the slow leg's, 0 for motion.yaml probe.slow_m_s; `travel` the touch's whole way at
        most, 0 for the executor's own cap. `view`: a hold by one joint move (MODE_VIEW, Calibration.go_to)."""
        from action_msgs.msg import GoalStatus
        from tatbot_description.transforms import matrix_quat

        self._stop_if_moved()
        turn = np.eye(4) if self.base_from_here is None else self.base_from_here
        start, direction = turn @ start, turn[:3, :3] @ np.asarray(direction, float)
        modes = self.Touch.Goal
        goal = modes(mode=modes.MODE_VIEW if view else modes.MODE_MOVE if move else modes.MODE_SINGLE, arm=self.arm,
                     guard=modes.GUARD_PROBE if guard is None else int(guard), prior_distance_m=float(prior),
                     speed_m_s=float(speed), max_travel_m=float(travel))
        goal.start_pose.header.frame_id = self.names.base_frame(self.arm)
        pose = goal.start_pose.pose
        pose.position.x, pose.position.y, pose.position.z = (float(v) for v in start[:3, 3])
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = matrix_quat(start)
        goal.direction.x, goal.direction.y, goal.direction.z = (float(v) for v in direction)
        if not self.client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("no /tatbot/touch server: is the stack up?")
        sent = self.client.send_goal_async(goal)
        self.rclpy.spin_until_future_complete(self.node, sent)
        handle = sent.result()
        if not handle.accepted:   # a rejection carries no reason; a landed arm's safety state gives it
            self.spin(0.3)
            if self.safety is not None and self.safety.landed:
                raise RuntimeError(f"the Touch goal was rejected: {landed_refusal(self.arm)}")
            raise RuntimeError("the Touch goal was rejected (is the arm busy?)")
        done = self._finish(handle)
        # an aborted goal (a landed arm, a refused plan) carries an empty result, which would read as a touch
        # that met nothing: a search would then call a refusal a miss
        if done.result().status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(f"the Touch goal ended with status {done.result().status}, not succeeded: "
                               f"{done.result().result.message!r}")
        r, here = done.result().result, np.linalg.inv(turn)
        met = [here @ [p.pose.position.x, p.pose.position.y, p.pose.position.z, 1.0] for p in r.contact_poses]
        return {"tripped": bool(r.tripped), "joints": list(r.joints), "run_dir": r.run_dir, "message": r.message,
                "contact": [point[:3].tolist() for point in met]}

    def _stop_if_moved(self, handle=None) -> str | None:
        """Raise for a move seen before a goal is sent; cancel a running one's `handle` and say why. It stands for every
        goal after it, a caller's next try included, until close_rig takes the arm home."""
        why = self.moved() if self.moved is not None else None
        if why is None:
            return None
        self.moved = lambda: why
        if handle is None:
            raise moved.MovedError(why)
        handle.cancel_goal_async()
        return why

    def _finish(self, handle):
        """The goal's end. A cancelled one leaves the arm holding where it is, for close_rig to lift."""
        done, why = handle.get_result_async(), None
        while not done.done() and self.rclpy.ok():
            self.rclpy.spin_until_future_complete(self.node, done, timeout_sec=LOOK_S)
            if why is None:
                why = self._stop_if_moved(handle)
        if why is not None:
            raise moved.MovedError(why)
        return done

    def land(self, clear: bool = False) -> str:
        """The driver's verified landing (the Land action): rest pose, then idle. `clear`: its joint line to rest was
        checked clear (home), so the stack lands without lifting off a skin first. The driver refuses to land while the
        e-stop is pressed, so that is said at once instead of after the landing's whole budget."""
        if self.safety is not None and not self.safety.estop_ok:
            raise RuntimeError(f"{self.arm} holds where it is: the emergency stop is pressed")
        from action_msgs.msg import GoalStatus
        from tatbot_interfaces.action import Land

        client = self.rclpy.action.ActionClient(self.node, Land, self.names.LAND_ACTION)
        if not client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("no /tatbot/land server")
        sent = client.send_goal_async(Land.Goal(arms=[self.arm], clear_of_skin=bool(clear)))
        self.rclpy.spin_until_future_complete(self.node, sent)
        handle = sent.result()
        if not handle.accepted:
            raise RuntimeError("the Land goal was rejected")
        done = handle.get_result_async()
        self.rclpy.spin_until_future_complete(self.node, done)
        response = done.result()
        if response.status != GoalStatus.STATUS_SUCCEEDED or list(response.result.landed) != [True]:
            raise RuntimeError(f"landing failed for {self.arm} (status {response.status}): {response.result.message}")
        return response.result.message

    def close(self):
        try:
            self.node.destroy_node()
        finally:
            self.rclpy.try_shutdown()


class Calibration:
    """One run over the station, in `kin`'s frame: square to the palette when `kin` and the run's fix come from
    square.to_palette, the arm's base otherwise."""

    def __init__(self, rig: Rig, run, repo: Path, arm: str, halo_tip: halo.Halo, heading_deg: float, kin):
        self.kin = kin
        self.rig, self.run, self.repo, self.arm, self.halo = rig, run, repo, arm, halo_tip
        self.heading = math.radians(heading_deg)
        self.contacts: list[solve.Contact] = []
        self.ball: np.ndarray | None = None
        self.side_radius = halo_tip.wall_radius_m + halo.BALL_RADIUS_M - SIDE_GIVE_M   # where a side touch trips
        self.lateral_cap_m = 0.0025    # motion.yaml probe.lateral_cap_m (run() reads it)
        self.clearance_m = 0.030       # motion.yaml probe.clearance_m (run() reads it)
        self.search_speed_m_s = 0.0    # motion.yaml probe.search_m_s (run() reads it); 0: probe.slow_m_s
        # the station's parts to keep out of: the fix's palette pose, carried with the ball's current estimate
        # (the parts are rigid about it, and the fix itself stood 10 mm off on 2026-09-28)
        self.station_pose: np.ndarray | None = None
        self.ball_in_palette, self.inkcaps = np.zeros(3), ()
        self.holder: list = []         # the rinse holder's parts where the fix placed it (tatbot_motion.rinse.parts)
        self.proven = False            # a trip in this run has shown the probe fires (the search rule)
        self.trips = 0                 # how many touches have tripped: a search counts its own
        self.seeded = False            # the ball estimate is a search_seed, good across, not in height
        self.preview_only = False      # convex rehearsal failures must not command a retreat lift
        self.stuck = False             # a ring's back-out failed (back_out): the run ends without its lift
        self.world_from_here: np.ndarray | None = None    # this run's frame in the collision scene's world (world_from_here)
        # the posts the wrist must keep clear of (reach.overhead_post, in the arm's base), and the wrist's bodies
        self.posts: list | tuple = ()
        self.bodies: list = []
        self.motion: dict | None = None   # motion.yaml (run() loads it): the executor's way to each goal
        self.floor_z = -math.inf       # the tool's lowest point stays over this (place_station sets it)
        self.s1_side_radius: float | None = None     # S1's side pairs' half-span: the side radius until two yaws are fitted
        self.edges: tuple | None = None              # the last edge passes (top()): the axis's start and stop, the lowest miss, any trip
        self.fix: station.StationFix | None = None       # the overhead reading this run began with
        self.guard = None              # the stack's collision guard (tatbot_motion.collision), when it has one
        self.fitted: solve.Fit | None = None             # the fit so far (solve.Fit), which places the ball for the next yaw
        self.tip0: np.ndarray | None = None               # the installed tip in the tool mount (the tcp the executor plans with)
        self.mount_in_tcp: np.ndarray | None = None

    @property
    def rig(self) -> Rig | None:
        return self._rig

    @rig.setter
    def rig(self, rig: Rig | None) -> None:
        """The rig takes this run's frame with it, so that no pose of one goes out as a pose of the other."""
        if rig is not None:
            rig.base_from_here = square.base_from(self.kin)
        self._rig = rig

    def wall_floor(self) -> float:
        """The tool's radius at least, for keep-out checks: the wall the side touches measure (the side radius and
        the give, less the ball's) where it is wider than the datasheet's (2026-09-28: the laser's 9.0 mm against 7.7)."""
        return self.side_radius + SIDE_GIVE_M - halo.BALL_RADIUS_M

    @property
    def search_below(self) -> float:
        return min(SEARCH_BELOW_M, self.halo.side_height_m + SEARCH_OVER_SIDE_M)

    def search_standoff(self) -> float:
        """How far short of its expected contact a search touch starts (SEARCH_ACROSS_M)."""
        reach = self.search_below + FIX_HEIGHT_M + halo.BALL_RADIUS_M
        return (SEARCH_ACROSS_M + self.halo.widest_m(reach) + halo.BALL_RADIUS_M + SEARCH_MARGIN_M
                - self.side_radius)

    def station_now(self) -> np.ndarray:
        """base <- palette_root: the fix's pose, carried with the ball's estimate once there is one (2026-09-30:
        anchored to no ball, every part stood at NaN and every body read -inf mm from it)."""
        if self.ball is None:
            return np.asarray(self.station_pose, float)
        return station.anchored(self.station_pose, self.ball, self.ball_in_palette)

    def zones(self) -> list:
        if self.station_pose is None:
            return []
        pose = self.station_now()
        carried = pose[:3, 3] - np.asarray(self.station_pose, float)[:3, 3]   # the holder moves with the palette's estimate
        return (station.parts(pose, self.inkcaps, station.fitted_palette_urdf(self.repo))
                + [(name, centre + carried, radius, post) for name, centre, radius, post in self.holder]
                + post_parts(self.kin, self.posts, float(self.station_pose[2, 3])))

    def stands_here(self, ball: np.ndarray, height: bool) -> None:
        """What the session keeps the arm and its tool off goes where this run's touches found the ball, and with it what this
        run's own guard does. Without `height` only across: every tool but one whose passes trip over the ball's top
        (finds_the_height) puts the ball 5 to 8 mm under this run's reading, wherever it stands, and what stands there would then
        be kept off by so much less. A kept touch of an earlier run is not told: its height may stand 12 mm under the overhead's
        (station.FIX_HEIGHT_CAMERA_M), and one 11 mm too low took the marker within 7.6 mm of the probe, believed 18.6."""
        ball = np.array([*ball[:2], ball[2] if height else self.fix.ball[2]], float)
        found = self.fix.posed(station.anchored(self.fix.base_from_palette, ball, self.ball_in_palette), ball)
        if station.save_guard_found(self.arm, square.record_in_base(self.kin, found)):
            self.say(f"the arm keeps off the palette {np.round((ball - self.fix.ball) * 1000, 1).tolist()} mm from where the "
                     "overhead camera saw it")
            if self.guard is not None:
                self.guard.restore_station(self.repo, self.arm)

    def lowest(self, points, axis) -> float:
        """The tool's lowest point with its end-plane centre at points (not the first: where it is now) and its
        axis `axis` (one 3-vector, or one per point in points[1:]): the end's ring hangs its radius times the
        axis's tilt under the centre. Over the palette the height is along its own up, past it (PALETTE_REACH_M) along
        the real vertical; the two agree at the ball."""
        axes = [axis] * len(points[1:]) if np.asarray(axis, float).ndim == 1 else axis
        turn = square.base_from(getattr(self, "kin", None))
        heights = []
        for p, a in zip(points[1:], axes, strict=True):
            if turn is not None and math.dist(p[:2], self.ball[:2]) > PALETTE_REACH_M:
                p, a = turn[:3, :3] @ p + turn[:3, 3], turn[:3, :3] @ a
            heights.append(float(p[2]) - self.halo.wall_radius_m * float(np.hypot(a[0], a[1])))
        return min(heights)

    def floor_check(self, label: str, points, axis, stands_at: float | None = None) -> None:
        """Check the tool floor. A back-out already below it may retrace the pass at its measured
        height with STANDS_SLACK_M for jitter (2026-09-30, round 17 sagged 0.1 mm)."""
        low = self.lowest(points, axis)
        floor = self.floor_z
        if stands_at is not None and stands_at < floor:
            floor = stands_at - STANDS_SLACK_M
        if low < floor:
            raise RuntimeError(f"{label}: its way takes the tool to z {low * 1000:.1f} mm, under the floor at "
                               f"{floor * 1000:.1f} mm; not sent")

    def way_check(self, label: str, poses, q=None, *, stands_at: float | None = None) -> np.ndarray | None:
        """Plan from q (the current joints by default) to the first pose and solve each further pose from the
        preceding joints. Raise RuntimeError on planning failure or a failed path check. Check the floor, apply the
        collision guard when available, check wrist clearance against known posts, and enforce
        PALETTE_BODY_MARGIN_M when the guard can place the station parts. Return the final joints. Without a
        planner, check the poses against the floor and return None."""
        from tatbot_calib import ready

        if self.motion is None:
            self.floor_check(label, [None, *(pose[:3, 3] for pose in poses)], [pose[:3, 2] for pose in poses],
                             stands_at=stands_at)
            return None
        from tatbot_motion.clik import PlanError

        try:
            rows = reach.planned_path(self.kin, self.motion, self.rig.joints() if q is None else q, poses[0])
            for pose in poses[1:]:
                rows = np.vstack([rows, ready.solve_ik_seeded(self.kin, pose, rows[-1])])
        except (ValueError, PlanError) as error:   # 2026-09-29: an IK stall here ended a run before any motion
            raise RuntimeError(f"{label}: no plan to it ({error}); not sent") from None
        self.rows_check(label, rows, stands_at=stands_at)
        return rows[-1]

    def view_way(self, label: str, pose: np.ndarray) -> str | None:
        """Why a hold at `pose` cannot go by one joint move from where the arm stands (Touch MODE_VIEW, the
        executor's ready.view_move), or None: the move dips under its lower end (ready.station_dip), fails
        rows_check, or brings the tool's envelope onto a station part or within clearance_m of the stylus: a column
        about the ball up to that far over its top, which the station's way rises to before it crosses."""
        try:
            self.checked_view(label, pose)
        except (ValueError, RuntimeError) as error:
            return str(error)
        return None

    def checked_view(self, label, pose, q=None):
        """Check the executor's exact MODE_VIEW path from a supplied seed and return its endpoint."""
        if self.motion is None or self.station_pose is None or self.ball is None:
            raise RuntimeError("nothing places the station")
        if q is None:
            q = self.rig.joints()
        move = reach.view_move(self.kin, self.motion, q, pose)
        self.rows_check(label, move.q)
        reach_m = halo.BALL_RADIUS_M + self.clearance_m
        zones = self.zones() + [("probe's stylus", self.ball + [0.0, 0.0, reach_m], reach_m, True)]
        tcps = np.array([self.kin.fk(row) for row in move.q])
        if (zone := halo.meets(tcps[:, :3, 3], tcps[:-1, :3, 2], zones, self.halo, self.wall_floor())) is not None:
            raise RuntimeError(f"the tool would meet the {zone}")
        return move.q[-1]

    def go_to(self, label: str, pose: np.ndarray) -> None:
        """A hold's travel: one joint move (MODE_VIEW) where view_way lets it, else the station's way (MODE_MOVE) once
        way_check passes that (RuntimeError, nothing sent, when it does not). Each hold over the station's way rose
        30 mm turning, crossed and came down, three starts and stops in 11-23 s (2026-10-22)."""
        why = self.view_way(label, pose)
        if why is None:
            self.rig.goal(pose, view=True)
            return
        self.say(f"{label}: by the station's way ({why})")
        self.way_check(label, [pose])
        self.rig.goal(pose, move=True)

    def rows_check(self, label: str, rows, *, stands_at: float | None = None) -> None:
        """way_check's refusals of rows of joints from where the arm stands (rows[0]); [q, q]: the arm standing at q."""
        tips = [self.kin.fk(row) for row in rows]
        if stands_at is not None:
            # Planning reads the joints again. A ring back above the floor has no sag allowance.
            start = tips[0]
            stands_at = max(stands_at, self.lowest([None, start[:3, 3]], start[:3, 2]))
        self.floor_check(label, [tip[:3, 3] for tip in tips], [tip[:3, 2] for tip in tips[1:]], stands_at=stands_at)
        why = self.guard.refusal(self.arm, rows) if self.guard is not None else None
        if why:   # the session refuses it too
            raise RuntimeError(f"{label}: {why}")
        if self.posts:
            gap, row = reach.path_clearance(self.kin, rows, self.bodies, self.posts)
            if gap < reach.CLEARANCE_M:
                raise RuntimeError(f"{label}: the wrist would pass {gap * 1000:.0f} mm from the overhead camera's "
                                   f"post (at the tcp {np.round(self.kin.fk(row)[:3, 3], 3).tolist()}); not sent")
        self.palette_check(label, rows)

    def palette_check(self, label: str, rows) -> None:
        """Check xArm links and wrist bodies against the station independently of the tool's halo.
        Without a scene or registration, the bodies cannot be placed and the caller reports that once.
        """
        parts = self.world_parts()
        if parts is None or self.guard is None:
            return
        scene = self.guard.scene
        gap = scene.parts_clearance(self.arm, rows, parts, max_step_rad=float(self.guard.step_rad))
        if gap.distance_m < PALETTE_BODY_MARGIN_M:
            raise RuntimeError(f"{label}: the arm's {gap.body_a.split('/')[-1]} would pass "
                               f"{gap.distance_m * 1000:.0f} mm from the station's {gap.body_b}, "
                               f"under {PALETTE_BODY_MARGIN_M * 1000:.0f}; not sent")

    def world_parts(self) -> list | None:
        """The station's parts (zones) in the collision scene's world (station_world_parts). None without a scene
        or a registration (S0 says which)."""
        if self.guard is None or self.world_from_here is None or self.station_pose is None:
            return None
        table = float(self.station_now()[2, 3])
        return station_world_parts(self.zones(), self.world_from_here, table)

    def station_gap(self, rows) -> float:
        """How near (m) the arm's bodies but its tool come to the station's parts along rows of joints
        (reach's `station`, which keeps PALETTE_BODY_MARGIN_M); inf when nothing can place them."""
        parts = self.world_parts()
        if parts is None or self.guard is None:
            return math.inf
        return self.guard.scene.parts_clearance(self.arm, rows, parts, max_step_rad=float(self.guard.step_rad)).distance_m

    # --- records -----------------------------------------------------------------------------
    def log(self, name: str, row: dict):
        with (self.run.dir / name).open("a") as out:
            out.write(json.dumps(row) + "\n")

    def say(self, text: str):
        print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)
        self.log("events.jsonl", {"t": time.time(), "text": text})

    def heading_vector(self) -> np.ndarray:
        return np.array([math.cos(self.heading), math.sin(self.heading), 0.0])

    # --- touches -----------------------------------------------------------------------------
    def check_touch(self, plan, extra, q, *, preview=False):
        """Shared by preflight and execution. Preview continues from a predicted retraction."""
        start = plan.start
        here = self.kin.fk(q)[:3, 3]
        end = start.copy()
        travel = (reach.travel_m(self.kin, self.motion, plan, extra) if self.motion is not None
                  else plan.prior_m + extra + self.lateral_cap_m)
        end[:3, 3] += travel * plan.direction
        route = reach.route(self.kin, here, plan, self.clearance_m, extra + halo.KEEP_OUT_CAP_M)
        if travel > plan.prior_m + extra + halo.KEEP_OUT_CAP_M:
            route.append(end[:3, 3])
        zone = halo.meets(route, start[:3, 2], self.zones(), self.halo, self.wall_floor())
        if zone is not None:
            raise RuntimeError(f"{plan.label}: its route would meet the {zone}; not sent")
        self.floor_check(plan.label, [here, start[:3, 3], route[-1]], start[:3, 2])
        poses = [start, end]
        if preview:
            back = start.copy()
            back[:3, 3] += (plan.prior_m - self.motion["probe"]["back_off_m"]) * plan.direction
            poses.append(back)
        return self.way_check(plan.label, poses, q) if preview else self.way_check(plan.label, poses)

    def touch(self, plan: halo.TouchPlan, group: str, retries) -> dict | None:
        """One planned touch, retried expecting the contact farther on a missing trigger. The contact's
        edge joints go to the fit (side), or only to the log (search, edge passes)."""
        for extra in retries:
            start = plan.start.copy()
            self.check_touch(plan, extra, self.rig.joints())
            self.preview_only = False
            # over a leaning palette the executor's own cap takes the wrong way for the stylus's (reach.travel_m)
            capped = ({} if square.base_from(self.kin) is None or self.motion is None
                      else {"travel": reach.travel_m(self.kin, self.motion, plan, extra)})
            result = self.rig.goal(start, direction=plan.direction, prior=plan.prior_m + extra,
                                   speed=self.search_speed_m_s if plan.kind == "search" else 0.0, **capped)
            row = {"group": group, "kind": plan.kind, "label": plan.label, "extra_m": extra,
                   "start": start.tolist(), "direction": plan.direction.tolist(), "prior_m": plan.prior_m, **result}
            self.log("touches.jsonl", row)
            if result["message"].startswith(("error", "landed", "cancelled")):
                raise RuntimeError(f"{plan.label}: {result['message']}")
            across = plan.kind in ("side", "search")
            if result["tripped"]:
                self.proven = True
                self.trips += 1
                if plan.kind == "side":
                    self.contacts.append(solve.Contact("side", np.array(result["joints"]), group, plan.label[-1]))
                if (across or plan.kind == "edge") and self.lift_meets_stylus(plan):
                    self.back_out(plan, group)
                return result
            if across and (self.halo.hole_takes_ball or self.lift_meets_stylus(plan)):
                self.back_out(plan, group)
        self.say(f"{group} {plan.label}: no trigger within its retries")
        return None

    def lift_meets_stylus(self, plan: halo.TouchPlan) -> bool:
        """Whether the next goal's lift, along the real vertical, would carry the tool into the stylus from where the
        executor leaves it after this touch, probe.back_off_m off it: over a palette leaning that way it drifts there."""
        if square.base_from(self.kin) is None or self.motion is None or self.ball is None:
            return False
        under = float(self.ball[2] - plan.start[2, 3])
        return halo.drift_m(plan.direction, under, square.upward(self.kin)) > float(self.motion["probe"]["back_off_m"]) / 2

    def back_out(self, plan: halo.TouchPlan, group: str) -> None:
        """After a ring's side or search pass that met nothing, or a touch whose lift would meet the stylus
        (lift_meets_stylus), straight back along its line to where it started, under the probe guard, before anything
        lifts: a ring can end such a pass over the stylus, pressing it
        without a trigger, and the next way's lift then drags it (lifting a loaded ring can trip the probe and let
        joint windup snap the stylus into the ring's hole). A goal starting where the arm stands
        is not routed through the clearance plane (tatbot_calib.ready.station_way). A back-out that trips or is
        refused leaves the arm where it is (self.stuck): the run ends without its lift."""
        here = self.kin.fk(self.rig.joints())
        travel = float(np.linalg.norm(here[:3, 3] - plan.start[:3, 3]))
        if travel < 0.001:
            return
        back = -np.asarray(plan.direction, float)
        end = here.copy()
        end[:3, 3] += (travel + self.lateral_cap_m) * back
        label = f"{plan.label} back"
        asked, self.rig.moved = self.rig.moved, None   # it leaves the stylus, wherever that has gone
        try:
            now = self.lowest([None, here[:3, 3]], here[:3, 2])
            self.floor_check(label, [here[:3, 3], end[:3, 3]], here[:3, 2], stands_at=now)
            self.way_check(label, [here, end], stands_at=now)
            result = self.rig.goal(here, direction=back, prior=travel)
        except RuntimeError:
            self.stuck = True
            raise
        finally:
            self.rig.moved = asked
        self.log("touches.jsonl", {"group": group, "kind": "back", "label": label, "extra_m": 0.0,
                                   "start": here.tolist(), "direction": back.tolist(), "prior_m": travel, **result})
        if result["tripped"] or result["message"].startswith(("error", "landed", "cancelled", "refused")):
            self.stuck = True
            raise RuntimeError(f"{label}: {result['message'] or 'tripped'}; the ring may be on the stylus, so the arm "
                               "stays where it is for the operator")

    def pair(self, rotation, group, heading, name: str, search: bool = False) -> tuple[float, float] | None:
        """An opposed pair of side touches along the pair's axis u, re-centring on each: a contact moving along
        +u puts the ball a side radius ahead of it, so the second touch is planned from the first's contact.
        Both: (the unbiased midpoint, the half-span); otherwise None, with the estimate re-centred on whatever
        tripped. A missed second touch reads the same as a probe that did not fire, and only the other pair
        tells them apart, so it never retries; nothing retries before a trip has shown the probe fires, and a
        search, which covers its whole uncertainty in one travel, never retries."""
        if self.ball is None:
            return None
        axis = rotation[:, 2]
        d, p = halo._across(axis, heading)
        u = {"p": p, "d": d}[name]
        shape = {"standoff_m": self.search_standoff(), "height_m": self.search_below, "kind": "search"} if search else {}
        hits = []
        for k, (label, sign) in enumerate(((f"+{name}", 1.0), (f"-{name}", -1.0))):
            plans = {plan.label: plan for plan in
                     halo.side_touches(self.ball, rotation, heading, self.halo, self.side_radius, **shape,
                                       up=square.upward(self.kin))}
            try:
                result = self.touch(plans[label], group,
                                    SIDE_RETRIES if k == 0 and self.proven and not search else (0.0,))
            except RuntimeError as error:
                # a search pass the checks refuse is not sent, and its opposite may be: the wrist keeps off the
                # camera's post from one side of a line and not the other (round 13, 2026-09-30, the -4.2 mm line)
                if not search or self.stuck or _latched(self) or isinstance(error, moved.MovedError):
                    raise
                self.say(f"{group} {label}: not sent ({error})")
                continue
            if result is None:
                continue
            at = float(np.array(result["contact"][0]) @ u)
            hits.append(at)
            self.ball = self.ball + (at + sign * self.side_radius - self.ball @ u) * u
        if len(hits) < 2:
            return None
        middle = (hits[0] + hits[1]) / 2.0
        self.ball = self.ball + (middle - self.ball @ u) * u
        return middle, (hits[1] - hits[0]) / 2.0

    def sides(self, rotation: np.ndarray, group: str, heading: np.ndarray,
              search: bool = False) -> tuple[np.ndarray, float, float] | None:
        """Centre using complete opposed pairs; retry a direction only after another trip moved the estimate."""
        if self.ball is None:
            return None
        half, tried = {}, {}
        for name in ("p", "d", "p", "d", "p", "d"):
            if name in half or (name in tried and np.allclose(tried[name], self.ball, atol=1e-6)):
                continue
            tried[name] = self.ball.copy()
            got = self.pair(rotation, group, heading, name, search)
            if got is not None:
                half[name] = got[1]
            if len(half) == 2:
                return self.ball.copy(), half["d"], half["p"]
        return None

    def search(self, rotation: np.ndarray, heading: np.ndarray, group: str = "S1 search", lines: bool = True
               ) -> tuple[np.ndarray, float, float] | None:
        """S1's search, and an S4 yaw's when the fit has not placed the ball: sides() through the estimate. A pass
        meets the stylus only within the
        tool's reach across its line, a few millimetres for a cartridge's tube: when none of this search's passes
        trips, opposed pairs run along lines offset across, nearer lines first, as far as the prior's 12 mm, and the
        first that trips re-centres the estimate for sides() to centre the stylus from there."""
        if self.ball is None:
            return None
        trips = self.trips
        found = self.sides(rotation, group, heading, search=True)
        if found is not None or self.trips > trips or not lines:
            return found
        _, across = halo._across(rotation[:, 2], heading)
        origin, step = self.ball.copy(), SEARCH_LINE_SPACING * (self.side_radius + SIDE_GIVE_M)
        for k in (1, -1, 2, -2, 3, -3, 4, -4):
            if abs(k) * step > SEARCH_ACROSS_M:
                break
            self.ball = origin + k * step * across
            self.say(f"{group}: nothing met the search's line; one {k * step * 1000:+.1f} mm across it")
            self.pair(rotation, group, heading, "d", search=True)
            if self.trips > trips:
                return self.sides(rotation, group, heading, search=True)
        self.ball = origin
        return None

    # --- stages ------------------------------------------------------------------------------
    def approach(self, prior: np.ndarray) -> None:
        """Nothing when the executor plans a way from here to the tool upright over `prior`; else by way of a
        staging pose (STAGING_*) from which it does, both through way_check (the guard, posts, floor and station
        bodies as for any goal). RuntimeError when neither is planned: nothing moved."""
        over = halo.tool_pose(prior + [0.0, 0.0, reach.APPROACH_OVER_M], self.heading)
        try:
            self.way_check("over the ball", [over])
            return
        except RuntimeError as error:
            first = str(error)
        # over the floor, not the palette: the staging poses stand upright in the arm's base
        here = square.in_base(self.kin, self.kin.fk(self.rig.joints()))[:3, 3]
        there = square.in_base(self.kin, over)[:3, 3]
        refused = [first]
        for along in STAGING_ALONG:
            xy = here[:2] + along * (there[:2] - here[:2])
            for rise in STAGING_OVER_M:   # not `over`: the way checked after the staging pose is over the ball's
                for turn in STAGING_TURN_DEG:
                    pose = square.from_base(self.kin, halo.tool_pose(np.array([xy[0], xy[1], here[2] + rise]),
                                                                     self.heading + math.radians(turn)))
                    label = f"staging ({xy[0]:.3f}, {xy[1]:.3f}, {here[2] + rise:.3f}) {math.degrees(self.heading) + turn:+.0f}"
                    try:
                        q = self.way_check(label, [pose])
                        self.way_check(f"{label} on over the ball", [over], q)
                    except RuntimeError as error:
                        refused.append(str(error))
                        continue
                    self.say(f"S1: no way over the ball from where the arm stands; moving by way of the {label}")
                    self.rig.goal(pose, move=True)
                    return
        raise RuntimeError("S1: no way over the ball from where the arm stands, nor by way of a staging pose: "
                           + "; ".join(refused[:3]) + (f"; and {len(refused) - 3} more" if len(refused) > 3 else ""))

    def clear(self, plans: list[halo.TouchPlan]) -> halo.TouchPlan:
        """The first plan whose way from here meets no keep-out zone."""
        here = self.kin.fk(self.rig.joints())[:3, 3]
        for plan in plans:
            if halo.meets(reach.route(self.kin, here, plan, self.clearance_m), plan.start[:3, 2], self.zones(),
                          self.halo, self.wall_floor()) is None:
                return plan
        raise RuntimeError(f"every {plans[0].kind} plan's way meets a keep-out zone")

    def top(self, rotation: np.ndarray, heading: np.ndarray, met: float, over: float, group: str) -> float:
        """The ball's top over the centred estimate, by bisection of edge passes: at `met` the stylus stood above
        the end plane (a side or search touch met it there), and `over` is taken to pass over the top until
        tested. A pass stops with the ball under the ring, never the hole. Returns the ball centre's height."""
        if self.ball is None:
            raise RuntimeError("ball position is not initialized")
        side = self.clear(halo.side_touches(self.ball, rotation, heading, self.halo, self.side_radius,
                                            up=square.upward(self.kin)))
        # with its cap, a pass ends with the axis short of where a ball on the wall trips in its direction, and
        # never nearer than a hole's radius the ball could enter, the ball's and a margin. A bore narrower than
        # the ball keeps it out: the pass goes on until the ball is under the ring's middle.
        stop = (max(self.side_radius - EDGE_SHORT_M, self.halo.hole_radius_m + halo.BALL_RADIUS_M + HOLE_MARGIN_M)
                if self.halo.hole_takes_ball else self.halo.rim_radius_m)
        prior = min(side.prior_m, self.side_radius + side.prior_m - self.lateral_cap_m - stop)
        tested, tripped = False, False
        if not self.halo.edges_trip:
            # every pass would read a miss, and the bisection would settle on `met` (2026-10-05..12): settle there
            # without the passes' 3 minutes. The side touches that centred the stylus set its height, as they did.
            over, tested = met + TOP_RESOLUTION_M, True
        while self.halo.edges_trip and over - met > TOP_RESOLUTION_M:
            z = (met + over) / 2.0
            if self.touch(halo.edge_pass(side, z, prior), f"{group} top", (0.0,)) is not None:
                met, tripped = z, True
            else:
                over, tested = z, True
        if not tested and self.touch(halo.edge_pass(side, over, prior), f"{group} top", (0.0,)) is not None:
            raise RuntimeError(f"the stylus still stands at z {over:.4f} m, over the searched range: the prior is "
                               "too far off to trust its height")
        start = side.start[:3, 3]   # the axis stops at the pass's cap, the executor's lag short of it
        self.edges = (start, start + (prior + self.lateral_cap_m - EDGE_LAG_M) * side.direction, over, tripped)
        self.say(f"{group}: the ball's top between {met * 1000:.1f} and {over * 1000:.1f} mm (base z)")
        self.bound_top(self.ball)
        return (met + over) / 2.0 - halo.BALL_RADIUS_M

    def bound_top(self, ball: np.ndarray) -> None:
        """The highest the ball's top can stand, its centre at `ball`, after the last edge passes (top()): over their
        lowest miss by the trigger's depth and the ball's fall from its top to the nearest the ring came on its way. A
        ring that never came within the ball's radius of its centre could not meet it, and its top is unmeasured. The
        floor stands FLOOR_UNDER_TOP_M under it."""
        start, end, over, _ = self.edges
        path = (end - start)[:2]
        along = float(np.clip((ball - start)[:2] @ path / (path @ path), 0.0, 1.0))
        near = max(0.0, float(np.linalg.norm((ball - start)[:2] - along * path)) - self.halo.wall_radius_m)
        if near >= halo.BALL_RADIUS_M:
            raise RuntimeError(f"the edge passes' ring stayed {near * 1000:.1f} mm off the ball centred at "
                               f"({ball[0]:.4f}, {ball[1]:.4f}) m: they cannot reach over it, so its top is unmeasured")
        top_bound = over + EDGE_TRIGGER_M + halo.BALL_RADIUS_M - math.sqrt(halo.BALL_RADIUS_M ** 2 - near ** 2)
        self.floor_z = top_bound - FLOOR_UNDER_TOP_M
        self.say(f"the ball's top at most {top_bound * 1000:.1f} mm; the floor is now z {self.floor_z * 1000:.1f} "
                 f"mm, {FLOOR_UNDER_TOP_M * 1000:.0f} mm under it")

    def search_heading(self) -> np.ndarray:
        """The search pairs' heading: the base heading turned (by under 45 degrees) until the palette camera
        stands midway between two of the four starts, which the search's wider starts would otherwise near."""
        if self.ball is None:
            return self.heading_vector()
        camera = next((centre for name, centre, *_ in self.zones() if name == "palette_camera"), None)
        if camera is None:
            return self.heading_vector()
        toward = math.atan2(camera[1] - self.ball[1], camera[0] - self.ball[0]) + math.pi / 4.0
        a = toward + round((self.heading - toward) / (math.pi / 2.0)) * math.pi / 2.0
        return np.array([math.cos(a), math.sin(a), 0.0])

    def step_down(self, across: np.ndarray) -> bool:
        """The search's estimate and the floor SEARCH_STEP_DOWN_M lower, back at `across` (where the search started:
        a pass that tripped moved the estimate). The D555 reads the station high: 3-5 mm through the 10-12
        registrations, and 6.2 mm on one, where every pass went over the ball's top. A search can also graze the
        top without centring it (10-13: 7 of 24 needle passes tripped, never an opposed pair, at one height).
        The retry assumes the height estimate was high. Lowering the estimate and floor together preserves
        the floor's distance below the estimated top."""
        if self.stuck or _latched(self):
            return False
        self.ball[:2] = across[:2]
        self.ball[2] -= SEARCH_STEP_DOWN_M
        self.floor_z -= SEARCH_STEP_DOWN_M
        self.say(f"S1: nothing met; searching again {SEARCH_STEP_DOWN_M * 1000:.0f} mm lower")
        return True

    def find_stylus(self, rotation: np.ndarray):
        """A seeded search tries centred opposed pairs, returns on success, and returns None if stepping down is
        refused. After a successful step it tries centred pairs again, then the full lower search if needed.
        An unseeded run uses the full search at each attempted height."""
        across = self.ball.copy()
        if self.seeded:
            found = self.sides(rotation, "S1 search", self.search_heading(), search=True)
            if found is not None:
                return found
            if self.step_down(across):
                return self.sides(rotation, "S1 search", self.search_heading(), search=True) or self.search(
                    rotation, self.search_heading())
            return None
        found = self.search(rotation, self.search_heading())
        if found is None and self.step_down(across):
            found = self.search(rotation, self.search_heading())
        return found

    def s1(self) -> bool:
        """The station found from a prior good to 12 mm across and 11 mm in height: search, top, sides."""
        if self.ball is None:
            return False
        rotation = halo.tool_pose(np.zeros(3), self.heading)[:3, :3]
        heading = self.heading_vector()
        prior_top = float(self.ball[2]) + halo.BALL_RADIUS_M
        found = self.find_stylus(rotation)
        if found is None:
            self.say("S1: the search found no stylus within 12 mm of the prior")
            return False
        _, rd, rp = found
        self.say(f"S1: stylus centred at ({self.ball[0]:.4f}, {self.ball[1]:.4f}) m, half-spans "
                 f"{rd * 1000:.2f}/{rp * 1000:.2f} mm (the tool on the stylus {self.search_below * 1000:.1f} mm up; "
                 f"its side radius at the ball {self.side_radius * 1000:.2f})")
        met = float(self.ball[2]) - self.search_below
        self.ball[2] = self.top(rotation, heading, met, prior_top + TOP_OVER_M, "S1")
        height, stands = finds_the_height(self.halo) and self.edges[3], self.fix.ball
        self.stands_here(self.ball, height)
        try:
            if not self.attitude(0.0, "S1"):
                return False
            if not self.edges[3]:
                # No edge pass met the stylus, so the bisection settled on the search's height: the top, when the prior
                # stood a search depth high (2026-10-07, the 3RL at heading 0: the side pairs centred the stylus 0.9 mm
                # from where the passes stopped); a search depth under it when the passes went by the ball, along a
                # search centre off the stylus. Where the side pairs centre it tells the two apart.
                self.bound_top(self.ball)
            stands = self.ball
            return True
        finally:
            # one false trip in the search puts it 5 mm off: again where the fine pairs met it, or as seen where they did not
            self.stands_here(stands, height)

    def placed(self, rotation: np.ndarray) -> np.ndarray | None:
        """The ball as this yaw's tcp must see it, from the fit of two or more yaws: the fitted ball less the fitted
        tip's offset from the installed one, turned with the tool mount. None before then."""
        if self.fitted is None or self.mount_in_tcp is None or self.tip0 is None or len({c.group for c in self.contacts}) < 2:
            return None
        mount = rotation @ self.mount_in_tcp
        return self.fitted.ball - mount @ (self.fitted.tip - self.tip0)

    def attitude(self, yaw_deg: float, group: str) -> bool:
        """One upright yaw: the ball placed by the fit so far (else searched, as when the placed ball meets
        nothing), then opposed pairs on the tool's wall at its side height, along fixed base directions so each
        pair's give is alike between yaws. False when the pairs do not both trip."""
        if self.ball is None:
            return False
        rotation = halo.tool_pose(np.zeros(3), self.heading + math.radians(yaw_deg))[:3, :3]
        heading = self.heading_vector()
        placed = None if group == "S1" else self.placed(rotation)
        if placed is not None:
            self.ball = placed
        elif group != "S1":
            self.search(rotation, heading, f"{group} search")
        found = self.sides(rotation, group, heading)
        if found is None and placed is not None:
            # one search through the placed ball, not its lines across: on 2026-10-17 the 3RL's +30 and +45 placed
            # balls met nothing, and their lines out to 12 mm met nothing either (36 touches, 18 min)
            self.say(f"{group}: the placed ball met nothing; searching its line")
            self.search(rotation, heading, f"{group} search", lines=False)
            found = self.sides(rotation, group, heading)
        if found is None:
            return False
        ball, rd, rp = found
        self.say(f"{group}: ball through this tip at ({ball[0]:.4f}, {ball[1]:.4f}, {ball[2]:.4f}), "
                 f"side radius {rd * 1000:.2f}/{rp * 1000:.2f} mm")
        if group == "S1":
            self.s1_side_radius = (rd + rp) / 2.0
        return True


def _frame_at(kin, arm: str):
    return lambda q: kin.frame(q, f"{arm}/tool_mount")


def _report(run_dir: Path, fitted: solve.Fit, held: dict, moved: dict, tip0, n_touches: int) -> str:
    tip, sig = fitted.tip, fitted.sigma.get("tip_m", [math.nan] * 3)
    delta = (tip - tip0) * 1000
    worst = max(moved.values(), default=math.nan) * 1000
    lines = [f"# Probe tip calibration ({run_dir.name})", "",
             f"- contacts: {len(fitted.residuals_m)} side contacts of {n_touches} touches; rms "
             + ", ".join(f"{k} {v * 1000:.3f} mm" for k, v in fitted.rms_m.items()),
             f"- tip across the axis in the tool mount: ({tip[0] * 1000:.3f}, {tip[1] * 1000:.3f}) mm "
             f"+- ({sig[0] * 1000:.2f}, {sig[1] * 1000:.2f}); installed ({tip0[0] * 1000:.3f}, {tip0[1] * 1000:.3f}): "
             f"moved ({delta[0]:+.2f}, {delta[1]:+.2f}) mm. Along the axis it stays {tip0[2] * 1000:.3f} mm",
             f"- ball in the base: {np.round(fitted.ball * 1000, 2).tolist()} mm; side radius "
             f"{fitted.side_radius * 1000:.3f} mm",
             "- each yaw left out: its contacts miss by (rms, mm) " + ", ".join(
                 f"{g} {v * 1000:.3f}" for g, v in held.items()),
             f"- each yaw left out moves the tip by up to {worst:.2f} mm: " + ", ".join(
                 f"{g} {v * 1000:.2f}" for g, v in moved.items()),
             "", f"Adopt with `tatbot ros calib apply --run {run_dir.name}`."]
    return "\n".join(lines) + "\n"


def _adopt_touch(cal, touch, live: Path):
    """The touch dips aim by: the camera's ball height of the touch it replaces carried when it speaks for this one
    (station.carry_height; the 2026-10-15 re-touch dropped it and a dip went 5.3 mm deep), the replaced file kept
    beside it."""
    previous = square.load_touch(cal, live) if live.is_file() else None
    touch, note = station.carry_height(touch, previous)
    if note:
        cal.say(f"S1: {note}")
    if previous is not None:
        live.with_name(f"{live.name}.replaced-{cal.run.dir.name}").write_text(live.read_text())
    square.write_touch(cal, touch, cal.run.dir / "station-touch.json")
    cal.say(f"S1: dips aim by this touch from now on ({square.write_touch(cal, touch, live)})")
    return touch


def post_parts(kin, posts, foot_z: float) -> list:
    """The overhead camera's posts as station parts in `kin`'s frame: they stand on the floor, whatever the palette
    does (station.posts_leaning)."""
    parts = [("overhead_post", np.array([*post.xy, post.top_m]), post.radius_m, True) for post in posts]
    turn = square.base_from(kin)
    return station.posts_leaning(parts, foot_z, None if turn is None else np.linalg.inv(turn))


def holder_parts(repo: Path, kin, fix) -> list:
    """The rinse holder's parts (tatbot_motion.rinse.parts) in `kin`'s frame: its cup stands level by the palette."""
    turn = square.base_from(kin)
    held = fix if turn is None else fix.turned(turn)
    parts = rinse.parts(repo, held.rinse)
    return station.posts_leaning(parts, float(held.base_from_palette[2, 3]) - 0.05,
                                 None if turn is None else np.linalg.inv(turn))


def station_scene(repo: Path, arm: str, fix, posts, guard, base, kin=None) -> tuple:
    """(station, caps) as reach.choose_heading takes them, from the station's parts where the fix places them: the
    nearest approach (m) to them along rows of joints of the arm's bodies but its tool and needle, as
    the session judges a dip's (those ride the tool's axis, as near the probe at one heading as at another: the
    needle 23 mm from its collar at S1, 2026-11-21; Calibration.check_touch keeps them clear); the
    palette's caps and the rinse cup, which a dip or a rinse goes into only at the touch's heading. (None, [])
    without the collision scene or the arm's registration. `base`: the frame `fix` and `kin` are in, in the world."""
    if guard is None or base is None:
        return None, []
    urdf, palette = station.palette_files(repo)
    inkcaps = station.inkcap_rims(urdf, palette, base_from_palette=fix.base_from_palette)
    table_z = float(fix.base_from_palette[2, 3])
    parts = station_world_parts(station.parts(fix.base_from_palette, inkcaps, urdf) + holder_parts(repo, kin, fix)
                                + post_parts(kin, posts, table_z), base, table_z)
    caps = [cap_motion.read_cap(repo, slot, fix.base_from_palette) for slot, *_ in inkcaps]
    if fix.rinse is not None:
        caps.append(cap_motion.read_cap(repo, rinse.SLOT, rinse.carried(fix, fix.base_from_palette)))
    return (lambda rows: guard.scene.parts_clearance(arm, rows, parts, skip=("tool", "tattoo_needle"),
                                                     max_step_rad=float(guard.step_rad)).distance_m), caps


def base_heading(repo: Path, args, kin, motion: dict, fix, posts, guard, base) -> tuple[float, list, list[str]]:
    """(the touch's base heading in degrees, the attitudes out of reach there, the S0 lines saying why): the stated
    one, else reach.choose_heading's. A station-only run takes no S4 yaw, so none weighs on its heading."""
    gap, caps = station_scene(repo, args.arm, fix, posts, guard, base, kin)
    station_only = getattr(args, "station_only", False)
    said = [f"the arm's bodies (its tool and needle aside) keep {PALETTE_BODY_MARGIN_M * 1000:.0f} mm from the station's parts"
            if gap is not None
            else "the arm's bodies are unchecked against the station (no collision scene or registration)"]
    if args.heading_deg is not None:
        heading, unreached = float(args.heading_deg), []
        said.append(f"the base heading {heading:g} deg, as stated")
    else:
        chosen = reach.choose_heading(kin, args.arm, motion, fix.ball, [] if station_only else args.attitudes,
                                      float(motion["clik"]["joint_limit_margin_rad"]), posts, gap, caps)
        heading, unreached = chosen.deg, chosen.unreached
        clear = (f"keeps {chosen.clearance_m * 1000:.0f} mm from the overhead post and the station's parts (its "
                 "tool and needle aside)" if math.isfinite(chosen.clearance_m) else "has no post or station placed")
        said.append(f"the base heading {heading:g} deg: over the ball and on its way there the arm {clear}, with "
                    f"{chosen.margin_rad:.2f} rad of joint margin")
        if not station_only:
            said.append("out of the arm's reach there (yaw/tilt about it): "
                        + (", ".join(f"{yaw:+.0f}/{tilt:+.0f}" for yaw, tilt in unreached) or "none"))
    if caps:
        fouled = sorted({cap.slot for cap in caps} - set(reach.dips_cleared(kin, fix.ball, heading, caps, gap)))
        said.append(f"a dip at this heading clears the station over {len(caps) - len(fouled)} of {len(caps)} caps"
                    + (f"; not over {', '.join(fouled)}" if fouled else ""))
    return heading, unreached, said


def _check_convex_options(args, repo, halo_tip):
    tilts = getattr(args, "convex_tilts", False)
    verify = getattr(args, "verify_convex", False)
    if not (tilts or verify):
        return
    if not isinstance(halo_tip, convex_lens.ConvexLens) or getattr(args, "station_only", False):
        raise ToolRefusedError("verification and --convex-tilts require a fitted convex lens without --station-only")
    if verify:
        import tool_spec

        section = tool_spec.read_workspace(repo)[args.arm]
        if tilts or section.get("mechanical_contact_status") != "fit_passed":
            raise ToolRefusedError("verification needs an installed lens fit and cannot measure a new length")
        args.station_only = True


def run(args, *, check_tool_only: bool = False) -> int:
    from tatbot_description import repo_root, robot_description
    from tatbot_motion import Kinematics, load_motion

    repo = repo_root(None)
    try:
        tool, halo_tip = fitted_tool(repo, args.arm, args.tool)
        _check_convex_options(args, repo, halo_tip)
    except ToolRefusedError as error:
        print(json.dumps({"ok": False, "message": str(error)}))
        return 3
    if check_tool_only:
        if getattr(args, "rig_only", False):
            from tatbot_calib.tool import rig_profile

            try:
                print(json.dumps({"ok": True, **rig_profile(repo, args.arm, tool)}))
            except (ToolRefusedError, ValueError, KeyError, OSError) as error:
                print(json.dumps({"ok": False, "message": str(error)}))
                return 3
        return 0
    args.tool = tool.tool_id   # the candidate names the tool it measured
    args.touch_path = getattr(args, "touch_path", None) or str(station.touch_path(args.arm))
    sys.path.insert(0, str(repo / "scripts" / "lib"))
    import tatbot_runlog

    try:
        fix = opening_fix(args, hover=finds_the_height(halo_tip))
    except station.StaleStationError as error:
        return refuse(error)
    posts = overhead_posts(repo, fix)
    kin, fix = square.to_palette(Kinematics(robot_description(None, arms=(args.arm,)), args.arm), fix)
    zero = np.zeros(kin.n)
    mount_from_tcp = np.linalg.inv(kin.frame(zero, f"{args.arm}/tool_mount")) @ kin.fk(zero)
    tip0 = mount_from_tcp[:3, 3]
    run_log = tatbot_runlog.init(WORKFLOW, meta={"arm": args.arm, "tool": tool.tool_id, "station": args.station},
                                 attach_logging=False, argv=["tatbot_calib", "calib", "run"])
    cal, code = None, 1
    try:
        motion = load_motion()
        guard, guard_text = _guard(repo, motion, args.arm)
        base = world_from_here(repo, args.arm, kin)
        heading, unreached, said = base_heading(repo, args, kin, motion, fix, posts, guard, base)
        args.attitudes = [a for a in args.attitudes if tuple(a) not in unreached]
        cal = Calibration(Rig(args.arm), run_log, repo, args.arm, halo_tip, heading, kin)
        cal.rig.moved = moved.Since(fix)
        cal.tip0, cal.mount_in_tcp = tip0, mount_from_tcp[:3, :3].T
        cal.posts, cal.bodies, cal.motion, cal.guard = posts, reach.wrist_bodies(kin, args.arm), motion, guard
        cal.world_from_here = base
        say_lean(cal)
        cal.say(f"S0: {guard_text}")
        for line in said:
            cal.say(f"S0: {line}")
        probe = motion["probe"]
        cal.lateral_cap_m, cal.clearance_m = float(probe["lateral_cap_m"]), float(probe["clearance_m"])
        cal.search_speed_m_s = float(probe.get("search_m_s", 0.0))
        code = _stages(cal, fix, args)
    finally:
        close_run(cal, run_log, code)
    print(json.dumps({"ok": code == 0, "run_dir": str(run_log.dir)}))
    return code


def finds_the_height(halo_tip) -> bool:
    """Whether this tool's own touches find the ball's height, so that two readings of it are enough to start from: a
    lens comes down onto the ball, and a marker's edge passes trip over its top (Calibration.top). A needle's never
    trip, and a ring's hole could take in a ball that stands lower than thought."""
    if isinstance(halo_tip, (convex_lens.ConvexLens, flat_lens.FlatLens)):
        return True
    return halo_tip.edges_trip and not halo_tip.hole_takes_ball


def opening_fix(args, *, hover: bool = False) -> station.StationFix:
    """Read the runner's opening station fix and check it against the start of this run. `hover`: this run touches
    nothing, or feels its way down, so it may start from the higher of two heights."""
    from tatbot_bridge.station import installed_identity
    from tatbot_description import repo_root

    fix = station.StationFix.from_dict(json.loads(Path(args.station).expanduser().read_text()))
    station.require_fresh(fix, args.run_started, max_age_s=args.max_age_s)
    if station.palette_identity(fix) != installed_identity(repo_root(None)):
        raise station.StaleStationError("station record lacks the installed palette ID or tag seat. Measure it again.")
    if (why := moved.camera_moved(fix.detail.get("registration_sha256"))) is not None:
        raise station.StaleStationError(why)
    if station.unsettled(fix) and not hover:
        raise station.StaleStationError("the palette's height is unsettled: only a run that touches nothing, a lens or a "
                                        "marker may use it")
    return fix


def refuse(error) -> int:
    """A run that will not start says why on its closing line, where `setup` and the kiosk read it."""
    print(json.dumps({"ok": False, "message": str(error)}), flush=True)
    return 3


def open_run_log(logger, args, tool, name: str, method: str):
    """Start the camera calibration or sweep record with the runner's checkout-local logger."""
    return logger.init(WORKFLOW, meta={"arm": args.arm, "tool": tool.tool_id, "method": method, "station": args.station},
                       attach_logging=False, argv=["tatbot_calib", name])


def close_rig(cal: Calibration) -> None:
    if cal.rig is None:
        return
    cal.rig.moved = None   # the way home needs neither the palette nor the camera where they were
    try:
        if not cal.stuck and not _latched(cal):
            if getattr(cal, "views_only", False):
                land_view(cal)
            elif getattr(cal, "preview_only", False):
                # The CLI woke the arm at rest. Land without an unnecessary probe lift.
                cal.rig.land(clear=home(cal))
            else:
                retreat(cal.rig, cal.kin, cal)
    finally:
        cal.rig.close()


def close_run(cal: Calibration | None, run_log, code: int, camera=None) -> None:
    """Close the camera, retreat when permitted, close the rig and finalize the supplied log."""
    try:
        try:
            if camera is not None:
                camera.close()
        finally:
            if cal is not None:
                close_rig(cal)
    except BaseException:
        code = 1
        raise
    finally:
        if run_log is not None:
            run_log.finalize(code, status="ok" if code == 0 else "fail")


def overhead_posts(repo, fix):
    from tatbot_calib.cli import _stack

    camera = fix.detail.get("overhead_camera_m")
    return reach.overhead_posts(camera, repo, _stack(repo)) if camera is not None else []


def _guard(repo: Path, motion: dict, arm: str, *, inflate: bool = False):
    """The collision guard of the arm this run calibrates, built as the stack builds it for the arm it drives (its
    stack.yaml's registration), so that the goals this run plans are the ones the executor sends: (the guard or None,
    a line saying which). The guard is built for the calibrated arm, never assuming stack.yaml's default `arms`, and
    as on hardware real: a calibration measures the rig's arm, whose stack keeps it out of the rig's keep-outs
    (collision.keepouts_spec) while the installed stack.yaml says mock. Its `keepouts`, when set, still decides.
    `inflate` grows each keep-out by its safety margin: this run's ways then pass the executor's guard with room."""
    try:
        from tatbot_motion.collision import Guard

        from tatbot_calib.cli import _stack
    except ImportError as error:
        return None, f"arm clearance not checked here ({error})"
    return Guard.from_stack(repo, {**_stack(repo), "arms": [arm], "hardware": "real"}, motion, inflate=inflate)


STANDS_SLACK_M = 0.0005   # a back-out goes no deeper than where the tool stands, this much for the arm's own jitter


def world_from_base(repo: Path, arm: str) -> np.ndarray | None:
    """The arm's base in the overhead camera's world, from the stack's adopted registration; None without one."""
    from tatbot_description import registration, registration_path

    from tatbot_calib.cli import _stack

    path = registration_path(_stack(repo), arm)
    if path is None or not path.is_file():
        return None
    return np.asarray(registration(path), float)


def world_from_here(repo: Path, arm: str, kin) -> np.ndarray | None:
    """The frame `kin` works in, in the overhead camera's world (world_from_base)."""
    base = world_from_base(repo, arm)
    return None if base is None else square.world_from(kin, base)


def say_lean(cal: Calibration) -> None:
    """Record the frame this run's poses are in, and how far the palette leans from the arm's vertical."""
    turn = square.base_from(cal.kin)
    if turn is None:
        return
    (cal.run.dir / "frame.json").write_text(json.dumps({
        "frame": "square to the palette: every pose, direction and contact this run logs is in it",
        "base_from_here": turn.tolist()}, indent=1) + "\n")
    cal.say(f"S0: the palette leans {math.degrees(station.lean_rad(turn[:3, 2])):.1f} deg from the arm's vertical; the run "
            "works square to it")


def retreat(rig: Rig, kin, cal: Calibration | None = None) -> str:
    """Straight up RETREAT_LIFT_M under the probe guard (a landing's joint path then starts clear of the probe), then
    the verified landing, without the stack's lift off a skin when `cal` checked its way home clear (home)."""
    pose = kin.fk(rig.joints())
    if pose[2, 2] < -0.9:   # the tool points down, as at the station: lift it first
        pose[2, 3] += RETREAT_LIFT_M
        try:
            rig.goal(pose, move=True)
        except RuntimeError as error:   # 2026-10-16: the lift met joint 3's guarded limit and the arm was left holding;
            # 2026-10-22 from roof-tag views a 15 mm lift met it as a 60 mm one did: the pose, not the height
            print(f"the lift before landing was refused ({error})", flush=True)
    return rig.land(clear=cal is not None and home(cal))


def land_view(cal: Calibration) -> str:
    """Check the measured return before landing. Never fall back to an unchecked line."""
    clear_way(cal, landing_line(cal.rig.joints(), reach.rest(cal.kin)))
    return cal.rig.land(clear=True)


def home(cal: Calibration) -> bool:
    """Whether the landing's own way home is clear, parting first when it must: the driver's landing moves every joint
    along the straight line to the arm model's rest pose, and each step of that line must pass this calibration's
    checks (clear_way). From where the arm stands, else from a parting PART_UP_M straight up by one joint move (Touch
    MODE_VIEW, its way checked the same), the lowest height that clears. The stack's own landing knows no station: from
    a swap's last hold (joint 7 at its guarded limit, so no lift planned) the landing line took the tip to z -15 mm,
    about the skin's height, 165 mm from the palette's ball toward the page, and it ran so four times on 2026-11-20 with
    no one at the rig; parted 150 mm up, the same line stays 58 mm high or more. A pose goal cannot walk it home: IK
    from there lands 2.2 rad off the joint line however short the steps. Not clear, it says why and the stack lands as
    ever."""
    rest = reach.rest(cal.kin)
    try:
        clear_way(cal, landing_line(cal.rig.joints(), rest))
        return True
    except (ValueError, RuntimeError) as error:
        why = [f"from here, {error}"]
    for up in PART_UP_M:
        q = cal.rig.joints()
        target = cal.kin.fk(q)
        target[:3, 3] += up * square.upward(cal.kin)
        try:
            if cal.motion is None:
                raise RuntimeError("no motion.yaml loaded")
            move = reach.view_move(cal.kin, cal.motion, q, target)
            clear_way(cal, move.q)
            clear_way(cal, landing_line(move.q[-1], rest))
            cal.rig.goal(target, view=True)
            clear_way(cal, landing_line(cal.rig.joints(), rest))
        except (ValueError, RuntimeError) as error:
            why.append(f"parted {up * 1000:.0f} mm up, {error}")
            continue
        print(f"parted {up * 1000:.0f} mm straight up: the landing's way home from there is clear", flush=True)
        return True
    print(f"the way home is not clear ({'; '.join(why)}); the stack lands as it would", flush=True)
    return False


def landing_line(q, rest) -> np.ndarray:
    """The driver's landing way from joints q: the straight joint line to `rest`, in steps under HOME_STEP_RAD."""
    count = int(np.ceil(float(np.max(np.abs(rest - q))) / HOME_STEP_RAD)) + 1
    return np.linspace(q, rest, max(count, 2))


def clear_way(cal: Calibration, rows) -> None:
    """RuntimeError when a way of joint rows fails this calibration's checks: rows_check (the floor, the overhead
    camera's post, the palette's parts, the arm against itself) and the tool's envelope off the station's parts."""
    cal.rows_check("home", rows)
    tcps = np.array([cal.kin.fk(row) for row in rows])
    if (zone := halo.meets(tcps[:, :3, 3], tcps[:-1, :3, 2], cal.zones(), cal.halo, cal.wall_floor())) is not None:
        raise RuntimeError(f"the tool would meet the {zone} on the way")


def _preflight(cal: Calibration) -> None:
    cal.rig.spin(1.0)
    s = cal.rig.safety
    if s is None:
        raise RuntimeError(f"no safety state for the {cal.arm} arm: is the stack up with it?")
    if not s.estop_ok or s.latched or s.probe_triggered:
        raise RuntimeError(f"S0: estop_ok {s.estop_ok}, latched {s.latched}, probe_triggered {s.probe_triggered}")


def _latched(cal: Calibration) -> bool:
    cal.rig.spin(0.3)
    s = cal.rig.safety
    return s is None or s.latched or not s.estop_ok


def touched_fix(cal: Calibration, fix: station.StationFix, tool_id: str, *,
                camera_height: bool = False, tcp_m=None) -> station.StationFix:
    """The fix carried onto the arm's station touch while the touch speaks for now (station.touched_palette: the
    tool, joint model, registration and palette unchanged), so S1's prior, the sweep's park and its camera's
    prediction, and the way checks stand where this arm's tip meets the ball. Through the registration the overhead's
    ball stands 3-10 mm off it: on 2026-10-07 the 3RL's sweep parks stood ~10 mm aside the ball (the detector took
    the stylus for the tip), and S1's lines from the fix met nothing out to 9 mm. The fix as it is when no touch
    speaks; a new touch still records the overhead fix it started from.

    `camera_height`: the caller measures the ball's height with a camera (the sweep, `calib height`, or the wrist
    gauge via `gaugecal --ball-height`), so a touch whose height no camera measured still places the ball across,
    at the overhead fix's height as S1 takes it.
    Its touches settle the top a fixed depth under the overhead's, which only a dip must refuse: refused, the xArm's
    sightings stood 3.6 mm off the touched ball along the camera's line of sight, the tube blurred (2026-11-09)."""

    urdf = station.fitted_palette_urdf(cal.repo)
    try:
        touch = square.load_touch(cal)
        across = camera_height and not station.height_measured(touch)
        base_from_palette = station.touched_palette(touch, fix, tool_id=tool_id,
                                                    tcp_m=cal.tip0 if tcp_m is None else tcp_m,
                                                    joint_offsets=station.joint_offsets(cal.repo, cal.arm),
                                                    palette_urdf=urdf,
                                                    same_body=station.same_machine(cal.repo, touch.tool_id, tool_id),
                                                    check_height=not across)
    except station.StaleStationError as error:
        cal.say(f"S0: the station prior is the overhead fix: {error}")
        return fix
    ball = base_from_palette[:3, :3] @ station.ball_in_palette(urdf) + base_from_palette[:3, 3]
    if across:
        base_from_palette = base_from_palette.copy()
        base_from_palette[2, 3] += float(fix.ball[2] - ball[2])
        ball[2] = float(fix.ball[2])
    cal.say(f"S0: the station prior is the touch {touch.run}: the ball "
            f"{np.round((ball - np.asarray(fix.ball, float)) * 1000, 1).tolist()} mm from the overhead fix"
            + (", at its height: no camera has measured the touch's" if across else ""))
    return fix.posed(base_from_palette, ball)


def _camera_height(cal: Calibration) -> bool:
    """Whether the arm's station touch carries a height an arm's camera measured (calib height: the palette camera,
    or the wrist gauge while it cannot read)."""
    try:
        return station.height_measured(square.load_touch(cal))
    except station.StaleStationError:
        return False


def _last_touch(cal: Calibration, tool_id: str, fix: station.StationFix):
    """(the last touch, the tcp moved since) when it held this tool (or a cartridge of its machine) at this heading."""
    try:
        touch = square.load_touch(cal)
    except (station.StaleStationError, ValueError, KeyError):
        return None
    rotation = halo.tool_pose(np.zeros(3), cal.heading)[:3, :3]
    turned = geometry.turn_deg(rotation, touch.rotation)
    same = touch.tool_id == tool_id or station.same_machine(cal.repo, touch.tool_id, tool_id)
    if (touch.arm != cal.arm or not same or turned > SEED_TURN_DEG
            or station.palette_identity(touch.fix) != station.palette_identity(fix)):
        return None
    # through the tcp in use: the same joints put a tcp moved since by d a rotation of d further on
    # (station.touched_palette); the 1011RL's adopted tip moved it 10 mm (2026-10-12)
    tip0 = getattr(cal, "tip0", None)
    return touch, np.asarray(touch.tcp_m if tip0 is None else tip0, float) - np.asarray(touch.tcp_m, float)


def search_seed(cal: Calibration, fix: station.StationFix, tool_id: str) -> np.ndarray | None:
    """Where S1's search starts when no touch speaks for now: the fix's ball moved by where the arm's last touch
    found the ball from its own fix, when that touch held this tool (or a cartridge of its machine) at this heading.
    The overhead puts the ball off the arm's touches by an error of the arm and its tool, not of the layout,
    so seeding from the arm's last touch avoids sweeping empty lines first. The search verifies the
    seed, and _run_s1 falls back to the fix when it finds nothing there. None when no such touch exists, or it was
    touched under another registration (across_seed)."""
    if (last := _last_touch(cal, tool_id, fix)) is None:
        return None
    touch, moved = last
    offset = np.asarray(touch.ball, float) + np.asarray(touch.rotation, float) @ moved - np.asarray(touch.fix.ball, float)
    halo_tip = getattr(cal, "halo", None)
    if halo_tip is None or halo_tip.edges_trip:
        offset[2] = 0.0   # across only: a tool whose edge passes measure the top takes the fix's height
    else:
        # A needle cartridge's touch records the ball a fixed depth under the height its passes met the stylus at
        # (Calibration.top), so its own ball would walk lower each run (2026-10-12: 80.6 -> 75.8 mm). Seeded so its
        # passes run again where they met the stylus, it holds. The overhead reads the ball 6-8 mm high: every
        # search from the fix's height went over the ball before stepping down (2026-10-17, 8-14 passes a touch).
        # (Calibration.top without edge passes: the top half its resolution over the passes, the centre a radius under)
        offset[2] += halo.BALL_RADIUS_M - TOP_RESOLUTION_M / 2.0 + cal.search_below
    # The offset is the touch's from its own fix, through that fix's registration: across another one it carries the
    # old one's error (2026-10-22: the wrist's registration took out the cube's ~9 mm, and the cube's offset sent
    # the search 13.5 mm over the ball)
    registered = touch.fix.detail.get("registration_sha256") == fix.detail.get("registration_sha256")
    if not registered or not (np.linalg.norm(offset) <= SEED_MAX_M):
        return None
    cal.say(f"S1: the search starts {np.round(offset * 1000, 1).tolist()} mm from the fix, where the touch "
            f"{touch.run} met the ball from its own")
    return np.asarray(fix.ball, float) + offset


# Every setup re-registers, and the touched ball stood within 0.1 mm across two setups whose fixes moved 2.6 mm
# (2026-10-23, 10-25): each search through the fix met nothing for ~1.8 min before a line 3.1 mm over met the stylus.
# Not a seed (Calibration.seeded, its height in doubt): the search runs from here as from the fix, its lines reaching it.
def across_seed(cal: Calibration, fix: station.StationFix, tool_id: str) -> np.ndarray | None:
    """Where S1's search starts across another registration: the ball the arm last touched, by FK (no registration in
    it), across only at the fix's height, when the fix stands within SEED_ACROSS_M of it."""
    if (last := _last_touch(cal, tool_id, fix)) is None:
        return None
    touch, moved = last
    across = np.asarray(touch.ball, float) + np.asarray(touch.rotation, float) @ moved - np.asarray(fix.ball, float)
    if not (np.hypot(*across[:2]) <= SEED_ACROSS_M):
        return None
    cal.say(f"S1: the search starts {np.round(across[:2] * 1000, 1).tolist()} mm across from the fix, where the touch "
            f"{touch.run} met the ball under another registration")
    return np.r_[np.asarray(fix.ball, float)[:2] + across[:2], fix.ball[2]]


def other_tool_seed(cal: Calibration, fix: station.StationFix, tool_id: str) -> np.ndarray | None:
    """Where S1's search starts after a tool change, and the sweep's sightings: the fix's ball moved by where the arm's
    last touch found the ball from its own fix, height too, when that touch held another machine and an arm's camera measured its height. The
    ball stands where that tool's measured tip met it, whatever is fitted now, and the overhead's error at the
    station is the registration's: on 2026-11-27 it put the ball 7.8 mm across and 6.2 mm over the 3RL's touch, and a
    wand's search from the fix would have passed its ring over the ball, then level with its top a step lower. Not a
    touch that carries: the search verifies the seed, and this tool's own tip is nominal until its pairs fit it. None
    without such a touch, under another registration, or past SEED_MAX_M."""
    try:
        touch = square.load_touch(cal)
    except (station.StaleStationError, ValueError, KeyError):
        return None
    same = touch.tool_id == tool_id or station.same_machine(cal.repo, touch.tool_id, tool_id)
    registered = touch.fix.detail.get("registration_sha256") == fix.detail.get("registration_sha256")
    if station.palette_identity(touch.fix) != station.palette_identity(fix):
        return None
    if touch.arm != cal.arm or same or not registered or not station.height_measured(touch):
        return None
    offset = np.asarray(touch.ball, float) - np.asarray(touch.fix.ball, float)
    if not (np.linalg.norm(offset) <= SEED_MAX_M):
        return None
    cal.say(f"the ball's prior stands {np.round(offset * 1000, 1).tolist()} mm from the fix, where {touch.tool_id} "
            f"met the ball in the touch {touch.run} ({touch.height_source})")
    return np.asarray(fix.ball, float) + offset


def wrist_camera(repo: Path, arm: str, role: str = "") -> tuple[str, str, Path]:
    """(serial, colour optical frame, gauge file) of the wrist D405 vision.toml mounts on `arm` as `role`, or of the
    session camera (stack.yaml page.locate.camera) when `role` is empty: its gauge file is
    wrist-gauge-<arm>-<role>.json (tatbot_calib.gauge.calibration_path)."""
    import wrist_cameras

    from tatbot_calib import gauge
    from tatbot_calib.inspect import session_role

    chosen = role or session_role()
    mounted = {camera["role"]: camera for camera in wrist_cameras.mounted_for_arm(repo, arm)}
    if chosen not in mounted:
        raise ValueError(f"vision.toml mounts no wrist camera {chosen or '(none named)'!r} on the {arm} arm: "
                         f"{', '.join(sorted(mounted)) or 'none'}")
    frame = wrist_cameras.optical_frames(repo, arm=arm, stream="color")[chosen]
    return mounted[chosen]["serial"], frame, gauge.calibration_path(arm, chosen)


def partner_camera(repo: Path, arm: str, role: str) -> str | None:
    """The colour optical frame of the arm's wrist camera that is not `role`; None where it has only that one."""
    import wrist_cameras

    others = [camera["role"] for camera in wrist_cameras.mounted_for_arm(repo, arm) if camera["role"] != role]
    return wrist_cameras.optical_frames(repo, arm=arm, stream="color")[others[0]] if others else None


def install_gauge(path: Path, record: dict, *, replace: bool = True) -> None:
    """Back up the installed gauge before writing its replacement. Wristcam can also write the first gauge."""
    if replace:
        path.rename(path.with_name(path.name + time.strftime(".replaced-%Y%m%dT%H%M%SZ", time.gmtime())))
    path.write_text(json.dumps(record, indent=1) + "\n")


def _prior_floor(ball_z: float) -> float:
    """The search floor from an unmeasured ball height: FLOOR_UNDER_TOP_M under its top, FIX_HEIGHT_M over for error."""
    return ball_z + halo.BALL_RADIUS_M - FLOOR_UNDER_TOP_M + FIX_HEIGHT_M


def place_station(cal: Calibration, fix: station.StationFix) -> None:
    """The station's parts, the floor and the ball's prior from the run's fix (the joint-7 sweep's too)."""
    urdf, palette = station.palette_files(cal.repo)
    cal.station_pose, cal.ball_in_palette = fix.base_from_palette, station.ball_in_palette(urdf)
    cal.inkcaps = station.inkcap_rims(urdf, palette, base_from_palette=fix.base_from_palette)
    cal.holder = holder_parts(cal.repo, cal.kin, fix)
    cal.say(f"S0: station fix {fix.measured_utc}, ball prior {np.round(fix.ball, 4).tolist()} m")
    lens = hasattr(cal.halo, "lens_chord_x_m")   # its search goes down to the lower reading (convex_plan.search)
    cal.floor_z = _prior_floor(station.ball_heights(fix, both=lens)[0])
    cal.say(f"S0: the floor is z {cal.floor_z * 1000:.1f} mm, {FLOOR_UNDER_TOP_M * 1000:.0f} mm under the fix's top "
            f"and {FIX_HEIGHT_M * 1000:.0f} mm over for its height")
    cal.ball = np.asarray(fix.ball, float).copy()


def _s1_prior(cal: Calibration, fix: station.StationFix, tool_id: str) -> station.StationFix:
    """S1's starting station fix: the arm's touch when valid, keeping the overhead fix's height for a tool whose
    edge passes do not trip unless an arm camera measured the touch's height."""
    prior = touched_fix(cal, fix, tool_id)
    if prior is fix or cal.halo.edges_trip:
        return prior
    if not _camera_height(cal):
        # No edge pass trips, so S1 settles the top at its search height, a fixed depth under the prior's: from a
        # touch's ball that walks 4.8 mm lower each run (2026-10-12: 80.6 -> 75.8 mm, and every further yaw then
        # stood under the floor). The overhead's height does not walk (80.1-80.6 mm over four registrations). A height
        # the palette camera measured does not walk either, and it is the arm's own: on the xArm rig the overhead's
        # stood 8.9 mm under it, and S1's passes from it met the stylus under the ball (2026-11-09).
        prior = dataclasses.replace(prior, ball=np.array([*prior.ball[:2], fix.ball[2]], float))
        cal.say("S1: the prior's height is the overhead fix's: this tool's edge passes cannot measure the top")
    else:
        cal.say("S1: the prior's height is the touch's, which an arm's camera measured (calib height)")
    return prior


def _starting_fix(cal: Calibration, fix: station.StationFix) -> station.StationFix:
    """Where S1 starts when the overhead ranges the palette two ways, 9-11 mm apart: halfway between them, or higher
    where halfway would take the search over FLOOR_UNDER_TOP_M under a ball at the higher reading. A ball anywhere
    between them is then met at the first height or at step_down's, and the edge passes measure its top. On the one
    palette touched so (2026-12-28) the ball stood 0.6 mm from halfway. Any other fix as it is."""
    if not station.unsettled(fix):
        return fix
    lowest, highest = station.ball_heights(fix)
    deepest = FLOOR_UNDER_TOP_M - halo.BALL_RADIUS_M - cal.search_below
    z = max((lowest + highest) / 2.0, highest - deepest)
    cal.say(f"S1: the overhead puts the ball at {lowest * 1000:.1f} or {highest * 1000:.1f} mm; the search starts from "
            f"{z * 1000:.1f} mm and the edge passes measure it")
    return station.starting_at(fix, z)


def _run_s1(cal: Calibration, fix: station.StationFix, tool_id: str) -> bool:
    """Place the station from S1's prior, seed the search when no touch carries, approach, and run S1 (falling back
    to the overhead fix if a seeded search misses)."""
    fix = _starting_fix(cal, fix)
    prior = _s1_prior(cal, fix, tool_id)
    place_station(cal, prior)
    seed = search_seed(cal, fix, tool_id) if prior is fix else None
    if prior is fix and seed is None:
        seed = other_tool_seed(cal, fix, tool_id)
    across = across_seed(cal, fix, tool_id) if prior is fix and seed is None else None
    floor = cal.floor_z
    if seed is not None:
        cal.ball, cal.seeded = seed.copy(), True
        # the search floor from the seed's height (_prior_floor) when that is lower than the fix's (a needle's height seed)
        cal.floor_z = min(floor, _prior_floor(float(seed[2])))
    elif across is not None:
        cal.ball = across.copy()
    cal.approach(cal.ball)
    found = cal.s1()
    if not found and (seed is not None or across is not None) and not cal.stuck and not _latched(cal):
        cal.say("S1: nothing at the seed; searching from the fix")
        cal.ball, cal.seeded, cal.floor_z = np.asarray(fix.ball, float).copy(), False, floor
        found = cal.s1()
    return found


def _write_candidate(cal: Calibration, fitted: solve.Fit, args) -> None:
    """Validate the final tip fit by leaving each yaw out, and write candidate.json and report.md."""
    frame = _frame_at(cal.kin, cal.arm)
    fit_args = _fit_args(cal)
    held = solve.leave_one_group_out(cal.contacts, frame, **fit_args)
    groups = sorted({c.group for c in cal.contacts})
    moved = ({group: float(np.linalg.norm(solve.fit([c for c in cal.contacts if c.group != group], frame,
                                                    **fit_args).tip - fitted.tip))
              for group in groups} if len(groups) > 2 else {})
    (cal.run.dir / "candidate.json").write_text(json.dumps({
        "schema": "tatbot.probe-tip-candidate/2", "arm": cal.arm, "tool": args.tool, "fit": fitted.as_dict(),
        "tip0_m": np.asarray(cal.tip0).tolist(), "held_out_rms_m": held, "tip_moved_m": moved,
        "contacts": len(cal.contacts), "station": args.station, "run_id": cal.run.dir.name,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1) + "\n")
    with (cal.run.dir / "touches.jsonl").open() as touches:
        n_touches = sum(1 for _ in touches)
    report = _report(cal.run.dir, fitted, held, moved, cal.tip0, n_touches)
    (cal.run.dir / "report.md").write_text(report)
    print(report, flush=True)


def _convex_inclinations(cal: Calibration, args) -> int:
    """Candidate only. Neither a failed nor a successful fit changes the installed station touch."""
    result = convex_tilt.acquire(cal, _frame_at(cal.kin, cal.arm))
    fit = result.fit
    candidate = {
        "schema": "tatbot.probe-tip-candidate/2", "arm": cal.arm, "tool": args.tool, **result.as_dict(),
        "method": "convex lens arcs at multiple inclinations", "tip0_m": cal.tip0.tolist(),
        "contacts": len(fit.residuals_m), "station": args.station, "run_id": cal.run.dir.name,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    report = [
        f"# Convex lens calibration ({cal.run.dir.name})", "",
        f"- Contact apex in mount (mm) {np.round(fit.tip * 1000, 3).tolist()}",
        "- The fit assumes a mount-aligned lens. A lean can move the contact apex sideways relative to the "
        "beam centre even when every arc agrees. Beam alignment remains unmeasured.",
        f"- Installed apex (mm) {np.round(cal.tip0 * 1000, 3).tolist()}",
        f"- Ball in base (mm) {np.round(fit.ball * 1000, 3).tolist()}",
        f"- Scan radius {fit.lens_radius_x_m * 1000:.2f} mm",
        f"- Length uncertainty from contact noise (1 sigma) {fit.sigma['tip_m'][2] * 1000:.3f} mm",
        f"- Worst omitted group tip change {max(result.moved.values()) * 1000:.3f} mm",
        f"- Tip change removing the mean miss per pose {result.arc_shift_m * 1000:.3f} mm",
        *[f"- {g} held out RMS {v * 1000:.3f} mm" for g, v in result.held.items()],
        "", "Candidate only. After explicit adoption, measure the station again with the new TCP."]
    (cal.run.dir / "report.md").write_text("\n".join(report) + "\n")
    (cal.run.dir / "candidate.json").write_text(json.dumps(candidate, indent=1, allow_nan=False) + "\n")
    print("\n".join(report), flush=True)
    return 0


def _stages_convex_lens(cal: Calibration, fix: station.StationFix, args) -> int:
    """Vertical station-ball arc and elevation touches for a curved convex ultrasound lens."""
    cal.preview_only = True
    _preflight(cal)
    cal.fix = fix
    place_station(cal, fix)
    if cal.guard is None or cal.world_from_here is None or not np.allclose(cal.mount_in_tcp, np.eye(3)):
        cal.say("convex touches require the registered collision scene and a TCP aligned with the tool mount")
        return 1
    cal.tool_id = args.tool
    cal.installed = convex_reference.installed(cal)
    cal.optical_ball = convex_reference.read_pair(cal)
    try:
        convex_reference.require_still(cal.optical_ball)
        if getattr(args, "verify_convex", False):
            convex_tilt.verify(cal)
            return 0
        if getattr(args, "convex_tilts", False):
            return _convex_inclinations(cal, args)
        located, fitted = convex_tilt.upright(cal, _frame_at(cal.kin, cal.arm), station_only=args.station_only)
    except (ValueError, RuntimeError) as error:
        cal.say(f"convex measurement refused: {error}")
        return 1
    # The station is always located through the installed tip, even when
    # later headings also produced an independently reviewable XY candidate.
    cal.ball = located.ball.copy()
    heading = cal.heading
    touch = station.StationTouch(cal.arm, args.tool, cal.ball.copy(), halo.tool_pose(np.zeros(3), heading)[:3, :3],
                                 np.asarray(cal.tip0, float), station.joint_offsets(cal.repo, cal.arm), fix,
                                 cal.run.dir.name, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if getattr(args, "touch_path", None):
        _adopt_touch(cal, touch, Path(args.touch_path).expanduser())
    else:
        square.write_touch(cal, touch, cal.run.dir / "station-touch.json")
    if fitted is None:
        return 0
    (cal.run.dir / "candidate.json").write_text(json.dumps({
        "schema": "tatbot.probe-tip-candidate/2", "arm": cal.arm, "tool": args.tool, "fit": fitted.as_dict(),
        "method": "upright convex lens arcs", "tip0_m": np.asarray(cal.tip0).tolist(),
        "contacts": len(fitted.residuals_m), "station": args.station, "run_id": cal.run.dir.name,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1, allow_nan=False) + "\n")
    report = (f"# Upright convex lens calibration ({cal.run.dir.name})\n\n"
              f"- Contact apex in mount (mm) {np.round(fitted.tip * 1000, 3).tolist()}\n"
              f"- Arc RMS {fitted.rms_m['apex'] * 1000:.3f} mm\n"
              "- Length held at the installed value. Only the lateral offset was measured.\n")
    (cal.run.dir / "report.md").write_text(report)
    print(report, flush=True)
    return 0


def _length_error(fit: dict) -> str:
    return f", its length within {fit['length_sigma_m'] * 1000:.1f} mm (one standard error, the ball's height)"


def _stages_flat_lens(cal: Calibration, fix: station.StationFix, args) -> int:
    """Four upright touches on a linear head's soft face (flat_lens): its lean, and its length against the ball the
    wrist cameras saw. The station touch is not written: the length and the ball's height come as one sum."""
    cal.preview_only = True
    _preflight(cal)
    cal.fix = fix
    place_station(cal, fix)
    if cal.guard is None or cal.world_from_here is None or not np.allclose(cal.mount_in_tcp, np.eye(3)):
        cal.say("flat lens touches require the registered collision scene and a TCP aligned with the tool mount")
        return 1
    cal.tool_id = args.tool
    cal.optical_ball = convex_reference.read_pair(cal, wand_only=True)
    cal.say(f"flat lens: {convex_reference.describe(cal.optical_ball)}"
            + ("; the lean alone" if "unavailable" in cal.optical_ball else ""))
    try:
        fit = flat_lens.acquire(cal)
        measured = "length_m" in fit
        tip = [*map(float, cal.tip0[:2]), fit.pop("length_m") if measured else float(cal.tip0[2])]
        fit.update(tip_m=tip, length_measured=measured, rms_m={"face": max(fit["repeat_m"], abs(fit["flat_miss_m"]))})
        flat_calibration.check_evidence(fit, fit["contacts"])
    except (ValueError, RuntimeError) as error:
        cal.say(f"flat lens measurement refused: {error}")
        return 1
    report = (f"# Flat lens calibration ({cal.run.dir.name})\n\n"
              f"- Face in mount (mm) {np.round(np.multiply(tip, 1000), 2).tolist()}"
              f"{_length_error(fit) if measured else ', its length the installed one'}\n"
              f"- Installed (mm) {np.round(cal.tip0 * 1000, 2).tolist()}\n"
              f"- Lean along the array {math.degrees(fit['lean_x_rad']):+.2f} deg\n"
              f"- The middle repeats to {fit['repeat_m'] * 1000:.2f} mm, the ends' mean stands "
              f"{fit['flat_miss_m'] * 1000:+.2f} mm from it\n"
              "- Across its axis the tip is the installed one: a flat face shows no middle.\n")
    (cal.run.dir / "report.md").write_text(report)
    (cal.run.dir / "candidate.json").write_text(json.dumps({
        "schema": "tatbot.probe-tip-candidate/2", "arm": cal.arm, "tool": args.tool, "fit": fit,
        "method": "upright touches on a flat lens", "tip0_m": np.asarray(cal.tip0).tolist(),
        "contacts": fit["contacts"], "tip_moved_m": {"length": fit["length_sigma_m"]} if measured else {},
        "station": args.station, "run_id": cal.run.dir.name,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1, allow_nan=False) + "\n")
    print(report, flush=True)
    return 0


def _stages(cal: Calibration, fix: station.StationFix, args) -> int:
    if isinstance(cal.halo, flat_lens.FlatLens):
        return _stages_flat_lens(cal, fix, args)
    if isinstance(cal.halo, convex_lens.ConvexLens):
        return _stages_convex_lens(cal, fix, args)
    _preflight(cal)
    cal.fix = fix
    if not _run_s1(cal, fix, args.tool):
        cal.say("S1: the side touches did not find the ball; stopping")
        return 1
    cal.say(f"S1: the ball stands {np.round((cal.ball - np.asarray(fix.ball, float)) * 1000, 1).tolist()} mm from the fix")
    measured = cal.ball.copy()          # the ball through the installed tcp: the frame the executor commands
    touch = station.StationTouch(cal.arm, args.tool, measured, halo.tool_pose(np.zeros(3), cal.heading)[:3, :3],
                                 np.asarray(cal.tip0, float), station.joint_offsets(cal.repo, cal.arm), fix,
                                 cal.run.dir.name, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if getattr(args, "touch_path", None):
        _adopt_touch(cal, touch, Path(args.touch_path).expanduser())
    else:
        square.write_touch(cal, touch, cal.run.dir / "station-touch.json")
    if getattr(args, "station_only", False):
        return 0
    _fit(cal)
    s4(cal, args.attitudes, measured)
    _write_candidate(cal, _fit(cal), args)
    return 0


def s4(cal: Calibration, attitudes, measured: np.ndarray) -> int:
    """S4: the candidate yaws until ATTITUDES_WANTED have measured the ball; one the executor will not plan, or whose
    pairs do not both trip, is skipped and its contacts dropped. The yaws kept are the list's first that measure, as
    in its own order, but those still wanted are swept from the end of their span nearer the tool's yaw: from S1's
    0, -60 -30 +60 turns the wrist 180 deg where the list's -60 +60 -30 turned it 270, and +60's ball is still placed
    by the 0..-60 fan (2026-10-22: joints 3 and 4 rang 14-15 mrad on its 20-27 s swings). Returns how many measured."""
    done, at, tried = 0, 0.0, set()
    while wanted := sorted([i for i in range(len(attitudes)) if i not in tried][:ATTITUDES_WANTED - done],
                           key=lambda i: attitudes[i][0]):
        i = min((wanted[0], wanted[-1]), key=lambda i: (abs(attitudes[i][0] - at), i))
        tried.add(i)
        yaw, tilt = attitudes[i]
        at = yaw
        group = f"S4 {yaw:+.0f}/{tilt:+.0f}"
        cal.ball = measured.copy()   # attitude() places it by the fit once two yaws are in
        kept = len(cal.contacts)
        try:
            found = cal.attitude(yaw, group)
        except RuntimeError as error:
            # a moved camera or palette spoils every yaw left: skipped one by one, a marker passed on S1 alone (2026-12-29)
            if cal.stuck or _latched(cal) or isinstance(error, moved.MovedError):
                raise
            found = False
            cal.say(f"{group}: skipped ({error})")
        if not found:
            del cal.contacts[kept:]
            cal.say(f"{group}: skipped; its contacts are not fitted")
            continue
        _fit(cal)
        done += 1
    return done


def _fit_args(cal: Calibration) -> dict:
    """The tip across the axis, the ball and a side radius per yaw and pair axis; the tip's length and the axis held
    (the module's note), no joint offsets."""
    return {"tip0": cal.tip0, "axis0": [0.0, 0.0, 1.0], "ball0": cal.ball, "side0": cal.side_radius,
            "sigma_tip": np.array([0.010, 0.010, 1e-7]), "sigma_axis": 1e-7, "per_axis": True}


def _fit(cal: Calibration) -> solve.Fit:
    """The fit so far. Its side radius plans the next touches only once two yaws are in: one cannot separate the
    tip from the ball after S1 alone, which otherwise inflates the fitted side radius; S1's half-span stands."""
    fitted = cal.fitted = solve.fit(cal.contacts, _frame_at(cal.kin, cal.arm), **_fit_args(cal))
    if len({contact.group for contact in cal.contacts}) >= 2:
        cal.side_radius = fitted.side_radius
    elif cal.s1_side_radius:
        cal.side_radius = cal.s1_side_radius
    cal.say(f"fit: {len(cal.contacts)} contacts, rms " + ", ".join(f"{k} {v * 1000:.3f} mm" for k, v in
                                                                   fitted.rms_m.items())
            + f"; tip across ({fitted.tip[0] * 1000:.2f}, {fitted.tip[1] * 1000:.2f}) mm")
    return fitted


def _attitudes(text: str) -> list[tuple[float, float]]:
    """"yaw/tilt,yaw/tilt" in degrees about the base heading; "none" is S1 alone. A tilt is kept for reach.choose_heading
    and S4's group label, though attitude() and the fit measure upright yaws."""
    if text.strip().lower() == "none":
        return []
    out = []
    for item in filter(None, (part.strip() for part in text.split(","))):
        yaw, _, tilt = item.partition("/")
        out.append((float(yaw), float(tilt or 0.0)))
    return out


def _tool_arguments(parser: argparse.ArgumentParser) -> None:
    parser.set_defaults(arm="xarm")
    parser.add_argument("--tool", help="must match the arm's fitted cartridge (tatbot ros cartridge fit)")


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """Arguments for a calibration that starts from this run's station fix."""
    _tool_arguments(parser)
    parser.add_argument("--station", required=True, help="this run's station.json (tatbot ros station)")
    parser.add_argument("--run-started", type=float, required=True, help="epoch seconds this run began")
    parser.add_argument("--max-age-s", type=float, default=station.MAX_AGE_S)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tatbot_calib calib")
    sub = parser.add_subparsers(dest="verb", required=True)
    check = sub.add_parser("check-tool", help="check the fitted tool's station probe contact model")
    _tool_arguments(check)
    check.add_argument("--verify-convex", action="store_true")
    check.add_argument("--convex-tilts", action="store_true")
    check.add_argument("--rig-only", action="store_true", help="check the installed palette and list wrist cameras")
    p = sub.add_parser("run", help="the fitted tool's tip across its axis, from side touches on the station probe")
    add_run_arguments(p)
    p.add_argument("--heading-deg", type=float, default=None,
                   help="base tool heading in degrees (default ranks eligible headings by caps cleared, attitudes reached, clearance, then joint margin)")
    p.add_argument("--touch-path", default=None,
                   help="where S1's station touch is adopted for dips (default ~/tatbot-ros/calib/station-touch-<arm>.json)")
    p.add_argument("--station-only", action="store_true",
                   help="S1 alone: touch the ball for the station touch dips aim by, and fit no tip")
    p.add_argument("--verify-convex", action="store_true")
    p.add_argument("--convex-tilts", action="store_true", help="fit convex apex and ball from inclined arcs")
    p.add_argument("--attitudes", type=_attitudes, default=_attitudes(DEFAULT_ATTITUDES),
                   help="further upright yaws as yaw/0 degrees about the base heading, comma separated; those the "
                        "arm cannot reach, or reach only with its wrist at the camera's post, are left out")
    args = parser.parse_args(argv)
    return run(args, check_tool_only=args.verb == "check-tool")


if __name__ == "__main__":
    sys.exit(main())
