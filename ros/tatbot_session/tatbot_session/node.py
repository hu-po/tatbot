"""`ros2 run tatbot_session session`: the orchestrator node `tatbot_session`.

Serves /tatbot/draw, /tatbot/touch, /tatbot/land and /tatbot/decide; publishes /tatbot/events,
/tatbot/safety (one SafetyState per arm, 20 Hz and on change) and /tatbot/goals (every
FollowJointTrajectory goal it sends, for the run bag). One ArmExecutor per arm in stack.yaml `arms`.

Parameter `stack`: the effective stack.yaml that stack.launch.py writes into the ros-stack run (launch
arguments applied; '' = the installed default). The repo is $TATBOT_REPO (config/, urdf/, scripts/).
At startup it publishes its runtime identity to the stack's `runtime_record`, which the launch sets;
a stack without one, such as the installed default, publishes none.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import traceback
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool
from tatbot_description import names, registration_path, repo_root
from tatbot_interfaces.action import Draw, Land, Touch
from tatbot_interfaces.msg import Event, Page, SafetyState
from tatbot_interfaces.srv import Decide
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory

from tatbot_session import body, config, drawrun, geometry, light, machine, timing
from tatbot_session.arm import ArmIO, RosClock
from tatbot_session.constellation import CoarsePosePrior, OverheadObservation
from tatbot_session.executor import ArmExecutor, Cancelled, Landed
from tatbot_session.ledger import GoalLog, Ledger, counts, uncertain
from tatbot_session.ports import WALL

GOALS_TOPIC = "/tatbot/goals"
MACHINE_PULSE_SERVICE = "/tatbot/machine_pulse"
MACHINE_PULSE_WATCHDOG_S = 2.0


def _page_stamp_ns(msg: Page) -> int:
    stamp = msg.pose.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def _head_sigmas(cov) -> tuple[float, float]:
    if len(cov) == 36 and math.isfinite(cov[0]) and cov[0] >= 0.0:
        pos_vars = [float(cov[i]) for i in (0, 7, 14) if math.isfinite(cov[i]) and cov[i] > 0.0]
        rot_vars = [float(cov[i]) for i in (21, 28, 35) if math.isfinite(cov[i]) and cov[i] > 0.0]
        pos = math.sqrt(max(pos_vars)) if pos_vars else 0.0012
        rot = math.sqrt(max(rot_vars)) if rot_vars else 0.009
        return pos, rot
    return 0.0012, 0.009


_CONSTELLATION_TAG_RE = re.compile(r"0|[1-9][0-9]*")


def _parse_corner_array(val) -> np.ndarray | None:
    try:
        arr = np.asarray(val, dtype=float)
    except (ValueError, TypeError):
        return None
    return arr if arr.shape == (4, 3) and np.all(np.isfinite(arr)) else None


def _parse_constellation_corners(corners_raw, source: str) -> dict[int, np.ndarray] | None:
    if source == "lost":
        return {} if corners_raw is None or corners_raw == {} else None
    if not isinstance(corners_raw, dict) or not corners_raw:
        return None
    corners: dict[int, np.ndarray] = {}
    for key, val in corners_raw.items():
        if not (isinstance(key, str) and _CONSTELLATION_TAG_RE.fullmatch(key)):
            return None
        mid = int(key)
        if not 0 <= mid <= 586 or mid in corners or (arr := _parse_corner_array(val)) is None:
            return None
        corners[mid] = arr
    return corners


def _parse_constellation_sigma(payload: dict) -> float | None:
    raw = payload.get("sigma_m")
    if raw is None:
        return 0.0012
    if isinstance(raw, bool):
        return None
    try:
        sigma_m = float(raw)
    except (ValueError, TypeError):
        return None
    return sigma_m if math.isfinite(sigma_m) and sigma_m > 0.0 else None


def _parse_constellation_stamp(payload: dict) -> int | None:
    raw = payload.get("stamp_ns")
    if raw is None:
        raw = payload.get("capture_ns")
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw if raw >= 0 else None


def _parse_constellation_msg(raw_data: str) -> tuple[str, str, dict[int, np.ndarray], float, int, dict | None] | None:
    try:
        payload = json.loads(raw_data)
    except (ValueError, TypeError):
        return None
    if (not isinstance(payload, dict)
            or payload.get("schema", "tatbot.overhead-corners/1") != "tatbot.overhead-corners/1"
            or payload.get("source") not in ("measured", "lost")):
        return None
    source = payload["source"]
    sigma_m = _parse_constellation_sigma(payload)
    stamp_ns = _parse_constellation_stamp(payload)
    corners_raw = payload.get("corners") if "corners" in payload else payload.get("corners_world", {})
    corners = _parse_constellation_corners(corners_raw, source)
    if sigma_m is None or stamp_ns is None or corners is None:
        return None
    frame = str(payload.get("frame") or names.WORLD)
    body_block = payload.get("body") if isinstance(payload.get("body"), dict) else None
    return source, frame, corners, sigma_m, stamp_ns, body_block


class Bag:
    """`ros2 bag record` (MCAP) of the run's topics into <run_dir>/<name>, stopped with SIGINT."""

    def __init__(self, path: Path, topics: list[str]):
        self.log = open(path.parent / f"{path.name}.log", "w")  # noqa: SIM115 - lives as long as the recorder
        self.proc = subprocess.Popen(["ros2", "bag", "record", "-s", "mcap", "--include-hidden-topics",
                                      "-o", str(path), *topics], stdout=self.log, stderr=subprocess.STDOUT,
                                     start_new_session=True)

    def stop(self) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGINT)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()


def _note_body_turns(node, msg: Page) -> None:
    """The body turns a page message carries, for a wait's log (body.Watch). Log only: whatever is missing or goes
    wrong here, the page is handled as if this did not exist."""
    try:
        watch = getattr(node, "body", None)
        if watch is None:
            return
        at = msg.pose.pose.pose.position
        near = [at.x, at.y, at.z] if msg.pose.header.frame_id == names.WORLD else None
        watch.add(node.clock.now(), msg.support_json, near)
    except Exception as error:  # noqa: BLE001 - a log that fails is only a log that fails
        with contextlib.suppress(Exception):
            if not getattr(node, "body_warned", False):
                node.body_warned = True
                node.get_logger().warning(f"the body turns are not logged ({error})")


class SessionNode(Node):
    def __init__(self):
        super().__init__(names.SESSION_NODE)
        self.declare_parameter("stack", "")
        self.stack = config.load_stack(self.get_parameter("stack").value or None)
        # the session's clock: the wall clock on the rig and fake hardware; the simulator's (/clock) on hardware sim
        self.clock = (RosClock(self, (self.stack.get("sim") or {}).get("epoch_utc", 0.0))
                      if self.stack["hardware"] == "sim" else WALL)
        self.repo = repo_root(None)
        sys.path.insert(0, str(self.repo/'scripts/lib'))
        self.runlog = config.runlog(self.repo)
        from tatbot_session import runtime

        self.runtime_identity = runtime.session_identity(self.repo, self.stack.get('controller_process_file'),
                                                         self.stack.get('runtime_configuration_sha256'),
                                                         self.stack.get('runtime_workspace_sha256'))
        record = self.stack.get('runtime_record')
        if record:
            runtime.publish(record, self.runtime_identity)
        self.cb = ReentrantCallbackGroup()
        self.events = self.create_publisher(Event, names.EVENTS_TOPIC, 50)
        self.safety_pub = self.create_publisher(SafetyState, names.SAFETY_TOPIC, 20)
        self.goals_pub = self.create_publisher(JointTrajectory, GOALS_TOPIC, 10)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.pages: dict[str, Page] = {}
        self.page_in_view: dict[str, collections.deque] = {}  # pattern_id -> (self.clock time, the sheets a lost turn read)
        self.page_at = self.create_client(SetParameters, f"/{names.BRIDGE_NODE}/set_parameters", callback_group=self.cb)
        self.page_measured_at: dict[str, float] = {}  # pattern_id -> self.clock time of its last measured pose
        self.page_stamp_ns: dict[str, int] = {}  # last accepted raw exposure per pattern
        self.retired_page_stamp_ns = 0  # latest exposure from the configured page before a move
        self.body, self.body_warned = body.Watch(), False   # the overhead's arm and hand joints, for a wait's log alone
        self.page_history: dict[str, collections.deque] = {}  # pattern_id -> (self.clock time, Page, its page_marks) of the newest measured
        self._obs_lock = threading.Lock()
        self._head_pose: tuple[str, np.ndarray, float, float, int, float] | None = None
        self._head_stamp_ns: int = 0
        self._constellation_source: str = ""
        self._constellation_frame: str = names.WORLD
        self._constellation_corners: dict[int, np.ndarray] = {}
        self._constellation_sigma_m: float = 0.0012
        self._constellation_stamp_ns: int = 0
        self._constellation_measured_at: float = -math.inf
        self._constellation_history: collections.deque = collections.deque(maxlen=120)
        self._retired_constellation_stamp_ns: int = 0
        self.create_subscription(Page, names.PAGE_TOPIC, self._on_page, 10,
                                 callback_group=MutuallyExclusiveCallbackGroup())
        self.create_subscription(PoseWithCovarianceStamped, names.HEAD_TOPIC, self._on_head, 10,
                                 callback_group=MutuallyExclusiveCallbackGroup())
        self.create_subscription(String, names.CONSTELLATION_OVERHEAD_TOPIC, self._on_constellation_overhead, 10,
                                 callback_group=MutuallyExclusiveCallbackGroup())
        self.runs: dict[str, object] = {}  # arm -> the RunLog it writes events to

        from tatbot_motion import load_motion

        motion = load_motion()
        self.io: dict[str, ArmIO] = {}
        self.executors: dict[str, ArmExecutor] = {}
        for arm in self.stack["arms"]:
            io = ArmIO(self, arm, self.cb, on_safety_change=self._on_safety_change, clock=self.clock)
            io.goals = self.goals_pub
            self.io[arm] = io
            self.executors[arm] = drawrun.build_executor(
                self.stack, arm, io=io, node=self, clock=self.clock, sensing=None, repo=self.repo, motion=motion,
                machine=machine.from_stack(self.stack, clock=self.clock))
        # the wrist D405s on the demo viewer between readings; any reading's camera takes them back (wrist_claim)
        self.idle_feeds = [feed for ex in self.executors.values() if (feed := ex.idle_feed()) is not None]
        # the end-effector light (config/lights.json session): white through goals, colours while stopped or waiting
        try:
            self.light = light.from_stack(self.repo, self.stack, self.executors.values(), self._light_note)
        except (KeyError, ValueError) as exc:
            self.light = None
            self.get_logger().warning(f"no end-effector light: config/lights.json: {exc}")
        self.guard, text = drawrun.wire_guard(self.repo, self.stack, motion, self.io)
        self.get_logger().info(text)
        self.create_subscription(JointState, names.JOINT_STATES_TOPIC, self._on_joints, 20,
                                 callback_group=MutuallyExclusiveCallbackGroup())
        for arm, ex in self.executors.items():
            self.create_subscription(PoseWithCovarianceStamped, names.ee_topic(arm), ex.io.on_ee, 20)
            self.create_subscription(String, names.keys_topic(arm), lambda msg, ex=ex: ex.on_key(msg.data), 10,
                                     callback_group=self.cb)
        self.create_timer(0.05, self._publish_safety, callback_group=self.cb)
        ActionServer(self, Draw, names.DRAW_ACTION, self._draw, goal_callback=self._goal_ok,
                     cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=self.cb)
        ActionServer(self, Touch, names.TOUCH_ACTION, self._touch, goal_callback=self._goal_ok,
                     cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=self.cb)
        ActionServer(self, Land, names.LAND_ACTION, self._land, callback_group=self.cb)
        self._pulse_timer: threading.Timer | None = None
        self.create_service(Decide, names.DECIDE_SERVICE, self._decide, callback_group=self.cb)
        self.create_service(SetBool, MACHINE_PULSE_SERVICE, self._machine_pulse, callback_group=self.cb)
        self.get_logger().info(f"arms {self.stack['arms']} hardware {self.stack['hardware']} page "
                               f"{self.stack['page']['source']} ({self.stack['page'].get('geometry', 'stack.yaml')}) "
                               f"touch {self.stack['touch']['enabled']} "
                               f"estop {self.stack['estop']['source']} machine switch "
                               f"{(self.stack.get('machine') or {}).get('switch', 'none')} "
                               f"repo {self.repo} "
                               f"runtime record {record or 'none'}")

    def _machine_pulse(self, req: SetBool.Request, res: SetBool.Response) -> SetBool.Response:
        """Briefly pulse the drawing arm's machine relay when idle and safe (2 s auto-off watchdog), for
        calibration tools such as `calib sweep` that measure needle reach without contending for the Pi relay."""
        if self._pulse_timer is not None:
            self._pulse_timer.cancel()
            self._pulse_timer = None
        ex = next(iter(self.executors.values()), None)
        if ex is None or ex.machine is None:
            res.success, res.message = False, "no machine switch configured"
            return res
        if not req.data:
            ex.machine.set(False)
            res.success, res.message = True, "machine off"
            return res
        if ex.busy.locked():
            res.success, res.message = False, "arm busy"
            return res
        if (block := machine.blocked(ex.io)) is not None:
            res.success, res.message = False, block
            return res
        if not ex.machine.wait(True, 1.5):
            ex.machine.set(False)
            res.success, res.message = False, ex.machine.why_off()
            return res
        self._pulse_timer = threading.Timer(MACHINE_PULSE_WATCHDOG_S, ex.machine.set, args=(False,))
        self._pulse_timer.daemon = True
        self._pulse_timer.start()
        res.success, res.message = True, f"machine pulsing ({MACHINE_PULSE_WATCHDOG_S:g}s watchdog)"
        return res

    # --- inputs --------------------------------------------------------------------------------
    def _on_joints(self, msg: JointState) -> None:
        for io in self.io.values():
            io.on_joint_state(msg)

    def _on_page(self, msg: Page) -> None:
        _note_body_turns(self, msg)
        if msg.source == Page.SOURCE_LOST and (seen := geometry.sheets_in_view(msg.support_json)) is not None:
            self.page_in_view.setdefault(msg.pattern_id, collections.deque(maxlen=20)).append((self.clock.now(), seen))
        captured = None
        if msg.source == Page.SOURCE_MEASURED:
            # The bridge stamps measured poses at exposure. Compare the two ROS times before
            # putting the exposure on the executor's monotonic clock.
            now = self.clock.now()
            exposure_ns = _page_stamp_ns(msg)
            age_ns = self.get_clock().now().nanoseconds - exposure_ns
            if exposure_ns <= self.page_stamp_ns.get(msg.pattern_id, 0) or age_ns < 0:
                return
            captured = now - age_ns * 1e-9
            if captured <= self.page_measured_at.get(msg.pattern_id, -np.inf):
                return
        self.pages[msg.pattern_id] = msg
        if captured is not None:
            self.page_stamp_ns[msg.pattern_id] = exposure_ns
            self.page_measured_at[msg.pattern_id] = captured
            # two minutes at the overhead's 1 Hz: the sheet watch's medians and a move's hold (geometry.sheet_watch)
            self.page_history.setdefault(msg.pattern_id, collections.deque(maxlen=120)).append(
                (captured, msg, geometry.page_marks(msg.support_json)))

    def _accept_stamp(self, stamp_ns: int, last_stamp_ns: int, last_measured_at: float) -> float | None:
        now = self.clock.now()
        if stamp_ns <= 0:
            return None if last_stamp_ns > 0 else now
        age_ns = self.get_clock().now().nanoseconds - stamp_ns
        if stamp_ns <= last_stamp_ns or age_ns < 0:
            return None
        captured = now - age_ns * 1e-9
        return captured if captured > last_measured_at else None

    def _on_head(self, msg: PoseWithCovarianceStamped) -> None:
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        vals = (p.x, p.y, p.z, o.x, o.y, o.z, o.w)
        if not all(math.isfinite(v) for v in vals) or (o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w) <= 1e-12:
            return
        matrix = geometry.quat_matrix((p.x, p.y, p.z), (o.x, o.y, o.z, o.w))
        sigma_pos, sigma_rot = _head_sigmas(msg.pose.covariance)
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        frame = msg.header.frame_id or names.WORLD
        with self._obs_lock:
            last_at = -math.inf if self._head_pose is None else self._head_pose[5]
            captured = self._accept_stamp(stamp_ns, self._head_stamp_ns, last_at)
            if captured is None:
                return
            self._head_pose = (frame, matrix, sigma_pos, sigma_rot, stamp_ns, captured)
            if stamp_ns > 0:
                self._head_stamp_ns = stamp_ns

    def _world_from_frame(self, frame: str) -> np.ndarray | None:
        if frame == names.WORLD:
            return np.eye(4)
        tf_buf = getattr(self, "tf", None)
        if tf_buf is not None:
            try:
                tf = tf_buf.lookup_transform(names.WORLD, frame, rclpy.time.Time()).transform
                return geometry.quat_matrix((tf.translation.x, tf.translation.y, tf.translation.z),
                                            (tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w))
            except Exception:  # noqa: BLE001 - fall back to base_from_world if TF is unavailable
                pass
        arms = (getattr(self, "stack", None) or {}).get("arms") or names.ARMS
        for arm in arms:
            if frame == names.base_frame(arm) and (bfw := self.base_from_world(arm, names.WORLD)) is not None:
                return np.linalg.inv(bfw)
        return None

    def _note_constellation_body(self, body_block: dict | None, frame: str, corners: dict[int, np.ndarray]) -> None:
        if body_block is None or getattr(self, "body", None) is None:
            return
        try:
            near = None
            if corners and (wff := self._world_from_frame(frame)) is not None:
                centroid = np.mean(np.vstack(list(corners.values())), axis=0)
                near = (wff[:3, :3] @ centroid + wff[:3, 3]).tolist()
            self.body.add(self.clock.now(), json.dumps({"body": body_block}), near)
        except Exception as error:  # noqa: BLE001 - a log that fails is only a log that fails
            with contextlib.suppress(Exception):
                if not getattr(self, "body_warned", False):
                    self.body_warned = True
                    self.get_logger().warning(f"the body turns are not logged ({error})")

    def _on_constellation_overhead(self, msg: String) -> None:
        parsed = _parse_constellation_msg(msg.data)
        if parsed is None:
            return
        source, frame, corners, sigma_m, stamp_ns, body_block = parsed
        self._note_constellation_body(body_block, frame, corners)
        with self._obs_lock:
            min_at = -math.inf if source == "lost" else self._constellation_measured_at
            captured = self._accept_stamp(stamp_ns, self._constellation_stamp_ns, min_at)
            if captured is None:
                return
            if stamp_ns > 0:
                self._constellation_stamp_ns = stamp_ns
            if source == "lost":
                self._constellation_source = "lost"
                return
            self._constellation_source = "measured"
            self._constellation_frame = frame
            self._constellation_corners = corners
            self._constellation_sigma_m = sigma_m
            self._constellation_measured_at = captured
            self._constellation_history.append((captured, frame, corners, sigma_m, stamp_ns))

    def head_pose(self, arm: str, *, max_age_s: float | None = None) -> tuple[np.ndarray, dict] | None:
        """Latest overhead head pose in `arm` base frame as `(4x4, info)` or None if missing/stale."""
        with self._obs_lock:
            entry = self._head_pose
        if entry is None:
            return None
        frame, matrix, sigma_pos, sigma_rot, stamp_ns, captured_at = entry
        age_s = max(0.0, self.clock.now() - captured_at)
        if max_age_s is not None and age_s > max_age_s:
            return None
        tf = self.base_from_world(arm, frame)
        if tf is None:
            return None
        return tf @ matrix, {
            "sigma_pos_m": sigma_pos,
            "sigma_rot_rad": sigma_rot,
            "stamp_ns": stamp_ns,
            "age_s": age_s,
        }

    def head_prior(self, arm: str, reference_pose: np.ndarray, *, max_age_s: float = 2.0) -> CoarsePosePrior:
        """Relative SE(3) CoarsePosePrior `live_base_from_head @ inv(reference_pose)` for ConstellationTracker."""
        res = self.head_pose(arm, max_age_s=max_age_s)
        if res is None:
            return CoarsePosePrior(
                source="headd", rot=np.eye(3), trans=np.zeros(3),
                sigma_pos_m=0.0012, sigma_rot_rad=0.009, valid=False,
            )
        live_pose, info = res
        delta = live_pose @ np.linalg.inv(np.asarray(reference_pose, dtype=float))
        return CoarsePosePrior(
            source="headd", rot=delta[:3, :3], trans=delta[:3, 3],
            sigma_pos_m=info["sigma_pos_m"], sigma_rot_rad=info["sigma_rot_rad"], valid=True,
        )

    def constellation_overhead(self, arm: str, *, max_age_s: float | None = None) -> OverheadObservation | None:
        """Latest overhead constellation observation in `<arm>/base_link`, or None if unavailable/stale."""
        with self._obs_lock:
            source = self._constellation_source
            frame = self._constellation_frame
            corners = dict(self._constellation_corners)
            sigma_m = self._constellation_sigma_m
            measured_at = self._constellation_measured_at
        if source != "measured" or not corners:
            return None
        age_s = max(0.0, self.clock.now() - measured_at)
        if max_age_s is not None and age_s > max_age_s:
            return None
        tf = self.base_from_world(arm, frame)
        if tf is None:
            return None
        rot, trans = tf[:3, :3], tf[:3, 3]
        corners_base = {mid: pts @ rot.T + trans for mid, pts in corners.items()}
        return OverheadObservation(corners_base=corners_base, sigma_m=sigma_m, source="overhead",
                                   captured_at=measured_at)

    def wait_constellation_overhead(
        self,
        arm: str,
        timeout: float,
        *,
        max_age_s: float | None = None,
        since: float | None = None,
        should_stop=None,
    ) -> OverheadObservation | None:
        """Wait up to `timeout` s for a fresh overhead constellation observation."""
        deadline = self.clock.now() + timeout
        while True:
            with self._obs_lock:
                recent = since is None or self._constellation_measured_at > since
            obs = self.constellation_overhead(arm, max_age_s=max_age_s) if recent else None
            if obs is not None or self.clock.now() > deadline or (should_stop is not None and should_stop()):
                return obs
            self.clock.sleep(0.1)

    def constellation_cursor(self) -> float:
        """Session cutoff for a new constellation watch, including readings accepted before a rewind."""
        with self._obs_lock:
            return max(self.clock.now(), self._constellation_measured_at)

    def retire_constellation(self) -> None:
        """Save the latest raw stamp a pre-move constellation overhead exposure could carry on the observed clocks."""
        now = self.clock.now()
        stamp_ns = self.get_clock().now().nanoseconds
        with self._obs_lock:
            for at, _, _, _, s_ns in list(self._constellation_history):
                if s_ns > 0:
                    stamp_ns = max(stamp_ns, s_ns + math.ceil(max(0.0, now - at) * 1e9))
            self._retired_constellation_stamp_ns = max(
                getattr(self, "_retired_constellation_stamp_ns", 0), stamp_ns, self._constellation_stamp_ns
            )

    def first_constellation_after_retirement(self) -> float:
        """Session date of the first retained constellation overhead exposure past retirement."""
        with self._obs_lock:
            cutoff = getattr(self, "_retired_constellation_stamp_ns", 0)
            if not cutoff:
                return -math.inf
            rows = list(self._constellation_history)
        return next((t for t, _, corners, _, s_ns in rows if corners and s_ns > cutoff), math.inf)

    def constellation_last_seen_at(self, since: float = -math.inf, *, active_ids=None,
                                   min_markers: int = 1) -> float | None:
        """Session time of the latest overhead constellation reading after `since` meeting marker requirements."""
        ids = None if active_ids is None else {int(m) for m in active_ids}
        with self._obs_lock:
            times = [
                t for t, _, corners, _, _ in self._constellation_history
                if t > since and sum(1 for m in corners if ids is None or m in ids) >= min_markers
            ]
        return max(times) if times else None

    def measured_constellations(self, arm: str, since: float) -> list[tuple[float, OverheadObservation]]:
        """Oldest-first `(captured_t, OverheadObservation)` in `<arm>/base_link` captured after `since`."""
        with self._obs_lock:
            rows = [(t, frame, dict(corners), sigma_m)
                    for t, frame, corners, sigma_m, _ in self._constellation_history
                    if corners and t > since]
        out: list[tuple[float, OverheadObservation]] = []
        tf_cache: dict[str, np.ndarray | None] = {}
        for t, frame, corners, sigma_m in rows:
            if frame not in tf_cache:
                tf_cache[frame] = self.base_from_world(arm, frame)
            tf = tf_cache[frame]
            if tf is None:
                continue
            rot, trans = tf[:3, :3], tf[:3, 3]
            corners_base = {mid: pts @ rot.T + trans for mid, pts in corners.items()}
            out.append((t, OverheadObservation(corners_base=corners_base, sigma_m=sigma_m, source="overhead")))
        return out

    def camera_page(self, arm: str):
        """(base_from_page 4x4 as the camera sees it, info) or None. page.source fixed: stack.yaml's pose."""
        page = self.stack["page"]
        if page["source"] == "fixed":
            return drawrun.fixed_page(self.stack, arm)
        pattern_id = page.get("pattern_id")
        if not pattern_id:
            return None
        measured_at = self.page_measured_at.get(pattern_id)
        msg = self.pages.get(pattern_id)
        if msg is None:
            return None
        parent_from_page = self._base_from_page(msg, arm)
        if parent_from_page is None:
            return None
        return parent_from_page, {"source": {1: "measured", 2: "lost", 3: "fixed"}.get(msg.source, str(msg.source)),
                                  "pattern_id": msg.pattern_id, "print_id": msg.print_id,
                                  "identity_verified": msg.identity_verified,
                                  "other_copies_m": geometry.other_copies_m(msg.support_json),
                                  "stamp": msg.pose.header.stamp.sec + msg.pose.header.stamp.nanosec * 1e-9,
                                  "measured_age_s": geometry.measured_age(measured_at, self.clock.now())}

    def measured_pages(self, arm: str, since: float) -> list[np.ndarray]:
        """base_from_page of each of the camera's newest measured poses captured after `since` (self.clock),
        oldest first: a lost page's held pose is not a measurement."""
        rows = self.page_history.get(self.stack["page"].get("pattern_id"), ())
        poses = [self._base_from_page(msg, arm) for t, msg, _ in list(rows) if t > since]
        return [p for p in poses if p is not None]

    def lone_sheet(self, arm: str, since: float, count: int) -> np.ndarray | None:
        """The centre, in the arm's base (m), of the one sheet of the print the overhead read alone on each of the
        newest `count` turns after `since` (self.clock) on which the bridge had no page (geometry.lone_sheet, within
        page.copies same_m of one another); None otherwise."""
        page = self.stack["page"]
        turns = [seen for t, seen in list(self.page_in_view.get(page.get("pattern_id"), ())) if t > since]
        at, base_from_world = geometry.lone_sheet(turns, count, float(page["copies"]["same_m"])), self.base_from_world(arm)
        return None if at is None or base_from_world is None else base_from_world[:3, :3] @ at + base_from_world[:3, 3]

    def sheets_seen(self, arm: str, since: float) -> list[list[np.ndarray]]:
        """The sheets of the print the overhead read on each turn after `since` (self.clock) on which the bridge had no
        page and read any, their centres in the arm's base (m), oldest first; [] before the transform is known."""
        turns = [seen for t, seen in list(self.page_in_view.get(self.stack["page"].get("pattern_id"), ()))
                 if t > since and seen]
        base_from_world = self.base_from_world(arm)
        if base_from_world is None:
            return []
        return [[base_from_world[:3, :3] @ at + base_from_world[:3, 3] for at in turn] for turn in turns]

    def choose_sheet(self, arm: str, xy_m) -> None:
        """The sheet nearest xy_m in the arm's base is the page from the turn the bridge next reads it there (its
        page_at): asked, not waited for; the page topic says when."""
        text = f"{arm},{float(xy_m[0]) * 1e3:.1f},{float(xy_m[1]) * 1e3:.1f}"
        value = ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=text)
        self.page_at.call_async(SetParameters.Request(parameters=[Parameter(name="page_at", value=value)]))

    def marker_cursor(self) -> float:
        """Session cutoff for a new watch, including readings already accepted before a rewind."""
        return max(self.clock.now(), self.page_measured_at.get(self.stack["page"].get("pattern_id"), -np.inf))

    def retire_page(self) -> None:
        """Save the latest raw date a pre-change exposure could carry on the observed clocks."""
        pattern = self.stack["page"].get("pattern_id")
        now, stamp_ns = self.clock.now(), self.get_clock().now().nanoseconds
        # A frame in flight during a backward ROS step can carry a stamp past the new ROS time.
        # Project the retained clock pairs to this boundary on their original time bases.
        for at, msg, _ in list(self.page_history.get(pattern, ())):
            stamp_ns = max(stamp_ns, _page_stamp_ns(msg) + math.ceil(max(0., now - at) * 1e9))
        self.retired_page_stamp_ns = max(self.retired_page_stamp_ns, stamp_ns, self.page_stamp_ns.get(pattern, 0))

    def first_marker_after_retirement(self) -> float:
        """Session date of the first retained marker exposure past the page change."""
        if not self.retired_page_stamp_ns:
            return -np.inf
        rows = self.page_history.get(self.stack["page"].get("pattern_id"), ())
        cutoff = self.retired_page_stamp_ns
        return next((t for t, msg, marks in list(rows) if marks and _page_stamp_ns(msg) > cutoff), np.inf)

    def measured_marks(self, since: float) -> list[tuple[float, dict]]:
        """(when, self.clock; geometry.page_marks) of the camera's newest measured pages captured after `since`, oldest
        first; a page without marker readings gives none."""
        rows = self.page_history.get(self.stack["page"].get("pattern_id"), ())
        return [(t, marks) for t, _, marks in list(rows) if t > since and marks]

    def _base_from_page(self, msg: Page, arm: str) -> np.ndarray | None:
        """A Page's pose in the arm's base frame, or None before the transform is known."""
        pose = msg.pose.pose.pose
        parent_from_page = geometry.quat_matrix(
            (pose.position.x, pose.position.y, pose.position.z),
            (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w))
        base_from_parent = self.base_from_world(arm, msg.pose.header.frame_id or names.WORLD)
        return None if base_from_parent is None else base_from_parent @ parent_from_page

    def base_from_world(self, arm: str, frame: str = names.WORLD) -> np.ndarray | None:
        """The arm's base from `frame` (the overhead's colour optical frame, its marker readings' and poses'), or None
        before the transform is known."""
        if frame == names.base_frame(arm):
            return np.eye(4)
        try:
            tf = self.tf.lookup_transform(names.base_frame(arm), frame, rclpy.time.Time()).transform
        except Exception:  # noqa: BLE001 - no transform yet: no page yet
            return None
        return geometry.quat_matrix((tf.translation.x, tf.translation.y, tf.translation.z),
                                    (tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w))

    def wait_camera_page(self, arm: str, timeout: float, max_lost_s=None, should_stop=None, since=None):
        """The camera's page, waiting up to `timeout` for one; with `max_lost_s`, for one measured at most
        that long ago (a lost page stands for its last measured pose, which may be minutes old); with `since`
        (self.clock), require a new exposure during the wait. A deadline or cancellation without that
        exposure returns None. Without `since`, return the latest pose so the caller can diagnose its age."""
        pattern = self.stack["page"].get("pattern_id")
        if not pattern:
            return None
        deadline = self.clock.now() + timeout
        # After clearing the arm, require an exposure past both the ROS clock at the wait
        # and the last accepted or retired stamp. A rewind cannot requalify a cached or pre-move pose.
        if since is not None:
            after_ns = max(self.get_clock().now().nanoseconds, self.page_stamp_ns.get(pattern, 0),
                           self.retired_page_stamp_ns)
        while True:
            # The serialized callback writes the pose before the watermarks. Read both marks
            # first, so a callback during the transform cannot vouch for the previous pose.
            recent = since is None or (self.page_measured_at.get(pattern, since) > since
                                       and self.page_stamp_ns.get(pattern, 0) > after_ns)
            page = self.camera_page(arm)
            if not recent or (since is not None and page is not None and page[1]["source"] != "measured"):
                page = None
            if (page is not None and (max_lost_s is None or geometry.stale_page(page[1], max_lost_s) is None)
                    or self.clock.now() > deadline or (should_stop is not None and should_stop())):
                return page
            self.clock.sleep(0.1)

    # --- outputs -------------------------------------------------------------------------------
    def event(self, kind: str, *, arm: str = "", op_id: str = "", text: str = "") -> None:
        run = self.runs.get(arm) or next(iter(self.runs.values()), None)
        msg = Event(stamp=self.get_clock().now().to_msg(), arm=arm, kind=kind, op_id=op_id,
                    run_id=getattr(run, "run_id", ""), text=text)
        self.events.publish(msg)
        line = f"[{arm or '-'}] {kind} {op_id} {text}".replace("  ", " ")
        # one call site per severity: rclpy refuses a call site whose severity changes, and the error that
        # raised it then ended the action with an empty message (2026-09-28)
        if kind == Event.KIND_ERROR:
            self.get_logger().error(line)
        else:
            self.get_logger().info(line)
        if run is not None:
            run.event("ros_event", arm=arm, event=kind, op=op_id, text=text)
            drawrun.console(run.dir, line)

    def _light_note(self, text: str) -> None:
        """The end-effector light's reachability: the stack's log and any open run's, never an operator event."""
        self.get_logger().warning(text)
        for run in list(self.runs.values()):
            run.event("light", text=text)

    def _safety_msg(self, arm: str) -> SafetyState:
        io = self.io[arm]
        s = io.safety

        def num(name, default=0.0):
            value = s.get(name, default)
            return default if value is None or math.isnan(value) else value

        trip = io.trip_joints()
        switch = self.executors[arm].machine
        powered, reply_age = machine.reply(switch)
        return SafetyState(
            stamp=self.get_clock().now().to_msg(), arm=arm, estop_source=int(num("estop_source")),
            estop_ok=io.estop_ok, estop_age_s=float(num("estop_age_s", -1.0)),
            probe_triggered=io.flag("probe_triggered"), latched=io.latched, latch_reason=io.latch_reason,
            guard_tripped=io.flag("guard_tripped"), guard_mode=int(num("guard_mode")),
            trip_joints=[] if trip is None else trip.tolist(), landing=io.flag("landing"), landed=io.flag("landed"),
            machine_off=switch is None or switch.is_off(), machine_powered=powered, machine_reply_age_s=reply_age,
            controller_error=io.flag("controller_error"), rt_period_max_ms=float(num("rt_period_max_ms")))

    def _publish_safety(self) -> None:
        for arm, io in self.io.items():
            if io.safety:
                self.safety_pub.publish(self._safety_msg(arm))

    def _on_safety_change(self, arm: str, before: dict, after: dict) -> None:
        self.safety_pub.publish(self._safety_msg(arm))
        was_latched, latched = before.get("latched", 0.0) >= 0.5, after.get("latched", 0.0) >= 0.5
        was_ok, ok = before.get("estop_ok", 1.0) >= 0.5, after.get("estop_ok", 1.0) >= 0.5
        if latched and not was_latched:
            self.executors[arm].machine_off()   # the arm holds; a running machine would strike one spot
            self.event(Event.KIND_LATCHED, arm=arm, text=self.io[arm].latch_text())
        if latched and ok and not was_ok:
            land = (self.stack.get("session") or {}).get("estop_release", "decide") == "land"
            self.event(Event.KIND_RELEASED, arm=arm,
                       text="e-stop released: " + ("a run waiting on it lands" if land else "decide continue or land"))

    # --- runs ----------------------------------------------------------------------------------
    def _run_meta(self, arms, program: dict | None) -> dict:
        from tatbot_session import runtime

        meta = {"revision": config.revision(self.repo), "runtime": runtime.current(self.runtime_identity), "hardware": self.stack["hardware"],
                "estop_source": self.stack["estop"]["source"],
                "page_source": self.stack["page"]["source"], "touch": self.stack["touch"]["enabled"], "arms": {}}
        if program is not None:
            from tatbot_contracts.ros_program import program_sha256

            meta["program"] = {"sha256": program_sha256(program),
                               "design": program.get("design", {}), "resources": program.get("resources", [])}
        page_cfg = self.stack["page"]
        is_constellation = page_cfg["source"] == "constellation" or (
            isinstance(program, dict) and (program.get("page") or {}).get("kind") == "constellation"
        )
        for arm in arms:
            ws = config.workspace_arm(self.repo, arm)
            registration = str(registration_path(self.stack, arm) or "")
            meta["arms"][arm] = {
                "tool": ws.get("tool_id"), "tcp": {"frame": ws.get("tip_frame"),
                                                   "xyz": [ws.get(f"pen_tip_offset_{a}") for a in "xyz"]},
                "trim": page_cfg.get("trim", {}).get(arm, [0.0, 0.0]),
                "machine_switch": (self.stack.get("machine") or {}).get("switch", "none"),
                "pattern_id": (names.fixed_pattern_id(arm) if page_cfg["source"] == "fixed"
                               else (None if is_constellation else page_cfg.get("pattern_id"))),
                "registration": registration, "registration_sha256": config.file_sha256(registration)}
        return meta

    def _reload_trim(self) -> None:
        """Adopt page.trim from the stack.yaml the launch read (deployed since, perhaps) for this goal."""
        trim = config.page_trim(self.stack.get("config_path"))
        if trim is not None and trim != self.stack["page"].get("trim"):
            self.get_logger().info(f"page trim {self.stack['page'].get('trim')} -> {trim} (from {self.stack['config_path']})")
            self.stack["page"]["trim"] = trim

    def _open_run(self, workflow: str, arms, program: dict | None, run_id: str = ""):
        self._reload_trim()
        rl = self.runlog
        if run_id:
            run_dir = rl.log_root(rl.load_config()) / workflow / run_id
            if not run_dir.is_dir():
                raise FileNotFoundError(f"no run {run_id} under {run_dir.parent}")
            run = rl.RunLog(run_dir, workflow, run_id)
            run.update(status="running", resumed_at=self.clock.utc())
            run.event("run.resume", argv=[workflow, run_id])
        else:
            # stack.launch.py prunes these workflows: a person may be waiting on this start.
            run = rl.init(workflow, meta=self._run_meta(arms, program), attach_logging=False, prune_first=False,
                          argv=["tatbot_session", workflow, *arms])
        for arm in arms:
            self.runs[arm] = run
        return run

    def _start_bag(self, run, arms) -> Bag:
        topics = [*names.bag_topics(arms), GOALS_TOPIC]   # the stack-wide bag's topics and the session's goals
        k = 1
        while (run.dir / ("bag" if k == 1 else f"bag-{k}")).exists():
            k += 1
        before = self.count_subscribers(names.EVENTS_TOPIC)
        bag = Bag(run.dir / ("bag" if k == 1 else f"bag-{k}"), topics)
        deadline = self.clock.now() + 8.0
        while self.count_subscribers(names.EVENTS_TOPIC) <= before and self.clock.now() < deadline:
            self.clock.sleep(0.1)
        return bag

    def _close_run(self, run, arms, status: str, exit_code: int) -> None:
        run.update(outcome=status)
        run.finalize(exit_code, status=status)
        for arm in arms:
            self.runs.pop(arm, None)

    def _goal_arms(self, goal) -> list[str]:
        """The arms a Draw (`arms`, else every stack arm) or Touch (`arm`, else the first) goal runs on."""
        if hasattr(goal, "arms"):
            return list(goal.arms) or list(self.stack["arms"])
        return [goal.arm or self.stack["arms"][0]]

    def _goal_ok(self, goal) -> GoalResponse:
        """Accept a Draw or Touch goal only for known arms that are free and have not landed: a landed arm is
        refused here, so there is nothing to cancel. A rejection carries no text, so the reason goes out as an
        error event; the clients read it back from the arm's `landed` on /tatbot/safety."""
        for arm in self._goal_arms(goal):
            ex = self.executors.get(arm)
            if ex is None or ex.busy.locked():
                return GoalResponse.REJECT
            why = ex.refusal()
            if why:
                self.event(Event.KIND_ERROR, arm=arm, text=f"goal refused: {why}")
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _acquire(self, arms) -> list[ArmExecutor]:
        """Take every arm of an accepted goal. One that landed since the acceptance refuses it here, with the
        reason as the result's message."""
        taken = []
        try:
            for arm in arms:
                ex = self.executors.get(arm)
                if ex is None or not ex.begin_goal():
                    raise RuntimeError(f"arm {arm} is unknown or busy")
                taken.append(ex)
                why = ex.refusal()
                if why:
                    raise RuntimeError(why)
        except RuntimeError:
            for ex in taken:
                ex.end_goal()
            raise
        return taken

    # --- Draw ----------------------------------------------------------------------------------
    def _draw(self, goal_handle):
        req = goal_handle.request
        arms = self._goal_arms(req)
        result = Draw.Result()
        try:
            execs = self._acquire(arms)
        except RuntimeError as exc:
            goal_handle.abort()
            result.message = str(exc)
            return result
        outcomes: dict[str, str] = {}
        opened: dict = {}
        try:
            self._draw_run(goal_handle, execs, arms, result, outcomes, opened)
        except Exception as exc:  # noqa: BLE001 - reported in the result and the run
            outcomes.setdefault("_", f"error: {exc}")
            self.get_logger().error(traceback.format_exc())
        finally:
            goal = drawrun.release_arms(execs)   # this goal's counts, taken before a next goal can take the arms
        complete = bool(outcomes) and all(v == "complete" for v in outcomes.values())
        cancelled = goal_handle.is_cancel_requested
        result.message = "; ".join(f"{k}: {v}" for k, v in outcomes.items())
        self.event(Event.KIND_RUN_END, text=result.message)
        for ledger, lines in opened.get("terminal_aborts", ()):
            ledger.flush_aborts(lines)   # any pending landing ran and the next goal can take the arm
        if "run" in opened:
            pipeline = timing.finish_pipeline(opened.get('pipeline'), opened['run'].dir)
            opened['run'].update(pipeline_timing=pipeline)
            timing.finish(opened['run'], opened['timing'])
            opened['run'].update(draw_timing=timing.summarize(opened['run'].dir/'run.jsonl'))
            self.get_logger().info(drawrun.record_plan_slowdowns(opened["run"], goal))
            if posture_line := drawrun.record_ready_posture(opened["run"], goal):
                self.get_logger().info(posture_line)
            self._close_run(opened["run"], arms, "ok" if complete else ("interrupted" if cancelled else "fail"),
                            int(not complete))
        (goal_handle.succeed if complete else goal_handle.canceled if cancelled else goal_handle.abort)()
        return result

    def _log_stack_run(self, run) -> None:
        """The driver's flight log lives in the stack's run, and a resume may run under another stack: each attempt
        names the one it ran under."""
        stack_param = self.get_parameter("stack").value
        if stack_param:
            run.event("stack_run", stack_run=Path(stack_param).parent.name, stack_dir=str(Path(stack_param).parent))

    def _draw_run(self, goal_handle, execs, arms, result, outcomes, opened) -> None:
        """Open (or resume) the run, record the bag, draw on every arm in parallel, fill the result."""
        req = goal_handle.request
        from tatbot_contracts.canonical import parse_json
        from tatbot_contracts.ros_program import program_sha256

        if req.run_id:
            program = parse_json((self._run_dir("ros-draw", req.run_id) / "program.json").read_bytes())
        else:
            program = parse_json(req.program_json)

        if lost := drawrun.check_program(program, self.stack, arms):
            self.get_logger().warning(lost)
        if req.run_id and req.program_json and program_sha256(program) != program_sha256(parse_json(req.program_json)):
            raise ValueError(f'run {req.run_id} drew another program: resume it with the program it started with')
        run = opened["run"] = self._open_run("ros-draw", arms, program, req.run_id)
        opened['timing'] = timing.begin(run)
        opened['pipeline'] = (timing.start(run.dir, self.clock, attempt=opened['timing'][0],
                                           simulated=self.stack['hardware'] == 'sim', hardware=self.stack['hardware'])
                              if self.stack['session'].get('pipeline_timing', True) else None)
        self._log_stack_run(run)
        if not (run.dir / "program.json").exists():
            (run.dir / "program.json").write_text(json.dumps(program, indent=1) + "\n")
        # motion.yaml is read at every draw, so a deployed tuning change applies without a stack restart
        # (which costs the page tracker a minute or two); the run records the file it drew with.
        motion_path, motion_text = self._reload_motion(execs)
        (run.dir / "motion.yaml").write_text(motion_text)
        ledger = Ledger(run.dir / "ledger.jsonl", self.clock)
        log = GoalLog(run.dir / "goals.jsonl") if self.stack["session"].get("goal_log") else None
        for ex in execs:
            ex.io.goal_log = log
            ex.pipeline_trace = ex.io.pipeline_trace = opened['pipeline']
        bag = self._start_bag(run, arms)
        try:
            total = len(program["ops"])
            page_cfg = self.stack.get("page") or {}
            motion_cfg = execs[0].motion if execs else {}
            surface_mode = (page_cfg.get("surface") or {}).get("mode", "fitted")
            ends_mode = program.get("draw_ends") or (motion_cfg.get("draw") or {}).get("ends", "fly")
            pen_mode = (motion_cfg.get("pen") or {}).get("mode", "ride")
            gauge_mode = (page_cfg.get("height") or {}).get("gauge", "use")
            track_mode = (page_cfg.get("track") or {}).get("mode", "correct")
            self.event(Event.KIND_RUN_START, text=f"{run.run_id} {total} ops arms {arms} motion.yaml "
                                                  f"{hashlib.sha256(motion_text.encode()).hexdigest()[:12]} "
                                                  f"surface={surface_mode} ends={ends_mode} pen={pen_mode} "
                                                  f"gauge={gauge_mode} track={track_mode}")
            threads = []
            for ex in execs:
                ex.cancelled = lambda: goal_handle.is_cancel_requested
                ex.feedback = self._feedback_fn(goal_handle, ex.arm, total)
                ex.run_dir = run.dir
                threads.append(threading.Thread(target=self._draw_arm, args=(ex, program, ledger, req.from_op,
                                                                             outcomes)))
                threads[-1].start()
            for thread in threads:
                thread.join()
        finally:
            bag.stop()
            for ex in execs:   # a later Touch goal's ways are not this run's
                ex.io.goal_log = None
        rows = ledger.rows()
        tally = counts(rows)
        result.done, result.skipped = tally["done"], tally["skipped"]
        result.uncertain = [op for arm in arms for op in uncertain(program["ops"], rows, arm)]
        result.run_id, result.run_dir = run.run_id, str(run.dir)
        for ex in execs:
            drawrun.write_page_and_drawn(run.dir, ex, program, len(execs) > 1,
                                        terminal_aborts=opened.setdefault("terminal_aborts", []))

    def _reload_motion(self, execs) -> tuple[Path, str]:
        """Give every executor of this goal a fresh load of motion.yaml. Returns (its path, its text)."""
        import tatbot_motion

        path = tatbot_motion.motion_path()
        motion = tatbot_motion.load_motion(path)
        for ex in execs:
            ex.motion = motion
        return path, path.read_text()

    def _draw_arm(self, ex: ArmExecutor, program, ledger, from_op, outcomes) -> None:
        outcomes[ex.arm] = drawrun.draw(ex, program, ledger, from_op=from_op, touch=bool(self.stack["touch"]["enabled"]),
                                        on_error=self.get_logger().error)

    def _run_dir(self, workflow: str, run_id: str) -> Path:
        return self.runlog.log_root(self.runlog.load_config()) / workflow / run_id

    def _feedback_fn(self, goal_handle, arm: str, total: int):
        last = {"op_id": "", "index": 0}

        def feedback(*, phase: int, op_id: str | None = None, index: int | None = None, arc_m: float = 0.0):
            if op_id is not None:
                last["op_id"] = op_id
            if index is not None:
                last["index"] = index
            goal_handle.publish_feedback(Draw.Feedback(arm=arm, op_id=last["op_id"], index=last["index"], total=total,
                                                       phase=int(phase), arc_m=float(arc_m)))

        return feedback

    # --- Touch ---------------------------------------------------------------------------------
    def _touch(self, goal_handle):
        req = goal_handle.request
        (arm,) = self._goal_arms(req)
        result = Touch.Result()
        try:
            (ex,) = self._acquire([arm])
        except RuntimeError as exc:
            goal_handle.abort()
            result.message = str(exc)
            return result
        run = bag = single = None
        ok = False
        try:
            run = self._open_run("ros-touch", [arm], None)
            bag = self._start_bag(run, [arm])
            ex.cancelled = lambda: goal_handle.is_cancel_requested
            ex.feedback = lambda **kw: None
            ex.run_dir = run.dir
            base = names.base_frame(arm)
            if req.mode == Touch.Goal.MODE_PAGE:
                ex.setup_page(None, True)
                ex.page_touched()
                touches = ex.page_record["touches"]
                result.contact_poses = [self._pose(base, self._contact(t)) for t in touches]
                result.joints = touches[-1]["q"] if touches else []
                result.plane = ex.page_record.get("plane", [])
                result.tripped = len(touches) == int(self.stack["touch"]["points"])
            else:
                single = self._touch_single(ex, req)
                result.tripped, result.joints = single["tripped"], single["q"]
                result.contact_poses = [self._pose(base, np.array(single["contact"]))]
            ok = True
            holds = req.mode in (Touch.Goal.MODE_MOVE, Touch.Goal.MODE_VIEW)
            result.message = "touched" if result.tripped else ("holding" if holds else "no trip")
            if single and single["tripped"] and single["phase"] != Draw.Feedback.PHASE_TOUCH:
                result.message = f"touched before the slow leg (phase {single['phase']})"
        except Landed as exc:
            result.message = f"landed ({exc})"
        except Cancelled:
            result.message = "cancelled"
        except Exception as exc:  # noqa: BLE001
            result.message = f"error: {exc}"
            self.event(Event.KIND_ERROR, arm=arm, text=str(exc))
            self.get_logger().error(traceback.format_exc())
        finally:
            if bag is not None:
                bag.stop()
            ex.end_goal()
        if run is not None:
            (run.dir / "page.json").write_text(json.dumps(ex.page_record, indent=1) + "\n")
            if single is not None:
                (run.dir / "touch.json").write_text(json.dumps(single, indent=1) + "\n")
            result.run_dir = str(run.dir)
            self._close_run(run, [arm], "ok" if ok else "fail", 0 if ok else 1)
        (goal_handle.succeed if ok else (goal_handle.canceled if goal_handle.is_cancel_requested
                                         else goal_handle.abort))()
        return result

    @staticmethod
    def _touch_single(ex, req) -> dict:
        """A MODE_SINGLE, MODE_MOVE or MODE_VIEW goal: its start pose (a zero quaternion keeps the tool's measured
        orientation), and the touch's outcome as JSON-ready values for the run's touch.json."""
        p, o = req.start_pose.pose.position, req.start_pose.pose.orientation
        keep = np.linalg.norm([o.x, o.y, o.z, o.w]) < 0.5
        start = geometry.quat_matrix((p.x, p.y, p.z), (0.0, 0.0, 0.0, 1.0) if keep else (o.x, o.y, o.z, o.w))
        if keep:
            start[:3, :3] = ex.kin.fk(ex.io.measured())[:3, :3]
        direction = np.array([req.direction.x, req.direction.y, req.direction.z], dtype=float)
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        if req.mode in (Touch.Goal.MODE_MOVE, Touch.Goal.MODE_VIEW):
            guard = req.guard
            out = ex.move_single(start, guard, view=req.mode == Touch.Goal.MODE_VIEW)
        else:
            guard = req.guard or Touch.Goal.GUARD_TIP_LAG
            out = ex.touch_single(start, direction, req.max_travel_m, req.speed_m_s, guard, req.prior_distance_m)
        return {"guard": int(guard), "start": start.tolist(), "direction": direction.tolist(),
                "prior_distance_m": req.prior_distance_m, **out, "contact": out["contact"].tolist(),
                "q": [float(v) for v in out["q"]]}

    @staticmethod
    def _contact(touch: dict) -> np.ndarray:
        """A touch's tcp pose moved to its first contact (the trip pose when no fit was made)."""
        pose = np.array(touch["tcp"], dtype=float)
        if touch.get("contact") is not None:
            pose[:3, 3] = touch["contact"]
        return pose

    def _pose(self, frame: str, matrix: np.ndarray):
        from geometry_msgs.msg import PoseStamped

        msg = PoseStamped()
        msg.header.frame_id = frame
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in matrix[:3, 3])
        qx, qy, qz, qw = geometry.matrix_quat(matrix)
        msg.pose.orientation.x, msg.pose.orientation.y = float(qx), float(qy)
        msg.pose.orientation.z, msg.pose.orientation.w = float(qz), float(qw)
        return msg

    # --- Land and Decide -----------------------------------------------------------------------
    def _land(self, goal_handle):
        arms = list(goal_handle.request.arms) or list(self.stack["arms"])
        result = Land.Result()
        texts = []
        for arm in arms:
            ex = self.executors.get(arm)
            if ex is None:
                result.landed.append(False)
                texts.append(f"{arm}: unknown arm")
                continue
            goal_handle.publish_feedback(Land.Feedback(arm=arm, text="landing"))
            ok, text = ex.decide(2, timeout=self.stack["safety"]["landing"]["budget_s"] + 10.0,
                                 clear=bool(goal_handle.request.clear_of_skin))
            if ok and ex.busy.locked():  # a running goal lands itself; wait for it
                deadline = self.clock.now() + self.stack["safety"]["landing"]["budget_s"] + 30.0
                while ex.busy.locked() and self.clock.now() < deadline:
                    self.clock.sleep(0.1)
                ok = self.io[arm].flag("landed")
                text = "landed" if ok else "not landed"
            result.landed.append(bool(ok))
            texts.append(f"{arm}: {text}")
        result.message = "; ".join(texts)
        goal_handle.succeed()
        return result

    def _decide(self, request, response):
        ex = self.executors.get(request.arm or self.stack["arms"][0])
        if ex is None:
            response.accepted, response.reason = False, f"unknown arm {request.arm}"
            return response
        response.accepted, response.reason = ex.decide(int(request.decision), asked=True)
        return response


def main(argv=None) -> int:
    rclpy.init(args=argv)
    node = SessionNode()
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        for ex in node.executors.values():
            if ex.machine is not None:
                ex.machine.close()
        for feed in node.idle_feeds:
            feed.close()
        if node.light is not None:
            node.light.close()
        node.destroy_node()
        with contextlib.suppress(Exception):  # the SIGINT handler may have shut the context down already
            rclpy.try_shutdown()
    return 0
