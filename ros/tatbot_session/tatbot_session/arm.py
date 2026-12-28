"""One arm's ROS I/O: measured joints, the <arm>_safety GPIO states and requests, and the JTC action.

The request protocols are ros/README.md "Continue and land, never a step": a hold goal at the measured
joints, then `unlatch = N` and a wait of at most 1 s for `unlatch_ack == N`; `land = N` for the
driver's landing. On mock hardware nothing latches and nothing acks: an unlatched arm needs no unlatch.
"""
from __future__ import annotations

import collections
import threading

import numpy as np
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration, Time
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import DynamicInterfaceGroupValues, InterfaceValue
from rclpy.action import ActionClient
from rclpy.duration import Duration as RosDuration
from tatbot_description import arm_model, names
from trajectory_msgs.msg import JointTrajectoryPoint

from tatbot_session import ports, timing
from tatbot_session.ports import WALL, SafetyReadings, execute, goal_points, goal_tag, stop_reason

LATCH_TEXT = {
    names.LATCH_NONE: "none", names.LATCH_ESTOP: "estop", names.LATCH_ESTOP_STALE: "estop_stale",
    names.LATCH_STALL: "stall",
    names.LATCH_OVER_VELOCITY: "over_velocity", names.LATCH_GUARD_TIP_LAG: "guard_tip_lag",
    names.LATCH_GUARD_PROBE: "guard_probe", names.LATCH_CONTROLLER_ERROR: "controller_error",
    names.LATCH_DEACTIVATED: "deactivated", names.LATCH_STEP_REFUSED: "step_refused",
    names.LATCH_GUARD_SNAG: "guard_snag",
}

# A change in any of these publishes SafetyState at once; ages and RT periods ride the 20 Hz timer.
CHANGES = ("estop_ok", "latched", "latch_reason", "guard_mode", "guard_tripped", "unlatch_ack", "land_ack",
           "landing", "landed", "controller_error", "probe_triggered")


def _duration(seconds: float) -> Duration:
    """Rounded to the nanosecond as a whole: a time a hair under a second (14.9999999998 s, a 15 s jog's last knot)
    rounded its fraction up to 1e9 ns and wrapped to 14.0 s, and the controller rejected the goal (2026-10-12)."""
    sec, nanosec = divmod(int(round(seconds * 1e9)), 1_000_000_000)
    return Duration(sec=sec, nanosec=nanosec)


class RosClock:
    """The node's clock as the session's (ports.Clock) under use_sim_time (hardware sim): the simulator's time, which
    /clock carries; utc() puts it on the run's epoch. The rig and fake hardware keep ports.WallClock."""

    def __init__(self, node, epoch_utc: float = 0.0):
        self.clock, self.epoch_utc = node.get_clock(), float(epoch_utc)

    def now(self) -> float:
        return self.clock.now().nanoseconds * 1e-9

    def utc(self) -> float:
        return self.epoch_utc + self.now()

    def sleep(self, seconds: float) -> None:
        self.clock.sleep_until(self.clock.now() + RosDuration(seconds=seconds))

    def wait(self, cv, predicate, timeout_s: float, poll_s: float = 0.05) -> bool:
        deadline = self.now() + timeout_s
        while not predicate() and self.now() < deadline:
            cv.wait(poll_s)
        return bool(predicate())


class ArmIO(SafetyReadings):
    clock = WALL      # the session's clock (ports.Clock); the node passes RosClock on simulated hardware
    goal_log = None   # ledger.GoalLog: every goal sent, into the run's goals.jsonl (stack.yaml session.goal_log)
    _waiters = 0
    _joint_msg_names: list[str] | None = None
    _joint_indices: tuple[int, ...] | None = None
    _joint_contiguous = False
    _gpio_group: str | None = None
    _gpio_idx: int | None = None
    _q_history: collections.deque | None = None

    def __init__(self, node, arm: str, callback_group, on_safety_change=None, clock=None):
        self.node, self.arm, self.clock = node, arm, clock or WALL
        self.joint_names = names.joint_names(arm)
        self._cv = threading.Condition()
        self._waiters = 0
        self._joint_msg_names: list[str] | None = None
        self._joint_indices: tuple[int, ...] | None = None
        self._gpio_group = names.safety_gpio(arm)
        self._gpio_idx: int | None = None
        self._q_history = collections.deque(maxlen=400)
        self.q: np.ndarray | None = None
        self.q_time = 0.0
        self._recording: list | None = None
        self._ee_recording: list | None = None
        self.ee_samples: list = []
        self.safety: dict[str, float] = {}
        self.active_start_s = None   # accepted goal start on the session clock, shared by trim replacements
        self.active = None   # the trajectory JTC runs or ran last: a replacement's, after a pen trim mid-goal
        self._handoff = None   # live spliced JTC goal handed off to the next stroke: (done, box, stamp, start, traj, t_off)
        self._request = int(self.clock.utc())
        self._on_change = on_safety_change
        self.goals = None  # a JointTrajectory publisher: every goal sent, for the run bag
        self.op_id = ""    # the op the executor last sent, until it is done: tags the published goals
        # (arm, joint rows) -> why the way must not be sent, or None: the arm's own clearance (the node's
        # tatbot_motion.collision.Guard); None when no registration places the arm.
        self.clearance = None
        self.jtc = ActionClient(node, FollowJointTrajectory, names.follow_joint_trajectory(arm),
                                callback_group=callback_group)
        self.gpio = node.create_publisher(DynamicInterfaceGroupValues, names.safety_commands_topic(arm), 10)
        node.create_subscription(DynamicInterfaceGroupValues, names.safety_states_topic(arm), self._on_gpio, 10,
                                 callback_group=callback_group)

    # --- state ---------------------------------------------------------------------------------
    def on_joint_state(self, msg) -> None:
        msg_names = msg.name
        indices = self._joint_indices
        if indices is None or msg_names != self._joint_msg_names:
            index = {name: i for i, name in enumerate(msg_names)}
            if not all(name in index for name in self.joint_names):
                return
            indices = tuple(index[name] for name in self.joint_names)
            self._joint_msg_names = list(msg_names)
            self._joint_indices = indices
            self._joint_contiguous = indices == tuple(range(len(self.joint_names))) and len(msg_names) == len(self.joint_names)
        pos = msg.position
        q = np.array(pos, dtype=float) if self._joint_contiguous else np.array([pos[i] for i in indices], dtype=float)
        now = self.clock.now()
        with self._cv:
            self.q, self.q_time = q, now
            if self._q_history is not None:
                self._q_history.append((now, q))
            if self._recording is not None and len(msg.effort) == len(msg_names):
                t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                eff = msg.effort
                e = np.array(eff, dtype=float) if self._joint_contiguous else np.array([eff[i] for i in indices], dtype=float)
                self._recording.append((q, e, t))
            if self._waiters:
                self._cv.notify_all()

    def on_ee(self, msg) -> None:
        """The overhead-tracked EE fiducial (tatbot_bridge, in this arm's base frame), kept while recording."""
        with self._cv:
            if self._ee_recording is not None:
                p = msg.pose.pose.position
                t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                self._ee_recording.append((t, np.array([p.x, p.y, p.z]), float(np.sqrt(max(msg.pose.covariance[0], 0.0)))))

    def record(self, on: bool) -> list:
        """Start (on) or stop keeping every (joints, external efforts, stamp) sample and every EE fiducial
        (stamp, position, sigma); stopping returns the joint samples (the fiducials: ee_samples)."""
        with self._cv:
            samples, self._recording = self._recording or [], ([] if on else None)
            self.ee_samples, self._ee_recording = (self._ee_recording or [], [] if on else None)
        return samples

    def _on_gpio(self, msg) -> None:
        group = self._gpio_group or names.safety_gpio(self.arm)
        groups = msg.interface_groups
        idx = self._gpio_idx
        if idx is None or idx >= len(groups) or groups[idx] != group:
            if group not in groups:
                return
            idx = groups.index(group)
            self._gpio_idx = idx
        values = msg.interface_values[idx]
        state = dict(zip(values.interface_names, values.values, strict=False))
        with self._cv:
            before, self.safety = self.safety, state
            if self._waiters:
                self._cv.notify_all()
        if self._on_change is not None and any(before.get(k) != state.get(k) for k in CHANGES):
            self._on_change(self.arm, before, state)

    def latch_text(self) -> str:
        return LATCH_TEXT.get(self.latch_reason, str(self.latch_reason))

    def _wait_locked(self, predicate, timeout: float) -> bool:
        if predicate():
            return True
        self._waiters += 1
        try:
            return self.clock.wait(self._cv, predicate, timeout)
        finally:
            self._waiters -= 1

    def measured(self, timeout: float = 5.0) -> np.ndarray:
        with self._cv:
            if not self._wait_locked(lambda: self.q is not None, timeout):
                raise RuntimeError(f"{self.arm}: no /joint_states for {self.joint_names[0]}")
            return self.q.copy()

    def observed(self, *, after=None, timeout=1.0):
        """Fresh measured joints (under 1 s old, and newer than `after`) and their receipt stamp (self.clock)."""
        with self._cv:
            if not self._wait_locked(lambda: self.q is not None and self.clock.now() - self.q_time <= 1.0
                                     and (after is None or self.q_time > after), timeout):
                raise RuntimeError(f'{self.arm}: no fresh measured joints')
            return self.q.copy(), self.q_time

    def q_at(self, t: float) -> np.ndarray | None:
        """Linearly interpolate measured joints at monotonic time `t` from the ~1 s ring buffer.
        Returns None when history is empty or `t` predates the oldest retained sample."""
        with self._cv:
            hist = self._q_history
            if not hist or t < hist[0][0]:
                return None
            if t >= hist[-1][0]:
                return hist[-1][1].copy()
            # Walk backward from newest: exposure lag is typically 20-120 ms (8-50 samples).
            for i in range(len(hist) - 1, 0, -1):
                t1, q1 = hist[i]
                t0, q0 = hist[i - 1]
                if t0 <= t <= t1:
                    dt = t1 - t0
                    if dt <= 0.0:
                        return q1.copy()
                    alpha = (t - t0) / dt
                    return q0 + alpha * (q1 - q0)
            return None

    def wait(self, predicate, timeout: float) -> bool:
        with self._cv:
            return self._wait_locked(predicate, timeout)

    # --- GPIO requests -------------------------------------------------------------------------
    guard = float(names.GUARD_NONE)   # the guard level last written: every safety command carries it (write)

    def write(self, **values: float) -> None:
        """One safety command. The safety controller (GpioCommandController, 100 Hz) applies only the newest message
        it holds at each update, so each one carries the guard level asked for last: a disarm with a land request
        sent on its heels was never applied, and the snag guard left armed latched the next wake at rest
        (2026-10-23)."""
        if "guard_mode" in values:
            self.guard = float(values["guard_mode"])
        values = {"guard_mode": self.guard, **values}
        msg = DynamicInterfaceGroupValues()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.interface_groups = [names.safety_gpio(self.arm)]
        msg.interface_values = [InterfaceValue(interface_names=list(values),
                                               values=[float(v) for v in values.values()])]
        self.gpio.publish(msg)

    def _request_id(self) -> int:
        self._request += 1
        return self._request

    def _requested(self, command: str, ack: str, timeout: float) -> tuple[bool, int]:
        """Write command=N (repeated every 0.1 s; the same N is one request) until ack == N."""
        n = self._request_id()
        deadline = self.clock.now() + timeout
        while self.clock.now() < deadline:
            self.write(**{command: n})
            if self.wait(lambda: self.safety.get(ack) == n, timeout=0.1):
                return True, n
        return False, n

    def unlatch(self) -> tuple[bool, str]:
        """Hold goal at the measured joints, then unlatch = N and wait <= 1 s for the ack. Never a step."""
        if not self.latched:
            return True, "not latched"
        if not self.estop_ok:
            return False, "the e-stop is pressed or silent"
        q = self.measured()
        status, _, text = self.execute(self.hold(q), watch_latch=False)
        if status != "ok":
            return False, f"hold goal: {text}"
        acked, _ = self._requested("unlatch", "unlatch_ack", 1.0)
        if not acked:
            return False, "the driver did not acknowledge unlatch within 1 s"
        if self.latched:
            return False, f"the driver kept the latch ({self.latch_text()})"
        return True, "unlatched"

    def land(self, budget_s: float, on_text=None) -> tuple[bool, str]:
        """land = N, then wait for the driver's verified landing (landed = 1)."""
        acked, _ = self._requested("land", "land_ack", 2.0)
        if not acked:
            return False, "the driver did not acknowledge land (mock hardware has no landing)"
        if on_text:
            on_text("landing")
        if self.wait(lambda: self.flag("landed"), timeout=budget_s + 5.0):
            return True, "landed and idle"
        return False, f"not landed after {budget_s + 5.0:.0f} s ({self.latch_text()})"

    # --- trajectories --------------------------------------------------------------------------
    def hold(self, q: np.ndarray, seconds: float = 0.1):
        """One-point hold trajectory at q, zero velocity."""
        from tatbot_motion import Trajectory

        return Trajectory(self.joint_names, np.array([seconds]), q[None, :], np.zeros((1, len(q))),
                          np.full((1, 3), np.nan), np.array([np.nan]), np.zeros(1, dtype=np.uint8))

    def goal(self, traj, first: int = 0) -> FollowJointTrajectory.Goal:
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(self.joint_names)
        ts, qs, qds = goal_points(traj, first)   # JTC starts from the current state
        goal.trajectory.points = [
            JointTrajectoryPoint(positions=q.tolist(), velocities=qd.tolist(), time_from_start=_duration(float(t)))
            for t, q, qd in zip(ts, qs, qds, strict=True)
        ]
        return goal

    def _send(self, traj, stamp=None, first: int = 0, start: float | None = None) -> tuple[threading.Event, dict]:
        """Publish the goal on /tatbot/goals and send it; the box fills with handle, t0 and result. `stamp` (ROS time;
        `start` on self.clock) starts it there, not on arrival; `first` drops the knots before it."""
        done, box = threading.Event(), {"accepted": threading.Event()}

        def on_result(future):
            box["result"] = future.result()
            try:
                timing.result(self, identity, box["result"])
            finally:
                done.set()

        def on_accepted(future):
            box["handle"], box["t0"] = future.result(), self.clock.now() if start is None else start
            box["accepted"].set()
            timing.accepted(self, identity, box["handle"].accepted, getattr(box["handle"], "goal_id", None))
            if box["handle"].accepted:
                box["handle"].get_result_async().add_done_callback(on_result)
                if box.get('cancel'):
                    box['handle'].cancel_goal_async()
            else:
                done.set()

        goal = self.goal(traj, first)
        if self.goal_log is not None:
            self.goal_log.append(self.op_id, goal_tag(self.op_id, traj, first), self.clock.now(), start,
                                 *goal_points(traj, first))
        if self.goals is not None:
            goal.trajectory.header.stamp = (stamp if stamp is not None else self.node.get_clock().now()).to_msg()
            goal.trajectory.header.frame_id = goal_tag(self.op_id, traj, first)
            self.goals.publish(goal.trajectory)
            goal.trajectory.header.frame_id = ""
            goal.trajectory.header.stamp = Time()
        if stamp is not None:
            goal.trajectory.header.stamp = stamp.to_msg()
        identity = timing.sent(self, traj, first, scheduled_start=start)
        if getattr(self, 'pipeline_trace', None) is None:
            self.jtc.send_goal_async(goal).add_done_callback(on_accepted)
        else:
            self.jtc.send_goal_async(goal, feedback_callback=lambda msg: timing.feedback(self, identity, traj, msg, scheduled_start=start)).add_done_callback(on_accepted)
        return done, box

    def cancel_handoff(self) -> None:
        """Cancel and discard any unclaimed spliced JTC goal."""
        if self._handoff is not None:
            done, box = self._handoff[0], self._handoff[1]
            self._handoff = None
            self._cancel(done, box)

    def _retarget(self, retarget, elapsed: float, stamp, start: float, running: tuple,
                  t_offset: float = 0.0) -> tuple:
        """Offer the running goal to `retarget`: a replacement on its time base, from the knot before now, becomes
        the running (done, box) once JTC accepts it. JTC preempts only then, so a refused one leaves the running
        goal as it was and ends the offers (retarget None). Returns (done, box, retarget)."""
        new = retarget(elapsed, self.active)
        if new is None:
            return (*running, retarget)
        shifted = ports.shift_trajectory(new, t_offset)
        first = max(int(np.searchsorted(shifted.t, t_offset + elapsed - ports.REPLACE_BACK_S)) - 1, 0)
        done, box = self._send(shifted, stamp, first, start)
        if box["accepted"].wait(1.0) and box["handle"].accepted:
            self.active = new
            return done, box, retarget
        self.node.get_logger().warning(f"{self.arm}: the controller refused a replacement goal; the running one goes on")
        return (*running, None)

    def _try_handoff(self, handoff, elapsed: float, stamp, start: float, t_offset: float,
                     running: tuple) -> tuple:
        """Offer the running goal to `handoff(elapsed, active)`: if it returns `(splice_idx, next_sent)`,
        verify clearance and splice `next_sent` onto the running trajectory on the same JTC `stamp`."""
        offer = handoff(elapsed, self.active)
        if offer is None:
            return (*running, None, handoff)
        splice_idx, next_sent = offer
        if self.clearance is not None:
            guard = getattr(self.clearance, "__self__", None)
            why = (guard.refusal_for_trajectory(self.arm, next_sent)
                   if hasattr(guard, "refusal_for_trajectory") else self.clearance(self.arm, next_sent.q))
            if why is not None:
                self.node.get_logger().warning(f"{self.arm}: chained handoff refused by clearance ({why}); finishing lift")
                return (*running, None, None)
        spliced = ports.splice_trajectory(self.active, next_sent, splice_idx, t_offset)
        first = max(int(np.searchsorted(spliced.t, t_offset + elapsed - ports.REPLACE_BACK_S)) - 1, 0)
        done, box = self._send(spliced, stamp, first, start)
        if box["accepted"].wait(1.0) and box["handle"].accepted:
            t_splice = float(self.active.t[splice_idx])
            return done, box, (splice_idx, t_splice, next_sent), None
        self.node.get_logger().warning(f"{self.arm}: JTC refused a chained handoff goal; finishing lift cleanly")
        return (*running, None, None)

    def execute(self, traj, *, watch_latch: bool = True, on_tick=None, should_stop=None, poll: float = 0.02,
                retarget=None, handoff=None):
        """Run one FollowJointTrajectory goal. Returns (status, sample index reached, text) with status
        ok | chained | failed | latched | cancelled. A latch or a stop request cancels the goal, and so does an
        on_tick, retarget or should_stop that raises, before its error leaves. A landed arm is sent
        no goal (failed): its driver would ignore it, and JTC report it a success. Nor is a way that brings
        the arm onto itself (self.clearance). `retarget(elapsed_s, active)` may return a trajectory on
        the same knot times to replace the running one (a pen trim, at most pen.trim.limit_m off the way the
        clearance passed); `handoff(elapsed_s, active)` may return `(splice_idx, next_sent)` to splice the next
        stroke onto the same JTC stamp without stopping; self.active is the one JTC ran last."""
        return execute(self, traj, lambda: self._run(traj, watch_latch, on_tick, should_stop, poll, retarget, handoff),
                       self.node.get_logger().warning)

    # A goal starts where the arm stands: JTC splines from the measured state to its first knot sent, START_BRIDGE_S
    # in, so a goal planned from a pose the arm has since left is a snap there. A second `client inspect` sent the arm
    # to rest while the draw's own inspect chose its view, and that view's goal, planned before, swung joint 2 by 0.52
    # rad and joint 7 by 0.62 rad in ~60 ms, 2.9 rad/s measured (ros-stack flight ring, 2026-11-19 14:54:53). Goals
    # seed from the measured pose, within ~5 mrad of it at rest; one past START_OFF_RAD on an arm
    # joint (0.4 rad/s over START_BRIDGE_S, a travel's speed) is not sent, and the arm holds.
    START_OFF_RAD = 0.02

    def _start_off(self, traj) -> str | None:
        """Why `traj` is not sent from here: its first knot past START_OFF_RAD from the measured arm joints; else None."""
        index = arm_model.for_arm(self.arm).arm_index
        off = np.abs(np.asarray(traj.q[0], float)[index] - self.measured()[index])
        if off.max() <= self.START_OFF_RAD:
            return None
        joint = np.asarray(self.joint_names)[index][int(off.argmax())]
        return (f"the goal starts {off.max():.3f} rad from where {joint} stands (over {self.START_OFF_RAD} rad): it "
                "was planned from a pose the arm has left; not sent, the arm holds")

    def _start_goal(self, traj, poll: float, use_stamp: bool):
        """Adopt a matching live handoff goal, or validate and send a fresh JTC goal."""
        if self._handoff is not None:
            if self._handoff[4] is traj:
                done, box, stamp, start, _, t_offset = self._handoff
                self._handoff = None
                return done, box, stamp, start, t_offset, None
            self.cancel_handoff()
        if (off := self._start_off(traj)) is not None:
            return None, None, None, None, 0.0, off
        if not self.jtc.wait_for_server(timeout_sec=5.0):
            return None, None, None, None, 0.0, f"{names.follow_joint_trajectory(self.arm)} is not available"
        stamp, start = (self.node.get_clock().now() + RosDuration(seconds=ports.STAMP_AHEAD_S),
                        self.clock.now() + ports.STAMP_AHEAD_S) if use_stamp else (None, None)
        done, box = self._send(traj, stamp, start=start)
        box["accepted"].wait(poll)
        return done, box, stamp, start, 0.0, None

    def _step_replacements(self, elapsed: float, stamp, start: float, t_offset: float,
                           done, box, retarget, handoff, spliced):
        """Apply optional mid-goal trim retargeting and fly-to-fly handoff splicing."""
        if spliced is not None or elapsed <= 2 * ports.REPLACE_BACK_S or box.get("cancel"):
            return done, box, retarget, handoff, spliced
        if retarget is not None:
            done, box, retarget = self._retarget(retarget, elapsed, stamp, start, (done, box), t_offset)
        if handoff is not None:
            done, box, spliced, handoff = self._try_handoff(handoff, elapsed, stamp, start, t_offset, (done, box))
        return done, box, retarget, handoff, spliced

    def _run(self, traj, watch_latch: bool, on_tick, should_stop, poll: float, retarget=None, handoff=None):
        self._timing_goal = None
        self.cancel_confirmed = False
        done, box, stamp, start, t_offset, err = self._start_goal(traj, poll, bool(retarget or handoff))
        if err is not None:
            return "failed", 0, err
        index, sent_at, spliced = 0, self.clock.now(), None
        while not done.is_set():
            try:   # the caller's on_tick, retarget, handoff and should_stop: one that raises cancels the goal
                if 't0' in box:
                    self.active_start_s = box["t0"] + t_offset
                    elapsed = self.clock.now() - self.active_start_s
                    index = min(int(np.searchsorted(traj.t, elapsed)), len(traj.t) - 1)
                    if on_tick:
                        on_tick(index)
                    if spliced is not None and elapsed >= spliced[1]:
                        splice_idx, t_splice, next_sent = spliced
                        self._handoff = (done, box, stamp, start, next_sent, t_offset + t_splice)
                        return "chained", splice_idx, "chained"
                    done, box, retarget, handoff, spliced = self._step_replacements(
                        elapsed, stamp, start, t_offset, done, box, retarget, handoff, spliced)
                stop = stop_reason(self, watch_latch, should_stop)
            except BaseException:
                self._cancel(done, box)
                raise
            deadline = (box['t0'] + t_offset + float(traj.t[-1]) + 30.0) if 't0' in box else sent_at + 5.0
            if stop or self.clock.now() > deadline:
                self._cancel(done, box)
                self.cancel_confirmed = getattr(box.get("result"), "status", None) == GoalStatus.STATUS_CANCELED
                text = {"latched": self.latch_text(), "cancelled": "stop requested"}.get(
                    stop, "no result 30 s past the end" if 't0' in box else "no goal acceptance within 5 s")
                return stop or "failed", index, text
            if done.wait(poll):
                break
        return self._outcome(box, self.active, index, watch_latch)

    @staticmethod
    def _cancel(done: threading.Event, box: dict) -> None:
        """Cancel the goal in `box` (one not accepted yet is cancelled when it is), waiting up to 2 s for its end."""
        box['cancel'] = True
        if (handle := box.get('handle')) is not None and handle.accepted:
            handle.cancel_goal_async()
        done.wait(2.0)

    def _outcome(self, box: dict, traj, index: int, watch_latch: bool):
        handle, result = box.get("handle"), box.get("result")
        if handle is None or not handle.accepted:
            return "failed", 0, "the trajectory controller rejected the goal"
        if watch_latch and self.latched:
            return "latched", index, self.latch_text()
        code = result.result.error_code
        if code != FollowJointTrajectory.Result.SUCCESSFUL or result.status != GoalStatus.STATUS_SUCCEEDED:
            return "failed", index, f"JTC error {code}: {result.result.error_string}"
        return "ok", len(traj.t) - 1, "done"
