"""A fixed linear phantom comparison inside the normal Draw and guarded touch paths."""
from __future__ import annotations

import json
import sys
import time
import uuid
from collections import deque

import numpy as np
from tatbot_description import names

from tatbot_session import geometry
from tatbot_session.executor_common import Cancelled, P
from tatbot_session.ports import Event

MAX_AGE_NS = 400_000_000
MAX_GAP_NS = 200_000_000


def requested(program):
    return any(op.get("motion") == "compare" for op in program["ops"])


def check(ex, program, touch, rows, start):
    if not requested(program):
        return
    from tatbot_contracts.ros_program import validate_for_execution

    validate_for_execution(program)
    if ex.stack.get("hardware") == "real" and "watch_px" not in program["preparation"]:
        raise RuntimeError("real comparison needs two overhead sticker centers (--watch-px X1 Y1 X2 Y2)")
    if not touch or not ex._pressed_probe() or ex.stack["page"]["source"] != "fixed":
        raise RuntimeError("comparison requires a flat fixed bench page, fitted probe and guarded touch")
    if start or rows or any(ex.trims.values()) or not hasattr(ex.node, "preset_request"):
        raise RuntimeError("comparison requires a fresh untrimmed draw with a live receiver")


def streak(rows, token, since, count, now):
    """Only a contiguous tail acquired after this phase counts. Polling one
    picture repeatedly cannot create contact."""
    frames = list(rows)[-count:]
    if len(frames) != count or not 0 <= now - frames[-1]["stamp_ns"] <= MAX_AGE_NS:
        return []
    if any(r["token"] != token or r["stamp_ns"] < since or not r["center"] for r in frames):
        return []
    if any(b["seq"] != a["seq"] + 1 or not 0 < b["stamp_ns"] - a["stamp_ns"] <= MAX_GAP_NS
           for a, b in zip(frames, frames[1:], strict=False)):
        return []
    return frames


def _check_live(ex):
    if ex.stopping():
        raise Cancelled()
    if ex.io.latched or not ex.io.estop_ok or ex.io.flag("controller_error"):
        raise RuntimeError("comparison interrupted by arm state")
    if ex._pictures_stopped():
        raise RuntimeError(f"comparison lost pictures: {ex._blind_why}")


class Comparison:
    def __init__(self, ex, target, watch=None, *, diameter=5., pad_mm=0.):
        """`target`: the tube's centre under the lens, `pad_mm` of it a gel pad."""
        self.ex = ex
        self.watch = watch
        self.started_ns = time.time_ns()
        self.session = uuid.uuid4().hex
        self.rows = deque(maxlen=32)
        self.record = {"target_mm": target, "diameter_mm": diameter, "pad_mm": pad_mm, "views": [], "complete": False}
        self.anchor = None
        self.deadline = None
        self.trigger = None
        self.token = None

    def overhead(self, msg):
        import cv2

        stamp = msg.header.stamp
        ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        if ns < self.started_ns or self.watch.reason:
            return
        try:
            image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None or msg.header.frame_id != names.WORLD:
                raise ValueError("missing overhead image or wrong frame")
            self.watch.feed(image, ns, time.time_ns())
        except Exception as error:
            self.watch.fail(f"overhead tracking failed: {error}")

    def check_motion(self, *, ready=True):
        if self.watch is not None and (why := self.watch.problem(time.time_ns(), require_ready=ready)):
            raise RuntimeError(f"deformation watch: {why}")

    def poll(self, *, restoring=False):
        ex = self.ex
        _check_live(ex)
        if not restoring:
            self.check_motion(ready=self.deadline is not None)
        if self.deadline is not None:
            if time.monotonic() >= self.deadline:
                raise RuntimeError("comparison exceeded the stationary hold limit")
            if ex.io.safety.get("guard_mode") != names.GUARD_TIP_LAG:
                raise RuntimeError("touch guard unavailable during comparison")
            self.check_pose()
        time.sleep(.01)

    def check_pose(self):
        q, stamp = self.ex.io.observed(timeout=.05)
        if self.ex.clock.now() - stamp > .15:
            raise RuntimeError("stale measured pose at hold")
        pose = self.ex.kin.fk(q)
        if self.anchor is None:
            self.anchor = pose
        shift = np.linalg.norm((pose - self.anchor)[:3, 3])
        turn = np.linalg.norm((pose - self.anchor)[:3, :3])
        if not (shift <= .00025 and turn <= .01234):
            raise RuntimeError("probe moved during comparison")

    def request(self, preset, stage):
        if stage == "hold":
            self.check_motion()
        token = uuid.uuid4().hex
        req = {"session": self.session, "token": token, "preset": preset, "stage": stage,
                   "target_mm": self.record["target_mm"], "diameter_mm": self.record["diameter_mm"],
                   "expires": time.time() + 1.5}
        future = self.ex.node.preset_request(req)
        until = time.monotonic() + 1.6
        while not future.done() and time.monotonic() < until:
            self.poll(restoring=stage == "restore")
        if not future.done() or future.exception() is not None:
            raise RuntimeError("no receiver acknowledgement")
        result = future.result().result
        if not result.successful:
            raise RuntimeError(f"receiver declined {preset}: {result.reason}")
        self.token = token

    def prime(self):
        for name in ("candidate", "baseline"):
            self.request(name, "air")
            until = time.monotonic() + 4.
            while time.monotonic() < until:
                self.poll()
                if self.rows and self.rows[-1]["token"] == self.token and int(self.rows[-1]["mask"], 16) == 0:
                    choice = self.rows[-1]["choice"]
                    if self.record.setdefault("choice", choice) != choice:
                        raise RuntimeError("receiver search changed during comparison")
                    break
            else:
                raise RuntimeError(f"no valid {name} air reference at ready")

    def live_baseline(self, now):
        if not self.rows:
            return False
        row = self.rows[-1]
        return (0 <= now - row["stamp_ns"] <= MAX_AGE_NS and row["token"] == self.token
                and row["preset"] == "baseline")

    def stop(self):
        ex = self.ex
        if ex._touch_blind():
            return True
        now = time.time_ns()
        if self.watch is not None and self.watch.problem(now):
            return True
        if not self.live_baseline(now):
            return True
        if self.traj.phase[ex.touch_stop] != P.PHASE_TOUCH:
            return False
        if self.since is None:
            self.since = now
        frames = streak(self.rows, self.token, self.since, 3, now)
        if not frames:
            return False
        self.trigger = frames[-1]["stamp_ns"]
        return True

    def burst(self, preset):
        since = time.time_ns()
        while True:
            self.poll()
            frames = streak(self.rows, self.token, since, 5, time.time_ns())
            if frames and all(r["preset"] == preset for r in frames):
                return frames

    def hold(self):
        """Called only after an acknowledged trajectory cancellation. No arm
        goals between the three bursts. The driver guard remains armed."""
        self.check_motion()
        if self.trigger is None:
            raise RuntimeError("comparison lost contact telemetry")
        self.deadline = time.monotonic() + 5.
        self.anchor = None
        try:
            self.poll()
            self.ex.feedback(phase=P.PHASE_DRAW)
            view = {"trigger_ns": self.trigger, "baseline": self.burst("baseline")}
            # Wait for an exposure taken after cancellation, not an in-flight travel frame.
            while self.watch is not None and not self.watch.observed_since(view["baseline"][0]["stamp_ns"]):
                self.poll()
            self.check_motion()
            self.request("candidate", "hold")
            view["candidate"] = self.burst("candidate")
            self.request("baseline", "hold")
            view["repeat"] = self.burst("baseline")
            while self.watch is not None and not self.watch.observed_since(view["repeat"][-1]["stamp_ns"]):
                self.poll()
            self.check_motion()
            self.record["views"].append(view)
        finally:
            self.deadline = None

    def acquire(self, start, ledger, plane):
        from tatbot_motion import plan_touch

        ex = self.ex
        touch = ex.motion["touch"]
        # Dry contact may never change the ring-down. Both starts are exactly
        # face_start_above_m off the fixed page. Never search beneath it.
        clearance = float(touch["face_start_above_m"])
        limit = float(touch["max_travel_m"])
        if not (np.isfinite(clearance) and np.isfinite(limit) and clearance > 0 and limit > 0):
            raise RuntimeError("comparison requires positive finite approach limits")
        travel = min(.018, clearance, limit)
        self.record["travel_limit_mm"] = round(travel * 1000, 3)
        self.trigger = self.since = None
        self.traj = ex.knots(plan_touch(q_seed=ex.io.seed(), start_base_from_tcp=start, direction=start[:3, 2],
                                      max_travel_m=travel, prior_distance_m=0.,
                                      speed_m_s=touch["face_slow_m_s"], kin=ex.kin, motion=ex.motion))
        ex._touch_pictures(ledger, plane)
        _check_live(ex)
        self.check_motion()
        if not self.live_baseline(time.time_ns()):
            raise RuntimeError("missing fresh baseline before comparison descent")
        status, text, _ = ex.guarded(self.traj, should_stop=self.stop, on_cancel=self.hold)
        if status == "latched":
            ex._touch_held(plane, status, text, ledger)
            raise RuntimeError("comparison interrupted by latch")
        if status in ("held", "tripped", "ok", "cancelled", "incomplete") and not ex.stopping():
            lift = max(ex.motion["touch"]["lift_m"], ex.motion["approach"]["standoff_m"] - ex._height() + .001)
            ex.lift(f"comparison {plane} lift", ledger, distance_m=lift)
        if ex.stopping():
            if ex.land_requested:
                ex.land()
            raise Cancelled()
        if status in ("held", "ok"):
            self.check_motion()
        if status == "ok":
            raise RuntimeError(f"Plane {plane + 1} reached the {travel * 1000:g} mm approach limit "
                               "without sustained center coupling. The probe lifted.")
        if status != "held":
            raise RuntimeError(f"comparison {plane} ended without both presets ({status}): {text}")


def _turn(ex, start, ledger):
    from tatbot_motion import plan_travel

    above = float(ex.motion["approach"]["standoff_m"])
    if ex._height() < above - .001:
        raise RuntimeError("insufficient lift for the comparison turn")
    over = start.copy()
    over[:3, 3] = ex.tcp()[:3, 3]
    ex.move(lambda: ex.knots(plan_travel(q_seed=ex.io.seed(), base_from_tcp=over, kin=ex.kin, motion=ex.motion)),
            P.PHASE_TRAVEL, "lifted comparison turn", ledger)


def run(ex, program, index, ledger):
    op = program["ops"][index]
    ex.require_off("probe comparison")
    if ex.surface() is not None or ex._height() < ex.motion["approach"]["standoff_m"] - .001:
        raise RuntimeError("comparison needs a lifted ready pose for air")
    watch = None
    if (centers := program["preparation"].get("watch_px")) is not None:
        src = str(ex.node.repo / "python/tatbot_ultrasound/src")
        if src not in sys.path:
            sys.path.append(src)
        from tatbot_ultrasound.deformation import Watch
        watch = Watch(centers)
    pad_mm = ex.pad_m * 1e3
    trial = Comparison(ex, program["preparation"]["target_mm"] + pad_mm, watch,
                       diameter=program["preparation"].get("diameter_mm", 5.), pad_mm=pad_mm)
    ex.comparison = trial
    ledger.append("sent", ex.arm, op=op["id"], index=index)
    ex.event(Event.KIND_OP_SENT, "compare at sustained center contact", op["id"])
    try:
        ex._touch_pictures(ledger, 0)
        trial.prime()
        start = geometry.tool_down_pose(ex.used(), [0, 0], ex.motion["touch"]["face_start_above_m"],
                                        np.asarray(ex.page_record["ready"]["heading"]))
        trial.acquire(start, ledger, 0)
        across = start @ geometry.rpy_matrix([0., 0., 0.], [0., 0., np.pi / 2])
        _turn(ex, across, ledger)
        trial.acquire(across, ledger, 1)
        trial.record["complete"] = True
    except Exception as error:
        trial.record["reason"] = str(error)
        ex.event(Event.KIND_OP_ABORTED, str(error), op["id"])
        raise
    finally:
        ex.comparison = None
        if watch is not None:
            trial.record["deformation"] = watch.snapshot()
        if trial.token is None:
            (ex.run_dir / "comparison.json").write_text(json.dumps(trial.record) + "\n")
        else:
            try:
                trial.request("baseline", "restore")
            except Exception as error:
                trial.record["restore_error"] = str(error)
                ex.event(Event.KIND_ERROR, f"could not restore baseline: {error}", op["id"])
                if trial.record["complete"]:
                    raise
            finally:
                (ex.run_dir / "comparison.json").write_text(json.dumps(trial.record) + "\n")
    ledger.append("done", ex.arm, op=op["id"], index=index)
    ex.event(Event.KIND_OP_DONE, "two stationary comparisons", op["id"])
