"""Read-only D555 to arm check. Reuse the bag stream and the launched robot description."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from tatbot_bridge import capture, stack
from tatbot_description import names, repo_root
from tatbot_description.lifecycle import run_until_stopped

from tatbot_calib import drift_reference, moved, register

SECOND = 1_000_000_000
# The held-out aligned and displaced captures separated below 2 and above 6 px at 1280.
# This is an advisory image residual, not an estimate of tip error.
LIMIT_PX = moved.LIMIT_PX
CONFIRM = 3
WINDOW_NS = 150_000_000
MAX_GAP_NS = 75_000_000
DEPTH_LIMIT_MM = 2.0


def still_joints(history, stamp):
    """Require a dense bracket around exposure. Check the whole excursion, even on a return move."""
    rows = [(t, q) for t, q in history if abs(t - stamp) <= WINDOW_NS]
    if len(rows) < 2 or rows[0][0] > stamp - MAX_GAP_NS or rows[-1][0] < stamp + MAX_GAP_NS:
        raise ValueError("missing joint bracket")
    gaps = np.diff([t for t, _ in rows])
    positions = np.asarray([q for _, q in rows], float)
    if gaps.min() <= 0 or gaps.max() > MAX_GAP_NS or not np.isfinite(positions).all():
        raise ValueError("invalid joint samples")
    if np.ptp(positions, axis=0).max() > register.STILL_RAD:
        raise ValueError("moving")
    return positions.mean(axis=0)


def errors(kin, target, transform, q, tags, k, dist):
    """Mean corner error in pixels per visible hub tag, using the registration corner order."""
    result = {}
    for tag, pixels in tags.items():
        if tag not in target.ids:
            continue
        points = register.corner_points(kin, kin.arm, q, tag, target.edge_of(tag))
        expected = register._project(transform, points, k, dist)
        residual = np.asarray(pixels, float) - expected
        if residual.shape != (4, 2) or not np.isfinite(residual).all():
            raise ValueError("invalid corners")
        result[tag] = float(np.linalg.norm(residual, axis=1).mean())
    return result


class Evidence:
    """Count distinct recent still exposures. A warning survives loss of sight until reconfirmed."""
    def __init__(self):
        self.last = None
        self.alert = False
        self.count = 0

    def _update(self, stamp, direction, **measurement):
        if self.last and stamp <= self.last["stamp_ns"]:
            raise ValueError("repeated exposure")
        if not self.last or stamp - self.last["stamp_ns"] > 4 * SECOND or self.last["direction"] != direction:
            self.count = 0
        high = bool(direction)
        self.count = min(CONFIRM, self.count + 1)
        if self.count == CONFIRM:
            self.alert = high
        self.last = {"stamp_ns": stamp, "high": high, "direction": direction, **measurement}
        return "suspect" if high else "aligned" if self.count == CONFIRM else "checking"

    def observe(self, stamp, by_tag, width):
        if not by_tag:
            raise ValueError("no wrist tags")
        score = float(np.median(list(by_tag.values())))
        limit = LIMIT_PX * width / 1280
        if not (np.isfinite(score) and limit > 0):   # a NaN is never over the limit: it would count as aligned
            raise ValueError("invalid corners or image width")
        return self._update(stamp, int(score > limit), median_px=score, limit_px=limit, tags_px=by_tag)

    def depth(self, stamp, delta_mm):
        if not np.isfinite(delta_mm):
            raise ValueError("invalid depth")
        direction = int(delta_mm > DEPTH_LIMIT_MM) - int(delta_mm < -DEPTH_LIMIT_MM)
        return self._update(stamp, direction, delta_mm=delta_mm, limit_mm=DEPTH_LIMIT_MM)

    def summary(self, status):
        return {"status": status, "alert": self.alert, "last": self.last, "count": self.count}


def palette_ids(inventory) -> tuple:
    """The fitted palette's own tag, or none where no palette is fitted."""
    from tatbot_motion import station

    try:
        return tuple(inventory.target(station.palette_target(station.fitted_palette_urdf(repo_root()))).ids)
    except (OSError, ValueError, KeyError):
        return ()


class Watch:
    def __init__(self, config, arm):
        from fiducials import load_inventory
        from fiducials.detector import DetectorConfig, FiducialDetector
        from tatbot_motion import Kinematics

        self.run = Path(config["flight_path"])
        self.path = stack.registration_path(config, arm)
        self.kin = Kinematics((self.run / "robot_description.urdf").read_text(), arm)
        self.transform = np.linalg.inv(self.kin.frame(np.zeros(self.kin.n), names.WORLD))
        inventory = load_inventory(repo_root() / "config/fiducials.json")
        target = register.wrist_target(repo_root(), arm)
        self.target = inventory.target(target)
        self.inventory = inventory
        self.palette, self.palette_ids = None, palette_ids(inventory)
        self.detector = FiducialDetector.from_inventory(
            inventory, DetectorConfig(min_side_px=8., refinement="edges", cell_margin=0.30))
        self.history = deque(maxlen=120)
        self.info = {}
        self.reset()
        self.digest = self.previous = None

    def reset(self):
        self.evidence, self.installed, self.depth = Evidence(), Evidence(), Evidence()
        self.hub, self.center = None, None
        self.reference = "installed"
        self.depth_reason = "no reference"

    def references(self, record):
        from tatbot_bridge import station

        try:
            self.hub, self.reference = drift_reference.hub(record, self.kin, self.target, repo_root())
        except Exception as error:
            self.reference = f"installed ({str(error)[:100]})"
        try:
            self.identity = station.installed_identity(repo_root())
            self.center = drift_reference.height(record, self.identity)
        except Exception as error:
            self.depth_reason = str(error)[:100]

    def validate(self, stamp):
        raw = self.path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != self.digest:
            self.reset()
            self.digest = digest
        record = json.loads(raw)
        if record["arm"] != self.kin.arm or not np.allclose(self.transform, record["world_from_arm_base"], atol=1e-7):
            raise ValueError("registration differs from running stack")
        if self.info.get("stamp_ns") != stamp or not self.info.get("calibration_id"):
            raise ValueError("missing exposure optics")
        if self.info["calibration_id"] != record["calibration_id"]:
            raise ValueError("camera calibration changed")
        if self.reference == "installed":
            self.references(record)

    def check_depth(self, stamp, depth, seen):
        if self.center is None:
            return self.depth_reason
        if depth is None or timestamp(depth) != stamp:
            return "no matched depth"
        try:
            delta = drift_reference.depth_delta(self.info, depth, seen, self.inventory, self.identity,
                                                self.transform, self.center)
            return self.depth.depth(stamp, delta)
        except Exception as error:
            return str(error)[:160] or type(error).__name__

    def check(self, stamp, frame, depth=None):
        import cv2

        self.validate(stamp)
        intr = self.info["intrinsics"]
        image = cv2.imdecode(np.frombuffer(frame.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (intr["height"], intr["width"]) or frame.header.frame_id != names.WORLD:
            raise ValueError("image geometry changed")
        seen = self.detector.detect(capture.COLOR, image, stamp)
        self.palette = moved.palette_seen(seen, self.palette_ids, stamp, intr["width"])   # also as the arm moves
        self.depth_status = self.check_depth(stamp, depth, seen)
        q = still_joints(self.history, stamp)
        tags = {int(d.tag_id): d.corners_px for d in seen}
        optics = capture.k_dist(intr)
        scores = errors(self.kin, self.target, self.transform, q, tags, *optics)
        self.installed_status = self.installed.observe(stamp, scores, intr["width"])
        if self.hub is not None:
            scores = errors(self.kin, self.target, self.hub, q, tags, *optics)
        return self.evidence.observe(stamp, scores, intr["width"])

    def report(self, stamp, frame, depth=None):
        self.depth_status = self.installed_status = self.palette = None
        try:
            if frame is None or not 0 <= time.time_ns() - stamp < 2 * SECOND:
                raise ValueError("no fresh image")
            status = self.check(stamp, frame, depth)
        except Exception as error:
            status = str(error)[:160] or type(error).__name__
        alert = self.evidence.alert or self.depth.alert
        row = {**self.evidence.summary(status), "arm": self.kin.arm, "run": self.run.name,
               "updated_ns": time.time_ns(), "registration": self.digest, "reference": self.reference,
               "alert": alert, "wrist_alert": self.evidence.alert, "palette": self.palette,
               "installed": self.installed.summary(self.installed_status or status),
               "depth": self.depth.summary(self.depth_status or status)}
        line = json.dumps(row, allow_nan=False) + "\n"
        dest = repo_root().parent / "registration-watch.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(line)
        tmp.replace(dest)
        with (self.run / "registration-watch.jsonl").open("a") as log:
            log.write(line)
        if self.previous != alert:
            print(f"registration watch: {'MISALIGNED' if alert else 'monitoring'} {line}", flush=True)
            self.previous = alert


def timestamp(msg):
    return msg.header.stamp.sec * SECOND + msg.header.stamp.nanosec


def take_pair(images, depths):
    """Depth encoding follows JPEG. Bound the wait from receipt, independently of the joint bracket."""
    if not images:
        return None
    frame, received = images[0]
    stamp = timestamp(frame)
    if time.time_ns() - stamp < WINDOW_NS:
        return None
    depth = next((d for d in depths if timestamp(d) == stamp), None)
    if depth is None and time.monotonic() - received < .15:
        return None
    images.popleft()
    return stamp, frame, depth


def serve(node, reader, watch):
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage, JointState
    from std_msgs.msg import String
    from tatbot_bridge.overhead_log_node import LATCHED

    # Like arm_state, only take the newest joint sample; don't spin the 400 Hz subscription.
    sub = reader.create_subscription(JointState, names.JOINT_STATES_TOPIC, lambda _: None,
                                     QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    images = deque(maxlen=1)
    depths = deque(maxlen=2)
    last = time.monotonic()

    def tick():
        nonlocal last
        with sub.handle:
            taken = sub.handle.take_message(JointState, False)
        if taken:
            msg = taken[0]
            pos = dict(zip(msg.name, msg.position, strict=False))
            watch.history.append((timestamp(msg), [pos.get(j, np.nan) for j in watch.kin.joint_names]))
        if pair := take_pair(images, depths):
            watch.report(*pair)
        elif time.monotonic() - last > 2:
            watch.report(0, None)
        else:
            return
        last = time.monotonic()

    node.create_subscription(String, names.OVERHEAD_INFO_TOPIC,
                             lambda msg: setattr(watch, "info", json.loads(msg.data)), LATCHED)
    node.create_subscription(CompressedImage, names.OVERHEAD_IMAGE_TOPIC,
                             lambda msg: images.append((msg, time.monotonic())), 1)
    node.create_subscription(CompressedImage, names.OVERHEAD_WATCH_DEPTH_TOPIC, lambda msg: depths.append(msg), 1)
    node.create_timer(.025, tick)


def main():
    import rclpy

    capture._lib(repo_root())
    config = stack.load(sys.argv[1])
    watch = Watch(config, config["arms"][0])
    rclpy.init(args=[])
    node = rclpy.create_node("tatbot_registration_watch")
    reader = rclpy.create_node("tatbot_registration_joints", start_parameter_services=False)

    def spin():
        serve(node, reader, watch)
        rclpy.spin(node)

    run_until_stopped(spin, reader.destroy_node, node.destroy_node)


if __name__ == "__main__":
    main()
