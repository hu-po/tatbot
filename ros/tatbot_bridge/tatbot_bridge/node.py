"""`ros2 run tatbot_bridge bridge`: overhead constellation, head, body, and EE tracking from zenoh into ROS.

page_source constellation: subscribes to tatbot/tracking/constellation/overhead (`tatbot.overhead-corners/1`),
transforms 3D corners into the registered arm's base frame, and publishes `/tatbot/constellation_overhead`.
For each registered arm it also subscribes to `tatbot/tracking/ee/<arm>` and `tatbot/tracking/head` and
publishes `/tatbot/ee/<arm>` and `/tatbot/head`.
page_source fixed: stack.yaml `page.fixed.<arm>` as a static tf `<arm>/base_link -> page/fixed_<arm>`
and a `Page(SOURCE_FIXED)` per arm at 1 Hz on `/tatbot/page`.

An empty config selects the default stack.yaml. Empty page_source and arms take their values from that file.
An empty bus_endpoint uses the bus router's LAN endpoint from config/nodes.json.
"""
from __future__ import annotations

import collections
import json
import sys
import threading

import numpy as np
import rclpy
import rclpy.executors
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tatbot_description import names
from tatbot_description.transforms import matrix_quat, rpy_matrix
from tatbot_interfaces.msg import Page
from tf2_ros import StaticTransformBroadcaster

from tatbot_bridge import body, constellation, head, stack

PAGE_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
BUS_RETRY_S = 2.0


def stamp(ns: int) -> Time:
    return Time(sec=int(ns // 1_000_000_000), nanosec=int(ns % 1_000_000_000))


def transform(parent: str, child: str, matrix, when: Time) -> TransformStamped:
    msg = TransformStamped()
    msg.header.stamp, msg.header.frame_id, msg.child_frame_id = when, parent, child
    t = msg.transform
    t.translation.x, t.translation.y, t.translation.z = (float(v) for v in matrix[:3, 3])
    t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w = matrix_quat(matrix[:3, :3])
    return msg


def _pose_stamped(parent: str, matrix, when: Time, translation_sigma_m: float = 0.0,
                  rotation_sigma_rad: float = 0.0) -> PoseWithCovarianceStamped:
    msg = PoseWithCovarianceStamped()
    msg.header.stamp, msg.header.frame_id = when, parent
    p = msg.pose.pose
    p.position.x, p.position.y, p.position.z = (float(v) for v in matrix[:3, 3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = matrix_quat(matrix[:3, :3])
    msg.pose.covariance = stack.covariance(translation_sigma_m, rotation_sigma_rad)
    return msg


def page_msg(*, pattern_id, parent, matrix, when, source) -> Page:
    return Page(pattern_id=pattern_id, source=source, pose=_pose_stamped(parent, matrix, when))


class Bridge(Node):
    def __init__(self):
        super().__init__(names.BRIDGE_NODE)
        param = stack.string_parameters(self, ("config", "page_source", "arms", "bus_endpoint"))
        self.stack = stack.load(param["config"])
        cfg = self.stack["page"]
        self.source = param["page_source"] or cfg["source"]
        self.arms = stack.arms(param["arms"], self.stack)
        self.pub = self.create_publisher(Page, names.PAGE_TOPIC, PAGE_QOS)
        self.bus = self.constellation_sub = self.constellation_pub = None
        self.registrations = {}
        if self.source == "fixed":
            self._start_fixed(cfg)
        elif self.source == "constellation":
            self._start_constellation(param["bus_endpoint"] or stack.bus_endpoint())
        else:
            raise ValueError(f"unsupported page.source {self.source!r}")

    # --- fixed ------------------------------------------------------------------------------
    def _start_fixed(self, cfg):
        self.static = StaticTransformBroadcaster(self)
        self.fixed = {}
        for arm in self.arms:
            nominal = cfg["fixed"][arm]
            self.fixed[arm] = rpy_matrix(nominal["xyz"], nominal.get("rpy", [0, 0, 0]))
        now = self.get_clock().now().to_msg()
        self.static.sendTransform([transform(names.base_frame(a), names.page_frame(names.fixed_pattern_id(a)), m, now)
                                   for a, m in self.fixed.items()])
        self.create_timer(1.0, self._publish_fixed)
        self._publish_fixed()
        self.get_logger().info(f"page source fixed: {', '.join(names.page_frame(names.fixed_pattern_id(a)) for a in self.fixed)}")

    def _publish_fixed(self):
        now = self.get_clock().now().to_msg()
        for arm, matrix in self.fixed.items():
            self.pub.publish(page_msg(pattern_id=names.fixed_pattern_id(arm), parent=names.base_frame(arm),
                                      matrix=matrix, when=now, source=Page.SOURCE_FIXED))

    # --- constellation ----------------------------------------------------------------------
    def _init_bus_common(self, endpoint):
        self.lock = threading.Lock()
        self.registrations = {a: stack.world_from_arm_base(self.stack, a) for a in self.arms}
        self.endpoint, self.bus_error = endpoint, None
        self.ee_pubs = {a: self.create_publisher(PoseWithCovarianceStamped, names.ee_topic(a), 10) for a in self.arms}
        self.ee_samples = collections.deque(maxlen=64)
        self.ee_subs = []
        self.head_pub = self.create_publisher(PoseWithCovarianceStamped, names.HEAD_TOPIC, 10)
        self.head_samples = collections.deque(maxlen=64)
        self.head_sub = None
        self.body_turns, self.body_sub = collections.deque(maxlen=16), None
        self.constellation_samples = collections.deque(maxlen=64)
        self.create_timer(0.02, self._drain)
        self.opener = self.create_timer(BUS_RETRY_S, self._open_bus)

    def _start_constellation(self, endpoint):
        self.constellation_pub = self.create_publisher(String, names.CONSTELLATION_OVERHEAD_TOPIC, 10)
        self._init_bus_common(endpoint)
        self._open_bus()

    def _open_bus(self):
        """Open the bus session; while its router is unreachable, retry every BUS_RETRY_S and log once."""
        try:
            bus = stack.open_bus(self.endpoint)
        except Exception as error:  # noqa: BLE001  (zenoh raises its own ZError)
            if str(error) != self.bus_error:
                self.get_logger().warning(f"tatbot bus {self.endpoint} unreachable ({error}); retrying every "
                                          f"{BUS_RETRY_S:.0f} s")
                self.bus_error = str(error)
            return
        self.opener.cancel()
        self.bus = bus
        self.ee_subs = [bus.declare_subscriber(f"tatbot/tracking/ee/{arm}", lambda smp, arm=arm: self._on_ee(arm, smp))
                        for arm in self.arms if self.registrations.get(arm) is not None]
        self.head_sub = bus.declare_subscriber(head.TOPIC, self._on_head)
        if stack.body_mode(self.stack) != "off":
            self.body_sub = bus.declare_subscriber(body.TOPIC, self._on_body)
        self.constellation_sub = bus.declare_subscriber(constellation.TOPIC, self._on_constellation)
        self.get_logger().info(f"page source constellation: {constellation.TOPIC} on {self.endpoint} -> "
                               f"{names.CONSTELLATION_OVERHEAD_TOPIC}")

    def _on_constellation(self, sample):  # zenoh's thread: only queue
        with self.lock:
            self.constellation_samples.append(sample.payload.to_bytes())

    def _on_body(self, sample):  # zenoh's thread: a compact copy of the turn, nothing else
        turn = body.parse(sample.payload.to_bytes())
        if turn is not None:
            with self.lock:
                self.body_turns.append(turn)

    def _recent_body_turns(self) -> list[dict]:
        if self.body_sub is None:
            return []
        with self.lock:
            turns = list(self.body_turns)
        return body.recent(turns, self.get_clock().now().nanoseconds)

    def _on_ee(self, arm, sample):  # zenoh's thread: only queue
        with self.lock:
            self.ee_samples.append((arm, sample.payload.to_bytes()))

    def _on_head(self, sample):  # zenoh's thread: only queue
        with self.lock:
            self.head_samples.append(sample.payload.to_bytes())

    def _drain_head(self, batch):
        """Read-only head-pose samples (`tatbot.head-pose/1`) -> /tatbot/head in the registered arm's base frame."""
        arm = next((a for a in self.arms if self.registrations.get(a) is not None), None)
        frame = names.base_frame(arm) if arm is not None else names.WORLD
        for data in batch:
            parsed = head.parse(data)
            if parsed is None:
                continue
            pose = (head.base_from_head(self.registrations[arm], parsed["world_from_head"])
                    if arm is not None else parsed["world_from_head"])
            self.head_pub.publish(_pose_stamped(frame, pose, stamp(parsed["stamp_ns"]),
                                                parsed["translation_sigma_m"], parsed["rotation_sigma_rad"]))

    def _drain_ee(self, batch):
        """EE fiducial estimates (trackd tatbot.tracking-pose/1, status measured) -> the arm's base frame."""
        for arm, data in batch:
            try:
                est = json.loads(data)["payload"]["estimate"]
            except (ValueError, KeyError, TypeError):
                continue
            if est.get("status") != "measured" or est.get("world_from_ee") is None:
                continue
            bfe = np.linalg.inv(self.registrations[arm]) @ np.asarray(est["world_from_ee"], dtype=float)
            sigma_m = float(est.get("translation_sigma_mm") or 3.0) * 1e-3
            self.ee_pubs[arm].publish(_pose_stamped(names.base_frame(arm), bfe, stamp(int(est["timestamp_ns"])), sigma_m))

    def _drain_constellation(self, batch):
        """Overhead constellation corners (`tatbot.overhead-corners/1`) -> /tatbot/constellation_overhead."""
        if self.constellation_pub is None:
            return
        arm = next((a for a in self.arms if self.registrations.get(a) is not None), None)
        frame = names.base_frame(arm) if arm is not None else names.WORLD
        body_turns = self._recent_body_turns() or None
        for data in batch:
            parsed = constellation.parse(data)
            if parsed is None:
                continue
            corners = (constellation.base_from_world_corners(self.registrations[arm], parsed["corners_world"])
                       if arm is not None and parsed["corners_world"] else parsed["corners_world"])
            self.constellation_pub.publish(String(data=constellation.encode_ros_payload(
                parsed, frame=frame, corners=corners, body_turns=body_turns)))

    def _drain(self):
        with self.lock:
            constellations, self.constellation_samples = list(self.constellation_samples), collections.deque(maxlen=64)
            ee, self.ee_samples = list(self.ee_samples), collections.deque(maxlen=64)
            heads, self.head_samples = list(self.head_samples), collections.deque(maxlen=64)
        self._drain_ee(ee)
        self._drain_head(heads)
        self._drain_constellation(constellations)

    def close(self):
        if self.bus is not None:
            if self.constellation_sub is not None:
                self.constellation_sub.undeclare()
            for sub in self.ee_subs:
                sub.undeclare()
            if self.head_sub is not None:
                self.head_sub.undeclare()
            if self.body_sub is not None:
                self.body_sub.undeclare()
            self.bus.close()


def main(argv=None) -> int:
    rclpy.init(args=argv if argv is not None else sys.argv)
    node = Bridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0
