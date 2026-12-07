"""`ros2 run tatbot_bridge arm_state`: each arm's state from the ROS graph onto the tatbot zenoh bus.

Reads /joint_states (the newest message at each publication, never a callback per message), /tatbot/safety and
tf, and publishes `tatbot.arm-state/1` on `tatbot/arm/<arm>/state`
(tatbot_bridge.arm_state) at stack.yaml `arm_state.hz`: the joints, every tf frame of the arm in `world` (in the
arm's base frame while no registration places it in the world), and the safety summary. It commands nothing and
subscribes to no command topic. A separate process from the bridge, which only reads the bus, and respawned by
the launch: a fault here never reaches the session. While the bus router is unreachable it retries every 2 s.
"""
from __future__ import annotations

import contextlib
import os
import sys

import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tatbot_description import names, repo_root, rest_positions
from tatbot_description.transforms import quat_matrix
from tatbot_interfaces.msg import SafetyState
from tf2_ros import Buffer, TransformException, TransformListener

from tatbot_bridge import arm_state, stack

BUS_RETRY_S = 2.0
FRAMES_EVERY_S = 5.0   # the arm's set of tf frames is the URDF's: listed again this often, not at every state


class ArmState(Node):
    def __init__(self):
        super().__init__(names.ARM_STATE_NODE)
        param = stack.string_parameters(self, ("config", "arms", "bus_endpoint"))
        self.stack = stack.load(param["config"])
        self.arms = stack.arms(param["arms"], self.stack)
        nodes = stack.fleet()
        mapping = nodes.load(repo_root())
        self.endpoint = param["bus_endpoint"] or nodes.bus_endpoint(mapping, address="lan")
        try:
            sha = (repo_root() / "REVISION").read_text().split()[0]
        except (OSError, IndexError):
            sha = ""
        self.producer = {"node": nodes.this_node(mapping), "pid": os.getpid(),
                         "run_id": os.environ.get("TATBOT_RUN_ID", ""), "sha": sha}
        self.joints, self.safety, self.seq = None, {}, 0
        self.rest = {arm: rest_positions(None, arm) for arm in self.arms}
        self.bus, self.publishers_, self.bus_error = None, {}, None
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        # /joint_states comes at the controller's 400 Hz and one state in forty is published. A callback per
        # message cost a quarter of a core in rclpy's executor alone (measured on the ros node, 2026-11-23), so the
        # subscription lives on a node nothing spins and the timer takes its newest message.
        self.reader = rclpy.create_node(f"{names.ARM_STATE_NODE}_joints", start_parameter_services=False,
                                        use_global_arguments=False)   # the launch's __node remap names the other
        self.joint_sub = self.reader.create_subscription(JointState, names.JOINT_STATES_TOPIC, lambda _msg: None,
                                                         QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.frames, self.frames_at = {}, {}
        self.create_subscription(SafetyState, names.SAFETY_TOPIC, self._on_safety, 10)
        hz = float((self.stack.get("arm_state") or {}).get("hz", 10))
        self.create_timer(1.0 / hz, self._publish)
        self.opener = self.create_timer(BUS_RETRY_S, self._open_bus)
        self._open_bus()

    def _open_bus(self):
        import zenoh

        try:
            bus = stack.open_bus(self.endpoint)
        except Exception as error:  # noqa: BLE001  (zenoh raises its own ZError)
            if str(error) != self.bus_error:
                self.get_logger().warning(f"tatbot bus {self.endpoint} unreachable ({error}); retrying every "
                                          f"{BUS_RETRY_S:.0f} s")
                self.bus_error = str(error)
            return
        self.opener.cancel()
        # A state is replaced by the next one: drop under congestion, never queue behind a slow link.
        self.publishers_ = {arm: bus.declare_publisher(arm_state.topic(arm),
                                                       congestion_control=zenoh.CongestionControl.DROP,
                                                       priority=zenoh.Priority.DATA_LOW, express=True)
                            for arm in self.arms}
        self.bus = bus
        self.get_logger().info(f"arm state: {', '.join(arm_state.topic(arm) for arm in self.arms)} on {self.endpoint}")

    def _take_joints(self):
        """The newest JointState waiting on the unspun subscription, if any: the last one stands otherwise."""
        with self.joint_sub.handle:
            while (taken := self.joint_sub.handle.take_message(JointState, False)) is not None:
                self.joints = taken[0]

    def _frames(self, arm: str) -> dict:
        now = self.get_clock().now().nanoseconds / 1e9
        if not self.frames.get(arm) or now - self.frames_at.get(arm, 0.0) >= FRAMES_EVERY_S:
            self.frames[arm] = arm_state.arm_frames(self.buffer.all_frames_as_yaml(), arm)
            self.frames_at[arm] = now
        return self.frames[arm]

    def _on_safety(self, msg: SafetyState):
        self.safety[msg.arm] = msg

    def _links(self, arm: str) -> tuple[list[dict], str]:
        """The arm's frames in the world, or in its base frame while tf does not join the two."""
        frames = self._frames(arm)
        for parent in (names.WORLD, names.base_frame(arm)):
            links = []
            for frame, tf_parent in frames.items():
                try:
                    t = self.buffer.lookup_transform(parent, frame, Time()).transform
                except TransformException:
                    continue
                pose = quat_matrix([t.translation.x, t.translation.y, t.translation.z],
                                   [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])
                links.append({"frame": frame, "parent": tf_parent, "pose": pose})
            if links:
                return links, parent
        return [], names.WORLD

    def _publish(self):
        self._take_joints()
        msg = self.joints
        if msg is None or self.bus is None:
            return
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        for arm in self.arms:
            joints = arm_state.arm_joints(msg.name, msg.position, msg.velocity, names.joint_names(arm),
                                          self.rest[arm])
            if joints is None:
                continue
            links, parent = self._links(arm)
            body = arm_state.payload(arm, joints, links, parent, arm_state.safety_summary(self.safety.get(arm)))
            self.publishers_[arm].put(arm_state.message(body, self.producer, self.seq, stamp_ns))
        self.seq += 1

    def close(self):
        if self.bus is not None:
            for publisher in self.publishers_.values():
                publisher.undeclare()
            self.bus.close()


def main(argv=None) -> int:
    rclpy.init(args=argv if argv is not None else sys.argv)
    node = ArmState()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.close()
        node.reader.destroy_node()
        node.destroy_node()
        with contextlib.suppress(Exception):   # a signal has already shut the context down: rcl says so by raising
            rclpy.try_shutdown()
    return 0
