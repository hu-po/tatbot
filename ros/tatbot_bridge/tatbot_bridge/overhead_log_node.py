"""`ros2 run tatbot_bridge overhead_log`: the overhead D555's picture on the ROS graph at a low rate, for the bags.

Until now a draw kept only what the overhead camera's consumers made of it (constellation corners, poses), so a
tracking change could not be replayed on the frames it would have seen. This node asks the camera's owner for one
capture every 1/`hz` s over the tatbot bus (tatbot_bridge.capture, the query `tatbot ros station` and the page
set-up already use) and publishes:

  names.OVERHEAD_IMAGE_TOPIC  sensor_msgs/CompressedImage, format "jpeg": the colour picture, stamped at its
                              exposure, in the camera's colour optical frame (`world`)
  names.OVERHEAD_DEPTH_TOPIC  sensor_msgs/CompressedImage, format "16UC1; png": the aligned depth along the colour
                              lens's axis (capture's depth_m) in DEPTH_UNIT_M, every `depth_every_s`
  names.OVERHEAD_WATCH_DEPTH_TOPIC  the same depth encoding at colour rate for the observer, outside the bags
  names.OVERHEAD_INFO_TOPIC   std_msgs/String JSON, latched: the colour intrinsics and the depth units, sent when
                              each colour exposure is published

Every draw and touch bag records them (names.bag_topics), so they are kept for the same 14 days as the rest of a
run's media. Also used for advisory registration monitoring. A capture that fails is retried at
the next tick and its reason logged once; with no camera (a mock stack) the node idles. stack.yaml `overhead_log`:
`hz` (0 = off), `depth_every_s` (0 = no depth), `jpeg_quality`.
"""
from __future__ import annotations

import json
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from tatbot_description import names, repo_root
from tatbot_description.lifecycle import run_until_stopped

from tatbot_bridge import capture, stack

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
DEFAULTS = {"hz": 1.0, "depth_every_s": 10.0, "jpeg_quality": 85}
STOP_S = 4.0            # the longest a capture under way at the stop is waited for
RETRY_S = 10.0          # with no camera owner answering, ask this often
DEPTH_UNIT_M = 1e-4     # up to 6.5 m. In the camera's own millimetres, half a millimetre between its two axes rounds away


def settings(stack_yaml: dict) -> dict:
    """stack.yaml `overhead_log` over the defaults."""
    out = {**DEFAULTS, **(stack_yaml.get("overhead_log") or {})}
    return {"hz": float(out["hz"]), "depth_every_s": float(out["depth_every_s"]),
            "jpeg_quality": int(out["jpeg_quality"])}


def info_record(metadata: dict, depth_metadata: dict | None) -> dict:
    """What a replay needs to measure from the frames: the colour optics and the depth's units."""
    record = {"schema": "tatbot.overhead-info/1", "frame_id": names.WORLD,
              "calibration_id": metadata.get("calibration_id"), "intrinsics": capture.intrinsics_of(metadata)}
    if depth_metadata is not None:
        record["depth_units_m"] = DEPTH_UNIT_M
    return record


def compressed(data: bytes, fmt: str, stamp_ns: int) -> CompressedImage:
    msg = CompressedImage(format=fmt, data=data)
    msg.header.frame_id = names.WORLD
    msg.header.stamp.sec, msg.header.stamp.nanosec = int(stamp_ns // 1_000_000_000), int(stamp_ns % 1_000_000_000)
    return msg


class OverheadLog(Node):
    def __init__(self):
        super().__init__(names.OVERHEAD_LOG_NODE)
        param = stack.string_parameters(self, ("config",))
        self.cfg = settings(stack.load(param["config"]))
        self.pub_image = self.create_publisher(CompressedImage, names.OVERHEAD_IMAGE_TOPIC, 2)
        self.pub_depth = self.create_publisher(CompressedImage, names.OVERHEAD_DEPTH_TOPIC, 2)
        self.pub_watch = self.create_publisher(CompressedImage, names.OVERHEAD_WATCH_DEPTH_TOPIC, 1)
        self.pub_info = self.create_publisher(String, names.OVERHEAD_INFO_TOPIC, LATCHED)
        self.info, self.error, self.depth_at = None, None, 0.0
        self.stop, self.thread = threading.Event(), None
        if self.cfg["hz"] > 0:
            self.thread = threading.Thread(target=self._run, name="overhead-log", daemon=True)
            self.thread.start()
            self.get_logger().info(f"overhead log: a frame every {1 / self.cfg['hz']:g} s, depth every "
                                   f"{self.cfg['depth_every_s']:g} s")

    def _say_once(self, error: str) -> None:
        if error != self.error:
            self.get_logger().warning(f"overhead log: {error} (logged once; retrying)")
            self.error = error

    def _run(self) -> None:
        camera = None
        period = 1.0 / self.cfg["hz"]
        while not self.stop.is_set():
            started = time.monotonic()
            try:
                camera = camera or capture.Camera(repo_root())
                self._publish(camera.capture(time.time_ns() - 500_000_000, timeout_s=max(2.0, period)))
                self.error = None
            except Exception as error:   # display and recording only: a missing frame is skipped, never raised
                self._say_once(repr(error))
                if camera is None:
                    self.stop.wait(RETRY_S)
                    continue
            self.stop.wait(max(0.0, period - (time.monotonic() - started)))
        if camera is not None:
            camera.close()

    def _publish(self, shot: dict) -> None:
        import cv2

        stamp_ns = shot["stamp_ns"]
        info = info_record(shot["metadata"], shot["depth_metadata"])
        info["stamp_ns"] = int(stamp_ns)
        if info != self.info:
            self.info = info
            self.pub_info.publish(String(data=json.dumps(info, separators=(",", ":"))))
        ok, jpeg = cv2.imencode(".jpg", shot["image"], [int(cv2.IMWRITE_JPEG_QUALITY), self.cfg["jpeg_quality"]])
        if ok:
            self.pub_image.publish(compressed(jpeg.tobytes(), "jpeg", stamp_ns))
        every = self.cfg["depth_every_s"]
        due = time.monotonic() - self.depth_at >= every
        watching = self.pub_watch.get_subscription_count() > 0
        if every > 0 and shot["depth_m"] is not None and (due or watching):
            raw = (shot["depth_m"] / DEPTH_UNIT_M).round()
            raw[raw > 65535] = 0   # farther than 16 bits say: no reading, not a wall at 6.5 m
            ok, png = cv2.imencode(".png", raw.astype("uint16"))
            if ok:
                msg = compressed(png.tobytes(), "16UC1; png", stamp_ns)
                if due:
                    self.depth_at = time.monotonic()
                    self.pub_depth.publish(msg)
                if watching:
                    self.pub_watch.publish(msg)

    def destroy_node(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(STOP_S)       # a thread still in the bus when Python ends aborts the process
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = OverheadLog()
    run_until_stopped(lambda: rclpy.spin(node), node.destroy_node)


if __name__ == "__main__":
    main()
