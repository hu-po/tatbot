"""The installed bridge program over ROS and the bus."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from tatbot_description import names

_DOMAIN_COUNTER = 0


def _next_domain_id() -> int:
    global _DOMAIN_COUNTER
    _DOMAIN_COUNTER += 1
    # Stay in 180..229 so parallel pytest-xdist workers do not collide with keypad/session tests.
    return 180 + ((os.getpid() * 7 + _DOMAIN_COUNTER) % 50)


def _bridge_binary() -> Path:
    from ament_index_python.packages import get_package_prefix

    path = Path(get_package_prefix("tatbot_bridge")) / "lib" / "tatbot_bridge" / "bridge"
    assert path.is_file() and os.access(path, os.X_OK), f"missing installed bridge binary: {path}"
    assert path.read_bytes()[:4] == b"\x7fELF", f"expected native ELF bridge binary: {path}"
    return path


@pytest.fixture
def isolated_ros(monkeypatch, tmp_path):
    pytest.importorskip("rclpy")
    domain = _next_domain_id()
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    monkeypatch.setenv("ROS_DOMAIN_ID", str(domain))
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path / "ros-logs"))
    return {
        **os.environ,
        "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
        "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
        "ROS_DOMAIN_ID": str(domain),
        "ROS_LOG_DIR": str(tmp_path / "ros-logs"),
    }


@contextmanager
def _ros_observer(name: str, *, use_sim_time: bool = False):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter

    context = rclpy.context.Context()
    rclpy.init(args=[], context=context)
    params = [Parameter("use_sim_time", value=True)] if use_sim_time else []
    node = rclpy.create_node(name, context=context, parameter_overrides=params)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    try:
        yield node, executor
    finally:
        executor.shutdown()
        node.destroy_node()
        context.shutdown()


@contextmanager
def _spawn_bridge(args: list[str], env: dict[str, str], log_path: Path):
    binary = _bridge_binary()
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [str(binary), *args],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield proc, binary
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def _tracking_peer(zenoh, endpoint):
    cfg = zenoh.Config()
    for name, value in (("mode", "peer"), ("listen/endpoints", [endpoint]),
                        ("scouting/multicast/enabled", False), ("scouting/gossip/enabled", False)):
        cfg.insert_json5(name, json.dumps(value))
    return zenoh.open(cfg)


@pytest.fixture
def tracking_zenoh():
    from ament_index_python.packages import PackageNotFoundError, get_package_prefix

    try:
        get_package_prefix("zenoh_cpp_vendor")
    except PackageNotFoundError:
        pytest.skip("native Zenoh vendor unavailable")
    return pytest.importorskip("zenoh")


def _world_envelope(page, registration):
    """Invert the bridge's coordinate change for a recorded ROS output, retaining both original clocks."""
    def world(points):
        return (np.asarray(points) @ registration[:3, :3].T + registration[:3, 3]).tolist()

    payload = {"source": page["source"], "capture_ns": page["capture_ns"], "sigma_m": page["sigma_m"],
               "frame": "world", "motion_authority": False,
               "corners_world": {key: world(corners) for key, corners in page["corners"].items()}}
    if page.get("curved"):
        payload["curved"] = {key: {"corners_world": world(corners)} for key, corners in page["curved"].items()}
    return json.dumps({"schema": page["schema"], "stamp": {"wall_ns": page["stamp_ns"]}, "payload": payload},
                      allow_nan=False)


def _check_observation(actual, expected, index):
    # Body turns are a different stream, selected relative to the live ROS clock.
    for field in ("schema", "source", "frame", "stamp_ns", "capture_ns", "sigma_m"):
        if actual[field] != expected[field] or (field.endswith("_ns") and type(actual[field]) is not int):
            pytest.fail(f"observation {index} changed {field}")
    for field in ("corners", "curved"):
        received = actual.get(field, {})
        reference = expected.get(field, {})
        if received.keys() != reference.keys():
            pytest.fail(f"observation {index} changed {field} identities")
        for key, points in reference.items():
            if np.shape(received[key]) != (4, 3) or not np.allclose(received[key], points, atol=1e-12, rtol=0):
                pytest.fail(f"observation {index} changed {field} geometry")


def _replay_pages(peer, proc, spin, received, pages, registration):
    key = "tatbot/tracking/constellation/overhead"
    # Establish both subscriptions with a separate sentinel. Never retransmit a recorded row.
    stamps = {p["stamp_ns"] for p in pages}
    probe_stamp = next(n for n in range(1, len(stamps) + 2) if n not in stamps)
    ready = dict(pages[0], stamp_ns=probe_stamp, source="lost", corners={}, curved={})
    deadline = time.monotonic() + 12
    while not received:
        assert proc.poll() is None and time.monotonic() < deadline, "no response to replay probe"
        peer.put(key, _world_envelope(ready, registration))
        spin.spin_once(timeout_sec=.1)
    received.clear()
    # Pace playback below the publisher's depth of 10 without sleeping through gaps in recordings.
    for start in range(0, len(pages), 6):
        batch = pages[start:start + 6]
        for page in batch:
            peer.put(key, _world_envelope(page, registration))
        deadline = time.monotonic() + 5
        for index, expected in enumerate(batch, start):
            while True:
                assert proc.poll() is None and time.monotonic() < deadline, f"missing observation {index}"
                if not received:
                    spin.spin_once(timeout_sec=.1)
                    continue
                observation = received.pop(0)
                if observation["stamp_ns"] != probe_stamp:
                    break
            _check_observation(observation, expected, index)


def test_the_observers_poses_reach_ros(isolated_ros, tmp_path, tracking_zenoh):
    """The messages posed and headd publish (their own tests hold them to these files) and trackd's end effector, as
    the session gets them: a head and an end effector in the arm's base, and a body in its page message, in world mm."""
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from std_msgs.msg import String
    from tatbot_description import repo_root

    body, head = (json.loads((repo_root()/"scripts/tests/fixtures"/name).read_text())
                  for name in ("body_pose_v2.json", "head_pose_v1.json"))
    registration = np.array([[0., 0., 1., .25], [1., 0., 0., -.1], [0., 1., 0., .125], [0., 0., 0., 1.]])
    (tmp_path / "reg.json").write_text(json.dumps({"world_from_arm_base": registration.tolist()}))
    config = tmp_path / "stack.yaml"
    config.write_text("arms: [xarm]\npage: {source: constellation, body: {mode: log}}\nregistration: {xarm: reg.json}\n")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        endpoint = f"tcp/127.0.0.1:{sock.getsockname()[1]}"
    isolated_ros.update(TATBOT_BUS_CREDENTIALS="")
    args = ["--ros-args", "-p", f"config:={config}", "-p", f"bus_endpoint:={endpoint}"]
    world_from_ee = np.block([[np.eye(3), np.array([[.4], [.1], [.6]])], [np.zeros((1, 3)), np.ones((1, 1))]])
    with _tracking_peer(tracking_zenoh, endpoint) as peer, _ros_observer("pose_observer") as (obs, spin):
        got = {}
        for kind, topic in ((String, names.CONSTELLATION_OVERHEAD_TOPIC),
                            (PoseWithCovarianceStamped, names.HEAD_TOPIC),
                            (PoseWithCovarianceStamped, names.ee_topic("xarm"))):
            obs.create_subscription(kind, topic, lambda msg, topic=topic: got.update({topic: msg}), 10)
        with _spawn_bridge(args, isolated_ros, tmp_path / "poses.log") as (proc, _):
            deadline = time.monotonic() + 12
            while len(got) < 3 or "body" not in json.loads(got[names.CONSTELLATION_OVERHEAD_TOPIC].data):
                assert proc.poll() is None and time.monotonic() < deadline, f"only {sorted(got)}"
                now = time.time_ns()
                body["stamp"]["wall_ns"] = head["stamp"]["wall_ns"] = now
                peer.put("tatbot/tracking/body/overhead", json.dumps(body))
                peer.put("tatbot/tracking/head/overhead", json.dumps(head))
                peer.put("tatbot/tracking/ee/xarm", json.dumps({"payload": {"estimate": {
                    "status": "measured", "timestamp_ns": now, "world_from_ee": world_from_ee.tolist(),
                    "translation_sigma_mm": 2.}}}))
                peer.put("tatbot/tracking/constellation/overhead", _world_envelope(
                    {"schema": "tatbot.overhead-corners/1", "stamp_ns": now, "capture_ns": now, "source": "lost",
                     "sigma_m": .0012, "corners": {}}, registration))
                spin.spin_once(timeout_sec=.1)
    for topic, world, sigma in ((names.HEAD_TOPIC, head["payload"]["world_from_head"], .0012),
                                (names.ee_topic("xarm"), world_from_ee, .002)):
        at, pose = got[topic], np.linalg.inv(registration) @ np.asarray(world)
        assert at.header.frame_id == "xarm/base_link" and at.pose.covariance[0] == pytest.approx(sigma**2)
        p = at.pose.pose.position
        np.testing.assert_allclose([p.x, p.y, p.z], pose[:3, 3], atol=1e-12)
    turn = json.loads(got[names.CONSTELLATION_OVERHEAD_TOPIC].data)["body"]["turns"][-1]
    payload = body["payload"]
    seen = [n for n, visible in zip(payload["joint_names"], payload["visible"], strict=True) if visible]
    arm = payload["joint_names"].index("LeftForeArm")
    assert turn["bones"]["LeftForeArm"] == pytest.approx([*np.round(np.array(payload["joints_m"][arm])*1000, 1),
                                                          int(payload["visible"][arm])])
    assert len(turn["bones"]) == 24 and set(turn["joints"]) <= set(seen)


def test_installed_constellation_replay(isolated_ros, tmp_path, tracking_zenoh):
    """Use a synthetic sequence in CI. TATBOT_BRIDGE_REPLAY may point to local ROS JSONL or {msg: ...} rows."""
    from std_msgs.msg import String

    path = Path(os.environ.get("TATBOT_BRIDGE_REPLAY", Path(__file__).parent / "fixtures/constellation_replay.jsonl"))
    with path.open() as stream:
        pages = [row.get("msg", row) for row in map(json.loads, stream)]
    states = [p["source"] for p in pages]
    first_loss = states.index("lost", states.index("measured") + 1)
    assert "measured" in states[first_loss + 1:], "replay must include recovery"
    registration = np.array([[0., 0., 1., .25], [1., 0., 0., -.1], [0., 1., 0., .125], [0., 0., 0., 1.]])
    (tmp_path / "reg.json").write_text(json.dumps({"world_from_arm_base": registration.tolist()}))
    config = tmp_path / "stack.yaml"
    config.write_text("arms: [xarm]\npage: {source: constellation}\nregistration: {xarm: reg.json}\n")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        endpoint = f"tcp/127.0.0.1:{sock.getsockname()[1]}"
    isolated_ros.update(TATBOT_BUS_CREDENTIALS="")
    args = ["--ros-args", "-p", f"config:={config}", "-p", f"bus_endpoint:={endpoint}"]
    with _tracking_peer(tracking_zenoh, endpoint) as peer, _ros_observer("replay_observer") as (obs, spin):
        received = []
        obs.create_subscription(String, names.CONSTELLATION_OVERHEAD_TOPIC,
                                lambda msg: received.append(json.loads(msg.data)), 10)
        with _spawn_bridge(args, isolated_ros, tmp_path / "replay.log") as (proc, _):
            _replay_pages(peer, proc, spin, received, pages, registration)
            assert "libpython" not in Path(f"/proc/{proc.pid}/maps").read_text()
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=10) == 0
