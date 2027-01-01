"""The installed keypad takes the station relay's actual datagrams on an isolated ROS graph."""
import importlib.util
import os
import socket
import subprocess
import time
from pathlib import Path

import pytest
from tatbot_description import names


def station_relay():
    script = Path(__file__).resolve().parents[2] / "tatbot_keys_relay" / "test" / "tatbot_keys_relay.py"
    spec = importlib.util.spec_from_file_location("tatbot_keys_relay", script)
    relay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(relay)
    return relay


def test_the_station_keyboard_sends_every_key_the_session_takes_and_no_other():
    assert set(station_relay().KEYS.values()) == set(names.KEYS)


@pytest.fixture
def keypad(monkeypatch, tmp_path):
    pytest.importorskip("rclpy")
    from ament_index_python.packages import get_package_prefix

    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    monkeypatch.setenv("ROS_DOMAIN_ID", str(60 + os.getpid() % 40))
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path))
    return Path(get_package_prefix("tatbot_session")) / "lib/tatbot_session/keypad"


@pytest.mark.parametrize("station", ["", "127.0.0.2"])
def test_only_complete_key_frames_from_the_station_reach_the_arm(keypad, tmp_path, station):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import String

    relay = station_relay()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reserve:
        reserve.bind(("127.0.0.1", 0))
        dest = reserve.getsockname()
    stack = tmp_path / "stack.yaml"
    stack.write_text(f'arms: [test_arm]\nkeypad:\n  port: {dest[1]}\n  from_addr: "{station}"\n')
    context = rclpy.context.Context()
    rclpy.init(args=[], context=context)
    node = rclpy.create_node("keypad_test", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    received = []
    sub = node.create_subscription(String, names.keys_topic("test_arm"), lambda msg: received.append(msg.data), 20)
    try:
        with subprocess.Popen([keypad, "--ros-args", "-p", f"stack:={stack}"]) as proc:
            try:
                deadline = time.monotonic() + 10
                # Discovery of a publisher can precede its discovery of our subscription.
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as hello:
                    hello.bind((station or "127.0.0.1", 0))
                    while not received:
                        assert proc.poll() is None and time.monotonic() < deadline
                        if sub.get_publisher_count():
                            hello.sendto(relay.frame("reset"), dest)
                        executor.spin_once(timeout_sec=0.10)
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as wrong:
                    wrong.bind(("127.0.0.1" if station else "127.0.0.2", 0))
                    wrong.sendto(relay.frame("enter"), dest)
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                    sender.bind((station or "127.0.0.1", 0))
                    sender.sendto(b"TBK1 land\n", dest)
                    sender.sendto(b"EST1 3 1\n", dest)
                    sender.sendto(relay.frame("enter").ljust(64) + b"trailing", dest)
                    for key in names.KEYS:
                        sender.sendto(relay.frame(key), dest)
                while "enter" not in received and time.monotonic() < deadline:
                    executor.spin_once(timeout_sec=0.1)
                while received and received[0] == "reset":
                    received.pop(0)
                assert received == list(names.KEYS)
            finally:
                proc.terminate()
                proc.wait(timeout=5)
    finally:
        executor.shutdown()
        node.destroy_node()
        context.shutdown()
