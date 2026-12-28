"""Unit tests for tatbot_bridge.constellation and Bridge in page_source:=constellation."""
from __future__ import annotations

import json

import numpy as np
import pytest
from tatbot_bridge import constellation


def _envelope(**payload):
    base = {
        "frame": "world",
        "source": "measured",
        "capture_ns": 5_000_000_000,
        "corners_world": {
            "104": [[0.3, -0.05, 0.01], [0.312, -0.05, 0.01], [0.312, -0.038, 0.01], [0.3, -0.038, 0.01]],
        },
        "marker_count": 1,
        "sigma_m": 0.0012,
        "motion_authority": False,
    }
    return json.dumps({
        "schema": constellation.SCHEMA,
        "stamp": {"wall_ns": 5_000_000_123},
        "payload": {**base, **payload},
    })


def test_parses_measured_and_lost_constellation_envelopes():
    parsed = constellation.parse(_envelope())
    assert parsed is not None
    assert parsed["source"] == "measured"
    assert parsed["stamp_ns"] == 5_000_000_123
    assert parsed["capture_ns"] == 5_000_000_000
    assert parsed["sigma_m"] == pytest.approx(0.0012)
    assert set(parsed["corners_world"]) == {104}
    assert parsed["corners_world"][104].shape == (4, 3)

    lost = constellation.parse(_envelope(source="lost", corners_world={}, marker_count=0))
    assert lost is not None
    assert lost["source"] == "lost" and lost["corners_world"] == {}


@pytest.mark.parametrize("payload", [
    {"motion_authority": True},
    {"frame": "camera"},
    {"source": "guessed"},
    {"source": "measured", "corners_world": {}},
    {"source": "measured", "corners_world": None},
    {"source": "lost", "corners_world": {"104": [[0, 0, 0]] * 4}},
    {"corners_world": {"0104": [[0, 0, 0]] * 4}},
    {"corners_world": {"999": [[0, 0, 0]] * 4}},
    {"corners_world": {"104": [[0, 0]] * 4}},
    {"corners_world": {"104": [[0, 0, float("nan")]] * 4}},
    {"sigma_m": 0.0},
    {"sigma_m": -0.001},
])
def test_rejects_authority_foreign_or_malformed_constellation(payload):
    assert constellation.parse(_envelope(**payload)) is None


@pytest.mark.parametrize("data", ["", "{", "[]", '{"schema": "tatbot.head-pose/1"}', b"\xff"])
def test_rejects_junk_and_other_schemas(data):
    assert constellation.parse(data) is None


def test_base_from_world_corners_and_encode_ros_payload():
    wfb = np.eye(4)
    wfb[:3, 3] = [0.1, -0.2, 0.3]
    corners_w = {104: np.array([[0.3, -0.1, 0.4], [0.312, -0.1, 0.4], [0.312, -0.088, 0.4], [0.3, -0.088, 0.4]])}
    corners_b = constellation.base_from_world_corners(wfb, corners_w)
    np.testing.assert_allclose(corners_b[104][0], [0.2, 0.1, 0.1])

    parsed = constellation.parse(_envelope())
    encoded = json.loads(constellation.encode_ros_payload(
        parsed, frame="xarm/base_link", corners=corners_b, body_turns=[{"t": 1}],
    ))
    assert encoded["schema"] == constellation.SCHEMA
    assert encoded["frame"] == "xarm/base_link"
    assert encoded["body"] == {"turns": [{"t": 1}]}
    assert "104" in encoded["corners"]


def test_curved_readings_cross_beside_the_detectors_and_a_malformed_one_is_left_out():
    square = [[0.4, 0.0, 0.1], [0.415, 0.0, 0.1], [0.415, 0.015, 0.1], [0.4, 0.015, 0.1]]
    parsed = constellation.parse(_envelope(curved={
        "207": {"capture_ns": 4_900_000_000, "corners_world": square, "kappa_per_m": [-21.0, -1.5]},
        "208": {"capture_ns": 4_900_000_000, "corners_world": square[:3]},
        "209": None, "0210": {"corners_world": square},
    }))
    assert set(parsed["corners_world"]) == {104} and set(parsed["curved_world"]) == {207}
    encoded = json.loads(constellation.encode_ros_payload(parsed, frame="world", corners=parsed["corners_world"],
                                                          curved=parsed["curved_world"]))
    assert encoded["curved"] == {"207": square} and set(encoded["corners"]) == {"104"}
    for none in ({}, {"curved": None}, {"curved": [1]}):
        assert constellation.parse(_envelope(**none))["curved_world"] == {}


def test_constellation_bridge_publishes_overhead_head_and_ee_without_pattern_id(tmp_path, monkeypatch):
    rclpy = pytest.importorskip("rclpy")
    from tatbot_bridge import head, stack
    from tatbot_bridge import node as bridge_node
    from tatbot_description import names

    stack_cfg = tmp_path / "stack.yaml"
    stack_cfg.write_text(
        'format: tatbot-ros-stack\nversion: 1\narms: [xarm]\nhardware: mock\n'
        'page:\n  source: constellation\n  body:\n    mode: "off"\n'
    )
    wfb = np.eye(4)
    wfb[:3, 3] = [0.1, -0.2, 0.3]
    monkeypatch.setattr(stack, "world_from_arm_base", lambda cfg, arm: wfb if arm == "xarm" else None)

    subs = {}

    class FakeBus:
        def declare_subscriber(self, topic, cb):
            subs[topic] = cb
            return type("Sub", (), {"undeclare": lambda self: None})()

        def close(self):
            pass

    monkeypatch.setattr(stack, "open_bus", lambda endpoint: FakeBus())
    rclpy.init(args=["--ros-args", "-p", f"config:={stack_cfg}", "-p", "page_source:=constellation",
                     "-p", "bus_endpoint:=tcp/127.0.0.1:1"])
    node = None
    try:
        node = bridge_node.Bridge()
        assert node.source == "constellation"
        assert node.constellation_sub is not None

        published = {"constellation": [], "head": [], "ee": []}
        node.constellation_pub = type("Pub", (), {"publish": lambda self, m: published["constellation"].append(m)})()
        node.head_pub = type("Pub", (), {"publish": lambda self, m: published["head"].append(m)})()
        node.ee_pubs["xarm"] = type("Pub", (), {"publish": lambda self, m: published["ee"].append(m)})()

        class Smp:
            def __init__(self, payload: bytes):
                self.payload = type("P", (), {"to_bytes": lambda self: payload})()

        subs[constellation.TOPIC](Smp(_envelope().encode()))
        head_env = json.dumps({
            "schema": head.SCHEMA,
            "stamp": {"wall_ns": 5_000_000_000},
            "payload": {"head_id": "overhead", "frame": "world", "source": "measured",
                        "world_from_head": np.eye(4).tolist(), "motion_authority": False},
        })
        subs[head.TOPIC](Smp(head_env.encode()))
        ee_env = json.dumps({
            "payload": {"estimate": {
                "status": "measured", "timestamp_ns": 5_000_000_000,
                "world_from_ee": np.eye(4).tolist(), "translation_sigma_mm": 2.0,
            }},
        })
        subs["tatbot/tracking/ee/xarm"](Smp(ee_env.encode()))

        node._drain()
        assert len(published["constellation"]) == 1
        out = json.loads(published["constellation"][0].data)
        assert out["frame"] == names.base_frame("xarm")
        np.testing.assert_allclose(out["corners"]["104"][0], [0.2, 0.15, -0.29])
        assert len(published["head"]) == 1 and published["head"][0].header.frame_id == names.base_frame("xarm")
        assert len(published["ee"]) == 1 and published["ee"][0].header.frame_id == names.base_frame("xarm")
        node.close()
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def test_bridge_rejects_stencil_source_and_supports_fixed(tmp_path, monkeypatch):
    rclpy = pytest.importorskip("rclpy")
    from tatbot_bridge import node as bridge_node

    stack_cfg = tmp_path / "stack.yaml"
    stack_cfg.write_text(
        'format: tatbot-ros-stack\nversion: 1\narms: [xarm]\nhardware: mock\n'
        'page:\n  source: fixed\n  fixed:\n    xarm: {xyz: [0.4, 0.0, 0.15], rpy: [0.0, 0.0, 0.0]}\n'
    )
    rclpy.init(args=["--ros-args", "-p", f"config:={stack_cfg}", "-p", "page_source:=stencil"])
    try:
        with pytest.raises(ValueError, match="unsupported page.source"):
            bridge_node.Bridge()
    finally:
        rclpy.try_shutdown()

    rclpy.init(args=["--ros-args", "-p", f"config:={stack_cfg}", "-p", "page_source:=fixed"])
    fixed_node = None
    try:
        fixed_node = bridge_node.Bridge()
        assert fixed_node.source == "fixed"
        assert "xarm" in fixed_node.fixed
    finally:
        if fixed_node is not None:
            fixed_node.destroy_node()
        rclpy.try_shutdown()


def test_page_watch_describes_and_waits_until_measured(tmp_path, monkeypatch, capsys):
    from tatbot_bridge import stack, watch

    stack_cfg = tmp_path / "stack.yaml"
    stack_cfg.write_text(
        'format: tatbot-ros-stack\nversion: 1\narms: [xarm]\nhardware: mock\n'
        'page:\n  source: constellation\n'
    )
    wfb = np.eye(4)
    wfb[:3, 3] = [0.1, -0.2, 0.3]
    reg_path = tmp_path / "reg.json"
    reg_path.write_text(json.dumps({"calibration_id": "cal-1"}))
    monkeypatch.setattr(stack, "world_from_arm_base", lambda cfg, arm: wfb)
    monkeypatch.setattr(stack, "registration_path", lambda cfg, arm: reg_path)
    monkeypatch.setattr(stack, "bus_endpoint", lambda: "tcp/127.0.0.1:7447")

    class FakeBus:
        def declare_subscriber(self, topic, cb):
            assert topic == constellation.TOPIC
            cb(type("Smp", (), {"payload": type("P", (), {"to_bytes": lambda self: _envelope().encode()})()})())
            return type("Sub", (), {"undeclare": lambda self: None})()

        def close(self):
            pass

    monkeypatch.setattr(stack, "open_bus", lambda endpoint: FakeBus())
    rc = watch.main(["--config", str(stack_cfg), "--seconds", "2", "--until-measured", "--json"])
    assert rc == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert lines[0]["source"] == "measured" and lines[0]["marker_ids"] == [104]
    assert "base_xyz_mm" in lines[0]
    assert lines[-1]["summary"]["measured"] == 1

