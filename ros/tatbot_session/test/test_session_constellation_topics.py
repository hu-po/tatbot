"""Unit tests for SessionNode /tatbot/head and /tatbot/constellation_overhead subscriptions and guards."""
from __future__ import annotations

import collections
import json
import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
from geometry_msgs.msg import PoseWithCovarianceStamped  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tatbot_description import names  # noqa: E402
from tatbot_session import body  # noqa: E402
from tatbot_session.node import SessionNode, _parse_constellation_msg  # noqa: E402


class _Clock:
    def __init__(self, t: float = 100.0):
        self.t = t
        self.on_sleep = None

    def now(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        if self.on_sleep is not None:
            self.on_sleep(dt)
        self.t += dt


def _session_stub(clock: _Clock, ros_ns_box: list[int], *, source: str = "constellation", pattern_id: str | None = None):
    node = SessionNode.__new__(SessionNode)
    node.clock = clock
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=ros_ns_box[0]))
    node._obs_lock = threading.Lock()
    node._head_pose = None
    node._head_stamp_ns = 0
    node._constellation_source = ""
    node._constellation_frame = names.WORLD
    node._constellation_corners = {}
    node._constellation_curved = {}
    node._constellation_sigma_m = 0.0012
    node._constellation_stamp_ns = 0
    node._constellation_measured_at = -math.inf
    node._constellation_history = collections.deque(maxlen=120)
    node.pages, node.page_history, node.page_in_view = {}, {}, {}
    node.page_measured_at, node.page_stamp_ns, node.retired_page_stamp_ns = {}, {}, 0
    node.body = None
    node.stack = {
        "hardware": "mock",
        "estop": {"source": "none"},
        "touch": {"enabled": False},
        "page": {"source": source, **({"pattern_id": pattern_id} if pattern_id else {})},
        "arms": ["xarm"],
    }
    wfb = np.eye(4)
    wfb[:3, 3] = [0.1, 0.0, 0.0]
    node.base_from_world = lambda arm, frame=names.WORLD: (
        np.eye(4) if frame == names.base_frame(arm) else np.linalg.inv(wfb)
    )
    return node


def _head_msg(x: float, stamp_ns: int, frame: str = names.WORLD) -> PoseWithCovarianceStamped:
    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = frame
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, 1_000_000_000)
    msg.pose.pose.position.x = x
    msg.pose.pose.orientation.w = 1.0
    msg.pose.covariance[0] = 0.002 ** 2
    msg.pose.covariance[21] = 0.015 ** 2
    return msg


def test_head_subscription_anti_rollback_staleness_and_relative_prior():
    clock = _Clock(100.0)
    ros_ns = [1_000_000_000_000]
    node = _session_stub(clock, ros_ns)

    node._on_head(_head_msg(0.50, 999_000_000_000))
    ref_pose, info = node.head_pose("xarm", max_age_s=2.0)
    np.testing.assert_allclose(ref_pose[:3, 3], [0.40, 0.0, 0.0])
    assert info["sigma_pos_m"] == pytest.approx(0.002)
    assert info["sigma_rot_rad"] == pytest.approx(0.015)

    # Older stamp rejected (anti-rollback)
    node._on_head(_head_msg(0.99, 998_000_000_000))
    pose_after, _ = node.head_pose("xarm", max_age_s=2.0)
    np.testing.assert_allclose(pose_after[:3, 3], [0.40, 0.0, 0.0])

    # Newer stamp shifts by +0.03 in X -> head_prior reports relative delta [+0.03, 0, 0]
    clock.t = 100.5
    ros_ns[0] = 1_000_500_000_000
    node._on_head(_head_msg(0.53, 1_000_400_000_000))
    prior = node.head_prior("xarm", ref_pose, max_age_s=1.0)
    assert prior.valid is True
    np.testing.assert_allclose(prior.trans, [0.03, 0.0, 0.0], atol=1e-9)

    # Stale reading returns invalid prior
    clock.t = 105.0
    stale_prior = node.head_prior("xarm", ref_pose, max_age_s=1.0)
    assert stale_prior.valid is False


def test_constellation_overhead_subscription_tf_and_wait():
    clock = _Clock(50.0)
    ros_ns = [500_000_000_000]
    node = _session_stub(clock, ros_ns)

    corners_w = {"104": [[0.4, 0.1, 0.0], [0.412, 0.1, 0.0], [0.412, 0.112, 0.0], [0.4, 0.112, 0.0]]}
    payload = {
        "schema": "tatbot.overhead-corners/1",
        "stamp_ns": 499_900_000_000,
        "frame": names.WORLD,
        "source": "measured",
        "sigma_m": 0.0015,
        "corners": corners_w,
    }
    node._on_constellation_overhead(String(data=json.dumps(payload)))
    obs = node.constellation_overhead("xarm", max_age_s=1.0)
    assert obs is not None and obs.sigma_m == pytest.approx(0.0015)
    np.testing.assert_allclose(obs.corners_base[104][0], [0.3, 0.1, 0.0])

    # Lost sample clears active observation until a new measured frame arrives
    node._on_constellation_overhead(String(data=json.dumps({
        "schema": "tatbot.overhead-corners/1", "stamp_ns": 500_000_000_000, "source": "lost", "corners": {},
    })))
    assert node.constellation_overhead("xarm") is None

    def send_fresh(_dt):
        clock.t = 51.0
        ros_ns[0] = 501_000_000_000
        node._on_constellation_overhead(String(data=json.dumps({
            **payload, "stamp_ns": 500_900_000_000, "frame": names.base_frame("xarm"),
        })))

    clock.on_sleep = send_fresh
    waited = node.wait_constellation_overhead("xarm", 1.0, since=50.0)
    assert waited is not None and 104 in waited.corners_base


def test_absent_pattern_id_guards_in_session_node_and_drawrun(tmp_path, monkeypatch):
    from tatbot_session import config, runtime

    clock = _Clock(10.0)
    node = _session_stub(clock, [100_000_000_000], source="constellation", pattern_id=None)
    node.repo = tmp_path
    node.runtime_identity = {}
    assert node.camera_page("xarm") is None
    assert node.wait_camera_page("xarm", 0.1) is None

    monkeypatch.setattr(config, "revision", lambda _repo: None)
    monkeypatch.setattr(runtime, "current", lambda _id: {})
    monkeypatch.setattr(config, "workspace_arm", lambda _repo, _arm: {"tool_id": "t1"})
    monkeypatch.setattr(config, "file_sha256", lambda _p: None)
    meta = node._run_meta(["xarm"], None)
    assert meta["arms"]["xarm"]["pattern_id"] is None


@pytest.mark.parametrize("overrides", [
    {"stamp_ns": "bad"},
    {"stamp_ns": True},
    {"stamp_ns": False},
    {"stamp_ns": -1},
    {"stamp_ns": 1.5},
    {"stamp_ns": None, "capture_ns": "bad"},
    {"sigma_m": True},
    {"sigma_m": "bad"},
    {"sigma_m": 0.0},
    {"sigma_m": -0.001},
    {"sigma_m": float("nan")},
    {"sigma_m": float("inf")},
    {"source": "lost", "corners": {"104": [[0.0, 0.0, 0.0]] * 4}},
    {"corners": {"0104": [[0.0, 0.0, 0.0]] * 4}},
    {"corners": {"999": [[0.0, 0.0, 0.0]] * 4}},
    {"corners": {"587": [[0.0, 0.0, 0.0]] * 4}},
    {"corners": {"-1": [[0.0, 0.0, 0.0]] * 4}},
    {"corners": {"104": [[0.0, 0.0]] * 4}},
])
def test_parse_constellation_msg_rejects_malformed_fields(overrides):
    base = {
        "schema": "tatbot.overhead-corners/1",
        "stamp_ns": 1_000,
        "frame": names.WORLD,
        "source": "measured",
        "sigma_m": 0.0015,
        "corners": {"104": [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.01, 0.01, 0.0], [0.0, 0.01, 0.0]]},
    }
    assert _parse_constellation_msg(json.dumps({**base, **overrides})) is None


def test_parse_constellation_msg_accepts_null_sigma_and_boundary_tag_ids():
    pts = [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.01, 0.01, 0.0], [0.0, 0.01, 0.0]]
    parsed = _parse_constellation_msg(json.dumps({
        "schema": "tatbot.overhead-corners/1",
        "stamp_ns": 0,
        "source": "measured",
        "sigma_m": None,
        "corners": {"0": pts, "586": pts},
    }))
    assert parsed is not None
    source, _frame, corners, sigma_m, stamp_ns, _body, curved = parsed
    assert curved == {}
    assert source == "measured"
    assert set(corners) == {0, 586}
    assert sigma_m == pytest.approx(0.0012)
    assert stamp_ns == 0

    lost_parsed = _parse_constellation_msg(json.dumps({
        "schema": "tatbot.overhead-corners/1",
        "stamp_ns": 100,
        "source": "lost",
        "corners": {},
    }))
    assert lost_parsed is not None and lost_parsed[0] == "lost" and lost_parsed[2] == {}


def test_the_curved_models_reading_comes_with_the_detectors_and_goes_with_it():
    clock, square = _Clock(50.0), np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.01, 0.01, 0.0], [0.0, 0.01, 0.0]])
    node = _session_stub(clock, [500_000_000_000])

    def publish(stamp_ns, **curved):
        msg = String()
        msg.data = json.dumps({"schema": "tatbot.overhead-corners/1", "stamp_ns": stamp_ns, "frame": names.WORLD,
                               "source": "measured", "corners": {"104": square.tolist()}, **curved})
        node._on_constellation_overhead(msg)

    publish(499_000_000_000, curved={"207": (square + [0.5, 0.0, 0.0]).tolist()})
    obs = node.constellation_overhead("xarm")
    assert set(obs.corners_base) == {104} and set(obs.curved_base) == {207}
    np.testing.assert_allclose(obs.curved_base[207], square + [0.4, 0.0, 0.0])   # into the arm's base
    assert obs.curved_weight == 0.0                                              # the tracker weighs it, not the node
    [(_, kept)] = node.measured_constellations("xarm", 0.0)   # and stays with the frame it came in
    np.testing.assert_allclose(kept.curved_base[207], obs.curved_base[207])
    publish(499_200_000_000)
    assert node.constellation_overhead("xarm").curved_base == {}


def test_constellation_body_watch_transforms_base_frame_to_world():
    clock = _Clock(100.0)
    node = _session_stub(clock, [500_000_000_000])
    node.body = body.Watch()
    node.body_warned = False

    turns = [
        {"stamp_ns": 499_000_000_000 + i * 100_000_000, "age_s": 0.6 - i * 0.1,
         "joints": {"RightHand": [400.0, 0.0, 100.0]}}
        for i in range(6)
    ]
    payload = {
        "schema": "tatbot.overhead-corners/1",
        "stamp_ns": 499_900_000_000,
        "frame": names.base_frame("xarm"),
        "source": "measured",
        "corners": {"104": [[0.3, 0.0, 0.1]] * 4},
        "body": {"turns": turns},
    }
    node._on_constellation_overhead(String(data=json.dumps(payload)))
    assert len(node.body.history) == 6
    assert len(node.body.steady) == 1

    # When transform is unavailable, history records turns without poisoning steady with wrong-frame near
    node_no_tf = _session_stub(_Clock(100.0), [500_000_000_000])
    node_no_tf.body = body.Watch()
    node_no_tf.body_warned = False
    node_no_tf.base_from_world = lambda _arm, _frame=names.WORLD: None
    node_no_tf._on_constellation_overhead(String(data=json.dumps(payload)))
    assert len(node_no_tf.body.history) == 6
    assert len(node_no_tf.body.steady) == 0


def test_constellation_body_watch_uses_tf_buffer_when_present():
    node = _session_stub(_Clock(100.0), [500_000_000_000])
    node.body = body.Watch()
    node.body_warned = False
    calls = []

    def _lookup(target, source, _time):
        calls.append((target, source))
        return SimpleNamespace(transform=SimpleNamespace(
            translation=SimpleNamespace(x=0.1, y=0.0, z=0.0),
            rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ))

    node.tf = SimpleNamespace(lookup_transform=_lookup)
    node.base_from_world = lambda *_args: None
    turns = [
        {"stamp_ns": 499_000_000_000 + i * 100_000_000, "age_s": 0.6 - i * 0.1,
         "joints": {"RightHand": [400.0, 0.0, 100.0]}}
        for i in range(6)
    ]
    node._on_constellation_overhead(String(data=json.dumps({
        "schema": "tatbot.overhead-corners/1",
        "stamp_ns": 499_900_000_000,
        "frame": names.base_frame("xarm"),
        "source": "measured",
        "corners": {"104": [[0.3, 0.0, 0.1]] * 4},
        "body": {"turns": turns},
    })))
    assert calls == [(names.WORLD, names.base_frame("xarm"))]
    assert len(node.body.steady) == 1


def test_zero_stamp_after_valid_and_out_of_order_lost_are_rejected():
    clock = _Clock(50.0)
    ros_ns = [500_000_000_000]
    node = _session_stub(clock, ros_ns)

    node._on_head(_head_msg(0.50, 499_900_000_000))
    node._on_head(_head_msg(0.99, 0))
    pose, _ = node.head_pose("xarm", max_age_s=2.0)
    np.testing.assert_allclose(pose[:3, 3], [0.40, 0.0, 0.0])

    valid_corners = {"104": [[0.4, 0.1, 0.0], [0.412, 0.1, 0.0], [0.412, 0.112, 0.0], [0.4, 0.112, 0.0]]}
    node._on_constellation_overhead(String(data=json.dumps({
        "schema": "tatbot.overhead-corners/1",
        "stamp_ns": 499_900_000_000,
        "frame": names.WORLD,
        "source": "measured",
        "corners": valid_corners,
    })))

    # Zero-stamp measured and zero-stamp/stale lost must not clobber newer valid state
    node._on_constellation_overhead(String(data=json.dumps({
        "schema": "tatbot.overhead-corners/1",
        "stamp_ns": 0,
        "frame": names.base_frame("xarm"),
        "source": "measured",
        "corners": {"104": [[9.0, 9.0, 9.0]] * 4},
    })))
    node._on_constellation_overhead(String(data=json.dumps({
        "schema": "tatbot.overhead-corners/1", "stamp_ns": 0, "source": "lost", "corners": {},
    })))
    node._on_constellation_overhead(String(data=json.dumps({
        "schema": "tatbot.overhead-corners/1", "stamp_ns": 499_800_000_000, "source": "lost", "corners": {},
    })))
    obs = node.constellation_overhead("xarm", max_age_s=2.0)
    assert obs is not None
    np.testing.assert_allclose(obs.corners_base[104][0], [0.3, 0.1, 0.0])

    # Newer lost is accepted and advances stamp watermark against delayed measured packets
    node._on_constellation_overhead(String(data=json.dumps({
        "schema": "tatbot.overhead-corners/1", "stamp_ns": 500_000_000_000, "source": "lost", "corners": {},
    })))
    assert node.constellation_overhead("xarm") is None
    node._on_constellation_overhead(String(data=json.dumps({
        "schema": "tatbot.overhead-corners/1",
        "stamp_ns": 499_950_000_000,
        "frame": names.WORLD,
        "source": "measured",
        "corners": valid_corners,
    })))
    assert node.constellation_overhead("xarm") is None


def test_constellation_history_cursor_retirement_and_anti_rollback():
    """constellation_cursor, retire_constellation, first_constellation_after_retirement, and measured_constellations
    transform into arm base and filter out pre-retirement or backward-clock frames."""
    clock = _Clock(100.0)
    ros_ns = [1_000_000_000_000]
    node = _session_stub(clock, ros_ns)
    node._retired_constellation_stamp_ns = 0

    def push(stamp_ns: int, x: float):
        node._on_constellation_overhead(String(data=json.dumps({
            "schema": "tatbot.overhead-corners/1",
            "stamp_ns": stamp_ns,
            "frame": names.WORLD,
            "source": "measured",
            "corners": {"104": [[x, 0.1, 0.0], [x + 0.012, 0.1, 0.0], [x + 0.012, 0.112, 0.0], [x, 0.112, 0.0]]},
        })))

    push(999_900_000_000, 0.40)
    assert node.constellation_cursor() >= 100.0
    assert node.constellation_last_seen_at(0.0) == pytest.approx(99.9, abs=1e-6)
    hist_pre = node.measured_constellations("xarm", 0.0)
    assert len(hist_pre) == 1
    np.testing.assert_allclose(hist_pre[0][1].corners_base[104][0], [0.30, 0.1, 0.0])

    # Retire at ROS time 1000.0 s
    clock.t = 100.5
    ros_ns[0] = 1_000_000_000_000
    node.retire_constellation()
    assert node.first_constellation_after_retirement() == math.inf

    # Delayed pre-retirement packet (or older stamp) cannot pass retirement cutoff
    push(999_950_000_000, 0.50)
    assert node.first_constellation_after_retirement() == math.inf

    # Fresh post-retirement frame passes retirement and transforms into base
    clock.t = 101.0
    ros_ns[0] = 1_001_000_000_000
    push(1_000_900_000_000, 0.45)
    first = node.first_constellation_after_retirement()
    assert first == pytest.approx(100.9, abs=1e-6)
    hist_all = node.measured_constellations("xarm", 100.0)
    assert [round(t, 3) for t, _ in hist_all] == [100.45, 100.9]
    hist_post = node.measured_constellations("xarm", first - 1e-6)
    assert len(hist_post) == 1 and hist_post[0][0] == pytest.approx(100.9, abs=1e-6)
    np.testing.assert_allclose(hist_post[0][1].corners_base[104][0], [0.35, 0.1, 0.0])


def test_constellation_overhead_accumulates_rejected_counts():
    clock = _Clock(50.0)
    ros_ns = [500_000_000_000]
    node = _session_stub(clock, ros_ns)
    node._on_constellation_overhead(String(data=json.dumps({
        "schema": "tatbot.overhead-corners/1",
        "stamp_ns": 499_900_000_000,
        "frame": names.WORLD,
        "source": "measured",
        "corners": {"104": [[0.4, 0.1, 0.0], [0.412, 0.1, 0.0], [0.412, 0.112, 0.0], [0.4, 0.112, 0.0]]},
        "rejected": {"nonplanar": 2, "bad_edge": 1},
    })))
    node._on_constellation_overhead(String(data=json.dumps({
        "schema": "tatbot.overhead-corners/1",
        "stamp_ns": 499_950_000_000,
        "source": "lost",
        "corners": {},
        "rejected": {"on_arm": 3, "nonplanar": 1},
    })))
    assert node.constellation_rejected_counts() == {"nonplanar": 3, "bad_edge": 1, "on_arm": 3}
