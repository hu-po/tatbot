"""A quiet gap or an occluded hub cannot stand in for evidence of alignment."""
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_calib.registration_watch import SECOND, Evidence, Watch, errors, still_joints


def test_observe_and_recover():
    state = Evidence()
    for i in range(3):
        state.observe(SECOND * i, {1: 5.}, 1280)
        assert state.alert == (i == 2)
    with pytest.raises(ValueError, match="no wrist tags"):
        state.observe(3 * SECOND, {}, 1280)
    assert state.alert
    for i in range(3, 6):
        state.observe(SECOND * i, {1: 1., 2: 9., 3: 1.}, 1280)
        assert state.alert == (i < 5)


def test_gaps_duplicates_and_scaling():
    state = Evidence()
    for i in (1, 2, 10):
        assert state.observe(SECOND * i, {1: 2.1}, 640) == "suspect"
        with pytest.raises(ValueError, match="repeated"):
            state.observe(SECOND * i, {1: 2.1}, 640)
    assert state.count == 1 and not state.alert


def test_still_bracket():
    rows = [(SECOND + n * 25_000_000, [0., 1.]) for n in range(-5, 6)]
    np.testing.assert_allclose(still_joints(rows, SECOND), [0, 1])
    with pytest.raises(ValueError, match="missing"):
        still_joints(rows[:6], SECOND)
    with pytest.raises(ValueError, match="invalid"):
        still_joints(rows[:3] + rows[-3:], SECOND)
    rows[5][1][1] += .01
    with pytest.raises(ValueError, match="moving"):
        still_joints(rows, SECOND)


def test_project_only_hub(monkeypatch):
    points = np.array([[0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]])
    monkeypatch.setattr("tatbot_calib.register.corner_points", lambda *args: points)
    target = SimpleNamespace(ids=(1,), edge_of=lambda tag: .01)
    tags = {1: points[:, :2] + [3., 4.], 2: np.zeros((4, 2))}
    assert errors(SimpleNamespace(arm="arm"), target, np.eye(4), [], tags, np.eye(3), np.zeros(5)) == {1: 5.}


def test_watch_does_not_follow_a_replaced_registration(tmp_path):
    import json

    watch = Watch.__new__(Watch)
    watch.path = tmp_path / "record"
    watch.kin = SimpleNamespace(arm="arm")
    watch.digest, watch.transform = None, np.eye(4)
    watch.info = {"stamp_ns": SECOND, "calibration_id": "different"}
    for i, reason in enumerate(("camera calibration", "running stack")):
        pose = np.eye(4)
        pose[0, 3] = i
        watch.path.write_text(json.dumps({"arm": "arm", "world_from_arm_base": pose.tolist(), "calibration_id": "old"}))
        with pytest.raises(ValueError, match=reason):
            watch.check(SECOND, None)
        assert not watch.evidence.alert
        watch.evidence.alert = True


def test_subscription_callbacks_are_inspectable():
    from inspect import signature

    from tatbot_calib.registration_watch import serve
    from tatbot_description import names

    topics = set()

    def create_subscription(_type, topic, callback, _qos):
        # rclpy inspects the callback at subscription creation.
        signature(callback).bind(object())
        topics.add(topic)

    node = SimpleNamespace(create_subscription=create_subscription, create_timer=lambda period, callback: None)
    serve(node, node, None)
    assert topics == {names.OVERHEAD_IMAGE_TOPIC, names.OVERHEAD_INFO_TOPIC,
                      names.OVERHEAD_WATCH_DEPTH_TOPIC, names.JOINT_STATES_TOPIC}
