"""The arm state the fleet bus carries: joints picked by name, the arm's tf frames with their parents, the safety
summary, and the envelope a bus consumer decodes."""
import json
from types import SimpleNamespace

import numpy as np
from tatbot_bridge import arm_state

FRAMES_YAML = """
xarm/base_link:
  parent: 'world'
  broadcaster: 'default_authority'
xarm/link1:
  parent: 'xarm/base_link'
xarm/tcp:
  parent: 'xarm/link7'
page/stencil-a:
  parent: 'world'
"""
WANTED = ("xarm/joint_a", "xarm/joint_b")


def test_an_arms_frames_carry_their_tf_parents_and_no_other_frame():
    assert arm_state.arm_frames(FRAMES_YAML, "xarm") == {
        "xarm/base_link": "world", "xarm/link1": "xarm/base_link", "xarm/tcp": "xarm/link7"}
    assert arm_state.arm_frames("[]", "xarm") == {} and arm_state.arm_frames("", "xarm") == {}


def test_joints_are_picked_by_name_whatever_the_broadcasters_order():
    joints = arm_state.arm_joints(["other", "xarm/joint_b", "xarm/joint_a"], [9.0, 0.2, 0.1], [0.0, 0.0, 0.02], WANTED)
    assert joints == {"joint_names": list(WANTED), "positions_rad": [0.1, 0.2], "velocities_rad_s": [0.02, 0.0],
                      "moving": True}
    still = arm_state.arm_joints(["xarm/joint_a", "xarm/joint_b"], [0.1, 0.2], [], WANTED)   # no velocities sent
    assert still["velocities_rad_s"] == [0.0, 0.0] and still["moving"] is False
    assert arm_state.arm_joints(["xarm/joint_a"], [0.1], [0.0], WANTED) is None             # not this arm's message


def test_at_rest_is_where_the_arm_is_not_who_holds_it():
    """A fresh stack holds the arm at its rest pose under control: the driver's `landed` is false there, and a
    display read that as an arm that had not parked (2026-11-23)."""
    rest = (0.1, 0.2)
    parked = arm_state.arm_joints(list(WANTED), [0.105, 0.19], [0.0, 0.001], WANTED, rest)
    assert parked["at_rest"] is True and parked["rest_rad"] == [0.1, 0.2]
    away = arm_state.arm_joints(list(WANTED), [0.105, 0.25], [0.0, 0.0], WANTED, rest)
    passing = arm_state.arm_joints(list(WANTED), [0.1, 0.2], [0.0, 0.05], WANTED, rest)
    assert away["at_rest"] is False and passing["at_rest"] is False
    assert "at_rest" not in arm_state.arm_joints(list(WANTED), [0.1, 0.2], [0.0, 0.0], WANTED)


def test_the_safety_summary_is_plain_values_and_none_before_the_first_state():
    msg = SimpleNamespace(estop_ok=True, latched=False, latch_reason=0, guard_mode=1, guard_tripped=False,
                          probe_triggered=False, landing=False, landed=True, controller_error=False,
                          machine_off=True, machine_powered=False, estop_age_s=0.01)
    summary = arm_state.safety_summary(msg)
    assert summary["estop_ok"] is True and summary["landed"] is True and summary["guard_mode"] == 1
    assert set(summary) == set(arm_state.SAFETY_FIELDS) and arm_state.safety_summary(None) is None


def test_the_message_is_a_bus_envelope_that_grants_nothing():
    joints = arm_state.arm_joints(list(WANTED), [0.1, 0.2], [0.0, 0.0], WANTED)
    pose = np.eye(4)
    pose[:3, 3] = [0.1, 0.2, 0.3]
    body = arm_state.payload("xarm", joints, [{"frame": "xarm/link1", "parent": "xarm/base_link", "pose": pose}],
                             "world", None)
    data = arm_state.message(body, {"node": "n", "pid": 1, "run_id": "r", "sha": "s"}, 7, 1_790_000_000_000_000_001)
    envelope = json.loads(data)
    assert set(envelope) == {"schema", "producer", "seq", "stamp", "payload"}       # tatbot_bus::Envelope, no more
    assert envelope["schema"] == arm_state.SCHEMA and envelope["seq"] == 7
    assert envelope["stamp"] == {"mono_ns": 0, "wall_ns": 1_790_000_000_000_000_001, "basis": arm_state.BASIS}
    payload = envelope["payload"]
    assert payload["motion_authority"] is False and payload["frame"] == "world" and payload["safety"] is None
    assert payload["links"] == [{"frame": "xarm/link1", "parent": "xarm/base_link",
                                 "pose": [[1, 0, 0, 0.1], [0, 1, 0, 0.2], [0, 0, 1, 0.3], [0, 0, 0, 1]]}]
    assert arm_state.topic("xarm") == "tatbot/arm/xarm/state"
