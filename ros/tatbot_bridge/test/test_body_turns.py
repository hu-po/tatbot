"""The body observer's turn on the bus, cut down to a page message's support (tatbot_bridge.body), and its switch."""
from __future__ import annotations

import json

import pytest
from tatbot_bridge import body, stack


def envelope(**payload):
    names = ["Hips", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumb1", "RightHand"]
    seen = [False, True, True, True, False, True]
    base = {"source": "measured", "frame": "world", "joint_names": names, "visible": seen,
            "joints_m": [[0.1, 0.2, 0.3 + 0.1 * k] for k in range(len(names))]}
    return json.dumps({"schema": "tatbot.body-pose/2", "stamp": {"wall_ns": 5_000_000_000}, "payload": {**base, **payload}})


def test_the_seen_arm_and_hand_joints_are_kept_in_millimetres():
    turn = body.parse(envelope())
    assert turn["stamp_ns"] == 5_000_000_000 and set(turn["joints"]) == {"LeftForeArm", "LeftHand", "RightHand"}
    assert turn["joints"]["LeftHand"] == [100.0, 200.0, 600.0]


def test_the_whole_persons_bones_come_with_which_of_them_the_depth_confirmed():
    turn = body.parse(envelope())
    assert turn["bones"] == {"Hips": [100.0, 200.0, 300.0, 0], "LeftArm": [100.0, 200.0, 400.0, 1],
                             "LeftForeArm": [100.0, 200.0, 500.0, 1], "LeftHand": [100.0, 200.0, 600.0, 1],
                             "RightHand": [100.0, 200.0, 800.0, 1]}
    assert body.recent([turn], 5_500_000_000)[0]["bones"] == turn["bones"]


@pytest.mark.parametrize("payload", [{"source": "lost"}, {"frame": "camera"}, {"visible": [False] * 6}, {"joint_names": []}])
def test_a_lost_or_foreign_or_empty_turn_is_no_turn(payload):
    assert body.parse(envelope(**payload)) is None


@pytest.mark.parametrize("data", ["", "{", "[]", '{"schema": "tatbot.target-pose/1"}', b"\xff"])
def test_junk_and_other_schemas_are_no_turn(data):
    assert body.parse(data) is None


def test_only_the_recent_turns_are_carried_oldest_first_with_their_age():
    turns = [{"stamp_ns": int(t * 1e9), "joints": {"LeftHand": [0, 0, 0]}} for t in (9.0, 10.5, 10.0, 10.9, 12.0)]
    rows = body.recent(turns, int(11.0e9))
    assert [round(r["age_s"], 1) for r in rows] == [1.0, 0.5, 0.1]


def test_the_switch_is_off_unless_the_stack_says_log():
    assert stack.body_mode({}) == stack.body_mode({"page": {}}) == "off"
    assert stack.body_mode({"page": {"body": {"mode": "log"}}}) == "log" and stack.body_mode({"page": {"body": {"mode": "shorten"}}}) == "shorten"
    with pytest.raises(ValueError, match="off, log or shorten"):
        stack.body_mode({"page": {"body": {"mode": "drive"}}})
