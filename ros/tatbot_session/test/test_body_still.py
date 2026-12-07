"""The body observer's say beside a wait (tatbot_session.body): a still arm back where it stood, a moved one, one the
overhead cannot see, the wrong hand, and junk on the page message."""
from __future__ import annotations

import json

import numpy as np
from tatbot_session import body

PAGE = np.array([-0.2, 0.08, 0.63])          # the page's centre in the world (m)
WRIST = np.array([-0.250, 0.140, 0.580])


def hand(offset=0.0, jitter=0.0, rng=None, names=("Hand", "HandIndex1", "HandIndex2", "HandMiddle1", "HandThumb1")):
    noise = rng.normal(0.0, jitter, (len(names), 3)) if rng is not None else np.zeros((len(names), 3))
    base = [WRIST + [0.0, 0.005 * k, 0.01 * k] + offset + noise[k] for k in range(len(names))]
    return {f"Left{n}": p for n, p in zip(names, base, strict=True)}


def support(t_ns, joints, age=0.5):
    rows = [{"stamp_ns": int(t_ns), "age_s": age, "joints": {n: (1000.0 * p).round(1).tolist() for n, p in joints.items()}}]
    return json.dumps({"body": {"turns": rows}})


def feed(watch, start, seconds, offset=0.0, rng=None, rate=0.4):
    for t in np.arange(start, start + seconds, rate):
        watch.add(t, support((t - 0.5) * 1e9, hand(offset, 0.002, rng)), PAGE)


def test_a_still_arm_back_where_it_stood_is_said_to_be():
    rng, watch = np.random.default_rng(0), body.Watch()
    feed(watch, 0.0, 30.0, rng=rng)
    assert watch.read(30.0, PAGE)["steady"] and watch.read(30.0, PAGE)["side"] == "Left"
    feed(watch, 200.0, 8.0, rng=rng)                          # it hid for the hover and is seen again
    text = body.describe(watch, 208.0, 205.0, PAGE)
    assert "left arm, 5 joints" in text and ": still; " in text and "(back there)" in text


def test_an_arm_that_stands_elsewhere_or_moves_is_said_to_and_a_hidden_one_is_not_there():
    rng, watch = np.random.default_rng(1), body.Watch()
    feed(watch, 0.0, 30.0, rng=rng)
    feed(watch, 200.0, 8.0, offset=0.06, rng=rng)
    assert "60 mm from where it stood" in body.describe(watch, 208.0, 205.0, PAGE) or \
        "elsewhere" in body.describe(watch, 208.0, 205.0, PAGE)
    for t in np.arange(300.0, 308.0, 0.4):                     # sliding 30 mm a second
        watch.add(t, support((t - 0.5) * 1e9, hand(0.03 * (t - 300.0), 0.002, rng)), PAGE)
    assert "moving or unsure" in body.describe(watch, 308.0, 305.0, PAGE)
    assert body.describe(watch, 400.0, 390.0, PAGE).startswith("no arm by the page")   # nothing seen for 5 s: the hover


def test_the_hand_read_is_the_one_by_the_page():
    rng, watch = np.random.default_rng(2), body.Watch()
    far = {f"Right{n}": p + np.array([0.0, -0.8, 0.0]) for n, p in hand().items() for n in [n.removeprefix("Left")]}
    for t in np.arange(0.0, 8.0, 0.4):
        watch.add(t, support((t - 0.5) * 1e9, {**hand(0.0, 0.002, rng), **far}), PAGE)
    assert watch.read(8.0, PAGE)["side"] == "Left" and watch.read(8.0, PAGE + [0.0, -0.8, 0.0])["side"] == "Right"
    assert watch.read(8.0, PAGE + [0.0, 3.0, 0.0]) is None     # no hand within NEAR_M


def test_too_few_turns_a_stale_turn_twice_sent_and_junk_say_nothing_and_raise_nothing():
    rng, watch = np.random.default_rng(3), body.Watch()
    for t in (0.0, 0.4, 0.8):
        watch.add(t, support((t - 0.5) * 1e9, hand(0.0, 0.002, rng)), PAGE)
    assert watch.read(1.0, PAGE) is None or not watch.read(1.0, PAGE)["steady"]
    n = len(watch.history)
    watch.add(0.8, support(0.3 * 1e9, hand()), PAGE)           # the same stamp again: one turn
    assert len(watch.history) == n
    for junk in ("", "{", "null", '{"body": 3}', '{"body": {"turns": [{"stamp_ns": "x"}]}}', None):
        watch.add(1.0, junk, PAGE)
    assert body.turns("not json") == [] and body.turns(None) == []
    assert body.describe(body.Watch(), 0.0, 0.0, PAGE).startswith("no arm by the page")


def test_what_an_arm_stood_at_before_is_older_than_the_wait_by_ref_age():
    watch = body.Watch()
    watch.steady = [(1.0, "Left", {"LeftHand": WRIST}), (5.0, "Left", {"LeftHand": WRIST + 1.0}), (6.0, "Right", {})]
    began = 5.0 + body.REF_AGE_S
    assert watch.before(began, "Left")[0] == 5.0 and watch.before(began - 0.1, "Left")[0] == 1.0
    assert watch.before(1.0 + body.REF_AGE_S - 0.1, "Left") is None and watch.before(99.0, "Other") is None


def test_a_hand_back_where_it_stood_ends_a_wait_and_one_elsewhere_moving_or_unseen_does_not():
    rng, watch = np.random.default_rng(5), body.Watch()
    feed(watch, 0.0, 30.0, rng=rng)
    assert watch.back(30.0, 15.0, PAGE) is None                 # nothing steady REF_AGE_S before it yet
    feed(watch, 200.0, 8.0, rng=rng)
    said = watch.back(208.0, 205.0, PAGE)
    assert said and "left arm still" in said
    feed(watch, 300.0, 8.0, offset=0.06, rng=rng)
    assert watch.back(308.0, 305.0, PAGE) is None               # 60 mm off: elsewhere
    for t in np.arange(400.0, 408.0, 0.4):                      # sliding
        watch.add(t, support((t - 0.5) * 1e9, hand(0.03 * (t - 400.0), 0.002, rng)), PAGE)
    assert watch.back(408.0, 405.0, PAGE) is None
    assert watch.back(500.0, 495.0, PAGE) is None               # not seen: the hover
