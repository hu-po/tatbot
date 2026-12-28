"""Stationary comparison, with feedback and cancellation but no physical I/O."""
import json
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_description import names
from tatbot_session import acoustic
from tatbot_session.executor import ArmExecutor
from tatbot_session.executor_common import P


def _row(i, token="a", preset="baseline"):
    return {"stamp_ns": i * 75_000_000, "seq": i, "token": token, "center": True, "preset": preset}


def test_contact_requires_distinct_fresh_consecutive_pictures():
    rows = list(map(_row, range(1, 4)))
    now = rows[-1]["stamp_ns"]
    assert acoustic.streak(rows, "a", 0, 3, now)
    assert not acoustic.streak(rows, "a", 0, 3, now + 500_000_000)
    assert not acoustic.streak(rows, "b", 0, 3, now)
    assert not acoustic.streak(rows, "a", now, 3, now)
    for change in ({"center": False}, {"seq": 1}, {"stamp_ns": now}, {"token": "other"}):
        assert not acoustic.streak([rows[0], rows[1] | change, rows[2]], "a", 0, 3, now)


@pytest.mark.parametrize("fault", ["", "motion", "no cancel ack", "latch", "lost contact", "operator", "deformation", "early shift"])
def test_controller_hold_keeps_guard_and_checks_pose_through_each_burst(monkeypatch, fault):
    now = [0]
    guard, calls = [], []
    ex = object.__new__(ArmExecutor)
    io = ex.io = SimpleNamespace(safety={}, latched=False, estop_ok=True, flag=lambda _: False,
                               cancel_confirmed=fault != "no cancel ack", latch_text=lambda: "stop")
    ex.feedback = lambda **_: None
    ex._touch_blind = ex._pictures_stopped = lambda: False
    ex.stopping = lambda: fault == "operator"
    ex.clock = SimpleNamespace(now=lambda: now[0])
    ex.kin = SimpleNamespace(fk=lambda q: q)
    pose = np.eye(4)
    io.observed = lambda **_: (pose.copy(), now[0])
    trial = acoustic.Comparison(ex, 24.)
    trial.watch = _watch(fault, now, calls)
    trial.token, trial.since = "a", None
    trial.traj = SimpleNamespace(phase=[P.PHASE_SETTLE, P.PHASE_TOUCH], t=[0., .5])
    trial.rows.append(_row(0))

    def request(req):
        calls.append(req["preset"])
        assert io.safety["guard_mode"] == names.GUARD_TIP_LAG
        future = Future()
        future.set_result(SimpleNamespace(result=SimpleNamespace(successful=True, reason=json.dumps({"target_mm": 24.}))))
        return future

    def tick(_):
        now[0] += 1
        row = _row(now[0], trial.token, calls[-1] if calls else "baseline")
        if fault == "motion" and calls:
            pose[0, 3] = .0003
        if calls and fault == "latch":
            io.latched, io.latch_reason = True, names.LATCH_ESTOP
        if calls and fault == "lost contact":
            row["center"] = False
        trial.rows.append(row)

    def write(guard_mode):
        guard.append(guard_mode)
        io.safety["guard_mode"] = guard_mode

    def execute(traj, should_stop, on_tick):
        on_tick(0)
        assert not should_stop()
        on_tick(1)
        for _ in range(4):
            tick(0)
            if should_stop():
                return "cancelled", 1, "stop"
        raise AssertionError("failed to stop")

    ex.node = SimpleNamespace(preset_request=request)
    io.execute, io.write = execute, write
    monkeypatch.setattr(acoustic, "time", SimpleNamespace(time_ns=lambda: now[0] * 75_000_000, sleep=tick,
                                                        monotonic=lambda: now[0] * .075, time=lambda: 0.))
    status, _, _ = ex.guarded(trial.traj, should_stop=trial.stop, on_cancel=trial.hold)
    assert guard == [names.GUARD_TIP_LAG, names.GUARD_NONE]
    _assert_outcome(fault, status, calls, trial)


def _watch(fault, now, calls):
    def movement(_, **kwargs):
        if fault == "early shift" and now[0] >= 3:
            return "sticker motion"
        return "sticker spacing changed" if fault == "deformation" and calls else ""

    return SimpleNamespace(problem=movement, observed_since=lambda _: True)


def _assert_outcome(fault, status, calls, trial):
    if not fault:
        assert status == "held" and calls == ["candidate", "baseline"]
        assert len(trial.record["views"][0]["repeat"]) == 5
    else:
        assert status != "held" and not trial.record["views"]
        if fault == "deformation":
            assert calls == ["candidate"]
        if fault in ("no cancel ack", "operator", "early shift"):
            assert not calls


@pytest.mark.parametrize(("above", "maximum", "expected"), [
    (.005, .025, .005), (.005, .003, .003), (.025, .025, .018),
    (0., .025, None), (.005, float("nan"), None),
])
def test_dry_descent_lifts_at_or_before_nominal_plane(monkeypatch, above, maximum, expected):
    import tatbot_motion

    planned, lifts = [], []
    touch = {"max_travel_m": maximum, "face_start_above_m": above, "face_slow_m_s": .001, "lift_m": .02}
    io = SimpleNamespace(seed=lambda: None, latched=False, estop_ok=True, flag=lambda _: False)
    ex = SimpleNamespace(motion={"touch": touch, "approach": {"standoff_m": .01}}, io=io,
                         kin=None, knots=lambda k: k, _touch_pictures=lambda *_: None, stopping=lambda: False,
                         _pictures_stopped=lambda: False, _height=lambda: 0.,
                         guarded=lambda *a, **k: ("ok", "done", None),
                         lift=lambda *a, distance_m: lifts.append(distance_m))
    monkeypatch.setattr(tatbot_motion, "plan_touch", lambda **kw: planned.append(kw["max_travel_m"]))
    trial = acoustic.Comparison(ex, 24.)
    trial.live_baseline = lambda _: True
    match = "without sustained" if expected else "positive finite"
    with pytest.raises(RuntimeError, match=match):
        trial.acquire(np.eye(4), None, 0)
    assert planned == ([expected] if expected else [])
    assert lifts == ([.02] if expected else [])
    assert not trial.record["complete"] and not trial.record["views"]


def test_real_comparison_requires_sticker_centers(monkeypatch):
    from tatbot_contracts import ros_program

    monkeypatch.setattr(ros_program, "validate_for_execution", lambda _: None)
    with pytest.raises(RuntimeError, match="sticker centers"):
        acoustic.check(SimpleNamespace(stack={"hardware": "real"}),
                       {"ops": [{"motion": "compare"}], "preparation": {}}, True, [], 0)


def test_guarded_lift_after_deformation(monkeypatch):
    import tatbot_motion

    lifts = []
    touch = {"max_travel_m": .005, "face_start_above_m": .005, "face_slow_m_s": .001, "lift_m": .02}
    io = SimpleNamespace(seed=lambda: None, latched=False, estop_ok=True, flag=lambda _: False)
    ex = SimpleNamespace(motion={"touch": touch, "approach": {"standoff_m": .01}}, io=io,
                         kin=None, knots=lambda k: k, _touch_pictures=lambda *_: None, stopping=lambda: False,
                         _pictures_stopped=lambda: False, _height=lambda: 0.,
                         guarded=lambda *a, **k: ("incomplete", "sticker motion", None),
                         lift=lambda *a, distance_m: lifts.append(distance_m))
    monkeypatch.setattr(tatbot_motion, "plan_touch", lambda **kw: None)
    trial = acoustic.Comparison(ex, 24.)
    trial.live_baseline = lambda _: True
    with pytest.raises(RuntimeError, match="sticker motion"):
        trial.acquire(np.eye(4), None, 0)
    assert lifts == [.02] and not trial.record["complete"]


def test_the_request_and_the_record_carry_the_tubes_size_and_the_pad(monkeypatch):
    asked = []

    def request(req):
        asked.append(req)
        future = Future()
        future.set_result(SimpleNamespace(result=SimpleNamespace(successful=True, reason="")))
        return future

    ex = SimpleNamespace(node=SimpleNamespace(preset_request=request))
    trial = acoustic.Comparison(ex, 36., diameter=6., pad_mm=20.)
    trial.request("baseline", "air")
    assert (asked[0]["target_mm"], asked[0]["diameter_mm"]) == (36., 6.)          # the receiver's, from the lens
    assert {k: trial.record[k] for k in ("target_mm", "diameter_mm", "pad_mm")} == {
        "target_mm": 36., "diameter_mm": 6., "pad_mm": 20.}
    plain = acoustic.Comparison(ex, 24.).record
    assert (plain["diameter_mm"], plain["pad_mm"]) == (5., 0.)
