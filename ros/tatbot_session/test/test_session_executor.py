"""ArmExecutor decisions without ROS I/O: latch mid-stroke -> aborted arc -> continue resumes there;
continue refused after the arm moved; resume timeout lands; pre-plan reuse versus dispatch drift; a page
that moves far is set up again; three touches fit the page plane; a Decide answers only the wait it was made for; a
latch in a stroke's final lift finishes the stroke; landing lifts a pen that is down first; a landed arm is refused
every goal. The arm I/O, kinematics and planner are small fakes;
the driver itself is only exercised on hardware and through the mock end-to-end test."""
from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import tatbot_motion
from tatbot_description import arm_model
from tatbot_session import executor as ex_mod
from tatbot_session import geometry, rules
from tatbot_session.ledger import Ledger
from tatbot_session.sim import DT_NS, SimClock

MOTION = {"approach": {"standoff_m": 0.010, "withdraw_m": 0.030, "final_m": 0.005}, "joint_speed": {"pen_up_rad_s": 1.0},
          "tip_speed": {"pen_up_max_m_s": 0.120},
          "pen": {"mode": "press", "press": {"lift_m": -0.002, "settle_s": 1.0},
                  "ride": {"fraction": 0.5, "settle_s": 0.0},
                  "trim": {"step_m": 0.0001, "limit_m": 0.004, "speed_m_s": 0.002, "min_s": 0.2, "lead_s": 0.1}},
          "touch": {"lift_m": 0.010, "max_travel_m": 0.040, "settle_s": 0.0},
          "corners": {"pen_up_m_s2": 0.010}, "dispatch_drift": {"start_tolerance_m": 0.0005},
          "resume_reapproach_m": 0.0005, "clik": {"joint_limit_margin_rad": 0.0333},
          "probe": {"axial_cap_m": 0.001, "lateral_cap_m": 0.0025, "slow_m_s": 0.001, "back_off_m": 0.003,
                    "clearance_m": 0.030}}
STACK = {"session": {"knot_rate_hz": 100, "resume_timeout_s": 300},
         "page": {"source": "fixed", "size_m": [0.100, 0.150], "clear_m": [0.062, 0.112], "replan_translation_m": 0.050,
                  "replan_rotation_rad": 0.17, "trim": {"xarm": [0.0, 0.0]}},
         "safety": {"landing": {"budget_s": 45.0}}}
LINE = {"op": "stroke", "id": "s0000", "closed": False, "points_m": [[0.0, 0.0], [0.02, 0.0]]}
LINE2 = {"op": "stroke", "id": "s0001", "closed": False, "points_m": [[0.0, 0.01], [0.02, 0.01]]}
# The constellation fixtures lay their stickers 8-20 mm along page -x and 20-32 mm along page +x from the page
# origin, and a placement refuses a stroke inside any sticker's quiet zone + margin
# (constellation.check_strokes_clear_of_stickers): this stroke runs in the clear lane between them, where LINE's
# far end would sit on sticker 415.
CLEAR_LINE = {"op": "stroke", "id": "s0000", "closed": False, "points_m": [[0.0, 0.0], [0.01, 0.0]]}


XARM = arm_model.load("ufactory-xarm7")
REST = np.array(XARM.rest)   # the landed sleep pose
POSTURE_TARGET = np.array(XARM.posture.target)   # the upright ready/CLIK posture target


class FakeKin:
    """A plant whose tip is q[:3], on the XARM's model (its revolute chain and carriage)."""
    arm, arm_model, n, revolute = "xarm", XARM, XARM.n, XARM.arm_index
    joint_names = tuple(f"xarm/j{i}" for i in range(7))
    lower, upper = np.full(7, -10.0), np.full(7, 10.0)

    def fk(self, q):
        out = np.eye(4)
        out[:3, 3] = np.asarray(q)[:3]
        return out


class FakeIO:
    def __init__(self):
        self.arm = "xarm"
        self.q = np.zeros(7)
        self.safety = {"estop_ok": 1.0, "latched": 0.0}
        self.script: list = []
        self.writes: list[dict] = []
        self.unlatches = 0
        self.lands = 0
        self.trip = None
        self.unlatch_delay = 0.0
        self.on_write = None
        self.executed: list = []
        self.active = self.active_start_s = None
        self.at_tick = {}         # index -> called at that tick, before a retarget (a key press mid-goal)
        self.replaced: list = []  # (elapsed, the replacement) for each retarget taken

    latched = property(lambda self: self.safety.get("latched", 0) >= 0.5)
    estop_ok = property(lambda self: self.safety.get("estop_ok", 1) >= 0.5)
    latch_reason = property(lambda self: int(self.safety.get("latch_reason", 0)))

    def flag(self, name, default=0.0):
        return self.safety.get(name, default) >= 0.5

    def latch_text(self):
        return "estop"

    def measured(self):
        return self.q.copy()

    def seed(self):
        return self.q.copy()

    def record(self, on):
        return []

    def trip_joints(self):
        return self.trip

    def write(self, **values):
        self.writes.append(values)
        if self.on_write:
            self.on_write(values)

    def wait(self, predicate, timeout):
        return predicate()

    def unlatch(self):
        time.sleep(self.unlatch_delay)
        self.unlatches += 1
        self.safety.update(latched=0.0, latch_reason=0.0)
        return True, "unlatched"

    def land(self, budget_s, on_text=None):
        self.lands += 1
        self.safety.update(landed=1.0)   # as the driver: landed and idle until it is woken
        return True, "landed and idle"

    def execute(self, traj, *, should_stop=None, on_tick=None, watch_latch=True, retarget=None):
        """Pop the next scripted outcome: (status, index, safety updates, q at the end); none left runs
        the trajectory to its end. Each tick in ArmIO._run's order: its on_tick, then the retarget offered at that
        knot's time, then the stop request (should_stop), which cancels it at that tick."""
        self.executed.append(traj)
        self.active, self.active_start_s = traj, time.monotonic()
        status, index, safety, q = self.script.pop(0) if self.script else ("ok", len(traj.t) - 1, {}, None)
        for i in range(index + 1):
            if on_tick:
                on_tick(i)
            if i in self.at_tick:
                self.at_tick.pop(i)()
            new = retarget(float(traj.t[i]), self.active) if retarget else None
            if new is not None:
                self.replaced.append((float(traj.t[i]), new))
                self.active = new
            if should_stop is not None and should_stop():
                status, index = "cancelled", i
                break
        self.safety.update(safety)
        self.q = np.asarray(q if q is not None else self.active.q[index], float)
        return status, index, "scripted"


class FakeNode:
    def __init__(self, camera):
        self.camera = camera
        self.page_info = {"source": "fixed", "pattern_id": "fixed_xarm"}
        self.later_info = None   # the page as the cameras report it after the first wait
        self.waits: list[float] = []
        self.since: list = []     # each wait's `since`: a pose measured after the arm cleared the overhead's view
        self.events: list[tuple] = []
        self.measured: list[tuple] = []   # (time.monotonic, base_from_page) the overhead measured
        self.marks: list[tuple] = []      # (time.monotonic, geometry.page_marks) of those it measured
        self.lone = None                  # the one sheet the overhead reads while the bridge has no page (base, m)
        self.in_view: list[tuple] = []    # (time, [base m, ...]) the sheets each turn read while the bridge had none
        self.chosen: list[tuple] = []     # (arm, xy m) of each sheet the bridge was asked to make the page
        self.world = np.linalg.inv(TILE_WORLD)   # base_from_world: _tile_seen's page at the base

    def event(self, kind, *, arm="", op_id="", text=""):
        self.events.append((kind, op_id, text))

    def wait_camera_page(self, arm, timeout, max_lost_s=None, should_stop=None, since=None):
        self.waits.append(timeout)
        self.since.append(since)
        if len(self.waits) > 1 and self.later_info is not None:
            self.page_info = self.later_info
        return self.camera, dict(self.page_info)

    def camera_page(self, arm):
        return self.camera, {}

    def lone_sheet(self, arm, since, count):
        return self.lone

    def choose_sheet(self, arm, xy_m):
        self.chosen.append((arm, np.asarray(xy_m, float)))

    def sheets_seen(self, arm, since):
        return [turn for t, turn in self.in_view if t > since]

    def measured_pages(self, arm, since):
        return [pose for t, pose in self.measured if t > since]

    def measured_marks(self, since):
        return [(t, marks) for t, marks in self.marks if t > since]

    def base_from_world(self, arm):
        return self.world


def line_traj(op, from_arc=0.0, n=11):
    """A plan whose tip runs along the stroke from from_arc (page = base, z = 0)."""
    pts = np.asarray(op["points_m"], float)
    length = geometry.stroke_length(pts)
    arc = np.linspace(from_arc, length, n)
    tip = np.column_stack([np.interp(arc, [0, length], pts[:, 0]), np.interp(arc, [0, length], pts[:, 1]),
                           np.zeros(n)])
    traj = stroke_plan(np.linspace(0, 1, n), tip, arc, np.full(n, 5, np.uint8))
    traj.info["point_arc_m"] = [0.0, length]
    return traj


def stroke_plan(t, tip, arc, phase):
    """A stroke plan over FakeKin (tip = q[:3]) with its depth axis, page z: a trim moves q[2]."""
    n = len(t)
    up = np.zeros((n, 7))
    up[:, 2] = 1.0
    return tatbot_motion.Trajectory(FakeKin.joint_names, np.asarray(t, float), np.column_stack([tip, np.zeros((n, 4))]),
                                    np.zeros((n, 7)), np.asarray(tip, float), np.asarray(arc, float),
                                    np.asarray(phase, np.uint8), axis=np.tile([0.0, 0.0, 1.0], (n, 1)), dq_dh=up)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    from tatbot_session import inspect as ins

    monkeypatch.setattr(ins, "open_wrist_camera", Mock(side_effect=RuntimeError("no device on the fake arm")))
    calls = []

    def plan_op(op, *, base_from_page, q_seed, kin, motion, speed_m_s, from_arc_m=0.0, pen_down_at_start=False,
                lift_at_end=True, pen=None, design_points_m=None, free_yaw_fallback=False):
        calls.append({"op": op["id"], "from_arc": from_arc_m, "pen_down": pen_down_at_start, "lift_at_end": lift_at_end,
                      "seed": q_seed.copy(), "pen": pen, "points": np.asarray(op["points_m"], float)})
        return line_traj(op, from_arc_m)

    monkeypatch.setattr(tatbot_motion, "plan_op", plan_op, raising=False)

    def joins(op, tip, *, base_from_page, motion, from_arc_m=0.0, pen=None, surface=None, lean=None, design_points_m=None):
        tol = motion["resume_reapproach_m"] if from_arc_m > 0 else motion["dispatch_drift"]["start_tolerance_m"]
        start = np.asarray(base_from_page, float) @ [*line_traj(op, from_arc_m, n=2).tip[0], 1.0]
        return float(np.linalg.norm(np.asarray(tip) - start[:3])) <= tol

    monkeypatch.setattr(tatbot_motion, "joins", joins, raising=False)
    monkeypatch.setattr(tatbot_motion, "to_knots", lambda traj, rate: traj, raising=False)
    monkeypatch.setattr(tatbot_motion, "dispatch_drift", lambda traj, q, kin, motion, pen_down=None:
                        {"ok": True, "joint_rad": 0.0, "tip_m": 0.0}, raising=False)
    monkeypatch.setattr(ex_mod.config, "fitted_tool", lambda repo, arm: "pen")
    lifts = []

    def plan_lift(*, q_seed, direction, distance_m, kin, motion, speed_m_s=None, clearance_m=0.0, free_yaw=False):
        lifts.append(distance_m)
        q = np.array([q_seed, q_seed], float)
        q[1, :3] += np.asarray(direction) * distance_m
        return SimpleNamespace(t=np.array([0.0, 1.0]), q=q, qd=np.zeros((2, 7)), tip=q[:, :3],
                               arc_m=np.full(2, np.nan), phase=np.full(2, 6, np.uint8))

    monkeypatch.setattr(tatbot_motion, "plan_lift", plan_lift, raising=False)
    hovers = []

    def plan_hover(op, *, base_from_page, q_seed, kin, motion, from_arc_m=0.0, pen=None, look_m=0.0, design_points_m=None):
        hovers.append({"op": op["id"], "start": np.asarray(op["points_m"][0], float), "seed": q_seed.copy(),
                       "look_m": look_m})
        q = np.array([q_seed, q_seed], float)
        q[1, :3] = [*op["points_m"][0], 0.01]
        return SimpleNamespace(t=np.array([0.0, 1.0]), q=q, qd=np.zeros((2, 7)), tip=q[:, :3],
                               arc_m=np.full(2, np.nan), phase=np.full(2, 1, np.uint8), info={"hover": True})

    monkeypatch.setattr(tatbot_motion, "plan_hover", plan_hover, raising=False)
    io, node = FakeIO(), FakeNode(np.eye(4))
    ex = ex_mod.ArmExecutor(node, io, FakeKin(), copy.deepcopy(MOTION), copy.deepcopy(STACK), tmp_path)
    ex.go_ready = lambda ledger=None, before=None: None
    ex.tool_id = "pen"
    yield SimpleNamespace(ex=ex, io=io, node=node, calls=calls, lifts=lifts, hovers=hovers,
                          ledger=Ledger(tmp_path / "ledger.jsonl"))
    ex._close_camera()


def draw_strokes(ex, program, ledger, *, from_op='', touch=False):
    """The stroke loop alone, for strokes of one resource (no tool change, no page row)."""
    import dataclasses

    ex.drawn = {}
    ex.prepare_pen(program)
    ex.setup_page(program, touch, ledger)
    if isinstance(ex.tracker, StubTracker) and not ex.page_record.get("touches"):
        ex.page_record["touches"] = [{"xy": [0.0, 0.0]}]
    ex.page_record["pen"] = dataclasses.asdict(ex.pen)
    ex.resource = {"id": "fitted", "dip": None, "tool": {}}
    program = {**program, "ops": [{"resource_id": "fitted", **op} for op in program["ops"]]}
    try:
        start = next((i for i, op in enumerate(program['ops']) if op['id'] == from_op), 0) if from_op else 0
        ex._run_ops(program, start, ledger)
    finally:
        ex.machine_off()
    return 'complete'


@pytest.mark.parametrize("wiring", [{}, {"_sensing": None}, {"_sensing": SimpleNamespace(wrist="none")}],
                         ids=["bare", "no-stack", "no-wrist"])
def test_camera_prewarm_without_real_wrist_opens_nothing(monkeypatch, wiring):
    from tatbot_session import state

    ex = state.bare(ex_mod.ArmExecutor)
    vars(ex).update(wiring)
    monkeypatch.setattr(threading.Thread, "start", lambda _: pytest.fail("started a camera thread"))
    ex._prewarm_camera()
    assert ex.take_camera() is None


def test_camera_handoff_waits_for_a_scheduled_stack_wrist_prewarm(setup, monkeypatch):
    # Schedule the worker without letting it run until the handoff waits for it.
    scheduled = []
    monkeypatch.setattr(threading.Thread, "start", lambda thread: scheduled.append(thread))
    monkeypatch.setattr(threading.Thread, "join", lambda thread: thread.run())
    ex = setup.ex
    ex.stack = {**ex.stack, "sensing": {"wrist": "real"}}
    camera = object()
    ex.wrist_camera = Mock(return_value=camera)
    ex._prewarm_camera()
    ex._prewarm_camera()
    ex.wrist_camera.assert_not_called()
    assert ex.take_camera() is camera
    assert len(scheduled) == 1
    assert ex.take_camera() is None
    ex.wrist_camera.assert_called_once_with("")


class Operator:
    """Sends Decides through ArmExecutor.decide, each once the executor waits (one wait's worth)."""

    def __init__(self, ex, *decisions):
        self.results: list = []
        self.thread = threading.Thread(target=self._run, args=(ex, decisions), daemon=True)
        self.thread.start()

    def _run(self, ex, decisions):
        for decision in decisions:
            deadline = time.monotonic() + 5.0
            while ex.waiting is None and time.monotonic() < deadline:
                time.sleep(0.002)
            self.results.append(ex.decide(decision, timeout=5.0))

    def replies(self):
        self.thread.join(10.0)
        return self.results


def test_latch_mid_stroke_then_continue_lifts_and_resumes_at_its_arc(setup):
    ex, io = setup.ex, setup.io
    latched = {"latched": 1.0, "latch_reason": 1.0, "estop_ok": 1.0}
    io.script = [("latched", 6, latched, [0.0121, 0.0, 0.0, 0, 0, 0, 0]), ("ok", 1, {}, None), ("ok", 10, {}, None)]
    operator = Operator(ex, rules.CONTINUE)
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert operator.replies() == [(True, "")]
    rows = setup.ledger.rows()
    assert [r["event"] for r in rows] == ["sent", "aborted", "decision", "sent", "done"]
    assert rows[1]["arc_m"] == pytest.approx(0.012) and rows[1]["reason"] == "latched: scripted"
    assert rows[3]["arc_m"] == pytest.approx(0.012) and rows[4]["arc_m"] == pytest.approx(0.02)
    for sent, row in ((rows[0], rows[1]), (rows[3], rows[4])):
        assert row["point_arc_m"] == pytest.approx([0.0, 0.02])  # full path on both dispatches
        assert sent["t_clock"] - 1e-6 <= row["line_start_s"] <= row["t_clock"] + 1e-6
        assert row["line"] and len(row["line_t"]) == len(row["line_arc"]) == len(row["line"]) and row["line_t"][0] == 0.0
        assert row["line_t"] == sorted(row["line_t"]) and row["line_arc"] == sorted(row["line_arc"])
    assert setup.lifts == [MOTION["touch"]["lift_m"]]                   # off the page along its normal first, so
    assert setup.calls[1]["from_arc"] == pytest.approx(0.012) and setup.calls[1]["pen_down"] is True   # it re-approaches
    assert np.allclose(setup.calls[1]["seed"][:3], [0.0121, 0.0, 0.010])
    assert io.unlatches == 1


def test_continue_is_refused_after_the_arm_moved_and_land_ends_the_draw(setup):
    ex, io = setup.ex, setup.io
    io.script = [("latched", 3, {"latched": 1.0, "latch_reason": 1.0}, [0.006, 0, 0, 0, 0, 0, 0])]
    real_measured = io.measured
    calls = {"n": 0}

    def drifting():  # the operator pushed the held arm 0.1 rad after the latch
        calls["n"] += 1
        q = real_measured()
        if calls["n"] > 2:
            q[3] += 0.1
        return q

    io.measured = drifting
    operator = Operator(ex, rules.CONTINUE, rules.LAND)
    with pytest.raises(ex_mod.Landed):
        draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False)
    (ok, why), landed = operator.replies()
    assert not ok and "moved" in why
    assert landed == (True, "")
    assert [r["event"] for r in setup.ledger.rows()] == ["sent", "aborted", "decision"]
    # the pen was down: landing unlatched with the hold goal and lifted to the standoff before the driver landed
    assert io.unlatches == 1 and setup.lifts == [pytest.approx(ex_mod.ArmExecutor.LAND_CLEAR_M)] and io.lands == 1


def test_continue_is_refused_while_the_estop_is_pressed(setup):
    ex, io = setup.ex, setup.io
    io.script = [("latched", 3, {"latched": 1.0, "latch_reason": 1.0, "estop_ok": 0.0}, None)]
    operator = Operator(ex, rules.CONTINUE, rules.LAND)
    with pytest.raises(ex_mod.Landed):
        draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False)
    refused, landed = operator.replies()
    assert "e-stop" in refused[1] and landed[0]
    assert io.unlatches == 0 and setup.lifts == []  # pressed: no lift, the driver lands from the hold


def test_resume_timeout_announces_and_lands(setup):
    ex, io = setup.ex, setup.io
    ex.stack = dict(STACK, session={"knot_rate_hz": 100, "resume_timeout_s": 0.2})
    io.script = [("latched", 3, {"latched": 1.0, "latch_reason": 1.0}, None)]
    with pytest.raises(ex_mod.Landed):
        draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False)
    assert any("after release: landing" in text for _, _, text in setup.node.events)


def test_an_estop_held_holds_the_arm_and_released_lands_it_with_no_decision(setup):
    """Owner, 2026-10-24: the arm holds while the e-stop is pressed and returns to its rest once it is released
    (session.estop_release land), lifted off the skin first; no decision is waited for. Another latch (a guard's)
    still waits for one, up to resume_timeout_s."""
    ex, io = setup.ex, setup.io
    ex.stack = dict(STACK, session={"knot_rate_hz": 100, "resume_timeout_s": 300, "estop_release": "land"})
    io.script = [("latched", 6, {"latched": 1.0, "latch_reason": 1.0, "estop_ok": 0.0}, [0.0121, 0.0, 0.0, 0, 0, 0, 0])]
    released = threading.Timer(0.4, lambda: io.safety.update(estop_ok=1.0))
    released.start()
    began = time.monotonic()
    with pytest.raises(ex_mod.Landed):
        draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False)
    released.join()
    assert time.monotonic() - began >= 0.4                              # held while pressed
    assert any("e-stop released: landing" in text for _, _, text in setup.node.events)
    assert [r["event"] for r in setup.ledger.rows()] == ["sent", "aborted"] and io.lands == 1
    io.safety.update(latched=1.0, latch_reason=float(ex_mod.names.LATCH_GUARD_TIP_LAG), estop_ok=1.0)
    assert not ex._estop_released()                                      # a guard's latch: a decision waits
    io.safety.update(latch_reason=1.0)
    assert ex._estop_released()
    ex.stack["session"]["estop_release"] = "decide"
    assert not ex._estop_released()


def test_preplan_is_used_unless_the_measured_pose_drifted(setup, monkeypatch):
    ex, io = setup.ex, setup.io
    io.script = [("ok", 10, {}, None), ("ok", 10, {}, None)]
    assert draw_strokes(ex, {"ops": [LINE, LINE2]}, setup.ledger, touch=False) == "complete"
    # s0001 was planned once, in the background, seeded at the end of s0000's plan
    assert [c["op"] for c in setup.calls] == ["s0000", "s0001"]
    assert np.allclose(setup.calls[1]["seed"][:3], [0.02, 0.0, 0.0])
    setup.calls.clear()
    monkeypatch.setattr(tatbot_motion, "dispatch_drift", lambda traj, q, kin, motion, pen_down=None:
                        {"ok": False, "joint_rad": 0.03, "tip_m": 0.004}, raising=False)
    io.script = [("ok", 10, {}, None), ("ok", 10, {}, None)]
    assert draw_strokes(ex, {"ops": [dict(LINE, id="s0002"), dict(LINE2, id="s0003")]}, setup.ledger, touch=False) == "complete"
    assert [c["op"] for c in setup.calls] == ["s0002", "s0003", "s0003"]  # the pre-plan drifted: planned again
    assert any(kind == "replan" and "drift" in text for kind, _, text in setup.node.events)


def test_keys_trim_the_cartridge_on_the_arm_a_step_at_a_time_within_its_limit(setup):
    """up and down move the cartridge's trim one pen.trim step within +-limit_m and reset sets 0, each change a
    ledger row; another cartridge keeps its own; without a running draw nothing is trimmed."""
    ex, events = setup.ex, setup.node.events
    ex.on_key("up")
    assert ex.trims == {} and "no draw is running" in events[-1][2]
    ex.resource, ex.ledger = {"id": "r1"}, setup.ledger
    for key in ("up", "up", "up", "down"):
        ex.on_key(key)
    assert ex.trim_target() == pytest.approx(0.0002) and events[-1][:1] == ("pen_trim",)
    assert events[-1][2] == "r1 +0.20 mm of ±4.0"
    for _ in range(45):
        ex.on_key("down")
    assert ex.trim_target() == pytest.approx(-0.004) and events[-1][2] == "r1 stays -4.00 mm: its limit of ±4.0"
    ex.resource = {"id": "r2"}
    ex.on_key("up")
    ex.resource = {"id": "r1"}
    ex.on_key("reset")
    assert ex.trims == {"r1": 0.0, "r2": pytest.approx(0.0001)}
    rows = [(r["resource"], r["trim_m"]) for r in setup.ledger.rows() if r["event"] == "pen_trim"]
    assert len(rows) == 4 + 42 + 2 and rows[-2:] == [("r2", 0.0001), ("r1", 0.0)]


def test_enter_continues_a_waiting_latch_and_says_when_nothing_waits(setup):
    ex, io, events = setup.ex, setup.io, setup.node.events
    ex.on_key("enter")
    assert events[-1][0] == "decision" and events[-1][2].startswith("enter: ")
    io.safety.update(landed=1.0)
    ex.on_key("enter")   # a cartridge swap's: client draw resumes the run
    assert len(events) == 1
    io.safety.update(landed=0.0)
    io.script = [("latched", 3, {"latched": 1.0, "latch_reason": 1.0}, None)]

    def press():
        deadline = time.monotonic() + 5.0
        while ex.waiting is None and time.monotonic() < deadline:
            time.sleep(0.002)
        ex.on_key("enter")

    thread = threading.Thread(target=press, daemon=True)
    thread.start()
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    thread.join(5.0)
    assert io.unlatches == 1 and [r["event"] for r in setup.ledger.rows()][-3:] == ["decision", "sent", "done"]


RIDE = {**MOTION, "pen": {**MOTION["pen"], "mode": "ride"}}
# A pen whose tip stands out of its tube at the top of its stroke and has no needles (no shipped datasheet does).
PEN = SimpleNamespace(tool_id="pen", stroke_m=0.0035, tip_out_at_top_m=0.002)
PROGRAM_TOOL = {"id": "pen"}


class Switch:
    """The machine's switch: `log` holds every change asked for; starts=False never reports it running."""

    def __init__(self, starts=True):
        self.on, self.log, self.starts = False, [], starts

    def set(self, on):
        if on != self.on:
            self.log.append(on)
        self.on = on

    def request(self, on):
        self.set(on)
        reply = Future()
        reply.set_result(self.starts or not on)
        return reply

    def wait(self, on, timeout_s):
        return self.request(on).result(timeout_s)

    def is_off(self):
        return not self.on

    def why_off(self):
        return "the e-stop is pressed"


@pytest.fixture
def riding(setup, monkeypatch):
    monkeypatch.setattr(ex_mod.config, "tool_datasheet", lambda repo, tool_id, arm=None: PEN)
    setup.ex.motion, setup.ex.machine = RIDE, Switch()
    return setup


NEEDLES = SimpleNamespace(tool_id="lutin-3rl-bugpin", stroke_m=0.004, tip_out_at_top_m=None,
                          raw={"calibration": {"contact_reference": "tube_end"}, "needle_reach_mm": 4.0})


def _needles(setup, monkeypatch):
    """A needle cartridge on the arm (the 3RL's stroke and reach), riding, its machine's switch answering."""
    monkeypatch.setattr(ex_mod.config, "tool_datasheet", lambda repo, tool_id, arm=None: NEEDLES)
    setup.ex.machine = Switch()


def _trims_sent(ledger, executed):
    """{op: (its sent row's trim_cap_m, the trim its goal went to, its ride's fold out)} of every stroke goal."""
    goals = [goal for goal in executed if "trim" in (getattr(goal, "info", None) or {})]
    rows = [row for row in ledger.rows() if row.get("event") == "sent"]
    return {row["op"]: (row.get("trim_cap_m"), goal.info["trim"].end_m - row.get("fold_m", 0.0))
            for row, goal in zip(rows, goals, strict=True)}


def test_a_riding_pen_runs_the_machine_for_its_strokes_and_stops_it_whenever_the_loop_waits_or_ends(riding):
    ex, io, node = riding.ex, riding.io, riding.node
    latched = {"latched": 1.0, "latch_reason": 1.0, "estop_ok": 1.0}
    io.script = [("latched", 6, latched, [0.0121, 0.0, 0.0, 0, 0, 0, 0]), ("ok", 1, {}, None), ("ok", 10, {}, None),
                 ("ok", 10, {}, None)]
    operator = Operator(ex, rules.CONTINUE)
    assert draw_strokes(ex, {"ops": [LINE, LINE2], "tool": PROGRAM_TOOL}, riding.ledger, touch=False) == "complete"
    assert operator.replies() == [(True, "")]
    # on for s0000, off while the latch waits, on again for the rest of it and s0001, off at the end
    assert ex.machine.log == [True, False, True, False]
    kinds = [(kind, text) for kind, _, text in node.events]
    assert kinds.index(("machine", "machine on")) < kinds.index(next(k for k in kinds if k[0] == "op_sent"))
    assert all(c["pen"].machine and c["pen"].height_m == pytest.approx(0.00175) for c in riding.calls)
    assert ("page", "pen down: " + ex.pen.describe()) in kinds and ex.page_record["pen"]["mode"] == "ride"
    ex.motion = MOTION   # press: the machine stays off
    assert draw_strokes(ex, {"ops": [dict(LINE, id="s0002")]}, riding.ledger, touch=False) == "complete"
    assert not riding.calls[-1]["pen"].machine and ex.machine.log == [True, False, True, False]


def test_a_riding_draw_arms_the_snag_guard_before_its_first_stroke_and_keeps_it_through_its_lifts(riding):
    ex, io = riding.ex, riding.io
    writes = []   # (guard level, goals sent before it)
    io.on_write = lambda values: writes.append((values.get("guard_mode"), len(io.executed)))
    assert draw_strokes(ex, {"ops": [LINE, LINE2], "tool": PROGRAM_TOOL}, riding.ledger, touch=False) == "complete"
    assert writes == [(0, 0), (3, 0)] and len(io.executed) == 2   # disarmed by the setup, armed once for both strokes
    ex.motion = MOTION   # press: the setup disarms it and nothing arms it
    assert draw_strokes(ex, {"ops": [dict(LINE, id="s0002")]}, riding.ledger, touch=False) == "complete"
    assert writes[2:] == [(0, 2)]


SNAG = {"latched": 1.0, "latch_reason": float(ex_mod.names.LATCH_GUARD_SNAG), "estop_ok": 1.0}
IN_SKIN = [0.0121, 0.0, -0.0005, 0, 0, 0, 0]   # the needle stopped half a millimetre in


def _pen_down(monkeypatch):
    """FakeKin's tool pointing down the page's normal, as the real tcp's z does: along the pen out is up."""
    def fk(self, q):
        out = np.diag([1.0, -1.0, -1.0, 1.0])
        out[:3, 3] = np.asarray(q)[:3]
        return out
    monkeypatch.setattr(FakeKin, "fk", fk)


def test_a_snag_trip_withdraws_the_needle_along_the_pen_at_once_and_goes_on_measured_again(riding, monkeypatch):
    """A snag trip left the needle where it stopped, maybe in the skin with the machine off, until someone decided (up
    to resume_timeout_s). It comes out at once a standoff along the pen, the latch released as a continue releases it,
    the guard still armed, no decision asked; then the stroke goes on from the trip's arc as after any continue: the
    hover measures over where it goes on, and the needle goes down from there."""
    ex, io, node = riding.ex, riding.io, riding.node
    _pen_down(monkeypatch)
    ex.tracker = StubTracker([0.0, 0.0])
    ex.stack = {**STACK, "page": {**STACK["page"], "track": {"hover_stop": True, "second_view_m": 0.005}}}   # a copy
    ex.motion = {**RIDE, "approach": {**RIDE["approach"], "final_m": 0.005}}
    io.q = np.array([0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0])
    io.script = [("ok", 1, {}, None), ("latched", 6, SNAG, IN_SKIN), ("ok", 1, {}, None), ("ok", 1, {}, None),
                 ("ok", 10, {}, UP)]                                   # hover, the trip, withdraw, hover, the rest
    assert draw_strokes(ex, {"ops": [LINE], "tool": PROGRAM_TOOL}, riding.ledger, touch=False) == "complete"
    withdraw = io.executed[2]
    assert np.allclose(withdraw.tip[-1] - withdraw.tip[0], [0.0, 0.0, MOTION["approach"]["standoff_m"]])   # along the pen
    assert riding.lifts == [MOTION["approach"]["standoff_m"]] and io.unlatches == 1 and ex.waiting is None
    assert [r["event"] for r in riding.ledger.rows()] == ["sent", "aborted", "sent", "done"]       # no decision
    assert [h[0] for h in ex.tracker.hovers] == ["s0000-hover", "s0000-hover"]
    assert np.allclose(ex.tracker.hovers[1][2], [0.012, 0.0], atol=2e-4)                         # over the trip's arc
    assert riding.calls[-1]["from_arc"] == pytest.approx(0.012, abs=2e-4)
    assert ex.machine.log == [True, False, True, False] and io.writes == [{"guard_mode": 0}, {"guard_mode": 3}]   # armed
    assert any(kind == "latched" and text.startswith("snag guard:") and "withdrawn along the pen" in text
               for kind, _, text in node.events)


def test_a_second_snag_on_a_stroke_sets_the_page_up_again_and_a_third_waits_with_the_needle_out(riding, monkeypatch):
    ex, io, node = riding.ex, riding.io, riding.node
    _pen_down(monkeypatch)
    pages = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append(why))
    trip = ("latched", 6, SNAG, IN_SKIN)
    io.script = [trip, ("ok", 1, {}, None)] * 3 + [("ok", 10, {}, None)]
    operator = Operator(ex, rules.CONTINUE)
    assert draw_strokes(ex, {"ops": [LINE], "tool": PROGRAM_TOOL}, riding.ledger, touch=False) == "complete"
    assert operator.replies() == [(True, "")] and riding.lifts == [MOTION["approach"]["standoff_m"]] * 3
    assert pages == ["the snag guard tripped twice on s0000"]                     # each withdrawn, the second set up
    assert [r["event"] for r in riding.ledger.rows()] == ["sent", "aborted"] * 3 + ["decision", "sent", "done"]
    assert "trip" not in node.events[0][2] and "continue goes on, land lands" in [
        text for kind, _, text in node.events if kind == "latched"][-1]


@pytest.mark.parametrize("refused", ["held", "estop"])
def test_a_snag_withdraw_the_work_holds_or_the_estop_refuses_waits_and_land_withdraws_again(riding, monkeypatch, refused):
    """A needle the work still holds trips the withdraw too: the arm holds there for a person to free the needle, as
    with the e-stop pressed (no lift at all). Land then withdraws the needle a standoff along the pen under the guard,
    and lands only once that lift comes free; a needle still held trips it, and the arm holds there."""
    ex, io, node = riding.ex, riding.io, riding.node
    _pen_down(monkeypatch)
    if refused == "held":
        io.script = [("latched", 6, SNAG, IN_SKIN), ("latched", 0, SNAG, None), ("latched", 0, SNAG, None)]
    else:
        io.script = [("latched", 6, {**SNAG, "estop_ok": 0.0}, IN_SKIN)]
    operator = Operator(ex, rules.LAND)
    with pytest.raises(ex_mod.Landed, match="the snag guard held the lift" if refused == "held" else ""):
        draw_strokes(ex, {"ops": [LINE], "tool": PROGRAM_TOOL}, riding.ledger, touch=False)
    assert operator.replies() == [(True, "")]
    said = [text for kind, _, text in node.events if kind == "latched" and text.startswith("snag guard:")]
    assert "not withdrawn" in said[0] and "free the needle" in said[0] and ex.machine.log == [True, False]
    if refused == "held":
        assert riding.lifts == [0.010, 0.010] and io.lands == 0 and io.latched and io.writes[-1] == {"guard_mode": 3}
    else:
        assert "e-stop" in said[0] and riding.lifts == [] and io.lands == 1 and io.unlatches == 0


def test_a_draw_refuses_before_any_motion_a_program_for_another_tool_and_a_ride_it_cannot_give(riding, monkeypatch):
    ex, io = riding.ex, riding.io
    with pytest.raises(RuntimeError, match="prepared for lutin-3rl-bugpin"):
        draw_strokes(ex, {"ops": [LINE], "tool": {"id": "lutin-3rl-bugpin"}}, riding.ledger, touch=False)
    monkeypatch.setattr(ex_mod.config, "tool_datasheet", lambda repo, tool_id, arm=None: SimpleNamespace(
        tool_id=tool_id, stroke_m=0.0035, tip_out_at_top_m=None))
    with pytest.raises(ValueError, match="tip_out_at_top_mm"):
        draw_strokes(ex, {"ops": [LINE], "tool": PROGRAM_TOOL}, riding.ledger, touch=False)
    monkeypatch.setattr(ex_mod.config, "tool_datasheet", lambda repo, tool_id, arm=None: PEN)
    ex.machine = None
    with pytest.raises(RuntimeError, match="switches none"):
        draw_strokes(ex, {"ops": [LINE], "tool": PROGRAM_TOOL}, riding.ledger, touch=False)
    assert io.executed == []


def test_a_machine_that_does_not_start_pauses_the_run(riding):
    ex, node = riding.ex, riding.node
    ex.machine = Switch(starts=False)
    operator = Operator(ex, rules.LAND)
    with pytest.raises(ex_mod.Landed):
        draw_strokes(ex, {"ops": [LINE], "tool": PROGRAM_TOOL}, riding.ledger, touch=False)
    assert operator.replies() == [(True, "")]
    assert not ex.machine.on and not any(kind == "op_sent" for kind, _, _ in node.events)
    assert ("pause", "the tattoo machine did not start: the e-stop is pressed; continue asks again, land lands") in [
        (kind, text) for kind, _, text in node.events]


def test_machine_running_never_powers_a_latched_or_errored_arm(riding):
    """A controller error or driver latch arriving before a riding op must never power the tattoo machine on."""
    ex, io, node = riding.ex, riding.io, riding.node
    io.safety.update(latched=1.0, latch_reason=float(ex_mod.names.LATCH_CONTROLLER_ERROR), controller_error=1.0)
    with pytest.raises(ex_mod.Landed):
        ex.machine_running("s0000", 0, riding.ledger, again=False)
    assert ex.machine.log == [] and not ex.machine.on
    assert not any(kind == "machine" and text == "machine on" for kind, _, text in node.events)
    # A non-controller latch released via continue still never powers the machine on before re-measuring (again=False).
    io.safety.update(latched=1.0, latch_reason=float(ex_mod.names.LATCH_ESTOP), controller_error=0.0, estop_ok=1.0)
    operator = Operator(ex, rules.CONTINUE)
    assert ex.machine_running("s0000", 0, riding.ledger, again=False) is False
    assert operator.replies() == [(True, "")] and ex.machine.log == [] and not io.latched


@pytest.mark.parametrize("reading", [{"controller_error": 1.0}, {"estop_ok": 0.0}])
def test_a_single_blocking_reading_prevents_a_machine_start(riding, reading):
    ex = riding.ex
    ex.io.safety.update(reading)
    waits = []
    ex.wait_decision = lambda kind, *_: waits.append(kind) or rules.LAND
    with pytest.raises(ex_mod.Landed):
        ex.machine_running("s", 0, riding.ledger, again=False)
    assert waits == ["latched"] and ex.machine.log == []


@pytest.mark.parametrize("confirmed", [True, False])
def test_a_trip_during_machine_confirmation_is_decided_once_even_if_it_clears(riding, confirmed):
    ex, switch = riding.ex, riding.ex.machine
    request, set_power = switch.request, switch.set
    waits = []

    def trip(on):
        assert not switch.log, "machine restarted before remeasurement"
        switch.starts = confirmed
        reply = request(on)
        ex.io.safety["controller_error"] = 1.0
        return reply

    def release_on_stop(on):
        set_power(on)
        if not on:
            ex.io.safety["controller_error"] = 0.0

    switch.request, switch.set = trip, release_on_stop
    ex.wait_decision = lambda kind, *_: waits.append(kind) or rules.CONTINUE
    assert ex.machine_running("s", 0, riding.ledger, again=False) is False
    assert waits == ["latched"] and switch.log == [True, False]
    assert not any(kind == "pause" for kind, _, _ in riding.node.events)
    events = [text for kind, _, text in riding.node.events if kind == "machine"]
    assert events == (["machine on", "machine off"] if confirmed else ["machine off"])


def test_a_failed_machine_confirmation_with_controller_error_ends_the_run(riding):
    ex, switch = riding.ex, riding.ex.machine
    request, wait_decision = switch.request, ex.wait_decision

    def trip(on):
        switch.starts = False
        ex.io.safety["controller_error"] = 1.0
        return request(on)

    def latched(kind, *args):
        assert kind == "latched", "a controller error must end the run without waiting for an ordinary pause decision"
        return wait_decision(kind, *args)

    switch.request, ex.wait_decision = trip, latched
    with pytest.raises(ex_mod.Landed, match="controller reports an error"):
        ex.machine_running("s", 0, riding.ledger, again=False)
    assert switch.log == [True, False] and not ex.io.executed


def test_machine_start_and_latch_callback_order_their_commands(riding):
    """Hold the switch just before it takes on. The callback either contends for the command lock or finishes."""
    ex, switch = riding.ex, riding.ex.machine
    issuing, callback_at_lock = threading.Event(), threading.Event()
    lock = threading.Lock()
    commands = []

    class CommandLock:
        def __enter__(self):
            if threading.current_thread() is callback:
                callback_at_lock.set()
            lock.acquire()

        def __exit__(self, *_):
            lock.release()

    def trip():
        if issuing.wait(5):
            ex.io.safety.update(latched=1.0, controller_error=1.0)
            ex.machine_off()
            commands.append("callback finished")
            callback_at_lock.set()

    def set_power(on):
        if on:
            issuing.set()
            assert callback_at_lock.wait(5)
        commands.append(on)
        switch.on = on

    ex._machine_lock, switch.set = CommandLock(), set_power
    callback = threading.Thread(target=trip)
    callback.start()
    try:
        with pytest.raises(ex_mod.Landed):
            ex.machine_running("s", 0, riding.ledger, again=False)
    finally:
        callback.join(5)
    assert commands == [True, False, "callback finished"]
    events = [text for kind, _, text in riding.node.events if kind == "machine"]
    assert events == ["machine on", "machine off"]


@pytest.mark.parametrize("confirmed", [False, True])
def test_machine_stop_releases_a_start_waiting_for_its_reply(riding, confirmed):
    """Complete the latch callback as the caller enters the confirmation wait."""
    ex, switch = riding.ex, riding.ex.machine
    reply, entering_wait, stopped = Future(), threading.Event(), threading.Event()
    set_power, waits = switch.set, []

    def request(on):
        assert not stopped.is_set(), "on requested after the latch callback returned"
        set_power(on)
        if confirmed:
            reply.set_result(True)
        return reply

    def set_off(on):
        set_power(on)
        if not reply.done():
            reply.set_result(False)

    def confirm_s():
        entering_wait.set()
        assert stopped.wait(5), "the latch callback could not stop an outstanding request"
        return 1.0

    def stop():
        if entering_wait.wait(5):
            ex.io.safety["latched"] = 1.0
            ex.machine_off()
            ex.io.safety["latched"] = 0.0
            stopped.set()

    switch.request, switch.set, ex._confirm_s = request, set_off, confirm_s
    ex.wait_decision = lambda kind, *_: waits.append(kind) or rules.CONTINUE
    callback = threading.Thread(target=stop)
    callback.start()
    try:
        assert ex.machine_running("s", 0, riding.ledger, again=False) is False
    finally:
        callback.join(5)
    assert reply.result(timeout=0) is confirmed and switch.log == [True, False] and waits == ["latched"]
    events = [text for kind, _, text in riding.node.events if kind == "machine"]
    assert events == (["machine on", "machine off"] if confirmed else ["machine off"])


def test_dip_phase_never_powers_the_machine_when_already_latched(riding, monkeypatch):
    """If the arm latches at the end of a dip descent (e.g. a controller collision trip), entering dwell must return
    latched without starting the tattoo machine or planning a dwell goal."""
    from tatbot_session import cap

    ex, io = riding.ex, riding.io
    io.safety.update(latched=1.0, latch_reason=float(ex_mod.names.LATCH_CONTROLLER_ERROR), controller_error=1.0)
    cycle = object.__new__(cap.Cycle)
    cycle.ex, cycle.op_id, cycle.index, cycle.ledger = ex, "t0000", 0, riding.ledger
    cycle.machine, cycle.dip = True, SimpleNamespace(cap=SimpleNamespace(slot="rinse_cup"))
    monkeypatch.setattr(cycle, "plan", lambda *args: pytest.fail("planned a dwell on a latched arm"))
    status, text = cycle.phase("dwell")
    assert (status, text) == ("latched", io.latch_text())
    assert ex.machine.log == [] and not ex.machine.on and io.executed == []
    rows = [r for r in riding.ledger.rows() if r["event"] == "dip_phase"]
    assert len(rows) == 1 and rows[0]["phase"] == "dwell" and rows[0]["status"] == "latched"


def _touching_a_tilted_page(setup, monkeypatch):
    """Touches that trip on a page tilted from the camera's: (camera, the page's normal, the contacts as they come)."""
    ex, io = setup.ex, setup.io
    camera = geometry.rpy_matrix([0.37, -0.23, 0.045], [0, 0, 0])  # the camera reads the page 12 mm high
    setup.node.camera = camera
    tilt = geometry.rpy_matrix([0, 0, 0], [0.02, -0.01, 0])[:3, 2]
    anchor = np.array([0.37, -0.23, 0.033])
    seen = []

    def plan_touch(*, q_seed, start_base_from_tcp, direction, max_travel_m, kin, motion, prior_distance_m=None,
                   speed_m_s=None):
        start = start_base_from_tcp[:3, 3]
        depth = (tilt @ (start - anchor)) / (tilt @ -direction)  # where the descent meets the tilted page
        contact = start + depth * direction
        seen.append(contact)
        io.trip = np.concatenate([contact, np.zeros(4)])
        io.script.append(("latched", 1, {"latched": 1.0, "latch_reason": 6.0}, io.trip))
        return SimpleNamespace(t=np.array([0.0, 1.0]), phase=np.array([3, 7], np.uint8), q=np.zeros((2, 7)))

    monkeypatch.setattr(tatbot_motion, "plan_touch", plan_touch, raising=False)
    monkeypatch.setattr(ex, "lift", lambda what, ledger=None: None)
    ex.stack = {**ex.stack, "touch": {"fit_tilt": True}}
    return camera, tilt, seen


def test_three_touches_fit_the_page_plane(setup, monkeypatch):
    ex, io = setup.ex, setup.io
    camera, tilt, seen = _touching_a_tilted_page(setup, monkeypatch)
    ex.setup_page({"ops": [LINE]}, True)
    assert len(ex.page_record["touches"]) == 3 and io.unlatches == 7   # three trips find the paper, two each after
    assert {"guard_mode": 1} in io.writes and io.writes[-1] == {"guard_mode": 0}
    used = ex.used()
    assert np.allclose(used[:3, 2], tilt, atol=1e-9)
    for contact in seen:
        assert abs(tilt @ (contact - used[:3, 3])) < 1e-9  # every touch lies on the used page plane
    assert np.allclose(used[:2, 3], camera[:2, 3], atol=5e-4)  # x, y still the camera's


def test_a_set_up_the_surface_refuses_leaves_no_page_for_a_later_reader(setup, monkeypatch):
    """2026-11-05: `tatbot ros inspect` took a refused set-up's page for the run's, and that page stood on its edge."""
    ex = setup.ex
    _touching_a_tilted_page(setup, monkeypatch)

    def refuse(program, ledger=None):
        raise RuntimeError("the drawing reaches past every gauge hold")

    monkeypatch.setattr(ex, "_fit_surface", refuse)
    with pytest.raises(RuntimeError, match="reaches past"):
        ex.setup_page({"ops": [LINE]}, True)
    assert "plane" not in ex.page_record and "used" not in ex.page_record


def test_a_touch_counts_the_trips_on_the_paper_and_the_next_run_starts_from_it(setup, monkeypatch):
    """2026-10-03: the guard's torque force tripped 11 of 16 trips in the air, 9-25 mm over the paper, and two in the
    air met within 1.3 mm. Unknown, the paper is three trips within confirm_tol_m of the lowest, each further descent
    3 mm over the lowest and turned; known, two, and a trip over it by more than known_band_m is not counted. The
    next run starts from the paper this one found; a trip under that drops it and searches again."""
    ex, io = setup.ex, setup.io
    setup.node.camera = geometry.rpy_matrix([0.37, -0.23, 0.045], [0, 0, 0])   # the cameras' page, 12 mm high
    page, air = {"z": 0.033}, []    # the paper; how far each descent goes before a trip in the air (None: to the paper)
    starts, turns, lifts = [], [], []

    def plan_touch(*, q_seed, start_base_from_tcp, direction, max_travel_m, kin, motion, prior_distance_m=None,
                   speed_m_s=None):
        start = start_base_from_tcp[:3, 3]
        starts.append(float(start[2]))
        turns.append(round(float(np.degrees(np.arctan2(start_base_from_tcp[1, 0], start_base_from_tcp[0, 0]))), 6))
        early = air.pop(0) if air else None
        contact = start + (start[2] - page["z"] if early is None else early) * direction
        io.trip = np.concatenate([contact, np.zeros(4)])
        io.script.append(("latched", 1, {"latched": 1.0, "latch_reason": 6.0}, io.trip))
        return SimpleNamespace(t=np.array([0.0, 1.0]), phase=np.array([3, 7], np.uint8), q=np.zeros((2, 7)))

    monkeypatch.setattr(tatbot_motion, "plan_touch", plan_touch, raising=False)
    monkeypatch.setattr(ex, "lift", lambda what, ledger=None: lifts.append(what))
    ex.stack = {**ex.stack, "touch": {"fit_tilt": True}}
    air[:] = [0.002]                             # touch 0 trips in the air 8 mm over the prior, then meets the paper
    ex.setup_page({"ops": [LINE]}, True)
    trips = [t["trips_m"] for t in ex.page_record["touches"]]
    assert trips == [pytest.approx([0.008, -0.012, -0.012, -0.012]), pytest.approx([-0.012] * 2),
                     pytest.approx([-0.012] * 2)]                     # the next touches know the paper: two each
    assert io.unlatches == 8 and len(lifts) == 8    # lifted after every trip: no descent from a loaded pose
    assert starts[:5] == pytest.approx([0.055, 0.056, 0.036, 0.036, 0.037])   # 3 mm over the lowest; 4 over the paper
    assert turns[:5] == [turns[0], turns[0] - 20.0, turns[0] + 20.0, turns[0] - 20.0, turns[0]]
    assert ex.used()[2, 3] == pytest.approx(0.033)                   # the plane through the paper, not the air

    page["z"] = 0.028                            # the next run: the paper 5 mm under where the last touches found it
    ex.setup_page({"ops": [LINE]}, True)
    assert ex.page_record["carried"]["offset_m"] == pytest.approx(-0.012)
    assert [len(t["trips_m"]) for t in ex.page_record["touches"]] == [3, 2, 2]
    assert any("under the known paper" in text for _, _, text in setup.node.events)
    assert ex.used()[2, 3] == pytest.approx(0.028)

    air[:] = [0.0005] * 6                        # every trip 3.5 mm over the known paper: in the air, refused
    with pytest.raises(RuntimeError, match="no paper in 6 trips.*tripping in the air"):
        ex.setup_page({"ops": [LINE]}, True)


def probe_plan(monkeypatch, seen):
    """plan_touch as a settle, a fast leg to 4 mm short of the prior, and the slow leg to its end."""
    def plan_touch(*, q_seed, start_base_from_tcp, direction, max_travel_m, kin, motion, prior_distance_m=None,
                   speed_m_s=None, via=None, keep_contact_feed=False):
        seen.append({"keep_feed": keep_contact_feed, "travel": max_travel_m, "prior": prior_distance_m, "speed": speed_m_s,
                     "via": [np.round(v, 6).tolist() for v in via or []]})
        prior = prior_distance_m if prior_distance_m is not None else 0.0
        along = np.array([0.0, 0.0, prior - 0.004, prior, max_travel_m])
        tip = start_base_from_tcp[:3, 3] + np.outer(along, direction)
        return SimpleNamespace(t=np.arange(5.0), phase=np.array([4, 4, 3, 7, 7], np.uint8), tip=tip,
                               q=np.column_stack([tip, np.zeros((5, 4))]), qd=np.zeros((5, 7)))

    monkeypatch.setattr(tatbot_motion, "plan_touch", plan_touch, raising=False)


def test_a_probe_touch_arms_at_rest_latches_the_edge_joints_backs_out_and_sees_the_release(setup, monkeypatch):
    ex, io = setup.ex, setup.io
    seen = []
    probe_plan(monkeypatch, seen)
    start, side = np.eye(4), np.array([1.0, 0.0, 0.0])
    start[:3, 3] = [0.30, 0.0, 0.10]
    edge = np.array([0.3052, 0.0, 0.10, 0, 0, 0, 0])   # the driver's joints at the kernel edge
    io.trip = edge
    io.script = [("latched", 3, {"latched": 1.0, "latch_reason": 7.0, "guard_tripped": 1.0, "probe_triggered": 1.0},
                  edge + [0.0003, 0, 0, 0, 0, 0, 0]),
                 ("ok", 1, {"probe_triggered": 0.0}, None)]   # the back-off releases the stylus
    out = ex.touch_single(start, side, 0.0, 0.0, guard=2, prior_distance_m=0.006)
    assert io.writes[0] == {"guard_mode": 2} and io.writes[-1] == {"guard_mode": 0}  # armed before the plan
    assert seen == [{"keep_feed": True, "travel": pytest.approx(0.006 + 0.0025), "prior": 0.006, "speed": 0.001,
                     "via": [[0.0, 0.0, 0.13], [0.3, 0.0, 0.13]]}]   # up, across, then down onto the start
    assert out["tripped"] and np.allclose(out["q"], edge) and np.allclose(out["contact"][:3, 3], edge[:3])
    assert out["phase"] == 7 and io.unlatches == 1
    assert setup.lifts == [0.003] and np.allclose(out["back_off"]["direction"], -side)


def test_a_probe_that_is_silent_or_already_triggered_refuses_before_any_motion(setup, monkeypatch):
    ex, io = setup.ex, setup.io
    probe_plan(monkeypatch, [])

    def refuse(values):
        if values.get("guard_mode") == 2:
            io.safety.update(latched=1.0, latch_reason=7.0, guard_tripped=0.0, probe_triggered=1.0)

    io.on_write = refuse
    with pytest.raises(RuntimeError, match="read triggered when armed"):
        ex.touch_single(np.eye(4), np.array([0.0, 0.0, -1.0]), 0.0, 0.0, guard=2, prior_distance_m=0.005)
    assert io.executed == [] and io.unlatches == 1 and not io.latched and setup.lifts == []
    with pytest.raises(ValueError, match="prior_distance_m"):
        ex.touch_single(np.eye(4), np.array([0.0, 0.0, -1.0]), 0.0, 0.0, guard=2)


def test_a_probe_touch_that_reaches_its_cap_is_a_missing_trigger_and_backs_out(setup, monkeypatch):
    ex, io = setup.ex, setup.io
    seen = []
    probe_plan(monkeypatch, seen)
    out = ex.touch_single(np.eye(4), np.array([0.0, 0.0, -1.0]), 0.0, 0.0, guard=2, prior_distance_m=0.005)
    assert not out["tripped"] and seen[0]["travel"] == pytest.approx(0.006)
    # a contact too shallow to trip must not be left pressed: the tool backs out as after a trip
    assert io.unlatches == 0 and setup.lifts == [0.003] and "back_off" in out


def test_a_probe_touch_from_rest_on_the_joint_limits_moves_over_its_start_in_joint_space_first(setup, monkeypatch):
    ex, io = setup.ex, setup.io
    seen = []
    probe_plan(monkeypatch, seen)
    ex.kin.lower = np.full(7, -0.01)   # the staged pose rests on joint limits
    start = np.eye(4)
    start[:3, 3] = [0.30, 0.0, 0.10]
    moves = []

    def joint_move(joint_names, q_from, q_to, **kw):
        moves.append(q_to)
        tip = np.array([[0.0, 0.0, 0.0], [0.30, 0.0, 0.13]])
        return SimpleNamespace(t=np.array([0.0, 1.0]), q=np.column_stack([tip, np.zeros((2, 4))]), qd=np.zeros((2, 7)),
                               tip=tip, phase=np.full(2, 2, np.uint8))

    monkeypatch.setattr(ex_mod.ready, "solve_ik", lambda kin, target, q: np.concatenate([target[:3, 3], np.zeros(4)]))
    monkeypatch.setattr(ex_mod.ready, "joint_move", joint_move)
    out = ex.touch_single(start, np.array([1.0, 0.0, 0.0]), 0.0, 0.0, guard=2, prior_distance_m=0.006)
    assert np.allclose(moves[0][:3], [0.30, 0.0, 0.13])   # over the start at the clearance plane
    # the joint move and the touch under the probe guard, then the untriggered touch's back-off
    assert io.writes[0] == {"guard_mode": 2} and len(io.executed) == 3 and setup.lifts == [0.003]
    assert seen[0]["via"] == [] and not out["tripped"]
    # a joint path that dips under its lower end is refused before any motion
    io.q = np.zeros(7)
    io.executed.clear()
    monkeypatch.setattr(ex_mod.ready, "joint_move", lambda *a, **kw: SimpleNamespace(
        t=np.array([0.0, 1.0, 2.0]), tip=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, -0.02], [0.3, 0.0, 0.13]])))
    with pytest.raises(RuntimeError, match="down to z"):
        ex.touch_single(start, np.array([1.0, 0.0, 0.0]), 0.0, 0.0, guard=2, prior_distance_m=0.006)
    assert io.executed == []


def test_a_station_move_takes_the_clearance_plane_under_the_probe_guard_and_a_trip_is_an_error(setup, monkeypatch):
    ex, io = setup.ex, setup.io
    seen = []

    def plan_travel(*, q_seed, base_from_tcp, kin, motion, via=None):
        seen.append([np.round(v, 6).tolist() for v in via or []])
        tip = np.array([kin.fk(q_seed)[:3, 3], base_from_tcp[:3, 3]])
        return SimpleNamespace(t=np.array([0.0, 1.0]), q=np.column_stack([tip, np.zeros((2, 4))]), qd=np.zeros((2, 7)),
                               tip=tip, phase=np.full(2, 2, np.uint8))

    monkeypatch.setattr(tatbot_motion, "plan_travel", plan_travel, raising=False)
    target = np.eye(4)
    target[:3, 3] = [0.30, 0.0, 0.10]
    out = ex.move_single(target, 2)
    assert seen == [[[0.0, 0.0, 0.13], [0.3, 0.0, 0.13]]] and io.writes[0] == {"guard_mode": 2}
    assert np.allclose(out["q"][:3], [0.30, 0.0, 0.10]) and not out["tripped"]
    io.trip = np.zeros(7)
    io.script = [("latched", 1, {"latched": 1.0, "latch_reason": 7.0, "guard_tripped": 1.0, "probe_triggered": 1.0},
                  None)]
    with pytest.raises(RuntimeError, match="move: tripped"):
        ex.move_single(target, 2)
    assert io.unlatches == 1


def test_a_view_goes_by_one_joint_move_under_the_probe_guard_and_one_that_dips_is_refused(setup, monkeypatch):
    """Touch MODE_VIEW, a calibration view whose way the calibration checked (Calibration.view_way): one joint move to
    the view's IK, no clearance plane, the probe guard armed; one that dips past STATION_DIP_M is not sent."""
    ex, io = setup.ex, setup.io
    monkeypatch.setattr(tatbot_motion, "plan_travel", lambda **kw: pytest.fail("a view plans no travel"), raising=False)
    monkeypatch.setattr(ex_mod.ready, "solve_ik_seeded", lambda kin, target, q: np.concatenate([target[:3, 3], np.zeros(4)]))
    moves = []

    def joint_move(joint_names, q_from, q_to, dip=0.0, **kw):
        moves.append(np.asarray(q_to, float))
        tip = np.array([q_from[:3], (np.asarray(q_from[:3]) + q_to[:3]) / 2 - [0.0, 0.0, dip], q_to[:3]], float)
        return SimpleNamespace(t=np.array([0.0, 1.0, 2.0]), q=np.column_stack([tip, np.zeros((3, 4))]),
                               qd=np.zeros((3, 7)), tip=tip, phase=np.full(3, 2, np.uint8))

    monkeypatch.setattr(ex_mod.ready, "joint_move", joint_move)
    io.q = np.array([0.2, 0.0, 0.25, 0, 0, 0, 0])
    target = np.eye(4)
    target[:3, 3] = [0.30, 0.0, 0.20]
    out = ex.move_single(target, 2, view=True)
    assert len(moves) == 1 and np.allclose(moves[0][:3], [0.30, 0.0, 0.20]) and np.allclose(out["q"][:3], moves[0][:3])
    assert io.writes[0] == {"guard_mode": 2} and len(io.executed) == 1 and not out["tripped"]
    io.executed.clear()
    io.q = np.array([0.2, 0.0, 0.25, 0, 0, 0, 0])
    monkeypatch.setattr(ex_mod.ready, "joint_move", lambda *a, **kw: joint_move(*a, dip=0.15, **kw))
    with pytest.raises(RuntimeError, match="down to z"):
        ex.move_single(target, 2, view=True)
    assert io.executed == []


def test_an_unguarded_move_the_planner_refuses_goes_in_joint_space_clear_of_the_page(setup, monkeypatch):
    """From rest on the joint limits the Cartesian planner cannot start a view travel (a calibration hold,
    `touch --move`): the move goes in joint space instead, unless its planned tip would come within half the
    standoff of the page, or no page is known to check it against."""
    from tatbot_motion.clik import PlanError

    ex, io = setup.ex, setup.io

    def refuse(**kw):
        raise PlanError("joint xarm/joint2 reaches its guarded limit at sample 0")

    monkeypatch.setattr(tatbot_motion, "plan_travel", refuse, raising=False)
    monkeypatch.setattr(ex_mod.ready, "solve_ik_seeded", lambda kin, target, q: np.concatenate([target[:3, 3], np.zeros(4)]))

    def joint_move(joint_names, q_from, q_to, **kw):
        tip = np.array([q_from[:3], [0.15, 0.0, 0.20], q_to[:3]], float)
        return SimpleNamespace(t=np.array([0.0, 1.0, 2.0]), q=np.column_stack([tip, np.zeros((3, 4))]),
                               qd=np.zeros((3, 7)), tip=tip, phase=np.full(3, 2, np.uint8))

    monkeypatch.setattr(ex_mod.ready, "joint_move", joint_move)
    io.q = np.array([0.0, 0.0, 0.25, 0, 0, 0, 0])
    target = np.eye(4)
    target[:3, 3] = [0.30, 0.0, 0.10]
    out = ex.move_single(target)
    assert np.allclose(out["q"][:3], [0.30, 0.0, 0.10]) and len(io.executed) == 1
    assert any("a joint move instead" in text for _, _, text in setup.node.events)
    # a hold the joint path would reach only by dipping to the page (z 0 here) is refused before any motion
    io.executed.clear()
    io.q = np.array([0.0, 0.0, 0.25, 0, 0, 0, 0])
    low = np.eye(4)
    low[:3, 3] = [0.30, 0.0, 0.004]
    with pytest.raises(RuntimeError, match="over the page"):
        ex.move_single(low)
    assert io.executed == []
    # with no page known there is nothing to keep it clear of
    setup.node.camera = None
    setup.node.camera_page = lambda arm: None
    with pytest.raises(RuntimeError, match="no page is known"):
        ex.move_single(target)
    assert io.executed == []
    # a probe move keeps the planner's refusal: its way is the clearance plane, never a joint sweep
    with pytest.raises(PlanError):
        ex.move_single(target, 2)


def test_a_probe_still_triggered_after_the_back_off_is_an_error(setup, monkeypatch):
    ex, io = setup.ex, setup.io
    probe_plan(monkeypatch, [])
    io.trip = np.zeros(7)
    io.script = [("latched", 3, {"latched": 1.0, "latch_reason": 7.0, "guard_tripped": 1.0, "probe_triggered": 1.0},
                  None)]
    with pytest.raises(RuntimeError, match="still reads triggered"):
        ex.touch_single(np.eye(4), np.array([0.0, 0.0, -1.0]), 0.0, 0.0, guard=2, prior_distance_m=0.005)


def test_a_probe_that_chatters_after_the_back_off_is_waited_out(setup, monkeypatch):
    """The switch's own bounce as a 3RL's nozzle leaves the stylus (2026-11-02): released, triggered again, then
    released for good passes; bouncing back after every try is still a stuck probe."""
    ex, io = setup.ex, setup.io
    monkeypatch.setattr(ex, "lift_plan", lambda *a, **k: None)
    monkeypatch.setattr(io, "execute", lambda traj, **kw: ("ok", 0, "backed off"))
    traj, down = SimpleNamespace(tip=np.zeros((2, 3))), np.array([0.0, 0.0, -1.0])
    answers = iter([True, True, True, False])   # each wait: released, triggered again, released, stays released
    monkeypatch.setattr(io, "wait", lambda predicate, timeout: next(answers))
    assert ex.back_off(traj, 1, down)["distance_m"] == ex.motion["probe"]["back_off_m"]
    answers = iter([True, True] * ex_mod.PROBE_SETTLE_TRIES)
    with pytest.raises(RuntimeError, match="still reads triggered"):
        ex.back_off(traj, 1, down)


def _cancel_after(ex, seconds):
    t_end = time.monotonic() + seconds
    ex.cancelled = lambda: time.monotonic() > t_end


def test_a_decide_left_over_from_one_wait_is_never_applied_at_the_next(setup):
    ex, io = setup.ex, setup.io
    io.safety.update(latched=1.0, latch_reason=1.0)
    io.unlatch_delay = 0.3  # the hold goal and the ack take a while
    first = threading.Thread(target=lambda: setattr(ex, "got", ex.wait_decision("latched", "s0007", 7)))
    first.start()
    while ex.waiting is None:
        time.sleep(0.002)
    replies = []
    senders = [threading.Thread(target=lambda: replies.append(ex.decide(rules.CONTINUE, timeout=2.0)))
               for _ in range(2)]
    senders[0].start()
    time.sleep(0.1)  # the second `decide continue` arrives while the first is unlatching
    senders[1].start()
    for thread in (first, *senders):
        thread.join(5.0)
    assert ex.got == rules.CONTINUE and sorted(ok for ok, _ in replies) == [False, True]
    assert "nothing waits" in next(why for ok, why in replies if not ok)
    assert ex.decisions.empty() and io.unlatches == 1
    # a later carriage-contact latch waits for its own decision
    io.safety.update(latched=1.0, latch_reason=3.0)
    _cancel_after(ex, 0.3)
    with pytest.raises(ex_mod.Cancelled):
        ex.wait_decision("latched", "s0008", 8)
    assert io.unlatches == 1 and io.latched


def test_a_decide_its_caller_gave_up_on_is_never_applied(setup):
    ex, io = setup.ex, setup.io
    io.safety.update(latched=1.0, latch_reason=3.0)
    ex.waiting = "latched"  # an executor busy elsewhere: nobody reads the queue
    assert ex.decide(rules.CONTINUE, timeout=0.1) == (False, "the executor did not answer")
    ex.waiting = None
    _cancel_after(ex, 0.3)
    with pytest.raises(ex_mod.Cancelled):
        ex.wait_decision("latched", "s0007", 7)
    assert io.unlatches == 0 and ex.decisions.empty()


def test_land_accepted_while_a_goal_runs_lands_when_the_goal_ends(setup):
    ex, io = setup.ex, setup.io
    assert ex.begin_goal() and not ex.begin_goal()
    assert ex.decide(rules.LAND) == (True, "landing after the current goal stops")
    ex.end_goal()  # the goal finished before it saw the request
    assert io.lands == 1 and not ex.land_requested and not ex.busy.locked()
    assert ex.begin_goal() and not ex.land_requested
    ex.end_goal()
    assert io.lands == 1


class GoalGate:
    """SessionNode's goal acceptance and arm taking, on the executors alone: no ROS graph."""

    def __init__(self, ex):
        from tatbot_session.node import SessionNode

        self.executors, self.stack, self.events = {ex.arm: ex}, {"arms": [ex.arm]}, []
        for name in ("_goal_arms", "_goal_ok", "_acquire"):
            setattr(self, name, MethodType(getattr(SessionNode, name), self))

    def event(self, kind, *, arm="", op_id="", text=""):
        self.events.append((kind, arm, text))


@pytest.mark.parametrize("pre_refusal", [False, True], ids=["land", "pre_motion_refusal"])
def test_powered_landing_switches_off_before_lift_and_driver_land(riding, monkeypatch, pre_refusal):
    ex, io = riding.ex, riding.io
    ex.machine.set(True)
    power_at_motion = []

    def lift(asked):
        power_at_motion.append(("lift", ex.machine.on))

    def land(budget_s):
        power_at_motion.append(("land", ex.machine.on))
        return True, "landed and idle"

    monkeypatch.setattr(ex, "_lift_clear", lift)
    monkeypatch.setattr(io, "land", land)
    with pytest.raises(ex_mod.Landed, match="landed and idle"):
        if pre_refusal:
            ex._latched({"ops": [LINE]}, LINE, 0, riding.ledger, "error", 0, pre_refusal=True)
        else:
            ex.land()
    assert power_at_motion == [("lift", False), ("land", False)]
    assert [kind for kind, _, _ in riding.node.events] == (
        (["decision"] if pre_refusal else []) + ["decision", "machine", "landed"])


@pytest.mark.parametrize("refused_by", ["lift", "driver"])
def test_refused_landing_leaves_machine_off(riding, monkeypatch, refused_by):
    ex, io = riding.ex, riding.io
    ex.machine.set(True)
    why = f"refused by {refused_by}"
    monkeypatch.setattr(ex, "_lift_clear", lambda asked: why if refused_by == "lift" else None)
    driver = Mock(return_value=(False, why))
    monkeypatch.setattr(io, "land", driver)
    assert ex._land_now() == (False, why)
    assert ex.machine.is_off()
    assert driver.call_count == int(refused_by == "driver")
    assert riding.node.events[-1] == ("error", "", why)


@pytest.mark.parametrize("in_cap, reason", [(False, "controller reports an error"), (True, "may be in cap ink")])
def test_landing_interlocks_turn_off_power_and_refuse_motion(riding, tmp_path, in_cap, reason):
    from tatbot_session import lease

    ex, io = riding.ex, riding.io
    ex.cap_state_dir = tmp_path
    if in_cap:
        lease.mark_in_cap(ex.arm, {"slot": "ink"}, tmp_path)
    io.safety["controller_error"] = 1.0
    ex.machine.set(True)
    ok, why = ex.decide(rules.LAND)
    assert not ok and reason in why
    assert ex.machine.is_off() and riding.lifts == [] and io.lands == 0
    assert riding.node.events[-1] == ("error", "", why)


def test_a_stack_started_under_a_pen_away_from_rest_withdraws_it_along_its_axis_before_landing(setup):
    """2026-10-06: the controller dropped 49 s into a stroke with the 3RL's needles in a half-skin; the restarted
    stack knows no page, so the pen comes out along its own axis before the driver's staged sweep, and farther than
    the standoff: the idled controller let the tip sag 9-13 mm into the skin before the restart (2026-10-08)."""
    ex, io, node = setup.ex, setup.io, setup.node
    assert ex.camera is None
    assert ex.decide(rules.LAND) == (True, "landed and idle")
    assert setup.lifts == [0.03] and len(io.executed) == 1 and io.lands == 1
    lifted = io.executed[0].q[-1][:3] - io.executed[0].q[0][:3]
    assert np.allclose(lifted, -ex.tcp()[:3, 2] * 0.03)                  # out along the pen, not the page
    assert any("lifted 30.0 mm along the pen before landing" in text for _, _, text in node.events)
    io.q, io.safety["landed"] = REST.copy(), 0.0                     # at rest: nothing to withdraw
    io.q[1] = 0.15                                                       # within AT_REST_RAD on every joint
    assert ex.decide(rules.LAND)[0] and setup.lifts == [0.03] and io.lands == 2


def test_a_landing_whose_way_home_was_checked_clear_lands_without_a_lift(setup):
    """A Land goal's clear_of_skin (a calibration at the palette, which checked the driver's joint line to rest:
    tatbot_calib.program.home) lands from where the arm stands with no lift; the same arm unflagged withdraws first.
    On 2026-11-20 that withdraw met joint 7's guarded limit over the palette and the arm held there."""
    ex, io = setup.ex, setup.io
    assert ex.decide(rules.LAND, clear=True) == (True, "landed and idle")
    assert setup.lifts == [] and io.executed == [] and io.lands == 1
    io.safety["landed"] = 0.0
    assert ex.decide(rules.LAND)[0] and setup.lifts == [0.03] and io.lands == 2


def test_a_controller_error_ends_the_wait_at_once_and_its_landing_says_to_restart(setup):
    """No decision moves an arm whose controller dropped: the run ends rather than waiting resume_timeout_s with
    the needles in the skin, and the landing is not asked of a driver that refuses it."""
    ex, io, node = setup.ex, setup.io, setup.node
    io.safety.update(latched=1.0, controller_error=1.0)
    started = time.monotonic()
    assert ex.wait_decision("latched", "s0079") == rules.LAND and time.monotonic() - started < 1.0
    ok, why = ex._land_now()
    assert not ok and "tatbot ros up" in why and io.lands == 0 and setup.lifts == []
    assert any("the controller reports an error" in text for _, _, text in node.events)


def test_a_landed_arm_refuses_every_goal_until_it_is_woken(setup):
    """The driver keeps a landed arm idle until it is woken while every move sent to it still succeeded, the
    arm at rest (2026-09-29). A Draw or Touch goal for it is refused at acceptance, one accepted before the landing
    when it takes the arm, and each says how to wake it."""
    from rclpy.action import GoalResponse
    from tatbot_interfaces.action import Draw, Touch

    ex, io = setup.ex, setup.io
    io.q = REST.copy()                                               # at rest: no pen to withdraw
    gate = GoalGate(ex)
    assert gate._goal_ok(Touch.Goal(arm="xarm")) == GoalResponse.ACCEPT and ex.refusal() is None
    assert ex.decide(rules.LAND) == (True, "landed and idle") and io.flag("landed")
    assert gate._goal_ok(Touch.Goal(arm="xarm")) == gate._goal_ok(Draw.Goal()) == GoalResponse.REJECT
    assert gate.events[-1][:2] == ("error", "xarm") and "client wake" in gate.events[-1][2]
    with pytest.raises(RuntimeError, match=r"the xarm arm has landed .*client wake"):
        gate._acquire(["xarm"])
    assert not ex.busy.locked() and io.executed == [] and io.lands == 1


@pytest.fixture
def draw_reference(monkeypatch):
    """Execute the planner's draw time law without IK so the measured knot can be chosen exactly."""
    from tatbot_motion import plan

    motion = tatbot_motion.load_motion()
    motion = {**motion, "draw": {**motion["draw"], "ends": plan.STOP}}

    def draw_knots(build, *_args, **_kwargs):
        leg = next(leg for leg in build({}) if leg.pen)
        clock = np.arange(len(leg.p)) / motion["control_rate_hz"]
        return stroke_plan(clock, leg.p, leg.arc, np.full(len(clock), plan.PHASE_DRAW)), {}

    monkeypatch.setattr(plan, "_solve_ends", draw_knots)
    return motion


def test_stop_in_the_last_lifted_millimetres_of_a_closed_ring_is_aborted(setup, monkeypatch, draw_reference):
    from tatbot_motion import plan, timelaw

    angle = np.linspace(0., 2 * np.pi, 129)
    points = np.round(.017 * np.column_stack([np.cos(angle), np.sin(angle)]), 6)
    op = {**LINE, "closed": True, "points_m": points}
    # The 17 mm ring is 106.804 mm on the design. A fit with this slope makes its
    # TCP path 116.445 mm. Stop at 111.783 mm on that path, with ink still to lay.
    slope = .62063
    normal = np.array([-slope, 0., 1.]) / np.hypot(1., slope)

    def lift(uv):
        return np.column_stack([uv, slope * uv[:, 0]]), np.broadcast_to(normal, (len(uv), 3))

    surface = SimpleNamespace(flat=False, base=np.eye(4), lift=lift, height_over=lambda tip: (.02, normal))
    traj = plan.plan_op(op, base_from_page=np.eye(4), surface=surface, q_seed=np.zeros(7), kin=FakeKin(),
                        motion=draw_reference, speed_m_s=.0035, pen=plan.PenDown(plan.HOVER, 0., 0.))
    path = lift(points)[0]
    assert traj.info["stroke_m"] == pytest.approx(.116445, abs=1e-6)
    stop = timelaw.resample_polyline_by_arclength(path, [.111783])[0][0]
    sent = plan.to_knots(traj, 100.)
    reached = np.argmin(np.linalg.norm(sent.tip - stop, axis=1))
    setup.io.q[:3] = sent.tip[reached]
    setup.io.active = sent
    monkeypatch.setattr(setup.ex, "_drawn_row", lambda *_: {})
    arc, finished = setup.ex._ended_short(op, 0, sent, reached, 0., "unread", setup.ledger)
    assert not finished and setup.ledger.rows()[-1]["event"] == "aborted"
    assert arc == pytest.approx(np.interp(.111783, timelaw.arc_lengths(path), timelaw.arc_lengths(points)), abs=.00004)


@pytest.mark.parametrize("remaining_mm, reached_finish, done", [(1.2, False, False), (.2, True, True), (1.2, True, False)])
def test_stop_on_a_vertical_end_fade_uses_the_lifted_distance_left(setup, monkeypatch, draw_reference,
                                                                  remaining_mm, reached_finish, done):
    from tatbot_motion import plan

    op = {**LINE, "points_m": [[0., 0.], [.012, 0.], [.012, 0.]], "deposition": [1., 1., 0.]}
    pen = plan.PenDown(plan.HOVER, 0., 0., fade_m=.003)
    traj = plan.plan_op(op, base_from_page=np.eye(4), q_seed=np.zeros(7), kin=FakeKin(), motion=draw_reference,
                        speed_m_s=.0035, pen=pen)
    sent = plan.to_knots(traj, 100.)
    stop = [.012, 0., .003 - remaining_mm / 1000.]
    witness = np.argmin(np.linalg.norm(sent.tip - stop, axis=1))
    setup.io.q[:3] = sent.tip[witness]
    reached = max(witness, sent.info["finish_knot"]) if reached_finish else witness
    setup.io.active = sent
    monkeypatch.setattr(setup.ex, "_drawn_row", lambda *_: {})
    arc, finished = setup.ex._ended_short(op, 0, sent, reached, 0., "unread", setup.ledger)
    assert arc == pytest.approx(.012) and finished == done
    assert setup.ledger.rows()[-1]["event"] == ("done" if done else "aborted")


def test_a_latch_in_the_final_lift_finishes_the_stroke(setup, monkeypatch):
    ex, io = setup.ex, setup.io
    calls = []

    def plan_op(op, **kw):
        calls.append(op["id"])
        traj = line_traj(op)
        lift = np.column_stack([np.full(3, 0.02), np.zeros(3), [0.001, 0.004, 0.010], np.zeros((3, 4))])
        return stroke_plan(np.linspace(0, 1.3, 14), np.vstack([traj.tip, lift[:, :3]]),
                           np.append(traj.arc_m, [np.nan] * 3), np.append(traj.phase, [6, 6, 6]))

    monkeypatch.setattr(tatbot_motion, "plan_op", plan_op, raising=False)
    io.script = [("latched", 11, {"latched": 1.0, "latch_reason": 1.0}, [0.02, 0.0, 0.001, 0, 0, 0, 0])]
    operator = Operator(ex, rules.CONTINUE)
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert operator.replies() == [(True, "")]
    rows = setup.ledger.rows()
    assert [r["event"] for r in rows] == ["sent", "done", "decision"] and rows[1]["arc_m"] == pytest.approx(0.02)
    assert calls == ["s0000"] and setup.lifts == [pytest.approx(0.010)]  # lifted, not re-planned or re-drawn


@pytest.mark.parametrize("age", [None, 3600.0])
def test_a_draw_refuses_a_page_lost_past_max_lost_s(setup, age):
    """A lost page stands for its last measured pose; an hour-old one sent a tiger ~17 mm off the print."""
    setup.node.page_info = {"source": "lost", "pattern_id": "page-x", "measured_age_s": age}
    with pytest.raises(RuntimeError, match="give the overhead cameras a clear view"):
        setup.ex.setup_page({"ops": [LINE]}, True)
    assert setup.io.script == [] and setup.io.unlatches == 0   # refused before any motion


def test_a_draw_waits_for_the_cameras_to_measure_a_page_the_arm_uncovered(setup):
    """The second side of a held pair found the coded print lost at once; it was measured 3.3 min later."""
    setup.ex.stack = {**setup.ex.stack, "page": {**setup.ex.stack["page"], "wait_s": 240.0}}
    setup.node.page_info = {"source": "lost", "pattern_id": "page-x", "measured_age_s": 618.0}
    setup.node.later_info = {"source": "measured", "pattern_id": "page-x", "measured_age_s": 0.0}
    setup.ex.setup_page({"ops": [LINE]}, False)
    assert setup.node.waits == [10.0, 230.0]
    assert any("waiting up to 230 s" in text for _, _, text in setup.node.events)


def test_a_lost_page_is_waited_for_from_rest_so_the_arm_does_not_hide_it(setup):
    """After a cancel the arm held over the print and the anchoring camera never saw it again (2026-09-28)."""
    setup.ex.stack = {**setup.ex.stack, "page": {**setup.ex.stack["page"], "wait_s": 240.0}}
    setup.node.page_info = {"source": "lost", "pattern_id": "page-x", "measured_age_s": 60.0}
    setup.node.later_info = {"source": "measured", "pattern_id": "page-x", "measured_age_s": 0.0}
    setup.io.q = np.array([0.02, 0.01, 0.0, 0.3, 0.1, 1.2, 0.004])      # stopped over the page
    setup.ex.setup_page({"ops": [LINE]}, False)
    np.testing.assert_allclose(setup.io.q[:6], REST[:6])            # moved to rest, holding
    assert setup.io.q[6] == REST[6] and setup.io.lands == 0
    moves = len(setup.io.writes)
    setup.ex.setup_page({"ops": [LINE]}, False)                         # already at rest: no motion
    assert len(setup.io.writes) == moves and np.allclose(setup.io.q[:6], REST[:6])


def test_the_pen_lifts_first_and_a_rest_path_that_dips_is_not_taken(setup):
    setup.ex.stack = {**setup.ex.stack, "page": {**setup.ex.stack["page"], "wait_s": 240.0}}
    setup.node.page_info = {"source": "lost", "pattern_id": "page-x", "measured_age_s": 60.0}
    setup.ex.camera = np.eye(4)                                          # the page this goal drew on
    setup.io.q = np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])         # pen on the paper
    with pytest.raises(RuntimeError, match="give the overhead cameras a clear view"):
        setup.ex.setup_page({"ops": [LINE]}, False)
    assert setup.lifts == [pytest.approx(0.010)]                         # lifted along the page normal
    assert any("not moving" in text for _, _, text in setup.node.events)  # the fake FK path meets the page


def test_a_page_still_lost_after_the_wait_is_refused_and_a_cancel_stops_the_wait(setup):
    setup.ex.stack = {**setup.ex.stack, "page": {**setup.ex.stack["page"], "wait_s": 240.0}}
    setup.node.page_info = {"source": "lost", "pattern_id": "page-x", "measured_age_s": 618.0}
    with pytest.raises(RuntimeError, match="give the overhead cameras a clear view"):
        setup.ex.setup_page({"ops": [LINE]}, True)
    setup.ex.cancelled = lambda: True
    with pytest.raises(ex_mod.Cancelled):
        setup.ex.setup_page({"ops": [LINE]}, True)
    assert setup.io.script == [] and setup.io.unlatches == 0   # neither moved the arm


def test_continuations_lift_before_a_new_path_or_a_skipped_tail(setup):
    ex = setup.ex
    ex.resource = {"id": "fitted", "dip": None}
    continuation = dict(LINE2, continues=True)
    program = {"ops": [LINE, continuation]}
    assert not ex.lift_at_end(program, LINE, [])
    assert ex.lift_at_end(program, continuation, [])
    assert ex.lift_at_end(program, LINE, [{"event": "skipped", "arm": "xarm", "op": continuation["id"]}])
    for following in (LINE2, {"op": "dip", "id": "d0"}, {"op": "tool_change", "id": "t0"}):
        assert ex.lift_at_end({"ops": [LINE, following]}, LINE, [])


class DipKin(FakeKin):
    """The tip is q[:3], except that a move of q[3] between 0 and 1 dips it by up to 20 mm midway: a
    joint path whose ends are both clear of the page can pass through it."""

    def fk(self, q):
        out = super().fk(q)
        out[2, 3] -= 0.08 * q[3] * (1 - q[3])
        return out


def _ready_executor(tmp_path, monkeypatch, *, high_q3):
    lifts = []

    def plan_lift(*, q_seed, direction, distance_m, kin, motion, free_yaw=False):
        lifts.append(distance_m)
        q = np.array([q_seed, q_seed], float)
        q[1, :3] += np.asarray(direction) * distance_m
        tip = np.array([kin.fk(row)[:3, 3] for row in q])
        return SimpleNamespace(t=np.array([0.0, 1.0]), q=q, qd=np.zeros((2, 7)), tip=tip,
                               arc_m=np.full(2, np.nan), phase=np.full(2, 6, np.uint8))

    def solve_ik(kin, target, q_seed):
        q = np.zeros(7)
        q[:3] = np.asarray(target)[:3, 3]
        q[3] = 1.0 if q[2] < 0.03 else high_q3   # the ready pose sits at q3 = 1, the view at q3 = 0
        return q

    monkeypatch.setattr(tatbot_motion, "plan_lift", plan_lift, raising=False)
    monkeypatch.setattr(tatbot_motion, "to_knots", lambda traj, rate: traj, raising=False)
    monkeypatch.setattr(ex_mod.ready, "solve_ik", solve_ik)
    io, node = FakeIO(), FakeNode(np.eye(4))
    ex = ex_mod.ArmExecutor(node, io, DipKin(), MOTION, STACK, tmp_path)
    ex.camera, ex.correction = np.eye(4), np.eye(4)   # the page is the base plane, z up
    ex.pen_heading = lambda: np.eye(4)
    run = []
    real = io.execute

    def execute(traj, **kw):
        run.append(np.asarray(traj.tip, float).copy())
        return real(traj, **kw)

    io.execute = execute
    io.q = np.array([0.02, 0.0, 0.015, 0.0, 0, 0, 0])   # a locate view: the pen 15 mm up, q3 = 0
    return ex, run, lifts, node


def test_the_ready_move_goes_over_the_page_when_the_direct_move_would_dip(tmp_path, monkeypatch):
    ex, run, lifts, node = _ready_executor(tmp_path, monkeypatch, high_q3=0.0)
    direct = ex_mod.ready.joint_move(ex.kin.joint_names, ex.io.q, ex_mod.ready.solve_ik(ex.kin, geometry.tool_down_pose(
        ex.used(), [0.0, 0.0], 0.010, np.eye(4)), ex.io.q), max_rad_s=1.0, rate_hz=100, kin=ex.kin)
    assert ex.lowest_over_page(direct) < 0.0   # the direct move would put the tip under the page
    ex.go_ready()
    assert lifts and len(run) == 3             # the lift, the tool high over the centre, then down to the standoff
    assert min(float(tip[:, 2].min()) for tip in run) >= 0.005
    assert np.allclose(run[-1][-1], [0.0, 0.0, 0.010], atol=1e-9)
    assert any("over the page centre" in text for _, _, text in node.events)


def test_the_ready_move_refuses_a_path_that_dips_anyway(tmp_path, monkeypatch):
    ex, run, lifts, _ = _ready_executor(tmp_path, monkeypatch, high_q3=-2.0)   # the high pose dips on the way too
    with pytest.raises(RuntimeError, match="not moving"):
        ex.go_ready()
    assert all(float(tip[:, 2].min()) >= 0.005 for tip in run)   # whatever ran stayed clear


def test_the_ready_move_stops_high_on_a_fresh_setup_and_records_the_standoff_branch(tmp_path, monkeypatch):
    """On a fresh setup (_approach_high), go_ready stops at READY_HIGH_M instead of diving to standoff on an
    unverified overhead height, while still recording the standoff pose's IK branch as the page's ready reference."""
    ex, run, lifts, _ = _ready_executor(tmp_path, monkeypatch, high_q3=0.0)
    ex._approach_high = True
    ex.go_ready()
    assert not lifts and len(run) == 1
    assert np.allclose(run[-1][-1], [0.0, 0.0, ex.READY_HIGH_M], atol=1e-9)
    assert np.allclose(ex.page_record["ready"]["q"][:4], [0.0, 0.0, 0.010, 1.0], atol=1e-9)
    ex2, run2, lifts2, node2 = _ready_executor(tmp_path, monkeypatch, high_q3=0.0)
    ex2._approach_high = True
    monkeypatch.setattr(ex2, "lowest_over_page", lambda traj, page=None: -0.001)
    with pytest.raises(RuntimeError, match="not moving"):
        ex2.go_ready()
    assert lifts2 and len(run2) == 1
    assert all(float(tip[:, 2].min()) >= 0.005 for tip in run2)   # only the clear lift ran
    assert any("lifting clear before ready" in text for _, _, text in node2.events)


def test_the_high_ready_move_lifts_clear_before_retrying(tmp_path, monkeypatch):
    """On _approach_high, a dipping direct ready move lifts clear and succeeds when the lifted path stays clear."""
    ex, run, lifts, node = _ready_executor(tmp_path, monkeypatch, high_q3=0.0)
    ex._approach_high = True
    real_low = ex.lowest_over_page
    monkeypatch.setattr(ex, "lowest_over_page",
                        lambda traj, page=None: -0.001 if not lifts else real_low(traj, page))
    ex.go_ready()
    assert lifts and len(run) == 2
    assert all(float(tip[:, 2].min()) >= 0.005 for tip in run)
    assert np.allclose(run[-1][-1], [0.0, 0.0, ex.READY_HIGH_M], atol=1e-9)
    assert any("lifting clear before ready" in text for _, _, text in node.events)


def test_the_high_ready_move_goes_by_the_upright_posture_when_a_lift_does_not_clear_it(tmp_path, monkeypatch):
    ex, run, lifts, node = _ready_executor(tmp_path, monkeypatch, high_q3=0.0)
    ex._approach_high, upright = True, np.array([0.3, 0.0, 0.4, 0.0, 0, 0, 0])
    monkeypatch.setattr(ex_mod.ready, "default_seed", lambda kin: upright.copy())
    monkeypatch.setattr(ex, "lowest_over_page",
                        lambda traj, page=None: 0.1 if any(np.allclose(q, upright) for q in (traj.q[0], traj.q[-1])) else -0.001)
    ex.go_ready()
    assert len(lifts) == 1 and len(run) == 3   # the lift, up, then over the page
    assert np.allclose(run[1][-1], upright[:3], atol=1e-6) and np.allclose(run[-1][-1], [0.0, 0.0, ex.READY_HIGH_M], atol=1e-9)
    assert any("by the arm's upright posture" in text for _, _, text in node.events)


@pytest.mark.parametrize("high", [True, False])
def test_the_ready_move_takes_its_last_look_before_anything_is_sent(tmp_path, monkeypatch, high):
    """A set-up's `before` (the overhead's sheet, read again once the move is planned) stops the ready move with
    nothing sent: neither the move itself nor the lift a dipping one goes by first."""
    ex, run, lifts, _ = _ready_executor(tmp_path, monkeypatch, high_q3=0.0)
    ex._approach_high = high
    asked = []

    def gone():
        asked.append(len(run))
        raise ex_mod.SheetMoved("the overhead has read no two of the sheet's stickers [417, 421] for 4 s")

    with pytest.raises(ex_mod.SheetMoved, match="has read no two"):
        ex.go_ready(before=gone)
    assert asked == [0] and not run and not lifts
    ex.go_ready(before=lambda: asked.append(len(run)))   # a sheet still there: the move goes as it does without
    assert run and np.allclose(run[-1][-1], [0.0, 0.0, ex.READY_HIGH_M if high else 0.010], atol=1e-9)


# --- resources: a cartridge swap lands for the operator and the resume keeps the page; dips ----------------------
def _resource(rid, ink, *, dip=False):
    return {"id": rid, "ink_id": ink, "pen_mode": "press", "tool": {"id": "pen"},
            "slot": "inkcap_medium_1" if dip else None, "dip": {"mm_per_dip": 30.0} if dip else None}


def _program(*ops, resources):
    return {"arm": "xarm", "resources": resources, "ops": list(ops)}


@pytest.fixture
def drawing(setup, monkeypatch, tmp_path):
    from tatbot_session import lease

    monkeypatch.setattr(ex_mod.config, "workspace_arm", lambda repo, arm: {"tool_id": "pen"})
    monkeypatch.setattr(lease, "IN_CAP_DIR", tmp_path / "state")
    setup.ex.run_dir = tmp_path / "run-0001"
    # A dip followed by a stroke returns over that stroke's start at the pen heading (ArmExecutor._dip_return_tcp);
    # FakeKin's plant has no wrist to search one with, so these goals take the identity, as _ready_executor's do.
    setup.ex.pen_heading = lambda: np.eye(4)
    setup.dips = []
    from tatbot_session import cap

    monkeypatch.setattr(cap, "dip", lambda ex, resource, op_id, index, ledger, **_: setup.dips.append(op_id) or True)
    return setup


def _stroke(sid, rid):
    return {**LINE, "id": sid, "resource_id": rid}


def test_a_stroke_whose_continuation_the_charge_dips_before_lifts_at_its_end_and_is_not_preplanned(drawing, monkeypatch):
    """2026-10-20's tattoo: under the operator's dip scale a chain longer than a dip's line dipped between its sections
    from the first's end, pen-down; once the next one's pre-plan held the dip 30 s and ended the run, once the 20 mm lift
    off the skin could not be planned and ended it with the needle resting there. The first section now lifts at its
    end as any stroke does, and its continuation is not pre-planned across the dip."""
    ex, ledger = drawing.ex, drawing.ledger
    first = _stroke("s0", "r")
    cont = {**first, "id": "s1", "continues": True, "points_m": [[0.02, 0.0], [0.04, 0.0]]}
    program = _program(first, cont, resources=[_resource("r", "black", dip=True)])
    ledger.append("dip_scale", "xarm", op="s0", resource="r", scale=1.0, key="-")   # a 30 mm line a dip
    preplanned = []
    planned = ex._preplanned
    monkeypatch.setattr(ex, "_preplanned", lambda program, op, *a: preplanned.append(op["id"]) or planned(program, op, *a))
    assert ex.draw(program, ledger, touch=False) == "complete"
    assert drawing.dips == ["s0", "s1"] and preplanned == []
    assert [(c["op"], c["lift_at_end"]) for c in drawing.calls] == [("s0", True), ("s1", True)]
    ex.dip_scales, ex.inked_m, ex.resource = {"r": 1.0}, 0.0, _resource("r", "black", dip=True)   # line enough: down
    assert not ex.lift_at_end({"ops": [first, cont]}, first, [], drawn_m=0.005)


def test_a_cartridge_swap_lands_and_the_resumed_run_keeps_its_page(drawing):
    ex, io, node = drawing.ex, drawing.io, drawing.node
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "blue", "initial": True}, _stroke("s0", "blue"),
                       {"op": "tool_change", "id": "t1", "resource_id": "purple"}, _stroke("s1", "purple"),
                       resources=[_resource("blue", "sky_blue"), _resource("purple", "purple")])
    with pytest.raises(ex_mod.Landed, match="fit purple .*--resume run-0001"):
        ex.draw(program, drawing.ledger, touch=False)
    assert io.lands == 1 and [r["op"] for r in drawing.ledger.rows() if r["event"] == "done"] == ["t0", "s0"]
    io.safety.update(landed=0.0)   # woken
    waits = len(node.waits)
    ex.motion = {**MOTION, "pen": {**MOTION["pen"], "press": {"lift_m": -0.001, "settle_s": 1.0}}}   # a retuned motion.yaml
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert drawing.calls[-1]["pen"].height_m == pytest.approx(-0.001)   # the pen height is motion.yaml's, not the page's
    rows = drawing.ledger.rows()
    assert [(r["event"], r.get("op")) for r in rows if r["event"] in ("page", "sent", "done")][-3:] == [
        ("done", "t1"), ("sent", "s1"), ("done", "s1")]
    assert sum(r["event"] == "page" for r in rows) == 1 and len(node.waits) == waits   # no new page setup
    assert ex.resource["id"] == "purple" and drawing.dips == []


def test_a_trim_mid_stroke_replaces_the_goal_ahead_and_a_resume_keeps_each_cartridges(drawing):
    """Keys during a stroke replace the running goal from pen.trim.lead_s ahead (unchanged before that, one change
    easing in at a time); the next stroke starts at the trim; a swap to another resource of the same tool keeps its
    cartridge's trim, and so does the resume after it."""
    ex, io, events = drawing.ex, drawing.io, drawing.node.events
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "blue", "initial": True},
                       _stroke("s0", "blue"), _stroke("s1", "blue"),
                       {"op": "tool_change", "id": "t1", "resource_id": "purple"}, _stroke("s2", "purple"),
                       resources=[_resource("blue", "sky_blue"), _resource("purple", "purple")])
    io.at_tick = {2: lambda: ex.on_key("down"), 3: lambda: ex.on_key("down")}
    with pytest.raises(ex_mod.Landed):
        ex.draw(program, drawing.ledger, touch=False)
    first, (at, eased), (later, settled) = io.executed[0], *io.replaced
    assert (at, later) == (pytest.approx(0.2), pytest.approx(0.5))   # the second waited for the first to ease in
    ahead = first.t < at + MOTION["pen"]["trim"]["lead_s"] - 1e-9
    np.testing.assert_array_equal(eased.q[ahead], first.q[ahead])
    assert settled.q[-1, 2] - first.q[-1, 2] == pytest.approx(-0.0002) and ex.trims == {"pen": pytest.approx(-0.0002)}
    assert io.executed[1].info["trim"] == tatbot_motion.Trim(pytest.approx(-0.0002))   # s1 starts there
    io.safety.update(landed=0.0)   # the cartridge is swapped and the arm woken
    io.at_tick = {1: lambda: ex.on_key("up")}
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert any(text == "trims kept from the run: pen -0.20 mm" for _, _, text in events)
    assert io.executed[-1].info["trim"].end_m == pytest.approx(-0.0002)   # purple takes the cartridge's
    assert ex.trims == {"pen": pytest.approx(-0.0001)}


def test_a_resume_eases_each_needle_cartridges_trim_kept_past_skin_stop_m_back_to_it(drawing, monkeypatch):
    """A resume's page is a fresh field, no skin read sunk on it yet: each trim kept deeper than skin_stop_m goes back to
    it (a pen_trim row with eased_from_m, which the next resume starts from, and an event), and its strokes take it
    there; one within it stays (2026-10-20's resume carried -2.0 mm). Rows written by resource, before trims were the
    cartridge's, read back as their resource's tool."""
    _needles(drawing, monkeypatch)
    ex, ledger, events = drawing.ex, drawing.ledger, drawing.node.events
    program = _program(_stroke("s0", "black"), resources=[{**_resource("black", "black"), "pen_mode": "ride"}])
    ledger.append("pen_trim", "xarm", resource="black", trim_m=-0.004)
    ledger.append("pen_trim", "xarm", resource="red", trim_m=-0.002)
    assert ex.draw(program, ledger, touch=False) == "complete"
    assert ex.trims == {"pen": pytest.approx(-0.0025), "red": -0.002}
    assert [(r.get("cartridge"), r["trim_m"], r.get("eased_from_m")) for r in ledger.rows() if r["event"] == "pen_trim"][-1] == (
        "pen", -0.0025, -0.004)
    texts = [text for kind, _, text in events if kind == "pen_trim"]
    assert texts == ["trims kept from the run: pen -4.00 mm, red -2.00 mm", "pen -4.00 mm eased back to -2.50 mm: the run "
                     "resumed, and a deeper trim reaches only where the hovers read the skin sunk"]
    assert _trims_sent(ledger, drawing.io.executed) == {"s0": (pytest.approx(-0.0025), pytest.approx(-0.0025))}


def test_a_height_ladder_changes_resources_of_one_ink_without_landing(drawing):
    """A tool change to another resource of the same tool and ink is another ride height, not a swap: it goes on
    from the same page, and each resource takes its own fraction of the stroke (motion.yaml's without one)."""
    ex, io = drawing.ex, drawing.io
    rungs = [dict(_resource(f"h{i}", "sky_blue"), ride_fraction=f) for i, f in enumerate((0.9, 1.1))]
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "h0", "initial": True}, _stroke("s0", "h0"),
                       {"op": "tool_change", "id": "t1", "resource_id": "h1"}, _stroke("s1", "h1"),
                       resources=rungs)
    fractions, prepare_pen = [], ex.prepare_pen
    ex.prepare_pen = lambda program: fractions.append(ex.motion["pen"]["ride"]["fraction"]) or prepare_pen(program)
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert io.lands == 0 and fractions == [0.9, 1.1] and ex.resource["id"] == "h1"
    ex.prepare_resource(_resource("plain", "sky_blue"))
    assert fractions[-1] == MOTION["pen"]["ride"]["fraction"]


def test_flying_ends_plan_inside_the_clear_area_under_the_arms_clearance_and_say_what_they_do(setup, monkeypatch):
    """motion.yaml draw.ends: fly: every stroke is planned with the print's clear area and the driver port's
    clearance (the collision guard), which plan_op asks about its flying plan; its op_sent line says what each end
    does. With stopping ends plan_op is called as it always was (the fixture's plan_op takes neither keyword)."""
    ex, io, asked = setup.ex, setup.io, []
    assert ex._flying() == {}
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert [text for kind, _, text in setup.node.events if kind == ex_mod.Event.KIND_OP_SENT][-1].endswith("from arc 0.0 mm")

    def plan_op(op, *, motion, clear_m, check, from_arc_m=0.0, **_):
        assert motion["draw"]["ends"] == "fly"
        asked.append(clear_m)
        check(np.zeros((3, 7)))   # the flying way, let by
        traj = line_traj(op, from_arc_m)
        traj.info = {**traj.info, "ends": {"start": "fly", "end": "stop", "why": ["the end stops: no room"]}}
        return traj

    monkeypatch.setattr(tatbot_motion, "plan_op", plan_op, raising=False)
    ex.motion = {**MOTION, "draw": {"ends": "fly"}}
    io.clearance = lambda arm, rows: None
    assert draw_strokes(ex, {"ops": [LINE2]}, setup.ledger, touch=False) == "complete"
    assert asked and all(clear == STACK["page"]["clear_m"] for clear in asked)
    assert [text for kind, _, text in setup.node.events if kind == ex_mod.Event.KIND_OP_SENT][-1].endswith(
        "; ends fly/stop (the end stops: no room)")
    io.clearance = lambda arm, rows: f"the {arm} arm's way brings its wrist onto its forearm; not sent"
    with pytest.raises(tatbot_motion.PlanError, match="wrist onto its forearm"):
        ex._flying()["check"](np.zeros((3, 7)))   # refused: plan_op plans that stroke with stopping ends
    # a run's own ends (`tatbot ros draw --ends`, the program's draw_ends) stand over motion.yaml's, either way
    assert ex._flying({"draw_ends": "stop"}) == {"motion": {**MOTION, "draw": {"ends": "stop"}}}
    ex.motion, count, io.clearance = MOTION, len(asked), lambda arm, rows: None
    assert ex._flying({}) == {} and ex._flying({"draw_ends": "stop"}) == {}
    third = {**LINE, "id": "s0002"}   # the ledger has the first two done
    assert draw_strokes(ex, {"ops": [third], "draw_ends": "fly"}, setup.ledger, touch=False) == "complete"
    assert len(asked) > count


TRAILS = "the tip trails its reference by 3.56 mm at t=44.81 s"
TURNED = [90, -90, 180, 45, -45, 135, -135]   # the obstacle re-heading's turns, degrees from the page's x axis


def _plans_turned(setup, monkeypatch, plans_at, lean_deg=9.0):
    """setup's executor on the base's page, its heading free (a round pen, no program heading, so no ready yaw
    recorded), its strokes leaned as a curved page's are with a dead-band of `lean_deg` (None: a flat page, no lean),
    with a plan_op that refuses (TRAILS) every plan but the one at `plans_at`. The plans asked, in order: (heading in
    degrees from the page's x axis or None for the arm's own, the lean's dead-band)."""
    from tatbot_motion import PenLean, PlanError

    ex, asked = setup.ex, []

    def plan_op(op, *, from_arc_m=0.0, heading_rad=None, lean=None, **_):
        asked.append((None if heading_rad is None else round(float(np.degrees(heading_rad))),
                      None if lean is None else lean.max_deg))
        if asked[-1] != plans_at:
            raise PlanError(TRAILS)
        return line_traj(op, from_arc_m)

    monkeypatch.setattr(tatbot_motion, "plan_op", plan_op, raising=False)
    monkeypatch.setattr(ex_mod.config, "is_round_tool", lambda repo, tool: tool == "pen")
    if lean_deg is not None:
        monkeypatch.setattr(ex, "_on_surface", lambda op=None: {"lean": PenLean(lean_deg, 0.005)})
    ex.camera, ex.correction, ex.page_record = np.eye(4), np.eye(4), {"ready": {"q": [0.0] * 7}}
    return ex, asked


def _replans(setup):
    return [text for kind, op, text in setup.node.events if kind == ex_mod.Event.KIND_REPLAN]


def test_a_stroke_refused_at_the_arms_heading_is_planned_turned_about_the_pen_when_its_heading_is_free(
        setup, monkeypatch):
    """A round tool's stroke with no program heading keeps the yaw the arm comes with. On the mannequin forearm
    (2026-12-17) a hover chain carried one into a stroke whose lean takes the wrist through its singularity (joint 6
    through 0): at that yaw joints 5 and 7 could not keep the tip on its reference, it trailed 3.56 mm, and the run
    ended; at -90 deg on the page the same stroke planned. A stroke whose heading is free is planned again at the
    headings an obstacle turns a stroke to, its lean as it was, the first that plans kept, and says so."""
    ex, asked = _plans_turned(setup, monkeypatch, plans_at=(-90, 9.0))
    traj = ex.plan({"ops": [LINE]}, LINE, 0.0, False, np.zeros(7), hop_from_fly=True)
    assert asked == [(None, 9.0), (90, 9.0), (-90, 9.0)] and traj.arc_m[-1] == pytest.approx(0.02)
    assert _replans(setup) == [f"re-headed s0000 -90 deg: at the arm's heading and lean its plan was refused ({TRAILS})"]


def test_a_stroke_no_turn_plans_is_planned_at_the_arms_heading_with_the_pen_leaned_a_little_less(setup, monkeypatch):
    """On another set-up of that forearm no heading planned the stroke: the lean itself took the pen's axis through the
    forearm's. With the lean's dead-band 3 deg wider (the pen up to 12 deg off the skin's normal, not 9) it crossed
    joint 6 = 0 within the bound. After every turn, the stroke is planned at the arm's heading with the dead-band 3
    and then 6 deg wider, and says so; the strokes after it lean as configured."""
    ex, asked = _plans_turned(setup, monkeypatch, plans_at=(None, 12.0))
    traj = ex.plan({"ops": [LINE]}, LINE, 0.0, False, np.zeros(7), hop_from_fly=True)
    assert asked == [(None, 9.0), *[(turn, 9.0) for turn in TURNED], (None, 12.0)]
    assert traj.arc_m[-1] == pytest.approx(0.02)
    assert _replans(setup) == ["re-leaned s0000: the pen up to 12 deg off the skin's normal, not 9: at the arm's heading "
                               f"and lean its plan was refused ({TRAILS})"]


@pytest.mark.parametrize("held", ["pen down", "program heading", "flat tool", "press pen", "flat page", "nothing plans"])
def test_a_refused_stroke_keeps_its_refusal_where_its_pen_may_not_turn_or_lean_or_nothing_plans(setup, monkeypatch,
                                                                                                held):
    """The pen turns about its axis or leans further only in the air: a stroke joined pen-down keeps its refusal, as
    does one whose heading a program sets or whose tool draws differently turned. A press pen meets the skin square
    and a flat page's pen stands square to it: either is turned, never leaned. A stroke nothing plans ends the run with
    the refusal at the arm's own heading and lean."""
    lean = {"press pen": 0.0, "flat page": None}.get(held, 9.0)
    ex, asked = _plans_turned(setup, monkeypatch, plans_at=None if held == "nothing plans" else (None, (lean or 0.0) + 3.0),
                              lean_deg=lean)
    if held == "program heading":
        ex._heading_deg, ex.page_record["ready"]["yaw_rad"] = 30.0, np.radians(30.0)
    if held == "flat tool":
        ex.tool_id = "magnum"
    with pytest.raises(tatbot_motion.PlanError, match=re.escape(TRAILS)):
        ex.plan({"ops": [LINE]}, LINE, 0.0, held == "pen down", np.zeros(7))
    assert asked == {"program heading": [(30, 9.0)],
                     "press pen": [(None, 0.0), *[(turn, 0.0) for turn in TURNED]],
                     "flat page": [(None, None), *[(turn, None) for turn in TURNED]],
                     "nothing plans": [(None, 9.0), *[(turn, 9.0) for turn in TURNED], (None, 12.0), (None, 15.0)],
                     }.get(held, [(None, 9.0)])
    assert not _replans(setup)


def test_a_fading_stroke_rides_the_fade_lift_its_resource_was_compiled_with(drawing):
    """A stroke's deposition rides (1 - deposition) of its tool's fade lift higher (tatbot_motion.deposition_lift): the
    executor gives its pen the resource's fade_lift_mm, which the program's fading strokes were validated against."""
    ex = drawing.ex
    pen = {**_resource("pen", "sky_blue"), "tool": {"id": "pen", "fade_lift_mm": 0.8}}
    whip = {**_stroke("s0", "pen"), "deposition": [1.0] * (len(LINE["points_m"]) - 1) + [0.0]}
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "pen", "initial": True}, whip, resources=[pen])
    assert ex.draw(program, drawing.ledger, touch=False) == "complete" and ex.pen.fade_m == pytest.approx(0.0008)
    ex.prepare_resource(_resource("plain", "sky_blue"))
    assert ex.pen.fade_m is None


def test_a_rinse_changes_ink_in_a_cap_of_water_without_landing_and_a_resume_rinses_again(drawing, monkeypatch):
    """A resource activated by a rinse takes the cartridge from the last ink in its cap of water: one dip there with
    the rinse's dwell and the tube's end at the water, then the run goes on with no landing: onward, since its ink's
    dip follows at once, so the arm goes from the cup to the cap and never back over the skin between them (owner,
    2026-11-16). A rinse left `sent` by an interruption is not the operator's swap: the resumed run rinses again."""
    from tatbot_session import cap

    ex, io = drawing.ex, drawing.io
    rinse = {"method": "rinse", "slot": "inkcap_large_1", "ink_id": "water", "dwell_s": 10.0, "above_ink_m": 0.0}
    white = {**_resource("white", "snow_white", dip=True), "dip": {"mm_per_dip": 30.0, "dwell_s": 1.5}}
    red = {**white, "id": "red", "ink_id": "bright_red", "slot": "inkcap_medium_2", "activation": rinse}
    dips, onward = [], []
    monkeypatch.setattr(cap, "dip", lambda ex, resource, op_id, index, ledger, **kw: dips.append(
        (op_id, resource["slot"], resource["ink_id"], resource["dip"]["dwell_s"], resource["dip"].get("above_ink_m")))
        or onward.append((op_id, kw.get("onward", False))) or True)
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "white", "initial": True},
                       {"op": "dip", "id": "d1", "resource_id": "white", "slot": "inkcap_medium_1"},
                       _stroke("s2", "white"),
                       {"op": "tool_change", "id": "t3", "resource_id": "red", "activation": rinse},
                       {"op": "dip", "id": "d4", "resource_id": "red", "slot": "inkcap_medium_2"},
                       _stroke("s5", "red"), resources=[white, red])
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert io.lands == 0 and ex.resource["id"] == "red"
    assert dips == [("d1", "inkcap_medium_1", "snow_white", 1.5, None),
                    ("t3", "inkcap_large_1", "water", 10.0, 0.0),
                    ("d4", "inkcap_medium_2", "bright_red", 1.5, None)]
    assert onward == [("d1", False), ("t3", True), ("d4", False)]
    assert not ex._dips_next({**program, "ops": [program["ops"][3], _stroke("s5", "red")]}, 0)   # no dip follows
    # every rinse drains, the machine running over the cup (2026-11-15; with any cartridge, 2026-11-16): its
    # activation's own drain, else the standard one; an ink dip's drain is the ink's and never the rinse's
    seen = []
    monkeypatch.setattr(cap, "dip", lambda ex, resource, op_id, index, ledger, **_: seen.append(resource["dip"]) or True)
    ex.resource = white
    ex.rinse({**red, "dip": {**red["dip"], "drain_s": 2.0, "drain_above_rim_m": 0.001}}, "t3", 3, drawing.ledger)
    ex.rinse({**red, "activation": {**rinse, "drain_s": 10.0, "drain_above_rim_m": 0.003}}, "t3", 3, drawing.ledger)
    ex.rinse({**red, "activation": {**rinse, "drain_s": 4.0, "drain_above_rim_m": 0.002}}, "t3", 3, drawing.ledger)
    assert [(dip["drain_s"], dip["drain_above_rim_m"]) for dip in seen] == [(10.0, 0.003), (10.0, 0.003), (4.0, 0.002)]
    rows = drawing.ledger.rows()
    t3 = next(r for r in rows if r.get("op") == "t3" and r["event"] == "sent")
    cut = rows[:rows.index(t3) + 1]   # the rinse was interrupted: its change is left `sent`
    assert ex._installed(program, cut, 0)["id"] == "white"


def test_a_new_draw_discards_the_previous_rinse_keepout(drawing):
    drawing.ex.rinse_keepout = object()
    program = _program(_stroke("s0", "r"), resources=[_resource("r", "black")])
    assert drawing.ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert drawing.ex.rinse_keepout is None


def test_a_run_told_to_rinse_first_rinses_its_cartridge_before_its_first_ink(drawing, monkeypatch):
    """`tatbot ros draw --rinse-first` (owner, 2026-11-15: a cartridge inked for its calibration and by rehearsals,
    then started on yellow): the program's rinse_first rinses at the run's first tool change, which is otherwise done
    at once, and the first ink's dip follows."""
    from tatbot_session import cap

    ex = drawing.ex
    rinse = {"method": "rinse", "slot": "inkcap_large_1", "ink_id": "water", "dwell_s": 10.0, "above_ink_m": 0.0}
    white = {**_resource("white", "snow_white", dip=True), "dip": {"mm_per_dip": 30.0, "dwell_s": 1.5},
             "activation": rinse}
    for first, want in ((False, ["d1"]), (True, ["t0", "d1"])):
        dips = []
        monkeypatch.setattr(cap, "dip", lambda ex, resource, op_id, index, ledger, dips=dips, **_: dips.append(
            (op_id, resource["ink_id"])) or True)
        program = _program({"op": "tool_change", "id": "t0", "resource_id": "white", "initial": True,
                            "activation": rinse},
                           {"op": "dip", "id": "d1", "resource_id": "white", "slot": "inkcap_medium_1"},
                           _stroke("s2", "white"), resources=[white])
        ledger = type(drawing.ledger)(drawing.ledger.path.with_name(f"rinse-first-{first}.jsonl"))
        assert ex.draw({**program, **({"rinse_first": True} if first else {})}, ledger, touch=False) == "complete"
        assert [op for op, _ in dips] == want and dips[0][1] == ("water" if first else "snow_white")
    assert any("rinsing the cartridge in inkcap_large_1" in text for _, _, text in drawing.node.events)


def test_a_run_starts_its_cartridge_at_the_programs_trim_and_a_resume_keeps_the_operators(drawing):
    """`tatbot ros draw --trim-mm`: the program's start_trim_m is the cartridge's trim from the first stroke, a pen_trim
    row a resume reads like a key press's; a resume that finds the cartridge's trim in the ledger leaves it alone."""
    ex, io, ledger, events = drawing.ex, drawing.io, drawing.ledger, drawing.node.events
    program = {**_program(_stroke("s0", "blue"), resources=[_resource("blue", "sky_blue")]), "start_trim_m": -0.00175}
    assert ex.draw(program, ledger, touch=False) == "complete"
    assert ex.trims == {"pen": pytest.approx(-0.00175)}
    assert io.executed[-1].info["trim"].end_m == pytest.approx(-0.00175)
    assert [(r["cartridge"], r["trim_m"], r["start"]) for r in ledger.rows() if r["event"] == "pen_trim"] == [
        ("pen", -0.00175, True)]
    assert any(text == "pen starts at -1.75 mm: the run's --trim-mm" for _, _, text in events)
    ledger.append("pen_trim", "xarm", cartridge="pen", trim_m=-0.001)   # the operator's keys moved it since
    ex.draw(program, ledger, touch=False)
    assert ex.trims == {"pen": pytest.approx(-0.001)}
    assert sum(r["event"] == "pen_trim" and r.get("start", False) for r in ledger.rows()) == 1


def test_a_start_trim_past_the_keys_limit_is_refused(drawing):
    program = {**_program(_stroke("s0", "blue"), resources=[_resource("blue", "sky_blue")]), "start_trim_m": -0.05}
    with pytest.raises(RuntimeError, match="past the trim's limit"):
        drawing.ex.draw(program, drawing.ledger, touch=False)


def test_depth_hold_start_trim_allows_up_limit_but_keeps_deep_limit(drawing):
    drawing.ex.motion = {**drawing.ex.motion, "pen": {**drawing.ex.motion["pen"], "trim": {
        **drawing.ex.motion["pen"]["trim"], "limit_m": 0.004, "hold": {"up_limit_m": 0.008}}}}
    base = _program(_stroke("s0", "blue"), resources=[_resource("blue", "sky_blue")])
    # Positive (shallower) trim up to hold.up_limit_m (+8 mm) is accepted when depth_hold is enabled
    drawing.ex._start_trims({**base, "depth_hold": True, "start_trim_m": 0.005}, drawing.ledger)
    assert drawing.ex.trims["pen"] == pytest.approx(0.005)
    # Without depth_hold, +5 mm is still refused by ±4.0 mm
    with pytest.raises(RuntimeError, match="±4.0 mm"):
        drawing.ex._start_trims({**base, "start_trim_m": 0.005}, drawing.ledger)
    # Negative (deeper) trim past -4.0 mm is always refused even with depth_hold
    with pytest.raises(RuntimeError, match="-4.0/\\+8.0 mm"):
        drawing.ex._start_trims({**base, "depth_hold": True, "start_trim_m": -0.005}, drawing.ledger)


HOLD = {**RIDE, "pen": {**RIDE["pen"], "trim": {**RIDE["pen"]["trim"], "hold": {
    "mode": "tactile", "preview_lift_m": 0.001, "preview_clearance_m": 0.0027,
    "substrates": ["human_skin"], "start_m": 0.001, "window_s": 3.0}}}}


def _held(drawing, monkeypatch):
    """A needle cartridge that dips, on a person: (ex, the program: its initial dip, then two strokes)."""
    _needles(drawing, monkeypatch)
    drawing.ex.motion = HOLD
    drawing.ex.station_reader = lambda ex, directory: (None, None, None)   # the palette in view (cap.station_seen)
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "black", "initial": True},
                       _dip("d1", "black", "initial"), _stroke("s2", "black"), _stroke("s3", "black"),
                       resources=[{**_resource("black", "black", dip=True), "pen_mode": "ride"}])
    return drawing.ex, {**program, "substrate": "human_skin"}


def _hold_goals(executed):
    return [goal for goal in executed if "trim" in (getattr(goal, "info", None) or {}) and len(goal.t) > 50]


@pytest.mark.parametrize("stop", ["cancel", "land"])
def test_post_hover_reacquisition_leaves_depth_untaken_and_honours_a_stop_before_retry(drawing, monkeypatch, stop):
    ex, program = _held(drawing, monkeypatch)
    ex.resource = program["resources"][0]
    ex.prepare_pen(program)
    checks = []

    def reacquired(*args, judge):
        assert not judge and not checks
        checks.append("hover")
        if stop == "land":
            ex.land_requested = True
        else:
            ex.cancelled = lambda: True
        return False

    monkeypatch.setattr(ex, "_over_start", reacquired)
    monkeypatch.setattr(ex, "_ride_over", lambda *args: pytest.fail("rode after a post-hover stop"))
    with pytest.raises(ex_mod.Cancelled if stop == "cancel" else ex_mod.Landed):
        ex._depth_first(program, 2, drawing.ledger)
    assert checks == ["hover"]
    assert not any(row["event"] == "depth_hold" for row in drawing.ledger.rows())
    assert True not in ex.machine.log


def test_depth_hold_stops_after_setup_moves_consecutive_untaken_retries(drawing, monkeypatch):
    ex, program = _held(drawing, monkeypatch)
    ex.resource = program["resources"][0]
    ex.prepare_pen(program)
    attempts, cleared = [], []

    def reacquired(*args, judge):
        attempts.append(judge)
        if len(attempts) > ex.SETUP_MOVES:
            pytest.fail("depth hold retried past SETUP_MOVES without taking a sample")
        return False

    monkeypatch.setattr(ex, "_over_start", reacquired)
    monkeypatch.setattr(ex, "clear_view", lambda ledger, **kw: cleared.append(True))
    monkeypatch.setattr(ex, "_ride_over", lambda *args: pytest.fail("rode after a post-hover stop"))
    with pytest.raises(RuntimeError, match="without taking a sample"):
        ex._depth_first(program, 2, drawing.ledger)
    assert len(attempts) == ex.SETUP_MOVES and cleared == [True]
    assert not any(row["event"] == "depth_hold" for row in drawing.ledger.rows())
    assert True not in ex.machine.log


def test_five_switch_pauses_followed_by_continue_still_finish_the_draw(drawing, monkeypatch):
    ex, program = _held(drawing, monkeypatch)
    pauses, request = [], ex.machine.request

    def switch(on):
        ex.machine.starts = len(pauses) >= 5
        return request(on)

    def resume(kind, *args):
        pauses.append(kind)
        return ex_mod.rules.CONTINUE

    ex.machine.request, ex.wait_decision = switch, resume
    drawing.io.at_tick[200] = lambda: ex.on_key("dip")
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert pauses == ["pause"] * 5 and ex.machine.is_off()
    assert [r["state"] for r in drawing.ledger.rows() if r["event"] == "depth_hold"] == ["holding", "taken"]


@pytest.mark.parametrize("stop", ["land", "cancel"])
def test_depth_retry_honours_a_stop_arriving_as_the_final_clear_returns(drawing, monkeypatch, stop):
    ex, program = _held(drawing, monkeypatch)
    ex.resource = program["resources"][0]
    ex.prepare_pen(program)
    attempts = []

    def reacquired(*args, judge):
        attempts.append(judge)
        assert len(attempts) <= ex.SETUP_MOVES
        return False

    def clear(ledger):
        if stop == "land":
            ex.land_requested = True
        else:
            ex.cancelled = lambda: True

    monkeypatch.setattr(ex, "_over_start", reacquired)
    monkeypatch.setattr(ex, "clear_view", clear)
    with pytest.raises(ex_mod.Landed if stop == "land" else ex_mod.Cancelled):
        ex._depth_first(program, 2, drawing.ledger)
    assert attempts == [False] * ex.SETUP_MOVES and ex.machine.is_off()
    assert not any(row["event"] == "depth_hold" for row in drawing.ledger.rows())


@pytest.mark.parametrize("stop", ["land", "cancel"])
def test_depth_retry_checks_for_a_stop_after_the_sample_is_taken(drawing, monkeypatch, stop):
    ex, program = _held(drawing, monkeypatch)
    ex.resource = program["resources"][0]
    ex.prepare_pen(program)
    ex.camera = np.eye(4)
    over_start, lift_off = ex._over_start, ex.lift_off
    attempts = []

    def hover(*args, **kwargs):
        attempts.append(True)
        return len(attempts) >= 5 and over_start(*args, **kwargs)

    def lift(what, ledger):
        lift_off(what, ledger)
        if "lift after the depth hold" in what:
            if stop == "land":
                ex.land_requested = True
            else:
                ex.cancelled = lambda: True

    drawing.io.at_tick[200] = lambda: ex.on_key("dip")
    monkeypatch.setattr(ex, "_over_start", hover)
    monkeypatch.setattr(ex, "lift_off", lift)
    with pytest.raises(ex_mod.Landed if stop == "land" else ex_mod.Cancelled):
        ex._depth_first(program, 2, drawing.ledger)
    assert len(attempts) == 5 and ex.machine.is_off()
    assert [r["state"] for r in drawing.ledger.rows() if r["event"] == "depth_hold"] == ["holding", "taken"]


def test_depth_sample_counts_snag_trips_for_reacquire_and_decision(drawing, monkeypatch):
    """Repeated snag-guard trips in a depth sample follow the stroke policy instead of looping forever:
    trip 1 withdraws and retries, trip 2 withdraws and reacquires, trip 3 asks for an operator decision."""
    ex, program = _held(drawing, monkeypatch)
    ex.resource = program["resources"][0]
    ex.prepare_pen(program)
    ex.camera = np.eye(4)
    monkeypatch.setattr(ex, "_over_start", lambda *args, **kwargs: True)
    monkeypatch.setattr(ex, "lift_off", lambda *args, **kwargs: None)
    withdrawn, reacquired, decisions, attempts = [], [], [], []
    monkeypatch.setattr(ex, "_withdraw", lambda op_id, decide: withdrawn.append(decide) or True)
    monkeypatch.setattr(ex, "_reacquire", lambda *args, **kwargs: reacquired.append(args[2]))
    ex.wait_decision = lambda kind, *args, **kwargs: decisions.append(kind) or ex_mod.rules.LAND

    orig_exec = ex.io.execute

    def snag(plan, **kwargs):
        if "trim" not in plan.info:
            return orig_exec(plan, **kwargs)
        attempts.append(True)
        if len(attempts) > 5:
            pytest.fail("depth sample looped past 3 snag-guard trips without asking for a decision")
        ex.io.active = plan
        ex.io.safety["latch_reason"] = ex_mod.names.LATCH_GUARD_SNAG
        return "latched", 0, "snag"

    ex.io.execute = snag
    with pytest.raises(ex_mod.Landed):
        ex._depth_first(program, 2, drawing.ledger)
    assert len(attempts) == 3 and withdrawn == [False, False, True]
    assert len(reacquired) == 1 and "tripped twice" in reacquired[0]
    assert decisions == ["latched"] and ex.machine.is_off()
    assert not ex._depth_trips


def test_a_sheet_moved_during_the_depth_hold_stops_the_machine_and_sets_the_page_up_afresh(drawing, monkeypatch):
    """A forearm shoved while the needle runs at its depth hold (sim2 forearm rehearsal, 2026-12-11: the hold's goal
    watched nothing, and the needle ran on 39.6 s at 5.2 mm under the 10 mm clearance): the hold reads the sheet as a
    stroke does, stops with the machine off, retracts and sets the page up afresh (_reacquire_move), then holds the
    sample again on the new page, where + takes it."""
    import copy

    ex, program = _held(drawing, monkeypatch)
    ex.resource = program["resources"][0]
    ex.prepare_pen(program)
    ex.camera = np.eye(4)
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    ex.tracker = stub = StubTracker([0.0, 0.0])
    io, moved_at, reacquired = drawing.io, [], []
    monkeypatch.setattr(ex, "_over_start", lambda *args, **kwargs: True)

    def move():
        moved_at.append(len(io.executed))
        stub.field.samples.append((time.monotonic(), np.zeros(2), np.array([0.009, 0.0])))

    def reacquire(program, ledger, why, op_id=""):
        assert ex.machine.is_off() and not ex.depth_holding and ex._afresh
        reacquired.append(why)
        io.at_tick[40] = lambda: ex.on_key("dip")   # the hold again, on the page set up afresh: + takes it

    monkeypatch.setattr(ex, "_reacquire", reacquire)
    execute, ends = io.execute, []

    def watched(traj, **kwargs):
        if len(_hold_goals([goal for goal, _, _ in ends] + [traj])) > 3:
            pytest.fail("the depth hold ran on, window after window, with the sheet moved under it")
        status, index, text = execute(traj, **kwargs)
        ends.append((traj, status, index))
        return status, index, text

    io.execute = watched
    io.at_tick[60] = move   # in the hold, past the descent
    ex._depth_first(program, 2, drawing.ledger)
    holds = [(traj, status, index) for traj, status, index in ends if traj in _hold_goals([traj])]
    assert moved_at and len(holds) == 2 and len(reacquired) == 1
    assert "the print's correction at the pen moved 9.0 mm" in reacquired[0] and "during the depth hold" in reacquired[0]
    (first, status, index), _ = holds
    # cancelled within one MOVED_EVERY_S of the move, long before its window ran out
    assert status == "cancelled" and 60 < index < len(first.t) - 1
    assert first.t[index] - first.t[60] <= ex.MOVED_EVERY_S + 1e-9
    rows = [r for r in drawing.ledger.rows() if r["event"] == "depth_hold"]
    assert [r["state"] for r in rows] == ["holding", "left", "holding", "taken"]
    assert "9.0 mm" in rows[1]["moved"] and "moved" not in rows[3]
    assert ex.machine.log == [True, False, True, False] and ex.machine.is_off()


MOVED = "the print's correction at the pen moved 9.0 mm (page.track.stop_m 5 mm)"


def _hold_ready(drawing, monkeypatch):
    """_held's person, prepared to hold at s2's start with its hover passed (the hold's own watch under test)."""
    ex, program = _held(drawing, monkeypatch)
    ex.resource = program["resources"][0]
    ex.prepare_pen(program)
    ex.camera = np.eye(4)
    monkeypatch.setattr(ex, "_over_start", lambda *args, **kwargs: True)
    return ex, program


@pytest.mark.parametrize("wrist", [False, True], ids=["no-wrist-tracker", "wrist-tracker"])
@pytest.mark.parametrize("when", ["still", "late", "boundary"])
def test_the_overhead_watches_the_whole_depth_hold_each_exposure_on_its_own(drawing, monkeypatch, wrist, when):
    """The hold's dwell repeats the stroke's draw phase, where a stroke's overhead watch stops reading (codex review
    B2, 2026-12-11): with no wrist tracker (a camera that failed to open) nothing watched it, and the wrist's overhead
    check took the median since the hover, so 20 still exposures outvoted 3 fresh ones 12 mm off. The hold reads each
    new exposure on its own, all the while and across its windows: a shove late in a window, or exposed after a
    window's last tick, stops it at the next tick; a still sheet holds on until + takes it."""
    import copy

    ex, program = _hold_ready(drawing, monkeypatch)
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    ex.tracker = StubTracker([0.0, 0.0]) if wrist else None
    exposures = []   # the overhead's offset of the print from the stroke at each exposure, in turn

    def approach_slide(op, **kwargs):
        seen = len(exposures)   # as _marker_cursor: what was exposed before the watch began is not its own

        def check(*, advance=True):
            nonlocal seen
            for off in exposures[seen:]:
                seen += 1
                if off > ex._stop_m():
                    return f"the overhead read the print {off * 1e3:.1f} mm off the approaching stroke"
            return ""
        return check

    monkeypatch.setattr(ex, "_approach_slide", approach_slide)
    reacquired = []

    def reacquire(program, ledger, why, op_id=""):
        assert ex.machine.is_off() and not ex.depth_holding
        reacquired.append(why)

    monkeypatch.setattr(ex, "_reacquire", reacquire)
    io, goals, ends = drawing.io, [], []
    execute = io.execute
    still, shoved = (lambda: exposures.extend([0.0004] * 20)), (lambda: exposures.extend([0.012] * 3))

    def watched(traj, **kwargs):
        if not ex.depth_holding:
            return execute(traj, **kwargs)
        goals.append(traj)
        if len(goals) > 4:
            pytest.fail("the depth hold ran on, window after window, with the sheet shoved under it")
        last, take = len(traj.t) - 1, (lambda: ex.on_key("dip"))
        io.at_tick = {
            "still": [{60: still}, {60: still}, {60: still, 150: take}],
            "late": [{60: still}, {60: still, last - 20: shoved}, {150: take}],
            "boundary": [{60: still, last: lambda: exposures.append(0.012)}, {}, {150: take}],
        }[when][min(len(goals), 3) - 1]
        status, index, text = execute(traj, **kwargs)
        ends.append((status, index, last))
        return status, index, text

    io.execute = watched
    ex._depth_first(program, 2, drawing.ledger)
    rows = [r["state"] for r in drawing.ledger.rows() if r["event"] == "depth_hold"]
    if when == "still":
        assert not reacquired and rows == ["holding", "taken"] and ex.machine.log == [True, False]
        return
    assert len(reacquired) == 1 and "12.0 mm off" in reacquired[0] and "during the depth hold" in reacquired[0]
    assert rows == ["holding", "left", "holding", "taken"] and ex.machine.log == [True, False, True, False]
    status, index, last = ends[1]
    # the next tick after the shove was exposed (it lands after that tick's watch): late in the second window, or
    # the second window's first tick for one exposed after the first window's last
    assert status == "cancelled" and index == (last - 19 if when == "late" else 0)


def test_a_trim_pressed_on_the_tick_a_move_stops_the_hold_is_never_sent(drawing, monkeypatch):
    """ArmIO offers a goal's trim replacement after the tick's watch and before it reads the stop (codex review B4):
    a key pressed on the tick the hold reads a move must not send the moved hold again, its trim changed, for up to
    1 s of acceptance; the stop comes first."""
    ex, program = _hold_ready(drawing, monkeypatch)
    io, ex.ledger = drawing.io, drawing.ledger   # a draw runs: the keys trim its cartridge

    def reacquire(program, ledger, why, op_id=""):
        io.at_tick[150] = lambda: ex.on_key("dip")   # the hold again, on the page set up afresh: + takes it

    monkeypatch.setattr(ex, "_reacquire", reacquire)

    def press_and_move():
        ex.on_key("up")
        ex._stop_why = MOVED

    io.at_tick[100] = lambda: ex.on_key("up")   # a press with no move is sent at once (the control)
    io.at_tick[200] = press_and_move
    ex._depth_first(program, 2, drawing.ledger)
    assert [r["state"] for r in drawing.ledger.rows() if r["event"] == "depth_hold"] == [
        "holding", "left", "holding", "taken"]
    first = _hold_goals(io.executed)[0]
    assert [t for t, _ in io.replaced] == [pytest.approx(float(first.t[100]))]


@pytest.mark.parametrize("decision", ["land", "continue"])
def test_a_snag_on_the_tick_that_reads_a_move_keeps_its_trip_and_decision_then_sets_up_afresh(
        drawing, monkeypatch, decision):
    """The hardware latch outranks the move (ports.stop_reason; codex review B3): a third snag-guard trip on the
    tick the hold read a moved sheet withdraws, counts the trip and asks, as any third does; only a continue goes on,
    and then from a page set up afresh."""
    ex, program = _hold_ready(drawing, monkeypatch)
    monkeypatch.setattr(ex, "lift_off", lambda *args, **kwargs: None)
    withdrawn, reacquired, decisions, attempts = [], [], [], []
    monkeypatch.setattr(ex, "_withdraw", lambda op_id, decide: withdrawn.append(decide) or True)
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": reacquired.append((why, ex._afresh)))
    rule = ex_mod.rules.LAND if decision == "land" else ex_mod.rules.CONTINUE
    ex.wait_decision = lambda kind, *args, **kwargs: decisions.append(kind) or rule
    execute = ex.io.execute

    def snag(plan, **kwargs):
        if "trim" not in plan.info:
            return execute(plan, **kwargs)
        attempts.append(True)
        if len(attempts) == 4:
            ex.io.at_tick[150] = lambda: ex.on_key("dip")
            return execute(plan, **kwargs)
        if len(attempts) > 4:
            pytest.fail("the depth hold went on past its third snag-guard trip")
        ex.io.active = plan
        ex.io.safety["latch_reason"] = ex_mod.names.LATCH_GUARD_SNAG
        if len(attempts) == 3:
            ex._stop_why = MOVED   # the tick that latched read the move too
        return "latched", 0, "snag"

    ex.io.execute = snag
    if decision == "land":
        with pytest.raises(ex_mod.Landed):
            ex._depth_first(program, 2, drawing.ledger)
    else:
        ex._depth_first(program, 2, drawing.ledger)
    assert withdrawn == [False, False, True] and decisions == ["latched"]
    assert "tripped twice" in reacquired[0][0]
    rows = [r for r in drawing.ledger.rows() if r["event"] == "depth_hold"]
    assert MOVED in rows[5]["moved"] and rows[5]["state"] == "left"
    if decision == "land":
        assert len(attempts) == 3 and len(reacquired) == 1
        return
    assert len(attempts) == 4 and len(reacquired) == 2
    assert "during the depth hold" in reacquired[1][0] and reacquired[1][1]   # afresh
    assert rows[-1]["state"] == "taken" and ex.machine.is_off()


@pytest.mark.parametrize("resume", [False, True], ids=["in-session", "resumed"])
def test_a_move_after_a_sample_was_taken_holds_the_whole_series_again_on_the_new_setup(drawing, monkeypatch, resume):
    """A move at sample 2 of 3 (codex review B1): sample 1 was held on the old setup, so it is held again on the new
    one, from hold.start_m, and the depth is taken from the new setup's samples alone; a resume from the ledger alike."""
    ex, io = drawing.ex, drawing.io
    take, move = (lambda: ex.on_key("dip")), (lambda: setattr(ex, "_stop_why", MOVED))
    ex, program = _sampled(drawing, monkeypatch, [{150: take}, {100: lambda: (ex.on_key("down"), move())},
                                                  {150: take}, {150: take}, {150: take}])
    reacquired = []

    def reacquire(program, ledger, why, op_id=""):
        reacquired.append(why)
        if resume:
            ex.land_requested = True   # the run ends there; the next draws on from the ledger

    monkeypatch.setattr(ex, "_reacquire", reacquire)
    if resume:
        with pytest.raises(ex_mod.Landed):
            ex.draw(program, drawing.ledger, touch=False)
        io.safety.update(landed=0.0)
        ex.land_requested = False
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    rows = [r for r in drawing.ledger.rows() if r["event"] == "depth_hold"]
    assert [(r["state"], r.get("sample")) for r in rows] == [
        ("holding", 1), ("sampled", 1), ("holding", 2), ("left", 2),
        ("holding", 1), ("sampled", 1), ("holding", 2), ("sampled", 2), ("holding", 3), ("sampled", 3),
        ("taken", None)]
    assert len(reacquired) == 1 and "moved" in rows[3]
    holds = _hold_goals(io.executed)
    assert [tuple(np.round(goal.q[-1, :2], 4)) for goal in holds] == [
        (0.01, 0.0), (0.0, 0.01), (0.01, 0.0), (0.0, 0.01), (0.0, -0.01)]
    trims = [r for r in drawing.ledger.rows() if r["event"] == "pen_trim"]
    assert any(r.get("moved") and r["trim_m"] == 0.001 for r in trims)   # the series again from start_m
    after = [r for r in rows[4:] if r["state"] == "sampled"]
    assert rows[1]["trim_m"] == 0.001 and after[0]["trim_m"] == 0.001
    assert rows[-1]["trim_m"] == pytest.approx(float(np.median([r["trim_m"] for r in after])))


def _real_end_hold(ex, tracker):
    """A StubTracker that retires its holds as track.Tracker does (end_hold over its own drain and readings)."""
    from tatbot_session.track import Tracker

    tracker.ex, tracker.pending, tracker._pending_meta = ex, [], None
    tracker.drawing, tracker.drawing_tilt, tracker._drawn_end, tracker._tilt_prev = {}, {}, {}, {}
    tracker.end_hold = Tracker.end_hold.__get__(tracker)
    return tracker


def test_a_wrist_fit_that_fails_as_a_move_stops_the_hold_neither_keeps_the_pen_there_nor_hides_the_move(
        drawing, monkeypatch):
    """The hold's retirement reads the wrist's finished fits, and one can fail (codex review R2 B1): raised there, it
    ended the draw before the hold's row said the sheet moved, with no retract, and the arm held the needle where the
    skin had been. A failed fit is said and ends nothing: the `left` row says the move, the pen retracts with the
    machine off, and the page is set up afresh before the hold goes down again."""
    import copy

    from tatbot_session.track import Tracker

    ex, program = _hold_ready(drawing, monkeypatch)
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005   # a move sets the page up afresh: the pen retracts
    tracker = ex.tracker = _real_end_hold(ex, StubTracker([0.0, 0.0]))
    tracker.drain = Tracker.drain.__get__(tracker)
    tracker._log = lambda *args, **kwargs: None
    steps = []
    monkeypatch.setattr(ex, "_retract_for_setup",
                        lambda *args: steps.append(("retract", ex.machine.is_off(), ex.depth_holding)))
    monkeypatch.setattr(ex, "_stop_tracking", lambda: None)
    monkeypatch.setattr(ex, "_start_tracking", lambda *args: None)
    monkeypatch.setattr(ex, "_new_page", lambda *args: steps.append(("set up",)))
    monkeypatch.setattr(ex, "_ease_trims", lambda *args: None)
    io = drawing.io

    def fit_fails_as_the_sheet_moves():
        failed = Future()
        failed.set_exception(OSError("wrist fit failed"))
        tracker.pending.append(("frame", "s2", None, None, 1.0, False, 0, failed))
        ex._stop_why = MOVED
        io.at_tick = {150: lambda: ex.on_key("dip")}   # the hold again, on the page set up afresh: + takes it

    io.at_tick = {100: fit_fails_as_the_sheet_moves}
    ex._depth_first(program, 2, drawing.ledger)
    rows = [r for r in drawing.ledger.rows() if r["event"] == "depth_hold"]
    assert [r["state"] for r in rows] == ["holding", "left", "holding", "taken"] and MOVED in rows[1]["moved"]
    assert steps == [("retract", True, False), ("set up",)]
    assert any("wrist fit failed" in text for kind, _, text in drawing.node.events if kind == ex_mod.Event.KIND_ERROR)
    assert ex.machine.is_off() and not ex.depth_holding


def test_a_move_read_at_a_samples_hover_holds_the_whole_series_again_on_the_new_setup(drawing, monkeypatch):
    """A move read at sample 2's hover sets the page up afresh before that sample's hold (codex review R2 B2): sample
    1 stood on the old setup, as one the dwell's move stops does, so a `left` row says the move and the series is held
    again from sample 1, from hold.start_m; the depth is taken from the new setup's samples alone."""
    ex = drawing.ex
    take = lambda: ex.on_key("dip")   # noqa: E731
    ex, program = _sampled(drawing, monkeypatch, [{150: lambda: (ex.on_key("down"), take())}]
                           + [{150: take} for _ in range(3)])
    hover = ex._hover_stop

    def moved_at_s3s_hover(program, op, *args):
        hover(program, op, *args)
        if op["id"] == "s3" and not reacquired:
            ex._peel_reacquire_why = "the sheet peeled under the hover"

    reacquired = []
    monkeypatch.setattr(ex, "_hover_stop", moved_at_s3s_hover)
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": reacquired.append((why, op_id)))
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    rows = [r for r in drawing.ledger.rows() if r["event"] == "depth_hold"]
    assert reacquired == [("the sheet peeled under the hover", "s3")]
    assert [(r["state"], r.get("sample")) for r in rows] == [
        ("holding", 1), ("sampled", 1), ("left", 2),
        ("holding", 1), ("sampled", 1), ("holding", 2), ("sampled", 2), ("holding", 3), ("sampled", 3),
        ("taken", None)]
    assert "set up again at depth sample 2's hover" in rows[2]["moved"]
    after = [r for r in rows[3:] if r["state"] == "sampled"]
    assert rows[1]["trim_m"] == 0.0009 and after[0]["trim_m"] == 0.001   # again from start_m, not its old key
    assert rows[-1]["trim_m"] == pytest.approx(float(np.median([r["trim_m"] for r in after])))


@pytest.mark.parametrize("moved", [True, False], ids=["moved", "still"])
def test_a_series_cancelled_as_the_sheet_moved_resumes_from_start_m_and_a_still_one_from_its_samples(
        drawing, monkeypatch, moved):
    """A move read on the tick the operator cancels (codex review R2 B3): the `left` row says the move, but the run
    stops before any set-up, and the series' trim used to be reset only then, so the resumed series started at the
    interrupted sample's keyed trim, a lead over depths on the old setup. The `moved` row itself restarts the series
    from hold.start_m on the resume (as after a crash between the two). A cancel with the sheet still resumes as
    before: sample 1 kept, sample 2 held again."""
    ex = drawing.ex
    take = lambda: ex.on_key("dip")   # noqa: E731

    def cancel():
        for _ in range(4):
            ex.on_key("down")
        if moved:
            ex._stop_why = MOVED
        ex.cancelled = lambda: True

    ex, program = _sampled(drawing, monkeypatch, [{150: take}, {90: cancel}, *[{150: take} for _ in range(3)]])
    monkeypatch.setattr(ex, "_reacquire", lambda *args: pytest.fail("a cancelled run set the page up again"))
    with pytest.raises(ex_mod.Cancelled):
        ex.draw(program, drawing.ledger, touch=False)
    ex.cancelled = lambda: False
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    rows = [r for r in drawing.ledger.rows() if r["event"] == "depth_hold"]
    sampled = [(r["sample"], r["trim_m"]) for r in rows if r["state"] == "sampled"]
    start = ex.motion["pen"]["trim"]["hold"]["start_m"]
    restarts = [r for r in drawing.ledger.rows() if r["event"] == "pen_trim" and r.get("moved")]
    if not moved:
        assert [k for k, _ in sampled] == [1, 2, 3] and not restarts
        return
    assert MOVED in rows[3]["moved"] and rows[3]["trim_m"] < start
    assert [k for k, _ in sampled] == [1, 1, 2, 3] and sampled[1][1] == pytest.approx(start)
    assert len(restarts) == 1 and restarts[0]["trim_m"] == pytest.approx(start)


def test_a_hard_tilt_read_as_a_take_ends_the_hold_leaves_the_sample_and_sets_up_afresh(drawing, monkeypatch):
    """The hold's last wrist frames finish after its last tick and were read only as it retired, which dropped
    their readings unjudged (codex review R2 B5): a 25 deg skin tilt, past SKIN_TILT_RAD, let + take the depth on a
    sheet that moved. They are read before the sample is accepted, judged as the hold's ticks judge theirs: the
    sample is left, the row says why, and the page is set up afresh before the hold goes down again."""
    import copy

    ex, program = _hold_ready(drawing, monkeypatch)
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    tracker = ex.tracker = _real_end_hold(ex, StubTracker([0.0, 0.0]))
    late = [np.radians(25.0), np.radians(3.0)]   # the first hold's last frame, then the second's

    def drain(wait=False):
        if wait and late:
            tracker.drawing_tilt["s2"] = (ex.clock.now(), late.pop(0))

    tracker.drain = drain
    reacquired = []

    def reacquire(program, ledger, why, op_id=""):
        reacquired.append((why, ex._afresh))
        drawing.io.at_tick = {150: lambda: ex.on_key("dip")}   # the hold again, on the page set up afresh

    monkeypatch.setattr(ex, "_reacquire", reacquire)
    drawing.io.at_tick = {150: lambda: ex.on_key("dip")}
    ex._depth_first(program, 2, drawing.ledger)
    rows = [r for r in drawing.ledger.rows() if r["event"] == "depth_hold"]
    assert [r["state"] for r in rows] == ["holding", "left", "holding", "taken"]
    assert "tilted 25.0 deg" in rows[1]["moved"] and "moved" not in rows[3]
    assert len(reacquired) == 1 and "tilted 25.0 deg" in reacquired[0][0] and "during the depth hold" in reacquired[0][0]
    assert not tracker.drawing_tilt and ex.machine.is_off()


@pytest.mark.parametrize("tilt_deg", [25.0, 3.0])
def test_a_hold_s_retirement_keeps_a_hard_tilt_for_the_next_approach_and_drops_the_rest(setup, tilt_deg):
    """Tracker.end_hold drops a hold's readings, which vouch for no stroke (R1 B6), but a hard tilt among those it
    reads as it retires is a stop, not a vouching reading (codex review R2 B5): it is kept for the next approach's
    check (ArmExecutor._take_skin_stop); a tilt within SKIN_TILT_RAD goes with the rest."""
    import copy

    from tatbot_session.track import Tracker

    ex = setup.ex
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack["page"]["track"] = {"stop_m": 0.005}
    tracker = SimpleNamespace(correcting=True, drawing={}, drawing_tilt={}, _drawn_end={}, _tilt_prev={},
                              drawing_gap={}, drawing_tilt_step={}, ex=ex, _take=lambda **kw: None)

    def ready(*, wait):
        Tracker._say(tracker, {"moving": True, "skin_tilt_rad": np.deg2rad(tilt_deg)}, "late frame", "s2", 10.0)

    tracker.drain = ready
    ex.tracker = tracker
    Tracker.end_hold(tracker, "s2", wait=True)
    after = ex._take_skin_stop(ahead="s3")
    if tilt_deg < 20.0:
        assert after is None and not tracker.drawing_tilt
        return
    assert "tilted 25.0 deg" in after and not tracker.drawing_tilt


def _depth_rows(ledger):
    return [row for row in ledger.rows() if row["event"] == "depth_hold"]


@pytest.mark.parametrize("source", ["pose", "far", "peel"])
@pytest.mark.parametrize("cancel_retract", [False, True])
def test_sample_preparation_move_invalidates_before_retract(drawing, monkeypatch, source, cancel_retract):
    ex, ledger = drawing.ex, drawing.ledger

    def take():
        ex.on_key("dip")

    ex, program = _sampled(drawing, monkeypatch, [{80: lambda: ex.on_key("down"), 150: take}] + [{150: take} for _ in range(3)])
    ex, actions = _markerless_flat(drawing, monkeypatch, 0.005)
    ex.resource = program["resources"][0]
    ex.prepare_pen(program)
    ex.ledger = ledger
    monkeypatch.setattr(ex, "_hold_due", lambda *a: False)
    prepare, hover = ex._sample_from, ex._hover_stop
    injected = []

    def moved(cfg, taken, ledger, k):
        prepare(cfg, taken, ledger, k)
        if k != 2 or injected:
            return
        injected.append(k)
        if source == "pose":
            ex.node.camera = _pose(dx=0.060)
        elif source == "far":
            ex.tracker.drawn_far = (ex.clock.now(), 0.009, "s2")
        else:
            monkeypatch.setattr(ex, "_hover_stop", peeled)

    def peeled(program, op, *args):
        hover(program, op, *args)
        ex._peel_reacquire_why = "print peeled at the hover"
        monkeypatch.setattr(ex, "_hover_stop", hover)

    reset, retract = ex._new_page, ex._retract_for_setup

    def new_page(*args):
        reset(*args)
        ex.overhead = ex.camera = ex.node.camera.copy()

    def interrupt(*args):
        assert ex.machine.is_off()
        raise ex_mod.Cancelled()

    monkeypatch.setattr(ex, "_sample_from", moved)
    monkeypatch.setattr(ex, "_new_page", new_page)
    if cancel_retract:
        monkeypatch.setattr(ex, "_retract_for_setup", interrupt)
        with pytest.raises(ex_mod.Cancelled):
            ex._depth_first(program, 2, ledger)
        assert _depth_rows(ledger)[-1].get("moved")
        monkeypatch.setattr(ex, "_retract_for_setup", retract)
        new_page(program, False, ledger)  # the resume's setup reads the sheet where it now stands
    ex._depth_first(program, 2, ledger)
    samples = [r for r in _depth_rows(ledger) if r["state"] == "sampled"]
    assert "afresh" in actions and [r["sample"] for r in samples] == [1, 1, 2, 3]
    assert [r["trim_m"] for r in samples[:2]] == pytest.approx([0.0009, 0.001])


def _hold_with_tracker(drawing, monkeypatch):
    """One dry hold using the real tracker's queues, without a camera or fit worker."""
    from copy import deepcopy

    ex, program = _hold_ready(drawing, monkeypatch)
    ex.stack = deepcopy(ex.stack)
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    ex.run_dir.mkdir(exist_ok=True, parents=True)
    tracker = ex.tracker = ex_mod.track.Tracker(ex, None, None, {"tip_cam_m": [0, 0, 0.1]}, {"mode": "correct"})
    op = program["ops"][2]

    def log(name, op_id, end, tcp, stamp, row, **kw):
        tracker._say(row, name, op_id, stamp)

    monkeypatch.setattr(tracker, "_log", log)
    return ex, program, tracker, op


def test_hold_retains_the_unread_series_through_the_lift(drawing, monkeypatch):
    ex, program, tracker, op = _hold_with_tracker(drawing, monkeypatch)

    def unread():
        tracker._say({"moving": True}, "unread", op["id"], ex.clock.now())

    def take():
        unread()
        unread()
        ex.on_key("dip")

    def lift(*args):
        assert ex.machine.is_off()
        unread()

    drawing.io.at_tick[150] = take
    monkeypatch.setattr(ex, "lift_off", lift)
    monkeypatch.setattr(ex, "_reacquire", lambda *a: None)
    assert ex._depth_sample(program, 2, 0.0, [0, 0], (1, 1), drawing.ledger) is None
    assert "last 3 readings" in _depth_rows(drawing.ledger)[-1]["moved"]


def test_hold_judges_a_completed_supplemental_depth_fit(drawing, monkeypatch):
    ex, program, tracker, op = _hold_with_tracker(drawing, monkeypatch)

    def take():
        fit = Future()
        fit.set_result((0.0, 0.012))
        tracker._depth_read = (op["id"], ex.clock.now(), fit)
        ex.on_key("dip")

    drawing.io.at_tick[150] = take
    monkeypatch.setattr(ex, "_reacquire", lambda *a: None)
    assert ex._depth_sample(program, 2, 0.0, [0, 0], (1, 1), drawing.ledger) is None
    assert "12.0 mm" in _depth_rows(drawing.ledger)[-1]["moved"]
    assert not tracker.depth_pending and ex._finish_depth_stop() is None


@pytest.mark.parametrize("outcome", ["take", "accepted", "cancel", "second-snag"])
def test_hold_judges_older_fit_after_capture_submission_fails(drawing, monkeypatch, outcome):
    """An older accepted fit must retire with the hold. An older hard tilt must survive any exit."""
    ex, program, tracker, op = _hold_with_tracker(drawing, monkeypatch)
    ex._depth_trips = {2: 1}
    tilt = {"moving": True, "skin_tilt_rad": np.radians(25)}

    class Fit(Future):
        def result(self, timeout=None):
            if not self.done():
                self.set_result({"moving": True, "accepted": True, "tip_m": [0, 0]} if outcome == "accepted" else tilt)
            return super().result(timeout)

    def late_frames():
        tracker.pending.append(("earlier", op["id"], None, None, ex.clock.now(), None, 0, Fit()))
        captured = Future()
        captured.set_result((None, None, {}, ex.io.q, (ex.clock.now(), ex.clock.utc()), None))
        tracker._grabs.append(("latest", (op["id"], ex._ride), None, captured))
        if outcome in ("take", "accepted"):
            ex.on_key("dip")
        elif outcome == "cancel":
            ex.cancelled = lambda: True

    def failed_submit(*args, **kwargs):
        raise RuntimeError("failed to submit capture")

    monkeypatch.setattr(tracker, "_submit", failed_submit)
    drawing.io.at_tick[50] = late_frames
    if outcome == "second-snag":
        drawing.io.script = [("latched", 50, {"latch_reason": ex_mod.names.LATCH_GUARD_SNAG}, None)]
        monkeypatch.setattr(ex, "_withdraw", lambda *a: True)
        monkeypatch.setattr(ex, "_retract_for_setup", lambda *a: None)
    if outcome == "cancel":
        with pytest.raises(ex_mod.Cancelled):
            ex._depth_sample(program, 2, 0.0, [0, 0], (2, 3), drawing.ledger)
    else:
        ex._depth_sample(program, 2, 0.0, [0, 0], (2, 3), drawing.ledger)
    last = _depth_rows(drawing.ledger)[-1]
    if outcome == "accepted":
        assert last["state"] == "sampled"
        monkeypatch.setattr(ex, "_is_constellation_active", lambda: True)
        tracker.lift_reading = False
        led = ex._wrist_led
        tracker.start_stroke(op["id"])
        tracker.after_lift(op)
        assert ex._wrist_led == led
    else:
        assert last["state"] == "left" and "tilted 25.0 deg" in last["moved"]
    assert not tracker.pending and op["id"] not in tracker.drawing
    assert any("failed to submit capture" in msg for _, _, msg in drawing.node.events)


def test_trim_key_during_lift_keeps_the_depth_taken_and_the_series_median(drawing, monkeypatch):
    ex = drawing.ex
    ex, program = _sampled(drawing, monkeypatch, [{160: lambda: ex.on_key("dip")} for _ in range(3)])
    lift = ex.lift_off

    def reset(what, ledger):
        if "lift after depth sample 2" in what:
            assert ex.machine.is_off() and not ex.depth_holding
            ex.on_key("reset")
        lift(what, ledger)

    monkeypatch.setattr(ex, "lift_off", reset)
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    samples = _depth_rows(drawing.ledger)
    second = next(r for r in samples if r.get("sample") == 2 and r["state"] == "sampled")
    assert second["trim_m"] == second["held_m"] == samples[-1]["trim_m"] == pytest.approx(0.0013)


class SlowOff(Switch):
    """A switch whose reply to off comes `delay` s after it is asked; None: it never comes."""

    def __init__(self, delay):
        super().__init__()
        self.delay, self.replied, self.waits = delay, False, []

    def wait(self, on, timeout_s):
        self.set(on)
        self.waits.append(timeout_s)
        self.replied = not on and self.delay is not None and self.delay <= timeout_s
        time.sleep(min(timeout_s, self.delay if self.delay is not None else timeout_s))
        return self.replied

    def is_off(self):
        return not self.on and self.replied


@pytest.mark.parametrize("delay", [0.05, None], ids=["delayed", "missing"])
def test_a_set_up_after_a_move_waits_for_the_switch_to_confirm_the_machine_off(drawing, monkeypatch, delay):
    """A move asks the machine off and the pen retracts at once; the page is set up again over the skin only once the
    switch replies to that off (codex review B5): a late reply is waited for, up to machine.confirm_s, and with none
    the run ends there, the pen clear and no set-up begun."""
    import copy

    ex, program = _hold_ready(drawing, monkeypatch)
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack.setdefault("machine", {})["confirm_s"] = 0.2
    ex.machine = SlowOff(delay)
    ex.machine.set(True)
    steps = []
    monkeypatch.setattr(ex, "_retract_for_setup", lambda *args: steps.append("retract"))
    monkeypatch.setattr(ex, "_stop_tracking", lambda: steps.append("tracking stopped"))
    monkeypatch.setattr(ex, "_new_page", lambda *args: steps.append("set up"))
    monkeypatch.setattr(ex, "_start_tracking", lambda *args: None)
    monkeypatch.setattr(ex, "_ease_trims", lambda *args: None)
    ex._afresh = True
    if delay is None:
        with pytest.raises(RuntimeError, match="did not confirm it off"):
            ex._reacquire(program, drawing.ledger, MOVED, "s2")
        assert steps == ["retract"] and ex.machine.waits == [0.2]
        return
    ex._reacquire(program, drawing.ledger, MOVED, "s2")
    assert steps == ["retract", "tracking stopped", "set up"] and ex.machine.is_off()


@pytest.mark.parametrize("initial", [0.004, 0.0, -0.002])
def test_preview_keys_select_wet_trim_while_the_unpowered_tube_stays_clear(drawing, monkeypatch, initial):
    ex, program = _held(drawing, monkeypatch)
    ex.motion = copy.deepcopy(HOLD)
    del ex.motion["pen"]["trim"]["hold"]["mode"]  # a missing mode also selects preview
    program["start_trim_m"] = initial
    io = drawing.io
    confirmed = Mock(wraps=ex.require_off)
    monkeypatch.setattr(ex, "require_off", confirmed)
    ticks = []

    def sample(key):
        # The initial pose is solved at the selected preview height. An unchanged key
        # needs no depth ramp or extra dwell while the simulated operator waits for it.
        assert io.active.info["trim"].settled_s() == 0.0
        height = drawing.calls[-1]["pen"].height_m + io.active.q[100, 2]
        ticks.append((ex.machine.is_off(), height))
        ex.on_key(key)

    def take():
        ticks.append((ex.machine.is_off(), drawing.calls[-1]["pen"].height_m + io.active.q[200, 2]))
        ex.on_key("dip")

    lift = ex.lift_off

    def withdraw(what, ledger=None):
        if "after the depth hold" in what:
            assert ex.machine.is_off()
        return lift(what, ledger)

    monkeypatch.setattr(ex, "lift_off", withdraw)
    io.at_tick = {100: lambda: sample("down"), 200: take}
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    confirmed.assert_any_call("s2 dry depth preview")
    wet = initial - ex.motion["pen"]["trim"]["step_m"]
    ride = ex.pen.height_m
    assert all(off for off, _ in ticks)
    assert [height for _, height in ticks] == pytest.approx(
        [max(ride + trim + 0.001, ex.pen.reach_m + 0.0027) for trim in (initial, wet)])
    assert ex.trims["pen"] == pytest.approx(wet)
    hold, = _hold_goals(io.executed)
    strokes = [goal for goal in io.executed if "trim" in getattr(goal, "info", {}) and goal is not hold]
    assert [goal.info["trim"].end_m for goal in strokes] == pytest.approx([wet, wet])
    assert all(call["pen"].height_m == ride for call in drawing.calls[1:])
    assert ex.machine.log == [True, False]  # powered wet strokes only
    rows = [row for row in drawing.ledger.rows() if row["event"] == "depth_hold"]
    assert [(r["state"], r["mode"]) for r in rows] == [("holding", "preview"), ("taken", "preview")]
    assert rows[-1]["held_m"] == rows[-1]["trim_m"] == pytest.approx(wet)
    assert rows[-1]["preview_target_height_m"] == pytest.approx(ticks[-1][1])
    assert any("preview" in text and "machine stays off" in text for _, _, text in drawing.node.events)


def test_preview_requires_a_fresh_off_reply_before_planning_descent(drawing, monkeypatch):
    ex, program = _held(drawing, monkeypatch)
    ex.motion = copy.deepcopy(HOLD)
    ex.motion["pen"]["trim"]["hold"]["mode"] = "preview"
    ex.resource = program["resources"][0]
    ex.prepare_pen(program)
    ex.machine.wait = lambda on, timeout: False
    with pytest.raises(RuntimeError, match="s2 dry depth preview requires a fresh reply"):
        ex._depth_sample(program, 2, 0.0, [0, 0], (1, 1), drawing.ledger)
    assert not drawing.calls and not _hold_goals(drawing.io.executed)


@pytest.mark.parametrize("mode", ["preview", "tactile"])
def test_sample_series_uses_wet_trims_and_only_offsets_a_tactile_selection(drawing, monkeypatch, mode):
    ex = drawing.ex

    def take():
        ex.on_key("dip")

    ex, program = _sampled(drawing, monkeypatch, [{290: take} for _ in range(3)])
    ex.motion = copy.deepcopy(SAMPLED)
    ex.motion["pen"]["trim"]["hold"].update(mode=mode, draw_offset_m=-0.0005)
    program["start_trim_m"] = -0.002
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    rows = [r for r in drawing.ledger.rows() if r["event"] == "depth_hold"]
    assert all(r["mode"] == mode for r in rows)
    # lead_m is 0.3 mm over the median wet trim. Dry preview poses never enter the layer.
    assert [r["trim_m"] for r in rows if r["state"] == "sampled"] == pytest.approx([-0.002, -0.0017, -0.0015])
    expected = -0.0017 if mode == "preview" else -0.0022
    assert rows[-1]["trim_m"] == pytest.approx(expected)
    assert drawing.io.executed[-1].info["trim"].end_m == pytest.approx(expected)


def test_partial_series_keeps_samples_from_one_hold_mode(drawing, monkeypatch):
    ex, _ = _held(drawing, monkeypatch)
    row = {"op": "s2", "cartridge": "pen", "state": "sampled", "sample": 1, "samples": 3,
           "trim_m": 0.001, "held_m": 0.001, "along_m": 0.0, "xy_m": [0.0, 0.0]}
    drawing.ledger.append("depth_hold", ex.arm, **row)  # records before mode existed used a running needle
    saved, _ = ex._saved_samples(drawing.ledger, "pen", 3)
    assert len(saved) == 1
    ex.motion = copy.deepcopy(HOLD)
    ex.motion["pen"]["trim"]["hold"]["mode"] = "preview"
    assert not ex._saved_samples(drawing.ledger, "pen", 3)[0]
    drawing.ledger.append("depth_hold", ex.arm, **row, mode="preview")
    saved, _ = ex._saved_samples(drawing.ledger, "pen", 3)
    assert [r["mode"] for r in saved.values()] == ["preview"]


def test_a_person_s_run_holds_at_its_first_stroke_for_the_depth_before_it_dips(drawing, monkeypatch):
    """The depth hold: before the cartridge's first dip the pen goes to the first stroke's start with the machine on, at
    pen.trim.hold.start_m, and stays while the keys trim it; + takes the depth (no dip scale step), the machine stops,
    the pen lifts, the cap is dipped and every stroke draws at that depth. A resume holds no more; a program for
    silicone never does."""
    ex, program = _held(drawing, monkeypatch)
    io, events = drawing.io, drawing.node.events
    order = []
    from tatbot_session import cap

    monkeypatch.setattr(cap, "dip", lambda ex_, res, op_id, index, ledger, **_: order.append(("dip", len(io.executed))) or True)
    io.at_tick = {100: lambda: ex.on_key("down"), 105: lambda: ex.on_key("down"), 200: lambda: ex.on_key("dip")}   # eased in by 0.94 s
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    (hold,) = _hold_goals(io.executed)
    assert np.all(hold.q[:, :2] == [0.0, 0.0]) and np.isclose(hold.t[-1], 3.0)   # the start of s2, one window
    assert io.active is not hold and len(io.replaced) == 2                       # the keys replaced its goal twice
    rows = drawing.ledger.rows()
    assert [r["trim_m"] for r in rows if r["event"] == "pen_trim"] == [0.001, 0.0009, 0.0008]
    assert [(r["op"], r["cartridge"], r["state"], r.get("trim_cap_m"), r.get("trim_m"), r.get("held_m"))
            for r in rows if r["event"] == "depth_hold"] == [("s2", "pen", "holding", -0.0025, None, None),
                                                             ("s2", "pen", "taken", None, 0.0008, 0.0008)]
    assert not any(r["event"] == "dip_scale" for r in rows)
    assert order == [("dip", io.executed.index(hold) + 2)]    # after the hold and its lift, before any stroke
    assert ex.machine.log == [True, False, True, False]       # the hold's, then the strokes'
    strokes = [goal for goal in io.executed if "trim" in (getattr(goal, "info", None) or {}) and goal is not hold]
    assert [goal.info["trim"].end_m for goal in strokes] == [pytest.approx(0.0008)] * 2   # s2 and s3 draw at it
    texts = [text for kind, _, text in events if kind == "pen_trim"]
    assert "tactile" in texts[0] and "needle runs with no ink" in texts[0]
    assert all(r["mode"] == "tactile" for r in rows if r["event"] == "depth_hold")
    assert drawing.calls[0]["pen"].height_m == ex.pen.height_m
    assert "tactile taken: pen draws at wet trim +0.80 mm; dipping" in texts
    held = len(io.executed)
    assert ex.draw(program, drawing.ledger, touch=False) == "complete" and len(io.executed) == held   # all done
    again = {**program, "ops": [*program["ops"], _stroke("s4", "black")]}
    assert ex.draw(again, drawing.ledger, touch=False) == "complete" and len(_hold_goals(io.executed)) == 1
    silicone, other = {**program, "substrate": "silicon_skin"}, Ledger(drawing.ledger.path.with_name("other.jsonl"))
    assert ex.draw(silicone, other, touch=False) == "complete" and len(_hold_goals(io.executed)) == 1


TOUCH = {**MOTION, "pen": {**MOTION["pen"], "trim": {**MOTION["pen"]["trim"], "hold": HOLD["pen"]["trim"]["hold"]}}}


def test_a_run_that_asks_holds_a_pen_with_no_machine_over_its_first_stroke_until_the_keys_bring_it_to_touch(
        drawing, monkeypatch):
    """`tatbot ros draw --depth-hold` (the program's depth_hold) on silicone with a felt marker: before its first
    stroke the pen goes to that stroke's start at its own stroke height, pen.trim.hold.start_m up, and stays while the
    keys lower it; + takes the depth, the pen lifts and every stroke draws at it. One place, no machine, no palette to
    read. The same program without the ask holds nowhere, and a pen held over the page never does."""
    from tatbot_session import cap

    ex, io, events = drawing.ex, drawing.io, drawing.node.events
    ex.motion = TOUCH
    monkeypatch.setattr(cap, "station_seen", lambda *args: pytest.fail("a pen that takes no dips reads no palette"))
    plain = {**_program(_stroke("s0", "blue"), _stroke("s1", "blue"), resources=[_resource("blue", "sky_blue")]),
             "substrate": "silicon_skin"}
    program = {**plain, "depth_hold": True}
    io.at_tick = {100: lambda: ex.on_key("down"), 105: lambda: ex.on_key("down"), 200: lambda: ex.on_key("dip")}
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    (hold,) = _hold_goals(io.executed)
    assert np.all(hold.q[:, :2] == [0.0, 0.0]) and np.isclose(hold.t[-1], 3.0)   # the start of s0, one window
    rows = drawing.ledger.rows()
    assert [r["trim_m"] for r in rows if r["event"] == "pen_trim"] == [0.001, 0.0009, 0.0008]
    assert [(r["op"], r["state"], r["mode"], r.get("trim_m")) for r in rows if r["event"] == "depth_hold"] == [
        ("s0", "holding", "touch", None), ("s0", "taken", "touch", 0.0008)]
    assert not any(r["event"] == "dip_scale" for r in rows)
    strokes = [goal for goal in io.executed if "trim" in (getattr(goal, "info", None) or {}) and goal is not hold]
    assert [goal.info["trim"].end_m for goal in strokes] == [pytest.approx(0.0008)] * 2   # s0 and s1 draw at it
    assert drawing.calls[0]["pen"].height_m == ex.pen.height_m    # held where its strokes will draw, not over them
    texts = [text for kind, _, text in events if kind == "pen_trim"]
    assert "touch, the pen at its stroke height" in texts[0] and "Fn+S lowers it until the tip touches" in texts[0]
    assert "touch taken: pen draws at +0.80 mm, where its tip touched" in texts
    held = len(io.executed)
    assert ex.draw(program, drawing.ledger, touch=False) == "complete" and len(io.executed) == held   # all done
    other = Ledger(drawing.ledger.path.with_name("other.jsonl"))
    assert ex.draw(plain, other, touch=False) == "complete" and len(_hold_goals(io.executed)) == 1
    import dataclasses

    import tatbot_motion

    hold = ex.motion["pen"]["trim"]["hold"]
    assert ex._holds(program, hold) and not ex._holds(plain, hold)
    ex.pen = dataclasses.replace(ex.pen, mode=tatbot_motion.HOVER)   # a rehearsal's pen
    assert not ex._holds(program, hold)


def test_a_palette_the_overhead_cannot_place_ends_a_person_s_run_before_the_depth_hold(drawing, monkeypatch):
    """2026-11-23: a cable lay over a corner of the palette's tag; the depth hold ran its dry needle on a forearm, and
    the first dip after it found the tag in 0 of 24 shots and ended the run. The station is read before the hold as
    the dip will read it: unread, the run ends with the machine never on and no hold, and says nothing touched."""
    ex, program = _held(drawing, monkeypatch)
    from tatbot_bridge.station import UnmeasuredError

    def unseen(ex_, directory):
        raise UnmeasuredError("the D555 measured the palette tag in 0 of 24 shots (the tag unseen)")

    ex.station_reader = unseen
    with pytest.raises(RuntimeError, match=r"0 of 24 shots \(the tag unseen\): read before the depth hold, so no "
                       r"needle has touched the skin"):
        ex.draw(program, drawing.ledger, touch=False)
    assert ex.machine.log == [] and not _hold_goals(drawing.io.executed)
    assert not any(r["event"] == "depth_hold" for r in drawing.ledger.rows())


def test_a_depth_hold_nobody_takes_goes_on_where_it_holds_and_a_land_ends_it_untaken(drawing, monkeypatch):
    """A window that runs out with no + is followed by another from the held knot at the trim it held, the machine
    still on; a land during the hold stops the machine, lifts the pen and lands with no depth taken, so the resumed
    run holds again before it dips."""
    ex, program = _held(drawing, monkeypatch)
    io = drawing.io
    io.at_tick = {100: lambda: ex.on_key("down")}

    def second_window(traj, **kw):   # the fake's ticks count per goal: land in the second window
        if len(_hold_goals(io.executed)) == 1 and len(traj.t) > 50:
            io.at_tick = {30: lambda: setattr(ex, "land_requested", True)}
        return execute(traj, **kw)

    execute = io.execute
    monkeypatch.setattr(io, "execute", second_window)
    with pytest.raises(ex_mod.Landed):
        ex.draw(program, drawing.ledger, touch=False)
    first, second = _hold_goals(io.executed)
    assert second.info["trim"].start_m == pytest.approx(0.0009) and np.all(second.q[:, :2] == first.q[-1, :2])
    assert drawing.dips == [] and ex.machine.log == [True, False] and drawing.lifts
    assert [r["state"] for r in drawing.ledger.rows() if r["event"] == "depth_hold"] == ["holding", "left"]
    io.safety.update(landed=0.0)
    io.at_tick = {150: lambda: ex.on_key("dip")}
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert drawing.dips == ["d1"] and len(_hold_goals(io.executed)) == 3
    assert [r.get("trim_m") for r in drawing.ledger.rows() if r["event"] == "depth_hold"][-1] == 0.0009


SAMPLED = {**HOLD, "pen": {**HOLD["pen"], "trim": {**HOLD["pen"]["trim"], "hold": {
    **HOLD["pen"]["trim"]["hold"], "samples": 3, "lead_m": 0.0003}}}}


def _sampled(drawing, monkeypatch, presses):
    """_held's person, holding at three samples (SAMPLED) over three strokes 10 mm apart; `presses`: each hold goal's
    io.at_tick in turn, set as its goal starts."""
    ex, program = _held(drawing, monkeypatch)
    ex.motion, io = SAMPLED, drawing.io
    lines = {"s2": [[0.0, 0.0], [0.02, 0.0]], "s3": [[0.0, 0.01], [0.02, 0.01]], "s4": [[0.0, -0.01], [0.02, -0.01]]}
    program = {**program, "ops": [*program["ops"][:2], *({**_stroke(sid, "black"), "points_m": pts}
                                                        for sid, pts in lines.items())]}
    presses, execute = iter(presses), io.execute

    def holding(traj, **kw):
        if ex.depth_holding:
            io.at_tick = next(presses)
        return execute(traj, **kw)
    monkeypatch.setattr(io, "execute", holding)
    return ex, program


def test_a_person_s_depth_is_taken_at_samples_on_the_lines_and_a_flat_page_draws_at_their_median(drawing, monkeypatch):
    """hold.samples 3: the hold goes to the drawing's centre on s2, then the farthest places (the starts of s3 and s4),
    each with the machine on; the first starts at start_m, each after lead_m over the depths held before it (their
    median); Fn+X puts a sample back where it started, not at 0. A flat page has no surface for a layer to lift, so it
    draws at the samples' median."""
    ex, io = drawing.ex, drawing.io
    down, up = (lambda: ex.on_key("down")), (lambda: ex.on_key("up"))
    take, back = (lambda: ex.on_key("dip")), (lambda: ex.on_key("reset"))
    ex, program = _sampled(drawing, monkeypatch, [{100: down, 105: down, 200: take}, {100: up, 200: take},
                                                  {100: down, 150: back, 250: take}])
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    holds = _hold_goals(io.executed)
    assert [tuple(np.round(goal.q[-1, :2], 4)) for goal in holds] == [(0.01, 0.0), (0.0, 0.01), (0.0, -0.01)]
    rows = drawing.ledger.rows()
    assert [(r["state"], r["op"], r.get("sample"), r.get("trim_m"), r.get("held_m")) for r in rows
            if r["event"] == "depth_hold"] == [
        ("holding", "s2", 1, None, None), ("sampled", "s2", 1, 0.0008, 0.0008),
        ("holding", "s3", 2, None, None), ("sampled", "s3", 2, 0.0012, 0.0012),
        ("holding", "s4", 3, None, None), ("sampled", "s4", 3, 0.0013, 0.0013),
        ("taken", "s2", None, 0.0012, 0.0012)]
    assert [(r["trim_m"], r.get("sample")) for r in rows if r["event"] == "pen_trim"] == [
        (0.001, None), (0.0009, None), (0.0008, None),            # the first from start_m, two presses down
        (0.0011, 2), (0.0012, None),                              # 0.8 + lead 0.3, one up
        (0.0013, 3), (0.0012, None), (0.0013, None),              # median 1.0 + 0.3, one down, Fn+X back to its start
        (0.0012, None)]                                           # the median: the flat page's trim
    assert all(r.get("dry_s", 0.0) >= 0.0 and r["along_m"] >= 0.0 for r in rows if r.get("state") == "sampled")
    assert ex.machine.log == [True, False] * 3 + [True, False] and drawing.dips == ["d1"]
    strokes = [goal for goal in io.executed if "trim" in (getattr(goal, "info", None) or {})
               and not any(goal is hold for hold in holds)]
    assert [goal.info["trim"].end_m for goal in strokes] == [pytest.approx(0.0012)] * 3
    texts = [text for kind, _, text in drawing.node.events if kind == "pen_trim"]
    assert any(t.startswith("depth sample 2 of 3, 0.0 mm along s3 at (+0.0 +10.0) mm on the print") for t in texts)
    assert any(t.startswith("pen +1.30 mm of ±4.0") and t.endswith(": back where the depth hold started") for t in texts)
    assert any(t.startswith("tactile depth taken at 3 samples") and "a flat page" in t for t in texts)


def test_a_sample_left_untaken_holds_again_on_resume_from_the_samples_left(drawing, monkeypatch):
    """A land at the second sample leaves it; the resumed run keeps the first and holds at the second and third."""
    ex, io = drawing.ex, drawing.io
    take, land = (lambda: ex.on_key("dip")), (lambda: setattr(ex, "land_requested", True))
    ex, program = _sampled(drawing, monkeypatch, [{150: take}, {30: land}, {150: take}, {150: take}])
    with pytest.raises(ex_mod.Landed):
        ex.draw(program, drawing.ledger, touch=False)
    assert [(r["state"], r.get("sample")) for r in drawing.ledger.rows() if r["event"] == "depth_hold"] == [
        ("holding", 1), ("sampled", 1), ("holding", 2), ("left", 2)]
    io.safety.update(landed=0.0)
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert [(r["state"], r.get("sample")) for r in drawing.ledger.rows() if r["event"] == "depth_hold"][4:] == [
        ("holding", 2), ("sampled", 2), ("holding", 3), ("sampled", 3), ("taken", None)]
    assert len(_hold_goals(io.executed)) == 4 and drawing.dips == ["d1"]


def test_a_curved_page_s_strokes_ride_the_samples_depths_over_the_deepest_and_an_ease_keeps_them(setup, monkeypatch):
    """On a curved page the taken trim is the deepest sample's keys, and the planners' surface lifts by the others'
    (curved.Sampled), which a resume rebuilds from the ledger; easing the trim to its cap eases each sample with it."""
    from tatbot_session import curved

    ex, program, _ = _curved_executor(setup, monkeypatch)
    _needles(setup, monkeypatch)
    monkeypatch.setattr(ex_mod.config, "workspace_arm", lambda repo, arm: {"tool_id": "pen"})
    ex._install_surface(ex._fit_surface(program, ex.used()))
    ex.motion, ex.resource = SAMPLED, {"id": "black", "tool": {"id": "pen"}}
    ex.prepare_pen({"tool": {"id": "pen"}})
    ledger, cap = setup.ledger, ex._cap_for([])
    rows = [{"trim_m": trim, "held_m": max(trim, cap), "xy_m": xy}
            for trim, xy in ((-0.0035, [0.0, 0.0]), (-0.0010, [0.01, 0.0]), (-0.0020, [-0.01, 0.0]))]
    ex.trims["pen"] = -0.002
    ex._depth_take({"id": "s0"}, rows, ledger)
    assert ex.trims["pen"] == pytest.approx(-0.0035) and "pen" in ex.depth_held
    taken = [r for r in ledger.rows() if r["event"] == "depth_hold"][-1]
    assert taken["layer"] == {"at_m": [[0.0, 0.0], [0.01, 0.0], [-0.01, 0.0]], "lift_m": [0.0, 0.0025, 0.0015]}
    surface = ex._on_surface()["surface"]
    assert isinstance(surface, curved.Sampled)
    lifted, plain = surface.lift([[0.01, 0.0]])[0], surface.surface.lift([[0.01, 0.0]])[0]
    assert np.linalg.norm(lifted - plain) == pytest.approx(0.0025, abs=2e-5)
    ex._ease_trims(ledger, "a set-up")   # the cap at -2.5 mm: the trim rises 1.0 mm, each sample's lift falls by it
    assert ex.trims["pen"] == pytest.approx(cap) and ex.depth_layers["pen"][1] == pytest.approx([0.0, 0.0015, 0.0005])
    eased = [r for r in ledger.rows() if r["event"] == "pen_trim"][-1]
    assert eased["eased_from_m"] == -0.0035 and eased["layer"]["lift_m"] == [0.0, 0.0015, 0.0005]
    ex.depth_layers = {}
    restored = {row["cartridge"]: row["layer"]["lift_m"] for row in ledger.rows() if row.get("layer")}
    assert restored == {"pen": [0.0, 0.0015, 0.0005]}   # draw() rebuilds depth_layers from these rows, the last of each


def test_depth_hold_resumes_at_the_unmeasured_places_of_a_closed_stroke(setup, monkeypatch):
    ex, ledger = setup.ex, setup.ledger
    ex.motion, ex.resource = SAMPLED, {"id": "black", "tool": {"id": "pen"}}
    square = {**LINE, "closed": True, "resource_id": "black",
              "points_m": [[0., 0.], [0.04, 0.], [0.04, 0.04], [0., 0.04]]}
    program = {"ops": [square]}
    # The previous sampler visited the three explicit sides. Its second sample
    # has the same ordinal as a different place on the closing edge now.
    for k, (_, arc, xy) in enumerate(ex._depth_places({"ops": [{**square, "closed": False}]}, 0)[:2], 1):
        ledger.append("depth_hold", ex.arm, op=square["id"], cartridge="pen", state="sampled",
                      sample=k, samples=3, along_m=round(arc, 6), xy_m=xy.round(6).tolist())
    visits, selected = [], []

    def sample(program, index, arc, xy, of, ledger):
        visits.append(arc)
        return {"along_m": round(arc, 6)}

    monkeypatch.setattr(ex, "_over_start", lambda *args, **kwargs: True)
    monkeypatch.setattr(ex, "_sample_from", lambda *args: None)
    monkeypatch.setattr(ex, "_depth_sample", sample)
    monkeypatch.setattr(ex, "_depth_take", lambda op, rows, ledger: selected.extend(r["along_m"] for r in rows))
    ex.depth_hold(program, 0, ledger)
    expected = [arc for _, arc, _ in ex._depth_places(program, 0)]
    assert visits == pytest.approx(expected[1:])
    assert selected == pytest.approx(expected)


def test_a_trim_carries_through_a_rinse_to_the_next_colour_on_the_cartridge(drawing, monkeypatch):
    """The trim is the cartridge's (its tool's): keys pressed on one colour hold for the colour a rinse takes the same
    cartridge to, and each press's row names the cartridge and the resource on it (2026-11-02)."""
    from tatbot_session import cap

    ex, io = drawing.ex, drawing.io
    rinse = {"method": "rinse", "slot": "inkcap_large_1", "ink_id": "water", "dwell_s": 30.0, "above_ink_m": 0.0}
    white = {**_resource("white", "snow_white", dip=True), "dip": {"mm_per_dip": 30.0, "dwell_s": 1.5}}
    red = {**white, "id": "red", "ink_id": "bright_red", "slot": "inkcap_medium_2", "activation": rinse}
    monkeypatch.setattr(cap, "dip", lambda *args, **_: True)
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "white", "initial": True},
                       {"op": "dip", "id": "d1", "resource_id": "white", "slot": "inkcap_medium_1"},
                       _stroke("s2", "white"),
                       {"op": "tool_change", "id": "t3", "resource_id": "red", "activation": rinse},
                       {"op": "dip", "id": "d4", "resource_id": "red", "slot": "inkcap_medium_2"},
                       _stroke("s5", "red"), resources=[white, red])
    io.at_tick = {2: lambda: ex.on_key("down")}
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    step = MOTION["pen"]["trim"]["step_m"]
    assert ex.resource["id"] == "red" and ex.trims == {"pen": pytest.approx(-step)}
    assert ex.trim_target() == pytest.approx(-step)   # red takes the trim pressed on white
    assert io.executed[-1].info["trim"].end_m == pytest.approx(-step)   # from the dip, eased to it
    assert [(r["cartridge"], r["resource"]) for r in drawing.ledger.rows() if r["event"] == "pen_trim"] == [("pen", "white")]


def test_the_first_dip_after_a_rinse_holds_the_rinses_first_dip_dwell(drawing, monkeypatch):
    """A rinse leaves water in the cartridge: the new ink's first dip holds the activation's first_dip_dwell_s so the
    cartridge takes up its colour, and the dips after it hold the ink's own dwell again."""
    from tatbot_session import cap

    ex = drawing.ex
    rinse = {"method": "rinse", "slot": "inkcap_large_1", "ink_id": "water", "dwell_s": 30.0, "above_ink_m": 0.0,
             "first_dip_dwell_s": 3.0}
    white = {**_resource("white", "snow_white", dip=True), "dip": {"mm_per_dip": 30.0, "dwell_s": 1.5}}
    red = {**white, "id": "red", "ink_id": "bright_red", "slot": "inkcap_medium_2", "activation": rinse}
    dips = []
    monkeypatch.setattr(cap, "dip", lambda ex, resource, op_id, index, ledger, **_: dips.append(
        (op_id, resource["ink_id"], resource["dip"]["dwell_s"])) or True)
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "white", "initial": True},
                       {"op": "dip", "id": "d1", "resource_id": "white", "slot": "inkcap_medium_1"},
                       _stroke("s2", "white"),
                       {"op": "tool_change", "id": "t3", "resource_id": "red", "activation": rinse},
                       {"op": "dip", "id": "d4", "resource_id": "red", "slot": "inkcap_medium_2"},
                       _stroke("s5", "red"),
                       {"op": "dip", "id": "d6", "resource_id": "red", "slot": "inkcap_medium_2"},
                       _stroke("s7", "red"), resources=[white, red])
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert dips == [("d1", "snow_white", 1.5), ("t3", "water", 30.0), ("d4", "bright_red", 3.0),
                    ("d6", "bright_red", 1.5)]
    assert ex.resource["dip"]["dwell_s"] == 1.5   # the longer hold never sticks to the resource


def test_a_new_tool_calibration_sets_the_page_up_again_on_resume(drawing, monkeypatch):
    ex = drawing.ex
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "blue", "initial": True}, _stroke("s0", "blue"),
                       resources=[_resource("blue", "sky_blue")])
    drawing.io.script = [("failed", 4, {}, None)]
    operator = Operator(ex, rules.LAND)
    with pytest.raises(ex_mod.Landed):
        ex.draw(program, drawing.ledger, touch=False)
    assert operator.replies() == [(True, "")]
    monkeypatch.setattr(ex_mod.config, "workspace_arm", lambda repo, arm: {"tool_id": "pen", "tip": 2})
    drawing.io.safety.update(landed=0.0)
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert sum(r["event"] == "page" for r in drawing.ledger.rows()) == 2


def test_a_dipping_resource_dips_before_its_first_stroke_in_every_goal(drawing):
    ex = drawing.ex
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "red", "initial": True},
                       {"op": "dip", "id": "d0", "resource_id": "red", "slot": "inkcap_medium_1"},
                       _stroke("s0", "red"), _stroke("s1", "red"),
                       resources=[_resource("red", "red", dip=True)])
    drawing.io.script = [("ok", 10, {}, None), ("failed", 4, {}, None)]
    operator = Operator(ex, rules.LAND)
    with pytest.raises(ex_mod.Landed):
        ex.draw(program, drawing.ledger, touch=False)
    assert operator.replies() == [(True, "")] and drawing.dips == ["d0"]
    drawing.io.safety.update(landed=0.0)
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert drawing.dips == ["d0", "s1"]   # the resumed goal dips again before s1


def _dip(did, rid, reason):
    return {"op": "dip", "id": did, "resource_id": rid, "slot": "inkcap_medium_1", "reason": reason}


def _dip_rows(ledger, *ops):
    return [(r["op"], r["event"], round(r.get("arc_m", 0.0), 4), r.get("reason")) for r in ledger.rows()
            if r.get("op") in ops and r["event"] in ("sent", "aborted", "done", "skipped")]


def test_plus_mid_stroke_lifts_where_it_is_dips_and_the_stroke_goes_on_from_there(drawing):
    """+ while a stroke draws stops its goal at the arc reached; the pen lifts, the cap is dipped (under the stroke's
    id) and the stroke goes on from that arc. Every later dip is a step sooner: 27 of the cartridge's 30 mm, a
    dip_scale row; the compiled dip after the stroke still dips, since 14 mm drawn and the next 20 do not fit."""
    ex, io, events = drawing.ex, drawing.io, drawing.node.events
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "red", "initial": True},
                       _dip("d1", "red", "initial"), _stroke("s2", "red"), _dip("d3", "red", "replenish"),
                       _stroke("s4", "red"), resources=[_resource("red", "red", dip=True)])
    io.at_tick = {3: lambda: ex.on_key("dip")}
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert drawing.dips == ["d1", "s2", "d3"] and drawing.lifts == [MOTION["touch"]["lift_m"]]
    assert _dip_rows(drawing.ledger, "s2", "d3") == [
        ("s2", "sent", 0.0, None), ("s2", "aborted", 0.006, "numpad dip"), ("s2", "sent", 0.006, None),
        ("s2", "done", 0.02, None), ("d3", "sent", 0.0, None), ("d3", "done", 0.0, None)]
    assert [(r["resource"], r["scale"], r["key"], r["op"]) for r in drawing.ledger.rows()
            if r["event"] == "dip_scale"] == [("red", 0.9, "+", "s2")]
    texts = [text for _, _, text in events]
    assert "+: red dips every 27 mm (x0.9); dipping now" in texts and "the numpad's dip made" in texts


def test_dip_keys_change_nothing_without_a_draw_for_a_cartridge_that_takes_none_or_on_plus_while_a_dip_comes(
        drawing):
    ex, events = drawing.ex, drawing.node.events
    ex.on_key("dip")
    assert events[-1][2] == "+: no draw is running, so no cartridge to dip; nothing changed"
    ex.ledger, ex.resource = drawing.ledger, _resource("blue", "sky_blue")
    ex.on_key("fewer_dips")
    assert events[-1][2] == "-: blue (pen) takes no dips; nothing changed"
    ex.resource = _resource("red", "red", dip=True)
    ex.on_key("dip")
    ex.on_key("dip")
    assert ex.dip_asked and events[-1][2] == "+: a dip is asked already; nothing changed"
    ex.dip_asked, ex.dipping = False, True
    ex.on_key("dip")
    assert not ex.dip_asked and events[-1][2] == "+: a dip is running; nothing changed"
    ex.on_key("fewer_dips")   # - takes effect whatever runs: the next dips come a step later
    assert ex.dip_scales == {"red": 1.0} and events[-1][2] == "-: red dips every 30 mm (x1.0)"
    assert [(r["scale"], r["key"]) for r in drawing.ledger.rows() if r["event"] == "dip_scale"] == [
        (0.9, "+"), (1.0, "-")]


def test_compiled_dips_are_unchanged_when_a_kept_scale_returns_to_one(drawing):
    """Use the real compiler and executor over open/closed paths, timed continuations and replenishing dips."""
    from tatbot_ink.place import Stroke
    from tatbot_ink.schedule import schedule_ops

    resource = {**_resource("red", "red", dip=True), "activation": None}
    strokes = [Stroke(np.array([[0.0, y], [length, y]]), k == 2, 0.0003,
                      {"artwork_sha256": "a", "pen": "red", "path": f"p{k}"})
               for k, (length, y) in enumerate(((0.020, 0.0), (0.045, 0.010), (0.010, 0.020)))]
    ops = schedule_ops(strokes, {("a", "red"): "red"}, [resource], speed=0.0035, max_seconds=2.0,
                       motion=tatbot_motion.load_motion())
    dips = [op["id"] for op in ops if op["op"] == "dip"]
    assert len(dips) > 1 and any(op.get("continues") for op in ops)
    drawing.ledger.append("dip_scale", "xarm", resource="red", scale=1.0, key="-")
    assert drawing.ex.draw(_program(*ops, resources=[resource]), drawing.ledger, touch=False) == "complete"
    assert drawing.dips == dips
    assert not any(row["event"] in ("aborted", "skipped") for row in drawing.ledger.rows())
    assert [row["op"] for row in drawing.ledger.rows() if row["event"] == "done"] == [op["id"] for op in ops]


def test_a_longer_line_per_dip_skips_a_compiled_dip_and_a_shorter_one_stops_a_stroke_where_its_charge_ends(drawing):
    """The red cartridge's scale comes from the run's ledger (a resume keeps it). At x2.0, 60 mm a dip, the
    replenishing dip between two 20 mm strokes is skipped; at x0.5, 15 mm, a 20 mm stroke stops at the first knot
    past its charge and SLACK_M (18 mm), dips there and goes on."""
    ex, ledger = drawing.ex, drawing.ledger
    red = _resource("red", "red", dip=True)
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "red", "initial": True},
                       _dip("d1", "red", "initial"), _stroke("s2", "red"), _dip("d3", "red", "replenish"),
                       _stroke("s4", "red"), resources=[red])
    ledger.append("dip_scale", "xarm", resource="red", scale=2.0, key="-")
    assert ex.draw(program, ledger, touch=False) == "complete"
    assert drawing.dips == ["d1"] and [r["reason"] for r in ledger.rows() if r["event"] == "skipped"] == [
        "20 of the 60 mm a dip draws are drawn and the next 20 mm fit"]
    assert any(text == "dip scales kept from the run: red x2.0" for _, _, text in drawing.node.events)
    later = Ledger(ledger.path.with_name("later.jsonl"))
    later.append("dip_scale", "xarm", resource="red", scale=0.5, key="+")
    drawing.dips.clear()
    assert ex.draw(_program(*program["ops"][:3], resources=[red]), later, touch=False) == "complete"
    assert drawing.dips == ["d1", "s2"] and _dip_rows(later, "s2") == [
        ("s2", "sent", 0.0, None), ("s2", "aborted", 0.018, "charge spent"), ("s2", "sent", 0.018, None),
        ("s2", "done", 0.02, None)]


def test_a_numpad_dip_the_goal_never_made_is_dropped_and_the_resumed_goal_dips_once(drawing):
    """+ while a latched stroke waits, then land: the dip is never made, and the operator is told. The resumed goal
    dips before its first stroke, as every goal does, and makes no other dip for the old press."""
    ex, io, events = drawing.ex, drawing.io, drawing.node.events
    short = {**_stroke("s3", "red"), "points_m": [[0.0, 0.0], [0.01, 0.0]]}
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "red", "initial": True},
                       _dip("d1", "red", "initial"), _stroke("s2", "red"), short,
                       resources=[_resource("red", "red", dip=True)])
    io.script = [("latched", 4, {"latched": 1.0, "latch_reason": 1.0}, None)]

    def press_then_land():
        deadline = time.monotonic() + 5.0
        while ex.waiting is None and time.monotonic() < deadline:
            time.sleep(0.002)
        ex.on_key("dip")
        ex.decide(rules.LAND, timeout=5.0)

    thread = threading.Thread(target=press_then_land, daemon=True)
    thread.start()
    with pytest.raises(ex_mod.Landed):
        ex.draw(program, drawing.ledger, touch=False)
    thread.join(5.0)
    assert drawing.dips == ["d1"] and not ex.dip_asked
    assert any("the numpad's dip was not made before the goal ended" in text for _, _, text in events)
    io.safety.update(landed=0.0)
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert drawing.dips == ["d1", "s2"]


def test_a_tool_may_be_in_a_cap_refuses_landing_and_the_next_draw_withdraws_first(drawing, monkeypatch):
    from tatbot_session import cap, lease

    ex, io = drawing.ex, drawing.io
    lease.mark_in_cap("xarm", {"run": "run-0001", "op": "d0", "slot": "inkcap_medium_1", "resource": {}})
    ex.camera = np.eye(4)
    assert "may be in cap inkcap_medium_1" in ex._land_now()[1] and io.lands == 0
    withdrawn = []
    monkeypatch.setattr(cap, "withdraw_after_restart",
                        lambda ex, program, marker, ledger: withdrawn.append(marker["op"]) or lease.clear_in_cap("xarm"))
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "blue", "initial": True}, _stroke("s0", "blue"),
                       resources=[_resource("blue", "sky_blue")])
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert withdrawn == ["d0"] and lease.in_cap("xarm") is None


def test_a_from_op_past_a_tool_change_is_refused(drawing):
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "blue", "initial": True}, _stroke("s0", "blue"),
                       {"op": "tool_change", "id": "t1", "resource_id": "purple"}, _stroke("s1", "purple"),
                       resources=[_resource("blue", "sky_blue"), _resource("purple", "purple")])
    with pytest.raises(RuntimeError, match="tool change was skipped"):
        drawing.ex.draw(program, drawing.ledger, from_op="s1", touch=False)


def test_the_gauge_measures_a_small_drawing_on_a_wide_base(setup, monkeypatch):
    ex = setup.ex
    ex.stack = {**ex.stack, "touch": {"spread_m": 0.020}}
    program = {"ops": [{"op": "stroke", "points_m": [[-0.018, 0.029], [-0.010, 0.029]]},
                       {"op": "stroke", "points_m": [[-0.018, 0.044], [-0.010, 0.044]]}]}
    assert len(ex._touch_layout(program)) == 3                                  # touches: under the drawing
    monkeypatch.setattr(ex, "_gauge_ready", lambda: True)
    layout = ex._touch_layout(program)
    assert np.allclose(layout, [[-0.026, 0.0165], [0.006, 0.0165], [0.006, 0.051], [-0.026, 0.051], [-0.014, 0.0365]])


def test_a_resumed_page_keeps_its_place_and_measures_its_height_again(setup, monkeypatch):
    """A cartridge swap takes minutes and the arm's tip height drifts (~2 mm over an hour, 2026-10-03): a resume
    with the wrist gauge in use measures the retained page's height again; no plane keeps the retained height."""
    ex = setup.ex
    ex.camera = np.eye(4)
    ex.camera[:3, 3] = [0.30, 0.0, 0.0]
    ex.correction = ex.prior_correction = np.eye(4)
    ex.page_record = {"touches": ["old"], "gauge": ["old"], "height": {"method": "retained"}}
    said = []
    monkeypatch.setattr(ex, "event", lambda kind, text, *a: said.append(text))
    monkeypatch.setattr(ex, "_gauge_ready", lambda: True)
    monkeypatch.setattr(ex, "_touch_layout", lambda program: np.zeros((5, 2)))
    risen = [np.array([0.30 + x, y, 0.0012]) for x, y in ((-0.01, -0.01), (0.01, -0.01), (0.01, 0.01), (-0.01, 0.01),
                                                         (0.0, 0.0))]
    monkeypatch.setattr(ex, "page_touches", lambda points, ledger, known, program=None: risen)
    before = ex.used()
    assert ex._regauge({}, None)
    assert np.allclose(ex.used()[:3, :3], before[:3, :3]) and np.allclose(ex.used()[:2, 3], before[:2, 3])
    assert ex.used()[2, 3] - before[2, 3] == pytest.approx(0.0012)
    assert "+1.20 mm from the retained height" in said[-1]
    assert ex.page_record["retained_height"] == {"method": "retained"}
    ex.page_record = {"touches": ["old"], "gauge": ["old"], "height": {"method": "retained"}}
    monkeypatch.setattr(ex, "page_touches", lambda points, ledger, known, program=None: risen[:2])
    kept = ex.used()
    assert not ex._regauge({}, None)
    assert np.allclose(ex.used(), kept) and ex.page_record["touches"] == ["old"]


def test_the_gauge_holds_put_the_page_where_the_tool_lands_on_the_print(setup, monkeypatch):
    """2026-10-06: the locate's far views left a half-skin print 5 mm off in y, and the gauge holds' wrist frames
    saw where the tip stood on it. Their median shift moves the page onto the print; a hold a band off is dropped;
    without them a setup keeps the touched page and a resume the retained page's place."""
    ex = setup.ex
    said = []
    monkeypatch.setattr(ex, "event", lambda kind, text, *a: said.append(text))
    touched = np.eye(4)
    touched[:3, 3] = [0.30, 0.02, 0.003]
    prior = touched.copy()
    prior[2, 3] = 0.006   # the page the holds were made on: another height, the same place
    sent = [(-0.0175, -0.02), (0.0175, -0.02), (0.0175, 0.02), (0.0, 0.0), (-0.0175, 0.02)]
    off = [(-0.0016, -0.0035), (-0.0014, -0.0037), (-0.0015, -0.0036), (-0.0015, -0.0036), (-0.0015, 0.020)]
    from typing import Any

    rec: dict[str, Any] = {"gauge": [{"xy": list(xy), "point": (prior @ [*xy, 0.0, 1.0])[:3].tolist(),
                                      "print": {"tip_m": [xy[0] + dx, xy[1] + dy, 0.012]}}
                                     for xy, (dx, dy) in zip(sent, off, strict=True)]}
    ex.page_record = rec
    moved = ex._hold_page(touched, prior).install(ex)
    assert np.allclose(moved[:3, 3], [0.3015, 0.0236, 0.003]) and np.allclose(moved[:3, :3], np.eye(3))
    assert ex.page_record["holds"]["used"] and ex.page_record["holds"]["dropped"] == 1
    assert "-1.5 -3.6 mm off the print (4 holds" in said[-1]
    ex.page_record = {"gauge": [{"xy": [0.0, 0.0], "print": None}]}
    assert np.allclose(ex._hold_page(touched, prior).install(ex), touched)
    retained = prior @ geometry.translation([0.0015, 0.0036])
    assert np.allclose(ex._hold_page(touched, retained, keep_prior=True).install(ex)[:3, 3], [0.3015, 0.0236, 0.003])


def test_the_gauge_holds_turn_the_page_onto_a_turned_print(setup, monkeypatch):
    """A curved page's print turned 3 deg and slid 1.4 mm from the page the holds were made on: the set-up page puts
    every hold's believed point where its tip stood on the print, its height and tilt still the touched page's."""
    ex = setup.ex
    monkeypatch.setattr(ex, "event", lambda *a: None)
    monkeypatch.setattr(ex, "_curved", lambda: True)
    touched = geometry.rpy_matrix([0.32, 0.05, 0.003], [0.01, -0.02, -1.5])
    prior = geometry.rpy_matrix([0.321, 0.049, 0.006], [0.0, 0.0, -1.49])   # the locate's page: its own tilt
    sent = [(-0.0135, -0.0127), (0.0128, -0.0127), (0.0128, 0.0114), (-0.0135, 0.0114), (-0.0003, -0.0006)]
    c, s = np.cos(np.radians(3.0)), np.sin(np.radians(3.0))
    tips = [np.array([[c, -s], [s, c]]) @ (np.array(xy) - [0.004, -0.002]) + [0.0052, -0.0028] for xy in sent]
    ex.page_record = {"gauge": [{"xy": list(xy), "point": (prior @ [*xy, 0.0, 1.0])[:3].tolist(),
                                 "print": {"tip_m": [*tip, 0.010], "margin": 1.0, "turn_rad": np.radians(3.0)}}
                                for xy, tip in zip(sent, tips, strict=True)]}
    page = ex._hold_page(touched, prior).install(ex)
    assert np.isclose(np.degrees(ex.page_record["holds"]["turn_rad"]), 3.0) and ex.page_record["holds"]["used"]
    assert np.allclose(page[:3, 2], touched[:3, 2]) and np.isclose((page[:3, 3] - touched[:3, 3]) @ touched[:3, 2], 0)
    for xy, tip in zip(sent, tips, strict=True):   # in the plane, prior's believed point is the print's tip point
        believed = prior @ [*xy, 0.0, 1.0]
        assert np.allclose((np.linalg.inv(page) @ believed)[:2], tip, atol=2e-5)


def test_hold_turns_share_the_setup_frame_after_three_holds_place_the_page(setup, monkeypatch):
    ex = setup.ex
    monkeypatch.setattr(ex, "_curved", lambda: True)
    prior = geometry.rpy_matrix([0.31, 0.05, 0.1], [0.1, -0.2, 1.4])
    marks = np.radians(1.5)
    rotation = geometry.rpy_matrix([0, 0, 0], [0, 0, marks])
    corrected = prior @ rotation.T
    ex.page_record = {"gauge": []}
    for n, x in enumerate((-0.025, -0.015, -0.005, 0.005, 0.015, 0.025), 1):
        xy = (x, 0)
        point = prior @ [*xy, 0, 1]
        tip = rotation @ [*xy, 0.01, 1]
        # Early records without a per-hold prior were taken on the setup page.
        read = {"point": point[:3].tolist(), "print": {"tip_m": tip[:3].tolist(), "turn_rad": marks, "markers": 3}}
        if n > 3:
            read["prior"] = corrected.tolist()
            read["print"]["turn_rad"] = 0.0
        ex.page_record["gauge"].append(read)
        if n >= 3:
            page = ex._hold_page(prior, prior).install(ex)
            assert ex.page_record["holds"]["holds"] == n
            assert ex.page_record["holds"]["turn_rad"] == pytest.approx(marks)
            assert np.allclose(page, corrected)


def test_the_gauge_holds_read_the_tip_against_the_skin_point_under_it_not_the_point_sent(setup, monkeypatch):
    """2026-10-19, a forearm print: each hold stands 10 mm over the skin square to the page it was made on, and over
    the skin's flank the skin point under the TCP (the gauge's, along the skin's normal: the TCP's foot, which the
    track's residual takes too) lay 0.4-1.2 mm from the commanded xy; read against xy, that lever became a 1 mm
    offset the track then corrected. Tips standing on the skin points leave the page where it is."""
    ex = setup.ex
    monkeypatch.setattr(ex, "event", lambda *a: None)
    page = np.eye(4)
    page[:3, 3] = [0.32, 0.05, 0.003]
    sent = [(-0.0135, -0.0127), (0.0128, -0.0127), (0.0128, 0.0114), (-0.0135, 0.0114), (-0.0003, -0.0006)]
    lever = [(-0.0006, 0.0002), (-0.0004, 0.0002), (-0.0010, 0.0010), (-0.0004, 0.0), (0.0002, -0.0007)]
    feet = [np.add(xy, d) for xy, d in zip(sent, lever, strict=True)]
    ex.page_record = {"gauge": [{"xy": list(xy), "point": (page @ [*foot, 0.0, 1.0])[:3].tolist(),
                                 "print": {"tip_m": [*foot, 0.010], "margin": 1.0}} for xy, foot in zip(sent, feet, strict=True)]}
    assert np.allclose(ex._hold_page(page, page).install(ex), page, atol=1e-9)
    assert ex.page_record["holds"]["shift_m"] == pytest.approx([0.0, 0.0], abs=1e-9)


def test_a_curved_pages_holds_far_from_the_set_up_page_leave_it(setup, monkeypatch):
    """2026-10-17, a full skin over a holder: every set-up's holds matched the print's far band, 12-13 mm across the
    curve (and 6 mm along it) from the overhead and wrist locate's page, sure of it (margins 0.09-0.15), and moved
    the page onto it; the near band put the print within 1.5 mm of the set-up's page across the curve. On a curved
    page a shift past HOLD_SHIFT_CURVED_M (12 mm since 2026-10-20: 9 before, the reviewers' 12 against a proposed 18)
    leaves the set-up's page unless its holds agree; one within it (and any on a flat page under HOLD_SHIFT_MAX_M,
    30 mm) still moves the page."""
    ex = setup.ex
    said = []
    monkeypatch.setattr(ex, "event", lambda kind, text, *a: said.append(text))
    monkeypatch.setattr(ex, "_curved", lambda: True)
    touched = np.eye(4)
    touched[:3, 3] = [0.32, 0.05, 0.003]
    sent = [(-0.022, 0.022), (-0.037, 0.004), (-0.006, 0.004), (-0.006, 0.039), (-0.037, 0.039)]

    def holds(dx, dy):
        return {"gauge": [{"xy": list(xy), "point": (touched @ [*xy, 0.0, 1.0])[:3].tolist(),
                           "print": {"tip_m": [xy[0] + dx, xy[1] + dy, 0.010], "margin": 1.0}} for xy in sent]}
    for dx in (0.019, 0.013):                                 # 20 mm, and the holder's 14 mm band
        ex.page_record = holds(dx, -0.006)
        assert np.allclose(ex._hold_page(touched, touched).install(ex), touched)
        assert not ex.page_record["holds"]["used"] and "past 12 mm, not used" in said[-1]
    ex.page_record = holds(0.010, -0.006)                     # 11.7 mm: moved, within the limit
    assert np.allclose(ex._hold_page(touched, touched).install(ex)[:3, 3], [0.310, 0.056, 0.003])
    monkeypatch.setattr(ex, "_curved", lambda: False)
    ex.page_record = holds(0.019, -0.006)
    assert np.allclose(ex._hold_page(touched, touched).install(ex)[:3, 3], [0.301, 0.056, 0.003])


def test_a_curved_pages_holds_past_the_limit_that_agree_move_it(setup, monkeypatch):
    """2026-10-20, a forearm (its second set-up of the day's second run): four holds put the
    tool +5.2 -11.7 mm off the print, 1.0 / 0.1 mm apart, three by 3-5 markers; refused past 9 mm, the tracker moved
    strokes 12 mm on one marker and the page was set up again. Past the shipped limit (12 mm) they move it, as under
    it. Past HOLD_SHIFT_CURVED_M on a curved page (here at its old 9 mm, the agreement at its old 1.5 mm) the holds
    move it when every kept reading, and every one by two markers or more, stands within HOLD_AGREE_M of the shift,
    those by two markers or more at two places or more. Holds that scatter,
    read by one marker each, outvote readings by more markers, read one place again, or stand 2.9 mm from the rest
    within the outlier cut leave the set-up's page as before (2026-10-20 review)."""
    ex = setup.ex
    said = []
    monkeypatch.setattr(ex, "event", lambda kind, text, *a: said.append(text))
    monkeypatch.setattr(ex, "_curved", lambda: True)
    touched = np.eye(4)
    touched[:3, 3] = [0.32, 0.09, 0.098]
    sent = [(0.0, 0.0), (-0.012, -0.012), (0.012, -0.012), (0.012, 0.012), (-0.012, 0.012)]

    def read(xy, dxy, markers, page=touched):
        return {"xy": list(xy), "point": (page @ [*xy, 0.0, 1.0])[:3].tolist(),
                "print": {"tip_m": [xy[0] + dxy[0], xy[1] + dxy[1], 0.010], "margin": 1.0, "markers": markers,
                          "accepted": True}}

    def holds(dx, dy, markers=(1, 5, 4, 3, 1), scatter=0.0):
        return {"prior_correction": np.eye(4).tolist(), "gauge": [read(xy, (dx + scatter * (k - 2), dy), m)
                                                                  for k, (xy, m) in enumerate(zip(sent, markers, strict=True))]}

    ex.motion = {**MOTION, "pen": {**MOTION["pen"], "mode": "ride"}}
    ex.page_record = holds(0.0052, -0.0117)
    ex._hold_page(touched, touched).install(ex)
    assert ex.page_record["holds"]["used"] and "they agree" in said[-1]   # 12.8 mm, past 12: they agree
    ex.page_record = holds(0.0052, -0.0097)
    ex._hold_page(touched, touched).install(ex)
    assert ex.page_record["holds"]["used"] and "they agree" not in said[-1]   # 11.0 mm, within it
    for name, old in (("HOLD_SHIFT_CURVED_M", 0.009), ("HOLD_AGREE_M", 0.0015)):
        monkeypatch.setattr(ex, name, old)
    ex.page_record = holds(0.0052, -0.0117)
    page = ex._hold_page(touched, touched).install(ex)
    assert ex.page_record["holds"]["used"] and np.allclose(ex.placed["page"], page)
    assert np.allclose(page[:3, 3], [0.32 - 0.0052, 0.09 + 0.0117, 0.098]) and "they agree" in said[-1]
    lone = [read(xy, (0.0052, -0.0117), 1) for xy in sent[:3]] + [read(sent[3], (0.0, 0.0), 3),
                                                                  read(sent[4], (0.0005, 0.0), 3)]
    again = [read(sent[2], (0.0052 + d, -0.0117), 2) for d in (0.0, 0.0001, -0.0001)] + [read(sent[0], (0.0052, -0.0117), 1)]
    apart = [read(xy, (0.0052 + d, -0.0117), 3) for xy, d in zip(sent[1:4], (0.0, 0.0002, 0.0029), strict=True)]
    for record in (holds(0.0052, -0.0117, scatter=0.0014), holds(0.0052, -0.0117, markers=(1, 1, 1, 1, 2)),
                   {"gauge": lone}, {"gauge": again}, {"gauge": apart}):
        ex.page_record = record
        assert np.allclose(ex._hold_page(touched, touched).install(ex), touched)
        assert not ex.page_record["holds"]["used"] and "past 9 mm, not used" in said[-1]
    ex.page_record = holds(0.004, -0.006)   # within the limit: moved
    ex._hold_page(touched, touched).install(ex)
    assert ex.page_record["holds"]["used"]


@pytest.mark.parametrize("markers, moved", [(6, True), (1, False)])
def test_a_curved_pages_first_hold_places_it_on_the_print_by_its_own_shift(setup, monkeypatch, markers, moved):
    """With no locate views, the overhead's few mm off the print are taken out by the first stroke's hold: its own
    reading of the print (two markers or more) shifts the page, no turn from one hold, so the filter starts from the
    page and the first hover reads no "move" (run 885e's corrected 4.5 mm against page.track.stop_m 5, 2026-11-19). A
    reading of one marker leaves the page where the overhead put it."""
    ex = setup.ex
    monkeypatch.setattr(ex, "event", lambda kind, text, *a: None)
    monkeypatch.setattr(ex, "_curved", lambda: True)
    touched = geometry.translation([0.32, 0.09, 0.098])
    ex.page_record = {"gauge": [{"touch": 0, "xy": [0.0, 0.0], "point": [0.32, 0.09, 0.098],
                                 "print": {"tip_m": [0.0045, 0.0008, 0.010], "margin": 1.0, "markers": markers,
                                           "turn_rad": 0.03, "accepted": True}}]}
    page = ex._hold_page(touched, touched).install(ex)
    expect = [0.32 - 0.0045, 0.09 - 0.0008, 0.098] if moved else [0.32, 0.09, 0.098]
    assert np.allclose(page[:3, 3], expect, atol=1e-6) and np.allclose(page[:3, :3], np.eye(3))   # no turn


def test_a_hold_read_again_as_it_steps_votes_once_by_its_last_reading(setup, monkeypatch):
    """2026-10-20 review: a curved hold reads again as it steps toward the skin, its first reading 5-10 mm higher, and
    every reading voted on the page: one hold read three times by one marker, with one more, moved a forearm's page
    inside the 9 mm limit and set its turn, and the later holds' first readings (the print's tip moving 0.14-0.28 mm
    a mm of stand there) put holds that agree at their last stand past HOLD_AGREE_M. A hold votes once, by its last
    reading, as the field and the track's seed take it."""
    ex = setup.ex
    said = []
    monkeypatch.setattr(ex, "event", lambda kind, text, *a: said.append(text))
    monkeypatch.setattr(ex, "_curved", lambda: True)
    touched = geometry.translation([0.32, 0.09, 0.098])
    sent = [(0.0, 0.0), (-0.012, -0.012), (0.012, -0.012), (0.012, 0.012), (-0.012, 0.012)]

    def read(i, dxy, markers=3):
        xy = sent[i % len(sent)]
        return {"touch": i, "xy": list(xy), "point": (touched @ [*xy, 0.0, 1.0])[:3].tolist(),
                "print": {"tip_m": [xy[0] + dxy[0], xy[1] + dxy[1], 0.010], "margin": 1.0, "markers": markers,
                          "accepted": True}}

    ex.page_record = {"gauge": [read(0, (0.004, -0.003), 1)] * 3 + [read(1, (0.004, -0.003), 1)]}
    assert np.allclose(ex._hold_page(touched, touched).install(ex), touched) and "holds" not in ex.page_record
    assert ex.placed is None                                  # two holds read by one marker each: the page stands
    first = [(0.002, 0.0), (0.0, 0.002), (-0.002, 0.0), (0.0, -0.002), (0.0014, 0.0014)]   # 5 mm higher, 2 mm off
    ex.page_record = {"gauge": [read(0, (0.0052 + 0.004, -0.0117))] + [
        r for i, d in enumerate(first) for r in (read(i, (0.0052 + d[0], -0.0117 + d[1])),
                                                 read(i, (0.0052 + 0.0001 * (i - 2), -0.0117)))]}
    page = ex._hold_page(touched, touched).install(ex)
    assert ex.page_record["holds"]["used"] and ex.page_record["holds"]["off_m"] < 0.0005
    assert np.allclose(page[:3, 3], [0.32 - 0.0052, 0.09 + 0.0117, 0.098], atol=2e-4) and "(5 holds" in said[-1]
    # 2026-11-15: one hold of a still sheet's misread 6.6 mm off by four markers, the holds made after it with the
    # others again: the fit leaves it out, and the set-up stands, where three running were made again.
    ex.page_record = {"gauge": [read(i, (0.001, 0.0)) for i in (0, 1)] + [read(2, (-0.005, 0.0043), 4)]
                      + [read(i, (0.001, 0.0)) for i in (3, 4)]}
    ex._hold_page(touched, touched).install(ex)
    assert ex.page_record["holds"]["used"] and ex.page_record["holds"]["off_m"] > 0.006


LOWER = {"role": "wrist_1", "frame": "xarm/realsense2_color_optical_frame", "serial": "222",
         "cal": {"tip_cam_m": [0.0, -0.01, 0.15]}}


def test_the_further_cameras_frames_are_taken_through_the_preview_and_kept_apart(setup, monkeypatch, tmp_path):
    """_further_frames: page.locate.cameras's cameras as the session camera's preview has them open, their frames
    written behind under touches/<role>/ (the tracker's seed reads the session camera's touches/gauge-*.npz); one not
    open yet, or one whose grab fails (said), is left out and the session camera's reading goes on."""
    from tatbot_session import gauge, track

    ex = setup.ex
    ex.run_dir = tmp_path / "run"
    monkeypatch.setattr(gauge, "CALIB", tmp_path)
    gauge.calibration_path(ex.arm).write_text(json.dumps({"tip_cam_m": [0.0, 0.0, 0.15]}))   # the session camera's
    monkeypatch.setattr(track, "views", lambda ex_, roles, cal: [LOWER] if roles == ["wrist_1"] else [])
    frame = np.zeros((4, 4, 3), np.uint8)
    lower = SimpleNamespace(serial="222", raw_depth=[np.zeros((4, 4), np.uint16)], depth_metadata={"m": 1},
                            grab_both=lambda n, fresh=False: ([frame] * n, []))
    ex._cam = SimpleNamespace(preview=SimpleNamespace(cameras=[lower]), close=lambda: None)
    assert ex._further_frames("gauge-2", np.zeros(7), 3) == []          # page.locate.cameras unset: none
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "locate": {"cameras": ["wrist_1"]}}}
    ((view, cam, (colors, depths, meta)),) = ex._further_frames("gauge-2", np.zeros(7), 3)
    ex._settle()
    assert view is LOWER and cam is lower and len(colors) == 3 and meta == {"m": 1}
    assert (ex.run_dir / "touches" / "wrist_1" / "gauge-2.npz").exists()
    assert not list((ex.run_dir / "touches").glob("gauge-*.npz"))   # not where the seed reads the session camera's
    ex._cam.preview.cameras = []                                    # the preview not open yet
    assert ex._further_frames("gauge-3", np.zeros(7), 3) == []
    said = []
    monkeypatch.setattr(ex, "event", lambda kind, text, op_id="": said.append(text))
    lower.grab_both = lambda n, fresh=False: (_ for _ in ()).throw(RuntimeError("Frame didn't arrive"))
    ex._cam.preview.cameras = [lower]
    assert ex._further_frames("gauge-4", np.zeros(7), 3) == [] and "Frame didn't arrive" in said[-1]


def test_a_further_cameras_heights_join_a_holds_only_when_they_agree_with_the_session_cameras(monkeypatch):
    """WristGauge.gauge: the further cameras' frames measured on their own calibrations; their heights join the
    hold's within page.height.gauge_spread_m of the session camera's median (a mount off moves no hold), else they
    are left out and the reading says so (GaugeRead.further)."""
    from tatbot_session import gauge

    monkeypatch.setattr(gauge, "measure", lambda d, c, meta, cal, curved=False: SimpleNamespace(h=float(d) + cal["off"]))
    monkeypatch.setattr(gauge, "height", lambda f, cal: f.h)
    upper = ([None] * 3, [0.0100, 0.0102, 0.0101], {})
    # With the 0.3 mm offset, ptp returns 0.0005000000000000004 m, just over the flat hold's limit.
    for off, used, why in ((0.0002, True, None), (0.0003, False, "spread"), (0.0012, False, "median")):
        lower = ({**LOWER, "cal": {"off": off}}, "the lower camera", ([None] * 3, [0.0100, 0.0101, 0.0102], {}))
        ex = SimpleNamespace(stack={"page": {}}, _wrist_frames=lambda *a, **k: upper, _gauge_limit=lambda: 0.0005,
                             _further_frames=lambda *a, further=lower, **k: [further], wrist_on=lambda: False)
        sensor = gauge.WristGauge(ex)
        sensor.cal = {"off": 0.0}
        read = sensor.gauge(np.zeros(7), np.eye(4), np.eye(4), curved=False, count=3, name="gauge-1")
        (other,) = read.further
        assert other["used"] is used and other["camera"] == "the lower camera" and len(other["heights_m"]) == 3
        assert other["left_out"] == why and other["off_m"] == pytest.approx(off)
        if why == "median":
            assert ex_mod.ArmExecutor._left_out(other) == (f"+{off * 1e3:.2f} mm from the session camera's, past "
                                                           "page.height.gauge_spread_m 0.50 mm")
        assert len(read.heights_m) == (6 if used else 3)
        assert read.point_base[2] == pytest.approx(-np.median(read.heights_m))


def test_a_further_cameras_heights_do_not_make_an_agreeing_session_hold_disagree(monkeypatch):
    """A further camera whose median sits within gauge_spread_m of the session camera's still stays out if adding
    its frames would push the hold's curved.disagree past the limit (e.g. one shifted frame turning a clean 3-frame
    session read into a 4-frame read whose full spread fails the hold)."""
    from tatbot_session import curved, gauge

    monkeypatch.setattr(gauge, "measure", lambda d, c, meta, cal, curved=False: SimpleNamespace(h=float(d)))
    monkeypatch.setattr(gauge, "height", lambda f, cal: f.h)
    upper = ([None] * 3, [0.00998, 0.01008, 0.01010], {})   # spread 0.12 mm <= 0.50 mm
    for other_hs in ([0.01056], [0.00990, 0.01052, 0.01060]):   # medians +0.48 / +0.44 mm <= 0.50 mm
        lower = ({**LOWER, "cal": {}}, "the lower camera", ([None] * len(other_hs), other_hs, {}))
        ex = SimpleNamespace(stack={"page": {}}, _wrist_frames=lambda *a, **k: upper, _gauge_limit=lambda: 0.0005,
                             _further_frames=lambda *a, further=lower, **k: [further], wrist_on=lambda: False)
        sensor = gauge.WristGauge(ex)
        sensor.cal = {}
        read = sensor.gauge(np.zeros(7), np.eye(4), np.eye(4), curved=False, count=3, name="gauge-0")
        (other,) = read.further
        assert other["used"] is False and other["left_out"] == "spread"
        assert "but its frames would spread the hold's past page.height.gauge_spread_m 0.50 mm" in \
            ex_mod.ArmExecutor._left_out(other)
        assert read.heights_m == pytest.approx([0.00998, 0.01008, 0.01010])
        assert curved.disagree({"heights_m": read.heights_m, "spread_m": float(np.ptp(read.heights_m))}) <= 0.0005


def _paired_wrist_hold(ex, monkeypatch, mode, session_mm, further_mm):
    from tatbot_session import curved, gauge

    def shots(mm):
        return [None] * len(mm), [h / 1000 for h in mm], {}

    monkeypatch.setitem(ex.stack["page"], "surface", {"mode": mode})
    monkeypatch.setattr(curved, "load_turn", lambda arm: None)
    monkeypatch.setattr(ex.kin, "frame", lambda *a: np.eye(4), raising=False)
    monkeypatch.setattr(ex, "_hold_travel", lambda *a: None)
    monkeypatch.setattr(ex, "_wrist_frames", lambda *a, **kw: shots(session_mm))
    monkeypatch.setattr(ex, "_further_frames", lambda *a, **kw: [({**LOWER, "cal": {}}, None, shots(further_mm))])
    monkeypatch.setattr(gauge, "measure", lambda d, *a, **kw: SimpleNamespace(h=d, n=[0, 0, 1], patch=None))
    monkeypatch.setattr(gauge, "height", lambda frame, cal: frame.h)
    ex._sensing = gauge.WristGauge(ex)
    ex.sensing.cal = {}
    return ex._gauge_hold(0, [0, 0], 0.01, np.eye(4), np.eye(4))


@pytest.mark.parametrize("mode,session_mm,further_mm,used,held", [
    pytest.param("fitted", [9.98, 10.08, 10.10], [10.56], False, True, id="shifted-fourth-frame"),
    pytest.param("fitted", [], [10, 10, 10], False, False, id="further-only"),
    pytest.param("fitted", [10], [9.6, 10.4], False, False, id="one-left-is-too-few"),
    pytest.param("fitted", [10], [10.1], True, True, id="one-from-each"),
    pytest.param("fitted", [9.9, 10.1], [10.45], False, True, id="two-session-frames-suffice"),
    pytest.param("fitted", [9, 11], [9, 11], True, False, id="both-disagree"),
    pytest.param("fitted", [9, 11], [10, 10, 10], True, True, id="pooled-middle-three-agree"),
    pytest.param("fitted", [10, 10.1, 10.2], [10.1, 10.8], True, True, id="curved-trimmed-spread"),
])
def test_paired_wrist_hold(setup, monkeypatch, mode, session_mm, further_mm, used, held):
    """Run synthetic wrist frames through the gauge, the executor's hold record and its acceptance check."""
    ex = setup.ex
    read = _paired_wrist_hold(ex, monkeypatch, mode, session_mm, further_mm)
    if not session_mm:
        assert read is None
        return
    assert read["cameras"][LOWER["role"]]["used"] is used
    assert read["frames"] == len(session_mm) + (len(further_mm) if used else 0)
    assert ex._gauge_held(read) is held
    if mode == "fitted":
        assert (ex._surface_hold(read)["point"] is not None) is held


def test_a_curved_hold_the_session_camera_sees_edge_on_is_read_by_the_steady_further_camera(setup, monkeypatch):
    """2026-11-23, a hold 17 mm down a 33 mm bottle's flank: the session camera saw the tip against the skin's edge and
    its frames stood 3.7-14.1 mm apart, the camera across the pen reading 12.5-13.5 mm every time, and nine holds were
    thrown out as a moved sheet. A moved sheet spreads both cameras' frames; frames that agree on the further camera
    alone read the hold (its heights, normal and skin), and say so. On a flat page, and with both spread, as before."""
    ex = setup.ex
    read = _paired_wrist_hold(ex, monkeypatch, "fitted", [-0.3, 5.9, 13.8], [13.2, 13.3, 13.4])
    assert read["by"] == LOWER["role"] and read["cameras"][LOWER["role"]]["used"] is True
    assert read["frames"] == 3 and read["height_m"] == pytest.approx(0.0133)
    assert ex._gauge_held(read) and ex._read_moved(read, None) == ""
    assert any("read by wrist_1" in text and "14.10 mm apart" in text for _, _, text in setup.node.events)
    moved = _paired_wrist_hold(ex, monkeypatch, "fitted", [-0.3, 5.9, 13.8], [9.0, 11.1, 13.4])
    assert "by" not in moved and "gauge frames" in ex._read_moved(moved, None)


@pytest.mark.parametrize("session_mm,further_mm,expect,reason", [
    ([10, 10.1], [9, 11.1], None, "gauge frames 2.10 mm apart"),
    ([9.98, 10.08, 10.10], [10.56], 0.005085, "from where the wrist's readings before put it"),
])
def test_paired_wrist_hold_keeps_move_evidence(setup, monkeypatch, session_mm, further_mm, expect, reason):
    ex = setup.ex
    read = _paired_wrist_hold(ex, monkeypatch, "fitted", session_mm, further_mm)
    ex._watching = True
    with pytest.raises(ex_mod.SheetMoved, match=re.escape(reason)):
        ex._setup_watch(read, expect)


def test_paired_wrist_hold_keeps_nearest_frame_for_retraction(setup, monkeypatch):
    ex = setup.ex
    read = _paired_wrist_hold(ex, monkeypatch, "fitted", [14.05, 14.08, 14.10], [2, 13.59, 20])
    stands = []
    reads = iter([read, None, None])

    def hold(i, at, stand, *a, **kw):
        stands.append(stand)
        return next(reads)

    monkeypatch.setattr(ex, "_gauge_hold", hold)
    ex._gauge_try(0, [0, 0], 0.010, 0.010, np.eye(4), np.eye(4))
    assert stands == pytest.approx([0.010, 0.018, 0.014])


def test_a_hold_whose_frames_all_miss_the_pen_reads_at_its_fitted_place_once_the_setup_has_seen_it(monkeypatch):
    """A clean cartridge's clear nozzle: every frame of a hold misses it. Once a hold of this setup saw the pen in its
    place, such a hold is read at the pen's fitted place (measure fitted_pen) and says so (GaugeRead.pen_seen); a
    setup's first hold, or one after only such holds, reads nothing, so a pen missing or moved off its axis does not."""
    from tatbot_session import gauge

    monkeypatch.setattr(gauge, "measure", lambda d, c, meta, cal, curved=False, fitted_pen=False:
                        SimpleNamespace(h=float(d)) if fitted_pen else None)
    monkeypatch.setattr(gauge, "height", lambda f, cal: f.h)
    for reads, read_back in (([], False), ([{"touch": 0}], True), ([{"touch": 0, "pen_seen": False}], False)):
        ex = SimpleNamespace(stack={"page": {}}, _wrist_frames=lambda *a, **k: ([None] * 3, [0.0100, 0.0101, 0.0102], {}),
                             _gauge_limit=lambda: 0.0005, _further_frames=lambda *a, **k: [], wrist_on=lambda: False,
                             page_record={"gauge": reads})
        sensor = gauge.WristGauge(ex)
        sensor.cal = {}
        read = sensor.gauge(np.zeros(7), np.eye(4), np.eye(4), curved=False, count=3, name="gauge-1")
        assert (read is not None) is read_back
        if read is not None:
            assert read.pen_seen is False and read.heights_m == pytest.approx([0.0100, 0.0101, 0.0102])


def test_a_page_takes_one_ready_branch_whatever_the_arm_held_before(tmp_path):
    """2026-10-03: the flower's setup reached its page from a locate view and its resumes from rest, and the
    heading search's near-tied margins moved with the page's height: joint 6 sat at -0.10, +0.29 and +0.75 rad,
    whose tip heights differ by 2-4 mm. On the real arm model: a new page searches from rest, so where the arm
    started does not matter; then the page's ready pose (recorded, or carried to the next run) holds the heading
    and the branch while its height moves 4 mm either way, where the search itself would flip 45 to 60 deg."""
    pytest.importorskip("pinocchio")
    from tatbot_description import robot_description
    from tatbot_motion.clik import Kinematics

    kin = Kinematics(robot_description(arms=("xarm",)), "xarm")
    page = np.eye(4)
    page[:3, :3] = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]   # the print's x along the base's -y
    page[:3, 3] = [0.400, 0.013, 0.150]
    locate = np.array([-0.5652, 1.597, 0.7494, -0.7185, -0.8246, -0.0429, 0.002])   # the setup's branch

    def ready_pose(start, dz, carried=None):
        io = FakeIO()
        io.q = start.copy()
        ex = ex_mod.ArmExecutor(FakeNode(np.eye(4)), io, kin, MOTION, STACK, tmp_path)
        ex.camera, ex.correction = page.copy(), np.eye(4)
        assert ex.camera is not None  # set on line above
        ex.camera[2, 3] += dz
        ex.page_record = {"carried": {"ready": carried}} if carried else {}
        heading = ex.pen_heading()
        target = geometry.tool_down_pose(ex.used(), [0.0, 0.0], 0.010, heading)
        return {"q": ex_mod.ready.solve_ik_seeded(kin, target, ex._ready_seed()).tolist(), "heading": heading.tolist()}

    first = ready_pose(locate, 0.0)
    again = [ready_pose(REST.copy(), 0.0)] + [ready_pose(s, dz, first) for s in (locate, REST.copy())
                                                  for dz in (-0.004, 0.004)]
    for pose in again:
        np.testing.assert_allclose(pose["heading"], first["heading"], atol=1e-9)
        assert np.max(np.abs(np.subtract(pose["q"], first["q"])[:6])) < 0.02


def test_a_carried_ready_heading_turned_far_from_the_dips_is_searched_again(tmp_path, monkeypatch):
    """2026-10-20: strokes went at -105 deg and every dip turned the wrist to the station touch's -30 and back, ~36 s
    a dip. A new page prefers the dips' heading (ready.pen_heading's prefer); a ready pose carried from a run before
    that, turned past 45 deg from it, is not carried. This run's own recorded one, and a tool the touch does not
    speak for, keep today's."""
    pytest.importorskip("pinocchio")
    from tatbot_description import robot_description
    from tatbot_motion import station
    from tatbot_motion.clik import Kinematics

    kin = Kinematics(robot_description(arms=("xarm",)), "xarm")
    page = np.eye(4)
    page[:3, :3] = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]   # the print's x along the base's -y
    page[:3, 3] = [0.400, 0.013, 0.150]

    def heading(yaw_deg):
        c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
        return np.array([[c, s, 0.0, 0.0], [s, -c, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])

    touch = SimpleNamespace(tool_id="lutin-3rl-bugpin", rotation=heading(-30.0)[:3, :3])
    monkeypatch.setattr(station, "load_touch", lambda arm: touch)
    monkeypatch.setattr(ex_mod.config, "fitted_tool", lambda repo, arm: "lutin-3rl-bugpin")
    monkeypatch.setattr(ex_mod.ready, "PREFER_MARGIN_RAD", 0.40)   # here -30 keeps 0.56 rad, -45 0.36, -105 0.17

    def chosen(record):
        ex = ex_mod.ArmExecutor(FakeNode(np.eye(4)), FakeIO(), kin, MOTION, STACK, tmp_path)
        ex.camera, ex.correction, ex.page_record = page.copy(), np.eye(4), record
        h = ex.pen_heading()
        return round(float(np.degrees(np.arctan2(h[1, 0], h[0, 0]))))

    carried = {"ready": {"q": [0.0] * 7, "heading": heading(-105.0).tolist()}}
    assert chosen({"carried": carried}) == -30                             # searched again, the dips' first
    assert chosen({"carried": {"ready": {**carried["ready"], "heading": heading(-60.0).tolist()}}}) == -60
    assert chosen({"ready": carried["ready"]}) == -105                     # this run's: its holds were made there
    touch.tool_id = "other-machine"                                      # another machine's touch
    assert chosen({"carried": carried}) == -105


def test_a_resumed_page_goes_back_to_its_recorded_ready_pose(tmp_path, monkeypatch):
    ex, run, _, node = _ready_executor(tmp_path, monkeypatch, high_q3=1.0)
    seeds = []
    real = ex_mod.ready.solve_ik
    monkeypatch.setattr(ex_mod.ready, "solve_ik", lambda kin, target, q: seeds.append(np.asarray(q).copy())
                        or real(kin, target, q))
    ex.go_ready()
    recorded = ex.page_record["ready"]
    assert np.allclose(recorded["q"], ex.io.q) and np.allclose(recorded["heading"], np.eye(4))
    assert np.allclose(seeds[0][:6], POSTURE_TARGET[:6])  # the first ready move solves from posture.target, not rest/view
    ex.io.q = np.array([0.3, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0])   # landed for a cartridge swap: off the page, up
    seeds.clear()
    ex.go_ready()
    assert np.allclose(seeds[0][:6], recorded["q"][:6])      # the resume solves from the page's recorded pose
    ex.io.q = np.asarray(recorded["q"]) + [0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0]
    ex._record_ready(np.eye(4))
    assert any("another IK branch" in text for _, _, text in node.events)


class ConstantField:
    """A known residual, the same over the page: the newest of `samples` (t, u, r); what the tracker's filter
    (page_filter.PageFilter) gives the executor: predict, snapshot, corrected, samples, jump and sheet (`held_m`
    and `moved`: a jump one reading shows and no second has agreed with, and the sheet's move since setup)."""

    def __init__(self, samples=(), held=(0.0, -np.inf), moved=None, sigma=1.0):
        self.samples, self.held, self.moved = list(samples), held, np.eye(3) if moved is None else moved
        self.sigma = sigma   # predict's sigma at every point, m

    def jump(self, after=-np.inf):
        return self.held[0] if self.held[1] > after else 0.0

    def sheet(self):
        return self.moved

    def predict(self, points, follow=None):
        p = np.atleast_2d(np.asarray(points, float))
        r = np.asarray(self.samples[-1][2], float) if self.samples else np.zeros(2)
        return np.tile(r, (len(p), 1)), np.full(len(p), self.sigma)

    def snapshot(self, follow=None):
        return ConstantField(self.samples, self.held, self.moved, self.sigma)

    def corrected(self, op):
        pts = np.asarray(op["points_m"], float)
        corr = self.predict(pts)[0]
        return {**op, "points_m": (pts - corr).tolist()}, corr


class StubTracker:
    """Stencil tracking with a known residual field and no camera."""
    correcting = True

    def __init__(self, residual):
        self.field, self.snaps, self.lifts, self.on_lift = ConstantField([(0.0, np.zeros(2), residual)]), 0, [], None
        self.hovers, self.verdicts, self.residuals, self.off, self.restarts = [], [], [], None, 0
        self.held, self.prints = [], []

    def print_moved(self, op_id):
        """track.Tracker.print_moved over `held` (the holds' readings) and `prints` (the hover's gauge misses)."""
        from tatbot_session import track

        return [track.print_offset(self.held, fit, (0.004, -0.004)) for fit in self.prints] if self.held else []

    def restart(self):
        """The field back to its first sample, the setup's (the stub's; the tracker's filter keeps its own)."""
        self.restarts += 1
        self.field.samples = self.field.samples[:1]

    far = None

    def off_plan(self, limit_m=None, count=None):
        """`off` (`far` for ArmExecutor.OFF_SETUP's limit): (mean, [(op id, offset)]) when the last strokes ended off
        the plan, else None."""
        return self.off if limit_m is None else self.far

    def snapshot(self):
        self.snaps += 1
        return self.field.snapshot()

    def after_lift(self, op):
        self.lifts.append(op["id"])
        if self.on_lift is not None:
            self.on_lift(self)

    def while_drawing(self, op, arc_m):
        """The stroke's tick while it draws (track.Tracker.while_drawing): no frame here."""

    def hover_begins(self):
        """track.Tracker.hover_begins: a hover's first view comes next (the stub's `prints` are that hover's)."""

    def at_hover(self, name, op_id, plan_xy):
        """The hover's verdict from `verdicts` (default 'added'), its residual (if any in `residuals`) set as the
        field's; a reading taken leaves no jump held, as the filter's does."""
        self.hovers.append((name, op_id, np.asarray(plan_xy, float)))
        if self.residuals:
            self.field.samples = [(time.monotonic(), np.zeros(2), np.asarray(self.residuals.pop(0), float))]
        verdict = self.verdicts.pop(0) if self.verdicts else "added"
        if verdict in ("added", "moved"):
            self.field.held = (0.0, -np.inf)
        return verdict

    def close(self):
        pass

    def drain(self, wait=False):
        """The readings in flight (none here)."""

    drop_skin, drawn_far = ex_mod.track.Tracker.drop_skin, None

    def _retire_far(self):
        """track.Tracker._retire_far: a far reading nothing acted on goes with its page (nothing said here)."""
        self.drawn_far = None

    _take = drain  # no camera grabs in flight

    def finish(self):
        """track.Tracker.finish: every frame taken so far logged (none here)."""

    def followed(self):
        """track.Tracker.followed: the readings in the arm base before the page followed the filter's sheet dropped."""
        self.follows = getattr(self, "follows", 0) + 1

    def retracked(self, sheet_m, sheet_rad):
        """track.Tracker.retracked: the filter's sheet started again within the carry's error."""
        self.retracks = [*getattr(self, "retracks", []), (sheet_m, sheet_rad)]


def test_stencil_tracking_moves_each_stroke_by_the_field_and_a_chain_keeps_one_snapshot(setup):
    ex, io = setup.ex, setup.io
    ex.tracker = StubTracker([0.001, -0.002])
    cont = {"op": "stroke", "id": "s0001", "closed": False, "continues": True, "points_m": [[0.02, 0.0], [0.04, 0.0]]}
    io.script = [("ok", 10, {}, None), ("ok", 10, {}, None)]
    assert draw_strokes(ex, {"ops": [LINE, cont]}, setup.ledger, touch=False) == "complete"
    field = ex.tracker.field.snapshot()
    for call, op in zip(setup.calls, [LINE, cont], strict=True):
        moved, _ = field.predict(op["points_m"])
        assert np.allclose(call["points"], np.asarray(op["points_m"]) - moved)   # the ink lands back on the plan
    assert ex.tracker.snaps == 1                       # the continuation kept its chain's field
    assert ex.tracker.lifts == ["s0001"]               # measured after the lift, not mid-chain
    sent = [row for row in setup.ledger.rows() if row.get("event") == "sent"]
    assert all("correction_m" in row for row in sent)
    assert any(kind == "page" and "s0000 corrected" in text for kind, _, text in setup.node.events)


def test_a_sheet_that_moves_under_a_stroke_stops_it_and_it_goes_on_from_its_arc(setup):
    """A skin pushed ~30 mm round a bottle mid-stroke (2026-10-24): the filter took the move within 5 s and the stroke
    drew on the old place 8 s more. Once the correction at the pen moves past page.track.stop_m from the one the stroke
    draws with, the stroke stops (the machine off), lifts with no decision asked, and goes on from its arc planned with
    the newest correction."""
    import copy

    ex, io = setup.ex, setup.io
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    ex.tracker = stub = StubTracker([0.001, 0.0])
    io.at_tick[3] = lambda: stub.field.samples.append((time.monotonic(), np.zeros(2), np.array([0.009, 0.0])))
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    rows = setup.ledger.rows()
    assert [r["event"] for r in rows] == ["sent", "aborted", "sent", "done"]
    assert rows[1]["reason"].startswith("the sheet moved: the print's correction at the pen moved 8.0 mm")
    assert 0.0 < rows[1]["arc_m"] < 0.02 and rows[2]["arc_m"] == pytest.approx(rows[1]["arc_m"])
    assert any("stopping it, lifted" in text for _, _, text in setup.node.events)
    assert setup.lifts == [MOTION["touch"]["lift_m"]]
    moved = np.asarray(setup.calls[1]["points"]) - np.asarray(LINE["points_m"])
    assert np.allclose(moved, [-0.009, 0.0])                             # the rest drawn on the moved sheet
    ex.stack["page"]["track"]["stop_m"] = 0.0
    assert ex._moved_under(LINE, 0.005) is None                         # 0: never


def test_a_reading_far_off_the_print_stops_the_stroke_before_a_second_agrees_and_an_old_one_does_not(setup):
    """A fixture shoved 30 mm while a stroke drew (sim2 xarm-mount-shove, 2026-11-12): the first reading of it was held
    for a second to agree, which came when the stroke had ended, 4 s and a whole stroke later on the old place. A
    held reading that puts the print past page.track.stop_m stops the stroke at once; the same held reading, still
    unconfirmed, does not stop the goal that goes on from its arc."""
    import copy

    ex, io = setup.ex, setup.io
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    ex.tracker = stub = StubTracker([0.001, 0.0])

    def far():
        stub.field.held = (0.030, time.monotonic())
    io.at_tick[3] = far
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    rows = setup.ledger.rows()
    assert [r["event"] for r in rows] == ["sent", "aborted", "sent", "done"]
    assert rows[1]["reason"].startswith("the sheet moved: a reading puts the print 30.0 mm from where s0000 draws")
    assert setup.lifts == [MOTION["touch"]["lift_m"]]
    assert np.allclose(setup.calls[1]["points"], setup.calls[0]["points"])   # no second agreed: the correction stands


@pytest.mark.parametrize("held", [False, True])
def test_a_curved_strokes_stop_for_a_moved_sheet_sets_the_page_up_afresh_before_its_arc_goes_on(
        setup, monkeypatch, held):
    """The owner (2026-11-19): on a move the arm stops, retracts and waits, and goes back to no place from before it.
    One reading 40 mm off stopped a stroke and the arm went back down to look over its old hover (run d132). On a
    curved page a stroke stopped for a moved sheet, by one held reading or by the filter's correction, sets the page
    up afresh (which lifts off first), and the stroke goes on from its arc on the new page."""
    import copy

    ex, io = setup.ex, setup.io
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    ex.tracker = stub = StubTracker([0.001, 0.0])
    stub.field.sigma = 0.001
    done = []
    monkeypatch.setattr(ex, "_curved", lambda: True)
    monkeypatch.setattr(ex, "_over_start", lambda *a, **k: True)
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": done.append(why))

    def move():
        if held:
            stub.field.held = (0.030, time.monotonic())
        else:
            stub.field.samples.append((time.monotonic(), np.zeros(2), np.array([0.009, 0.0])))
    io.at_tick[3] = move
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    rows = setup.ledger.rows()
    assert [r["event"] for r in rows] == ["sent", "aborted", "sent", "done"]
    assert rows[2]["arc_m"] == pytest.approx(rows[1]["arc_m"])
    said = "a reading puts the print 30.0 mm" if held else "the print's correction at the pen moved 8.0 mm"
    assert len(done) == 1 and done[0].startswith(said) and f"at arc {rows[1]['arc_m'] * 1e3:.1f} mm" in done[0]
    assert setup.lifts == []   # the set-up lifts off, not the stroke


class WatchingTracker(StubTracker):
    """A correcting tracker stub with moving-frame skin/tilt/gap fields populated."""

    def __init__(self):
        super().__init__([0.0, 0.0])
        self.drawn_far = None
        self.drawing, self.drawing_tilt, self.drawing_gap = {}, {}, {}


def test_a_drawing_stroke_stops_for_the_skin_and_the_overhead(setup):
    """A moving frame's skin past its stops or tilted past SKIN_TILT_RAD (also from a stroke that just finished),
    and the overhead reading the sheet off the pen, stop a drawing stroke."""
    ex = setup.ex
    _hovering(ex)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.tracker = WatchingTracker()
    ex._chain_snap = ex.tracker.snapshot()
    traj = SimpleNamespace(t=[1.0], arc_m=[0.0])
    ex._read_under(LINE, traj, 0, {"moved": -np.inf})
    assert ex._stop_why is None
    ex.tracker.drawing_gap = {(LINE["id"], 0.): [-0.0059]}
    ex._read_under(LINE, traj, 0, {"moved": 0.9})
    assert "5.9 mm under the field" in (ex._stop_why or "")
    ex._stop_why = None
    ex.tracker.drawing_tilt = {LINE["id"]: (ex.clock.now(), np.radians(25.0))}
    ex._read_under(LINE, traj, 0, {"moved": 0.9})
    assert "tilted 25.0 deg" in (ex._stop_why or "")
    ex._stop_why, ex.tracker.drawing_tilt = None, {"s0009": (ex.clock.now(), np.radians(25.0))}
    assert "skin under s0009 reads tilted 25.0 deg" in (ex._take_skin_stop(LINE["id"]) or "")
    ex.marks, ex._printed = _tile_seen()
    ex.camera = ex.overhead = np.eye(4)
    ex.overhead_at, ex.inked_at, ex._hover_at, ex.clock = 0.0, 2.0, 3.0, Ticking(16.0)
    setup.node.marks = [(float(t), _tile_seen(dx=0.03)[0]) for t in (13, 14, 15)]
    ex._read_under(LINE, traj, 0, {"moved": -np.inf})
    assert f"while {LINE['id']} draws" in (ex._stop_why or "")
    ex.stack["page"]["track"]["stop_m"] = 0.0
    assert ex._moved_under(LINE, 0.0) is None   # 0: never


@pytest.fixture
def watched(setup, monkeypatch, tmp_path):
    """(the executor, its tracker): a curved page under the stencil watch, the real track.Tracker with no camera, its
    readings handed in as finished fits (_queue), the arm hovering, page.track.stop_m 5 mm."""
    ex = setup.ex
    _hovering(ex)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record, ex.run_dir, ex.clock = {}, tmp_path, Ticking(10.0)
    monkeypatch.setattr(ex, "_curved", lambda: True)
    trackers = []

    def tracker(**cfg):
        made = ex_mod.track.Tracker(ex, None, None, {"tip_cam_m": [0.0, 0.0, 0.15]},
                                    {"mode": "correct", "stroke_s": 0.5, "stop_m": 0.005, **cfg})
        made._grabbed = ex.clock.now()   # no frame of its own is due
        trackers.append(made)
        return made
    ex.tracker = tracker()
    ex._chain_snap = ex.tracker.snapshot()
    assert ex.tracker.correcting
    yield ex, tracker
    for made in trackers:
        if made._grabber is not None:
            made._grabber.shutdown(wait=True)


READ_AT = SimpleNamespace(t=[1.0], arc_m=[0.0])   # a stroke goal's tick, one knot in (ArmExecutor._read_under)


def _fit_read(mm, moving=True):
    """A worker's accepted fit of a frame: the tip `mm` along x from the TCP (where the holds read the print)."""
    return {"fit": "markers", "tip_m": [mm / 1000, 0.0, 0.01], "inliers": 9, "rms_m": 0.0005, "accepted": True,
            **({"moving": True} if moving else {})}


def _queue(tracker, op, t, row):
    """A reading of `op` taken at `t`, read by its worker and waiting to be logged (track.Tracker.drain)."""
    future, name = Future(), f"{op['id']}-draw-{t}" if row.get("moving") else op["id"]
    future.set_result(row)
    tracker.pending.append((name, op["id"], np.zeros(2), np.zeros(2), t, np.eye(3), 0, future))


FOUND = {"fit": None, "surface": False, "error": "gauge read no surface", "print_fit": [0.0, 0.0, 0.0],
         "print_at": [0.0, 0.0]}   # a frame at rest whose gauge read no surface: the print in place by its own depth


def _held_print(tracker):
    """The goal's gauge hold read into `tracker`, the print in place by its frame's own depth (print_held)."""
    tracker._log("gauge-0", "", None, np.zeros(2), 7.0, {**_fit_read(0, moving=False), "print_fit": [0.0, 0.0, 0.0]})


def _views(tracker, monkeypatch, rows, t=10.0):
    """`tracker`'s hover views from here on read by `rows`, a frame's name to its fit (others blind) or the fits in
    the order taken: the real at_hover, each camera's frame (the session camera's, then tracker.views') handed in
    as a finished fit, as Tracker._grab takes them. Returns the frames' names as they are taken."""
    names = []

    def grab(name, op_id, end):
        for camera, frame in enumerate([name, *(f"{name}-{view['role']}" for view in tracker.views)]):
            names.append(frame)
            future = Future()
            future.set_result(dict(rows.pop(0) if isinstance(rows, list) else rows.get(frame, {})))
            tracker.pending.append((frame, op_id, end, np.zeros(2), t + len(names), np.eye(3), camera, future))
    monkeypatch.setattr(tracker, "_grab", grab)
    return names


@pytest.mark.parametrize("stale", ["while it drew", "an earlier hover", "its lift", "its lift, read during the travel"])
def test_a_blind_hover_is_not_vouched_for_by_what_was_read_before_it_under_its_strokes_id(watched, setup, monkeypatch,
                                                                                         stale):
    """A stroke that stopped, paused or dipped hovers again under its own id. A frame from before, its gauge reading
    no surface, had found the print in place by its markers' depth (taken while the stroke drew, at its earlier
    hover, or at its lift), and the hover after it, blind in both views, was told the print stays at the hover: no
    sheet was looked for. Only this hover's own views say so (_print_stays): the frames at_hover takes, whenever
    the workers finish the others. A lift's fit goes by its stroke's id, and one read during the travel to the
    hover was logged after the hover's prints were cleared, as the hover's first view was asked for."""
    ex, make = watched
    t = ex.tracker = make()
    assert t.correcting
    at, lift = np.zeros(2), Future()
    _held_print(t)
    monkeypatch.setattr(ex, "move", lambda *a, **k: None if lift.done() else lift.set_result(dict(FOUND)))
    if stale == "while it drew":
        _queue(t, LINE, 8.0, {**FOUND, "moving": True})
        t.drain()
    elif stale == "an earlier hover":
        _views(t, monkeypatch, {f"{LINE['id']}-hover": FOUND}, t=7.0)
        ex._held_for = LINE["id"]
        assert ex._measure_over(LINE, f"{LINE['id']}-hover", at, None, 0.0, setup.ledger) is None
        assert ex._print_stays(LINE)   # that hover's own
    elif stale == "its lift":
        _queue(t, LINE, 8.0, dict(FOUND))
        t.drain()
    else:   # with its worker until the arm travels to the hover
        t.pending.append((LINE["id"], LINE["id"], at, at, 8.0, np.eye(3), 0, lift))
    names = _views(t, monkeypatch, {})   # blind
    ex.marks = {}   # the overhead reads no print
    said = len(setup.node.events)
    assert ex._measure_over(LINE, f"{LINE['id']}-hover", at, None, 0.0, setup.ledger) is None
    assert ex._unread_hover({"ops": [LINE]}, LINE, at, 0.0, setup.ledger) == (None, True)
    assert names == [f"{LINE['id']}-hover", f"{LINE['id']}-hover2"] and lift.done() and t.pending == []
    assert ex._unread == 1 and not ex._print_stays(LINE) and t.print_moved(LINE["id"]) == []
    texts = [text for _, _, text in setup.node.events[said:]]
    assert any("no print under the hover (1 in a row)" in text for text in texts)
    assert not any("at the hover" in text for text in texts)


@pytest.mark.parametrize("correct", [False, True], ids=["the watch", "correcting"])
@pytest.mark.parametrize("view", ["hover", "hover2", "hover-wrist_2"])
def test_a_blind_hover_is_vouched_for_by_any_of_its_own_views(watched, setup, monkeypatch, view, correct):
    """What a hover's own views find by their frames' depth is its print: the view over the start, the second view,
    or a further camera's frame of either, each logged by the at_hover that took it."""
    ex, make = watched
    ex.stack["page"]["surface"] = {"track_correct": correct}
    t = ex.tracker = make()
    _held_print(t)
    t.views = [{"role": "wrist_2"}] if view.endswith("wrist_2") else []   # a further camera, read beside the session's
    names = _views(t, monkeypatch, {f"{LINE['id']}-{view}": FOUND})
    monkeypatch.setattr(ex, "move", lambda *a, **k: None)
    ex.marks, ex._unread = {}, 2
    assert ex._measure_over(LINE, f"{LINE['id']}-hover", np.zeros(2), None, 0.0, setup.ledger) is None
    assert ex._unread_hover({"ops": [LINE]}, LINE, np.zeros(2), 0.0, setup.ledger) == (None, True)
    assert f"{LINE['id']}-hover2" in names and ex._unread == 0 and t.print_moved(LINE["id"]) == [0.0]


def test_a_hovers_look_from_the_second_view_first_is_one_of_its_own_views(watched, setup, monkeypatch):
    """With a held reading to confirm (the filter's, page.surface.track_correct) a hover looks from the second view
    before the one over the stroke's start (_look_again). That look is the hover's first view, fresh and at rest;
    the hover's prints were cleared after it, as the view over the start was asked for, so the print it found by
    its frame's depth vouched for nothing and a hover blind in its two later views counted as one that read no
    print (_unread), on a blind overhead one of the three that set the page up again."""
    ex, make = watched
    ex.stack["page"]["surface"] = {"track_correct": True}
    t = ex.tracker = make()
    _held_print(t)
    t.field.loose = (8.0, np.array([0.003, 0.0]))   # a reading held, far from the field
    assert t.correcting and t.field.jump() == 0.003
    hover, hover2 = f"{LINE['id']}-hover", f"{LINE['id']}-hover2"
    names = _views(t, monkeypatch, [FOUND, {}, {}])   # the look from the second view finds it, the two after blind
    monkeypatch.setattr(ex, "move", lambda *a, **k: None)
    ex.marks, ex._unread = {}, 2
    ex._hover_stop({"ops": [LINE]}, LINE, 0.0, setup.ledger)
    assert names == [hover2, hover, hover2]
    assert ex._unread == 0 and t.print_moved(LINE["id"]) == [0.0]
    assert any("the gauge read no surface at the hover, but the print reads 0.0 mm" in text
               for _, _, text in setup.node.events)


class Late(Future):
    """A fit still with its worker until it is waited for (result): never done before."""

    def __init__(self, row):
        super().__init__()
        self.row = row

    def result(self, timeout=None):
        if not self.done():
            self.set_result(self.row)
        return super().result(timeout)


def _failed_fit(tracker, op, t, why="fit worker failed"):
    """A frame of `op` taken at `t` whose worker failed (`why`), waiting to be logged."""
    future = Future()
    future.set_exception(RuntimeError(why))
    tracker.pending.append((f"{op['id']}-draw-{t}", op["id"], np.zeros(2), np.zeros(2), t, np.eye(3), 0, future))


def test_a_fit_that_fails_at_a_lift_with_no_stop_behind_it_ends_tracking_as_before(watched, setup, monkeypatch):
    """A failed fit with nothing far behind it ends tracking, as it did: the readings after it logged first."""
    ex, _ = watched
    t = ex.tracker
    t.cam, t.pool = SimpleNamespace(close=lambda: None), SimpleNamespace(shutdown=lambda wait: None)
    _failed_fit(t, LINE, 8.0)
    _queue(t, LINE, 9.0, _fit_read(1))
    monkeypatch.setattr(ex, "_reacquire", lambda *a, **k: pytest.fail("no reading was far"))
    monkeypatch.setattr(ex, "_rides_measured", lambda: False)
    ex._track_lift({"ops": [LINE, LINE2]}, LINE, setup.ledger)
    assert ex.tracker is None and t.pending == [] and len(t.drawing[LINE["id"]]) == 1   # the one after it: logged
    assert any(text == "track: fit worker failed; not tracking" for _, _, text in setup.node.events)


def _afresh(program, ledger, why, op_id=""):
    """_reacquire in a test that ends where the page is set up afresh: nothing after it is of the page it left."""
    raise RuntimeError(f"set up afresh: {why}")


def _with_worker(tracker, op, t):
    """A frame of `op` taken at `t` whose fit is still with its worker; the future, to finish it by."""
    future = Future()
    tracker.pending.append((f"{op['id']}-draw-{t}", op["id"], np.zeros(2), np.zeros(2), t, np.eye(3), 0, future))
    return future


def _logged(ex):
    if ex.tracker is not None and hasattr(ex.tracker, "flush_track_log"):
        ex.tracker.flush_track_log()
    return [json.loads(line)["op"] for line in (ex.run_dir / "track.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("beside", ["a fit that failed", "nothing"])
def test_a_hard_tilt_read_on_a_strokes_earlier_try_sets_the_page_up_before_it_is_tried_again(watched, setup,
                                                                                            monkeypatch, beside):
    """A stroke stopped and tried again approaches under its own id, and its earlier try's frames are still read.
    One read the skin tilted 25 deg off the field, past the 20 deg stop: the approach kept it for the stroke's own
    ticks, as it keeps a stroke's tilt while that stroke draws, and travelled to the stroke's look over a skin that
    had turned. With a failed fit beside it tracking was ended for the failure and started again on the same page
    (the filter's, page.surface.track_correct: an inking page's hovers read its depth), a new tracker that had read
    no tilt. No try of the stroke draws while it approaches: the tilt is of the page in use, and sets it up afresh
    before the tracker is replaced or the arm asked for anything."""
    ex, make = watched
    ex.stack["page"]["surface"] = {"track_correct": True}
    ex.stack["page"]["track"].update(mode="correct", look_m=0.015)
    ex._sensing = ex_mod.gauge.WristGauge(ex)
    ex.prepare_pen({})
    t = ex.tracker = make()
    assert t.correcting and ex._rides_measured()
    t.cam, t.pool = SimpleNamespace(close=lambda: None), SimpleNamespace(shutdown=lambda wait: None)
    ex.page_record["touches"], ex.marks = [{"xy": [0.0, 0.0]}], {}
    _held_print(t)
    monkeypatch.setattr(ex, "surface", _level_surface)
    _queue(t, LINE, 8.5, {**_fit_read(0), "skin_tilt_rad": np.radians(25.0), "skin_gap_m": 0.0})
    if beside == "a fit that failed":
        _failed_fit(t, LINE, 9.0)
    monkeypatch.setattr(type(t), "start", lambda *a, **k: pytest.fail("the tracker that read the tilt was replaced"))
    monkeypatch.setattr(ex, "_reacquire", _afresh)
    monkeypatch.setattr(ex, "move", lambda *a, **k: pytest.fail("the arm was sent over a skin read tilted"))
    with pytest.raises(RuntimeError, match=f"set up afresh: the skin under {LINE['id']} reads tilted 25.0 deg"):
        ex._over_start({"ops": [LINE]}, LINE, 0, 0.001, setup.ledger, judge=False)
    assert ex.tracker is t and LINE["id"] not in t.drawing_tilt   # the page's own tracker, the stop taken once
    assert any(text == "track: fit worker failed" for _, _, text in setup.node.events) == (beside != "nothing")


def test_a_strokes_own_tilt_is_its_ticks_to_judge_while_it_draws_and_the_pages_before_it_goes_down(watched):
    """While a stroke draws its tilt is asked about at its own ticks (_moved_turn); before it goes down again a hard
    one is a skin stop, and one within the stop stays, the stroke's level vote when it draws."""
    ex, _ = watched
    hard, level = (9.0, np.radians(25.0)), (9.0, np.radians(1.0))
    ex.tracker.drawing_tilt = {LINE["id"]: hard}
    assert ex._take_skin_stop(LINE["id"]) is None and ex.tracker.drawing_tilt == {LINE["id"]: hard}
    assert "tilted 25.0 deg" in ex._take_skin_stop(ahead=LINE["id"]) and ex.tracker.drawing_tilt == {}
    ex.tracker.drawing_tilt = {LINE["id"]: level}
    assert ex._take_skin_stop(ahead=LINE["id"]) is None and ex.tracker.drawing_tilt == {LINE["id"]: level}


@pytest.mark.parametrize("stop", ["a hard tilt"])
def test_a_skin_stop_the_off_plan_check_logs_sets_the_page_up_before_the_page_follows_the_markers(watched, setup,
                                                                                                 monkeypatch, stop):
    """The off-plan check waits for every fit (Tracker.off_plan) and, with two stroke ends off the plan one way, has
    the page follow the overhead's markers, which retires what the page read (Tracker.drop_skin). A fit that finished
    while the page was checked, 31 mm from the holds (the stencil watch) or its stroke's earlier try tilted 25 deg
    (the filter's page), was logged by that wait and dropped by a 0.5 mm follow, and the arm travelled to the
    stroke's hover, or its look, with no set-up. The stop sets the page up first; the approach goes on from there
    on the fresh page's tracker."""
    ex, make = watched
    if stop == "a hard tilt":
        ex.stack["page"]["surface"] = {"track_correct": True}
        ex.stack["page"]["track"].update(mode="correct", look_m=0.015)
        ex._sensing = ex_mod.gauge.WristGauge(ex)
        ex.prepare_pen({})
        ex.tracker = make()
        assert ex.tracker.correcting and ex._rides_measured()
        ex.tracker.cam = SimpleNamespace(close=lambda: None)
        monkeypatch.setattr(ex, "surface", _level_surface)
    old = ex.tracker
    _held_print(old)
    ex.page_record["touches"] = [{"xy": [0.0, 0.0]}]
    ex.marks, ex._printed = _tile_seen()
    ex.overhead_at = 0.0
    setup.node.marks = [(float(i), _tile_seen(dx=0.0005)[0]) for i in (7, 8, 9)]   # the sheet 0.5 mm along
    assert ex.sheet_slide()[0, 3] == pytest.approx(0.0005, abs=3e-6)
    monkeypatch.setattr(ex, "workspace", lambda: {})
    for i, drawn in enumerate((LINE, LINE2)):   # two lifted ends, each 3 mm off the plan the same way
        end = np.array(drawn["points_m"][-1])
        old._log(drawn["id"], drawn["id"], end, end + [0.003, 0.0], 7.0 + i,
                 {**_fit_read(0, moving=False), "tip_m": [*(end + [0.003, 0.0]), 0.01]})
    assert old.off_plan()[0] == pytest.approx([0.003, 0.0])
    op = {**LINE, "id": "s0002"}
    late = _with_worker(old, op, 9.0)
    read = _fit_read(31) if stop == "a far reading" else {**_fit_read(0), "skin_tilt_rad": np.radians(25.0)}
    refresh, steps = ex.refresh_page, []

    def fit_finishes(*args):
        late.set_result(read)
        return refresh(*args)

    def afresh(program, ledger, why, op_id=""):
        assert steps == [] and ex.tracker is old   # nothing of the page was retired first
        steps.append(why)
        ex.tracker = make()
        ex.tracker.cam = old.cam
        _held_print(ex.tracker)

    def travel(plan, phase, name, ledger):
        steps.append(name)
        raise RuntimeError("the test ends at the first travel")
    monkeypatch.setattr(ex, "refresh_page", fit_finishes)
    monkeypatch.setattr(old, "drop_skin", lambda: steps.append("the old page's readings retired"))
    monkeypatch.setattr(ex, "_reacquire", afresh)
    monkeypatch.setattr(ex, "move", travel)
    with pytest.raises(RuntimeError, match="the test ends at the first travel"):
        ex._over_start({"ops": [LINE, LINE2, op]}, op, 2, 0.001, setup.ledger, judge=False)
    why, first = steps
    if stop == "a far reading":
        assert why.startswith("a reading while s0002 drew puts the print 31.0 mm") and first == "s0002 hover"
    else:
        assert why.startswith("the skin under s0002 reads tilted 25.0 deg") and first == "s0002 look"
    assert ex.tracker is not old and old.drawn_far is None and not old.drawing_tilt   # taken once, on its own page


@pytest.mark.parametrize("asked", ["the off-plan check", "the sheet's watch"])
@pytest.mark.parametrize("arrives", ["refresh_page", "_follow_marks"], ids=["as the page is checked", "as it follows"])
@pytest.mark.parametrize("reads, stop", [("the filter", "tilted 25.0 deg"), ("the filter", None)],
                         ids=["a hard tilt", "the filter's in place"])
def test_a_skin_stop_the_marker_follows_own_wait_logs_sets_the_page_up_and_the_page_does_not_follow(
        watched, setup, monkeypatch, asked, arrives, reads, stop):
    """A stroke stopped short of its lifted end's reading can leave a frame still with the camera as its next
    approach begins. Nothing asked before the page follows the markers takes it (the off-plan check waits for the
    fits, not the grabs): the follow's own wait (Tracker.drop_skin) logged it, the skin tilted 25 deg (the filter's
    page) or the print 31 mm from the holds (the stencil watch), retired it on the next line, and the arm travelled
    to its look over the page moved 0.5 mm. Either follow by the markers, the off-plan check's or the sheet's
    watch's, finishes the page's frames first and sets the page up afresh for a stop among them, the page where it
    was; with none the page follows as before."""
    ex, make = watched
    ex.stack["page"]["surface"] = {"track_correct": reads == "the filter"}
    ex.stack["page"]["track"].update(mode="correct", look_m=0.015)
    ex._sensing = ex_mod.gauge.WristGauge(ex)
    ex.prepare_pen({})
    ex.tracker = t = make()
    assert t.correcting == (reads == "the filter") and ex._corrects()
    t.cam = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(ex, "surface", _level_surface)
    monkeypatch.setattr(ex, "workspace", lambda: {})
    monkeypatch.setattr(t, "_camera", lambda q: np.eye(4))
    _held_print(t)
    ex.page_record["touches"] = [{"xy": [0.0, 0.0]}]
    off_plan = asked == "the off-plan check"
    slide, arc = (0.0005, 0.001) if off_plan else (0.0015, 0.0)   # the watch follows past its 1 mm, pen lifted
    ex.marks, ex._printed = _tile_seen()
    ex.overhead_at = 0.0
    setup.node.marks = [(float(i), _tile_seen(dx=slide)[0]) for i in (7, 8, 9)]
    for i, drawn in enumerate((LINE, LINE2) if off_plan else ()):   # two lifted ends 3 mm off the plan the same way
        end = np.array(drawn["points_m"][-1])
        t._log(drawn["id"], drawn["id"], end, end + [0.003, 0.0], 7.0 + i,
               {**_fit_read(0, moving=False), "tip_m": [*(end + [0.003, 0.0]), 0.01]})
    op = {**LINE, "id": "s0002"}
    grab, fit = Future(), Future()   # the frame of its earlier try, still with the camera, and what its worker reads
    t._grabs.append((f"{op['id']}-draw-0", (op["id"], None), np.zeros(2), grab))
    fit.set_result({**_fit_read(31 if stop == "31.0 mm" else 0),
                    **({"skin_tilt_rad": np.radians(25.0)} if stop == "tilted 25.0 deg" else {})})
    t.pool = SimpleNamespace(submit=lambda fn, job: fit)
    asking = getattr(ex, arrives)

    def the_frame_arrives(*args):
        assert not t.pending and not grab.done()
        grab.set_result((np.zeros((1, 1, 3), np.uint8), None, {}, ex.io.q.copy(), (10.0, 10.0), None, []))
        return asking(*args)

    def afresh(program, ledger, why, op_id=""):
        assert ex.tracker is t and ex.used()[0, 3] == pytest.approx(0.0)   # the page it was read on, where it was
        raise RuntimeError(f"set up afresh: {why}")

    def travel(plan, phase, name, ledger):
        raise RuntimeError(f"travel: {name}")
    monkeypatch.setattr(ex, arrives, the_frame_arrives)
    monkeypatch.setattr(ex, "_reacquire", afresh)
    monkeypatch.setattr(ex, "move", travel)
    with pytest.raises(RuntimeError) as ended:
        ex._over_start({"ops": [LINE, LINE2, op]}, op, 2, arc, setup.ledger, judge=False)
    follows = [text for _, _, text in setup.node.events if "the page follows it" in text]
    assert _logged(ex)[-1] == "s0002-draw-0" and not t.pending and not t._grabs   # logged on the page it was taken on
    if stop:
        assert str(ended.value).startswith("set up afresh: ") and stop in str(ended.value) and not follows
    else:
        assert str(ended.value) == "travel: s0002 look" and len(follows) == 1
        assert ex.used()[0, 3] == pytest.approx(slide, rel=0.01) and ("off the plan" in follows[0]) == off_plan


@pytest.mark.parametrize("slide_mm, frame", [(6.0, "the camera fails"), (6.0, "its fit fails"), (1.5, "tilted 25.0 deg")],
                         ids=["rolled, the camera fails", "rolled, its fit fails", "within the roll, a hard tilt"])
def test_an_inking_pages_roll_retracts_before_the_marker_follow_waits_for_its_frames(
        watched, setup, monkeypatch, slide_mm, frame):
    """An inking pen's curved page whose markers slid 6 mm would stand the skin 4.6 mm over the followed strokes, past
    roll_m (3 mm): it is set up afresh, never followed, so the arm retracts at once, the frame still with the camera
    dropped unread. The wait a follow makes for the
    page's frames came first, and a frame still with the camera held the retract for it; one whose fit then failed
    raised out of the approach with no retract asked for. A page that may follow (1.5 mm, within the roll) still
    waits for that frame, and its skin tilted 25 deg sets the page up afresh, the page where it was."""
    from tatbot_motion.surface import fit_height

    ex, make = watched
    ex.stack["page"]["surface"] = {"track_correct": True}
    ex._sensing = ex_mod.gauge.WristGauge(ex)
    ex.prepare_pen({})
    ex.tracker = t = make()
    assert t.correcting and ex.motion["pen"]["mode"] != "hover"
    monkeypatch.setattr(ex, "workspace", lambda: {})
    monkeypatch.setattr(t, "_camera", lambda q: np.eye(4))
    op = {**LINE, "points_m": [[-0.025, 0.0], [0.012, 0.0]]}
    program = {"ops": [op]}
    grid = np.stack(np.meshgrid(np.linspace(-0.035, 0.035, 31), np.linspace(-0.04, 0.04, 41)), -1).reshape(-1, 2)
    ex.surface_field, ex._surface_chart = fit_height(np.c_[grid, -20.0 * grid[:, 0] ** 2]), None
    ex.page_record["touches"] = [{"xy": [0.0, 0.0]}]
    ex.marks, ex._printed = _tile_seen()
    ex.overhead_at = 0.0
    setup.node.marks = [(at, _tile_seen(dx=slide_mm / 1000)[0]) for at in (7.0, 8.0, 9.0)]
    rolled = ex._rolled(program, ex.sheet_slide(), op["id"])
    assert ("would stand the skin 4.6 mm" in (rolled or "")) == (slide_mm == 6.0) and (rolled is None) == (slide_mm == 1.5)
    order = []

    class WithTheCamera(Future):   # a frame of the stroke's earlier try: waited for, it ends as the case has it
        def result(self, timeout=None):
            order.append("wait")
            if frame == "the camera fails":
                self.set_exception(RuntimeError("camera failed"))
            else:
                self.set_result((np.zeros((1, 1, 3), np.uint8), None, {}, ex.io.q.copy(), (10.0, 10.0), None, []))
            return super().result(timeout)

    def retract(ledger):
        order.append("retract")
        raise RuntimeError("at the retract")
    grab, fit = WithTheCamera(), Future()
    t._grabs.append((f"{op['id']}-draw-0", (op["id"], None), np.zeros(2), grab))
    if frame == "tilted 25.0 deg":
        fit.set_result({**_fit_read(0), "skin_tilt_rad": np.radians(25.0)})
    else:
        fit.set_exception(RuntimeError("retiring fit failed"))
    t.pool = SimpleNamespace(submit=lambda fn, job: fit)
    monkeypatch.setattr(ex, "_retract", retract)
    ex.io.q[2] = 0.010
    with pytest.raises(RuntimeError, match="at the retract"):
        ex._follow_marks(program, setup.ledger, op["id"])
    why = [text for _, _, text in setup.node.events if "the arm retracts and waits" in text]
    assert len(why) == 1 and np.allclose(ex.slid, np.eye(4))
    assert not any("the page follows it" in text for _, _, text in setup.node.events)
    if slide_mm == 6.0:
        # never waited for: dropped unread as the arm retracts (Tracker.drop_unread), never logged after its wait
        assert order == ["retract"] and rolled in why[0] and grab.cancelled() and t._grabs == []
        assert any("1 frame(s) taken before the stop dropped unread" in text for _, _, text in setup.node.events)
    else:
        assert order == ["wait", "retract"] and f"the skin under {op['id']} reads {frame}" in why[0]


@pytest.mark.parametrize("by", ["the overhead's poses", "the filter's sheet"])
def test_a_skin_stop_logged_as_the_page_is_about_to_follow_by_its_poses_or_the_filter_sets_the_page_up_too(
        setup, monkeypatch, by):
    """The page's other follows, by the overhead's poses (_follow_overhead) and by the filter's sheet at a hover
    (_follow_filter), retire what the page read as the markers' does (_follow_sheet): each finishes the page's
    frames first, and a far reading its wait logs sets the page up afresh, the page where it was."""
    import copy

    ex = setup.ex
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"], ex.stack["page"]["track"] = "real", {"mode": "correct", "stop_m": 0.005}
    ex.stack["page"]["surface"] = {"follow_m": 0.0015}
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {}
    monkeypatch.setattr(ex, "workspace", lambda: {})
    ex.tracker = stub = StubTracker([0.0, 0.0])
    monkeypatch.setattr(stub, "finish", lambda: setattr(stub, "drawn_far", (9.0, 0.031, LINE["id"])))   # its wait logs it
    whys = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": whys.append(why))
    if by == "the overhead's poses":
        ex.marks, ex._printed = _tile_seen()
        ex.overhead_at = 0.0
        setup.node.marks = [(time.monotonic() + 2.0, _tile_seen(dx=0.0025)[0])] * 5
        assert ex._follow_overhead({}, LINE, setup.ledger) == "set up"
    else:
        ex.stack["page"]["track"]["fold_m"] = 0.0025
        stub.field.moved = np.array([[1.0, 0.0, 0.004], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        assert not ex._follow_filter({"ops": [LINE]}, setup.ledger, "s0001")
        assert not ex._follow_filter({"ops": [LINE]}, setup.ledger, "s0002")
        assert ex._follow_filter({"ops": [LINE]}, setup.ledger, LINE["id"])   # the hover measures again
    assert len(whys) == 1 and whys[0].startswith(f"a reading while {LINE['id']} drew puts the print 31.0 mm")
    assert np.allclose(ex.used(), np.eye(4)) and np.allclose(ex.slid, np.eye(4)) and not hasattr(stub, "follows")
    assert not any("the page follows it" in text for _, _, text in setup.node.events)


@pytest.mark.parametrize("behind", [None, "tilted 25.0 deg", "4.0 mm over the field", "6.0 mm under the field"])
def test_a_fit_that_fails_between_a_ticks_two_askings_is_said_and_ends_its_frames_not_the_stroke(
        watched, setup, monkeypatch, behind):
    """A tick of the filter's stroke asks the workers twice: for what has finished (Tracker.while_drawing), then as
    the filter's snapshot is taken (_moved_under). A fit that failed between the two was raised by the second out of
    the tick, unsaid, and the arm cancels a goal whose tick raises. It is said and ends the frames as one the first
    asking met; a reading logged behind it stops the stroke at that tick, the machine off: the skin tilted 25 deg,
    or 4 mm over its field or 6 mm under it (past skin_stop_m 2.5 mm, skin_stop_under_m 5 mm). The tick took its
    skin stops before the snapshot's asking logged the gap, and the stroke drew on, the machine on, to its next
    tick. The failure alone stops nothing. A snapshot taken with the arm at rest still raises it."""
    from tatbot_session.ports import stop_reason

    ex, make = watched
    ex.stack["page"]["surface"] = {"track_correct": True}
    ex.tracker = t = make()
    assert t.correcting
    ex._chain_snap = t.snapshot()
    ex.machine = Switch()
    ex.machine.set(True)
    slow = _with_worker(t, LINE, 9.0)
    if behind:
        skin = ({"skin_tilt_rad": np.radians(25.0)} if "tilted" in behind else
                {"skin_tilt_rad": 0.0, "skin_gap_m": 0.004 if "over" in behind else -0.006})
        _queue(t, LINE, 9.5, {**_fit_read(0), **skin})
    asking = t.while_drawing

    def then_it_fails(op, arc):
        asking(op, arc)
        assert ex.tracker._grabber is not None and not slow.done()
        slow.set_exception(RuntimeError("fit worker failed"))
    monkeypatch.setattr(t, "while_drawing", then_it_fails)
    ex._read_under(LINE, READ_AT, 0, {"moved": -np.inf})
    assert t._grabber is None and t.pending == []
    assert [text for _, _, text in setup.node.events if text.startswith("track: while drawing")] == [
        "track: while drawing: fit worker failed; read at the stops alone from here"]
    if behind:
        assert (ex._stop_why or "").startswith(f"the skin under {LINE['id']} reads {behind}") and not ex.machine.on
        assert stop_reason(ex.io, True, lambda: ex._stroke_stop(0.0)) == "cancelled" and not t.drawing_gap
        assert len([text for _, _, text in setup.node.events if "stopping it, lifted" in text]) == 1
    else:
        assert ex._stop_why is None and not ex._stroke_stop(0.0) and ex.machine.on
    _failed_fit(t, LINE, 9.8)
    with pytest.raises(RuntimeError, match="fit worker failed"):
        t.snapshot()


def test_a_curved_stroke_reacquires_before_its_next_hover_when_the_overhead_is_blind(setup, monkeypatch):
    """A correction past stop_m can be a real move even within the plan's uncertainty."""
    import copy

    ex = setup.ex
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    ex.tracker = stub = StubTracker([0.001, 0.0])
    stub.field.sigma = 0.0024
    actions = []

    def over_start(program, op, index, from_arc, ledger, judge):
        actions.append(("hover", from_arc))
        return True

    def reacquire(program, ledger, why, op_id):
        actions.append(("reacquire", op_id))

    monkeypatch.setattr(ex, "_curved", lambda: True)
    monkeypatch.setattr(ex, "_over_start", over_start)
    monkeypatch.setattr(ex, "_reacquire", reacquire)
    setup.io.at_tick[3] = lambda: stub.field.samples.append((time.monotonic(), np.zeros(2), np.array([0.0067, 0.0])))
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger) == "complete"
    rows = setup.ledger.rows()
    assert [r["event"] for r in rows] == ["sent", "aborted", "sent", "done"]
    assert actions == [("hover", 0.0), ("reacquire", LINE["id"]), ("hover", pytest.approx(rows[1]["arc_m"]))]
    assert rows[1]["reason"].startswith("the sheet moved: the print's correction at the pen moved 5.7 mm")
    assert rows[2]["arc_m"] == pytest.approx(rows[1]["arc_m"])


def test_a_curved_page_under_few_holds_takes_the_skin_normal_they_measured(setup, monkeypatch):
    """_skin_normal: a curved page placed by fewer than three holds takes the mean of the skin normals its holds read
    (oriented like the start's), from holds whose frames' normals agree within SKIN_NORMAL_SPREAD_RAD; a hold not
    used, one whose frames spread, a flat page, or no hold leaves the start's tilt."""
    ex = setup.ex
    up = np.array([0.0, 0.0, 1.0])
    tilt = lambda deg: np.array([0.0, np.sin(np.radians(deg)), np.cos(np.radians(deg))])   # noqa: E731
    monkeypatch.setattr(ex, "_curved", lambda: True)
    ex.page_record = {"gauge": [{"normal": tilt(20).tolist(), "normal_spread_deg": 1.0},
                                {"normal": tilt(30).tolist(), "normal_spread_deg": 2.0},
                                {"normal": tilt(80).tolist(), "normal_spread_deg": 1.0, "unused": True},
                                {"normal": tilt(-60).tolist(), "normal_spread_deg": 9.0}]}
    n = ex._skin_normal(up)
    assert np.degrees(np.arccos(n @ up)) == pytest.approx(25.0, abs=0.1) and n[1] > 0
    assert np.allclose(ex._skin_normal(-up), -n)                               # oriented like the start's
    assert any("page tilt: the skin's normal under 2 hold(s), 25.0 deg from the page's start" in t
               for _, _, t in setup.node.events)
    ex.page_record = {"gauge": [{"normal": tilt(30).tolist(), "normal_spread_deg": 9.0}]}
    assert np.allclose(ex._skin_normal(up), up)                                # its frames disagree: the start's
    assert "spread past 5 deg" in setup.node.events[-1][2]
    ex.page_record = {"gauge": []}
    assert np.allclose(ex._skin_normal(up), up)                                # no hold
    monkeypatch.setattr(ex, "_curved", lambda: False)
    ex.page_record = {"gauge": [{"normal": tilt(30).tolist()}]}
    assert np.allclose(ex._skin_normal(up), up)                                # a flat page: its own tilt


def test_a_stepped_hold_votes_once_on_the_page_normal(setup, monkeypatch):
    ex = setup.ex
    monkeypatch.setattr(ex, "_curved", lambda: True)
    up = np.array([0.0, 0.0, 1.0])
    first, last = [0.6, 0.0, 0.8], [-0.6, 0.0, 0.8]
    reads = [{"touch": 0, "normal": first, "unused": True}, {"touch": 0, "normal": first},
             {"touch": 0, "normal": last}, {"touch": 1, "normal": first}]
    ex.page_record = {"gauge": reads}
    assert np.allclose(ex._skin_normal(up), up)
    reads.insert(0, {"normal": first})   # an unnumbered read keeps its own vote alongside touch 0
    expected = 2 * np.array(first) + last
    assert np.allclose(ex._skin_normal(up), expected / np.linalg.norm(expected))
    # A failed final read after a step drops the touch rather than resurrecting its pre-step read.
    ex.page_record = {"gauge": [{"touch": 0, "normal": last}, {"touch": 0, "normal": up.tolist(), "unused": True},
                                {"touch": 1, "normal": first}]}
    assert np.allclose(ex._skin_normal(up), first)
    # A final read whose frames spread past 5 deg (or lacks a normal) drops the touch; with none left, hint stands.
    ex.page_record = {"gauge": [{"touch": 0, "normal": last}, {"touch": 0, "normal": first, "normal_spread_deg": 9.0}]}
    assert np.allclose(ex._skin_normal(up), up)
    ex.page_record = {"gauge": [{"touch": 0, "normal": last}, {"touch": 0}]}
    assert np.allclose(ex._skin_normal(up), up)


def test_a_curved_page_refuses_a_narrow_three_hold_sliver_plane(setup, monkeypatch):
    """Three nearly-collinear holds on a convex dome amplify dome sag into a bogus sideways tilt: refuse the sliver
    so _page_plane keeps the holds' quadric skin normal, while still accepting a wide curved triangle."""
    ex = setup.ex
    monkeypatch.setattr(ex, "_curved", lambda: True)
    ex.page_record = {"touches": []}
    up = np.array([0.0, 0.0, 1.0])
    # 53 mm long x ~1.5 mm wide sliver on a dome (middle point +2.5 mm higher than chord endpoints)
    sliver = [np.array([0.390, 0.026, -0.0115]), np.array([0.407, -0.024, -0.0195]), np.array([0.402, -0.004, -0.0138])]
    assert ex._gauge_plane(sliver, up, {}) is None
    assert "too narrow across" in setup.node.events[-1][2]
    # A wide triangle across the same dome is accepted
    wide = [np.array([0.390, 0.026, -0.0115]), np.array([0.407, -0.024, -0.0195]), np.array([0.382, -0.018, -0.0140])]
    normal, _ = ex._gauge_plane(wide, up, {})
    assert np.degrees(np.arccos(np.clip(normal @ up, -1.0, 1.0))) < 20.0
    # A wide 3-point cylinder chord whose plane tilts > 15 deg off the holds' measured skin normals is refused
    chord = [np.array([0.422, -0.001, -0.030]), np.array([0.381, 0.003, -0.011]), np.array([0.401, 0.012, -0.014])]
    ex.page_record = {"touches": [], "gauge": [{"touch": 0, "normal": [0.35, 0.0, 0.937], "normal_spread_deg": 0.0},
                                               {"touch": 1, "normal": [0.35, 0.0, 0.937], "normal_spread_deg": 0.0}]}
    assert ex._gauge_plane(chord, up, {}) is None
    assert "measured skin normals" in setup.node.events[-1][2]


def test_a_stroke_that_stops_again_where_it_went_on_ends_the_run_at_rest(setup, monkeypatch):
    """Ros-draw 68f5 (2026-11-23): round a bottle s0003 stopped at arc 43.4 mm on the skin tilted off the field, and
    after each fresh set-up stopped there again within 4 s, until the run was cancelled by hand. A stroke that stops
    for a moved sheet STOP_REPEATS times in a row without drawing STOP_PROGRESS_M past where it went on ends the run,
    the arm back at rest first; one fresh set-up after its first stop goes on as before."""
    import copy

    ex = setup.ex
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    ex.tracker = stub = StubTracker([0.001, 0.0])
    done, cleared = [], []
    monkeypatch.setattr(ex, "_curved", lambda: True)
    monkeypatch.setattr(ex, "_over_start", lambda *a, **k: True)
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": done.append(why))
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None, **kw: cleared.append(len(done)))
    stub.field.held = (0.030, time.monotonic() + 1e6)   # the same reading at every attempt, never confirmed
    with pytest.raises(RuntimeError, match=r"s0000 stopped 3 times at arc .* each time within 2 mm of where it went "
                                           r"on \(a reading puts the print 30.0 mm.*the arm at rest"):
        draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False)
    rows = setup.ledger.rows()
    assert [r["event"] for r in rows] == ["sent", "aborted"] * 3
    assert len(done) == 2 and cleared == [2]   # two fresh set-ups, then back to rest instead of a third
    assert any("goes back to rest" in text for _, _, text in setup.node.events)


def test_a_strokes_stops_count_only_while_it_draws_nothing_on(setup):
    """_stuck: a stop that drew STOP_PROGRESS_M or more past where the stroke went on, a stop for no moved sheet, or
    the stroke finished, starts the count again."""
    ex = setup.ex
    ex._stop_why, ex._repeats = "the sheet moved", {}
    cleared = []
    ex.clear_view = lambda ledger=None, **kw: cleared.append(1)
    ex._stuck(LINE, 0.0, 0.010, False, None)        # its first stop
    ex._stuck(LINE, 0.010, 0.0105, False, None)     # again within 2 mm: one repeat
    assert ex._repeats[LINE["id"]] == 1
    ex._stuck(LINE, 0.0105, 0.020, False, None)     # it drew 9.5 mm on: the count starts again
    assert ex._repeats[LINE["id"]] == 0
    ex._stuck(LINE, 0.020, 0.0201, False, None)
    ex._stop_why = None
    ex._stuck(LINE, 0.0201, 0.0202, False, None)    # a stop for no moved sheet (a dip): forgotten
    assert LINE["id"] not in ex._repeats and not cleared


def test_a_move_two_wrist_readings_agree_on_moves_the_page_and_the_hover_is_measured_again(setup, monkeypatch):
    """A shove past page.track.stop_m confirmed at the hover's second view retracts, waits for stillness and sets up
    afresh on a flat page (never following in place), then re-measures the hover over the stroke's start."""
    ex, io = setup.ex, setup.io
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.tracker.verdicts = ["held", "moved"]
    ex.tracker.field.moved = np.array([[1.0, 0.0, 0.020], [0.0, 1.0, -0.004], [0.0, 0.0, 1.0]])
    done = []
    _moving(ex, monkeypatch, done)
    io.script = [("ok", 1, {}, None)] * 3 + [("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert [h[0] for h in ex.tracker.hovers] == ["s0000-hover", "s0000-hover2", "s0000-rehover"]
    assert done == ["lift", "clear", "still", "afresh"]
    assert np.allclose(ex.slid, np.eye(4)) and not hasattr(ex.tracker, "follows")
    assert any("the wrist's readings put the sheet 20.4 mm, +0.0 deg from the page; the arm retracts and waits for "
               "the sheet to be still, then sets the page up afresh where it lies" in text
               for _, _, text in setup.node.events)


def test_a_sheet_the_filter_puts_off_the_page_at_three_hovers_in_a_row_is_followed_under_stop_m(setup, monkeypatch):
    """After a large turn's follow (2026-11-18) the filter's sheet stood 4-6 mm off the page, under stop_m, for 24
    strokes. Past page.track.fold_m at FOLD_HOVERS hovers in a row that agree, the page follows it as a follow past
    stop_m does; a hover under fold_m, or one disagreeing, starts the count again."""
    ex = setup.ex
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["page"]["track"].update(stop_m=0.005, fold_m=0.0025)
    ex.camera, ex.correction = np.eye(4), np.eye(4)
    sheet = np.array([[1.0, 0.0, 0.004], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])   # 4 mm: under stop_m, past fold_m
    for i, (x, follows) in enumerate(((0.004, False), (0.001, False), (0.004, False), (0.0045, False), (0.0042, True))):
        ex.tracker.field.moved = sheet.copy()
        ex.tracker.field.moved[0, 2] = x
        assert ex._follow_filter({"ops": [LINE]}, setup.ledger, f"s{i:04d}") is follows
    used = ex.used()
    assert np.allclose((np.linalg.inv(used) @ ex.slid @ used)[:3, 3], [0.0042, 0.0, 0.0])
    assert any("the filter's sheet has stood 4.2 mm off the page at 3 hovers in a row, under page.track.stop_m: the "
               "wrist's readings agree the sheet move +4.2 +0.0 mm" in text for _, _, text in setup.node.events)
    assert ex.tracker.follows == 1 and not ex._stood
    assert not ex._follow_filter({"ops": [LINE]}, setup.ledger, "s0005")   # followed: the sheet stands on the page
    for i, x in enumerate((0.0072, 0.0085, 0.0072)):   # past fold_m, but disagreeing by 1.3 mm
        ex.tracker.field.moved = sheet.copy()
        ex.tracker.field.moved[0, 2] = x
        assert not ex._follow_filter({"ops": [LINE]}, setup.ledger, f"s{i + 6:04d}")
    ex.stack["page"]["track"]["fold_m"] = 0.0
    for i in range(4):
        assert not ex._follow_filter({"ops": [LINE]}, setup.ledger, f"s{i + 9:04d}")   # 0: never


def test_a_held_reading_is_looked_at_again_from_the_second_view_first(setup, monkeypatch):
    """A stroke stopped on a held reading lifts to a hover that has a jump to confirm: it looks from the second view at
    once (a hover over the stroke's start would read the same place again), and a move past stop_m confirmed there
    retracts and sets the page up afresh before the start is measured on the fresh page."""
    ex, io = setup.ex, setup.io
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.tracker.field.held = (0.030, time.monotonic())
    ex.tracker.verdicts = ["moved"]
    ex.tracker.field.moved = np.array([[1.0, 0.0, 0.030], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    done = []
    _moving(ex, monkeypatch, done)
    far = {**LINE, "points_m": [[0.01, 0.0], [0.03, 0.0]]}
    io.script = [("ok", 1, {}, None)] * 2 + [("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [far]}, setup.ledger, touch=False) == "complete"
    assert [h[0] for h in ex.tracker.hovers] == ["s0000-hover2", "s0000-rehover"]
    assert np.allclose(ex.tracker.hovers[0][2], [0.005, 0.0]) and np.allclose(ex.tracker.hovers[1][2], [0.01, 0.0])
    assert done == ["lift", "clear", "still", "afresh"]
    assert np.allclose(ex.slid, np.eye(4)) and not hasattr(ex.tracker, "follows")


def test_a_preplan_whose_field_moved_is_planned_again(setup):
    ex, io = setup.ex, setup.io
    ex.tracker = StubTracker([0.001, 0.0])

    def slide(stub):
        stub.field.samples = [(time.monotonic(), np.zeros(2), np.array([0.004, 0.0]))]
    ex.tracker.on_lift = slide
    io.script = [("ok", 10, {}, None), ("ok", 10, {}, None)]
    assert draw_strokes(ex, {"ops": [LINE, LINE2]}, setup.ledger, touch=False) == "complete"
    assert [c["op"] for c in setup.calls] == ["s0000", "s0001", "s0001"]
    assert any(kind == "replan" and "correction moved" in text for kind, _, text in setup.node.events)


def _hovering(ex):
    """Stencil tracking's hover stop on, the arm up at the standoff."""
    import copy

    ex.stack = copy.deepcopy(STACK)
    ex.stack["page"]["track"] = {"hover_stop": True, "second_view_m": 0.005}
    ex.motion = {**MOTION, "approach": {**MOTION["approach"], "final_m": 0.005}}
    ex.io.q = np.array([0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0])


UP = [0.02, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0]   # a stroke's end, lifted


def test_a_hover_stop_measures_before_the_descent_and_the_stroke_takes_that_field(setup):
    ex, io = setup.ex, setup.io
    ex.tracker = StubTracker([0.001, 0.0])
    _hovering(ex)
    ex.tracker.residuals = [[0.003, 0.0]]               # the first hover finds the sheet slid 2 mm more
    io.script = [("ok", 1, {}, None), ("ok", 10, {}, UP), ("ok", 1, {}, None), ("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [LINE, LINE2]}, setup.ledger, touch=False) == "complete"
    assert [h[0] for h in ex.tracker.hovers] == ["s0000-hover", "s0001-hover"]   # frames apart from the lifts'
    assert np.allclose(ex.tracker.hovers[0][2], LINE["points_m"][0])
    assert np.allclose(setup.calls[0]["points"], np.asarray(LINE["points_m"]) - [0.003, 0.0])   # not one behind
    assert [getattr(traj, "info", {}).get("hover", False) for traj in io.executed] == [True, False, True, False]
    assert [c["op"] for c in setup.calls] == ["s0000", "s0001"]          # s0001's pre-plan held: no re-plan
    assert np.allclose(setup.calls[1]["seed"], io.executed[2].q[-1])     # planned from its hover
    assert io.executed[2] is not None and len(setup.hovers) == 2         # the pre-planned travel was flown


def test_a_hover_stands_at_the_standoff_whatever_the_look(setup):
    """The hover reads the print at the standoff, where its readings agree with the strokes': stood page.track.look_m
    (15 mm) higher, the tip read 3-4 mm off them along the pen's lean (fake skin, 2026-11-19). A flat page looks
    nowhere: the look is a curved page's (_look_over)."""
    ex, io = setup.ex, setup.io
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["page"]["track"]["look_m"] = 0.015
    io.script = [("ok", 1, {}, None), ("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert [h["look_m"] for h in setup.hovers] == [0.0]


def _level_surface(base=None):
    from tatbot_motion.surface import HeightField, PageSurface

    return PageSurface(np.eye(4) if base is None else base, HeightField((-.02, -.02, .02, .02), np.zeros((4, 4))))


def _level_ring(gap):
    angles = np.linspace(0., 2 * np.pi, 60, endpoint=False)
    return np.column_stack([.01 * np.cos(angles), .01 * np.sin(angles), np.full(60, gap)])


@pytest.mark.parametrize("gap_m, set_up", [(0.0004, False), (-0.0004, False), (0.020, True), (-0.006, True)])
def test_a_curved_strokes_look_reads_the_skin_from_above_and_a_moved_one_sets_the_page_up_afresh(
        setup, monkeypatch, gap_m, set_up):
    """The owner (2026-11-19): never travel to a height the skin may have left, and one stop per stroke coming down.
    The arm comes in page.track.look_m over the stroke's hover and reads the skin there alone (skin_here: nothing into
    the filter): on the field it goes on down to its hold and hover; past skin_stop_m over (a mount raised 20 mm) or
    skin_stop_under_m under it, the page is set up afresh before anything goes lower."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["track"] = {"look_m": 0.015}
    looks, done = [], []
    ex.tracker = SimpleNamespace(cam=object(), correcting=False, skin_here=lambda: _level_ring(gap_m))
    monkeypatch.setattr(ex, "surface", _level_surface)
    monkeypatch.setattr(ex, "plan_hover", lambda op, seed, snap, from_arc=0.0, look=0.0: looks.append(look))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": done.append(why))
    op = _stroke_at("s0002", 0.0, 0.0)
    ex._look_over({"ops": [op]}, op, 0.0, setup.ledger)
    assert looks == [0.015]
    assert bool(done) == set_up and (not set_up or "the skin rose or sank since it was measured" in done[0])
    said = done or [t for _, _, t in setup.node.events if "s0002's look" in t]   # a set-up says it in its why
    assert said and f"{abs(gap_m) * 1e3:.2f} mm {'over' if gap_m > 0 else 'under'} the field" in said[0]


@pytest.mark.parametrize("second_gap, reason", [(None, "the sheet may have left"),
                                                (0.0004, None), (0.006, "the skin rose or sank")])
def test_an_unread_high_look_rechecks_from_the_same_height(setup, monkeypatch, second_gap, reason):
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["track"] = {"look_m": 0.015}
    ex.clock = Ticking(100.0)
    ex.machine = Switch()
    ex.machine.set(True)
    done, moves, reads = [], [], []

    def read():
        reads.append((ex.clock.now(), ex.machine.on))
        return None if len(reads) == 1 or second_gap is None else _level_ring(second_gap)

    ex.tracker = SimpleNamespace(cam=object(), correcting=False, skin_here=read)
    monkeypatch.setattr(ex, "surface", _level_surface)
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: moves.append(what))
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": done.append(why))
    op = _stroke_at("s0002", 0.0, 0.0)
    ex._look_over({"ops": [op]}, op, 0.0, setup.ledger)
    assert moves == ["s0002 look"]
    assert reads == [(100.0, True), (100.0 + ex.LOOK_CONFIRM_S, False)]
    assert bool(done) is bool(reason)
    if reason:
        assert reason in done[0]


def test_initial_holds_samples_both_flanks_on_narrow_24mm_design(setup, monkeypatch):
    """On a narrow 24 x 66 mm design (like a vertical calf tiger), warmup_holds=4 must still pick both left and right
    flanks (FLANK_HOLD_M=8 mm) instead of dropping them under FAR_HOLD_M=20 mm."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 4}
    op = {"id": "s0002", "op": "stroke",
          "points_m": [[0.0, -0.030], [-0.012, 0.0], [0.0, 0.033], [0.012, 0.0]]}
    extras = ex._initial_holds({"ops": [op]}, op, np.array([0.0, -0.030]))
    assert len(extras) == 3
    xs = sorted(p[0] for p in extras)
    assert xs[0] <= -0.010 and xs[-1] >= 0.010


def test_initial_holds_covers_opposite_crown_on_elongated_115mm_design(setup, monkeypatch):
    """On an elongated 40 x 115 mm forearm design with warmup_holds=5, starting near Y=0 (flank or centre) must
    use the spare warmup slot to cover the opposite +Y crown past SUPPORT_M rather than leaving it uncovered, and
    multi-point depth-hold preparation must cover earlier strokes of the active resource (or all program strokes
    when untagged) even when sample 1 is a late curved op."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 5}
    # Perimeter-like 40 x 115 mm layout (mirrors violet-timing): start on -X flank near Y=0
    ops = [
        {"id": "s0245", "op": "stroke", "points_m": [[0.000, -0.0558], [-0.0127, -0.0439]]},
        {"id": "s0263", "op": "stroke", "points_m": [[0.0188, -0.0008], [0.0176, -0.0101]]},
        {"id": "s0284", "op": "stroke", "points_m": [[0.0023, 0.0507], [-0.0001, 0.0558]]},
        {"id": "s0303", "op": "stroke", "points_m": [[-0.0180, 0.0019], [-0.0145, 0.0065], [-0.0172, 0.0114]]},
    ]
    # 1. Untagged fallback during depth-hold preparation on the last curved op (s0303) covers +Y crown.
    ex._preparing_depth_series = True
    extras_flank = ex._initial_holds({"ops": ops}, ops[-1], np.array([-0.0180, 0.0019]))
    ex._preparing_depth_series = False
    assert len(extras_flank) == 4
    assert max(p[1] for p in extras_flank) >= 0.050
    assert min(p[1] for p in extras_flank) <= -0.050
    # 2. Tagged single-resource program preserves identical out-of-order access to earlier strokes of that resource.
    tagged_ops = [{**o, "resource_id": "dynamic_violet"} for o in ops]
    ex._preparing_depth_series = True
    extras_tagged = ex._initial_holds({"ops": tagged_ops}, tagged_ops[-1], np.array([-0.0180, 0.0019]))
    ex._preparing_depth_series = False
    assert len(extras_tagged) == 4
    assert np.allclose(extras_tagged, extras_flank)
    # 3. Even with a center stroke present, an uncovered +Y crown > SUPPORT_M (40 mm) takes priority over centroid.
    with_center = [{"id": "s0028", "op": "stroke", "points_m": [[0.0016, 0.0001], [0.0025, 0.0030]]}, *ops]
    extras_center_start = ex._initial_holds({"ops": with_center}, with_center[0], np.array([0.0016, 0.0001]))
    assert len(extras_center_start) == 4
    assert max(p[1] for p in extras_center_start) >= 0.050
    assert min(p[1] for p in extras_center_start) <= -0.050
    ex._preparing_depth_series = True
    extras_flank_with_center = ex._initial_holds({"ops": with_center}, ops[-1], np.array([-0.0180, 0.0019]))
    ex._preparing_depth_series = False
    assert len(extras_flank_with_center) == 4
    assert max(p[1] for p in extras_flank_with_center) >= 0.050


def test_initial_holds_depth_series_scopes_to_active_resource(setup, monkeypatch):
    """During multi-point depth-hold preparation on a multi-cartridge program, _initial_holds must scope to the
    active resource's strokes so completed earlier cartridges cannot steal warmup slots from the active cartridge,
    while still widening collinear single-resource setups and respecting existing touches."""
    from tatbot_session import curved

    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    # 1. Validated 115 mm two-cartridge case (warmup_holds=4, strict pace): completed r1 must not steal r2 slots.
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 4}
    r1_pts = [[0.0, -0.058], [-0.019, -0.054], [0.019, -0.054], [0.0, -0.024]]
    r2_ops = [
        {"id": "s0002", "op": "stroke", "resource_id": "r2", "points_m": [[-0.010, 0.006], [0.010, 0.006]]},
        {"id": "s0003", "op": "stroke", "resource_id": "r2", "points_m": [[0.0, 0.05375], [0.0, 0.057]]},
        {"id": "s0004", "op": "stroke", "resource_id": "r2", "points_m": [[0.0144, -0.038], [0.0144, -0.04125]]},
    ]
    prog_115 = {"ops": [{"id": "s0001", "op": "stroke", "resource_id": "r1", "points_m": r1_pts}, *r2_ops]}
    r2_vertices = np.concatenate([np.asarray(o["points_m"], float) for o in r2_ops])
    depth_pts = curved.depth_points(prog_115, "r2", 7)
    assert len(depth_pts) == 4
    start = depth_pts[0][2]
    assert np.allclose(start, [0.002, 0.006])
    ex._preparing_depth_series = True
    extras = ex._initial_holds(prog_115, r2_ops[0], start)
    ex._preparing_depth_series = False
    assert len(extras) == 3
    for pt in extras:
        assert float(np.min(np.linalg.norm(r2_vertices - pt, axis=1))) < 1e-9
    holds = np.array([start, *extras])
    north_sample = np.array([0.0, 0.05575])
    assert float(np.min(np.linalg.norm(holds - north_sample, axis=1))) == pytest.approx(0.00125, abs=1e-6)
    for _, _, sample_xy in depth_pts:
        assert float(np.min(np.linalg.norm(holds - sample_xy, axis=1))) <= 0.002 + 1e-9

    # 2. 166 mm two-cartridge case with default warmup_holds=5: completed r1 must not steal slots from r2.
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 5}
    r1_166 = {"id": "s0001", "op": "stroke", "resource_id": "r1",
              "points_m": [[0.0, -0.083], [-0.024, -0.078], [0.024, -0.078], [0.0, -0.055]]}
    r2_166 = [
        {"id": "s0002", "op": "stroke", "resource_id": "r2", "points_m": [[-0.012, 0.004], [0.012, 0.004]]},
        {"id": "s0003", "op": "stroke", "resource_id": "r2", "points_m": [[0.0, 0.079], [0.0, 0.083]]},
        {"id": "s0004", "op": "stroke", "resource_id": "r2", "points_m": [[-0.018, 0.018], [-0.018, 0.022]]},
        {"id": "s0005", "op": "stroke", "resource_id": "r2", "points_m": [[0.018, 0.018], [0.018, 0.022]]},
        {"id": "s0006", "op": "stroke", "resource_id": "r2", "points_m": [[0.010, -0.038], [0.010, -0.042]]},
    ]
    r2_166_verts = np.concatenate([np.asarray(o["points_m"], float) for o in r2_166])
    ex._preparing_depth_series = True
    extras_166 = ex._initial_holds({"ops": [r1_166, *r2_166]}, r2_166[0], np.array([0.0, 0.004]))
    ex._preparing_depth_series = False
    assert len(extras_166) == 4
    for pt in extras_166:
        assert float(np.min(np.linalg.norm(r2_166_verts - pt, axis=1))) < 1e-9
    assert max(p[1] for p in extras_166) >= 0.079
    assert min(p[1] for p in extras_166) <= -0.038

    # 3. A collinear active resource still widens for 2D spread while preserving active-resource endpoint coverage.
    r2_collinear = {"id": "s0002", "op": "stroke", "resource_id": "r2", "points_m": [[-0.010, 0.006], [0.010, 0.006]]}
    ex._preparing_depth_series = True
    extras_wide = ex._initial_holds({"ops": [prog_115["ops"][0], r2_collinear]}, r2_collinear, np.array([0.0, 0.006]))
    ex._preparing_depth_series = False
    assert len(extras_wide) >= 3
    assert any(np.allclose(p, [-0.010, 0.006]) or np.allclose(p, [0.010, 0.006]) for p in extras_wide)
    assert any(abs(float(p[1]) - 0.006) >= ex.COLLINEAR_HOLD_M for p in extras_wide)

    # 3b. Collinear active resource spanning multiple strokes with completed earlier cartridge: widening must
    #     keep both active endpoints covered AND add off-axis hold(s) at both warmup_holds=4 and warmup_holds=5.
    r1_done = {"id": "s0001", "op": "stroke", "resource_id": "r1",
               "points_m": [[0.0, -0.083], [-0.019, -0.078], [0.019, -0.078], [0.002, -0.025]]}
    r2_line = [
        {"id": "s0002", "op": "stroke", "resource_id": "r2", "points_m": [[0.0, 0.034], [0.0, 0.038]]},
        {"id": "s0003", "op": "stroke", "resource_id": "r2", "points_m": [[0.0, 0.080], [0.0, 0.083]]},
        {"id": "s0004", "op": "stroke", "resource_id": "r2", "points_m": [[0.0, -0.018], [0.0, -0.021]]},
    ]
    r3_later = {"id": "s0005", "op": "stroke", "resource_id": "r3", "points_m": [[0.006, 0.080], [0.006, 0.083]]}
    prog_collinear = {"ops": [r1_done, *r2_line, r3_later]}
    col_depth_pts = curved.depth_points(prog_collinear, "r2", 7)
    assert len(col_depth_pts) == 3
    col_start = col_depth_pts[0][2]
    assert np.allclose(col_start, [0.0, 0.034])
    for budget in (4, 5):
        ex.stack["page"]["surface"]["warmup_holds"] = budget
        ex._preparing_depth_series = True
        col_extras = ex._initial_holds(prog_collinear, r2_line[0], col_start)
        ex._preparing_depth_series = False
        assert len(col_extras) == budget - 1
        col_holds = np.array([col_start, *col_extras])
        for _, _, sample_xy in col_depth_pts:
            assert float(np.min(np.linalg.norm(col_holds - sample_xy, axis=1))) <= 0.002 + 1e-9
        assert any(abs(float(p[0])) >= ex.FLANK_HOLD_M for p in col_extras)
    # 3c. Tight off-axis only (6 mm next to active endpoint, within FLANK_SEP_M) still breaks collinearity.
    ex.stack["page"]["surface"]["warmup_holds"] = 4
    ex._preparing_depth_series = True
    tight_extras = ex._initial_holds({"ops": [*r2_line, r3_later]}, r2_line[0], col_start)
    ex._preparing_depth_series = False
    assert len(tight_extras) == 3
    tight_holds = np.array([col_start, *tight_extras])
    for _, _, sample_xy in col_depth_pts:
        assert float(np.min(np.linalg.norm(tight_holds - sample_xy, axis=1))) <= 0.002 + 1e-9
    assert any(abs(float(p[0])) >= ex.COLLINEAR_HOLD_M for p in tight_extras)
    ex.stack["page"]["surface"]["warmup_holds"] = 5

    # 4. Existing touches still suppress extra warmup holds during depth-series preparation.
    ex.page_record["touches"] = [{"xy": [0.0, 0.0]}]
    ex._preparing_depth_series = True
    assert ex._initial_holds(prog_115, r2_ops[0], start) == []
    ex._preparing_depth_series = False
    # 5. If the active resource_id has no stroke points, fall back to all program strokes.
    ex.page_record["touches"] = []
    empty_r2 = {"id": "s0002", "op": "stroke", "resource_id": "r2", "points_m": []}
    ex._preparing_depth_series = True
    extras_empty = ex._initial_holds({"ops": [prog_115["ops"][0], empty_r2]}, empty_r2, np.array([0.0, 0.006]))
    ex._preparing_depth_series = False
    assert len(extras_empty) == 4


@pytest.mark.parametrize("budget", [4, 5])
@pytest.mark.parametrize("end_radius_m", [0.0, 0.025])
def test_initial_holds_cover_narrow_multi_resource_depth_series(setup, monkeypatch, budget, end_radius_m):
    from tatbot_session import curved

    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    clear = [0.090, 0.190]
    ex.stack["page"].update(clear_m=clear, height={"gauge": "use"}, surface={"warmup_holds": budget})
    ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": end_radius_m})
    ex._preparing_depth_series = True

    def stroke(resource, name, points_mm):
        return {"op": "stroke", "id": name, "resource_id": resource, "closed": False,
                "points_m": (np.array(points_mm) / 1000).tolist()}

    ops = [
        stroke("black", "done", [(1.2, -21), (-1.2, -15), (1.2, -8), (-1.2, -2), (1.2, 90)]),
        stroke("violet", "middle", [(0, 34), (0, 38)]),
        stroke("violet", "north", [(0, 80), (0, 83)]),
        stroke("violet", "south", [(0, -18), (0, -21)]),
        stroke("green", "later", [(-1.2, -20), (-1.2, -18)]),
    ]
    program = {"ops": ops, "page": {"clear_m": clear}}
    places = curved.depth_points(program, "violet", 7)
    index, _, start = places[0]
    samples = np.array([xy for _, _, xy in places])
    np.testing.assert_allclose(samples * 1000, [(0, 34), (0, 82), (0, -20)])
    holds = np.array([start, *ex._initial_holds(program, ops[index], start)])
    nearest_mm = np.linalg.norm(samples[:, None] - holds, axis=2).min(axis=1) * 1000
    assert np.all(nearest_mm <= 2), nearest_mm
    if end_radius_m:
        assert len(holds) == 4
        np.testing.assert_allclose(holds[-1] * 1000, [38, 6.5])
    else:
        assert len(holds) == 3


def test_initial_holds_final_hold_share_fill_consumes_spare_slot(setup, monkeypatch):
    """On a compact 2D design where no vertex exceeds SUPPORT_M (40 mm) and the centroid candidate lies within
    FLANK_SEP_M (8 mm) of an already-chosen hold, only the final HOLD_SHARE_M fill consumes the spare warmup slot."""
    from tatbot_session import gauge

    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 5}
    pts = np.array([
        [0.0, 0.0],
        [0.0, -0.035],
        [0.014, -0.005],
        [-0.014, -0.005],
        [0.0, -0.003],
        [0.0, 0.028],
    ])
    op = {"id": "s0001", "op": "stroke", "points_m": pts.tolist()}
    start = pts[0]
    # Preconditions: after far + ±flanks, max uncovered distance is 28 mm (in (HOLD_SHARE_M, SUPPORT_M]),
    # and centroid vertex (0, -3 mm) is <= FLANK_SEP_M from start.
    first_three = np.array([start, pts[1], pts[2], pts[3]])
    uncovered = float(np.max(np.min([np.linalg.norm(pts - h, axis=1) for h in first_three], axis=0)))
    assert ex.HOLD_SHARE_M < uncovered <= gauge.SUPPORT_M
    centroid_cand = pts[int(np.argmin(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))]
    assert float(np.min(np.linalg.norm(first_three - centroid_cand, axis=1))) <= ex.FLANK_SEP_M

    extras = ex._initial_holds({"ops": [op]}, op, start)
    assert len(extras) == 4
    assert np.allclose(extras[3], [0.0, 0.028])


def test_initial_holds_widens_on_collinear_and_short_tails_only(setup, monkeypatch):
    """Widening to full-program strokes rescues collinear (perp < COLLINEAR_HOLD_M) and short (span <= FAR_HOLD_M)
    late-program re-setups without adding extra holds to curved arcs that already have 2D spread (e.g. perp ~ 4 mm),
    preserves warmup_holds=2 legacy behavior, and tolerates empty points_m."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 4}
    ops = [
        {"id": "s0001", "op": "stroke", "points_m": [[-0.018, -0.022], [0.018, -0.022]]},
        {"id": "s0002", "op": "stroke", "points_m": [[0.018, 0.0], [-0.018, 0.0]]},
        {"id": "s0003", "op": "stroke", "points_m": [[-0.018, 0.022], [0.018, 0.022]]},
    ]
    # 1. Collinear final stroke (perp = 0.0 mm < COLLINEAR_HOLD_M) widens to 4 corners (3 extras).
    extras = ex._initial_holds({"ops": ops}, ops[-1], np.array([0.015, 0.022]))
    assert len(extras) == 3
    ys = sorted(p[1] for p in extras)
    assert ys[0] <= -0.020 and ys[-1] >= 0.020
    # 2. Short tail (span <= FAR_HOLD_M = 8 mm) widens from 0 extras (1-hold) to 3 extras (4 holds).
    short_ops = ops[:2] + [{"id": "s0003", "op": "stroke", "points_m": [[0.013, 0.022], [0.018, 0.022]]}]
    short_extras = ex._initial_holds({"ops": short_ops}, short_ops[-1], np.array([0.015, 0.022]))
    assert len(short_extras) == 3
    # 3. Curved remaining arc (like mini-triskele s0003: span ~ 11 mm, perp ~ 4 mm >= COLLINEAR_HOLD_M,
    #    below FLANK_HOLD_M = 5 mm) does NOT widen to earlier strokes: keeps [far] only.
    curved_ops = [
        {"id": "s0001", "op": "stroke", "points_m": [[-0.018, -0.022], [0.018, -0.022]]},
        {"id": "s0002", "op": "stroke", "points_m": [
            [0.000, 0.000], [0.0055, 0.0042], [0.011, 0.000], [0.0055, -0.0031],
        ]},
    ]
    curved_extras = ex._initial_holds({"ops": curved_ops}, curved_ops[-1], np.array([0.000, 0.000]))
    assert len(curved_extras) == 1 and np.allclose(curved_extras[0], [0.011, 0.000])
    # 4. Empty points_m on an earlier or remaining stroke does not raise IndexError.
    empty_earlier = [{"id": "s0000", "op": "stroke", "points_m": []}] + ops
    assert len(ex._initial_holds({"ops": empty_earlier}, ops[-1], np.array([0.015, 0.022]))) == 3
    empty_rem = ops[:2] + [{"id": "s0003", "op": "stroke", "points_m": []}]
    assert ex._initial_holds({"ops": empty_rem}, empty_rem[-1], np.array([0.015, 0.022])) == []
    # 5. warmup_holds=2 keeps legacy remaining-only behavior on both collinear and short tails.
    ex.stack["page"]["surface"]["warmup_holds"] = 2
    extras_two = ex._initial_holds({"ops": ops}, ops[-1], np.array([0.015, 0.022]))
    assert len(extras_two) == 1 and np.allclose(extras_two[0], [-0.018, 0.022])
    assert ex._initial_holds({"ops": short_ops}, short_ops[-1], np.array([0.015, 0.022])) == []


def test_initial_holds_adds_wide_body_flank_hold_on_1d_programs_only(setup, monkeypatch):
    """On a genuinely 1D program with a wide-body real wrist gauge in use (finite end_radius_m > 0, e.g. 25 mm
    handpiece), _initial_holds adds one off-line flanking hold inside clear_m so its nominal sampling annulus spans the
    shadowed stroke midpoint and breaks collinearity. Preserves exact parity on needle tools (end_radius_m == 0), 2D
    multi-stroke wide-body programs, warmup_holds <= 2, gauge-off mode, and malformed end_radius_m."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 4}
    ex.stack["page"]["height"] = {"gauge": "use"}
    ex.stack["page"]["clear_m"] = [0.056, 0.071]
    ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": 0.025}, ready=lambda arm: True)

    s5 = {"id": "s0005", "op": "stroke", "points_m": [[-0.0182, 0.0222], [0.0, 0.0222], [0.0182, 0.0222]]}
    prog_1d = {"page": {"clear_m": [0.056, 0.071]}, "ops": [s5]}

    # 1. Single-stroke 1D wide-body: returns [far, flank] where flank sits 38 mm toward -Y at (0.0, -15.8 mm),
    #    inside clear_m / 2 - FLANK_CLEAR_MARGIN_M = (23.0, 30.5) mm.
    extras = ex._initial_holds(prog_1d, s5, np.array([-0.0182, 0.0222]))
    assert len(extras) == 2
    assert np.allclose(extras[0], [0.0182, 0.0222])
    assert np.allclose(extras[1], [0.0, 0.0222 - 0.038], atol=1e-4)
    assert abs(extras[1][0]) <= 0.028 - ex.FLANK_CLEAR_MARGIN_M + 1e-9
    assert abs(extras[1][1]) <= 0.0355 - ex.FLANK_CLEAR_MARGIN_M + 1e-9

    # 2. Short collinear tail of a genuinely 1D wide-body program (e.g. post-shove resume near the end of s0005):
    #    widens to full 1D stroke and STILL appends the flanking hold.
    short_tail = [
        {"id": "s0001", "op": "stroke", "points_m": [[-0.0182, 0.0222], [0.012, 0.0222]]},
        {"id": "s0002", "op": "stroke", "points_m": [[0.014, 0.0222], [0.0182, 0.0222]]},
    ]
    tail_extras = ex._initial_holds({"page": {"clear_m": [0.056, 0.071]}, "ops": short_tail},
                                   short_tail[-1], np.array([0.014, 0.0222]))
    assert len(tail_extras) == 2
    assert np.allclose(tail_extras[0], [-0.0182, 0.0222])
    assert np.allclose(tail_extras[1], [-0.0021, 0.0222 - 0.038], atol=1e-4)

    # 3. Needle cartridge (end_radius_m absent / 0.0): no flanking hold on the same 1D stroke.
    ex._sensing = SimpleNamespace(wrist="real", cal={}, ready=lambda arm: True)
    needle_extras = ex._initial_holds(prog_1d, s5, np.array([-0.0182, 0.0222]))
    assert len(needle_extras) == 1 and np.allclose(needle_extras[0], [0.0182, 0.0222])

    # 4. 2D multi-stroke wide-body program: uses program's own 4 corners, never synthesizes an off-line hold.
    ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": 0.025}, ready=lambda arm: True)
    ops_2d = [
        {"id": "s0001", "op": "stroke", "points_m": [[-0.0182, -0.0222], [0.0182, -0.0222]]},
        {"id": "s0005", "op": "stroke", "points_m": [[-0.0182, 0.0222], [0.0182, 0.0222]]},
    ]
    extras_2d = ex._initial_holds({"page": {"clear_m": [0.056, 0.071]}, "ops": ops_2d},
                                 ops_2d[0], np.array([-0.0182, -0.0222]))
    assert len(extras_2d) == 3
    assert all(any(np.allclose(p, v) for op in ops_2d for v in op["points_m"]) for p in extras_2d)

    # 5. Malformed or non-finite end_radius_m skips synthesis cleanly without raising.
    for bad in (None, "bad", float("inf"), float("nan"), -0.01, True):
        ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": bad}, ready=lambda arm: True)
        res = ex._initial_holds(prog_1d, s5, np.array([-0.0182, 0.0222]))
        assert len(res) == 1 and np.allclose(res[0], [0.0182, 0.0222])

    # 6. Gauge off: skips synthesis even with preloaded radius, and does not invoke sensing.ready.
    ready_calls = []
    ex.stack["page"]["height"] = {"gauge": "off"}
    ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": 0.025},
                                  ready=lambda arm: ready_calls.append(arm) or True)
    off_pre = ex._initial_holds(prog_1d, s5, np.array([-0.0182, 0.0222]))
    assert len(off_pre) == 1 and np.allclose(off_pre[0], [0.0182, 0.0222])
    ex._sensing = SimpleNamespace(wrist="real", cal=None, ready=lambda arm: ready_calls.append(arm) or True)
    off_cold = ex._initial_holds(prog_1d, s5, np.array([-0.0182, 0.0222]))
    assert len(off_cold) == 1 and np.allclose(off_cold[0], [0.0182, 0.0222]) and ready_calls == []

    # 7. warmup_holds <= 2 preserves legacy 2-hold behavior even on 1D wide-body programs.
    ex.stack["page"]["height"] = {"gauge": "use"}
    ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": 0.025}, ready=lambda arm: True)
    ex.stack["page"]["surface"]["warmup_holds"] = 2
    extras_two = ex._initial_holds(prog_1d, s5, np.array([-0.0182, 0.0222]))
    assert len(extras_two) == 1 and np.allclose(extras_two[0], [0.0182, 0.0222])


def test_initial_holds_adds_the_centroid_crest_hold_on_2d_designs_with_a_hold_to_spare(setup, monkeypatch):
    """warmup_holds=5 (stack.yaml) spends its spare hold on the stroke vertex nearest the design's centroid, its crest
    on a curved body, when that vertex lies past FLANK_SEP_M of the start and every hold so far; warmup_holds=4 has no
    hold to spare once far and both flanks are picked, and a centre too near a hold taken adds none."""
    ex, held, placed, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 5}
    ring = {"id": "s0001", "op": "stroke", "points_m": [[0.0, -0.030], [-0.012, 0.0], [0.0, 0.033], [0.012, 0.0]]}
    crest = {"id": "s0002", "op": "stroke", "points_m": [[-0.002, 0.001], [0.002, 0.001]]}
    program, start = {"ops": [ring, crest]}, np.array([0.0, -0.030])
    extras = ex._initial_holds(program, ring, start)
    assert len(extras) == 4
    assert np.allclose(extras[0], [0.0, 0.033])                                    # far
    assert sorted(round(float(p[0]), 4) for p in extras[1:3]) == [-0.012, 0.012]   # both flanks
    assert np.allclose(extras[3], [-0.002, 0.001])                                 # the crest, 10 mm from a flank
    assert all(np.linalg.norm(extras[3] - p) > ex.FLANK_SEP_M for p in (start, *extras[:3]))
    # The ring alone: its centre's nearest vertex is a flank already held, so no fifth hold.
    assert len(ex._initial_holds({"ops": [ring]}, ring, start)) == 3
    # warmup_holds=4: far and both flanks fill the budget, exactly as before the crest hold.
    ex.stack["page"]["surface"]["warmup_holds"] = 4
    four = ex._initial_holds(program, ring, start)
    assert len(four) == 3 and not any(np.allclose(p, [-0.002, 0.001]) for p in four)
    ex.stack["page"]["surface"]["warmup_holds"] = 5
    ex._stroke_hold(program, ring, 0.0, setup.ledger)                              # four across, then the start
    assert len(held) == 5 and placed == [5] and held[-1][1] == (0.0, -0.030)
    assert "4 across the design" in setup.node.events[-1][2]


@pytest.mark.parametrize("holds", [4, 5])
def test_initial_holds_adds_no_centroid_hold_on_a_1d_stroke_with_an_interior_vertex(setup, monkeypatch, holds):
    """A collinear stroke's centroid lies on its own line: a hold there adds no second dimension to the surface fit.
    With an interior vertex at the midpoint, a needle keeps [far], and a wide-body gauge keeps [far, off-line flank]
    (the 1-D branch needs exactly one extra), at warmup_holds 4 and 5 alike."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": holds}
    ex.stack["page"]["height"] = {"gauge": "use"}
    ex.stack["page"]["clear_m"] = [0.056, 0.071]
    s5 = {"id": "s0005", "op": "stroke", "points_m": [[-0.0182, 0.0222], [0.0, 0.0222], [0.0182, 0.0222]]}
    prog_1d, start = {"page": {"clear_m": [0.056, 0.071]}, "ops": [s5]}, np.array([-0.0182, 0.0222])
    ex._sensing = SimpleNamespace(wrist="real", cal={}, ready=lambda arm: True)
    needle = ex._initial_holds(prog_1d, s5, start)
    assert len(needle) == 1 and np.allclose(needle[0], [0.0182, 0.0222])
    ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": 0.025}, ready=lambda arm: True)
    wide = ex._initial_holds(prog_1d, s5, start)
    assert len(wide) == 2 and np.allclose(wide[0], [0.0182, 0.0222])
    assert np.allclose(wide[1], [0.0, 0.0222 - 0.038], atol=1e-4)   # off the line, not the collinear midpoint
    # A sag under COLLINEAR_HOLD_M (1 mm) is still 1-D: no centroid hold for a needle.
    ex._sensing = SimpleNamespace(wrist="real", cal={}, ready=lambda arm: True)
    sag = {"id": "s0005", "op": "stroke", "points_m": [[-0.0182, 0.0222], [0.0, 0.0232], [0.0182, 0.0222]]}
    assert len(ex._initial_holds({"ops": [sag]}, sag, start)) == 1


def test_initial_holds_adds_the_centroid_hold_on_a_gently_curved_arc_without_flanks(setup, monkeypatch):
    """A long arc bowing COLLINEAR_HOLD_M <= 4 mm < FLANK_HOLD_M off its chord picks no flank, but it is 2-D: with a
    hold to spare its crest vertex, 20 mm from both ends, is held. A short arc's crest within FLANK_SEP_M of its start
    is not (the mini-triskele remaining arc keeps [far])."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    arc = {"id": "s0001", "op": "stroke",
           "points_m": [[-0.020, 0.0], [-0.010, 0.003], [0.0, 0.004], [0.010, 0.003], [0.020, 0.0]]}
    start = np.array([-0.020, 0.0])
    for holds in (3, 4, 5):
        ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": holds}
        extras = ex._initial_holds({"ops": [arc]}, arc, start)
        assert len(extras) == 2 and np.allclose(extras[0], [0.020, 0.0]) and np.allclose(extras[1], [0.0, 0.004])
    ex.stack["page"]["surface"]["warmup_holds"] = 2   # legacy: the far hold alone
    assert len(ex._initial_holds({"ops": [arc]}, arc, start)) == 1
    ex.stack["page"]["surface"]["warmup_holds"] = 5
    short = {"id": "s0002", "op": "stroke", "points_m": [[0.0, 0.0], [0.0055, 0.0042], [0.011, 0.0], [0.0055, -0.0031]]}
    res = ex._initial_holds({"ops": [short]}, short, np.array([0.0, 0.0]))
    assert len(res) == 1 and np.allclose(res[0], [0.011, 0.0])


def test_wide_body_flank_hold_clamps_to_clear_box_and_skips_if_too_narrow(setup, monkeypatch):
    """Flanking hold requires the clipped offset to put the shadowed midpoint strictly beyond CORE_M + end_radius_m
    in the nominal sampling annulus; skips when box clipping falls inside the blind core, lazy-loads sensing.ready,
    and accepts clipping within the annulus."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 4}
    ex.stack["page"]["height"] = {"gauge": "use"}
    loaded = []

    class LazySensing:
        wrist = "real"
        cal = None

        def ready(self, arm):
            loaded.append(arm)
            self.cal = {"end_radius_m": 0.025}
            return True

    ex._sensing = LazySensing()

    # 1. Axial Y stroke along x = 0 on 56 x 71 mm clear box: clipped reach 23.0 mm <= CORE_M + 25 mm (33.0 mm),
    #    putting the entire stroke inside the blind core -> lazy-loads ready() and skips cleanly.
    ex.stack["page"]["clear_m"] = [0.056, 0.071]
    axial = {"id": "s0001", "op": "stroke", "points_m": [[0.0, -0.020], [0.0, 0.020]]}
    extras = ex._initial_holds({"page": {"clear_m": [0.056, 0.071]}, "ops": [axial]},
                               axial, np.array([0.0, -0.020]))
    assert loaded == [ex.arm]
    assert len(extras) == 1 and np.allclose(extras[0], [0.0, 0.020])

    # 2. Exact blind-core boundary (clear_x = 76 mm -> half - 5 mm = 33.0 mm == CORE_M + 25 mm): still skips.
    ex.stack["page"]["clear_m"] = [0.076, 0.071]
    edge = ex._initial_holds({"page": {"clear_m": [0.076, 0.071]}, "ops": [axial]},
                             axial, np.array([0.0, -0.020]))
    assert len(edge) == 1 and np.allclose(edge[0], [0.0, 0.020])

    # 3. 60 mm X stroke on 100 x 30 mm clear page (half_y = 10 mm <= 33 mm): skips cleanly.
    ex.stack["page"]["clear_m"] = [0.100, 0.030]
    wide_x = {"id": "s0001", "op": "stroke", "points_m": [[-0.030, 0.0], [0.030, 0.0]]}
    shallow = ex._initial_holds({"page": {"clear_m": [0.100, 0.030]}, "ops": [wide_x]},
                                 wide_x, np.array([-0.030, 0.0]))
    assert len(shallow) == 1 and np.allclose(shallow[0], [0.030, 0.0])

    # 4. Positive clipped-within-annulus case: clear_x = 82 mm -> half - 5 mm = 36.0 mm in (33.0, 38.0] mm annulus.
    ex.stack["page"]["clear_m"] = [0.082, 0.071]
    clipped = ex._initial_holds({"page": {"clear_m": [0.082, 0.071]}, "ops": [axial]},
                                axial, np.array([0.0, -0.020]))
    assert len(clipped) == 2
    assert np.allclose(clipped[0], [0.0, 0.020])
    assert abs(clipped[1][0]) == pytest.approx(0.036, abs=1e-4) and abs(clipped[1][1]) < 1e-6

    # 5. Smaller wide end (7.7 mm -> core 15.7 mm, target 20.7 mm) clipped inside annulus at 19.0 mm.
    ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": 0.0077}, ready=lambda arm: True)
    ex.stack["page"]["clear_m"] = [0.048, 0.071]
    small_clip = ex._initial_holds({"page": {"clear_m": [0.048, 0.071]}, "ops": [axial]},
                                   axial, np.array([0.0, -0.020]))
    assert len(small_clip) == 2
    assert abs(small_clip[1][0]) == pytest.approx(0.019, abs=1e-4) and abs(small_clip[1][1]) < 1e-6


def test_wide_body_flank_hold_respects_installed_clear_m_and_retry_inset(setup, monkeypatch):
    """Mismatched program vs installed clear_m (accepted by drawrun.check_program) intersects both extents with
    installed geometry authoritative; selected centre and _gauge_point +-4 mm X retries stay within both clear areas
    and respect any larger configured hold inset. Missing or malformed extents skip cleanly."""
    import copy

    from tatbot_session import drawrun

    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 4}
    ex.stack["page"]["height"] = {"gauge": "use"}
    ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": 0.025}, ready=lambda arm: True)

    repo = Path(__file__).resolve().parents[3]
    template_path = repo / "python/tatbot_contour/programs/forearm-braun-pl7-18mm.json"
    if not template_path.exists():
        pytest.skip("the contour programs are not in this checkout")
    template = json.loads(template_path.read_text())
    stroke = copy.deepcopy(next(o for o in template["ops"] if o["op"] == "stroke"))
    stroke["id"] = "s0001"
    stroke["points_m"] = [[0.0, -0.010], [0.0, 0.010]]
    prog = copy.deepcopy(template)
    prog["page"] = {"kind": "constellation", "size_m": [0.120, 0.120], "clear_m": [0.100, 0.100]}
    prog["ops"] = [copy.deepcopy(next(o for o in template["ops"] if o["op"] == "tool_change")), stroke]

    # 1. Program 100 x 100 mm clear on smaller 45 x 89 mm installed clear: drawrun accepts the program, and the
    #    flank selector bounds by installed 45 mm (half 17.5 mm <= 33 mm) -> skips rather than emitting (-38, 0) mm.
    ex.stack["page"]["size_m"] = [0.065, 0.109]
    ex.stack["page"]["clear_m"] = [0.045, 0.089]
    assert drawrun.check_program(prog, ex.stack, ["xarm"]) is None
    extras = ex._initial_holds(prog, stroke, np.array([0.0, -0.010]))
    assert len(extras) == 1 and np.allclose(extras[0], [0.0, 0.010])

    # 2. Accepted mismatched print where clipped flank IS inside annulus (installed 82 x 89 mm vs program 100 x 100 mm):
    #    check default inset, smaller configured inset (2.5 mm, still >= 4 mm X retry), and larger inset (7 mm).
    ex.stack["page"]["size_m"] = [0.100, 0.109]
    ex.stack["page"]["clear_m"] = [0.082, 0.089]
    assert drawrun.check_program(prog, ex.stack, ["xarm"]) is None
    for cfg_inset, expected_x in ((None, 0.036), (0.0025, 0.036), (0.007, 0.034)):
        if cfg_inset is None:
            ex.stack["page"].pop("inset_m", None)
        else:
            ex.stack["page"]["inset_m"] = cfg_inset
        res = ex._initial_holds(prog, stroke, np.array([0.0, -0.010]))
        assert len(res) == 2
        flank = res[1]
        assert abs(flank[0]) == pytest.approx(expected_x, abs=1e-4) and abs(flank[1]) < 1e-6
        for step in ex.GAUGE_STEPS_M:
            retry_x = abs(float(flank[0]) + step)
            assert retry_x <= ex.stack["page"]["clear_m"][0] * 0.5 + 1e-9
            assert retry_x <= prog["page"]["clear_m"][0] * 0.5 + 1e-9
        assert abs(float(flank[1])) <= min(ex.stack["page"]["clear_m"][1], prog["page"]["clear_m"][1]) * 0.5 + 1e-9

    # 3. Missing or malformed installed/program clear_m or inset_m skips cleanly without raising.
    ex.stack["page"].pop("inset_m", None)
    for bad_clear in (None, 0.082, [0.082], [0.082, 0.089, 0.010], [float("inf"), 0.089], ["bad", 0.089], [True, 0.089]):
        ex.stack["page"]["clear_m"] = bad_clear
        res = ex._initial_holds(prog, stroke, np.array([0.0, -0.010]))
        assert len(res) == 1 and np.allclose(res[0], [0.0, 0.010])
    ex.stack["page"]["clear_m"] = [0.082, 0.089]
    for bad_inset in (-0.001, float("nan"), "bad", True):
        ex.stack["page"]["inset_m"] = bad_inset
        res = ex._initial_holds(prog, stroke, np.array([0.0, -0.010]))
        assert len(res) == 1 and np.allclose(res[0], [0.0, 0.010])


def test_initial_holds_resume_blocks_1d_flank_on_2d_program_and_keeps_legacy_far(setup, monkeypatch):
    """On a last-op resume with a collinear non-degenerate remaining tail, any full-program spread >= COLLINEAR_HOLD_M
    (1.5, 3, 5 mm) blocks synthetic 1D flank holds even when remaining and full selections tie on extra count, while
    an equal-count genuinely 1D longer-full-chord resume preserves the legacy remaining-far coordinate."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 4}
    ex.stack["page"]["height"] = {"gauge": "use"}
    ex.stack["page"]["clear_m"] = [0.100, 0.100]
    ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": 0.025}, ready=lambda arm: True)

    tail = {"id": "s0002", "op": "stroke", "points_m": [[0.0, 0.0], [0.012, 0.0]]}

    # 1. Non-degenerate tail + earlier stroke with full spread 1.5, 3.0, 5.0 mm: exact legacy [(12, 0)] mm, no flank.
    for spread_m in (0.0015, 0.003, 0.005):
        earlier = {"id": "s0001", "op": "stroke", "points_m": [[-0.020, 0.0], [-0.010, spread_m]]}
        prog = {"page": {"clear_m": [0.100, 0.100]}, "ops": [earlier, tail]}
        res = ex._initial_holds(prog, tail, np.array([0.0, 0.0]))
        assert len(res) == 1 and np.allclose(res[0], [0.012, 0.0])

    # 2. Equal-count, longer-full-chord genuinely 1D case (spread = 0): preserves legacy remaining-far (+12, 0) mm
    #    (not full-far -20 mm), centres the wide-body flank on (+6, 0) mm, and leaves needle exact legacy [(+12, 0)].
    earlier_1d = {"id": "s0001", "op": "stroke", "points_m": [[-0.020, 0.0], [-0.010, 0.0]]}
    prog_1d = {"page": {"clear_m": [0.100, 0.100]}, "ops": [earlier_1d, tail]}
    wide_res = ex._initial_holds(prog_1d, tail, np.array([0.0, 0.0]))
    assert len(wide_res) == 2
    assert np.allclose(wide_res[0], [0.012, 0.0])
    assert np.allclose(wide_res[1][0], 0.006, atol=1e-6) and abs(wide_res[1][1]) == pytest.approx(0.038, abs=1e-4)

    ex._sensing = SimpleNamespace(wrist="real", cal={}, ready=lambda arm: True)
    needle_res = ex._initial_holds(prog_1d, tail, np.array([0.0, 0.0]))
    assert len(needle_res) == 1 and np.allclose(needle_res[0], [0.012, 0.0])


def test_wide_body_flank_hold_rejects_malformed_numbers_extents_and_null_program_clear(setup, monkeypatch):
    """Malformed numeric scalars (overflowing ints, numeric strings, complex values, Python/NumPy booleans, object
    arrays) and explicit program clear_m: null skip optional flank synthesis cleanly without raising, while omitted
    program clear_m preserves the installed-only fallback."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 4}
    ex.stack["page"]["height"] = {"gauge": "use"}
    ex.stack["page"]["clear_m"] = [0.082, 0.089]
    ex.stack["page"].pop("inset_m", None)
    ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": 0.025}, ready=lambda arm: True)

    stroke = {"id": "s0001", "op": "stroke", "points_m": [[0.0, -0.010], [0.0, 0.010]]}
    prog = {"page": {"clear_m": [0.100, 0.100]}, "ops": [stroke]}
    start = np.array([0.0, -0.010])

    # Baseline sanity: valid geometry produces [far, flank].
    valid = ex._initial_holds(prog, stroke, start)
    assert len(valid) == 2 and np.allclose(valid[0], [0.0, 0.010])

    # 1. Overflowing, boolean, string, and complex inset_m skip without raising.
    for bad_inset in (10**400, np.bool_(True), "0.005", 0.005 + 0j, float("inf")):
        ex.stack["page"]["inset_m"] = bad_inset
        res = ex._initial_holds(prog, stroke, start)
        assert len(res) == 1 and np.allclose(res[0], [0.0, 0.010])
    ex.stack["page"].pop("inset_m", None)

    # 2. Overflowing, boolean, string, and complex end_radius_m skip without raising.
    for bad_radius in (10**400, np.bool_(True), "0.025", 0.025 + 0j, np.complex128(0.025 + 0j)):
        ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": bad_radius}, ready=lambda arm: True)
        res = ex._initial_holds(prog, stroke, start)
        assert len(res) == 1 and np.allclose(res[0], [0.0, 0.010])
    ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": 0.025}, ready=lambda arm: True)

    # 3. Mixed-boolean, object-array, numeric-string, complex, and overflowing clear_m skip without raising.
    bad_extents = (
        [10**400, 0.089],
        np.array([10**400, 0.089], dtype=object),
        np.array([True, 0.089], dtype=object),
        [np.bool_(True), 0.089],
        np.array([np.bool_(True), 0.089], dtype=object),
        ["0.082", "0.089"],
        np.array(["0.082", "0.089"]),
        [0.082 + 0j, 0.089],
        np.array([0.082 + 1j, 0.089]),
    )
    for bad_clear in bad_extents:
        ex.stack["page"]["clear_m"] = bad_clear
        res = ex._initial_holds(prog, stroke, start)
        assert len(res) == 1 and np.allclose(res[0], [0.0, 0.010])
    ex.stack["page"]["clear_m"] = [0.082, 0.089]
    for bad_clear in bad_extents:
        res = ex._initial_holds({"page": {"clear_m": bad_clear}, "ops": [stroke]}, stroke, start)
        assert len(res) == 1 and np.allclose(res[0], [0.0, 0.010])

    # 4. Explicit {"clear_m": None} skips optional flank; omitted clear_m uses installed clear_m.
    null_clear_res = ex._initial_holds({"page": {"clear_m": None}, "ops": [stroke]}, stroke, start)
    assert len(null_clear_res) == 1 and np.allclose(null_clear_res[0], [0.0, 0.010])
    for omitted_prog in ({"page": {}, "ops": [stroke]}, {"page": None, "ops": [stroke]}, {"ops": [stroke]}):
        omitted_res = ex._initial_holds(omitted_prog, stroke, start)
        assert len(omitted_res) == 2 and np.allclose(omitted_res[0], [0.0, 0.010])

    # 5. Valid NumPy real scalars/arrays remain accepted.
    ex.stack["page"]["clear_m"] = np.array([0.082, 0.089], dtype=np.float32)
    ex.stack["page"]["inset_m"] = np.float64(0.005)
    ex._sensing = SimpleNamespace(wrist="real", cal={"end_radius_m": np.float64(0.025)}, ready=lambda arm: True)
    np_res = ex._initial_holds({"page": {"clear_m": np.array([0.100, 0.100], dtype=np.float64)}, "ops": [stroke]},
                               stroke, start)
    assert len(np_res) == 2 and np.allclose(np_res[0], [0.0, 0.010])


@pytest.mark.parametrize("mode", ["off", "check"])
def test_wide_body_flank_hold_does_not_touch_sensing_when_gauge_not_use(setup, monkeypatch, mode):
    """When page.height.gauge is 'off' or 'check', _initial_holds must return the legacy far point without
    accessing self.sensing or constructing the sensing backend."""
    from tatbot_session import gauge

    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"] = {"mode": "fitted", "warmup_holds": 4}
    ex.stack["page"]["height"] = {"gauge": mode}
    ex.stack["page"]["clear_m"] = [0.082, 0.089]
    ex._sensing = None
    ex._stack_sensing = None

    stroke = {"id": "s0001", "op": "stroke", "points_m": [[0.0, -0.010], [0.0, 0.010]]}
    prog = {"page": {"clear_m": [0.100, 0.100]}, "ops": [stroke]}
    start = np.array([0.0, -0.010])

    def fail_factory(*_args, **_kwargs):
        raise AssertionError("gauge.sensing factory must not be invoked when gauge mode is not 'use'")

    monkeypatch.setattr(gauge, "sensing", fail_factory)
    res_factory = ex._initial_holds(prog, stroke, start)
    assert len(res_factory) == 1 and np.allclose(res_factory[0], [0.0, 0.010])

    class GuardedExecutor(type(ex)):
        @property
        def sensing(self):
            raise AssertionError("self.sensing property must not be accessed when gauge mode is not 'use'")

    ex.__class__ = GuardedExecutor
    res_prop = ex._initial_holds(prog, stroke, start)
    assert len(res_prop) == 1 and np.allclose(res_prop[0], [0.0, 0.010])


@pytest.mark.parametrize("seen, reacquired", [
    ({"markers": 5, "gap_m": -0.0005, "off_m": 0.0012}, False),
    ({"markers": 4, "gap_m": -0.0080, "off_m": 0.0010}, True),
    ({"markers": 4, "gap_m": 0.0060, "off_m": 0.0010}, True),
    ({"markers": 4, "gap_m": 0.0002, "off_m": 0.0080}, True),
    (None, True),
])
def test_a_look_with_no_skin_uses_markers_to_confirm_or_reacquire(setup, monkeypatch, seen, reacquired):
    """When the elevated look's curved gauge ring drops out over dark ink, agreeing constellation markers in that same
    frame confirm the page within the height and lateral stops instead of wiping the filter; out-of-bounds or missing
    markers still trigger _reacquire."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["track"] = {"look_m": 0.015, "stop_m": 0.005}
    done, reads = [], []
    ex.tracker = SimpleNamespace(cam=object(), correcting=False, skin_here=lambda: reads.append(True),
                                 constellation_here=lambda surface: seen)
    monkeypatch.setattr(ex, "surface", _level_surface)
    monkeypatch.setattr(ex, "plan_hover", lambda op, seed, snap, from_arc=0.0, look=0.0: None)
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": done.append(why))
    op = _stroke_at("s0081", 0.0, 0.0)
    ex._look_over({"ops": [op]}, op, 0.0, setup.ledger)
    assert len(reads) == (2 if seen is None else 1)
    assert bool(done) is reacquired
    if not reacquired:
        assert any("5 markers confirm the page" in t for _, _, t in setup.node.events)
    elif seen is None:
        assert "the sheet may have left" in done[0]
    else:
        assert "4 markers sit" in done[0]


def test_wrist_skin_tilt_and_sheet_turn_stop_moves_when_overhead_is_blind(setup, monkeypatch):
    """When the overhead is occluded, a tilted skin still triggers _reacquire at _look_over and _read_moved, and
    _moved_under stops a running stroke on a sheet turn or two consecutive tilted moving frames past SKIN_TILT_RAD."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["track"] = {"look_m": 0.015, "stop_m": 0.005}
    done = []
    ex.tracker = SimpleNamespace(cam=object(), correcting=False, skin_here=lambda: _level_ring(-0.0015),
                                 drawing={}, drawing_tilt={})
    monkeypatch.setattr(ex, "surface", _level_surface)
    monkeypatch.setattr(ex, "plan_hover", lambda op, seed, snap, from_arc=0.0, look=0.0: None)
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    monkeypatch.setattr(ex_mod.curved, "skin_tilt", lambda surface, skin: np.radians(25.0))
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": done.append(why))
    op = _stroke_at("s0031", 0.0, 0.0)
    ex._look_over({"ops": [op]}, op, 0.0, setup.ledger)
    assert len(done) == 1 and "tilted 25.0 deg" in done[0]

    # _read_moved rejects a hold patch tilted against the existing surface before _place_by_holds can refit it.
    ex._patches[2] = np.zeros((60, 3))
    why_hold = ex._read_moved({"touch": 2, "frames": 1, "height_m": 0.010, "point": [0.0, 0.0, 0.0]}, 0.010)
    assert "tilted 25.0 deg" in why_hold

    # _moved_under stops on a tilted moving frame or on a sheet turn past MOVED_RAD.
    stub = StubTracker([0.0, 0.0])
    ex.tracker = stub
    ex._chain_snap = stub.snapshot()
    ex._skin_level = (-np.inf, 0.0)
    captured = ex.clock.now() - 1.0
    stub.drawing_tilt = {op["id"]: (captured, np.radians(2.0))}
    assert ex._moved_under(op, 0.0) is None
    assert ex._skin_level == (captured, np.radians(2.0))
    stub.drawing_tilt = {op["id"]: (ex.clock.now(), np.radians(25.0))}
    assert "tilted 25.0 deg" in (ex._moved_under(op, 0.0) or "")
    stub.drawing_tilt = {}
    c, s = np.cos(np.radians(6.5)), np.sin(np.radians(6.5))
    ex._chain_snap.sheet = lambda: np.eye(3)
    turned = stub.snapshot()
    turned.sheet = lambda: np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    monkeypatch.setattr(stub, "snapshot", lambda: turned)
    assert "turned 6.5 deg" in (ex._moved_under(op, 0.0) or "")


def test_reacquires_with_tilt_reason_when_same_frame_also_shifts_correction(setup, monkeypatch):
    import copy

    from tatbot_session import track

    ex, io = setup.ex, setup.io
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    ex.tracker = stub = StubTracker([0.001, 0])
    stub.field.sigma = 0.004
    stub.drawing, stub.drawing_tilt = {}, {}
    setup_reasons = []
    setup_page = ex.setup_page

    def page_with_hold(*args):
        setup_page(*args)
        ex.page_record["touches"] = [{"xy": [0., 0.]}]  # this whole stroke is within the existing hold

    monkeypatch.setattr(ex, "setup_page", page_with_hold)
    monkeypatch.setattr(ex, "_curved", lambda: True)

    def reacquire(program, ledger, why, op_id=""):
        setup_reasons.append(why)
        stub.drawing_tilt.clear()  # the fresh tracker starts empty

    monkeypatch.setattr(ex, "_reacquire", reacquire)

    def frame():
        t = ex.clock.now()
        # Same drain publishes both the filter correction and the tilt of this frame.
        stub.field.samples.append((t, np.zeros(2), np.array([0.009, 0])))
        track.Tracker._say(stub, {"moving": True, "skin_tilt_rad": np.radians(25)}, "", LINE["id"], t)

    io.at_tick[3] = frame
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger) == "complete"
    events = [(r["event"], r.get("reason", "")) for r in setup.ledger.rows()]
    assert any("tilted 25.0 deg" in reason for reason in setup_reasons), events


def test_dip_resume_sees_delayed_tilt_from_interrupted_stroke(drawing, monkeypatch):
    import copy

    from tatbot_session import track

    ex, io = drawing.ex, drawing.io
    ex.stack = copy.deepcopy(ex.stack)
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    stub = StubTracker([0., 0.])
    stub.drawing, stub.drawing_tilt = {}, {}
    monkeypatch.setattr(track.Tracker, "start", lambda *a, **k: stub)
    setup_page = ex.setup_page

    def page_with_hold(*args):
        setup_page(*args)
        ex.page_record["touches"] = [{"xy": [0., 0.]}]
        monkeypatch.setattr(ex, "_curved", lambda: True)

    monkeypatch.setattr(ex, "setup_page", page_with_hold)
    observed = []
    dip_capture = []
    snapshot = stub.snapshot

    def drain_at_snapshot():
        if dip_capture and drawing.dips == ["d1", "s2"]:
            track.Tracker._say(stub, {"moving": True, "skin_tilt_rad": np.radians(25)}, "", "s2", dip_capture.pop())
        return snapshot()

    monkeypatch.setattr(stub, "snapshot", drain_at_snapshot)

    def capture_and_dip():
        dip_capture.append(ex.clock.now())
        ex.on_key("dip")

    def reacquire(program, ledger, why, op_id=""):
        observed.append(why)
        stub.drawing_tilt.clear()

    monkeypatch.setattr(ex, "_reacquire", reacquire)
    io.at_tick[3] = capture_and_dip
    program = _program({"op": "tool_change", "id": "t0", "resource_id": "red", "initial": True},
                       _dip("d1", "red", "initial"), _stroke("s2", "red"),
                       resources=[_resource("red", "red", dip=True)])
    assert ex.draw(program, drawing.ledger, touch=False) == "complete"
    assert drawing.dips == ["d1", "s2"] and not dip_capture
    assert any("tilted 25.0 deg" in why for why in observed), _dip_rows(drawing.ledger, "s2")


@pytest.mark.parametrize("phase", ["draw", "descend", "settle"])
def test_press_mode_records_no_skin_tilt_step_on_line_or_while_landing(setup, phase):
    """A pressed pen's skin tilt is no rigid move: a rigid-sized step while it draws, descends or settles leaves
    drawing_tilt_step empty, while the riding pen's same step is recorded."""
    from tatbot_session import track
    from tatbot_session.ports import Phase

    code = {"draw": Phase.PHASE_DRAW, "descend": Phase.PHASE_DESCEND, "settle": Phase.PHASE_SETTLE}[phase]
    steps = {}
    for mode in ("press", "ride"):
        ex = SimpleNamespace(motion={**MOTION, "pen": {**MOTION["pen"], "mode": mode}},
                             SKIN_TILT_RAD=np.radians(20.0), SKIN_TILT_STEP_RAD=np.radians(4.0), MOVED_RAD=np.radians(5.0))
        tracker = SimpleNamespace(ex=ex, drawing={}, drawing_tilt={}, drawing_tilt_step={}, _tilt_prev={}, stroke_s=0.5)
        for t, degrees in ((20.0, 1.8), (20.5, 7.7)):
            slope = [float(np.tan(np.radians(degrees))), 0.0]
            track.Tracker._say(tracker, {"moving": True, "phase": code, "skin_tilt_rad": np.radians(degrees),
                                         "skin_slope": slope}, "", LINE["id"], t)
        steps[mode] = tracker.drawing_tilt_step
    assert steps["press"] == {} and LINE["id"] in steps["ride"]


def test_say_without_an_executor_still_tracks_the_tilt():
    """A tracker stand-in with no `ex` (StubTracker) reads no pen mode: a stroke's first tilt is kept and fed to the
    step check rather than failing on the missing executor."""
    from tatbot_session import track

    tracker = SimpleNamespace(drawing={}, drawing_tilt={}, drawing_tilt_step={}, _tilt_prev={}, stroke_s=0.5)
    track.Tracker._say(tracker, {"moving": True, "skin_tilt_rad": np.radians(7.7)}, "", LINE["id"], 20.0)
    assert tracker.drawing_tilt[LINE["id"]] == (20.0, np.radians(7.7))
    assert tracker._tilt_prev[LINE["id"]][:2] == (20.0, np.radians(7.7))


def test_a_level_fit_in_the_same_drain_keeps_an_unhandled_hard_tilt(setup):
    from tatbot_session import track

    ex = setup.ex
    tracker = SimpleNamespace(ex=ex, drawing={}, drawing_tilt={})
    for t, degrees in [(8.0, 25.0), (8.5, 0.4)]:
        track.Tracker._say(tracker, {"moving": True, "skin_tilt_rad": np.radians(degrees)}, "", LINE["id"], t)
    assert tracker.drawing_tilt[LINE["id"]] == (8.0, np.radians(25.0))


def test_rewound_clock_cannot_veto_post_jump_overhead_tilt(setup):
    ex = setup.ex
    _hovering(ex)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.tracker = stub = StubTracker([0, 0])
    ex._chain_snap = stub.snapshot()
    ex.camera = ex.overhead = np.eye(4)
    ex.marks, ex._printed = _tile_seen()
    ex.overhead_at, ex.inked_at, ex._hover_at = 0.0, 2.0, 3.0
    ex.clock = Ticking(20.0)
    stub.drawing_tilt = {LINE["id"]: (20., np.radians(0.4))}
    ex._moved_under(LINE, 0.)
    ex.clock = Ticking(12.0)
    rolled = _tile_seen(tilt=(0.12, 0.0))[0]
    setup.node.marks = [(10., rolled), (11., rolled), (12., rolled)]
    stub.drawing_tilt[LINE["id"]] = (11.5, np.radians(8.0))
    assert "tilted" in (ex._moved_under(LINE, 0.) or ""), ex._skin_level


def test_future_level_fit_cannot_displace_a_valid_current_reading(setup):
    ex = setup.ex
    ex.clock = Ticking(12.0)
    ex.tracker = StubTracker([0, 0])
    ex._chain_snap = ex.tracker.snapshot()
    ex.tracker.drawing_tilt = {LINE["id"]: (20., np.radians(0.4))}
    ex._skin_level = (20., np.radians(0.4))
    assert not ex._wrist_level(10.)
    ex._moved_turn(ex._chain_snap, LINE["id"])
    ex.clock = Ticking(20.)
    assert not ex._wrist_level(19.)  # catching up cannot renew the veto between checks
    ex.clock = Ticking(12.)
    ex._skin_level = (11., np.radians(0.4))
    ex._moved_turn(ex._chain_snap, LINE["id"])
    assert ex._skin_level == (11., np.radians(0.4))
    ex._skin_level = (20., np.radians(0.4))
    ex.tracker.drawing_tilt[LINE["id"]] = (11.5, np.radians(0.4))
    ex._moved_turn(ex._chain_snap, LINE["id"])
    assert ex._skin_level == (11.5, np.radians(0.4))
    assert ex._wrist_level(11.5)


def test_delayed_nonlevel_read_does_not_mask_main_stop(setup):
    ex = setup.ex
    _hovering(ex)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.tracker = stub = StubTracker([0, 0])
    ex._chain_snap = stub.snapshot()
    ex.camera = ex.overhead = np.eye(4)
    ex.marks, ex._printed = _tile_seen()
    ex.overhead_at, ex.inked_at, ex._hover_at, ex.clock = 0., 2., 3., Ticking(16.)
    rolled = _tile_seen(tilt=(0.12, 0.))[0]
    setup.node.marks = [(14., rolled), (15., rolled), (16., rolled)]
    ex._skin_level = (16., np.radians(0.4))
    stub.drawing_tilt = {LINE["id"]: (13., np.radians(8.0))}
    assert "tilted" in (ex._moved_under(LINE, 0.) or "")


def test_a_rejected_wrist_vote_stays_retired_when_the_clock_catches_up(setup, monkeypatch):
    ex = _retracking(setup, monkeypatch)
    ex.stack["page"]["track"]["stop_m"] = .005
    ex._chain_snap = ex.tracker.snapshot()
    ex.clock = Ticking(20.)
    ex.tracker.drawing_tilt = {LINE["id"]: (20., np.radians(.4))}
    ex._moved_turn(ex._chain_snap, LINE["id"])
    ex.clock.t = 12.
    assert not ex._wrist_level(10.)
    # The tracker drains another pre-jump fit during the rewind.
    ex.tracker.drawing_tilt[LINE["id"]] = (19.5, np.radians(.4))
    ex._moved_turn(ex._chain_snap, LINE["id"])
    ex.clock.t = 20.
    _read(setup.node, 18, 21, tilt=(.12, 0.))
    assert "tilted" in (ex._moved_under(LINE, 0.) or "")


def test_stale_stroke_tilt_never_overwrites_newer_skin_level(setup):
    """An older moving-frame capture time in drawing_tilt must not overwrite a newer _skin_level reading."""
    ex, node = setup.ex, setup.node
    stub = StubTracker([0.0, 0.0])
    ex.tracker = stub
    ex._chain_snap = stub.snapshot()
    _hovering(ex)
    ex.stack["hardware"] = "real"
    ex.stack["page"]["track"].update(mode="correct", stop_m=0.005)
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    tilted = _tile_seen(tilt=(0.12, 0.0))[0]
    ex.marks, ex.overhead_at, ex.inked_at, ex._hover_at, ex.clock = still, 0.0, 10.0, 13.0, Ticking(16.0)
    node.marks = [(14.0, tilted), (15.0, tilted), (16.0, tilted)]

    # Safety: an older level moving reading must not overwrite a newer tilted reading and falsely veto the overhead.
    ex._skin_level = (15.0, np.radians(8.0))
    stub.drawing_tilt = {LINE["id"]: (14.5, np.radians(0.4))}
    assert "tilted" in (ex._moved_under(LINE, 0.0) or "")
    assert ex._skin_level == (15.0, np.radians(8.0))

    # Still print: a stale moving reading from before a pause must not overwrite a newer level hover reading.
    ex._skin_level = (15.0, np.radians(0.4))
    stub.drawing_tilt = {LINE["id"]: (10.2, np.radians(0.4))}
    assert ex._moved_under(LINE, 0.0) is None
    assert ex._skin_level == (15.0, np.radians(0.4))


def test_a_curved_stroke_looks_before_its_hold_and_its_hover(setup, monkeypatch):
    """One stop per stroke, coming down: the look first, then the hold when one is due, then the hover."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    order = []
    for name in ("refresh_page", "_off_plan", "_off_clear", "_watch_sheet"):
        monkeypatch.setattr(ex, name, lambda *a, **k: None)
    monkeypatch.setattr(ex, "_look_over", lambda *a, **k: order.append("look"))
    monkeypatch.setattr(ex, "_stroke_hold", lambda *a, **k: order.append("hold"))
    monkeypatch.setattr(ex, "_hover_stop", lambda *a, **k: order.append("hover"))
    op = _stroke_at("s0002", 0.0, 0.0)
    ex._over_start({"ops": [op]}, op, 0, 0.0, setup.ledger, judge=False)
    assert order == ["look", "hold", "hover"]


def test_high_look_confirms_under_power_off_and_reacquires_before_descent(setup, monkeypatch):
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.machine = Switch()
    ex.machine.set(True)
    ex.stack["page"]["track"] = {"look_m": .015}
    ex.clock = Ticking(100.)
    samples, reasons = [], []
    gaps = iter([.0022, .0045])

    def read():
        samples.append((ex.clock.now(), ex.machine.on))
        return _level_ring(next(gaps))

    ex.tracker = SimpleNamespace(cam=object(), correcting=False, skin_here=read)
    monkeypatch.setattr(ex, "surface", _level_surface)
    monkeypatch.setattr(ex, "move", lambda *args: None)
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id: reasons.append(why))
    ex._look_over({"ops": [LINE]}, LINE, 0., setup.ledger)
    assert len(samples) == 2 and samples[1] == (100. + ex.LOOK_CONFIRM_S, False)
    assert len(reasons) == 1 and "4.50 mm over" in reasons[0]


def test_a_look_in_the_warning_band_confirms_a_rising_skin_before_descending(setup, monkeypatch):
    """When _look_over reads skin between skin_m (2 mm) and skin_stop_m (2.5 mm), it pauses LOOK_CONFIRM_S and
    reads again so an actively rising skin is caught before descending; a still skin below skin_m reads once."""
    ex = setup.ex
    cfg = {"skin_m": 0.002, "skin_stop_m": 0.0025}
    sleeps, gaps = [], iter([0.0002, 0.0022, 0.0045, 0.0022, 0.0022])
    ex.tracker = SimpleNamespace(skin_here=lambda: _level_ring(next(gaps)))
    monkeypatch.setattr(ex, "surface", _level_surface)
    monkeypatch.setattr(ex, "_skin_tilted", lambda skin: "")
    monkeypatch.setattr(ex.clock, "sleep", lambda dt: sleeps.append(dt))
    assert ex._look_skin(cfg) == (pytest.approx(0.0002), "") and not sleeps
    assert ex._look_skin(cfg) == (pytest.approx(0.0045), "") and sleeps == [ex.LOOK_CONFIRM_S]
    assert ex._look_skin(cfg) == (pytest.approx(0.0022), "") and len(sleeps) == 2


def test_a_jump_at_the_hover_is_measured_again_from_a_second_view(setup):
    ex, io = setup.ex, setup.io
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.tracker.verdicts = ["held", "moved"]
    far = {**LINE, "points_m": [[0.01, 0.0], [0.03, 0.0]]}
    io.script = [("ok", 1, {}, None), ("ok", 1, {}, None), ("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [far]}, setup.ledger, touch=False) == "complete"
    assert [h[0] for h in ex.tracker.hovers] == ["s0000-hover", "s0000-hover2"]
    assert np.allclose(ex.tracker.hovers[1][2], [0.005, 0.0])            # 5 mm toward the page centre
    assert np.allclose(setup.hovers[1]["start"], [0.005, 0.0])


def _slid_unread(setup, verdicts, slide_m, turn_deg=0.0):
    """Hover stops correcting on the real arm, the field carrying 4 mm on its setup's 1 mm, the hover's verdicts
    scripted, and the overhead's three newest poses since setup slid slide_m in y and turned turn_deg (under the
    reach: no set-up)."""
    ex, node = setup.ex, setup.node
    ex.tracker = StubTracker([0.001, 0.0])
    ex.tracker.field.samples.append((time.monotonic(), np.zeros(2), np.array([0.004, 0.0])))
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.stack["page"]["surface"] = {"follow_m": 0.0015}
    ex._steady_overhead = lambda: ex.overhead
    ex.tracker.verdicts = list(verdicts)
    slid, turn = np.eye(4), np.radians(turn_deg)
    slid[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    slid[1, 3] = slide_m
    node.measured = [(time.monotonic() + 1.0, slid)] * 3
    return slid


def test_a_hover_reading_the_field_did_not_take_lets_the_overheads_slide_move_the_page(setup, monkeypatch):
    """2026-10-08: an untaped half-skin slid ~14 mm under five 1011RL strokes. The overhead measured it, the wrist
    read the inked print 4-9 mm off it and every reading was refused or held, and the field kept its 2 mm. Now the
    overhead's slide moves the page, and the field starts again from the setup's holds: its later samples carry the
    slide the page now follows."""
    ex, io, node = setup.ex, setup.io, setup.node
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    slid = _slid_unread(setup, [None, None], 0.005)                     # the hover and its second view
    io.script = [("ok", 1, {}, None), ("ok", 1, {}, None), ("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    pages = [row for row in setup.ledger.rows() if row.get("event") == "page"]
    assert len(pages) == 1 and pages[0]["page"]["followed"]
    assert np.allclose(ex.page_overhead(), slid)
    assert ex.tracker.restarts == 1
    assert np.allclose(setup.calls[0]["points"], np.asarray(LINE["points_m"]) - [0.001, 0.0])   # the setup's 1 mm
    assert any("the page follows it; the wrist's reading at the hover was not taken" in text
               for _, _, text in node.events)


@pytest.mark.parametrize("verdicts, follows", [(["added"], False), (["held", "moved"], False)])
def test_a_jump_no_second_view_confirmed_lets_the_overhead_move_the_page_and_a_taken_reading_does_not(
        setup, monkeypatch, verdicts, follows):
    ex, io = setup.ex, setup.io
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    _slid_unread(setup, verdicts, 0.005)
    io.script = [("ok", 1, {}, None)] * len(verdicts) + [("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert len(ex.tracker.hovers) == len(verdicts)
    assert sum(row.get("event") == "page" for row in setup.ledger.rows()) == int(follows) == ex.tracker.restarts


@pytest.mark.parametrize("slide_m, turn_deg", [(0.0008, 0.0), (0.0003, 2.0)])
def test_an_untaken_hover_reading_leaves_the_page_where_the_overhead_sees_the_sheet_still(setup, slide_m, turn_deg):
    """The overhead's noise: under 1.5 mm, and its yaw's 1-2 deg flicker, which follows only past the reach (2.9 deg)
    here; replayed over 32 flat tracked runs, the eight follows it caused moved still pages 0.2-1.4 mm."""
    ex, io = setup.ex, setup.io
    _slid_unread(setup, [None], slide_m, turn_deg)
    io.script = [("ok", 1, {}, None), ("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert not any(row.get("event") == "page" for row in setup.ledger.rows()) and ex.tracker.restarts == 0
    assert np.allclose(setup.calls[0]["points"][0], np.asarray(LINE["points_m"][0]) - [0.004, 0.0], atol=6e-4)


CONT = {"op": "stroke", "id": "s0001", "closed": False, "continues": True, "points_m": [[0.02, 0.0], [0.04, 0.0]]}


def test_no_hover_stop_for_a_stroke_that_joins_its_path_where_the_tip_stands_and_one_for_every_descent(setup):
    """A continuation straight on from its chain joins pen-down (plan_op's own test, tatbot_motion.joins): no hover.
    Every stroke the planner would lower the pen into is measured first: one whose tip stands on the page off its
    start, a continuation 50 mm up after a dip, or one whose page moved 2 mm off the tip."""
    ex, io = setup.ex, setup.io
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    io.script = [("ok", 1, {}, None), ("ok", 10, {}, None), ("ok", 10, {}, None)]
    assert draw_strokes(ex, {"ops": [LINE, CONT]}, setup.ledger, touch=False) == "complete"
    assert [h[0] for h in ex.tracker.hovers] == ["s0000-hover"]       # the chain's continuation joined, unmeasured
    program, ex.tracker.hovers = {"ops": [LINE, CONT]}, []
    for op, q, from_arc, page in ((CONT, [0.02, 0.0, 0.0], 0.0, np.eye(4)),                     # on its start: joins
                                  (CONT, [0.03, 0.0, 0.0], 0.01, np.eye(4)),                    # on its arc: joins
                                  (LINE, [0.0, 0.0, 0.0], 0.0, np.eye(4)),                      # lifts, goes down
                                  (CONT, [0.03, 0.0, 0.05], 0.01, np.eye(4)),                   # back from a dip
                                  (CONT, [0.02, 0.0, 0.0], 0.0, geometry.translation([0.002, 0.0, 0.0]))):   # followed
        io.q, ex.camera = np.array([*q, 0.0, 0.0, 0.0, 0.0]), page
        ex._hover_stop(program, op, from_arc, setup.ledger, 1)
    assert [h[0] for h in ex.tracker.hovers] == ["s0000-hover", "s0001-hover", "s0001-hover"]
    assert np.allclose([h[2] for h in ex.tracker.hovers], [[0.0, 0.0], [0.03, 0.0], [0.02, 0.0]])


@pytest.mark.parametrize("every, hovers", [(30.0, ["s0000-hover"]), (0.0, ["s0000-hover", "s0001-hover"])])
def test_a_stroke_soon_after_a_hover_stop_goes_down_on_that_stops_measurement(setup, monkeypatch, every, hovers):
    """The look and hover stop before every stroke took ~6 s of each ~14 s stroke on a still print (2026-11-21). With
    page.track.hover_every_s a stroke that follows a stroke within that long of the last hover stop has none of its
    own; a stroke that goes on from an arc, follows anything but a stroke, or whose gap the overhead does not vouch
    for, is measured as ever."""
    ex, io = setup.ex, setup.io
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["page"]["track"]["hover_every_s"] = every
    vouched = [True]
    monkeypatch.setattr(ex, "_overhead_vouches", lambda points: vouched[0])
    io.script = [("ok", 1, {}, None), ("ok", 10, {}, UP)] + [("ok", 1, {}, None)] * bool(not every) + [("ok", 10, {}, UP)]
    program = {"ops": [LINE, LINE2]}
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    assert [h[0] for h in ex.tracker.hovers] == hovers
    assert ex._measured_lately(program, LINE2, 1, 0.0) is bool(every)
    assert ex._measured_lately(program, LINE2, 1, 0.005) is False          # going on from its arc
    assert ex._measured_lately({"ops": [{"op": "dip"}, LINE2]}, LINE2, 1, 0.0) is False   # back from the palette
    vouched[0] = False
    assert ex._measured_lately(program, LINE2, 1, 0.0) is False            # the overhead has not read the gap


def test_the_overhead_vouches_for_the_gap_between_strokes_only_by_a_reading_since_the_stroke_that_has_the_sheet_in_place(
        setup):
    """sim2 test_tilt_move (2026-11-22): a fixture rolled 8 deg between two strokes rose under the next one's travel,
    which had no look of its own, and the pen stood 9.74 mm from it. The overhead's newest reading of the print's
    markers since the stroke ended vouches for that gap: none, or one that reads the sheet slid, risen or tilted, and
    the stroke looks for itself."""
    ex, node = setup.ex, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.inked_at, ex.clock = still, 0.0, 100.0, Ticking(101.5)
    points = np.asarray(LINE["points_m"], float)
    node.marks = [(float(t), still) for t in range(80, 100)]
    assert ex._overhead_vouches(points) is False                           # nothing read since the stroke ended
    node.marks.append((101.0, _tile_seen()[0]))
    assert ex._overhead_vouches(points) is True
    for moved in (_tile_seen(dx=0.03)[0], _tile_seen(tilt=(0.15, 0.0))[0], _tile_seen(lift=0.009)[0]):
        node.marks = [*node.marks[:21], (101.2, moved)]
        assert ex._overhead_vouches(points) is False                       # slid, tilted, risen
    ex.marks = None
    assert ex._overhead_vouches(points) is False                           # a print the overhead keeps no markers of


@pytest.mark.parametrize("next_fit", ["added", "failed"])
def test_read_under_stops_immediately_on_moved_verdict(watched, next_fit):
    ex, make = watched
    ex.stack["page"]["surface"] = {"track_correct": True}
    ex.tracker = tracker = make()
    for k in range(6):
        tracker.field.add(k, [0, 0], [0, 0], rms=0.0001, markers=3)
    ex._chain_snap = tracker.snapshot()
    ex.machine = Switch()
    ex.machine.set(True)
    # The last agreeing frame confirms a move. The next fit in the same drain can succeed or raise.
    for k in range(tracker.field.wrist_n - 1):
        _queue(tracker, LINE, 7.0 + 0.5 * k, _fit_read(10))
        tracker.drain()
    _queue(tracker, LINE, 9.0, _fit_read(10))
    if next_fit == "failed":
        _failed_fit(tracker, LINE, 9.5)
    else:
        _queue(tracker, LINE, 9.5, _fit_read(10))
    ex._read_under(LINE, READ_AT, 0, {"moved": 0.9})
    tracker.flush_track_log()
    rows = (ex.run_dir / "track.jsonl").read_text().splitlines()
    expected = ["moved"] if next_fit == "failed" else ["moved", "added"]
    assert [json.loads(row)["field"] for row in rows[-len(expected):]] == expected
    assert "correction at the pen moved" in (ex._stop_why or "")
    assert not ex.machine.on


def test_a_tilt_read_during_descent_stops_before_the_next_periodic_move_check(setup):
    ex = setup.ex
    _hovering(ex)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.tracker = StubTracker([0.0, 0.0])
    ex._chain_snap = ex.tracker.snapshot()
    traj = SimpleNamespace(t=[1.0], arc_m=[0.0])
    state = {"moved": 0.9}   # the correction was checked 100 ms ago, the wrist frame just came back
    ex.tracker.drawing_tilt = {LINE["id"]: (ex.clock.now(), np.radians(2.0))}
    ex._read_under(LINE, traj, 0, state)
    assert ex._stop_why is None
    ex.tracker.drawing_tilt[LINE["id"]] = (ex.clock.now(), np.radians(25.0))
    ex._read_under(LINE, traj, 0, state)
    assert "tilted 25.0 deg" in (ex._stop_why or "")


def test_a_skin_gap_read_while_drawing_stops_before_the_next_periodic_move_check(setup):
    """When a curved sheet leaves or rises under a drawing stroke and the surface under the pen sits past
    skin_stop_under_m or skin_stop_m, _read_under stops on that moving frame without waiting for UNREAD_STOP."""
    ex = setup.ex
    _hovering(ex)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.tracker = StubTracker([0.0, 0.0])
    ex._chain_snap = ex.tracker.snapshot()
    traj = SimpleNamespace(t=[1.0], arc_m=[0.0])
    state = {"moved": 0.9}
    ex.tracker.drawing_gap = {(LINE["id"], 0.): [-0.001]}
    ex._read_under(LINE, traj, 0, state)
    assert ex._stop_why is None
    ex.tracker.drawing_gap.setdefault((LINE["id"], 0.), []).append(-0.020)
    ex._read_under(LINE, traj, 0, state)
    assert "20.0 mm under the field" in (ex._stop_why or "")
    ex._stop_why, state["moved"] = None, 0.9
    ex.tracker.drawing_gap.setdefault((LINE["id"], 0.), []).append(0.004)
    ex._read_under(LINE, traj, 0, state)
    assert "4.0 mm over the field" in (ex._stop_why or "")


def test_a_pen_follows_skin_that_reads_over_the_field_and_never_goes_under_its_plan(setup):
    """page.surface.rigid.skin_follow_m: a person's forearm read up to 4.7 mm over the field under a pressing felt
    marker (ros-draw run 7f77, 2026-12-13) and the pen kept its plan, "too deep". The pen goes up by what the moving
    readings put the skin over the field past the band: two exposures at least, the median of the last three; down
    again no further than its plan; within the trim's limit. An exposure both wrist readers report counts once. The
    next stroke keeps the lift when it starts near where it was read and soon after, and starts on its plan otherwise,
    as every stroke does on a fresh page."""
    ex = setup.ex
    _hovering(ex)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.stack["page"]["surface"] = {"rigid": {"skin_follow_m": 0.001, "skin_stop_m": 0.006, "skin_stop_under_m": 0.006}}
    ex.tracker = StubTracker([0.0, 0.0])
    ex._chain_snap = ex.tracker.snapshot()
    ex.clock = Ticking(100.0)
    traj = SimpleNamespace(t=[1.0], arc_m=[0.0])
    plan, state = SimpleNamespace(info={}), {"moved": 0.9}

    def read(gap_mm, ride=0.0, op=LINE):
        ex.clock.sleep(0.2)
        ex.tracker.drawing_gap = {(op["id"], ride): [gap_mm * 1e-3]}
        ex._read_under(op, traj, 0, state)
        assert ex._stop_why is None
        return round(ex._plan_trim(plan) * 1e3, 2)

    assert read(3.0) == 0.0                    # one reading alone lifts nothing: a frame's glare reads like this
    assert read(3.0004) == 0.0                 # nor told twice: the full read's copy of the depth read's exposure
    assert read(3.2) == 2.0                    # the lower of two, less the band
    assert read(3.6) == 2.2                    # the median of three
    assert read(3.4) == 2.4
    assert read(8.01, ride=0.005) == 2.4       # net of a ride's lift, as the stop judges it: 3.01, the median still 3.4
    assert read(-1.0) == 2.01                  # one low reading: the median of 3.4, 3.01 and -1.0
    assert read(-1.1) == 0.0                   # the skin reads under the field: back on its plan, never under it
    assert read(-3.0) == 0.0
    assert [read(5.8 + 0.01 * k) for k in range(3)][-1] == 4.0   # 4.8 mm past the band: the trim's limit holds 4.0
    ex._trim_cap = 0.001                       # a trim that already goes a millimetre up leaves the follow 3
    assert read(5.9) == 4.0 and round(ex._gap_lift * 1e3, 3) == 3.0
    assert "its pen +3.00 mm over its plan (was +4.00" in ex.node.events[-1][2]
    ex._trim_cap = None

    near, far = {**LINE2, "id": "s0001"}, {**LINE, "id": "s0002", "points_m": [[0.030, 0.0], [0.050, 0.0]]}
    ex.clock.sleep(3.0)
    ex._carry_gap_lift(near, 0.0)              # 10 mm from where it was read, 3 s on: the skin there is the same skin
    assert round(ex._gap_lift * 1e3, 3) == 3.0
    ex._carry_gap_lift(far, 0.0)               # 30 mm away: on its plan until its own readings lift it
    assert ex._gap_lift == 0.0 and ex._gap_reads == [] and read(3.0, op=far) == 0.0
    assert read(3.1, op=far) == 2.0
    ex.clock.sleep(ex.GAP_LIFT_KEEP_S + 1.0)
    ex._carry_gap_lift(far, 0.0)               # the same place, a dip later
    assert ex._gap_lift == 0.0

    assert read(3.0, op=far) == 0.0 and read(3.1, op=far) == 2.0
    ex_mod.state.reset(ex, ex_mod.state.SKIN)  # a page set up again: its field is another
    assert ex._plan_trim(plan) == 0.0
    ex.stack["page"]["surface"]["rigid"]["skin_follow_m"] = 0.0   # the stack's default: the pen keeps its plan
    assert read(3.0, op=far) == 0.0 and read(3.1, op=far) == 0.0


@pytest.mark.parametrize("correction, gaps", [(0., [-.028, .0001]), (.008, [-.028])])
def test_each_drained_depth_breach_turns_off_and_requires_reacquisition(setup, monkeypatch, correction, gaps):
    ex = setup.ex
    _hovering(ex)
    ex.stack["page"]["track"]["stop_m"] = .005
    ex.machine, ex.tracker = Switch(), StubTracker([.001, 0.])
    ex.machine.set(True)
    ex.tracker.field.sigma = .004
    ex._chain_snap = ex.tracker.snapshot()
    ex.tracker.field.samples.append((50., np.zeros(2), np.array([.001 + correction, 0.])))
    ex.tracker.drawing_gap = {(LINE["id"], 0.): gaps}
    monkeypatch.setattr(ex, "_curved", lambda: True)
    seen = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id: seen.append(why))
    ex._read_under(LINE, SimpleNamespace(t=[1.], arc_m=[0.]), 0, {"moved": .9})
    assert not ex.machine.on
    ex._leave_stopped({"ops": [LINE]}, LINE, 0., False, setup.ledger)
    assert len(seen) == 1 and "28.0 mm under" in seen[0]


def test_power_is_off_before_a_lifted_end_waits_for_its_frames(setup):
    ex = setup.ex
    ex.machine, ex.tracker = Switch(), StubTracker([0., 0.])
    ex.machine.set(True)
    powered = []
    ex.tracker.after_lift = lambda op: powered.append(ex.machine.on)
    ex._track_lift({"ops": [LINE, CONT]}, LINE, setup.ledger)
    assert ex.machine.on and not powered
    ex._track_lift({"ops": [LINE, LINE2]}, LINE, setup.ledger)
    assert powered == [False]


@pytest.mark.parametrize("next_op", [CONT, LINE2], ids=["pen-down join", "lifted end"])
def test_late_hard_tilt_stops_on_the_same_page_with_an_in_band_gap(setup, monkeypatch, next_op):
    ex = _retracking(setup, monkeypatch)
    ex.stack["page"]["track"]["stop_m"] = .005
    stub = ex.tracker
    stub.ex, stub.drawing, stub.drawing_tilt, stub.drawing_gap = ex, {}, {}, {}
    stub._grabber, stub._drawn_end, stub.lift_reading, stub._tilt_prev = None, {}, False, {}
    ex._chain_snap = stub.snapshot()
    ex.machine = Switch()
    ex.machine.set(True)
    reasons = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id: reasons.append(why))

    def late_frame(*args, **kwargs):
        ex_mod.track.Tracker._say(stub, {"moving": True, "skin_tilt_rad": np.radians(25.), "skin_gap_m": .0001},
                                  "", LINE["id"], ex.clock.now())

    stub.after_lift = MethodType(ex_mod.track.Tracker.after_lift, stub)
    stub._lift_mode = MethodType(ex_mod.track.Tracker._lift_mode, stub)
    stub._constellation_active = MethodType(ex_mod.track.Tracker._constellation_active, stub)
    stub._wrist_pose_active = MethodType(ex_mod.track.Tracker._wrist_pose_active, stub)
    stub._drain_with_lift_capture = MethodType(ex_mod.track.Tracker._drain_with_lift_capture, stub)
    stub._finish_lift_reading = MethodType(ex_mod.track.Tracker._finish_lift_reading, stub)
    stub.drain = late_frame
    ex._track_lift({"ops": [LINE, next_op]}, LINE, setup.ledger)
    if next_op is CONT:
        assert ex.machine.on
        stub.while_drawing = late_frame
        ex._read_under(CONT, SimpleNamespace(t=[1.], arc_m=[0.]), 0, {"moved": .9})
        reasons.append(ex._stop_why)
    assert len(reasons) == 1 and f"under {LINE['id']} reads tilted 25.0" in (reasons[0] or "")
    assert not [event for event in setup.node.events if event[0] == "error"]
    assert ex.machine.log == [True, False]
    ex._drop_skin()
    assert ex._take_skin_stop() is None


@pytest.mark.parametrize("next_read_fails", [False, True])
def test_a_depth_breach_drained_after_lift_requires_a_fresh_page(setup, monkeypatch, next_read_fails):
    ex = setup.ex
    ex.tracker = StubTracker([0., 0.])
    def after_lift(op):
        ex.tracker.drawing_gap = {(op["id"], 0.): [-.028, .0001]}
        if next_read_fails:
            raise RuntimeError("next wrist capture failed")

    ex.tracker.after_lift = after_lift
    reasons = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id: reasons.append(why))
    ex._track_lift({"ops": [LINE]}, LINE, setup.ledger)
    assert len(reasons) == 1 and "28.0 mm under" in reasons[0]


def test_a_stroke_move_stop_turns_the_machine_off_in_read_under(setup):
    """When _read_under decides to stop a stroke for a moved sheet, it turns the tattoo machine off immediately
    rather than leaving the needles running until the cancelled trajectory decelerates to rest."""
    ex = setup.ex
    _hovering(ex)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.tracker = StubTracker([0.0, 0.0])
    ex._chain_snap = ex.tracker.snapshot()
    ex.machine = SimpleNamespace(on=True, set=lambda state: setattr(ex.machine, "on", state))
    ex.tracker.drawing_gap = {(LINE["id"], 0.): [-0.025]}
    ex._read_under(LINE, SimpleNamespace(t=[1.0], arc_m=[0.0]), 0, {"moved": 0.9})
    assert ex._stop_why is not None and ex.machine.on is False


@pytest.mark.parametrize("height, powered, hover_at, reuse, waits", [
    (0., True, 99., False, False), (0., False, 99., False, False),
    (.010, True, 99., False, False), (.010, False, 70.75, False, True),
    (.010, False, 99., True, True)])
def test_hover_reuse_waits_only_while_lifted_and_off_and_checks_the_final_age(
        setup, height, powered, hover_at, reuse, waits):
    ex, node = setup.ex, setup.node
    ex.tracker, ex.machine = StubTracker([0., 0.]), Switch()
    _hovering(ex)
    ex.machine.set(powered)
    ex.stack["hardware"] = "real"
    ex.stack["page"]["track"].update(hover_every_s=30., mode="correct", stop_m=.005)
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.inked_at, ex._hover_at = still, 0., 100.2, hover_at
    node.marks = [(100.2, still)]
    ex.clock = Ticking(100.5, then=lambda t: node.marks.append((t, still)) if t >= 101. else None)
    ex.io.q[:3] = [.02, 0., height]
    op = CONT if height == 0. else LINE2
    assert ex._measured_lately({"ops": [LINE, op]}, op, 1, 0.) is reuse
    assert (ex.clock.now() > 100.5) is waits


def test_measured_lately_waits_for_a_live_overhead_reading_after_inked_at(setup):
    """When the overhead read the print recently (within OVERHEAD_VOUCH_RECENT_S) but no 1 Hz frame has landed in the
    short window after inked_at yet, _wait_overhead_vouch waits up to OVERHEAD_VOUCH_WAIT_S instead of falling back to
    a full look+hover on a 1 Hz boundary phase; a blind overhead waits nothing."""
    ex, node = setup.ex, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.inked_at = still, 0.0, 100.2
    points = np.asarray(LINE["points_m"], float)
    node.marks = [(99.0, still), (100.0, still)]
    ex.clock = Ticking(100.5, then=lambda t: node.marks.append((101.0, _tile_seen()[0]))
                       if t >= 101.0 and node.marks[-1][0] < 101.0 else None)
    assert ex._wait_overhead_vouch(points) is True
    assert 101.0 <= ex.clock.now() <= 101.1
    # A reading that arrives and shows a move still returns False.
    node.marks = [(99.0, still), (100.0, still)]
    ex.clock = Ticking(100.5, then=lambda t: node.marks.append((101.0, _tile_seen(dx=0.03)[0]))
                       if t >= 101.0 and node.marks[-1][0] < 101.0 else None)
    assert ex._wait_overhead_vouch(points) is False
    # A timeout partway through a poll interval stops on the deadline.
    node.marks = [(100., still)]
    ex.clock = Ticking(100.53)
    assert not ex._wait_overhead_vouch(points)
    assert ex.clock.now() == pytest.approx(ex.inked_at + ex.OVERHEAD_VOUCH_WAIT_S, abs=1e-9)
    # A blind overhead (no recent reading) does not wait at all.
    node.marks = [(95.0, still)]
    ex.clock = Ticking(100.5)
    assert ex._wait_overhead_vouch(points) is False and ex.clock.now() == pytest.approx(100.5)


@pytest.mark.parametrize("case", ["stale", "arrives", "stopped"])
def test_the_overhead_vouch_wait_ends_on_its_deadline_tick_on_the_batch_clock(setup, monkeypatch, case):
    """On the batch clock's 2.5 ms grid a stroke inked at 19.0025 s puts the wait's deadline at 20.052500000000002 s in
    float64, a hair past the 20.0525 s tick that the clock reads as no time left. The wait ends on that tick and never
    polls it again: stale, it times out there; a reading landing on that tick vouches; a stop still ends it at once."""
    ex, node = setup.ex, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.inked_at = still, 0.0, 19.0025
    node.marks = [(18.0, still)]
    due_ns, stop_ns = 20_052_500_000, 19_502_500_000

    class Loop:
        t_ns = 19_002_500_000

        def tick(self):
            self.t_ns += DT_NS
            if case == "arrives" and self.t_ns == due_ns:
                node.marks.append((due_ns / 1e9, still))

    ex.clock = SimClock(Loop(), 0.0)
    assert 0 < ex.inked_at + ex.OVERHEAD_VOUCH_WAIT_S - due_ns / 1e9 < 1e-14   # the witness: a hair past the tick
    polls, stopping = [], ex.stopping

    def counted():
        polls.append(ex.clock.loop.t_ns)
        assert polls.count(due_ns) <= 2, "polled the deadline tick again and again"
        return case == "stopped" and ex.clock.loop.t_ns >= stop_ns or stopping()

    monkeypatch.setattr(ex, "stopping", counted)
    assert ex._wait_overhead_vouch(np.asarray(LINE["points_m"], float)) is (case == "arrives")
    assert ex.clock.loop.t_ns == (stop_ns if case == "stopped" else due_ns)


@pytest.mark.parametrize("risen", [False])
def test_a_continue_after_a_latch_lifts_and_measures_the_skin_again_before_the_needle_goes_back(setup, monkeypatch, risen):
    """An e-stop or a latch mid-stroke leaves the needle at the skin, and a person may move while the arm waits: continue
    rejoined the stroke pen-down where it stopped, unmeasured (the hover stop skipped a pen within final_m of the page,
    and every pen-down continuation). Now the pen lifts along the page's normal first,
    the hover measures over where the stroke goes on, a continuation's too,
    and only then the needle goes down, from its arc (re-approached, never joined)."""
    ex, io, node = setup.ex, setup.io, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["page"]["source"], ex.workspace = "fixed", dict
    still, ex._printed = _tile_seen()
    node.marks = [(time.monotonic() + 10.0, still)] * 3
    order, real_setup, again = [], ex.setup_page, StubTracker([0.0, 0.0])

    def setup_page(program, touch, ledger):
        order.append("set up")
        real_setup(program, touch, ledger)
    ex.setup_page = setup_page
    monkeypatch.setattr(ex_mod.track.Tracker, "start", classmethod(lambda cls, ex, since=0.0, centre=None: again))
    monkeypatch.setattr(ex, "lift_off", lambda what, ledger=None, real=ex.lift_off: (order.append("lift"),
                                                                                     real(what, ledger)))
    cont = {"op": "stroke", "id": "s0001", "closed": False, "continues": True, "points_m": [[0.02, 0.0], [0.04, 0.0]]}
    estop = {"latched": 1.0, "latch_reason": 1.0, "estop_ok": 1.0}
    io.script = [("ok", 1, {}, None), ("ok", 10, {}, [0.02, 0, 0, 0, 0, 0, 0]),       # s0000, pen-down into s0001
                 ("latched", 6, estop, [0.0321, 0, 0, 0, 0, 0, 0]),                     # s0001 stopped at the skin
                 ("ok", 1, {}, None), ("ok", 1, {}, None), ("ok", 10, {}, UP)]         # lift, hover, the rest

    def operator():
        deadline = time.monotonic() + 5.0
        while ex.waiting is None and time.monotonic() < deadline:
            time.sleep(0.002)
        if risen:   # the person's arm 9 mm up while the arm waits (past WATCH_RISE_M, 4 mm)
            node.camera = geometry.translation([0.0, 0.0, 0.009])
            node.marks = [(time.monotonic() + 20.0, _tile_seen(lift=0.009)[0])] * 5
        replies.append(ex.decide(rules.CONTINUE, timeout=5.0))
    replies, thread = [], threading.Thread(target=operator, daemon=True)
    thread.start()
    assert draw_strokes(ex, {"ops": [LINE, cont]}, setup.ledger, touch=False) == "complete"
    thread.join(5.0)
    tracker = again if risen else ex.tracker
    assert replies == [(True, "")] and order[:2] == ["set up", "lift"]            # the draw's setup, then the lift
    assert order[2:] == (["lift", "set up", "lift"] if risen else []) and np.allclose(ex.used(), node.camera)
    moves = [("hover" if getattr(t, "info", {}).get("hover") else "stroke" if "trim" in getattr(t, "info", {})
              else "lift") for t in io.executed]
    assert moves == ["hover", "stroke", "stroke", "lift", "hover", "stroke"]   # lifted, measured, then down
    assert [h[0] for h in tracker.hovers][-1] == "s0001-hover"                    # a continuation measured too
    assert np.allclose(tracker.hovers[-1][2], [0.032, 0.0], atol=2e-4)            # over where it goes on
    sent = [row for row in setup.ledger.rows() if row["event"] == "sent"]
    assert sent[-1]["op"] == "s0001" and sent[-1]["arc_m"] == pytest.approx(0.012, abs=2e-4)
    assert setup.calls[-1]["from_arc"] == pytest.approx(0.012, abs=2e-4) and setup.calls[-1]["pen_down"]
    assert setup.lifts == [MOTION["touch"]["lift_m"]]


@pytest.mark.parametrize("stop", ["estop", "snag"])
def test_a_stop_in_a_strokes_last_half_millimetre_lifts_and_measures_its_continuation_before_it_goes_down(
        riding, monkeypatch, stop):
    """A stroke stopped within resume_reapproach_m of its end is drawn (done), and with a continuation next it neither
    lifted nor was the continuation measured: after an e-stop continue joined it pen-down where the needle stood, and
    after a snag trip's withdraw it went straight back down from 10 mm (the 2026-10-20 review; that design has six
    continuations, a quarter of its length). Now it lifts, and the continuation's hover measures the skin first; it is
    planned with the newest field, that hover's reading in it, not its chain's."""
    ex, io = riding.ex, riding.io
    _pen_down(monkeypatch)
    ex.tracker = StubTracker([0.0, 0.0])
    ex.tracker.residuals = [[0.0, 0.0], [0.001, 0.0]]                          # s0001's hover reads the print 1 mm off
    _hovering(ex)
    ex.motion = {**RIDE, "approach": ex.motion["approach"]}
    at = [0.0198, 0.0, -0.0005, 0, 0, 0, 0]                                    # 0.2 mm short of s0000's end, in
    halt = {"latched": 1.0, "latch_reason": 1.0, "estop_ok": 1.0} if stop == "estop" else SNAG
    io.script = [("ok", 1, {}, None), ("latched", 10, halt, at)] + [("ok", 1, {}, None)] * 2 + [("ok", 10, {}, UP)]
    operator = Operator(ex, *([rules.CONTINUE] if stop == "estop" else []))
    assert draw_strokes(ex, {"ops": [LINE, CONT], "tool": PROGRAM_TOOL}, riding.ledger, touch=False) == "complete"
    assert operator.replies() == ([(True, "")] if stop == "estop" else [])
    moves = [("hover" if getattr(t, "info", {}).get("hover") else "stroke" if "trim" in getattr(t, "info", {})
              else "lift") for t in io.executed]
    assert moves == ["hover", "stroke", "lift", "hover", "stroke"]             # out, measured, then down
    assert [h[0] for h in ex.tracker.hovers] == ["s0000-hover", "s0001-hover"]
    assert riding.lifts == [MOTION["approach"]["standoff_m"] if stop == "snag" else MOTION["touch"]["lift_m"]]
    assert riding.calls[-1]["op"] == "s0001" and np.allclose(riding.calls[-1]["seed"][:3], [0.02, 0.0, 0.01])
    moved = ex.tracker.field.snapshot().predict(CONT["points_m"])[0]
    assert np.abs(moved).max() > 5e-4 and np.allclose(riding.calls[-1]["points"], np.asarray(CONT["points_m"]) - moved)
    assert [r["event"] for r in riding.ledger.rows()][-2:] == ["sent", "done"]


def _ended_off(ex, monkeypatch):
    """Stencil tracking correcting whose last two strokes ended ~2 mm off the plan one way (2026-10-08's s0157 and
    s0158); the page set up again gives a fresh tracker. (the first tracker, the second, the setups made)"""
    ex.tracker = first = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ends = [("s0157", np.array([-0.00100, -0.00209])), ("s0158", np.array([-0.00093, -0.00172]))]
    first.off = (np.mean([off for _, off in ends], axis=0), ends)
    pages, again = [], StubTracker([0.0, 0.0])
    monkeypatch.setattr(ex, "_new_page", lambda program, touch, ledger: pages.append(touch))
    monkeypatch.setattr(ex_mod.track.Tracker, "start", classmethod(lambda cls, ex, since=0.0, centre=None: again))
    return first, again, pages


def test_strokes_that_ended_off_the_plan_never_pause_and_only_far_ends_set_the_page_up_again(setup, monkeypatch):
    """2026-10-20: a forearm drifting 0.5 mm/min ended two strokes 2.1 and 1.6 mm off one way, the run paused for a
    decision and the person held still 13 min. Ends past off_plan_m are said and the field follows them, no pause;
    three past OFF_SETUP's 6 mm one way (3 mm until every stop was doubled, 2026-10-20) set the page up again,
    the pen lifted, and the stroke is measured on it."""
    ex, io, node = setup.ex, setup.io, setup.node
    first, again, pages = _ended_off(ex, monkeypatch)
    io.script = [("ok", 1, {}, None), ("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert not [text for kind, _, text in node.events if kind == "pause"] and ex.waiting is None
    said = [text for kind, _, text in node.events if "ended off the plan" in text]
    assert said and "s0157 2.3, s0158 2.0 mm; -1.0 -1.9 mm on average): the field follows them" in said[0]
    assert pages == [] and [r["event"] for r in setup.ledger.rows()] == ["sent", "done"]
    ex.tracker = first
    ends = [(f"s{k}", np.array([-0.0062, -0.0002])) for k in range(3)]
    first.far = (np.mean([off for _, off in ends], axis=0), ends)
    io.q = np.array(UP)
    ex._off_plan({"ops": [LINE]}, LINE, 0, setup.ledger)
    assert pages == [False] and ex.tracker is again and ex.waiting is None
    assert any("s0 6.2, s1 6.2, s2 6.2 mm" in text and "each past 6 mm" in text for _, _, text in node.events)


def test_strokes_that_ended_off_the_plan_move_nothing_without_correction(setup, monkeypatch):
    ex = setup.ex
    first, _, pages = _ended_off(ex, monkeypatch)
    first.far = first.off
    ex.tracker, first.correcting = first, False                          # log only: readings, no correction
    ex._off_plan({"ops": [LINE]}, LINE, 0, setup.ledger)
    assert ex.waiting is None and pages == []


def test_a_stroke_the_offset_carries_past_the_clear_area_sets_the_page_up_again_never_pausing(setup, monkeypatch):
    """2026-10-16: a misplaced page drew 10 mm left on a faint print. A stroke that the strokes' consistent offset
    would carry onto the stencil's border past OFF_CLEAR_M sets the page up again, whatever the tracking corrects, a
    second time too: no pause (2026-10-20: no keys for decisions)."""
    ex, node = setup.ex, setup.node
    first, _, pages = _ended_off(ex, monkeypatch)
    first.correcting = False
    first.off = (np.array([0.010, 0.0]), [("s0157", np.array([0.010, 0.0])), ("s0158", np.array([0.010, 0.0]))])
    for _ in range(2):
        ex.tracker = first
        ex._off_clear({"ops": [LINE], "page": {"clear_m": [0.04, 0.04]}}, LINE, 0, setup.ledger)
    assert pages == [False, False] and not any(kind == "pause" for kind, _, _ in node.events) and ex.waiting is None
    assert any("carry this stroke 10.0 mm onto the stencil's border" in text for _, _, text in node.events)
    ex.tracker = first
    first.off = (np.array([0.0015, 0.0]), first.off[1])                  # 1.5 mm onto it: within OFF_CLEAR_M
    ex._off_clear({"ops": [LINE], "page": {"clear_m": [0.04, 0.04]}}, LINE, 0, setup.ledger)
    first.off = (np.array([-0.010, 0.0]), first.off[1])                  # carried inside: nothing
    ex._off_clear({"ops": [LINE], "page": {"clear_m": [0.04, 0.04]}}, LINE, 0, setup.ledger)
    ex._off_clear({"ops": [LINE]}, LINE, 0, setup.ledger)                 # no clear area named: no check
    assert pages == [False, False]


def test_a_hover_that_finds_no_print_sets_the_page_up_again_when_the_overhead_saw_the_sheet_go(setup, monkeypatch):
    """A sheet slid past the wrist fit's reach: no stroke goes down blind from the old page."""
    ex, io, node = setup.ex, setup.io, setup.node
    ex.tracker = first = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    first.verdicts = [None, None]                                        # the hover and its second view
    moved = np.eye(4)
    moved[1, 3] = 0.05
    node.camera_page = lambda arm: (moved, {"source": "measured"})
    pages, again = [], StubTracker([0.0, 0.0])
    monkeypatch.setattr(ex, "_new_page", lambda program, touch, ledger: pages.append(touch))
    monkeypatch.setattr(ex_mod.track.Tracker, "start", classmethod(lambda cls, ex, since=0.0, centre=None: again))
    io.script = [("ok", 1, {}, None)] * 3 + [("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert [h[0] for h in first.hovers] == ["s0000-hover", "s0000-hover2"] and [h[0] for h in again.hovers] == ["s0000-rehover"]
    assert pages == [False] and ex.tracker is again
    assert any("sets the page up afresh" in text for _, _, text in node.events)


def test_a_hover_that_finds_no_print_sets_the_page_up_again_when_the_overhead_cannot_place_the_sheet(setup, monkeypatch):
    """The arm over the page hides it from the overhead: with no fresh pose, the page is set up again rather than
    the stroke drawn blind; a fresh pose within reach draws with the field."""
    ex, io, node = setup.ex, setup.io, setup.node
    ex.tracker = first = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    first.verdicts = [None, None]                                        # the hover and its second view
    node.camera_page = lambda arm: (np.eye(4), {"source": "lost", "measured_age_s": 30.0})
    pages, again = [], StubTracker([0.0, 0.0])
    monkeypatch.setattr(ex, "_new_page", lambda program, touch, ledger: pages.append(touch))
    monkeypatch.setattr(ex_mod.track.Tracker, "start", classmethod(lambda cls, ex, since=0.0, centre=None: again))
    io.script = [("ok", 1, {}, None)] * 3 + [("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert pages == [False]
    node.camera_page = lambda arm: (np.eye(4), {"source": "lost", "measured_age_s": 0.4})   # just hidden: in place
    ex.camera = np.eye(4)
    assert not ex._sheet_may_have_left()


@pytest.mark.parametrize("move, order", [({}, ["clear view", "ready"]), ({"dx": 0.008}, ["clear view", "set up"]),
                                         (None, ["clear view", "set up"])])
def test_a_hover_that_finds_no_print_with_the_markers_hidden_clears_the_view_first(setup, monkeypatch, move, order):
    """2026-10-20: a forearm was set up twice (~4.5 min each) because the arm over the print hid its markers from the
    overhead since the pen left; it had stayed within 0.7 mm. The arm clears the view first: markers read where the
    page is bring it back to measure the hover again, a sheet 8 mm off (past off_m, 7 mm) or still unread is set up
    again."""
    ex, node = setup.ex, setup.node
    ex.tracker = first = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.inked_at, ex.clock = still, 0.0, 100.0, Ticking(100.0)
    node.marks, done = [(float(t), still) for t in range(40, 95)], []   # none since the pen left the page at 100 s
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None: (done.append("clear view"),
                                                               move is not None and _read(node, 101, 104, **move)))
    monkeypatch.setattr(ex, "go_ready", lambda ledger=None: done.append("ready"))
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": done.append("set up"))
    first.verdicts = [None, "added"]                                     # the second view, then the hover again
    assert ex._unread_hover({"ops": [LINE]}, LINE, np.zeros(2), 0.0, setup.ledger) == ("added", True)
    assert done == order and [h[0] for h in first.hovers] == ["s0000-hover2", "s0000-rehover"]
    # waited 10 s for readings that never came; an 8 mm move's three readings since the hover set it up at once
    # (_seen_off: its 15 s were waited out before 2026-11-14)
    assert ex.clock.t == (110.0 if move is None else 100.0)


@pytest.mark.parametrize("prints, again", [([[-0.0063, -0.0039, 0.0]], False),   # where the holds read the print
                                           ([[-0.0205, -0.0045, 0.0]], True),    # 15 mm on: the sheet moved
                                           ([], True)])                          # no marker either: as before
def test_a_hover_whose_gauge_read_no_surface_sets_the_page_up_again_only_for_a_moved_print(setup, monkeypatch,
                                                                                             prints, again):
    """2026-10-19, hovering 6 mm over a forearm print with the arm hiding it from the overhead: the gauge read no
    surface in 43 of 61 unread readings, and ten hovers set the page up again for a sheet that never moved. The
    hover's frames still read the print by their own depth, and a print where the gauge holds read it keeps the page;
    one 15 mm on, or none read, sets it up again as before."""
    ex, io, node = setup.ex, setup.io, setup.node
    ex.tracker = first = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    first.verdicts, first.held, first.prints = [None, None], [[-0.0055, -0.0045, 0.0]] * 3, prints   # the FK pose
    node.camera_page = lambda arm: (np.eye(4), {"source": "lost", "measured_age_s": 30.0})
    pages, second = [], StubTracker([0.0, 0.0])
    monkeypatch.setattr(ex, "_new_page", lambda program, touch, ledger: pages.append(touch))
    monkeypatch.setattr(ex_mod.track.Tracker, "start", classmethod(lambda cls, ex, since=0.0, centre=None: second))
    io.script = [("ok", 1, {}, None)] * (2 + again) + [("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert pages == [False] * again and (ex.tracker is second) == again
    stays = [text for _, _, text in node.events if "the page stays" in text]
    assert len(stays) == (not again)
    assert not stays or "the print reads 1.0 mm from where the gauge holds read it" in stays[0]


def test_a_reading_from_before_the_hover_does_not_vouch_for_the_sheet_it_found_no_print_on(setup, monkeypatch):
    """2026-11-14: a sheet pushed 57 mm as the pen left a stroke. The overhead read it on its way, the next hover and
    its second view found no marker, and the stroke was drawn where the print had been. Readings since the pen left
    but before the hover clear the view as none would."""
    ex, node = setup.ex, setup.node
    ex.tracker = first = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.inked_at, ex._hover_at, ex.clock = still, 0.0, 100.0, 103.0, Ticking(105.0)
    node.marks, done = [(float(t), still) for t in (101, 102)], []   # read after the pen left, before the hover
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None: done.append("clear view"))
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": done.append("set up"))
    first.verdicts = [None, "added"]
    assert ex._unread_hover({"ops": [LINE]}, LINE, np.zeros(2), 0.0, setup.ledger) == ("added", True)
    assert done == ["clear view", "set up"]


def test_a_sheet_the_overhead_reads_elsewhere_since_the_hover_has_left_and_stops_a_stroke_drawing(setup, monkeypatch):
    """2026-11-14: a skin pushed 138 mm seconds before a hover. The hover found no marker, the overhead read the sheet
    at its new place, the watch's medians still stood on the old one (a move holds gate_s and hold_s first), and a
    46 s stroke was drawn where the print had been. The readings since the hover began decide: three of them 30 mm
    off the page say the sheet left, at the hover and while a stroke draws; three on it, or two, say nothing."""
    ex, node = setup.ex, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.inked_at, ex._hover_at, ex.clock = still, 0.0, 100.0, 103.0, Ticking(107.0)
    points = np.asarray(LINE["points_m"], float)
    node.marks = [(float(t), still) for t in range(80, 104)] + [(float(t), _tile_seen(dx=0.03)[0]) for t in (104, 105)]
    assert ex._seen_off(points) is None                                    # two readings: not yet
    node.marks.append((106.0, _tile_seen(dx=0.03)[0]))
    assert "mm off the page" in ex._seen_off(points)
    assert ex._sheet_watch({"ops": [LINE]})[0] != "fire" and ex._sheet_may_have_left({"ops": [LINE]}, setup.ledger)
    ex._chain_snap = ex.tracker.snapshot()
    ex.stack["page"]["track"]["stop_m"] = 0.005
    assert "while s0000 draws" in ex._moved_under(LINE, 0.0)
    node.marks = [(float(t), still) for t in range(80, 107)]
    assert ex._seen_off(points) is None and ex._moved_under(LINE, 0.0) is None


def test_frames_that_read_no_print_stop_a_stroke_unless_the_overhead_has_the_sheet_in_place(setup):
    """A second pass over an inked mini print (ros-draw run 2b30, 2026-11-22): the wrist read no marker while a stroke
    drew, the stroke stopped as for a sheet that left and the page was set up afresh, eight times within 1 mm, the
    overhead reading the sheet still throughout. Three unread frames stop a stroke only when the overhead does not
    have the sheet in place: no reading of it in the last UNREAD_RECENT_S, or one that reads it slid."""
    ex, node = setup.ex, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.inked_at, ex._hover_at, ex.clock = still, 0.0, 100.0, 103.0, Ticking(110.0)
    ex._chain_snap = ex.tracker.snapshot()
    reads = [ex_mod.track.StrokeReading(t, False, np.zeros(2)) for t in (108.0, 108.5, 109.0)]
    ex.tracker.drawing = {"s0000": reads}
    node.marks = [(float(t), still) for t in range(80, 106)]              # nothing read in the last 3 s
    assert "read no print under the pen" in ex._moved_under(LINE, 0.005)
    node.marks.append((109.0, _tile_seen()[0]))
    assert ex._moved_under(LINE, 0.005) is None and ex._moved_under(LINE, 0.006) is None
    assert sum("it draws on the page as measured" in text for _, _, text in node.events) == 1   # said once
    node.marks.append((109.5, _tile_seen(dx=0.03)[0]))                    # the overhead reads it slid 30 mm
    assert "read no print under the pen" in ex._moved_under(LINE, 0.007)
    reads[-1] = reads[-1]._replace(accepted=True)                          # a frame read it: no stop
    assert ex._moved_under(LINE, 0.008) is None


def test_constellation_bare_skin_gauge_prevents_false_leave_while_pulled_arm_still_stops(setup):
    """On a constellation page, drawing across bare skin out of the wrist camera's sticker FOV must not
    false-alarm 'read no print under the pen' while the wrist depth gauge still sees skin within WATCH_RISE_M,
    but pulling the limb away (large skin_gap_m or None) must still stop the stroke."""
    ex = setup.ex
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    ex._is_constellation_active = lambda program=None: True
    ex._constellation_overhead_vouches = lambda points, since=None: False
    ex._seen_off = lambda points: None
    ex.clock = Ticking(110.0)
    ex._chain_snap = ex.tracker.snapshot()

    # 3 unread frames over bare forearm skin (gauge within 0.7 mm of surface) -> no false alarm
    bare_skin_reads = [
        ex_mod.track.StrokeReading(t, False, np.zeros(2), False, None, True, gap)
        for t, gap in ((108.0, -0.0001), (108.5, -0.00034), (109.0, -0.00066))
    ]
    ex.tracker.drawing = {"s0000": bare_skin_reads}
    assert ex._moved_under(LINE, 0.005) is None

    # Arm pulled away -> gauge reads empty table (-50 mm) -> still stops cleanly
    pulled_reads = [
        ex_mod.track.StrokeReading(t, False, np.zeros(2), False, None, True, -0.050)
        for t in (108.0, 108.5, 109.0)
    ]
    ex.tracker.drawing = {"s0000": pulled_reads}
    assert "read no print under the pen" in ex._moved_under(LINE, 0.006)

    # No gauge skin at all (None) -> still stops cleanly
    none_reads = [
        ex_mod.track.StrokeReading(t, False, np.zeros(2), False, None, True, None)
        for t in (108.0, 108.5, 109.0)
    ]
    ex.tracker.drawing = {"s0000": none_reads}
    assert "read no print under the pen" in ex._moved_under(LINE, 0.007)


def test_unread_frames_count_in_a_row_across_short_strokes_until_one_reads_the_print(setup):
    """A forearm taken out from under the pen (ros-draw run 1c92, 2026-12-13): ten strokes of 2 to 6 frames each,
    every frame reading no print and no skin, never reached the count a stroke needed of its own, and the arm traced
    on for 46 s. The frames count in a row from stroke to stroke until one reads the print, a fresh set-up or
    UNREAD_CARRY_S between two strokes' frames."""
    ex = setup.ex
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    ex._is_constellation_active = lambda program=None: True
    ex._constellation_overhead_vouches = lambda points, since=None: False
    ex._seen_off = lambda points: None
    ex.clock = Ticking(110.0)
    ex._chain_snap = ex.tracker.snapshot()

    def frame(t, gap=None):   # no marker read; the gauge's skin under the pen, None when it sees none
        return ex_mod.track.StrokeReading(t, False, np.zeros(2), False, None, True, gap)

    first, second = LINE, {**LINE, "id": "s0001"}
    ex.tracker.drawing = {"s0000": [frame(108.0), frame(108.5)]}
    assert ex._moved_under(first, 0.005) is None            # two frames: under UNREAD_STOP
    ex.tracker.drawing = {"s0001": [frame(109.5)]}          # the tracker drops a stroke's frames at its lift
    assert ("the last 3 readings while s0000 to s0001 draw read no print under the pen"
            in ex._moved_under(second, 0.005))

    ex.tracker.drawing = {"s0001": [frame(109.5), frame(109.8, -0.0003), frame(110.0)]}
    assert ex._moved_under(second, 0.005) is None           # a frame of the stroke read skin under the pen

    ex._unread_run = [("s0000", 90.0), ("s0000", 90.5)]     # longer ago than UNREAD_CARRY_S: they do not carry
    ex.tracker.drawing = {"s0001": [frame(109.5)]}
    assert ex._moved_under(second, 0.005) is None

    ex._unread_run = [("s0000", 108.0), ("s0000", 108.5)]   # a fresh set-up starts the count again
    ex_mod.state.reset(ex, ex_mod.state.FRESH)
    assert ex._moved_under(second, 0.005) is None


def test_the_body_ends_a_wait_only_once_it_has_said_back_for_a_while(setup):
    """page.body.mode shorten: a wait for a still sheet ends when the arm has stood still and back for BODY_STILL_S, on
    an inked run as on a rehearsal. Mode log, a watch that raises or that says no ends nothing, and the page set-up that
    follows is untouched."""
    ex, node = setup.ex, setup.node
    ex._on_person = True
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "body": {"mode": "shorten"}}}
    ex.motion = {**ex.motion, "pen": {**ex.motion.get("pen", {}), "mode": "hover"}}
    ex.camera, ex._still_from, ex._body_since = np.eye(4), 90.0, None
    node.base_from_world = lambda arm: np.eye(4)
    said = ["the left arm still, 8 mm from where it stood 40 s ago"]
    node.body = SimpleNamespace(back=lambda now, began, near: said[0])
    ex.clock = Ticking(100.0)
    assert ex._body_ends_wait() == ""                               # the first look: how long is it
    ex.clock = Ticking(100.0 + ex.BODY_STILL_S + 0.1)
    assert ex._body_ends_wait() == said[0]
    said[0] = None
    assert ex._body_ends_wait() == "" and ex._body_since is None    # it says no: the count starts again
    said[0] = "x"
    ex.clock = Ticking(200.0)
    assert ex._body_ends_wait() == ""
    ex.motion["pen"]["mode"], ex._body_since = "ride", 200.0         # one rule for every run: an inked one's wait too
    ex.clock = Ticking(300.0)
    assert ex._body_ends_wait() == "x"
    ex.stack["page"]["body"]["mode"] = "log"                        # the log alone
    assert ex._body_ends_wait() == ""
    ex.stack["page"]["body"]["mode"] = "shorten"

    def broken(*a):
        raise ValueError("boom")

    node.body = SimpleNamespace(back=broken)
    assert ex._body_ends_wait() == ""
    node.body = None
    assert ex._body_ends_wait() == ""
    node.base_from_world = lambda arm: None                         # the transform is not known yet
    assert ex._body_ends_wait() == ""


def test_a_fresh_still_wait_ends_by_the_body_when_no_camera_reads_the_sheet(setup, monkeypatch):
    """The wait's own order: the overhead's still reading, then the wrist's, and the body only when neither ended it."""
    ex = setup.ex
    waits, events = [], []
    monkeypatch.setattr(ex, "_wait_log", waits.append)
    monkeypatch.setattr(ex, "event", lambda kind, text, *a: events.append(text))
    monkeypatch.setattr(ex, "_wrist_still", lambda *a: None)
    monkeypatch.setattr(ex, "_body_ends_wait", lambda: "the left arm still, 8 mm from where it stood 40 s ago")
    ex.clock = Ticking(50.0)
    still = ex._fresh_still({}, None, [], 0.0)
    assert still == ([], 50.0) and waits[0]["ended_by"] == "body" and "the wait ends" in events[0] and "body:" in events[0]
    monkeypatch.setattr(ex, "_body_ends_wait", lambda: pytest.fail("asked though the overhead read the sheet still"))
    assert ex._fresh_still({}, ([1], 9.0), [], 0.0) == ([1], 9.0) and "the overhead read the sheet still" in events[1]


def test_a_page_is_handled_whatever_becomes_of_the_body_log():
    """The body turns on a page message are for a log alone (node._note_body_turns): a node without a watch, a watch
    that raises, a message without a pose and a logger that raises all leave it as it was."""
    from tatbot_session import node as node_mod

    class Raises:
        def __getattr__(self, name):
            raise RuntimeError(name)

    msg = SimpleNamespace(pose=SimpleNamespace(pose=SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(
        x=0.0, y=0.0, z=0.0))), header=SimpleNamespace(frame_id="world")), support_json="{}")
    for node in (SimpleNamespace(), SimpleNamespace(body=None), SimpleNamespace(body=Raises(), clock=Raises(), get_logger=Raises()),
                 Raises()):
        node_mod._note_body_turns(node, msg)
    node_mod._note_body_turns(SimpleNamespace(body=Raises(), clock=Raises()), SimpleNamespace())
    warned = []
    node = SimpleNamespace(body=Raises(), clock=SimpleNamespace(now=lambda: 1.0),
                           get_logger=lambda: SimpleNamespace(warning=warned.append))
    node_mod._note_body_turns(node, msg)
    node_mod._note_body_turns(node, msg)
    assert len(warned) == 1 and "not logged" in warned[0]      # said once


def test_a_wait_logs_the_body_beside_its_verdict_and_a_failing_log_stops_nothing(setup):
    """The body observer's say in a wait (body.describe): said every BODY_LOG_S and with the wait's outcome, never
    read by it; a watch that raises, or none, changes nothing and says so once."""
    from tatbot_session import body

    ex, node = setup.ex, setup.node
    ex._on_person = True
    ex.clock, ex.camera = Ticking(50.0), np.eye(4)
    ex._note_body(40.0)                                         # no watch on the node: silent
    node.base_from_world = lambda arm: np.eye(4)
    node.body = body.Watch()
    ex._note_body(40.0)
    ex._note_body(40.0)                                         # within BODY_LOG_S of it: said once
    said = [t for _, _, t in node.events if t.startswith("body (log only, moves nothing): no arm by the page")]
    assert len(said) == 1
    ex._note_body(40.0, "the stack reads the sheet still")      # an outcome is always said
    assert any(t.endswith("the stack reads the sheet still") for _, _, t in node.events)

    class Broken:
        def read(self, *a):
            raise ValueError("boom")

    node.body = Broken()
    ex.clock, ex._body_said = Ticking(500.0), -np.inf
    ex._note_body(490.0)
    ex._note_body(490.0, "again")
    assert sum(t.startswith("body: not logged (boom)") for _, _, t in node.events) == 2 or \
        sum(t.startswith("body: not logged (boom)") for _, _, t in node.events) == 1


def test_a_refused_frame_that_read_the_print_by_the_line_is_no_sheet_that_left(setup):
    """As the pen came down on an inked mini print the wrist read one marker, too few for the filter, the tip under
    1 mm from the stroke each time, and the overhead read nothing past the arm: five stops on a still sheet (ros-draw
    run 3a71, 2026-11-22). Such frames stop nothing; frames with no marker, or one far from the line, still do."""
    ex, node = setup.ex, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.inked_at, ex._hover_at, ex.clock = still, 0.0, 100.0, 103.0, Ticking(110.0)
    ex._chain_snap = ex.tracker.snapshot()
    node.marks = []                                                        # the overhead blind under the arm
    start = np.asarray(LINE["points_m"], float)[0, :2]
    by_line = [ex_mod.track.StrokeReading(t, False, start + [0.0, 0.0008], True) for t in (108.0, 108.5, 109.0)]
    ex.tracker.drawing = {"s0000": list(by_line)}
    assert ex._moved_under(LINE, 0.0) is None
    ex.tracker.drawing["s0000"] = [r._replace(found=False) for r in by_line]      # no marker of the print read
    assert "read no print under the pen" in ex._moved_under(LINE, 0.0)
    ex.tracker.drawing["s0000"] = [r._replace(tip_xy=start + [0.0, 0.04]) for r in by_line]   # the print, 40 mm off
    assert "read no print under the pen" in ex._moved_under(LINE, 0.0)
    # A gauge-less moving frame whose depth-lifted print_read still places the print within stop_m of the holds
    # keeps the stroke drawing; past stop_m (or missing print_read) still stops it.
    ex.tracker.drawing["s0000"] = [r._replace(found=False, print_moved_m=0.0005) for r in by_line]
    assert ex._moved_under(LINE, 0.0) is None
    ex.tracker.drawing["s0000"] = [r._replace(found=False, print_moved_m=0.012) for r in by_line]
    assert "read no print under the pen" in ex._moved_under(LINE, 0.0)


def test_an_overhead_reading_must_follow_the_first_of_the_three_unread_frames(setup, monkeypatch, tmp_path):
    ex = _retracking(setup, monkeypatch)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.clock, ex.run_dir = Ticking(18.0), tmp_path
    ex._chain_snap = ex.tracker.snapshot()
    # Apply the reads together, preserving the time each wrist frame was captured.
    tracker = ex_mod.track.Tracker.__new__(ex_mod.track.Tracker)
    tracker.ex, tracker.drawing = ex, {}
    ex.tracker.drawing = tracker.drawing
    for at in (16.2, 16.8, 17.4):
        tracker._log("wrist", LINE["id"], np.zeros(2), np.zeros(2), at, {"moving": True})

    setup.node.marks = [(16.1, ex.marks)]  # recent, but the overhead last saw the print before the wrist lost it
    assert "read no print under the pen" in ex._moved_under(LINE, 0.005)
    setup.node.marks.append((16.2, ex.marks))  # simultaneous still does not postdate the first unread frame
    assert "read no print under the pen" in ex._moved_under(LINE, 0.005)
    setup.node.marks.append((16.3, ex.marks))
    assert ex._moved_under(LINE, 0.005) is None
    ex.clock = Ticking(19.4)  # 16.3 still postdates the first unread frame, but is more than UNREAD_RECENT_S old
    assert "read no print under the pen" in ex._moved_under(LINE, 0.005)
    ex.clock = Ticking(18.0)
    tracker._log("wrist", LINE["id"], np.zeros(2), np.zeros(2), 17.9, {"moving": True})
    assert "read no print under the pen" in ex._moved_under(LINE, 0.005)


def test_a_hover_measured_anew_that_reads_no_print_is_judged_once_more(setup, monkeypatch):
    """2026-11-14: a skin pushed away under a set-up's check holds. The set-up's page had no print on it, the hover
    measured anew on it read none, and the stroke was drawn there. That hover is judged as the first was, once: its
    second view, the overhead's readings since, and the page set up or re-tracked again if the sheet left."""
    ex = setup.ex
    ex.tracker = first = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.inked_at, ex.clock = still, 0.0, 100.0, Ticking(100.0)
    done = []
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None: done.append("clear view"))
    monkeypatch.setattr(ex, "go_ready", lambda ledger=None: done.append("ready"))
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": done.append("set up"))
    first.verdicts = [None, None, None, "added"]   # second view, the hover anew; its second view, the hover anew
    assert ex._unread_hover({"ops": [LINE]}, LINE, np.zeros(2), 0.0, setup.ledger) == ("added", True)
    assert done == ["clear view", "set up", "clear view", "set up"]
    assert [h[0] for h in first.hovers] == ["s0000-hover2", "s0000-rehover", "s0000-hover2", "s0000-rehover"]
    done.clear()
    first.hovers, first.verdicts = [], [None, None, None, None]
    assert ex._unread_hover({"ops": [LINE]}, LINE, np.zeros(2), 0.0, setup.ledger) == (None, True)
    assert done == ["clear view", "set up", "clear view", "set up"] and len(first.hovers) == 4   # and no third time


def test_tracking_starts_from_the_set_ups_holds_and_never_sets_the_page_up_again(setup, monkeypatch):
    """2026-11-19, the owner: a sheet moved while the page was set up stops that set-up and is set up afresh where
    it lies (_set_up), so the tracker starts from holds that read it there; no seed of theirs reading the print away
    from the page sets it up again (2026-11-14 did, for 25 mm, once more)."""
    ex = setup.ex
    pages, stub = [], StubTracker([0.0, 0.0])
    monkeypatch.setattr(ex_mod.track.Tracker, "start", classmethod(lambda cls, ex, since=0.0, centre=None: stub))
    monkeypatch.setattr(ex, "_new_page", lambda program, touch, ledger: pages.append(touch))
    ex._start_tracking({"ops": [LINE]}, setup.ledger, 0.0)
    assert ex.tracker is stub and not pages


def test_a_hover_that_finds_no_marker_looks_again_before_setting_the_page_up(setup, monkeypatch):
    """An empty view is a view between the print's markers, not a sheet that left: the second view
    (5 mm toward the page centre) reads it, and the page is not set up again however the overhead stands."""
    ex, io, node = setup.ex, setup.io, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.tracker.verdicts = [None, "added"]
    node.camera_page = lambda arm: (np.eye(4), {"source": "lost", "measured_age_s": 30.0})
    monkeypatch.setattr(ex, "_new_page", lambda program, touch, ledger: pytest.fail("set up again"))
    io.script = [("ok", 1, {}, None), ("ok", 1, {}, None), ("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert [h[0] for h in ex.tracker.hovers] == ["s0000-hover", "s0000-hover2"]
    assert np.isclose(np.linalg.norm(np.subtract(ex.tracker.hovers[1][2], ex.tracker.hovers[0][2])), 0.005)


def test_overhead_poses_measured_since_the_pen_left_the_page_say_whether_the_sheet_left(setup):
    """2026-10-06: a half-skin's print reads poorly at the page's foot, and the 5 s freshness rule set it up again
    three times in 25 ops with the overhead's pose from the dip half a minute old. Poses since the last stroke
    vouch for the sheet, a majority either way; with none since, it may have left."""
    import copy

    ex, node = setup.ex, setup.node
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"], ex.stack["page"]["track"] = "real", {"mode": "correct"}
    ex.camera = ex.overhead = np.eye(4)
    node.camera_page = lambda arm: (np.eye(4), {"source": "lost", "measured_age_s": 30.0})
    ex.inked_at = time.monotonic()
    assert ex._sheet_may_have_left()                                     # nothing measured since the stroke
    gone = np.eye(4)
    gone[1, 3] = 0.03
    node.measured = [(time.monotonic() - 60.0, gone), (time.monotonic() + 1.0, np.eye(4))]   # the dip's view
    assert not ex._sheet_may_have_left()
    node.measured += [(time.monotonic() + 1.0, gone), (time.monotonic() + 1.0, gone)]
    assert ex._sheet_may_have_left()


def test_the_sheets_slide_is_the_median_of_the_overheads_poses_since_setup(setup):
    ex, node = setup.ex, setup.node
    ex.camera = ex.overhead = np.eye(4)
    ex.overhead_at = time.monotonic()
    assert ex.sheet_slide() is None                                      # nothing measured since setup
    slid, stray = np.eye(4), np.eye(4)
    slid[:2, 3] = [-0.011, 0.004]
    stray[:2, 3] = [0.03, 0.03]
    node.measured = [(time.monotonic() + 1.0, pose) for pose in (slid, stray, slid)]
    assert np.allclose(ex.sheet_slide(), slid)


def test_without_hover_stops_the_page_follows_the_overheads_slide_before_each_stroke(setup, monkeypatch):
    """2026-10-06: a half-skin spun ~1 deg a stroke late in a draw, and the reach (2.9 deg) caught it three strokes late
    each time at ~2.5 min a set-up. The page now follows the measured slide at 1.5 mm or ~1 deg, and noise does not
    move it."""
    import copy

    ex, io, node = setup.ex, setup.io, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    ex.tracker.correcting = False
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"], ex.stack["page"]["track"] = "real", {"mode": "correct", "hover_stop": True}
    ex.stack["page"]["surface"] = {"follow_m": 0.0015, "follow_rad": 0.015}
    turn = np.radians(2.0)
    spun = np.eye(4)
    spun[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    spun[:2, 3] = [0.0005, -0.0003]
    noisy = np.eye(4)
    noisy[:2, 3] = [0.0004, 0.0003]
    seen = iter([[noisy, np.eye(4), noisy], [spun, spun, spun]])
    ex.tracker.on_lift = lambda stub: node.measured.extend((time.monotonic(), p) for p in next(seen, []))
    monkeypatch.setattr(ex, "_new_page", lambda program, touch, ledger: pytest.fail("no set-up for a slide"))
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    line3 = {**LINE2, "id": "s0002", "points_m": [[0.0, 0.02], [0.02, 0.02]]}
    io.script = [("ok", 10, {}, None)] * 3
    assert draw_strokes(ex, {"ops": [LINE, LINE2, line3]}, setup.ledger, touch=False) == "complete"
    pages = [row for row in setup.ledger.rows() if row.get("event") == "page"]
    assert len(pages) == 1 and pages[0]["page"]["followed"]               # once, before s0002 (not for the noise)
    assert np.isclose(np.degrees(np.arctan2(ex.used()[1, 0], ex.used()[0, 0])), 2.0)
    assert np.allclose(ex.page_overhead(), spun)
    assert setup.calls[-1]["op"] == "s0002" and any("the page follows it" in text for _, _, text in node.events)


def test_a_print_the_wrist_has_never_read_draws_on_the_measured_page_without_setting_it_up_again(setup, monkeypatch):
    """2026-10-05: the wrist fit read the seed-102 W transfer on silicone nowhere, and every stroke's hover set the
    page up again (~3 min each). A print never read in this goal is the fit's limit, not a sheet that left."""
    ex, io, node = setup.ex, setup.io, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    ex.tracker.field.samples = []
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.tracker.verdicts = [None, None]
    node.camera_page = lambda arm: (np.eye(4), {"source": "lost", "measured_age_s": 30.0})
    pages = []
    monkeypatch.setattr(ex, "_new_page", lambda program, touch, ledger: pages.append(touch))
    io.script = [("ok", 1, {}, None), ("ok", 10, {}, UP), ("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [LINE, LINE2]}, setup.ledger, touch=False) == "complete"
    assert pages == [] and len(ex.tracker.hovers) == 2 and not ex.tracker.correcting and ex._skin_only
    assert any("read the print nowhere in this goal" in text for _, _, text in node.events)


def test_without_hover_stops_most_of_the_overheads_poses_past_reach_set_the_page_up_again(setup, monkeypatch):
    """2026-10-06, the ship on a half-skin: the wrist camera read its print nowhere, hover stops ended, and needle
    drag slid the untaped skin 15 mm and 6 deg over 20 strokes while the overhead watched and the strokes went on.
    The overhead's poses since setup now set the page up again; one stray pose does not."""
    import copy

    ex, io, node = setup.ex, setup.io, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    ex.tracker.correcting = False                                       # the print was never read
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"], ex.stack["page"]["track"] = "real", {"mode": "correct", "hover_stop": True}
    ex.stack["page"]["surface"] = {"follow_m": 0.0015, "follow_rad": 0.015, "follow_max_m": 0.010}
    monkeypatch.setattr(ex, "_retract_for_setup", lambda *a, **k: None)
    slid = np.eye(4)
    slid[:3, 3] = [-0.011, 0.011, 0.0]
    seen = iter([[np.eye(4), slid, np.eye(4)], [slid, slid]])            # a stray pose, then the sheet gone
    ex.tracker.on_lift = lambda stub: node.measured.extend((time.monotonic(), p) for p in next(seen, []))
    pages = []
    sent = lambda: sum(row.get("event") == "sent" for row in setup.ledger.rows())   # noqa: E731
    monkeypatch.setattr(ex, "_new_page", lambda program, touch, ledger: pages.append(sent()))
    monkeypatch.setattr(ex_mod.track.Tracker, "start", classmethod(lambda cls, ex, since=0.0, centre=None: None))
    line3 = {**LINE2, "id": "s0002", "points_m": [[0.0, 0.02], [0.02, 0.02]]}
    io.script = [("ok", 10, {}, None)] * 2   # then the lift before the set-up, and s0002
    assert draw_strokes(ex, {"ops": [LINE, LINE2, line3]}, setup.ledger, touch=False) == "complete"
    assert pages == [2]                                                  # before s0002, not s0001
    assert any("the overhead sees the sheet 15.6 mm, 0.0 deg" in text and "3 of its newest 5" in text
               for _, _, text in node.events)


def test_holds_that_read_nothing_move_the_last_placed_page_as_the_print_markers_moved(setup):
    """2026-10-06: a half-skin slid 4.8 mm and turned 4 deg late in a draw, and its inked print gave the gauge holds
    nothing to read. The last page they placed moves in its plane as the overhead's readings of the print's markers
    put the sheet since then; the overhead's pose, ~7 mm off the print there and a plane's over a curved skin, is never
    read (it stands 50 mm off here)."""
    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = dict(STACK, page=dict(STACK["page"], source="constellation"))
    ex.page_record = {"gauge": []}
    ex.camera, ex.correction = np.eye(4), np.eye(4)
    still, ex._printed = _tile_seen()
    placed = np.eye(4)
    placed[:3, 3] = [0.31, 0.05, 0.004]                                   # where the holds put the page
    ex.placed = {"page": placed, "marks": still}
    node.camera = geometry.translation([0.05, 0.0, 0.0])
    node.marks = [(time.monotonic() + 1.0, _tile_seen(dx=0.0044, turn_deg=-4.0)[0])] * 3
    touched = np.eye(4)
    touched[:3, 3] = [0.30, 0.06, 0.0045]                                 # the new locate's place, the paper's height
    page = ex._hold_page(touched, touched).install(ex)
    assert np.allclose(page[:2, 3], [0.3144, 0.05], atol=2e-4) and np.isclose(page[2, 3], 0.0045)
    assert np.degrees(np.arctan2(page[1, 0], page[0, 0])) == pytest.approx(-4.0, abs=0.1)
    assert "moved in its plane as 3 readings of the print's markers" in node.events[-1][2]
    assert np.allclose(ex.placed["page"], page)                           # the next slide moves this one
    ex.placed = None
    assert np.allclose(ex._hold_page(touched, touched).install(ex), touched)          # nothing placed before: as touched


def test_the_last_placed_page_is_moved_only_by_the_markers_it_was_placed_with(setup):
    """Run 16 (2026-11-18): the holds read nothing, and the last page they placed was moved by the overhead's last
    pose, "-0.2 deg", while it read nothing of the sheet, which stood turned 49 deg. Without a reading of the markers
    kept with the placed page nothing moves it; a sheet risen, tilted or moved past page.replan_* is another place."""
    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = dict(STACK, page=dict(STACK["page"], source="constellation"))
    ex.camera, ex.correction = np.eye(4), np.eye(4)
    still, ex._printed = _tile_seen()
    ex.placed = {"page": np.eye(4), "marks": still}
    node.marks = []
    assert ex._placed_moved() is None and "reads none of the print's markers" in node.events[-1][2]
    node.marks = [(time.monotonic() + 1.0, _tile_seen(dx=0.002)[0])] * 3
    assert np.allclose(ex._placed_moved()[:3, 3], [0.002, 0.0, 0.0], atol=2e-4)
    for seen in (_tile_seen(lift=0.030), _tile_seen(tilt=(0.3, 0.1), ids=(7, 8, 22, 12)), _tile_seen(dx=0.055)):
        node.marks = [(time.monotonic() + 1.0, seen[0])] * 3
        assert ex._placed_moved() is None and "that page is not moved" in node.events[-1][2]
    ex.placed = {"page": np.eye(4), "marks": {}}                          # a page the wrist placed blind
    assert ex._placed_moved() is None


def test_a_resume_keeps_its_page_only_where_the_overhead_still_sees_the_sheet(setup):
    """Compared with the overhead's own pose at setup, not the page located from it (6.8 mm apart on a half-skin,
    2026-10-06); a sheet moved 20 mm is set up again, tracking or not."""
    import copy

    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = copy.deepcopy(STACK)
    ex.stack["page"].update(source="constellation")
    located = np.eye(4)
    located[0, 3] = 0.0068
    page = {"camera_at_setup": located.tolist(), "correction": np.eye(4).tolist(),
            "locate": {"overhead": np.eye(4).tolist()}}
    node.camera = np.eye(4)
    node.camera[1, 3] = 0.001                                            # the overhead's noise
    assert ex.restore_page(page) and np.allclose(ex.overhead, np.eye(4)) and np.allclose(ex.camera, located)
    node.camera[1, 3] = 0.02                                             # 20 mm: under page.replan_*
    assert not ex.restore_page(page)
    assert "the overhead sees the sheet 20.0 mm, 0.0 deg from where it was set up" in node.events[-1][2]


def test_a_static_sheet_keeps_the_named_runs_page_without_the_overhead(setup, tmp_path):
    """page.static_run (2026-11-10): the chicano TATBOT's black inked the bef888 print past the overhead's
    reading (1 marker of 17) and a fresh set-up through the ink stood 2.8 mm, 0.6 deg off the black's page. A fixed
    sheet keeps the page the named run measured, whatever cartridge did, with no overhead confirming it; another
    print's page, or a run that placed none, is refused."""
    import copy

    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = copy.deepcopy(STACK)
    ex.stack["page"].update(source="constellation", pattern_id="page-a", static_run="black")
    black = tmp_path / "ros-draw" / "black"
    black.mkdir(parents=True)
    located = np.eye(4)
    located[0, 3] = 0.0068
    page = {"pattern_id": "page-a", "camera_at_setup": located.tolist(), "correction": np.eye(4).tolist(),
            "locate": {"overhead": np.eye(4).tolist()}, "holds": {"used": True}}
    (black / "ledger.jsonl").write_text(json.dumps({"arm": ex.arm, "event": "page", "workspace": {"tool": "3rl"},
                                                    "page": page}) + "\n")
    ex.run_dir = tmp_path / "ros-draw" / "red"
    ex.run_dir.mkdir()
    kept = ex._static_page()
    assert kept["camera_at_setup"] == page["camera_at_setup"]
    node.camera = None                                                    # the overhead reads no print
    assert ex.restore_page(kept) and np.allclose(ex.camera, located)
    ex.stack["page"]["pattern_id"] = "page-b"
    with pytest.raises(RuntimeError, match="placed no page of page-b"):
        ex._static_page()
    ex.stack["page"]["static_run"] = "missing"
    with pytest.raises(RuntimeError, match="no ledger"):
        ex._static_page()


def test_a_resume_clears_the_view_for_a_sheet_the_arm_hides_and_keeps_the_holds_placed_page(setup, monkeypatch):
    """2026-10-06: the arm stopped over the print, the overhead saw no fresh pose, and the page set up again without
    readable holds landed 7.7 mm from the first half on an unmoved sheet."""
    import copy

    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = copy.deepcopy(STACK)
    ex.stack["page"].update(source="constellation", wait_s=1.0)
    page = {"camera_at_setup": np.eye(4).tolist(), "correction": np.eye(4).tolist()}
    hidden = iter([{"source": "lost", "measured_age_s": 198.0}, {"source": "measured"}])
    node.wait_camera_page = lambda arm, timeout, max_lost_s=None, should_stop=None: (np.eye(4), next(hidden))
    cleared = []
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None: cleared.append(True))
    assert ex.restore_page(page) and cleared == [True]
    workspace = {"tool": "lutin-3rl-bugpin"}
    monkeypatch.setattr(ex, "workspace", lambda: workspace)
    rows = [{"arm": "xarm", "event": "page", "workspace": workspace, "page": {"id": 1, "holds": {"used": True}}},
            {"arm": "xarm", "event": "page", "workspace": workspace, "page": {"id": 2, "holds": {"used": True}}},
            {"arm": "xarm", "event": "page", "workspace": workspace, "page": {"id": 3}}]
    assert ex._retained_page(rows)["id"] == 2
    assert ex._retained_page(rows[:1] + [{**rows[2], "workspace": {"tool": "other"}}]) is None


def test_clearing_the_view_goes_over_the_page_first_when_the_move_to_rest_would_dip(setup, monkeypatch):
    """2026-10-08: from a hold over a skin pinned on a raised holder the joint move to rest swept the pen back over it
    4 mm up; refused, the arm hid the page from the overhead until the run gave up. Over the page centre at
    READY_HIGH_M first, then to rest; a leg that would still dip is not taken."""
    ex = setup.ex
    ex.camera = object()
    setup.io.q = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])            # a hold, away from rest
    monkeypatch.setattr(ex, "_height", lambda: 0.013)
    monkeypatch.setattr(ex_mod.ready, "solve_ik_seeded", lambda kin, target, seed: seed)
    monkeypatch.setattr(ex_mod.ready, "pen_up_joint_move", lambda *args, **kwargs: object())
    monkeypatch.setattr(ex, "used", lambda: np.eye(4))
    monkeypatch.setattr(ex, "tcp", lambda: np.eye(4))
    moves = []
    monkeypatch.setattr(ex, "move", lambda make, phase, label, ledger=None: moves.append(label))
    for lows, taken in (([0.004, 0.012, 0.030], ["over the page, high, clearing the cameras' view",
                                                  "rest, clearing the cameras' view of the page"]),
                        ([0.004, 0.002], []),
                        ([0.004, 0.012, 0.003], ["over the page, high, clearing the cameras' view"]),
                        ([0.020], ["rest, clearing the cameras' view of the page"])):
        heights, moves[:] = iter(lows), []
        monkeypatch.setattr(ex, "lowest_over_page", lambda traj, page=None, h=heights: next(h))
        ex.clear_view()
        assert moves == taken


def _real_retracted_setup(setup, z_offset_from_rest_m: float, lean_deg: float = 5.0):
    """Put `setup.ex` on real xArm 7 kinematics at a retracted pose over the workspace relative to rest z."""
    from tatbot_motion.clik import Kinematics
    from tatbot_session import ready

    kin = Kinematics.from_repo()
    ex = setup.ex
    ex.kin = kin
    rest = ex._rest()
    rest_pose = kin.fk(rest)
    cl, sl = np.cos(np.radians(lean_deg)), np.sin(np.radians(lean_deg))
    tz = np.array([0.0, -sl, -cl])
    tx = np.array([1.0, 0.0, 0.0])
    tx = tx - (tx @ tz) * tz
    tx /= np.linalg.norm(tx)
    start_pose = np.eye(4)
    start_pose[:3, 0], start_pose[:3, 1], start_pose[:3, 2] = tx, np.cross(tz, tx), tz
    start_pose[:3, 3] = [0.400, 0.0, float(rest_pose[2, 3]) + z_offset_from_rest_m]
    setup.io.q = ready.solve_ik_seeded(kin, start_pose, rest)
    return ex, kin, rest, rest_pose


def test_clear_retracted_view_uses_elevated_rest_when_rest_lies_below_retracted_tip(setup):
    """When rest sits below the retracted tip (e.g. a longer handpiece or tall fixture under the tucked rest),
    _clear_retracted_view clears the overhead view at rest's xy/orientation raised to stay at or above the
    retracted height, and a repeated clear_view call there is a no-op."""
    ex, kin, rest, rest_pose = _real_retracted_setup(setup, z_offset_from_rest_m=0.015, lean_deg=5.0)
    retracted_z = float(kin.fk(setup.io.q)[2, 3])

    ex.clear_view(after_retract=True)
    assert len(setup.io.executed) == 1
    traj = setup.io.executed[0]
    assert float(np.min(traj.tip[:, 2] - traj.tip[0, 2])) >= -1e-6
    end_pose = kin.fk(traj.q[-1])
    assert np.allclose(end_pose[:2, 3], rest_pose[:2, 3], atol=1e-4)
    assert np.allclose(end_pose[:3, :3], rest_pose[:3, :3], atol=1e-3)
    assert float(end_pose[2, 3]) >= retracted_z - 1e-6
    assert any("above rest" in text for _, _, text in setup.node.events)

    # Second clear_view call while already parked at elevated rest is a no-op.
    ex.clear_view(after_retract=True)
    assert len(setup.io.executed) == 1


def _refused_at_rest(rest):
    """A collision guard that refuses every way ending at rest, as a touchscreen beside the forearm did (2026-12-16)."""
    return lambda _arm, q: ("the xarm arm's way brings its end_effector_1 6 mm from touchscreen, under the 10 mm "
                            "obstacle clearance; not sent") if np.allclose(np.asarray(q)[-1], rest, atol=1e-6) else None


def test_clear_retracted_view_takes_another_way_when_the_guard_refuses_the_straight_one(setup):
    """The guard refused the straight move to rest from a retract and the run latched: a refused straight way now
    goes to the elevated rest or the base swing, which the guard judges too."""
    ex, kin, rest, rest_pose = _real_retracted_setup(setup, z_offset_from_rest_m=-0.010, lean_deg=5.0)
    setup.io.clearance = _refused_at_rest(rest)
    ex.clear_view(after_retract=True)
    assert len(setup.io.executed) == 1
    assert not np.allclose(setup.io.executed[0].q[-1], rest, atol=1e-6)
    assert not any(kind == ex_mod.Event.KIND_ERROR for kind, _, _ in setup.node.events)


def test_clear_retracted_view_holds_high_when_the_guard_refuses_every_way(setup):
    ex, kin, rest, rest_pose = _real_retracted_setup(setup, z_offset_from_rest_m=-0.010, lean_deg=5.0)
    setup.io.clearance = lambda _arm, _q: "the way brings its end_effector_1 6 mm from touchscreen; not sent"
    ex.clear_view(after_retract=True)
    assert setup.io.executed == []
    assert any("is refused" in text and "holding high for the cameras" in text for _, _, text in setup.node.events)


def test_clear_retracted_view_falls_back_to_base_swing_on_steep_lean_dip(setup):
    """On a steep flank lean (35 deg), un-tilting the wrist to vertical dips the tip even for elevated rest;
    _clear_retracted_view falls back to a pure base-joint yaw swing toward rest's azimuth at constant height."""
    ex, kin, rest, rest_pose = _real_retracted_setup(setup, z_offset_from_rest_m=-0.010, lean_deg=35.0)
    q0 = setup.io.q.copy()
    retracted_z = float(kin.fk(q0)[2, 3])
    rest_az = float(np.arctan2(rest_pose[1, 3], rest_pose[0, 3]))

    ex.clear_view(after_retract=True)
    assert len(setup.io.executed) == 1
    traj = setup.io.executed[0]
    assert float(np.min(traj.tip[:, 2] - traj.tip[0, 2])) >= -1e-6
    assert float(np.max(np.abs(traj.tip[:, 2] - retracted_z))) < 2e-3
    assert np.allclose(traj.q[-1][1:], q0[1:], atol=1e-6)
    end_tip = kin.fk(traj.q[-1])[:3, 3]
    end_az = float(np.arctan2(end_tip[1], end_tip[0]))
    assert abs(float(np.angle(np.exp(1j * (end_az - rest_az))))) <= ex.REST_RAD
    assert any("swinging the base" in text for _, _, text in setup.node.events)

    # Second clear_view call while already parked at the swung pose is a no-op.
    ex.clear_view(after_retract=True)
    assert len(setup.io.executed) == 1


def test_clear_retracted_view_still_holds_high_when_all_altitude_preserving_retreats_are_blocked(setup):
    """If collision clearance blocks both elevated rest and base-joint swing, _clear_retracted_view still refuses
    to dip and holds high rather than executing an unguarded sweep."""
    ex, _, _, _ = _real_retracted_setup(setup, z_offset_from_rest_m=0.015, lean_deg=5.0)
    setup.io.clearance = lambda arm, rows: "blocked by obstacle"

    ex.clear_view(after_retract=True)
    assert setup.io.executed == []
    assert any("is refused (blocked by obstacle); holding high for the cameras" in text   # the guard asked first
               for _, _, text in setup.node.events)


def test_clear_retracted_view_keeps_direct_rest_when_it_does_not_dip(setup):
    """When the direct move to rest stays at or above the retracted tip, _clear_retracted_view still ends at rest."""
    ex, _, rest, _ = _real_retracted_setup(setup, z_offset_from_rest_m=-0.030, lean_deg=0.0)

    ex.clear_view(after_retract=True)
    assert len(setup.io.executed) == 1
    traj = setup.io.executed[0]
    assert float(np.min(traj.tip[:, 2] - traj.tip[0, 2])) >= -1e-6
    assert np.allclose(traj.q[-1], rest, atol=1e-6)


@pytest.mark.parametrize("machine_off, clearance", [(False, 0.001), (True, 0.005)])
def test_retraction_credits_the_tubes_clearance_after_the_relay_confirms_off(riding, monkeypatch, machine_off, clearance):
    ex = riding.ex
    ex.pen = tatbot_motion.pen_down(RIDE, NEEDLES)
    ex.camera = np.eye(4)
    monkeypatch.setattr(ex, "_at_rest", lambda: False)
    monkeypatch.setattr(ex, "_mark_moves", lambda *, since: [(0.0, 0.0, np.eye(3), 0.002)])
    monkeypatch.setattr(ex, "_over", lambda tip: 0.007)
    monkeypatch.setattr(ex.machine, "is_off", lambda: machine_off)
    planned = []
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kwargs: planned.append(kwargs))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    ex._retract(riding.ledger)
    assert planned[0]["clearance_m"] == pytest.approx(clearance)
    assert planned[0]["distance_m"] == ex.READY_HIGH_M


# (fresh marker reads, the tip over the page, a relay, its answer): rise 2 mm, so over < 2 mm is a buried tube
BURIED_OFF = ([(0.0, 0.0, np.eye(3), 0.002)], 0.001, True, True)


@pytest.mark.parametrize("moves, over, relay, off, gentle", [
    (*BURIED_OFF, False),
    (BURIED_OFF[0], -0.003, True, True, False),          # deep under the page itself
    ([], *BURIED_OFF[1:], True),                         # no fresh read: burial unknown
    (BURIED_OFF[0], 0.002, True, True, True),            # level with the risen skin: not buried
    (BURIED_OFF[0], 0.0025, True, True, True),           # clear by 0.5 mm
    (*BURIED_OFF[:2], False, True, True),                # no relay: nothing confirms the machine off
    (*BURIED_OFF[:3], False, True),                      # the relay has not confirmed it off
    ([(0.0, 0.0, np.eye(3), float("nan"))], -0.003, True, True, True),   # a nan rise is no reading (max drops it)
    ([(0.0, 0.0, np.eye(3), -0.004)], -0.003, True, True, True),         # the skin sank 4 mm: 1 mm clear of it
])
def test_a_buried_retract_skips_its_gentle_start_only_when_the_relay_confirms_the_machine_off(
        riding, monkeypatch, moves, over, relay, off, gentle):
    """Owner, 2026-12-08: the retract may skip lift_first_m's gentle start only with a fresh read placing the tube
    under the risen skin and the relay confirming the machine off; every other case keeps it."""
    ex = riding.ex
    ex.pen = tatbot_motion.pen_down(RIDE, NEEDLES)
    ex.camera = np.eye(4)
    ex.machine = ex.machine if relay else None
    monkeypatch.setattr(ex, "_at_rest", lambda: False)
    monkeypatch.setattr(ex, "_mark_moves", lambda *, since: moves)
    monkeypatch.setattr(ex, "_over", lambda tip: over)
    monkeypatch.setattr(ex, "_over_setup", lambda tip: over)   # no warp: the set-up page is the page in use
    if relay:
        monkeypatch.setattr(ex.machine, "is_off", lambda: off)
    planned = []
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kwargs: planned.append(kwargs))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    ex._retract(riding.ledger)
    assert planned and all(kw.get("gentle", True) is gentle for kw in planned)
    assert all(kw["clearance_m"] == 0.0 for kw in planned) or gentle
    said = [text for _, _, text in riding.node.events if "gentle start" in text]
    assert len(said) == (0 if gentle else 1)


def _risen_warp(rise_m: float, used: np.ndarray, slid: np.ndarray, *, nonrigid: bool = False):
    """A locked constellation warp whose only out-of-plane part is the skin risen `rise_m` along the page's normal,
    over the in-plane slide `slid` the page in use (`used`) has followed since setup. When `nonrigid=True` (used for a
    fitted `surface_field`, which ignores rigid out-of-plane SE(3)), the rise is carried by the GP warp `_alpha`."""
    from tatbot_session.constellation import WarpField

    if nonrigid:
        return WarpField(rot=slid[:3, :3], trans=slid[:3, 3], warps_m={}, peel_flags={},
                         modalities_used=("overhead",), locked=True, reproj_rms_px=None,
                         _centers_ref=np.array([used[:3, 3]], dtype=float),
                         _alpha=np.array([rise_m * used[:3, 2]], dtype=float),
                         _sigma_warp_m=1.0, _ell_warp_m=1e6)
    se3 = np.eye(4)
    se3[:3, 3] = rise_m * used[:3, 2]
    se3 = se3 @ slid
    return WarpField(rot=se3[:3, :3], trans=se3[:3, 3], warps_m={}, peel_flags={}, modalities_used=("overhead",),
                     locked=True, reproj_rms_px=None, _centers_ref=np.zeros((0, 3)), _alpha=None, _sigma_warp_m=0.001,
                     _ell_warp_m=0.01)


@pytest.mark.parametrize("page", ["flat", "slid", "curved"])
@pytest.mark.parametrize("tip_mm, gentle", [(7.0, True), (3.0, False)])
def test_a_retract_under_a_locked_constellation_warp_counts_the_skins_rise_once(riding, monkeypatch, page, tip_mm,
                                                                                 gentle):
    """The live page (surface()) already carries a locked constellation warp's rise; the overhead's marker rise is
    measured from the set-up. A skin risen 5 mm by both: a tube 7 mm over the set-up page stands 2 mm clear of the
    risen skin and keeps its gentle start; at 3 mm it is 2 mm under, and with the machine confirmed off the retract
    skips the gentle start and says 2.0 mm (review 4ef8: the rise was subtracted twice, -3 mm for the clear tube)."""
    from tatbot_motion.surface import HeightField

    ex = riding.ex
    ex.pen = tatbot_motion.pen_down(RIDE, NEEDLES)
    ex.camera = np.eye(4)
    floor = 0.0
    if page == "curved":   # a fitted skin 1 mm over the page's plane everywhere (the spline's weights sum to one)
        floor = 0.001
        ex.surface_field, ex._surface_chart = HeightField((-0.05, -0.05, 0.05, 0.05), np.full((4, 4), floor)), None
    used0 = ex.used()
    slid = np.eye(4)
    if page == "slid":     # the page followed a 6 mm, 4 deg slide of the sheet in its own plane
        turn = np.eye(4)
        c, s = np.cos(np.radians(4.0)), np.sin(np.radians(4.0))
        turn[:2, :2], turn[:2, 3] = [[c, -s], [s, c]], [0.005, -0.003]
        slid = used0 @ turn @ np.linalg.inv(used0)
        ex.correction, ex.slid = np.linalg.inv(ex.camera) @ slid @ ex.camera @ ex.correction, slid
    used = ex.used()
    ex._set_constellation_warp(_risen_warp(0.005, used, slid, nonrigid=page == "curved"))
    tcp = np.eye(4)
    tcp[:3, 3] = used[:3, :3] @ [0.002, -0.001, floor + tip_mm / 1000] + used[:3, 3]
    monkeypatch.setattr(ex, "tcp", lambda q=None: tcp)
    monkeypatch.setattr(ex, "_at_rest", lambda: False)
    monkeypatch.setattr(ex, "_mark_moves", lambda *, since: [(0.0, 0.0, np.eye(3), 0.005)])
    monkeypatch.setattr(ex.machine, "is_off", lambda: True)
    assert ex._over(tcp[:3, 3]) == pytest.approx(tip_mm / 1000 - 0.005, abs=1e-9)   # the live page carries the rise
    planned = []
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kwargs: planned.append(kwargs))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    ex._retract(riding.ledger)
    assert planned and all(kw.get("gentle", True) is gentle for kw in planned)
    assert all(kw["clearance_m"] == 0.0 for kw in planned)   # the clearance credit stays the conservative one
    said = [text for _, _, text in riding.node.events if "gentle start" in text]
    assert said == ([] if gentle else ["the tube is 2.0 mm under the risen skin and the relay confirms the machine "
                                       "off: the retract skips its gentle start"])


def test_a_retract_with_a_surface_source_claims_no_burial(riding, monkeypatch):
    """A surface source's every snapshot is the live skin, so there is no set-up page for the marker rise to be
    measured from: a tube 3 mm under the page with a 5 mm rise read keeps its gentle start."""
    ex = riding.ex
    ex.pen = tatbot_motion.pen_down(RIDE, NEEDLES)
    ex.camera = np.eye(4)
    ex.surface_source = SimpleNamespace(snapshot=lambda op=None: None)
    tcp = np.eye(4)
    tcp[:3, 3] = ex.used()[:3, 3] - 0.003 * ex.used()[:3, 2]
    monkeypatch.setattr(ex, "tcp", lambda q=None: tcp)
    monkeypatch.setattr(ex, "_at_rest", lambda: False)
    monkeypatch.setattr(ex, "_mark_moves", lambda *, since: [(0.0, 0.0, np.eye(3), 0.005)])
    monkeypatch.setattr(ex.machine, "is_off", lambda: True)
    planned = []
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kwargs: planned.append(kwargs))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    assert ex._over_setup(tcp[:3, 3]) is None
    ex._retract(riding.ledger)
    assert planned and all(kw.get("gentle", True) is True and kw["clearance_m"] == 0.0 for kw in planned)
    assert not [text for _, _, text in riding.node.events if "gentle start" in text]


def _arm_for_wrist_retract(riding, monkeypatch, *, field=None, tip=(0.0, 0.0, 0.002), op=LINE2):
    from tatbot_motion.surface import HeightField

    ex = riding.ex
    ex.pen = tatbot_motion.pen_down(RIDE, NEEDLES)
    ex.camera = np.eye(4)
    ex.surface_field = (HeightField((-0.05, -0.05, 0.05, 0.05), np.zeros((4, 4))) if field is None else field)
    ex._surface_chart = None
    ex.stack["page"]["surface"] = {"mode": "fitted", "rigid": {"skin_stop_m": 0.0025, "skin_stop_under_m": 0.005}}
    ex.io.q[:3] = tip
    ex.op_now = op["id"]
    ex._ride = (op["id"], 0.0)
    ex._stop_why = None
    ex.tracker = SimpleNamespace(
        drawing_gap={}, while_drawing=lambda *args: False, finish_depth=lambda **kw: None, drop_skin=lambda: None,
    )
    monkeypatch.setattr(ex, "_at_rest", lambda: False)
    monkeypatch.setattr(ex, "_mark_moves", lambda *, since: [])
    monkeypatch.setattr(ex.machine, "is_off", lambda: True)
    return ex


@pytest.mark.parametrize("source", ["moving", "supplemental"])
def test_a_rising_skin_wrist_stop_skips_gentle_start_when_overhead_moves_is_empty(riding, monkeypatch, source):
    """Panel Option B: an accepted positive rising-skin wrist depth stop on the current active stroke with the relay
    confirming machine.is_off() skips _retract()'s gentle start even when 1 Hz overhead moves is empty, keeping
    clearance_m=0.0."""
    ex = _arm_for_wrist_retract(riding, monkeypatch)
    if source == "moving":
        ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.0045]
    else:
        ex.tracker.take_depth_gaps = lambda: (LINE2["id"], [0.0045], 0.0)
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert ex._stop_why is not None and "skin_stop_m" in ex._stop_why
    planned = []
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kwargs: planned.append(kwargs))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    ex._retract(riding.ledger)
    assert planned and all(kw.get("gentle", True) is False and kw["clearance_m"] == 0.0 for kw in planned)
    said = [text for _, _, text in riding.node.events if "gentle start" in text]
    assert said == ["the tube is 2.5 mm under the risen skin and the relay confirms the machine off: "
                    "the retract skips its gentle start"]


@pytest.mark.parametrize("ov_rise, exp_clearance, exp_burial_mm", [
    (0.001, 0.001, "2.5"),          # stale/low overhead (<= setup): wrist rise wins, clearance stays overhead's
    (0.006, 0.0, "4.0"),            # higher overhead: max(overhead, wrist) uses overhead top
    (float("nan"), 0.0, "2.5"),     # non-finite overhead: clearance stays 0.0, wrist rise still skips gentle start
])
def test_a_rising_skin_wrist_stop_overrides_stale_low_overhead_moves_without_changing_clearance(
        riding, monkeypatch, ov_rise, exp_clearance, exp_burial_mm):
    """Panel Option B: _retract() uses max(finite overhead top, stopping wrist rise) for gentle while keeping
    clearance_m computed strictly from finite overhead rises."""
    ex = _arm_for_wrist_retract(riding, monkeypatch)
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.0045]
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert ex._stop_why is not None
    monkeypatch.setattr(ex, "_mark_moves", lambda *, since: [(0.0, 0.0, np.eye(3), ov_rise)])
    planned = []
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kwargs: planned.append(kwargs))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    ex._retract(riding.ledger)
    assert planned and all(kw.get("gentle", True) is False for kw in planned)
    assert all(kw["clearance_m"] == pytest.approx(exp_clearance, abs=1e-9) for kw in planned)
    said = [text for _, _, text in riding.node.events if "gentle start" in text]
    assert said == [f"the tube is {exp_burial_mm} mm under the risen skin and the relay confirms the machine off: "
                    "the retract skips its gentle start"]


@pytest.mark.parametrize("case, gap, setup_val, relay, off, has_field", [
    ("hover_no_relay", 0.0045, 0.002, False, True, True),
    ("relay_not_off", 0.0045, 0.002, True, False, True),
    ("sunken_skin_stop", -0.008, -0.003, True, True, True),
    ("clear_tip_equal", 0.0045, 0.0045, True, True, True),
    ("clear_tip_above", 0.0045, 0.006, True, True, True),
    ("nonfinite_gap_inf", float("inf"), 0.002, True, True, True),
    ("nonfinite_setup_nan", 0.0045, float("nan"), True, True, True),
    ("nonfinite_setup_none", 0.0045, None, True, True, True),
    ("no_surface_field", 0.0045, 0.002, True, True, False),
])
def test_a_wrist_depth_stop_keeps_gentle_start_when_any_safety_guard_fails(
        riding, monkeypatch, case, gap, setup_val, relay, off, has_field):
    """Negative guards: hover (no relay), relay not off, sunken-skin stop, clear tip, non-finite gap/setup, or absent
    fitted setup surface must all keep gentle=True and clearance_m=0.0 when overhead moves is empty."""
    ex = _arm_for_wrist_retract(riding, monkeypatch)
    if not has_field:
        ex.surface_field = None
    ex.machine = ex.machine if relay else None
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [gap]
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert ex._stop_why is not None, case
    monkeypatch.setattr(ex, "_over_setup", lambda tip: setup_val)
    if relay:
        monkeypatch.setattr(ex.machine, "is_off", lambda: off)
    planned = []
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kwargs: planned.append(kwargs))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    ex._retract(riding.ledger)
    assert planned and all(kw.get("gentle", True) is True and kw["clearance_m"] == 0.0 for kw in planned), case
    assert not [text for _, _, text in riding.node.events if "gentle start" in text], case


@pytest.mark.parametrize("tip_mm, gentle", [(6.0, True), (3.0, False)])
def test_a_wrist_stop_retract_under_a_locked_constellation_warp_uses_setup_surface_frame(
        riding, monkeypatch, tip_mm, gentle):
    """Wrist skin_gap_m is measured against setup_surface() (without locked constellation warp absorption), matching
    _over_setup(tip): a 5 mm skin rise + 5 mm warp leaves a tip at 6 mm over setup_surface clear (gentle=True) and
    at 3 mm buried by 2.0 mm (gentle=False) even with empty overhead moves."""
    from tatbot_motion.surface import HeightField

    floor = 0.001
    field = HeightField((-0.05, -0.05, 0.05, 0.05), np.full((4, 4), floor))
    ex = _arm_for_wrist_retract(riding, monkeypatch, field=field)
    used = ex.used()
    ex._set_constellation_warp(_risen_warp(0.005, used, np.eye(4), nonrigid=True))
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.005]
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert ex._stop_why is not None
    tcp = np.eye(4)
    tcp[:3, 3] = used[:3, :3] @ [0.002, -0.001, floor + tip_mm / 1000] + used[:3, 3]
    monkeypatch.setattr(ex, "tcp", lambda q=None: tcp)
    planned = []
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kwargs: planned.append(kwargs))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    ex._retract(riding.ledger)
    assert planned and all(kw.get("gentle", True) is gentle and kw["clearance_m"] == 0.0 for kw in planned)
    said = [text for _, _, text in riding.node.events if "gentle start" in text]
    assert said == ([] if gentle else ["the tube is 2.0 mm under the risen skin and the relay confirms the machine "
                                       "off: the retract skips its gentle start"])


@pytest.mark.parametrize("clear_by", ["retract", "stands_clear_retract", "camera_none_retract", "drop_skin", "lift_off"])
def test_a_stopping_wrist_rise_is_cleared_and_never_leaks_into_a_later_retract(riding, monkeypatch, clear_by):
    """A recorded stopping wrist rise is consumed by _retract (including early returns for _stands_clear or
    camera is None) and cleared by page/skin reset or lift_off, so a later retract keeps gentle=True."""
    ex = _arm_for_wrist_retract(riding, monkeypatch)
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.0045]
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert ex._stop_skin_rise_m == pytest.approx(0.0045)
    planned = []
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kwargs: planned.append(kwargs))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    if clear_by == "retract":
        ex._retract(riding.ledger)
        assert planned and planned[-1].get("gentle", True) is False
    elif clear_by == "stands_clear_retract":
        monkeypatch.setattr(ex, "_stands_clear", lambda: True)
        ex._retract(riding.ledger)
        assert not planned
        monkeypatch.setattr(ex, "_stands_clear", lambda: False)
    elif clear_by == "camera_none_retract":
        ex.camera = None
        ex._retract(riding.ledger)
        assert not planned
        ex.camera = np.eye(4)
    elif clear_by == "drop_skin":
        ex._drop_skin()
    elif clear_by == "lift_off":
        monkeypatch.setattr(ex, "lift", lambda what, ledger=None: None)
        ex.lift_off("lift", riding.ledger)
    assert ex._stop_skin_rise_m is None
    planned.clear()
    riding.node.events.clear()
    ex._retract(riding.ledger)
    assert planned and all(kw.get("gentle", True) is True and kw["clearance_m"] == 0.0 for kw in planned)
    assert not [text for _, _, text in riding.node.events if "gentle start" in text]


def test_a_subthreshold_wrist_gap_or_new_stroke_start_leaves_no_stopping_wrist_rise(riding, monkeypatch):
    """A wrist depth read below skin_stop_m never records a stopping rise, and entering _over_start or dispatching
    stroke() clears any leftover stopping rise before a new stroke runs."""
    ex = _arm_for_wrist_retract(riding, monkeypatch)
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.0024]
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert ex._stop_why is None and ex._stop_skin_rise_m is None
    planned = []
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kwargs: planned.append(kwargs))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    ex._retract(riding.ledger)
    assert planned and all(kw.get("gentle", True) is True for kw in planned)

    # Entering _over_start clears a previously recorded stopping rise before a non-depth stop retracts
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.0045]
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert ex._stop_skin_rise_m == pytest.approx(0.0045)
    ex.tracker = SimpleNamespace(drawing_gap={}, correcting=False, log_ready=lambda: None)
    monkeypatch.setattr(ex, "_read_and_stop", lambda *a, **kw: None)
    monkeypatch.setattr(ex, "_take_peel_stop", lambda: None)
    monkeypatch.setattr(ex, "refresh_page", lambda *a, **kw: None)
    monkeypatch.setattr(ex, "_off_plan", lambda *a, **kw: None)
    monkeypatch.setattr(ex, "_off_clear", lambda *a, **kw: None)
    monkeypatch.setattr(ex, "_take_skin_stop", lambda **kw: None)
    monkeypatch.setattr(ex, "_watch_sheet", lambda *a, **kw: None)
    monkeypatch.setattr(ex, "_measured_lately", lambda *a, **kw: True)
    monkeypatch.setattr(ex, "_stroke_hold", lambda *a, **kw: None)
    assert ex._over_start({"ops": [LINE]}, LINE, 0, 0.0, riding.ledger, judge=False) is True
    assert ex._stop_skin_rise_m is None
    planned.clear()
    ex._retract(riding.ledger)
    assert planned and all(kw.get("gentle", True) is True for kw in planned)

    # Dispatching stroke() (e.g. chained handoff bypassing _over_start) also clears any leftover stopping rise
    ex._stop_skin_rise_m = 0.0045
    draw_phase = tatbot_motion.plan.PHASE_DRAW
    traj = SimpleNamespace(
        t=np.array([0.0, 0.1]), q=np.zeros((2, 7)), phase=np.array([draw_phase, draw_phase]),
        arc_m=np.array([0.0, 0.01]), info={"trim": SimpleNamespace(value=lambda _t: 0.0)},
    )
    ex._chained_next = (LINE["id"], traj, traj, None)
    seen_during_exec = []

    def fake_exec(sent, **kw):
        seen_during_exec.append(ex._stop_skin_rise_m)
        ex.io.active = sent
        return "ok", 1, ""

    monkeypatch.setattr(ex, "_use_snap", lambda *a, **kw: None)
    monkeypatch.setattr(ex, "_finish_stroke_ok", lambda *a, **kw: None)
    monkeypatch.setattr(ex.io, "execute", fake_exec)
    ex.stroke({"ops": [LINE]}, 0, riding.ledger)
    assert seen_during_exec == [None] and ex._stop_skin_rise_m is None


def test_draining_wrist_depth_after_another_stop_wins_preserves_the_winner(riding, monkeypatch):
    """Post-cancel draining (_finish_depth_stop and _retire_hold) continues draining and logging depth evidence
    without letting a losing breach install or clear _stop_skin_rise_m."""
    ex = _arm_for_wrist_retract(riding, monkeypatch)
    plans = []
    monkeypatch.setattr(ex, "_retract_lift", lambda seed, d, fy, fm, gentle, clr: (
        plans.append((clr, gentle)) or SimpleNamespace(t=[0.0], q=[seed])
    ))
    monkeypatch.setattr(ex, "_stands_clear", lambda: False)
    monkeypatch.setattr(ex, "_tool_allows_free_yaw", lambda: False)

    # 1. Sticker peel wins in _read_under; draining a +4.5 mm moving gap afterwards must keep gentle=True
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.0045]
    ex._peel_reacquire_why = "sticker peeled"
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert ex._stop_why == "sticker peeled"
    reason, _ = ex._stopped("cancelled", "", ex._finish_depth_stop(active=LINE2["id"]))
    assert reason == "the sheet moved: sticker peeled" and ex._afresh is True
    ex._retract(None)
    assert plans == [(0.0, True)]

    # 2. Supplemental +4.5 mm rise wins in _read_under; draining a -8 mm moving breach afterwards must keep gentle=False
    plans.clear()
    ex._stop_why = None
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [-0.008]
    fits = [(LINE2["id"], [0.0045], 0.0)]
    ex.tracker.take_depth_gaps = lambda: fits.pop() if fits else None
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert "4.5 mm over" in (ex._stop_why or "")
    reason, _ = ex._stopped("cancelled", "", ex._finish_depth_stop(active=LINE2["id"]))
    assert "4.5 mm over" in reason
    ex._retract(None)
    assert plans == [(0.0, False)]

    # 3. Hold retirement draining a later breach after peel won neither installs nor clears _stop_skin_rise_m
    plans.clear()
    ex._stop_why, ex._stop_skin_rise_m = "sticker peeled", None
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.0045]
    ex.tracker.end_hold = lambda op_id, wait=False, judge=None: judge()
    ex._retire_hold(LINE2, wait=True)
    assert ex._stop_why == "sticker peeled" and ex._stop_skin_rise_m is None
    ex._retract(None)
    assert plans == [(0.0, True)]


def test_finish_depth_stop_grants_wrist_rise_only_when_accepted_as_cancelled_winner(riding, monkeypatch):
    """When no prior stop won, _stopped() accepts _finish_depth_stop(active=...) on a non-stopping cancel (granting
    wrist rise), but never on a latch or when active is omitted (no fallback to op_now)."""
    ex = _arm_for_wrist_retract(riding, monkeypatch)
    plans = []
    monkeypatch.setattr(ex, "_retract_lift", lambda seed, d, fy, fm, gentle, clr: (
        plans.append((clr, gentle)) or SimpleNamespace(t=[0.0], q=[seed])
    ))
    monkeypatch.setattr(ex, "_stands_clear", lambda: False)
    monkeypatch.setattr(ex, "_tool_allows_free_yaw", lambda: False)

    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.0045]
    reason, for_dip = ex._stopped("cancelled", "", ex._finish_depth_stop(active=LINE2["id"]))
    assert not for_dip and "4.5 mm over" in reason
    ex._retract(None)
    assert plans == [(0.0, False)]

    plans.clear()
    ex._stop_why = None
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.0045]
    reason, for_dip = ex._stopped("cancelled", "", ex._finish_depth_stop())
    assert not for_dip and "4.5 mm over" in reason and ex._stop_skin_rise_m is None
    ex._retract(None)
    assert plans == [(0.0, True)]

    plans.clear()
    ex._stop_why = None
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.0045]
    reason, for_dip = ex._stopped("latched", "collision", ex._finish_depth_stop(active=LINE2["id"]))
    assert not for_dip and reason == "latched: collision" and ex._stop_skin_rise_m is None
    ex._retract(None)
    assert plans == [(0.0, True)]


def test_late_previous_stroke_or_prior_retry_attempt_stops_without_wrist_rise_credit(riding, monkeypatch, tmp_path):
    """A late moving-frame wrist rise from a previous stroke or an earlier retry/hold attempt sharing the same op_id
    still stops the page and sets _afresh=True, but never credits _stop_skin_rise_m at the current tip."""
    ex = _arm_for_wrist_retract(riding, monkeypatch)
    ex.run_dir = tmp_path
    plans = []
    monkeypatch.setattr(ex, "_retract_lift", lambda seed, d, fy, fm, gentle, clr: (
        plans.append((clr, gentle)) or SimpleNamespace(t=[0.0], q=[seed])
    ))
    monkeypatch.setattr(ex, "_stands_clear", lambda: False)
    monkeypatch.setattr(ex, "_tool_allows_free_yaw", lambda: False)

    # 1. Late reading from a different previous stroke (LINE while LINE2 is active)
    ex.io.q[:2] = LINE2["points_m"][1]
    ex.tracker.drawing_gap[(LINE["id"], 0.0)] = [0.0045]
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert LINE["id"] in (ex._stop_why or "") and ex._afresh is True and ex._stop_skin_rise_m is None
    ex._retract(None)
    assert plans == [(0.0, True)]

    # 2. Same op_id across retries / multiple depth holds using real Tracker attempt isolation
    plans.clear()
    ex._stop_why, ex._afresh = None, False
    ex.run_dir.mkdir(exist_ok=True, parents=True)
    trk = ex.tracker = ex_mod.track.Tracker(ex, None, None, {"tip_cam_m": [0, 0, 0.1]}, {"mode": "correct"})
    monkeypatch.setattr(trk, "while_drawing", lambda *a, **kw: False)
    trk.start_stroke(LINE2["id"])   # attempt 1
    trk._depth_gaps = [0.0045]
    fut_old = SimpleNamespace(done=lambda: True, result=lambda: {"moving": True, "skin_gap_m": 0.0045, "ride_m": 0.0})
    trk.pending.append((f"{LINE2['id']}-draw-1", LINE2["id"], np.zeros(2), np.zeros(2), 1.0, np.eye(3), 0, fut_old))
    trk._tag_attempt("_pending_attempt", fut_old)
    trk.start_stroke(LINE2["id"])   # attempt 2 on same op_id (e.g. retry or second depth hold)
    assert trk.take_depth_gaps() is None   # attempt 1's supplemental depth was dropped by start_stroke
    trk.drain()
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert LINE2["id"] in (ex._stop_why or "") and ex._afresh is True and ex._stop_skin_rise_m is None
    ex._retract(None)
    assert plans == [(0.0, True)]

    # 3. Untagged reading on a real tracker with _attempt counter must NOT bypass attempt ownership
    plans.clear()
    ex._stop_why, ex._afresh = None, False
    trk.drawing_gap[(LINE2["id"], 0.0)] = [0.0045]
    trk._gap_attempts.pop((LINE2["id"], 0.0), None)
    assert ex._owns_gap_rise(LINE2["id"], LINE2["id"], None) is False
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert LINE2["id"] in (ex._stop_why or "") and ex._afresh is True and ex._stop_skin_rise_m is None
    ex._retract(None)
    assert plans == [(0.0, True)]

    # 4. Reading submitted during current attempt 2 DOES earn wrist-rise credit
    plans.clear()
    ex._stop_why, ex._afresh = None, False
    fut_cur = SimpleNamespace(done=lambda: True, result=lambda: {"moving": True, "skin_gap_m": 0.0045, "ride_m": 0.0})
    trk.pending.append((f"{LINE2['id']}-draw-2", LINE2["id"], np.zeros(2), np.zeros(2), 2.0, np.eye(3), 0, fut_cur))
    trk._tag_attempt("_pending_attempt", fut_cur)
    trk.drain()
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert ex._stop_skin_rise_m == pytest.approx(0.0045)
    ex._retract(None)
    assert plans == [(0.0, False)]


def test_latched_retract_consumes_wrist_rise_once_while_pre_dispatch_fallbacks_share_it(riding, monkeypatch):
    """Planning fallbacks inside _retract_lift before the first motion dispatch all share that dispatch's gentle=False
    wrist decision, while a post-latch retry after an operator wait cannot reuse wrist rise and requires fresh overhead."""
    from tatbot_motion.clik import PlanError

    ex = _arm_for_wrist_retract(riding, monkeypatch)
    monkeypatch.setitem(ex.motion["approach"], "lift_first_m", 0.005)
    monkeypatch.setattr(ex, "_stands_clear", lambda: False)
    monkeypatch.setattr(ex, "_tool_allows_free_yaw", lambda: True)
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.0045]
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    assert ex._stop_skin_rise_m == pytest.approx(0.0045)

    now = [100.0]
    monkeypatch.setattr(ex, "clock", SimpleNamespace(now=lambda: now[0], utc=lambda: now[0]))
    ex.io.script = [("latched", 0, {"latched": 1.0}, ex.io.q.copy()), ("ok", 0, {}, ex.io.q.copy())]
    calls = []
    fail_first_plan = [True]

    def plan_lift(**kwargs):
        calls.append((kwargs["free_yaw"], kwargs["distance_m"], kwargs.get("gentle", True), kwargs["clearance_m"]))
        if fail_first_plan[0] and kwargs["free_yaw"]:
            fail_first_plan[0] = False
            raise PlanError("5-dof fallback before first dispatch")
        return SimpleNamespace(t=[0.0], q=[kwargs["q_seed"]])

    monkeypatch.setattr(tatbot_motion, "plan_lift", plan_lift)

    def resume(*args, **kw):
        now[0] += 30.0
        ex.io.unlatch()
        return rules.CONTINUE

    monkeypatch.setattr(ex, "wait_decision", resume)
    ex._retract(None)
    # First dispatch tried 5-DOF (failed) then 6-DOF fallback (succeeded), both with gentle=False.
    # Post-latch retry after 30 s wait has empty overhead and must revert to gentle=True.
    assert len(calls) == 3
    assert calls[0][2] is False and calls[1][2] is False
    assert calls[2][2] is True and calls[2][3] == 0.0

    # A post-latch retry CAN still use fresh overhead evidence observed after the wait.
    ex._stop_why = None
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [0.0045]
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    ex.io.script = [("latched", 0, {"latched": 1.0}, ex.io.q.copy()), ("ok", 0, {}, ex.io.q.copy())]
    moves = [[]]
    monkeypatch.setattr(ex, "_mark_moves", lambda *, since: moves[0])

    def resume_with_overhead(*args, **kw):
        now[0] += 30.0
        moves[0] = [(0.0, 0.0, np.eye(3), 0.005)]
        ex.io.unlatch()
        return rules.CONTINUE

    monkeypatch.setattr(ex, "wait_decision", resume_with_overhead)
    calls.clear()
    ex._retract(None)
    assert len(calls) == 2 and calls[0][2] is False and calls[1][2] is False


def test_wrist_ring_inside_fitted_extent_but_tip_outside_keeps_gentle_and_preserves_overhead(riding, monkeypatch):
    """At a fitted HeightField edge where the wrist ring overlaps the field (z=-4 mm) while the tip stands outside
    the extent (where _over_setup falls back to the page plane z=0), wrist rise must be ignored so a clear tip keeps
    gentle=True; fresh overhead evidence still controls overhead-only behavior."""
    from tatbot_motion.surface import HeightField

    field = HeightField((-0.030, -0.030, 0.010, 0.030), np.full((4, 4), -0.004))
    ex = _arm_for_wrist_retract(riding, monkeypatch, field=field, tip=(0.011, 0.0, 0.002))
    plans = []
    monkeypatch.setattr(ex, "_retract_lift", lambda seed, d, fy, fm, gentle, clr: (
        plans.append((clr, gentle)) or SimpleNamespace(t=[0.0], q=[seed])
    ))
    monkeypatch.setattr(ex, "_stands_clear", lambda: False)
    monkeypatch.setattr(ex, "_tool_allows_free_yaw", lambda: False)

    theta = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    ring = np.column_stack([0.011 + 0.012 * np.cos(theta), 0.012 * np.sin(theta), np.full(160, 0.0005)])
    gap = ex_mod.curved.skin_gap(ex.setup_surface(), ring)
    assert gap == pytest.approx(0.0045)
    assert ex._over_setup(ex.tcp()[:3, 3]) == pytest.approx(0.002)
    assert ex.setup_surface().contains(ex.tcp()[:3, 3]) is False

    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [gap]
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    ex._retract(None)
    assert plans == [(0.0, True)]

    # Overhead-only behavior is preserved when overhead reports a rise above the tip
    plans.clear()
    ex._stop_why = None
    ex.tracker.drawing_gap[(LINE2["id"], 0.0)] = [gap]
    ex._read_under(LINE2, SimpleNamespace(t=[0.0], arc_m=[0.0]), 0, {"moved": 0.0})
    monkeypatch.setattr(ex, "_mark_moves", lambda *, since: [(0.0, 0.0, np.eye(3), 0.005)])
    ex._retract(None)
    assert plans == [(0.0, False)]


def _capture_retract_for_boundary(ex, monkeypatch):
    from tatbot_motion.surface import HeightField

    class _WithdrawalCapturedError(Exception):
        pass

    ex.camera = np.eye(4)
    ex.surface_field = HeightField((-0.05, -0.05, 0.05, 0.05), np.zeros((4, 4)))
    ex._surface_chart = None
    plans = []
    monkeypatch.setattr(ex, "_mark_moves", lambda *, since: [])
    monkeypatch.setattr(ex, "_stands_clear", lambda: False)

    def plan(seed, direction, free_yaw, first_m, gentle, clearance):
        assert ex.machine.is_off()
        plans.append((gentle, clearance))
        return SimpleNamespace(t=[0.0], q=[seed])

    monkeypatch.setattr(ex, "_retract_lift", plan)

    def stop_at_clear_view(ledger, *, after_retract=False):
        assert after_retract
        raise _WithdrawalCapturedError

    monkeypatch.setattr(ex, "clear_view", stop_at_clear_view)
    return plans, _WithdrawalCapturedError


def test_completed_pen_down_join_late_wrist_fit_reacquires_with_gentle_retract(riding, monkeypatch, tmp_path):
    """A late wrist depth fit drained in _track_lift() after a completed stroke is already recorded as done interrupts
    for fresh setup (_afresh) without promoting _pending_gap_rise into a fast retract."""
    from concurrent.futures import Future

    ex, ledger = riding.ex, riding.ledger
    plans, captured = _capture_retract_for_boundary(ex, monkeypatch)
    op = LINE
    program = {"ops": [op, CONT]}
    ex.run_dir = tmp_path
    tr = ex.tracker = ex_mod.track.Tracker(ex, None, None, {"tip_cam_m": [0, 0, 0.1]}, {"mode": "correct"})
    ex._ride = (op["id"], 0.0)
    traj = line_traj(op)
    sent = ex.trimmed(traj, 0.0)
    monkeypatch.setattr(ex, "_prepare_stroke", lambda *a: ("ready", traj, sent))
    monkeypatch.setattr(ex, "preplan", lambda *a, **kw: None)
    q_end = ex.io.q.copy()
    q_end[:3] = [0.020, 0.0, 0.002]
    ex.io.script = [("ok", len(traj.t) - 1, {}, q_end)]
    fit = Future()

    def start_fit():
        assert tr._depth_owner == (op["id"], ex._ride)
        tr._depth_read = (op["id"], ex.clock.now(), fit)

    ex.io.at_tick[0] = start_fit
    ex.io.at_tick[len(traj.t) - 1] = lambda: fit.set_result((0.0, 0.0045))
    with pytest.raises(captured):
        ex.stroke(program, 0, ledger)
    assert any(r["event"] == "done" and r["op"] == op["id"] for r in ledger.rows())
    assert ex._stop_why is None
    assert ex._afresh
    assert ex._stop_skin_rise_m is None
    assert plans == [(True, 0.0)]


@pytest.mark.parametrize("ready", ["retirement_before_wait", "retirement_after_lift"])
def test_latched_depth_hold_never_grants_pre_latch_wrist_rise_after_continue(drawing, monkeypatch, ready):
    """A pre-latch wrist depth fit on a latched depth hold (whether ready before _answer_latch or finishing after
    lift_off) still records the move and reacquires afresh, but never skips the gentle retract start after Continue."""
    from concurrent.futures import Future

    ex, program, tracker, op = _hold_with_tracker(drawing, monkeypatch)
    plans, captured = _capture_retract_for_boundary(ex, monkeypatch)
    monkeypatch.setattr(ex, "plan", lambda program, op, *a, **kw: line_traj(op))
    now = [100.0]
    monkeypatch.setattr(ex, "clock", SimpleNamespace(now=lambda: now[0], utc=lambda: now[0]))
    ex._depth_trips = {}
    fit = Future()
    gap = 0.0045 if ready == "retirement_before_wait" else 0.030

    def last_tick():
        assert tracker._depth_owner == (op["id"], ex._ride)
        tracker._depth_read = (op["id"], ex.clock.now(), fit)
        if ready == "retirement_before_wait":
            fit.set_result((0.0, gap))

    ex.io.at_tick[50] = last_tick
    q_latched = ex.io.q.copy()
    q_latched[:3] = [0.0, 0.0, 0.002]
    ex.io.script = [("latched", 50, {"latched": 1.0}, q_latched)]
    waits = []

    def resume(*args, **kwargs):
        assert ex.io.latched
        now[0] += 30.0
        waits.append(now[0])
        if not fit.done():
            fit.set_result((0.0, gap))
        ex.io.unlatch()
        return rules.CONTINUE

    monkeypatch.setattr(ex, "wait_decision", resume)
    with pytest.raises(captured):
        ex._depth_sample(program, 2, 0.0, [0.0, 0.0], (1, 1), drawing.ledger)
    assert waits == [130.0]
    assert f"{gap * 1000:.1f} mm over" in (ex._stop_why or "")
    assert ex._afresh
    assert plans == [(True, 0.0)]


def test_user_cancelled_depth_hold_records_move_without_retaining_wrist_rise(drawing, monkeypatch):
    """A user-cancelled depth hold records a ready move reason without leaving _stop_skin_rise_m set."""
    from concurrent.futures import Future

    ex, program, tracker, op = _hold_with_tracker(drawing, monkeypatch)
    plans, _ = _capture_retract_for_boundary(ex, monkeypatch)
    monkeypatch.setattr(ex, "plan", lambda program, op, *a, **kw: line_traj(op))
    ex._depth_trips = {}

    def stop():
        fit = Future()
        fit.set_result((0.0, 0.0045))
        tracker._depth_read = (op["id"], ex.clock.now(), fit)
        ex.cancelled = lambda: True

    ex.io.at_tick[50] = stop
    with pytest.raises(ex_mod.Cancelled):
        ex._depth_sample(program, 2, 0.0, [0.0, 0.0], (1, 1), drawing.ledger)
    assert not plans and ex.machine.is_off()
    assert "4.5 mm over" in (ex._stop_why or "")
    assert ex._stop_skin_rise_m is None


@pytest.mark.parametrize("ready, expected_gentle", [("before_lift", False), ("after_lift", True)])
def test_taken_depth_hold_grants_wrist_rise_only_before_withdrawal(drawing, monkeypatch, ready, expected_gentle):
    """On a normal taken depth hold, a rising fit ready at wait=False while still down skips gentle retract; a late fit
    finishing during wait=True after lift_off still reacquires afresh but keeps gentle=True."""
    from concurrent.futures import Future

    ex, program, tracker, op = _hold_with_tracker(drawing, monkeypatch)
    plans, captured = _capture_retract_for_boundary(ex, monkeypatch)
    monkeypatch.setattr(ex, "plan", lambda program, op, *a, **kw: line_traj(op))
    ex._depth_trips = {}
    fit = Future()
    gap = 0.0045 if ready == "before_lift" else 0.030

    def take_at_tick():
        assert tracker._depth_owner == (op["id"], ex._ride)
        tracker._depth_read = (op["id"], ex.clock.now(), fit)
        if ready == "before_lift":
            fit.set_result((0.0, gap))
        ex._depth_keyed_m = ex.trim_target()

    ex.io.at_tick[50] = take_at_tick
    q_down = ex.io.q.copy()
    q_down[:3] = [0.0, 0.0, 0.002]
    ex.io.script = [("cancelled", 50, {}, q_down)]
    orig_lift_off = ex.lift_off

    def finish_during_lift(what, ledger=None):
        orig_lift_off(what, ledger)
        if not fit.done():
            fit.set_result((0.0, gap))

    monkeypatch.setattr(ex, "lift_off", finish_during_lift)
    with pytest.raises(captured):
        ex._depth_sample(program, 2, 0.0, [0.0, 0.0], (1, 1), drawing.ledger)
    assert f"{gap * 1000:.1f} mm over" in (ex._stop_why or "")
    assert ex._afresh
    assert plans == [(expected_gentle, 0.0)]


@pytest.mark.parametrize("refusal", ["plan_error", "clearance"])
def test_a_lift_without_its_gentle_start_keeps_it_off_on_the_6dof_fallback(setup, monkeypatch, refusal):
    """When the 5-DOF free-yaw lift fails to plan or its clearance refuses it, the 6-DOF lift tried next is planned
    with gentle=False too."""
    from tatbot_motion.clik import PlanError

    ex, calls = setup.ex, []

    def plan_lift(**kwargs):
        calls.append(kwargs)
        if kwargs.get("free_yaw") and refusal == "plan_error":
            raise PlanError("no 5-DOF lift")
        return SimpleNamespace(q="5-DOF" if kwargs.get("free_yaw") else "6-DOF")

    monkeypatch.setattr(tatbot_motion, "plan_lift", plan_lift)
    monkeypatch.setattr(ex, "knots", lambda traj: traj)
    monkeypatch.setattr(ex.io, "clearance", lambda arm, q: "the unwound wrist hits" if q == "5-DOF" else None,
                        raising=False)
    traj = ex._plan_lift_with_yaw_fallback(q_seed=np.zeros(7), direction=np.array([0.0, 0.0, 1.0]), distance_m=0.06,
                                           free_yaw=True, free_yaw_after_m=0.003, gentle=False, clearance_m=0.0)
    assert traj.q == "6-DOF"
    assert [kw.get("free_yaw", False) for kw in calls] == [True, False]
    assert all(kw["gentle"] is False for kw in calls)


# a 20 x 30 mm drawing's centre and corners: where its strokes' holds stand in these tests
CURVED_HOLDS = [[0.0, 0.0], [-0.01, -0.015], [0.01, -0.015], [0.01, 0.015], [-0.01, 0.015]]


def _curved_executor(setup, monkeypatch):
    """An executor on the real arm with page.surface.mode fitted over a page at the base's origin, and five gauge holds
    over a forearm of 40 mm radius (its crest along page y) at a 20 x 30 mm drawing's corners and centre: its strokes'
    holds (_stroke_hold), recorded as _gauge_point records them."""
    import copy

    from tatbot_session import curved

    ex = setup.ex
    ex.run_dir = setup.ledger.path.parent if hasattr(setup.ledger, "path") else None
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"] = "real"
    ex.stack["page"].update(size_m=[0.083, 0.127], surface={"mode": "fitted"})
    ex.camera, ex.correction = np.eye(4), np.eye(4)
    program = {"ops": [{"op": "stroke", "id": "s0", "points_m": [[-0.01, -0.015], [0.01, 0.015]]}]}
    holds = np.array(CURVED_HOLDS)
    radius = 0.040

    def skin(xy):
        return np.sqrt(radius ** 2 - np.atleast_2d(xy)[:, 0] ** 2) - radius
    rng = np.random.default_rng(3)
    ex.page_record = {"gauge": [], "touches": []}
    for k, xy in enumerate(holds):
        around = xy + rng.uniform(-0.02, 0.02, (1200, 2))
        ex._patches[k] = np.c_[around, skin(around) + rng.normal(0, 0.0002, len(around))]
        point = [*xy, float(skin(xy)[0])]
        ex.page_record["gauge"].append({"touch": k, "xy": xy.tolist(), "point": point})
        ex.page_record["touches"].append({"xy": xy.tolist(), "contact": point, "method": "wrist gauge"})
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    monkeypatch.setattr(curved, "load_turn", lambda arm: None)          # no calibrated camera turn: fitted per setup
    return ex, program, skin


def test_a_curved_pages_touches_carry_no_plane_for_a_later_run_to_start_from(setup, monkeypatch):
    """A curved page's trips over a 40 mm forearm are no paper's height: their mean stands mm under the crest. The
    carried record keeps the ready pose and the print, not a plane, and a later run on that print takes no height
    from it, whatever its page.surface.mode."""
    ex, _, _ = _curved_executor(setup, monkeypatch)
    for touch in ex.page_record["touches"]:
        touch["tcp"] = geometry.translation(touch["contact"]).tolist()
    ex._carry_paper(np.eye(4), {"pattern_id": "constellation-forearm"})
    assert ex.carried["plane"] is None and ex.carried["pattern_id"] == "constellation-forearm"
    carried = ex._carried_paper(np.eye(4), {"pattern_id": "constellation-forearm"})
    assert carried is not None and "offset_m" not in carried


@pytest.mark.parametrize("mode", [tatbot_motion.HOVER, tatbot_motion.RIDE, tatbot_motion.PRESS])
def test_curved_continuation_checks_the_start_along_the_configured_pen_axis(setup, monkeypatch, mode):
    """A continuation joins where its pen stands at its start: square to the page under pen_lean_deg 90 when the pen
    hovers or rides, along the skin's normal when it presses (_on_surface turns a press to every normal). The pen is
    motion.yaml's pen.mode, as prepare_pen makes it."""
    ex, program, _ = _curved_executor(setup, monkeypatch)
    ex.stack["page"]["surface"]["pen_lean_deg"] = 90.0
    ex.motion = {**MOTION, "pen": {**MOTION["pen"], "mode": mode}}
    ex._install_surface(ex._fit_surface(program, ex.used()))
    ex.pen = tatbot_motion.PenDown(mode, 0.006, 0.0)   # 6 mm off: the two axes' starts 1.9 mm apart at 17.5 deg
    monkeypatch.setattr(tatbot_motion, "joins", tatbot_motion.plan.joins)
    op = {**LINE, "continues": True, "points_m": [[0.012, 0.0], [0.012, 0.01]]}
    surface = ex.surface()
    skin, normal = surface.lift(op["points_m"][:1])
    square = surface.base[:3, 2]
    tips = {"square": skin[0] + square * (ex.pen.height_m / (square @ normal[0])),
            "normal": skin[0] + ex.pen.height_m * normal[0]}
    axis = "normal" if mode == tatbot_motion.PRESS else "square"
    for along, tip in tips.items():
        ex.io.q[:3] = tip
        assert ex._joins(op, 0.0) == (along == axis), along


@pytest.mark.parametrize("mode, configured, planned", [(tatbot_motion.PRESS, 90.0, 0.0), (tatbot_motion.PRESS, 9.0, 0.0),
                                                       (tatbot_motion.RIDE, 90.0, 90.0), (tatbot_motion.RIDE, 9.0, 9.0),
                                                       (tatbot_motion.HOVER, 90.0, 90.0), (tatbot_motion.HOVER, 30.0, 30.0)])
def test_a_pressed_pen_turns_to_every_normal_and_ride_and_hover_keep_the_lean(setup, monkeypatch, mode, configured,
                                                                              planned):
    """On a curved page a press plans with the pen turned to the skin's every normal (max_deg 0) whatever
    page.surface.pen_lean_deg says, its smoothing kept; ride and hover plan with the configured lean."""
    ex, program, _ = _curved_executor(setup, monkeypatch)
    ex.stack["page"]["surface"].update(pen_lean_deg=configured, pen_lean_smooth_m=0.004)
    ex.motion = {**MOTION, "pen": {**MOTION["pen"], "mode": mode}}
    assert ex._on_surface() == {}                                        # nothing fitted: no lean either
    ex._install_surface(ex._fit_surface(program, ex.used()))
    assert ex._on_surface()["lean"] == tatbot_motion.PenLean(planned, 0.004)


def test_a_curved_page_fits_the_holds_skin_and_plans_on_it(setup, monkeypatch, tmp_path):
    ex, program, skin = _curved_executor(setup, monkeypatch)
    assert ex._on_surface() == {}                                        # nothing fitted yet: the plane's calls
    ex.run_dir = tmp_path
    ex._placing = {"cam": ex.camera, "prior": ex.used(), "kept": ex.camera, "found": (ex.camera, {}),
                   "sources": [], "cfg": {}, "warn_m": .002, "info": {}}
    ex._place_by_holds(program, setup.ledger, [np.asarray(t["contact"]) for t in ex.page_record["touches"]])
    grid = np.stack(np.meshgrid(np.linspace(-0.01, 0.01, 5), np.linspace(-0.015, 0.015, 5)), -1).reshape(-1, 2)
    surface = ex._on_surface()["surface"]
    assert not surface.flat and np.allclose(surface.base, ex.used())
    points, _ = surface.lift(grid)
    assert np.max(np.abs(points[:, 2] - skin(points[:, :2]))) < 0.0002
    assert ex.page_record["surface"]["report"]["holds"] == 5
    with np.load(tmp_path / "surface.npz") as saved:
        assert set(saved.files) == {f"hold{i}" for i in ex._patches}
        for i, patch in ex._patches.items():
            np.testing.assert_array_equal(saved[f"hold{i}"], patch)
    assert any(text.startswith("surface: a field (stiffness") for _, _, text in setup.node.events)
    ex.io.q = np.array([0.0, 0.0, 0.005, 0, 0, 0, 0])                     # FakeKin: the tip at q[:3], over the crest
    assert ex._height() == pytest.approx(0.005, abs=1e-4)
    page = {"camera_at_setup": np.eye(4).tolist(), "correction": ex.correction.tolist(),
            "surface": ex.page_record["surface"]}
    ex.surface_field = None
    ex.stack["page"]["source"] = "fixed"
    assert ex.restore_page(page) and ex.surface_field is not None        # a resume keeps the shape


def test_a_curved_page_takes_the_wrist_cameras_turn_out_of_its_patches(setup, monkeypatch):
    """A camera mounting turned 3.5 deg turns every hold's patch about its tip (on the forearm, 2026-10-07, the
    patches put the crest 3 mm off): the tilt is fitted with the field and taken out, and the field is the skin
    again. A hold whose frames disagreed at every try gives its skin, never its point (here 3 mm off)."""
    from tatbot_session import curved

    ex, program, skin = _curved_executor(setup, monkeypatch)
    turn = np.array([0.004, -0.061])
    for record in ex.page_record["gauge"]:
        tip = np.r_[record["point"][:2], record["point"][2] + 0.010]
        record["tcp"] = np.block([[np.eye(3), tip[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]).tolist()
        ex._patches[record["touch"]] = curved._turned(ex._patches[record["touch"]], tip, turn)
    ex.page_record["gauge"].append({**ex.page_record["gauge"][0], "touch": 5, "spread_m": 0.0027,
                                    "heights_m": [0.008, 0.009, 0.010, 0.0105, 0.0107],
                                    "point": [*ex.page_record["gauge"][0]["point"][:2], 0.003]})
    ex.page_record["gauge"][1].update(spread_m=0.0009, heights_m=[0.0091, 0.0100, 0.0101, 0.0103, 0.0100])
    ex._patches[5] = ex._patches[0].copy()
    ex._install_surface(ex._fit_surface(program, ex.used()))
    report = ex.page_record["surface"]["report"]
    assert np.allclose(report["camera_tilt_rad"], -turn, atol=0.003)
    assert report["holds"] == 6 and report["gauged"] == 5                # the disagreeing hold: its skin, no point
    assert report["residual_m"][-1] is None and report["loo_m"][-1] is None
    grid = np.stack(np.meshgrid(np.linspace(-0.01, 0.01, 5), np.linspace(-0.015, 0.015, 5)), -1).reshape(-1, 2)
    assert np.max(np.abs(ex.surface_field(grid) - skin(grid))) < 0.0002


def test_a_calibrated_camera_turn_is_not_fitted_again(setup, monkeypatch):
    """With the camera's turn calibrated (gauge turn) the patches come turned from hold_patch: the field is fitted on
    them as they are, and the turn left in them is reported, never applied."""
    from tatbot_session import curved

    ex, program, skin = _curved_executor(setup, monkeypatch)
    monkeypatch.setattr(curved, "load_turn", lambda arm: np.zeros(3))
    for record in ex.page_record["gauge"]:
        tip = np.r_[record["point"][:2], record["point"][2] + 0.010]
        record["tcp"] = np.block([[np.eye(3), tip[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]).tolist()
    ex._install_surface(ex._fit_surface(program, ex.used()))
    report = ex.page_record["surface"]["report"]
    assert report["turn"] == "calibrated" and np.allclose(report["camera_tilt_rad"], 0.0, atol=0.002)
    grid = np.stack(np.meshgrid(np.linspace(-0.01, 0.01, 5), np.linspace(-0.015, 0.015, 5)), -1).reshape(-1, 2)
    assert np.max(np.abs(ex.surface_field(grid) - skin(grid))) < 0.0002


def test_a_curved_pages_holds_stand_at_the_gauges_own_height(setup, monkeypatch):
    """The overhead's page sat 4-6 mm over the forearm's skin: a hold whose tip stands more than 2 mm off the full
    height over the skin is held again there, and the holds after it start 5 mm over there and come down a step."""
    from tatbot_session import config, gauge

    ex, program, skin = _curved_executor(setup, monkeypatch)
    ex.stack["page"]["height"] = {"gauge": "use"}
    ex.prior_correction, ex.page_record["touches"], ex._patches = np.eye(4), [], {}   # no skin: square to the page
    monkeypatch.setattr(ex, "HOLD_NEAR_M", 0.0)                                      # nor a reading (_skin_near)
    cal = Path(setup.ex.repo) / "cal.json"
    cal.write_text(json.dumps({"measured_with": "x"}))
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: cal)
    monkeypatch.setattr(config, "fitted_tool", lambda repo, arm: "x")
    hovers = []

    def hold(i, xy, hover, prior, heading, cal, ledger=None, frame=None):
        hovers.append(round(hover, 6))
        ex.page_record["gauge"].append({"touch": i, "xy": list(xy), "point": [*xy, 0.0], "height_m": hover + 0.005,
                                        "spread_m": 0.0002, "heights_m": [hover + 0.005] * 5,
                                        "tcp": np.eye(4).tolist(), "q": [0.0] * 7})
        return ex.page_record["gauge"][-1]
    monkeypatch.setattr(ex, "_gauge_hold", hold)
    ex.page_record["gauge"] = []
    for i in range(2):
        assert ex._gauge_point(i, [0.0, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4)) is not None
    assert hovers == [0.010, 0.005, 0.010, 0.005] and ex._hold_low == pytest.approx(0.005)


def test_a_curved_pages_watch_measures_from_the_overheads_median_and_its_own_scatter(setup, monkeypatch):
    """On the forearm single overhead poses scattered +-5 deg: the watch's reference is the median of the poses during
    the setup, and a still forearm's scatter neither sets the page up again nor moves it."""
    ex, program, skin = _curved_executor(setup, monkeypatch)

    def turned(deg, dx=0.0):
        pose = geometry.translation([0.3 + dx, 0.0, 0.0])
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        pose[:2, :2] = [[c, -s], [s, c]]
        return pose
    ex.overhead, ex.overhead_at, ex.slid = turned(-5.0), 0.0, np.eye(4)
    ex.camera = ex.overhead
    poses = [turned(d, dx) for d, dx in ((1.0, 0.001), (-2.0, -0.002), (0.5, 0.0), (3.0, 0.002), (-1.0, -0.001))]
    monkeypatch.setattr(ex.node, "measured_pages", lambda arm, since: poses, raising=False)
    ex.overhead = ex._steady_overhead()
    assert np.allclose(ex.overhead[:3, 3], [0.3, 0.0, 0.0], atol=1e-6)
    assert abs(np.degrees(np.arctan2(ex.overhead[1, 0], ex.overhead[0, 0])) - 0.5) < 1e-6
    ex.stack["page"]["track"] = {}
    poses[:] = [turned(d, dx) for d, dx in ((3.5, 0.003), (-4.0, -0.003), (3.0, 0.002), (-3.0, 0.0), (4.0, 0.003))]
    calls = []
    monkeypatch.setattr(ex, "_reacquire", lambda *a, **k: calls.append("reacquire"))
    monkeypatch.setattr(ex, "_follow_sheet", lambda *a, **k: calls.append("follow"))
    monkeypatch.setattr(ex, "_hover_on", lambda: False)
    monkeypatch.setattr(ex, "_corrects", lambda: True)
    ex._watch_sheet(program, {"id": "s1"}, 0.0, None)
    assert calls == []
    # one stray pose 12 deg off, the arm over the print: the median of the newest stands, the run goes on
    ex.node.page_pose_live = True
    ex.stack["page"].update(source="constellation")
    monkeypatch.setattr(ex.node, "camera_page", lambda arm: (turned(12.5), {}), raising=False)
    poses.append(turned(12.5))
    ex.refresh_page(program, None)
    assert calls == []


def _stroke_holding(setup, monkeypatch):
    """A curved page, its strokes' holds stubbed (_hold_once: a contact at the place asked, as
    _gauge_point records it) and the page's placing recorded: (ex, the holds made, the placings, the seeds)."""
    import copy

    ex = setup.ex
    ex.stack = copy.deepcopy(STACK)
    ex.stack["page"].update(size_m=[0.083, 0.127], surface={"mode": "fitted"})
    ex._sensing = SimpleNamespace(wrist="real", ready=lambda arm: True)
    ex.camera, ex.correction, ex.page_record = np.eye(4), np.eye(4), {"gauge": [], "touches": []}
    held, placed, seeded = [], [], []

    def hold_once(touch, xy, ledger):
        held.append((touch, tuple(np.round(xy, 4))))
        ex.page_record["gauge"].append({"touch": touch, "xy": list(xy), "point": [*xy, 0.0]})
        ex.page_record["touches"].append({"xy": list(xy), "contact": [*xy, 0.0], "method": "wrist gauge"})
        return [np.r_[xy, 0.0]]
    monkeypatch.setattr(ex, "_hold_once", hold_once)
    monkeypatch.setattr(ex, "_place_by_holds", lambda program, ledger, contacts: placed.append(len(contacts)))
    monkeypatch.setattr(ex, "_joins", lambda op, from_arc: False)
    monkeypatch.setattr(ex, "workspace", lambda: {})
    ex.tracker = SimpleNamespace(seed=lambda since, alone=(): seeded.append(since), drop_skin=lambda: None)
    return ex, held, placed, seeded


def _stroke_at(name, x, y):
    return {"op": "stroke", "id": name, "closed": False, "points_m": [[x, y], [x + 0.005, y]]}


def test_a_page_no_hold_has_placed_is_held_across_the_design_first_then_at_the_strokes_start(setup, monkeypatch):
    """One hold's skin cannot tell the wrist camera's tilt from the skin's slope, and a one-hold field stood 1.5-1.8 mm
    under the skin across a 50 mm triskele (run 1451, 2026-11-19), and one stood a bottle's skin 50 deg off it 12 mm out
    (run 94a5, 2026-11-22). A page with no hold since the last move holds at the farthest point of a stroke still to
    draw, past FAR_HOLD_M, then at this stroke's start (where its hover reads), and is placed on both; a stroke whose
    start lies near it then shares its hold, and a page already held takes one hold, as before."""
    ex, held, placed, seeded = _stroke_holding(setup, monkeypatch)
    ops = [_stroke_at("s0000", -0.020, -0.017), _stroke_at("s0001", -0.010, -0.010), _stroke_at("s0002", 0.022, 0.015)]
    program = {"ops": ops}
    ex._stroke_hold(program, ops[0], 0.0, setup.ledger)
    assert held == [(0, (0.027, 0.015)), (1, (-0.020, -0.017))] and placed == [2] and len(seeded) == 1   # its far end
    assert "and one across the design at (+27.0, +15.0) mm; the page placed on 2 holds" in setup.node.events[-1][2]
    ex._stroke_hold(program, ops[2], 0.0, setup.ledger)   # its start was held across the design: shared
    assert len(held) == 2
    ex.page_record = {"gauge": [], "touches": []}   # a move's fresh page: across it again, from the stroke now drawn
    ex._stroke_hold(program, ops[1], 0.0, setup.ledger)
    assert held[2:] == [(0, (0.027, 0.015)), (1, (-0.010, -0.010))]
    near = {"ops": [_stroke_at("s0003", 0.0, 0.0), _stroke_at("s0004", 0.012, 0.0)]}
    ex.page_record = {"gauge": [], "touches": []}
    ex._stroke_hold(near, near["ops"][0], 0.0, setup.ledger)   # starts 12 mm apart, the design 17 mm: its far end
    assert held[4:] == [(0, (0.017, 0.0)), (1, (0.0, 0.0))]
    ex._stroke_hold(near, near["ops"][1], 0.0, setup.ledger)   # within HOLD_SHARE_M of both: shared
    assert len(held) == 6
    tiny = {"ops": [_stroke_at("s0005", 0.0, 0.0), _stroke_at("s0006", 0.002, 0.0)]}
    ex.page_record = {"gauge": [], "touches": []}
    ex._stroke_hold(tiny, tiny["ops"][0], 0.0, setup.ledger)   # all within FAR_HOLD_M: one hold
    assert held[6:] == [(0, (0.0, 0.0))]


def test_warmup_holds_seeds_up_to_four_non_collinear_points_across_curved_design(setup, monkeypatch):
    """With page.surface.warmup_holds=4, an unplaced curved page adds up to two perpendicular flank holds
    past FAR_HOLD_M of the start->far axis so PageSurface and PageFilter's 2x2 gradient are seeded before stroke 1."""
    ex, held, placed, seeded = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"]["warmup_holds"] = 4
    ops = [
        _stroke_at("s0000", -0.015, -0.025),
        _stroke_at("s0001", 0.015, -0.020),
        _stroke_at("s0002", -0.016, 0.020),
        _stroke_at("s0003", 0.015, 0.025),
    ]
    ex._stroke_hold({"ops": ops}, ops[0], 0.0, setup.ledger)
    assert len(held) == 4 and placed == [4] and len(seeded) == 1
    assert held[-1][1] == (-0.015, -0.025)   # ends at stroke start
    assert "3 across the design" in setup.node.events[-1][2]


def test_each_strokes_start_gets_a_hold_before_it_descends_shared_within_reach(setup, monkeypatch):
    """The owner (2026-11-19): no holds in the set-up, one at each stroke's start just before it descends. A stroke
    whose start lies past HOLD_SHARE_M of every hold since the last move gets one there; the page is placed again on the
    holds so far, the hold read into the tracker, and a page row kept. A two-stroke program makes one hold when its
    starts lie 12 mm apart, two at 30 mm."""
    ex, held, placed, seeded = _stroke_holding(setup, monkeypatch)
    for op in (_stroke_at("s0000", 0.0, 0.0), _stroke_at("s0001", 0.012, 0.0)):
        ex._stroke_hold({"ops": []}, op, 0.0, setup.ledger)
    assert held == [(0, (0.0, 0.0))] and placed == [1] and len(seeded) == 1
    assert setup.ledger.rows()[-1]["event"] == "page"
    assert "s0000: its hold at its start (none within 20 mm since the last move)" in setup.node.events[-1][2]
    ex._stroke_hold({"ops": []}, _stroke_at("s0002", 0.030, 0.0), 0.0, setup.ledger)
    assert held[-1] == (1, (0.03, 0.0)) and placed == [1, 2]


def test_a_stroke_whose_hold_reads_no_skin_goes_down_nowhere(setup, monkeypatch):
    """No stroke descends without a hold covering its start: one that reads nothing ends the goal (a needle's depth
    unknown)."""
    ex, held, placed, _ = _stroke_holding(setup, monkeypatch)
    monkeypatch.setattr(ex, "_hold_once", lambda touch, xy, ledger: [])
    with pytest.raises(RuntimeError, match="s0000's hold read no skin at its start"):
        ex._stroke_hold({"ops": []}, _stroke_at("s0000", 0.0, 0.0), 0.0, setup.ledger)
    assert not placed


def _moving(ex, monkeypatch, done):
    """The set-up a move makes mid-draw (_reacquire), recorded in `done` as it goes: the lift, the view cleared, the
    wait for the sheet still, then the page set up ("afresh": nothing of the page before kept) on its holds' tracker."""
    monkeypatch.setattr(ex, "_retract", lambda ledger: done.append("lift"))
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None, *, after_retract: done.append("clear"))
    monkeypatch.setattr(ex, "_wait_still", lambda program, ledger: done.append("still"))
    tracker = ex.tracker
    monkeypatch.setattr(ex, "_stop_tracking", lambda: None)
    monkeypatch.setattr(ex, "_start_tracking", lambda program, ledger, since: setattr(ex, "tracker", tracker))

    def new_page(program, touch, ledger):   # setup_page's: afresh after a move or on a curved page
        done.append("afresh" if ex._afresh or ex._curved() else "kept")
        ex._afresh, ex.page_record = False, {"gauge": [], "touches": []}   # a page set up afresh: no holds
    monkeypatch.setattr(ex, "_new_page", new_page)
    ex._goal_touch = False


def _placement_holds(setup, monkeypatch):
    """Real hold placement on a measured print, with a stationary camera mounting turn."""
    import copy

    ex = setup.ex
    ex.stack = copy.deepcopy(STACK)
    ex.stack["page"].update(source="fixed", surface={"mode": "fitted"})
    ex._sensing = SimpleNamespace(wrist="real", ready=lambda arm: True)
    monkeypatch.setattr(ex_mod.curved, "load_turn", lambda arm: None)
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    ex.camera = ex.overhead = np.eye(4)
    ex.clock = Ticking(10)
    ex.node.page_info = {"source": "measured", "measured_age_s": 0.0}
    marks, ex._printed = _tile_seen()
    ex.node.marks = [(9., marks), (10., marks)]
    ex._placing = {"cam": ex.camera, "prior": ex.camera, "kept": None, "found": (ex.camera, {}), "sources": [],
                   "cfg": {}, "warn_m": .002, "info": {}}
    ex.page_record = {"gauge": [], "touches": []}
    xy = np.array([[-.012, -.009], [.012, -.009], [0., .012]])
    grid = np.linspace(-.021, .021, 15)
    points = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    for i, centre in enumerate(xy):
        p = centre + points
        pt = np.r_[centre, .005 + centre @ [.12, .05]]
        tcp = geometry.translation(pt + [0, 0, .010])
        ex._patches[i] = ex_mod.curved.untilt(ex.camera, np.c_[p, .005 + p @ [.12, .05]],
                                              tcp[:3, 3], [-.004, .061])
        ex.page_record["gauge"].append({"touch": i, "xy": centre.tolist(), "point": pt.tolist(), "tcp": tcp.tolist(),
                                        "print": {"tip_m": [centre[0] + .003, centre[1], .010],
                                                  "turn_rad": 0., "margin": 1., "markers": 6}})
        ex.page_record["touches"].append({"xy": centre.tolist(), "contact": pt.tolist(), "tcp": tcp.tolist(),
                                          "method": "wrist gauge"})
    return ex, [np.array(t["contact"]) for t in ex.page_record["touches"]]


def test_final_watch_measures_the_move_in_the_proposed_page(setup, monkeypatch):
    ex, contacts = _placement_holds(setup, monkeypatch)
    program = {"ops": [LINE]}
    ex._watching = ex._watched = True
    ex._watch_pts = ex._drawing(program)
    ex.marks = ex.node.marks[-1][1]
    ex.node.marks = [(t, _tile_seen(lift=.00402)[0]) for t in (8., 9., 10.)]
    assert "along its normal" in ex._overhead_moved()  # 4.02 mm along the initial setup plane's normal
    assert ex.run_dir is None
    ex._place_by_holds(program, setup.ledger, contacts)
    assert ex.surface_field is not None
    assert ex.page_record["holds"]["used"]
    np.testing.assert_array_equal(ex.used(), ex.page_record["surface"]["base_from_page"])
    assert .00402 * ex.used()[2, 2] < ex.WATCH_RISE_M  # same exposures, projected onto the fitted plane


def test_incomplete_patch_archive_preserves_the_last_fit(setup, monkeypatch, tmp_path):
    ex, contacts = _placement_holds(setup, monkeypatch)
    monkeypatch.setattr(ex, "_carry_paper", lambda *args: None)
    ex.run_dir = tmp_path
    ex._place_by_holds(None, setup.ledger, contacts)
    archive = tmp_path / "surface.npz"
    contents = set(tmp_path.iterdir())
    saved, used, field = archive.read_bytes(), ex.used(), ex.surface_field
    record, placed = ex.page_record["surface"], ex.placed
    ex.page_record["gauge"][0]["print"]["tip_m"][0] += .001

    def full_disk(path, **holds):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", full_disk)
    with pytest.raises(OSError, match="disk full"):
        ex._place_by_holds(None, setup.ledger, contacts)
    assert set(tmp_path.iterdir()) == contents and archive.read_bytes() == saved
    assert ex.placed is placed and ex.surface_field is field and ex.page_record["surface"] is record
    np.testing.assert_array_equal(ex.used(), used)


def test_each_setup_keeps_its_surface_beside_the_latest(setup, monkeypatch, tmp_path):
    """A re-setup's placement leaves the earlier set-up's surface.npz readable under touches/setups/<index>/;
    the run's surface.npz is the latest set-up's file."""
    ex, contacts = _placement_holds(setup, monkeypatch)
    monkeypatch.setattr(ex, "_carry_paper", lambda *args: None)
    ex.run_dir = tmp_path
    kept = tmp_path / "touches" / "setups"
    for index in (0, 1):
        ex.page_record["setup_index"] = index
        ex._place_by_holds(None, setup.ledger, contacts)
        assert os.path.samefile(tmp_path / "surface.npz", kept / f"{index:03d}" / "surface.npz")
    for index in (0, 1):
        with np.load(kept / f"{index:03d}" / "surface.npz") as saved:
            assert set(saved.files) == {f"hold{i}" for i in ex._patches}
    assert not os.path.samefile(kept / "000" / "surface.npz", kept / "001" / "surface.npz")


def test_placement_without_current_votes_or_a_fit(setup, monkeypatch, tmp_path):
    ex, contacts = _placement_holds(setup, monkeypatch)
    ex.run_dir = tmp_path
    monkeypatch.setattr(ex, "_carry_paper", lambda *args: None)
    ex._place_by_holds(None, setup.ledger, contacts)
    archive = tmp_path / "surface.npz"
    saved = archive.read_bytes()
    ex.page_record.update(gauge=[], touches=[])
    ex._placing.update(found=None, sources=[("overhead", 0., .002)])
    with pytest.raises(RuntimeError, match="the overhead reads no print"):
        ex._place_by_holds(None, setup.ledger, [])
    assert ex.page_record["holds"]["used"]   # last accepted votes cannot authorize this attempt
    ex._placing["found"] = (ex.camera, {})
    ex._place_by_holds(None, setup.ledger, [])
    assert "holds" not in ex.page_record and "surface" not in ex.page_record
    assert ex.surface_field is ex._hold_fit is ex._surface_chart is None
    assert archive.read_bytes() == saved    # the run's last measured fit


def test_postfit_move_retracts_on_the_last_accepted_field(setup, monkeypatch, tmp_path):
    ex, contacts = _placement_holds(setup, monkeypatch)
    ex.run_dir = tmp_path
    monkeypatch.setattr(ex, "_carry_paper", lambda cam, info: None)
    ex._place_by_holds({"ops": []}, setup.ledger, contacts)
    prior_field, prior_fit = ex.surface_field, ex._hold_fit
    used, correction = ex.used(), ex.prior_correction.copy()
    tip = np.array([0., 0., .018])
    prior_clearance, prior_up = ex.surface().height_over(tip)
    chart = ex._surface_chart
    keys = ("holds", "plane", "touched", "correction", "surface", "used", "height")
    record = {k: ex.page_record[k] for k in keys}
    saved = (tmp_path / "surface.npz").read_bytes()
    for i, pt in enumerate(contacts):
        delta = .005 + pt[0] * .15
        pt[2] += delta
        ex.page_record["gauge"][i]["point"] = pt.tolist()
        patch = ex._patches[i].copy()
        patch[:, 2] += .005 + patch[:, 0] * .15
        ex._patches[i] = patch
    ex._watching = True
    before = ex.overhead.copy()
    monkeypatch.setattr(ex.node, "measured_pages", lambda *args: [geometry.translation([.002, 0, 0])] * 3)
    ex._watched, ex._watch_pts = True, ex._drawing({"ops": [LINE]})
    ex.node.marks = [(t, _tile_seen(dx=.012)[0]) for t in (8., 9., 10.)]
    with pytest.raises(ex_mod.SheetMoved, match="the overhead read the sheet"):
        ex._place_by_holds({"ops": []}, setup.ledger, contacts)
    ex.io.q[:3] = tip
    monkeypatch.setattr(ex, "_mark_moves", lambda **kw: [(0., 0., np.eye(3), 0.)])
    monkeypatch.setattr(ex, "move", lambda make, *args: make())
    plan_lift = tatbot_motion.plan_lift
    inputs = {}
    def lift(**kwargs):
        inputs.update(kwargs)
        return plan_lift(**kwargs)
    monkeypatch.setattr(tatbot_motion, "plan_lift", lift)
    ex._retract(setup.ledger)
    # 12.906 mm since fc3c7bf6d: its stiffer bending penalties (up to 1e4) let the held-out choice pick a stiffer field.
    assert prior_clearance * 1000 == pytest.approx(12.906, abs=.01)
    assert inputs["clearance_m"] == pytest.approx(prior_clearance)
    np.testing.assert_allclose(inputs["direction"], prior_up)
    np.testing.assert_array_equal(ex.used(), used)
    np.testing.assert_array_equal(ex.prior_correction, correction)
    assert ex.surface_field is prior_field and ex._hold_fit is prior_fit and ex._surface_chart is chart
    assert record == {k: ex.page_record[k] for k in keys}
    np.testing.assert_array_equal(ex.overhead, before)
    assert ex.placed is None
    assert (tmp_path / "surface.npz").read_bytes() == saved


def test_rejected_hold_placement_cannot_place_the_fresh_page(setup, monkeypatch, tmp_path):
    ex, contacts = _placement_holds(setup, monkeypatch)
    ex.run_dir = tmp_path
    ex._watching = True
    ex.prior_correction = ex.correction = geometry.translation([.002, 0., 0.])
    ex.placed = ex._place(ex.used())
    ex.page_record["holds"] = {"used": True}
    marks = ex.node.marks[-1][1]

    def still(program, ledger):
        ex.clock.sleep(8)
        ex.node.marks = [(17., marks), (18., marks)]
        ex._still_from = 17.

    monkeypatch.setattr(ex, "_overhead_moved", lambda **kw: "late move" if ex.page_record.get("gauge") else "")
    monkeypatch.setattr(ex, "_hold_once", lambda *args: contacts if ex.page_record.get("gauge") else [])
    monkeypatch.setattr(ex, "_retract", lambda ledger: None)
    monkeypatch.setattr(ex, "clear_view", lambda *a, **kw: None)
    monkeypatch.setattr(ex, "_wait_still", still)
    monkeypatch.setattr(ex, "_start_tracking", lambda *a: None)
    op = _stroke_at("next", .05, 0.)
    with pytest.raises(RuntimeError, match="next's hold read no skin at its start"):
        ex._stroke_hold({"ops": [op]}, op, 0., setup.ledger)
    assert not ex.page_record["touches"] and not ex._patches and ex._hold_fit is None
    np.testing.assert_allclose(ex.used(), ex.camera, atol=1e-12)
    assert ex.placed is None and not (tmp_path / "surface.npz").exists()
    aborted = next(row["page"] for row in setup.ledger.rows() if row["event"] == "page_aborted")
    assert aborted["holds"] == {"used": True} and "surface" not in aborted
    assert aborted["refused_surface"]["holds"]["used"]
    assert aborted["refused_surface"]["reason"] == "late move"
    assert aborted["refused_surface"]["report"]["holds"] == 3


def _overlap_holds(setup, monkeypatch, attempts, *, count=2):
    """Two earlier strips at x=0. The new patch has 50 points exactly 5 mm away and spans 10 mm in XY."""
    ex, _, placed, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["height"] = {"gauge": "use"}
    ex._watching, ex._provisional = True, _level_surface()
    monkeypatch.setattr(ex, "_hold_start", lambda *args: .010)
    monkeypatch.setattr(ex, "surface", _level_surface)
    y = np.linspace(-.005, .005, 25)
    xy = np.column_stack((np.repeat([-.005, .005], len(y)), np.tile(y, 2)))
    ex.page_record["surface"] = {"report": {"holds": count}}
    for i, ys in enumerate(np.array_split(y, count)):
        ex._patches[i] = np.column_stack((np.zeros(len(ys)), ys, np.zeros(len(ys))))
        ex.page_record["gauge"].append({"touch": i, "tcp": np.eye(4).tolist()})
        ex.page_record["touches"].append({"xy": [0., 0.], "contact": [0., 0., 0.]})

    def hold(i, at, stand, prior, heading, ledger=None, frame=None):
        attempt = attempts.pop(0)
        if attempt is None:
            return None
        points = xy.copy() * attempt.get("scale", [1., 1.]) + attempt.get("shift", [0., 0.])
        points = points[:attempt.get("n", 50)]
        z = points[:, attempt.get("axis", 0)] * np.tan(np.radians(attempt.get("deg", 4.)))
        ex._patches[i] = np.column_stack((points, z))
        h = attempt.get("height", .010)
        read = {"touch": i, "t": 0., "height_m": h, "heights_m": [h] * 3, "frames": 3,
                "point": [*at, 0.], "tcp": np.eye(4).tolist(), "q": [0.] * 7, **attempt.get("read", {})}
        ex.page_record["gauge"].append(read)
        return read

    monkeypatch.setattr(ex, "_gauge_hold", hold)
    return ex, placed


def _new_gauge_point(ex, i):
    return ex._gauge_point(i, np.zeros(2), {"known": False}, .010, np.eye(4))


@pytest.mark.parametrize("axis", [0, 1])
def test_overlap_hold_uses_only_the_first_attempt_after_two_fitted_holds(setup, monkeypatch, axis):
    # One fitted hold, a missed first view followed by a sideways try, and a height step.
    for count, attempts in [(1, [{}]), (2, [None, {}]), (2, [{"deg": 0., "height": .014}, {}])]:
        ex, _ = _overlap_holds(setup, monkeypatch, attempts, count=count)
        assert _new_gauge_point(ex, count) and not attempts
    ex, _ = _overlap_holds(setup, monkeypatch, [{"axis": axis}])
    with pytest.raises(ex_mod.SheetMoved, match="4.0 deg on the fitted overlap"):
        _new_gauge_point(ex, 2)


@pytest.mark.parametrize("too_small", [{"n": 49}, {"scale": [.999, 1.]}, {"scale": [1., .999]},
                                       {"scale": [1.000001, 1.]}, {"shift": [.012, 0.]}, {"shift": [.04, 0.]}])
def test_overlap_hold_requires_supported_skin_in_both_page_axes(setup, monkeypatch, too_small):
    ex, _ = _overlap_holds(setup, monkeypatch, [too_small])
    assert _new_gauge_point(ex, 2)
    # The same tilt with exactly 50 points, 10 mm spans and 5 mm nearest distances is actionable.
    ex, _ = _overlap_holds(setup, monkeypatch, [{}])
    with pytest.raises(ex_mod.SheetMoved, match="fitted overlap"):
        _new_gauge_point(ex, 2)


def test_overlap_hold_requires_the_field_fitted_from_its_holds(setup, monkeypatch):
    ex, _ = _overlap_holds(setup, monkeypatch, [{}, {}])
    ex.surface_source = SimpleNamespace(snapshot=_level_surface)
    assert _new_gauge_point(ex, 2)
    ex.surface_source = None
    with pytest.raises(ex_mod.SheetMoved, match="fitted overlap"):
        _new_gauge_point(ex, 2)


def test_overlap_hold_tilt_threshold_is_strict(setup, monkeypatch):
    limit = np.radians(2.5)
    for angle in [limit, np.nextafter(limit, np.inf)]:
        ex, _ = _overlap_holds(setup, monkeypatch, [{}])
        monkeypatch.setattr(ex, "_hold_overlap_tilt", lambda read, value=angle: value)
        if angle == limit:
            assert _new_gauge_point(ex, 2)
        else:
            with pytest.raises(ex_mod.SheetMoved, match="fitted overlap"):
                _new_gauge_point(ex, 2)


def test_overlap_hold_preserves_the_first_move_reason(setup, monkeypatch):
    def printed(x):
        return {"prior": np.eye(4).tolist(), "point": [0., 0., 0.],
                "print": {"accepted": True, "markers": 5, "tip_m": [x, 0., .010], "turn_rad": 0.0}}

    for read, overhead, tilt, expected in [
        ({"spread_m": .002}, "overhead", 21., "overhead"),
        ({"spread_m": .002}, "", 21., "gauge frames"),
        ({}, "", 21., "21.0 deg off the field"),
        (printed(.040), "", 4., "read the print 40.0 mm"),
        ({}, "", 4., "on the fitted overlap"),
    ]:
        ex, _ = _overlap_holds(setup, monkeypatch, [{"read": read, "deg": tilt}])
        for prior in ex.page_record["gauge"]:
            prior.update(printed(0.))
        monkeypatch.setattr(ex, "_overhead_moved", lambda value=overhead, **kw: value)
        with pytest.raises(ex_mod.SheetMoved, match=expected):
            _new_gauge_point(ex, 2)


def test_overlap_hold_alarm_uses_the_existing_fresh_setup(setup, monkeypatch):
    ex, placed = _overlap_holds(setup, monkeypatch, [{}])
    # The first hold takes the measured patch. The fresh page's hold supplies a contact.
    fresh_hold, done = ex._hold_once, []

    def hold(touch, xy, ledger):
        if touch == 2:
            return _new_gauge_point(ex, touch)
        return fresh_hold(touch, xy, ledger)
    monkeypatch.setattr(ex, "_hold_once", hold)
    _moving(ex, monkeypatch, done)

    def observe(*args, defer=False, **kwargs):
        assert defer
        return lambda: done.append("record")

    monkeypatch.setattr(ex_mod.hold_record, "observe", observe)
    ex._stroke_hold({"ops": []}, _stroke_at("next", .040, 0.), 0., setup.ledger)
    assert done == ["lift", "record", "clear", "still", "afresh"]
    assert placed == [1] and [r["xy"] for r in ex.page_record["touches"]] == [[.040, 0.]]
    assert any("fitted overlap" in text and "retracts and waits" in text for _, _, text in setup.node.events)


def test_overlap_hold_fitted_camera_tilt_and_real_surface_path(setup, monkeypatch):
    """Real curved.fit -> surface() -> skin_tilt() -> curved.untilt -> curved.skin_tilt with a non-zero camera turn."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["height"] = {"gauge": "use"}
    ex.camera, ex.correction, ex.prior_correction = np.eye(4), np.eye(4), np.eye(4)
    ex._watching, ex._provisional = True, _level_surface()
    monkeypatch.setattr(ex, "_hold_start", lambda *args: .010)
    monkeypatch.setattr(ex_mod.curved, "load_turn", lambda arm: None)
    # Camera mounted tilted (+3.5 deg about x, -2.0 deg about y): three non-collinear holds identify both axes.
    true_tilt = np.radians([3.5, -2.0])
    gx, gy = np.meshgrid(np.linspace(-.012, .012, 11), np.linspace(-.012, .012, 11))
    grid = np.column_stack((gx.ravel(), gy.ravel()))
    tips = [np.array([-.010, -.008, .010]), np.array([.010, -.008, .010]),
            np.array([0., .010, .010]), np.array([0., 0., .010])]

    def raw_patch(tip, roll_deg=0.0):
        pts = np.column_stack((grid[:, 0] + tip[0], grid[:, 1] + tip[1],
                               (grid[:, 0] + tip[0]) * np.tan(np.radians(roll_deg))))
        return ex_mod.curved.untilt(np.eye(4), pts, tip, -true_tilt)

    for i in range(3):
        tcp = np.eye(4)
        tcp[:3, 3] = tips[i]
        ex._patches[i] = raw_patch(tips[i])
        ex.page_record["gauge"].append({"touch": i, "xy": tips[i][:2].tolist(), "point": [*tips[i][:2], 0.],
                                        "tcp": tcp.tolist(), "frames": 3, "heights_m": [.010] * 3})
    ex._install_surface(ex._fit_surface({"ops": []}, ex.used()))
    assert ex.surface() is not None and ex.skin_tilt() is not None
    assert np.allclose(ex.skin_tilt(), true_tilt, atol=np.radians(0.1))

    # Correcting the camera turn keeps the still and 2.45 degree holds below the alarm.
    rolls = [0.0, 2.45, 2.55]

    def hold(i, at, stand, prior, heading, ledger=None, frame=None):
        tcp = np.eye(4)
        tcp[:3, 3] = tips[3]
        ex._patches[i] = raw_patch(tips[3], rolls.pop(0))
        read = {"touch": i, "t": 0., "height_m": .010, "heights_m": [.010] * 3, "frames": 3,
                "point": [0., 0., 0.], "tcp": tcp.tolist(), "q": [0.] * 7}
        ex.page_record["gauge"].append(read)
        return read

    monkeypatch.setattr(ex, "_gauge_hold", hold)
    assert _new_gauge_point(ex, 3)
    assert _new_gauge_point(ex, 3)
    with pytest.raises(ex_mod.SheetMoved, match="on the fitted overlap"):
        _new_gauge_point(ex, 3)


def test_overlap_hold_guards_mixed_cameras_watch_touch_ids_frames_and_nans(setup, monkeypatch):
    # Not watching: no alarm.
    ex, _ = _overlap_holds(setup, monkeypatch, [{}])
    ex._watching = False
    assert _new_gauge_point(ex, 2)

    # Single-frame reading: no overlap verdict (falls through to sideways retries and fails cleanly).
    ex, _ = _overlap_holds(setup, monkeypatch, [{"read": {"frames": 1, "heights_m": [.010]}}, None, None])
    assert _new_gauge_point(ex, 2) == []

    # Mixed cameras (session holds + wrist_2 fallback): no overlap verdict.
    ex, _ = _overlap_holds(setup, monkeypatch, [{"read": {"by": "wrist_2"}}])
    assert _new_gauge_point(ex, 2)

    # Non-contiguous holds (touch 0 missing while count == 2): no overlap verdict.
    ex, _ = _overlap_holds(setup, monkeypatch, [{}])
    ex.page_record["gauge"] = [r for r in ex.page_record["gauge"] if r["touch"] != 0]
    assert _new_gauge_point(ex, 2)

    # Re-reading an existing touch (touch != count even when {0, 1, 2} are all present): no overlap verdict.
    ex, _ = _overlap_holds(setup, monkeypatch, [{}])
    y = np.linspace(-.005, .005, 25)
    xy = np.column_stack((np.repeat([-.005, .005], len(y)), np.tile(y, 2)))
    ex._patches[2] = np.column_stack((xy, xy[:, 0] * np.tan(np.radians(4.))))
    ex.page_record["gauge"].append({"touch": 2, "tcp": np.eye(4).tolist()})
    assert _new_gauge_point(ex, 1)

    # NaN points in earlier and new patches do not crash cKDTree; finite overlap still triggers.
    ex, _ = _overlap_holds(setup, monkeypatch, [{}])
    ex._patches[0] = np.vstack((ex._patches[0], [[np.nan, 0., 0.]]))
    orig_hold = ex._gauge_hold

    def hold_with_nan(*args, **kwargs):
        read = orig_hold(*args, **kwargs)
        ex._patches[read["touch"]] = np.vstack((ex._patches[read["touch"]], [[np.nan, np.inf, 0.]]))
        return read

    monkeypatch.setattr(ex, "_gauge_hold", hold_with_nan)
    with pytest.raises(ex_mod.SheetMoved, match="fitted overlap"):
        _new_gauge_point(ex, 2)


def test_overlap_hold_tracks_followed_page_frame_and_clears_patches_on_restore(setup, monkeypatch):
    # A followed slide moves self.used() by +15 mm in X; earlier patches live in the page frame of the fit.
    ex, _ = _overlap_holds(setup, monkeypatch, [{}])
    y = np.linspace(-.005, .005, 25)
    ex._patches[0] = np.column_stack((np.full(len(y), -.001), y, np.zeros(len(y))))
    ex._patches[1] = np.column_stack((np.full(len(y), .001), y, np.zeros(len(y))))
    slide = ex_mod.geometry.translation([.015, 0., 0.])
    ex.page_record["surface"]["base_from_page"] = np.eye(4).tolist()
    monkeypatch.setattr(ex, "surface", lambda: _level_surface(slide))
    orig_hold = ex._gauge_hold

    def hold_shifted(*args, **kwargs):
        read = orig_hold(*args, **kwargs)
        ex._patches[read["touch"]] = ex._patches[read["touch"]] + [.015, 0., 0.]
        tcp = np.eye(4)
        tcp[:3, 3] = [.015, 0., 0.]
        read["tcp"] = tcp.tolist()
        return read

    monkeypatch.setattr(ex, "_gauge_hold", hold_shifted)
    with pytest.raises(ex_mod.SheetMoved, match="fitted overlap"):
        _new_gauge_point(ex, 2)

    # restore_page clears stale patches so a resumed page never reads a prior goal's skin.
    ex.stack["page"]["source"] = "fixed"
    ex._patches[9] = np.zeros((5, 3))
    ex._hold_fit = (np.eye(4), [])
    monkeypatch.setattr(ex, "go_ready", lambda ledger=None: None)
    assert ex.restore_page({"camera_at_setup": np.eye(4).tolist(), "correction": np.eye(4).tolist()})
    assert ex._patches == {} and ex._hold_fit is None


def test_a_move_at_a_strokes_hold_stops_retracts_waits_and_holds_afresh(setup, monkeypatch):
    """The owner: on a move the arm stops, retracts and waits for it. A move read at a stroke's hold: the arm lifts,
    clears the overhead's view and waits for the sheet still, the page is set up afresh where it lies (its watch's
    reference and no holds with it), and the stroke holds on it. Run 3ff2 (2026-11-19) held again on the old page,
    its watch reading the same move, until the move limit."""
    ex, held, placed, _ = _stroke_holding(setup, monkeypatch)
    ex._stroke_hold({"ops": []}, _stroke_at("s0000", 0.0, 0.0), 0.0, setup.ledger)
    done, real = [], ex._hold_once

    def moved_once(touch, xy, ledger):
        if "moved" not in done:
            done.append("moved")
            raise ex_mod.SheetMoved("touch 1's gauge frames 1.39 mm apart")
        return real(touch, xy, ledger)
    monkeypatch.setattr(ex, "_hold_once", moved_once)
    _moving(ex, monkeypatch, done)
    ex._stroke_hold({"ops": []}, _stroke_at("s0001", 0.040, 0.0), 0.0, setup.ledger)
    assert done == ["moved", "lift", "clear", "still", "afresh"]
    assert [t["xy"] for t in ex.page_record["touches"]] == [[0.04, 0.0]]   # the hold before the move dropped
    assert placed[-1] == 1 and any("the sheet moved at s0001's hold" in t for _, _, t in setup.node.events)


def test_on_a_curved_page_a_hover_reading_the_sheet_moved_stops_and_sets_the_page_up_afresh(setup, monkeypatch):
    """Run 3ff2 (2026-11-19): a hover's wrist readings put the sheet 11.4 mm and 34.6 deg off; the page followed a
    sheet still moving, and its stroke was sent 12.6 mm off and aborted. On a curved page a hover past
    page.track.stop_m stops as a hold's move does (_reacquire): no follow; the arm lifts, clears the overhead's
    view, waits for the sheet still, and the page is set up afresh."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.tracker = StubTracker([0.0, 0.0])
    ex.stack["page"]["track"] = {"stop_m": 0.005, "fold_m": 0.0025}
    ex.tracker.field.moved = np.array([[1.0, 0.0, 0.012], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    done = []
    _moving(ex, monkeypatch, done)
    assert ex._follow_filter({"ops": [LINE]}, setup.ledger, "s0003")
    assert done == ["lift", "clear", "still", "afresh"]
    assert np.allclose(ex.slid, np.eye(4)) and not hasattr(ex.tracker, "follows")   # not followed
    assert any("the wrist's readings put the sheet 12.0 mm, +0.0 deg from the page; the arm retracts and waits for "
               "the sheet to be still, then sets the page up afresh where it lies" in text
               for _, _, text in setup.node.events)
    ex.tracker.field.moved[0, 2] = 0.004   # under stop_m: the filter's correction carries it, as before
    assert not ex._follow_filter({"ops": [LINE]}, setup.ledger, "s0004") and len(done) == 4


@pytest.mark.parametrize("verdicts, jump_m, set_up", [
    (["held", "held"], 0.0, "no two agree"), (["held", "added"], 0.0, ""), (["added"], 0.0, ""),
    (["held", None], 0.0071, "read the print 7.1 mm from the page, past page.track.stop_m 5 mm, and its second view "
                             "read none to confirm it"),
    (["held", None], 0.004, "")])
def test_on_a_curved_page_a_hover_whose_readings_stay_held_sends_no_stroke_but_sets_the_page_up_afresh(
        setup, monkeypatch, verdicts, jump_m, set_up):
    """A stroke stopped for a far reading or for no print under the pen lifts to its hover. When that hover's reading
    and its second view's are both held (far from the field, no two agreeing), the sheet may be moving: the page is
    set up afresh (_reacquire) and the stroke holds again on it (_rehover), never sent on the page the sheet left. On
    the fake skin (2026-11-19) such a stroke was sent again and stopped at arc 0 a second time. A reading the hover or
    its second view takes lets the stroke go on. A held reading past stop_m whose second view reads no print sets it up
    afresh too (run d90e: the stroke went down and its first tick stopped it on that reading); one under stop_m, which
    would not stop the stroke, does not."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.tracker = StubTracker([0.0, 0.0])
    ex.stack["page"]["track"] = {"stop_m": 0.005, "hover_stop": True, "second_view_m": 0.005}
    scripted, done = list(verdicts), []
    monkeypatch.setattr(ex, "_hover_on", lambda: True)
    monkeypatch.setattr(ex, "_pre_travel", lambda op: None)

    def measure(op, name, *a, **k):   # a held view leaves its jump in the filter, as PageFilter.add does
        verdict = scripted.pop(0)
        if verdict == "held" and jump_m:
            ex.tracker.field.held = (jump_m, time.monotonic())
        return verdict
    monkeypatch.setattr(ex, "_measure_over", measure)
    monkeypatch.setattr(ex, "_follow_filter", lambda program, ledger, op_id: False)
    monkeypatch.setattr(ex, "_skin_watch", lambda *a, **k: False)
    monkeypatch.setattr(ex, "_follow_unread", lambda *a, **k: done.append("followed the overhead"))
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": done.append(why))
    monkeypatch.setattr(ex, "_rehover", lambda *a, **k: done.append("held again"))
    op = _stroke_at("s0003", 0.0, 0.0)
    ex._hover_stop({"ops": [op]}, op, 0.0, setup.ledger, 0)
    assert not scripted
    if set_up:
        assert len(done) == 2 and set_up in done[0] and done[0].endswith(": the sheet may be moving under it")
        assert done[1] == "held again"
    else:
        assert "held again" not in done and not any("moving under it" in d for d in done)


def test_on_a_curved_page_a_hover_after_a_set_up_holds_first(setup, monkeypatch):
    """No stroke descends on a page set up again without a hold covering its start: the hover measured again on it
    (_rehover) holds there first."""
    ex, held, _, _ = _stroke_holding(setup, monkeypatch)
    measured = []
    monkeypatch.setattr(ex, "_hover_on", lambda: True)
    monkeypatch.setattr(ex, "_measure_over", lambda op, name, *a, **k: measured.append((name, len(held))))
    monkeypatch.setattr(ex, "_skin_watch", lambda *a, **k: False)
    ex._rehover({"ops": []}, _stroke_at("s0003", 0.0, 0.0), 0, np.zeros(2), 0.0, setup.ledger)
    assert held == [(0, (0.0, 0.0))] and measured == [("s0003-rehover", 1)]


@pytest.mark.parametrize("after_stop", ["clear", "still high", "no ring"])
def test_repeated_skin_stop_reaches_stroke_dispatch(setup, monkeypatch, after_stop):
    ex, op, _, pages = _curved_hovering(setup, monkeypatch, [])
    ex.drawn = {}
    ex.resource = {"id": "fitted", "dip": None, "tool": {}}
    ex.motion = {**ex.motion, "pen": {**ex.motion["pen"], "mode": "ride"}}
    ex.pen = tatbot_motion.PenDown("ride", 0.0017, 0., 0.0034, 0.003)
    ex.machine = Switch()
    holds, looks, sent = [], [], []
    at_hover = StubRigid.at_hover

    def look(tracker, name, op_id, xy):
        # Each re-acquisition starts a different page. The first two looks
        # stop. Only a later exposure on a held page can release the stroke.
        page = len(pages)
        assert ex.machine.is_off() and holds[-1] == page
        looks.append(page)
        gap = 0.004 if page < 2 or after_stop == "still high" else (None if after_stop == "no ring" else 0.)
        tracker.readings = [((0., 0.), gap)]
        return at_hover(tracker, name, op_id, xy)

    dispatch = ex.dispatch_plan

    def send(*args):
        sent.append((len(pages), ex.machine.on))
        return dispatch(*args)

    monkeypatch.setattr(ex, "_retract_for_setup", lambda *args: None)
    monkeypatch.setattr(ex, "_stroke_hold", lambda *args: holds.append(len(pages)))
    monkeypatch.setattr(StubRigid, "at_hover", look)
    monkeypatch.setattr(ex, "dispatch_plan", send)
    program = {"ops": [{**op, "resource_id": "fitted"}]}
    if after_stop == "clear":
        ex.stroke(program, 0, setup.ledger)
        assert holds == looks == [0, 1, 2] and sent == [(2, True)]
        assert setup.ledger.rows()[-1]["event"] == "done"
    else:
        with pytest.raises(RuntimeError, match="rehover.*stroke withheld"):
            ex.stroke(program, 0, setup.ledger)
        assert holds == looks == list(range(1 + ex.SETUP_MOVES))
        assert not sent and True not in ex.machine.log
        assert not any(row["event"] == "sent" for row in setup.ledger.rows())


def test_on_a_curved_page_a_move_the_overhead_reads_is_not_carried_but_set_up_afresh(setup, monkeypatch):
    """The owner (2026-11-19): "You can't just assume that previous positions are safe to travel to once the skin has
    moved." On a curved page the overhead's move is not carried but waited out and set up afresh, as every set-up
    mid-draw is; with page.track.stop_m enabled a flat page's move is too (_reacquire_move)."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    done = []
    _moving(ex, monkeypatch, done)
    ex._reacquire_move({"ops": []}, setup.ledger, "the print's markers read the sheet 30 mm off", "s0002")
    assert done == ["lift", "clear", "still", "afresh"]
    done.clear()
    ex._reacquire({"ops": []}, setup.ledger, "the snag guard tripped twice on s0002", "s0002")
    assert done == ["lift", "clear", "still", "afresh"]
    monkeypatch.setattr(ex, "_curved", lambda: False)
    monkeypatch.setattr(ex, "_track_stop_m", lambda: 0.005)
    done.clear()
    ex._reacquire_move({"ops": []}, setup.ledger, "the print's markers read the sheet 30 mm off", "s0002")
    assert done == ["lift", "clear", "still", "afresh"]


def test_a_curved_pages_touch_ends_clear_of_the_overheads_view(setup, monkeypatch):
    """A curved page's touch makes no holds (its strokes' own place it) and left the tool at the ready pose over the
    print, hidden from the overhead: the next draw began with the page lost for 125 s (2026-11-22). It ends back at
    rest; a flat page's touch holds where it ended."""
    ex, cleared = setup.ex, []
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None: cleared.append(ledger))
    monkeypatch.setattr(ex, "_curved", lambda: False)
    ex.page_touched()
    assert cleared == []
    monkeypatch.setattr(ex, "_curved", lambda: True)
    ex.page_touched("ledger")
    assert cleared == ["ledger"]
    assert any("goes back to rest, clearing the overhead's view" in text for _, _, text in setup.node.events)


def test_on_a_curved_page_a_resume_sets_its_page_up_from_fresh_tracking(setup, monkeypatch):
    """The owner (2026-11-19): "why are we setting a weird arbitrary threshold with two different behavior paths? use
    fresh recent tracking that isn't a long sequence of holds". A curved goal's page, a resume's too, is set up
    afresh: no retained page (kept when its sheet read within 6 mm, 5 deg, 3 mm of rise), no earlier run's seed; a
    flat page's retained page stands."""
    ex, done = setup.ex, []
    monkeypatch.setattr(ex, "_retained_page", lambda rows: done.append("retained") or {"used": True})
    monkeypatch.setattr(ex, "restore_page", lambda page, ledger=None: done.append("restored") or True)
    monkeypatch.setattr(ex, "_seed_page", lambda: done.append("seed"))
    monkeypatch.setattr(ex, "_regauge", lambda program, ledger: False)
    monkeypatch.setattr(ex, "_new_page", lambda program, touch, ledger: done.append("afresh"))
    monkeypatch.setattr(ex, "_curved", lambda: True)
    for rows in ([{"event": "page"}], []):
        ex._goal_page({"ops": [LINE]}, rows, False, setup.ledger)
    assert done == ["afresh", "afresh"] and ex._resumed is None
    monkeypatch.setattr(ex, "_curved", lambda: False)
    done.clear()
    ex._goal_page({"ops": [LINE]}, [{"event": "page"}], False, setup.ledger)
    assert done == ["retained", "restored"]


def test_a_curved_pages_field_is_fitted_on_its_strokes_holds_so_far(setup, monkeypatch):
    """The set-up makes none: no field until a stroke's hold, then one from its skin alone (curved.fit takes one
    hold's skin), refitted as more come."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    fitted = []
    monkeypatch.setattr(ex, "_surface_fit", lambda holds, program, base: fitted.append(len(holds)))
    ex._install_surface(ex._fit_surface({"ops": [LINE]}, ex.used()))
    assert fitted == [] and ex.surface_field is None
    ex.page_record["gauge"] = [{"touch": 0, "xy": [0.0, 0.0], "point": [0.0, 0.0, 0.0], "tcp": np.eye(4).tolist(),
                                "spread_m": 0.0001}]
    ex._install_surface(ex._fit_surface({"ops": [LINE]}, ex.used()))
    assert fitted == [1]


def test_a_gauge_reading_in_one_frame_is_no_hold(setup):
    """Run 22 (2026-11-18): a hold read the skin 26.59 mm under the tip in one frame, where the rest read 10.3-11.7 mm
    in three to six; with no spread to judge it went into the field 23.36 mm rms off it. Under GAUGE_MIN_FRAMES it is
    a reading the hold does not take, as one whose frames disagree."""
    ex = setup.ex
    assert not ex._gauge_held({"frames": 1, "spread_m": 0.0, "heights_m": [0.02659]})
    assert ex._gauge_held({"frames": 3, "spread_m": 0.0002, "heights_m": [0.0103, 0.0104, 0.0105]})
    assert not ex._gauge_held({"frames": 3, "spread_m": 0.0027, "heights_m": [0.008, 0.009, 0.0107]})


def test_a_first_curved_hold_stands_over_the_skin_the_overheads_markers_put_under_it(setup, monkeypatch):
    """A live forearm's first hold stood 7.6 mm over its skin on the silicone's page still in memory (2026-10-20). A
    first setup's first hold stands touch.start_above_m over the higher of its prior and the skin the overhead's
    marker corners put under it, less the offset the last setup's first hold read between them and the skin: never
    lower, and as before until a setup has read that offset."""
    from tatbot_session import config, gauge

    ex, program, skin = _curved_executor(setup, monkeypatch)
    ex.stack["page"]["height"] = {"gauge": "use"}
    cal = Path(setup.ex.repo) / "cal.json"
    cal.write_text(json.dumps({"measured_with": "x"}))
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: cal)
    monkeypatch.setattr(config, "fitted_tool", lambda repo, arm: "x")
    monkeypatch.setattr(ex.node, "base_from_world", lambda arm: np.eye(4))
    hovers = []

    def hold(i, xy, hover, prior, heading, cal, ledger=None, frame=None):
        hovers.append(round(hover, 6))
        return {"touch": i, "xy": list(xy), "point": [*xy, 0.0], "height_m": 0.010, "spread_m": 0.0002,
                "tcp": np.eye(4).tolist(), "q": [0.0] * 7}
    monkeypatch.setattr(ex, "_gauge_hold", hold)

    def first_hold(marker_z):   # one marker 8 mm square over the page's centre, as the overhead read it
        pts = np.array([[-0.004, -0.004, marker_z], [0.004, -0.004, marker_z], [0.004, 0.004, marker_z],
                        [-0.004, 0.004, marker_z]])
        ex._marks_seen = [{7: np.c_[pts[:, :2] / pts[:, 2:], np.linalg.norm(pts, axis=1)]}] * 3
        ex.prior_correction, ex.page_record, ex._hold_low, ex._provisional = np.eye(4), {"touches": []}, 0.0, None
        hovers.clear()
        ex._gauge_point(0, [0.0, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
        return hovers[0]
    assert first_hold(0.012) == pytest.approx(0.010)                        # no offset read yet: as before
    assert ex.anchor_offset == pytest.approx(-0.012) and ex._marks_seen == []
    assert first_hold(0.015) == pytest.approx(0.013)                        # the markers put the skin 3 mm up
    assert first_hold(0.009) == pytest.approx(0.010)                        # ... and 3 mm down: never lower
    assert any("overhead's markers put the skin +3.0 mm" in text for _, _, text in setup.node.events)


def test_a_first_curved_hold_stands_over_the_skin_the_over_centre_views_depth_puts_under_it(setup, monkeypatch):
    """Round a bottle (2026-10-24) the first hold stood 4.2 mm over the skin and was held again 6.0 mm higher. The
    locate's over-centre views' depth (_skin_seen: the gauge's own camera, in the hold's arm configuration) puts the
    skin under the first hold before the overhead's markers do: its points within 5 mm of the hold's foot and 10 mm or
    more under the tip, raised by the tcp's height over the gauge's tip; never lower than over the prior, and with too
    few points the markers' as before."""
    from tatbot_session import config, gauge

    ex, program, skin = _curved_executor(setup, monkeypatch)
    ex.stack["page"]["height"] = {"gauge": "use"}
    cal = Path(setup.ex.repo) / "cal.json"
    cal.write_text(json.dumps({"measured_with": "x"}))
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: cal)
    monkeypatch.setattr(config, "fitted_tool", lambda repo, arm: "x")
    monkeypatch.setattr(ex.node, "base_from_world", lambda arm: np.eye(4))
    hovers = []

    def hold(i, xy, hover, prior, heading, cal, ledger=None, frame=None):
        hovers.append(round(hover, 6))
        return {"touch": i, "xy": list(xy), "point": [*xy, 0.0], "height_m": 0.010, "spread_m": 0.0002,
                "tcp": np.eye(4).tolist(), "q": [0.0] * 7}
    monkeypatch.setattr(ex, "_gauge_hold", hold)
    grid = np.stack(np.meshgrid(np.linspace(-0.003, 0.003, 9), np.linspace(-0.003, 0.003, 9)), -1).reshape(-1, 2)

    def first_hold(skin_z, count=81):   # the skin under the page centre, the pen's own points over it
        pts = np.r_[np.c_[grid[:count], np.full(count, skin_z)], np.c_[grid, np.full(len(grid), 0.045)]]
        ex._over_skin = [{"points": pts.astype(np.float32), "tcp": np.array([0.0, 0.0, 0.050]),
                          "tip": np.array([0.0, 0.0, 0.0485])}]
        ex.prior_correction, ex.page_record, ex._hold_low, ex._provisional = np.eye(4), {"touches": []}, 0.0, None
        ex._marks_seen, ex.anchor_offset = [], None
        hovers.clear()
        ex._gauge_point(0, [0.0, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
        return hovers[0]
    assert first_hold(0.004) == pytest.approx(0.0155)          # 4 mm up, the tip 1.5 mm under the tcp
    assert any("depth from over the page centre puts the skin +5.5 mm" in text for _, _, text in setup.node.events)
    assert first_hold(-0.006) == pytest.approx(0.010)           # under the prior within HOLD_STEP_M: as over it
    assert first_hold(-0.020) == pytest.approx(-0.0035)         # 20 mm under: 5 mm over where the depth puts the hold
    assert any("it stands 13.5 mm lower" in text for _, _, text in setup.node.events)
    assert first_hold(0.004, count=40) == pytest.approx(0.010)  # too few points: the markers' (none here)


def _gauged(setup, monkeypatch, heights, fresh=False, patches=True, near=False, skin_at=None):
    """A curved executor (_curved_executor) whose wrist gauge reads `heights(i, xy, hover, frame)`: a hold's pooled
    group heights (m), or None for nothing read; every hold it makes is kept as (i, xy, hover, frame) in the list it
    returns, and every lift as ("lift", what). `fresh`: no hold read yet, the next is the setup's first. `patches`
    False: the holds see no skin about them, so no first hold's skin places the holds after it (_hold_start). `near`
    False: no reading places the holds after it either (_skin_near), the seeds after it alone. `skin_at(xy)`: the
    skin's height a reading puts its point at (m over the page), else the forearm's."""
    from tatbot_session import config, gauge

    ex, program, skin = _curved_executor(setup, monkeypatch)
    ex.stack["page"]["height"] = {"gauge": "use"}
    if not near:
        monkeypatch.setattr(ex, "HOLD_NEAR_M", 0.0)
    if not patches:
        ex._patches.clear()
    ex.prior_correction, ex.page_record["touches"], ex._hold_low = np.eye(4), [], 0.0
    if fresh:
        ex.page_record["gauge"], ex._provisional, ex._start = [], None, None
    cal = Path(setup.ex.repo) / "cal.json"
    cal.write_text(json.dumps({"measured_with": "x"}))
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: cal)
    monkeypatch.setattr(config, "fitted_tool", lambda repo, arm: "x")
    made = []

    def hold(i, xy, hover, prior, heading, cal, ledger=None, frame=None):
        made.append((i, [round(float(v), 6) for v in xy], hover, frame))
        g = heights(i, xy, hover, frame)
        if g is None:
            return None
        z = float(skin(np.asarray(xy))[0]) if skin_at is None else skin_at(xy)
        read = {"touch": i, "xy": list(xy), "point": [*xy, z], "tcp": np.eye(4).tolist(),
                "q": [0.0] * 7, "height_m": float(np.median(g)), "heights_m": list(g), "spread_m": float(np.ptp(g))}
        ex.page_record["gauge"].append(read)
        return read
    monkeypatch.setattr(ex, "_gauge_hold", hold)
    monkeypatch.setattr(ex, "lift", lambda what, ledger=None: made.append(("lift", what)))
    return ex, program, made


def _still_skin(first_mm, at_stand=0.010):
    """A skin that stays put: each reading is `first_mm` (five group heights) shifted by how far the hold stands off
    `at_stand`, as the tip's own move shifts what the gauge reads."""
    return lambda i, xy, hover, frame: (np.asarray(first_mm) * 1e-3 + hover - at_stand).tolist()


# 2026-10-20's live forearm, its fifth hold on a steep flank: each try's readings as five pooled group heights (mm),
# with the stand over that hold's first (mm) each was read at. The deployed rule moved the tip 11.7 mm up, then 5.1
# and 8.7 mm down by the medians of frames 2.8 and 5.9 mm apart (limit 0.5); the field put it 4.8-7.1 mm over the skin.
FLANK = {-0.0135: [(0.0, [-2.37, -4.46, -1.73, 5.93, 2.30]), (11.73, [8.10, 11.22, 9.84, 17.21, 13.18])],
         -0.0095: [(11.73, [17.55, 15.06, 14.76, 13.71, 17.67]), (6.67, [14.14, 13.31, 13.62, 14.13, 13.64])],
         -0.0175: [(6.67, [7.91, 19.68, 19.60, 18.71, 13.74]), (-2.04, [13.14, 2.06, 10.67, 8.64, 6.63])]}


def test_a_curved_hold_moves_toward_the_skin_only_on_frames_that_agree(setup, monkeypatch):
    """The forearm's flank replayed (each recorded reading shifted by how far the hold stands from where it was read):
    the tip only rises. Its first reading's nearest frame put it 4.5 mm into the skin, so it goes 14.5 mm up at once,
    and the hold's next tries start there; no reading whose frames disagree moves it down, the one spread 11.8 mm
    included; the hold gives no point, and the holds after it start where they did. (A hold after the first starts
    HOLD_STEP_M over the depth before it: that depth here puts it where the first reading was made.)"""
    seen = {}

    def heights(i, xy, hover, frame):
        recorded = FLANK[round(xy[0], 4)]
        n = seen[xy[0]] = seen.get(xy[0], -1) + 1
        stood, mm = recorded[min(n, len(recorded) - 1)]
        return (np.asarray(mm) * 1e-3 + hover - (0.010 + stood * 1e-3)).tolist()
    ex, _, made = _gauged(setup, monkeypatch, heights)
    ex._hold_low = ex.HOLD_STEP_M
    assert ex._gauge_point(4, [-0.0135, 0.0114], {"known": False, "level": 0.0}, 0.010, np.eye(4)) == []
    stands = [m[2] for m in made if m[0] == 4]
    assert stands[0] == pytest.approx(0.010) and stands[1:] == pytest.approx([0.02446] * 3)
    assert all(b >= a - 1e-12 for a, b in zip(stands, stands[1:], strict=False)) and ex._hold_low == ex.HOLD_STEP_M
    texts = [text for _, _, text in setup.node.events]
    assert any("stood -1.7 mm over the skin (its frames 4.67 mm apart, the nearest -4.5); held again 14.5 mm higher"
               in t for t in texts) and not any("lower" in t for t in texts)


def test_an_unread_step_and_two_blind_retries_leave_no_reading_of_that_touch_in_use(setup, monkeypatch):
    heights = iter([[0.010] * 5, [0.022] * 5, [0.017] * 5, None, None, None])
    ex, _, _ = _gauged(setup, monkeypatch, lambda *args: next(heights), fresh=True, patches=False)
    paper = {"known": False, "level": 0.0}
    assert ex._gauge_point(0, [0.0, 0.0], paper, 0.010, np.eye(4))
    assert ex._gauge_point(1, [0.01, 0.0], paper, 0.010, np.eye(4)) == []
    assert [(r["touch"], r.get("unused", False)) for r in ex.page_record["gauge"]] == [
        (0, False), (1, True), (1, True)]


def test_a_curved_holds_step_is_its_nearest_frame_toward_the_skin_capped_and_away_at_once(setup, monkeypatch):
    """_step on the forearm's and the silicone's readings: away from the skin by the nearest frame on any reading
    (the 11.8 mm spread one: 2.1 mm up, where its median took the tip 8.7 mm down); toward it only on frames that agree,
    by the nearest frame and 5 mm at most, never for a check, and after a step only on a reading near its aim. One or
    two pooled groups agree with themselves, so they never take it nearer (two read silicone 20.4 mm under, 2026-10-18)."""
    ex, _, _ = _gauged(setup, monkeypatch, lambda *a: None)

    def step(mm, aim=None, up_only=False):
        g = np.asarray(mm) * 1e-3
        return ex._step({"touch": 0, "height_m": float(np.median(g)), "heights_m": g.tolist(), "spread_m": float(
            np.ptp(g))}, 0.010, None if aim is None else aim * 1e-3, 0.0 if up_only else ex.HOLD_STEP_M) * 1e3
    assert step([7.91, 19.68, 19.60, 18.71, 13.74]) == pytest.approx(-2.09)       # spread 11.8: up, never down
    assert step([17.55, 15.06, 14.76, 13.71, 17.67]) == 0.0                       # far, frames 2.8 mm apart: stays
    assert step([-2.37, -4.46, -1.73, 5.93, 2.30]) == pytest.approx(-14.46)       # near by any frame: up at once
    assert step([18.03, 17.98, 18.0, 17.99, 18.0]) == pytest.approx(5.0)          # silicone, 8 mm far: 5 mm a step
    assert step([13.01, 13.1, 12.9, 12.99, 13.09]) == pytest.approx(2.9)          # by its nearest frame
    assert step([7.18, 7.18, 7.2, 7.18, 7.19]) == pytest.approx(-2.82)            # near, agreeing: up
    assert step([9.07, 9.05, 8.66, 8.62, 9.26]) == 0.0                            # within 2 mm: held there
    assert step([9.5, 12.4, 12.5, 12.6, 13.0]) == 0.0                             # a frame under 10 mm: no nearer
    assert step([18.03, 17.98, 18.0, 17.99, 18.0], up_only=True) == 0.0           # a check never goes down
    assert step([0.95, 0.28, 1.2, 0.99, 2.36], up_only=True) == pytest.approx(-9.72)   # ... but up at once
    assert step([16.0] * 5, aim=13.0) == 0.0                                      # 3 mm off the step's aim: stays
    assert step([13.5] * 5, aim=13.0) == pytest.approx(3.5)                       # within 1.5 mm: on
    assert step([18.96]) == 0.0 and step([20.35, 20.53]) == 0.0                   # one or two groups: no nearer
    assert step([18.0, 18.1, 18.2]) == pytest.approx(5.0)                         # three that agree: on
    assert step([4.0]) == pytest.approx(-6.0)                                     # ... and away on any
    assert step([31.9, 32.1, -6.2]) == 0.0                                        # lone negative phantom: never flies up
    assert step([27.5, 27.4, 27.6, 27.5, 27.8, -4.8]) == pytest.approx(5.0)       # 5 firm far + 1 phantom: steps down
    assert step([-4.9, -4.7, -5.0]) == pytest.approx(-15.0)                       # all negative (genuinely close): up!


def test_a_far_curved_hold_steps_down_by_5_mm_three_times_at_most_and_the_holds_after_it_start_there(setup,
                                                                                                    monkeypatch):
    """An 18 mm median at a 10 mm stand puts the skin 8 mm below the page. The nearest frame sets the steps,
    and the median sets the next hold's fallback start 15 mm over that skin. A skin 30 mm under the tip takes
    three 5 mm steps. A reading 3 mm off the step's aim stops the descent."""
    ex, _, made = _gauged(setup, monkeypatch, _still_skin([18.03, 17.98, 18.0, 17.99, 18.0]), fresh=True, patches=False)
    assert ex._gauge_point(0, [0.0, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [m[2] for m in made] == pytest.approx([0.010, 0.005, 0.00202])
    assert ex._hold_low == pytest.approx(0.008)          # the skin read 10.02 mm under a tip standing at 2.02 mm
    assert ex._gauge_point(1, [0.01, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [m[2] for m in made[3:]] == pytest.approx([0.007, 0.00202])       # 5 mm over where that put the skin
    ex, _, made = _gauged(setup, monkeypatch, _still_skin([30.0] * 5), fresh=True)
    assert ex._gauge_point(0, [0.0, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [m[2] for m in made] == pytest.approx([0.010, 0.005, 0.0, -0.005])
    assert ex.page_record["gauge"][-1]["height_m"] == pytest.approx(0.015)
    receding = iter([[18.0] * 5, [16.0] * 5])                                     # the skin sank 3 mm meanwhile
    ex, _, made = _gauged(setup, monkeypatch, lambda *a: (np.asarray(next(receding)) * 1e-3).tolist(), fresh=True)
    assert ex._gauge_point(0, [0.0, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [m[2] for m in made] == pytest.approx([0.010, 0.005])


def test_excess_height_without_the_first_hold_margin_adds_no_downward_retries(setup, monkeypatch):
    ex, _, made = _gauged(setup, monkeypatch, _still_skin([55.] * 5), patches=False)
    ex._gauge_try(2, [0., 0.], .030, .010, np.eye(4), np.eye(4))
    assert [row[2] for row in made] == pytest.approx([.030, .025, .020, .015])


def test_a_first_curved_hold_adds_overhead_height_margin_until_the_wrist_reads(setup, monkeypatch):
    """When the page's height rests on the overhead alone, the first curved hold starts one wrist-gauge step higher
    (up to sigma_m) so overhead height error cannot push the tool inside the clearance bound, then steps down to
    start_above_m once the wrist reads the skin; a page with a non-overhead height source adds no margin."""
    ex, _, made = _gauged(setup, monkeypatch, _still_skin([10.0] * 5), fresh=True, patches=False)
    ex.page_record["height"] = {"offset_m": 0.0, "sigma_m": 0.010, "sources": [{"name": "overhead", "offset_m": 0.0}]}
    assert ex._overhead_height_margin() == pytest.approx(ex.HOLD_STEP_M)
    assert ex._gauge_point(0, [0.0, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [m[2] for m in made] == pytest.approx([0.015, 0.010])
    # A skin 20 mm below the overhead page still gets the full 3 downward steps after clearing the initial 5 mm margin.
    ex, _, made = _gauged(setup, monkeypatch, _still_skin([30.0] * 5), fresh=True, patches=False)
    ex.page_record["height"] = {"offset_m": 0.0, "sigma_m": 0.010, "sources": [{"name": "overhead", "offset_m": 0.0}]}
    assert ex._gauge_point(0, [0.0, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [m[2] for m in made] == pytest.approx([0.015, 0.010, 0.005, 0.0, -0.005])
    # Small sigma_m caps the margin; a second source clears it.
    ex.page_record["height"] = {"offset_m": 0.0, "sigma_m": 0.002, "sources": [{"name": "overhead"}]}
    assert ex._overhead_height_margin() == pytest.approx(0.002)
    ex.page_record["height"] = {"offset_m": 0.0, "sigma_m": 0.002, "sources": [{"name": "overhead"}, {"name": "touch 0"}]}
    assert ex._overhead_height_margin() == 0.0


def test_first_curved_constellation_hold_clears_dome_crown_and_steps_down_smoothly(setup, monkeypatch):
    """An unseeded constellation page's flank markers sit below a curved dome crown: touch 0 adds
    CONSTELLATION_DOME_MARGIN_M so it clears a +13 mm dome without touching, and on a flat skin steps down in
    HOLD_STEP_M increments to start_above_m."""
    # Curved dome bulging +13 mm above the flank-sticker chord plane: starts at 25 mm (+12 mm over dome), no poke.
    ex, _, made = _gauged(setup, monkeypatch, lambda i, xy, hover, frame: [hover - 0.013] * 5,
                          fresh=True, patches=False)
    ex.page_record["page_source"] = "constellation"
    assert ex._overhead_height_margin() == pytest.approx(ex.CONSTELLATION_DOME_MARGIN_M)
    assert ex._gauge_point(0, [0.0, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [m[2] for m in made] == pytest.approx([0.025, 0.023])
    # Overhead constellation setup records "source": "constellation" (not "page_source").
    ex.page_record = {"source": "constellation"}
    ex._hold_low = 0.0
    assert ex._overhead_height_margin() == pytest.approx(ex.CONSTELLATION_DOME_MARGIN_M)
    # Flat skin on the chord plane (0 mm): steps down in 5 mm increments 25 -> 20 -> 15 -> 10 mm.
    ex, _, made = _gauged(setup, monkeypatch, lambda i, xy, hover, frame: [hover] * 5,
                          fresh=True, patches=False)
    ex.page_record["page_source"] = "constellation"
    assert ex._gauge_point(0, [0.0, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [m[2] for m in made] == pytest.approx([0.025, 0.020, 0.015, 0.010])


def test_a_rise_on_frames_that_disagree_holds_for_the_holds_tries_and_the_holds_after_it_once_confirmed(setup,
                                                                                                        monkeypatch):
    """A reading whose frames disagree, one of them 3 mm under the tip, raises it 7 mm at once, and the hold's next
    try starts there; only a firm reading sets where the holds after it start (with no first hold's skin about them):
    none, and the next hold starts 5 mm over where the first began; one at the raised stand, of the skin 11 mm
    under the tip, and it starts 5 mm over where that reading puts a tip 10 mm over the skin (the stand, less the
    1 mm the reading was past the aim)."""
    rise, apart = [3.0, 9.0, 12.0, 14.0, 16.0], [13.0, 8.5, 11.0, 12.0, 15.0]
    for tries, low, next_at in (([apart, apart], 0.0, 0.015), ([[11.0] * 5], -0.006, 0.021)):
        readings = iter([rise, apart, *tries, [10.0] * 5])
        ex, _, made = _gauged(setup, monkeypatch, lambda *a, r=readings: (np.asarray(next(r)) * 1e-3).tolist(),
                              fresh=True, patches=False)
        assert bool(ex._gauge_point(0, [0.0, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))) == (low < 0)
        assert [m[2] for m in made] == pytest.approx([0.010] + [0.017] * (1 + len(tries)))
        assert ex._hold_low == pytest.approx(low)
        assert ex._gauge_point(1, [0.01, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
        assert made[-1][2] == pytest.approx(next_at)


def test_a_step_toward_the_skin_is_no_depth_for_the_holds_after_it_until_a_firm_reading_there_confirms_it(
        setup, monkeypatch):
    """The skin lies on the prior page. The first hold's first reading agrees but is 5 mm far: the tip goes 5 mm down,
    where a reading whose frames disagree has its nearest true, 5 mm under the tip, and raises it 5 mm again; a firm
    reading there needs no step. The next hold (no first hold's skin about it) starts 5 mm over that stand, not at the
    depth of the step taken before any reading there (5 mm over the skin, 2026-10-20's first rule). A single group's
    reading sets nothing."""
    def heights(i, xy, hover, frame):
        k = len([m for m in made if m[0] != "lift"]) - 1
        if k == 0:
            return [hover + 0.005] * 5                                             # agreeing, 5 mm far
        if k == 1:
            return [hover + v * 1e-3 for v in (0.0, 2.0, 3.0, 4.0, 7.0)]            # frames apart, the nearest true
        return [hover] * (1 if i == 2 else 5)
    ex, _, made = _gauged(setup, monkeypatch, heights, fresh=True, patches=False)
    for i in range(3):
        assert ex._gauge_point(i, [0.013 * i, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [(m[0], m[2]) for m in made] == [(0, pytest.approx(0.010)), (0, pytest.approx(0.005)),
                                            (0, pytest.approx(0.010)), (1, pytest.approx(0.015)),
                                            (1, pytest.approx(0.010)), (2, pytest.approx(0.015))]
    assert ex._hold_low == 0.0                                                    # the last, one group: none set


def test_a_curved_hold_after_the_first_starts_5_mm_over_the_depth_before_it(setup, monkeypatch):
    """The holds after the first fly to the depth the hold before them read, open-loop and unguarded: on 2026-10-18's
    silicone the fifth stood 1.1 mm over a skin some 9 mm higher than under the third, its frames agreeing.
    With no first hold's skin about it, each starts HOLD_STEP_M higher and comes down a firm step: there it stands
    6 mm over that skin, and rises."""
    skin = {0.0: 0.0, 0.013: 0.009}                                               # mm over the prior page, by x
    ex, _, made = _gauged(setup, monkeypatch, lambda i, xy, hover, frame: [hover - skin[round(float(xy[0]), 3)]] * 5,
                          fresh=True, patches=False)
    for i, x in enumerate((0.0, 0.013, 0.0)):
        assert ex._gauge_point(i, [x, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
    over = [m[2] - skin[round(m[1][0], 3)] for m in made]
    assert over == pytest.approx([0.010, 0.006, 0.010, 0.024, 0.019, 0.014, 0.010])
    assert ex._hold_low == 0.0


def test_the_holds_after_a_firm_first_start_over_its_skin_where_its_patch_surrounds_them(setup, monkeypatch):
    """The holds after the first started HOLD_STEP_M over the stand the last firm reading needed no step at: 13.7-17.1
    mm over the skin, two readings or three each (2026-10-20). Within the patch of a first hold that read firm they
    start touch.start_above_m and HOLD_SKIN_M over its skin (a quadric through the patch) along its normal, which on a
    40 mm forearm reads within the hold's band at once; past the patch, or after a first hold read by too few frames to
    be firm, as before. Replayed over 63 set-ups (2026-10-13..20), 940 readings became 799, and no later hold started
    under 9.1 mm over its field (before: 8.1)."""
    radius = 0.040

    def over(xy):                                                               # the forearm's skin, m over the page
        return float(np.sqrt(radius ** 2 - xy[0] ** 2) - radius)
    for groups, firm in ((2, False), (5, True)):
        ex, program, made = _gauged(setup, monkeypatch, lambda i, xy, hover, frame, n=groups: [hover - over(xy)] * (
            n if i == 0 else 5), fresh=True)
        holds = np.array(CURVED_HOLDS)
        assert ex._gauge_point(0, holds[0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
        assert (ex._start is not None) == firm and ex._provisional is not None
        assert ex._gauge_point(1, holds[1], {"known": False, "level": 0.0}, 0.010, np.eye(4))
        stands = [m[2] for m in made if m[0] == 1]
        slope = abs(holds[1][0]) / np.sqrt(radius ** 2 - holds[1][0] ** 2)
        if firm:   # once, 11.5 mm over the skin along its normal
            assert len(stands) == 1 and stands[0] - over(holds[1]) == pytest.approx(
                0.0115 * np.sqrt(1 + slope ** 2), abs=3e-4)
        else:      # 5 mm over the first's stand, then a step down
            assert stands == pytest.approx([0.015, 0.010], abs=1e-6)
    low = ex._hold_low
    far = np.array([0.0, 0.05])                                                # past the firm first hold's patch
    ex._gauge_point(2, far, {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [m[2] for m in made if m[0] == 2][0] == pytest.approx(0.010 - low + ex.HOLD_STEP_M)
    # 2026-10-24: there by the stand a hold stood 16.2 mm over the silicone and was held again; past the patch it
    # starts HOLD_SKIN_M over the skin the locate's over-centre views' depth puts there (_skin_over), when it has one
    grid = far + np.stack(np.meshgrid(*[np.linspace(-0.003, 0.003, 9)] * 2), -1).reshape(-1, 2)
    ex._over_skin = [{"points": np.c_[grid, np.full(len(grid), 0.003)], "tcp": np.array([0.0, 0.0, 0.050]),
                      "tip": np.array([0.0, 0.0, 0.0485])}]
    ex._gauge_point(3, far, {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [m[2] for m in made if m[0] == 3][0] == pytest.approx(0.010 + 0.003 + 0.0015 + ex.HOLD_SKIN_M)


def test_a_later_curved_hold_starts_over_the_skin_the_nearest_firm_reading_put_a_grid_step_from_it(setup,
                                                                                                    monkeypatch):
    """bef888 (2026-10-25): the far column 9 mm under the rest stood ~20 mm by the stand every row. Over the nearest
    firm reading's skin within HOLD_NEAR_M the next row reads at once; past it, or by two groups, the stand as before."""
    skin, groups = {0.0: 0.0, 0.025: -0.009}, {5: 2}                              # m over the prior page, by x

    def heights(i, xy, hover, frame):
        return [hover - skin[round(float(xy[0]), 3)]] * groups.get(i, 5)
    ex, _, made = _gauged(setup, monkeypatch, heights, fresh=True, patches=False, near=True,
                          skin_at=lambda xy: skin[round(float(xy[0]), 3)])
    for i, xy in enumerate(([0.0, 0.0], [0.025, 0.0], [0.0, 0.022], [0.025, 0.022])):
        assert ex._gauge_point(i, xy, {"known": False, "level": 0.0}, 0.010, np.eye(4))
    over = [(m[0], round(m[2] - skin[round(m[1][0], 3)], 6)) for m in made if isinstance(m[0], int)]
    assert over == [(0, 0.010), (1, 0.0195), (1, 0.0145), (1, 0.010), (2, 0.0105), (3, 0.0105)]   # the stand: 0.024
    assert any("touch 3: starts over the skin touch 1 read 22.0 mm from it, -9.0 mm over the page" in text
               for _, _, text in setup.node.events)
    for i, xy in ((4, [0.025, 0.06]), (5, [0.0, 0.06]), (6, [0.0, 0.08])):   # 38 mm from all; two groups; 20 mm from 5
        made.clear()
        low = ex._hold_low
        ex._gauge_point(i, xy, {"known": False, "level": 0.0}, 0.010, np.eye(4))
        assert i == 5 or made[0][2] == pytest.approx(0.010 - low + ex.HOLD_STEP_M)


def test_a_later_curved_hold_starts_over_a_reading_before_the_hold_the_pen_stands_at_when_one_is_near(setup,
                                                                                                      monkeypatch):
    """The hop to a hold is planned ahead as the hold before it arrives, before it reads: a later hold starts over the
    nearest firm reading taken before that hold when one lies within HOLD_NEAR_M, so the planned hop holds; that
    hold's own reading only when none does (each hold after the first, here)."""
    ex, _, made = _gauged(setup, monkeypatch, lambda i, xy, hover, frame: [hover] * 5, fresh=True, patches=False,
                          near=True, skin_at=lambda xy: 0.0)
    for i, xy in enumerate(([0.0, 0.0], [0.025, 0.0], [0.025, 0.022], [0.004, 0.022])):
        ex._hop_from = (i - 1, np.zeros(3)) if i else None                    # the pen at the hold before (_hold_travel)
        assert ex._gauge_point(i, xy, {"known": False, "level": 0.0}, 0.010, np.eye(4))
    texts = [text for _, _, text in setup.node.events]
    assert any("touch 1: starts over the skin touch 0 read 25.0 mm" in t for t in texts)        # none older: its own
    assert any("touch 2: starts over the skin touch 1 read 22.0 mm" in t for t in texts)
    assert any("touch 3: starts over the skin touch 0 read 22.4 mm" in t for t in texts)        # not touch 2's, 21.0
    ex._hop_from = None                                                                       # lifted off: any reading
    assert ex._skin_near(np.eye(4), [0.004, 0.03])[2] == 3


def test_skin_near_uses_latest_accepted_read_and_ignores_superseded_and_unused(setup, monkeypatch):
    """_skin_near takes only the latest non-unused read per touch: a superseded close firm read at the same xy,
    an unused/purged touch, or a rejected earlier side retry never poisons a later hold's start height."""
    ex, _, _ = _gauged(setup, monkeypatch, lambda *a: None, fresh=True, patches=False, near=True)
    ex.stack["page"]["height"]["gauge_spread_m"] = 0.002
    ex._hop_from = None
    read_noisy = {"touch": 0, "xy": [0.0, 0.0], "point": [0.0, 0.0, 0.0141], "height_m": 0.00999,
                  "heights_m": [0.0016, 0.00999, 0.02951], "spread_m": 0.02791, "frames": 3}
    read_close = {"touch": 0, "xy": [0.0, 0.0], "point": [0.0, 0.0, 0.0327], "height_m": -0.00173,
                  "heights_m": [-0.0025, -0.00173, -0.00113], "spread_m": 0.00137, "frames": 3}
    read_skin = {"touch": 0, "xy": [0.0, 0.0], "point": [0.0, 0.0, -0.0084], "height_m": 0.02330,
                 "heights_m": [0.02315, 0.02330, 0.02344], "spread_m": 0.00029, "frames": 3}

    # Superseded firm read (#2, +32.7 mm) before accepted firm read (#3, -8.4 mm) at identical xy.
    ex.page_record["gauge"] = [dict(read_noisy), dict(read_close), dict(read_skin)]
    near = ex._skin_near(np.eye(4), [0.011, 0.0])
    assert near is not None
    assert near[0] == pytest.approx(-0.0084)
    assert near[1] == pytest.approx(0.011)
    assert near[2] == 0

    # Purged touch (unused=True) is never returned by _skin_near.
    ex._purge_hold_patch(0)
    assert ex._skin_near(np.eye(4), [0.011, 0.0]) is None

    # Rejected touch (_reject_gauge_touch) is never returned by _skin_near.
    ex.page_record["gauge"] = [dict(read_close), dict(read_skin)]
    ex._reject_gauge_touch(0)
    assert ex._skin_near(np.eye(4), [0.011, 0.0]) is None

    # A failed final read (unused=True) drops the touch instead of resurrecting an earlier superseded read.
    ex.page_record["gauge"] = [dict(read_close), {**read_skin, "unused": True}]
    assert ex._skin_near(np.eye(4), [0.011, 0.0]) is None

    # Multi-side retry (0, +4 mm, -4 mm): side 0 at [0, 0] is closer (10 mm) to [-10, 0] mm than side 1 at [4, 0] mm
    # (14 mm), but side 0 failed and side 1 was accepted, so _skin_near must return side 1's height.
    side0_rejected = {**read_close, "xy": [0.0, 0.0], "unused": True}
    side1_accepted = {**read_skin, "xy": [0.004, 0.0], "point": [0.004, 0.0, -0.0084]}
    ex.page_record["gauge"] = [side0_rejected, side1_accepted]
    near = ex._skin_near(np.eye(4), [-0.010, 0.0])
    assert near is not None
    assert near[0] == pytest.approx(-0.0084)
    assert near[1] == pytest.approx(0.014)
    assert near[2] == 0


def test_gauge_try_step_marks_superseded_reads_unused_so_next_hold_starts_on_final_skin(setup, monkeypatch):
    """End-to-end _gauge_point/_gauge_try: when touch 0 steps away from noisy and false-close reads before accepting
    the true skin (-8.4 mm), superseded reads are marked unused and touch 1 starts over -8.4 mm, not +32.7 mm;
    likewise a side-stepped touch starts later holds on the accepted side."""
    script = iter([
        ([0.0016, 0.00999, 0.02951], 0.0141),       # touch 0 try 1: noisy -> lift +8.4 mm
        (None, None),                                # touch 0 lift out of range -> half back down
        ([-0.0025, -0.00173, -0.00113], 0.0327),    # touch 0 try 2: false close firm -> lift +12.5 mm
        (None, None),                                # touch 0 near-tip recovery -> hover - 8 mm
        ([0.02315, 0.02330, 0.02344], -0.0084),     # touch 0 try 3: true skin accepted
        ([0.010, 0.0101, 0.0102], -0.0084),         # touch 1 try 1: accepted at once
        ([0.008, 0.012, 0.016], 0.0250),            # touch 2 side 0: disagrees -> unused
        ([0.010, 0.0101, 0.0102], -0.0050),         # touch 2 side 1 (+4 mm): accepted
    ])
    skin_z = {}

    def heights(i, xy, hover, frame):
        g, z = next(script)
        if z is not None:
            skin_z[i] = z
        return g

    ex, _, made = _gauged(setup, monkeypatch, heights, fresh=True, patches=False, near=True,
                          skin_at=lambda xy: skin_z[made[-1][0]])
    ex.stack["page"]["height"]["gauge_spread_m"] = 0.002
    ex.stack["page"]["height"]["hold_high_accept_m"] = 0.025
    monkeypatch.setattr(ex, "MOVED_SPREAD_M", 0.003)
    paper = {"known": False, "level": 0.0}

    assert ex._gauge_point(0, [0.0, 0.0], paper, 0.010, np.eye(4))
    touch0_reads = [r for r in ex.page_record["gauge"] if r["touch"] == 0]
    assert len(touch0_reads) == 3
    assert [bool(r.get("unused")) for r in touch0_reads] == [True, True, False]

    made.clear()
    assert ex._gauge_point(1, [0.011, 0.0], paper, 0.010, np.eye(4))
    assert made[0][2] == pytest.approx(0.010 - 0.0084 + ex.HOLD_NEAR_SKIN_M)

    # Touch 2 at [-0.015, 0.0] fails side 0 (z=+25 mm) and succeeds on side 1 at [-0.011, 0.0] (z=-5 mm).
    assert ex._gauge_point(2, [-0.015, 0.0], paper, 0.010, np.eye(4))
    near = ex._skin_near(np.eye(4), [-0.022, 0.0])
    assert near is not None
    assert near[0] == pytest.approx(-0.0050)
    assert near[1] == pytest.approx(0.011)
    assert near[2] == 2


def test_surface_hold_and_skin_camera_turn_ignore_unused_and_superseded_reads(setup, monkeypatch):
    """_surface_hold drops the point of an unused firm read (preventing purged/rejected reads from entering
    curved.fit), and skin_camera_turn inspects only the latest non-unused read per touch."""
    from scipy.spatial.transform import Rotation

    ex = setup.ex
    ex.stack["page"]["height"] = {"gauge": "use", "gauge_spread_m": 0.002}
    read_firm = {"touch": 0, "xy": [0.0, 0.0], "point": [0.0, 0.0, 0.0327],
                 "heights_m": [0.010, 0.0101, 0.0102], "spread_m": 0.0002, "frames": 3}
    assert ex._surface_hold(read_firm)["point"] == [0.0, 0.0, 0.0327]
    assert ex._surface_hold({**read_firm, "unused": True})["point"] is None

    tcp_old, tcp_new = np.eye(4), np.eye(4)
    tcp_old[:3, :3] = Rotation.from_euler("xyz", [20, -15, 40], degrees=True).as_matrix()
    tcp_new[:3, :3] = Rotation.from_euler("yz", [145, -25], degrees=True).as_matrix()
    page, cam = np.eye(4), np.eye(4)
    tilt = [0.013, -0.008]
    ex._sensing = SimpleNamespace(wrist="real")
    ex.page_record = {"surface": {"base_from_page": page.tolist()}, "gauge": [
        {"touch": 0, "tcp": tcp_old.tolist()},
        {"touch": 0, "tcp": tcp_old.tolist(), "by": "wrist_2"},
        {"touch": 1, "tcp": tcp_old.tolist()},
        {"touch": 1, "tcp": tcp_new.tolist()},
    ]}
    got = ex.skin_camera_turn(tilt, tcp_new, cam)
    expected = cam[:3, :3].T @ tcp_new[:3, :3] @ (tcp_new[:3, :3].T @ page[:3, :2] @ tilt)
    np.testing.assert_allclose(got, expected, atol=1e-12)


def _hop_executor(setup, monkeypatch, refuse=False, dip_m=0.0):
    """setup's executor over the base's page with a travel planner that runs straight through its via points (the tip
    `dip_m` under them midway; refuse: PlanError for any via): the travels it plans, as their via lists."""
    from tatbot_motion import PlanError

    ex, travels = setup.ex, []
    ex.camera, ex.correction = np.eye(4), np.eye(4)

    def plan_travel(*, q_seed, base_from_tcp, kin, motion, via=None):
        travels.append(via)
        if via and refuse:
            raise PlanError("the tip trails its reference by 9.99 mm at t=1.00 s")
        tip = np.array([kin.fk(q_seed)[:3, 3], *(via or []), base_from_tcp[:3, 3]], float)
        tip[len(tip) // 2, 2] -= dip_m if via else 0.0
        return SimpleNamespace(t=np.arange(len(tip), dtype=float), q=np.column_stack([tip, np.zeros((len(tip), 4))]),
                               qd=np.zeros((len(tip), 7)), tip=tip, arc_m=np.full(len(tip), np.nan),
                               phase=np.full(len(tip), 2, np.uint8))
    monkeypatch.setattr(tatbot_motion, "plan_travel", plan_travel, raising=False)
    return ex, travels


def _stand(x, z, turn=0.0):   # a hold's stand over the base's page, the pen turned `turn` about its axis
    return geometry.rpy_matrix([x, 0.0, z], [0.0, 0.0, turn])


def test_a_hold_after_another_is_flown_to_up_and_over_in_one_move(setup, monkeypatch):
    """Between the 2026-10-20 tattoo's holds a 20 mm lift, a ~1 s stop and a travel down took 8.4-11.5 s and three of
    the arm's stick-slip starts and stops. From the stand another hold left the pen at, the next hold is one travel
    through tatbot_motion.hop_via: up along the page's normal, over, down onto its stand, with no lift. Its own steps
    travel straight; so does a hold the pen was lifted off since."""
    ex, travels = _hop_executor(setup, monkeypatch)
    ex._hold_travel(0, _stand(0.0, 0.010))
    assert travels == [None] and setup.lifts == []                       # nothing held before it: straight
    ex._hold_travel(1, _stand(0.035, 0.015))
    way = np.asarray(travels[-1])
    assert len(way) > 50 and setup.lifts == [] and len(setup.io.executed) == 2
    assert way[0, 2] > 0.010 and abs(way[0, 0]) < 1e-3                     # off the first along the normal...
    assert way[-1, 2] > 0.015 and abs(way[-1, 0] - 0.035) < 1e-3            # ...and down onto the second
    assert way[len(way) // 2, 2] == pytest.approx(0.0125 + 0.75 * MOTION["touch"]["lift_m"], abs=2e-4)   # midway
    ex._hold_travel(1, _stand(0.035, 0.010))                               # the hold's own step: straight
    assert travels[-1] is None and setup.lifts == []
    ex.lift("touch 1 lift")                                                  # lifted off since
    ex._hold_travel(2, _stand(0.0, 0.010))
    assert travels[-1] is None and setup.lifts == [MOTION["touch"]["lift_m"]]
    assert not [text for kind, _, text in setup.node.events if kind == "replan"]


def test_first_hold_uses_the_hop_when_the_direct_plan_is_refused(setup, monkeypatch):
    from tatbot_motion import PlanError

    ex, travels = _hop_executor(setup, monkeypatch)
    plan = tatbot_motion.plan_travel

    def refuse_direct(**kwargs):
        if kwargs["via"] is None:
            raise PlanError("direct approach exceeds a joint limit")
        return plan(**kwargs)

    monkeypatch.setattr(tatbot_motion, "plan_travel", refuse_direct)
    setup.io.q[2] = ex.READY_HIGH_M
    ex._approach_high = True
    ex._hold_travel(0, _stand(.020, .015))
    assert len(travels) == 1 and travels[0] and len(setup.io.executed) == 1


def test_an_approach_high_hold_descends_straight_when_already_clear(setup, monkeypatch):
    """After go_ready leaves the pen at READY_HIGH_M on a fresh setup, the first hold descends straight onto its stand
    instead of hopping sideways at READY_HIGH_M; from lower down it still hops up and over."""
    ex, travels = _hop_executor(setup, monkeypatch)
    setup.io.q[:3] = [0.0, 0.0, ex.READY_HIGH_M]
    ex._approach_high = True
    ex._hold_travel(0, _stand(0.020, 0.015))
    assert travels == [None] and not ex._approach_high
    setup.io.q[:3] = [0.0, 0.0, 0.010]
    ex._approach_high, ex._hop_from = True, None
    ex._hold_travel(1, _stand(0.020, 0.015))
    assert travels[-1] is not None and not ex._approach_high


def test_existing_hold_rejects_two_tilted_exposures_after_a_stationary_one(setup, monkeypatch):
    ex = _retracking(setup, monkeypatch)
    ex.clock = Ticking(48.6)
    ex._watching = ex._watched = True
    ex._watch_pts = ex._drawing({"ops": [LINE]})
    ex.page_record["touches"] = [{"xy": [0., 0.]}]
    tilted, _ = _tile_seen(tilt=(np.tan(np.radians(8.)), 0.))
    setup.node.marks = [(46., ex.marks), (47., tilted)]
    ex._setup_watch()
    setup.node.marks.append((48., tilted))
    with pytest.raises(ex_mod.SheetMoved, match="tilted"):
        ex._setup_watch()


def test_tilt_spanning_the_reference_median_stops_at_the_next_exposure(setup, monkeypatch):
    ex = _retracking(setup, monkeypatch)
    ex.clock = Ticking(47)
    ex._watching = True
    ex.page_record["touches"] = [{"xy": [0., 0.]}]
    still, _ = _tile_seen()
    tilted, _ = _tile_seen(tilt=(np.tan(np.radians(8.)), 0.))
    setup.node.marks = [(t, still) for t in (42, 43, 44, 45)] + [(46.5, tilted)]
    ex._watch_from({"ops": [LINE]})
    assert ex.marked_at == 47
    stop = ex._hold_travel_stop()
    ex.clock.t = 48
    setup.node.marks.append((48, tilted))
    with pytest.raises(ex_mod.SheetMoved, match="tilted"):
        stop()


def test_a_hold_cannot_confirm_tilt_with_an_exposure_from_before_the_move_settled(setup, monkeypatch):
    ex = _retracking(setup, monkeypatch)
    ex.clock = Ticking(47)
    ex._watching = ex._watched = True
    ex._watch_pts = ex._drawing({"ops": [LINE]})
    ex.page_record["touches"] = [{"xy": [0., 0.]}]
    tilted, _ = _tile_seen(tilt=(np.tan(np.radians(8.)), 0.))
    setup.node.marks = [(46.5, tilted)]
    monkeypatch.setattr(ex, "_settled_moves", lambda *args, **kwargs: ([], 45.))  # still window started before the wait
    ex._wait_still({"ops": [LINE]}, setup.ledger)
    ex.marked_at = 47.
    stop = ex._hold_travel_stop()
    ex.clock.t = 48
    setup.node.marks.append((48, tilted))
    assert not stop()
    ex._setup_watch()
    ex.clock.t = 49
    setup.node.marks.append((49, tilted))
    with pytest.raises(ex_mod.SheetMoved, match="tilted"):
        stop()


def test_post_move_reference_fallback_cannot_reuse_corners_from_before_the_wait(setup, monkeypatch):
    ex = _retracking(setup, monkeypatch)
    ex.clock = Ticking(47)
    setup.node.marks = [(46.5, ex.marks)]
    ex.marks = None
    ex._wait_still({"ops": [LINE]}, setup.ledger)
    ex._mark_reference(ex.clock.now())
    assert ex.marks is None


def test_initial_mark_reference_fallback_preserves_exclusive_zero_cutoff(setup, monkeypatch):
    ex = _retracking(setup, monkeypatch)
    ex.clock = Ticking(5.)
    setup.node.marks = [(0., ex.marks)]
    ex.marks = None
    ex._mark_reference(ex.clock.now())
    assert ex.marks is None


def test_hold_travel_stop_catches_two_confirmed_tilts_before_starting_travel(setup, monkeypatch):
    ex = _retracking(setup, monkeypatch)
    ex.clock = Ticking(47.)
    ex._watching = True
    ex.page_record["touches"] = [{"xy": [0., 0.]}]
    still, _ = _tile_seen()
    tilted, _ = _tile_seen(tilt=(np.tan(np.radians(8.)), 0.))
    setup.node.marks = [(42., still), (43., still), (44., still), (45.5, tilted), (46.5, tilted)]
    ex._watch_from({"ops": [LINE]})
    with pytest.raises(ex_mod.SheetMoved, match="tilted"):
        ex._hold_travel_stop()


@pytest.mark.parametrize("reading", ["tilt_on_arrival", "slide_visible_after_grab", "slide_before_retry",
                                    "slide_during_retry"])
def test_look_over_checks_the_whole_approach_before_and_after_the_wrist_grab(setup, monkeypatch, reading):
    ex = _retracking(setup, monkeypatch)
    ex.clock = Ticking(10.)
    ex.stack["page"].setdefault("surface", {})["mode"] = "fitted"
    ex.stack["page"]["track"]["look_m"] = 0.015
    still, _ = _tile_seen()
    tilted, _ = _tile_seen(tilt=(np.tan(np.radians(8.)), 0.))
    setup.node.marks = [(t, still) for t in (6., 7., 8., 9.)]
    ex._watch_from({"ops": [LINE]})
    reacquired, grabs = [], []
    monkeypatch.setattr(ex, "_curved", lambda: True)
    monkeypatch.setattr(ex, "_reacquire", lambda *args, **kwargs: reacquired.append(args[2]))
    monkeypatch.setattr(ex, "surface", _level_surface)
    monkeypatch.setattr(ex, "_joins", lambda op, arc: False)
    monkeypatch.setattr(ex, "_skin_tilted", lambda skin: "")

    def arrive(make, phase, what, ledger=None, **kw):
        if reading == "tilt_on_arrival":
            setup.node.marks.extend([(10.2, tilted), (11.2, tilted)])
        else:
            setup.node.marks.append((11.2, still))
        ex.clock.t = 14.5

    def slow_skin():
        grabs.append(True)
        if reading == "slide_visible_after_grab":
            # Both history reads are oldest-first. An earlier exposure is visible only on the second read.
            setup.node.marks.insert(-1, (10.2, _tile_seen(dx=.030)[0]))
        if reading in ("slide_before_retry", "slide_during_retry"):
            if len(grabs) == 1:
                if reading == "slide_before_retry":
                    ex.clock.then = lambda stamp: setup.node.marks.append((stamp, _tile_seen(dx=.030)[0]))
                return None
            setup.node.marks.append((ex.clock.now(), _tile_seen(dx=.030)[0]))
        ex.clock.t += 0.8
        return _level_ring(0.001)

    ex.move = arrive
    ex.tracker = SimpleNamespace(cam=object(), correcting=False, skin_here=slow_skin)
    ex._look_over({"ops": [LINE]}, LINE, 0.0, setup.ledger)
    assert len(reacquired) == 1
    if reading == "tilt_on_arrival":
        assert not grabs and "tilted" in reacquired[0]
    else:
        assert len(grabs) == (2 if reading == "slide_during_retry" else 1)
        assert "off the approaching stroke" in reacquired[0]


def test_overhead_slide_after_dispatch_stops_the_descent_before_a_wrist_read(setup, monkeypatch):
    ex = _retracking(setup, monkeypatch)
    ex.clock, ex.machine = Ticking(24.075), Switch()
    ex.machine.set(True)
    ex._watched = True
    ex._chain_snap = ex.tracker.snapshot()
    traj = line_traj(LINE)
    traj.phase[:2] = ex_mod.P.PHASE_DESCEND
    monkeypatch.setattr(ex, "preplan", lambda *args: None)
    tick = ex._ticker({"ops": [LINE]}, 0, LINE, traj, setup.ledger)
    setup.node.marks = [(24., _tile_seen(dx=0.0092)[0])]
    tick(0)
    assert ex.machine.on and ex._stop_why is None
    ex.clock.sleep(1.)
    setup.node.marks.append((25., _tile_seen(dx=0.0092)[0]))
    tick(1)
    assert not ex.machine.on and "overhead" in ex._stop_why
    reacquired = []
    monkeypatch.setattr(ex, "_curved", lambda: True)
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id: reacquired.append(why))
    ex._leave_stopped({"ops": [LINE]}, LINE, 0.0, False, setup.ledger)
    assert len(reacquired) == 1 and "overhead" in reacquired[0]


def test_an_exposure_between_the_strokes_own_hover_and_its_dispatch_stops_the_approach(setup, monkeypatch):
    """A sheet carried back as the hover read it (sim2 mini-away, half-v4): the wrist frame predated the carry and
    passed, the 36.0 s exposure read the sheet 28 mm on its way, and the stroke was dispatched at 36.0175 s. Its approach
    watch began at dispatch, so the next exposure, a second later, was the first it read. The readings since the
    stroke's own hover began speak for its approach. One from before that hover still does not (the test above)."""
    ex = _retracking(setup, monkeypatch)
    ex.clock, ex.machine = Ticking(35.7175), Switch()
    ex._watched = True
    ex._chain_snap = ex.tracker.snapshot()
    ex._hovered(LINE)                                   # the hover over LINE's start begins to measure
    setup.node.marks = [(35.0, _tile_seen()[0]), (36.0, _tile_seen(dx=0.028)[0])]
    ex.clock.t = 36.0175                                # the hover passed; LINE is dispatched
    ex.machine.set(True)
    traj = line_traj(LINE)
    traj.phase[:2] = ex_mod.P.PHASE_DESCEND
    monkeypatch.setattr(ex, "preplan", lambda *args: None)
    tick = ex._ticker({"ops": [LINE]}, 0, LINE, traj, setup.ledger)
    tick(0)
    assert not ex.machine.on and "27.9 mm off the approaching stroke" in ex._stop_why


def test_a_stroke_without_its_own_hover_watches_its_approach_from_dispatch(setup, monkeypatch):
    """The window opens only for the stroke whose hover began it: another stroke's hover leaves the approach's
    watch at dispatch, as before."""
    ex = _retracking(setup, monkeypatch)
    ex.clock, ex.machine = Ticking(35.7175), Switch()
    ex._watched = True
    ex._chain_snap = ex.tracker.snapshot()
    ex._hovered({**LINE, "id": "other"})
    setup.node.marks = [(36.0, _tile_seen(dx=0.028)[0])]
    ex.clock.t = 36.0175
    ex.machine.set(True)
    traj = line_traj(LINE)
    traj.phase[:2] = ex_mod.P.PHASE_DESCEND
    monkeypatch.setattr(ex, "preplan", lambda *args: None)
    tick = ex._ticker({"ops": [LINE]}, 0, LINE, traj, setup.ledger)
    tick(0)
    assert ex.machine.on and ex._stop_why is None


def _dispatched_tick(ex, monkeypatch, setup, t):
    """LINE dispatched at `t` with its machine on and its first knots descending: its _ticker."""
    ex.clock.t = t
    ex.machine.set(True)
    traj = line_traj(LINE)
    traj.phase[:2] = ex_mod.P.PHASE_DESCEND
    monkeypatch.setattr(ex, "preplan", lambda *args: None)
    return ex._ticker({"ops": [LINE]}, 0, LINE, traj, setup.ledger)


def test_an_exposure_before_the_strokes_own_hover_does_not_stop_its_approach(setup, monkeypatch):
    """The window opens when the stroke's own hover begins to measure, not before it: a sheet read moved before the
    hover and still after it is the hover's to judge, not the approach's."""
    ex = _retracking(setup, monkeypatch)
    ex.clock, ex.machine = Ticking(35.7175), Switch()
    ex._watched = True
    ex._chain_snap = ex.tracker.snapshot()
    ex._hovered(LINE)
    setup.node.marks = [(35.0, _tile_seen(dx=0.028)[0]), (36.0, _tile_seen()[0])]
    tick = _dispatched_tick(ex, monkeypatch, setup, 36.0175)
    tick(0)
    assert ex.machine.on and ex._stop_why is None


def test_a_retried_pass_that_goes_down_on_an_earlier_hover_watches_from_dispatch(setup, monkeypatch):
    """A pass that ends before its stroke goes down (a pause, a dip) leaves its hover over the stroke behind. The
    retried pass that goes down on it (_measured_lately) has no hover of its own: what the overhead read during the
    pause is not its approach's to stop on (_over_start forgets the hover)."""
    ex = _retracking(setup, monkeypatch)
    ex.clock, ex.machine = Ticking(20.0), Switch()
    ex._watched = True
    ex._chain_snap = ex.tracker.snapshot()
    ex._hovered(LINE)                                   # the first pass's hover; then a pause
    setup.node.marks = [(21.0, _tile_seen(dx=0.028)[0]), (29.0, _tile_seen()[0])]
    ex.clock.t = 30.0
    for name in ("_read_and_stop", "refresh_page", "_off_plan", "_off_clear", "_watch_sheet", "_stroke_hold"):
        monkeypatch.setattr(ex, name, lambda *a, **k: None)
    for name in ("_take_peel_stop", "_take_skin_stop"):
        monkeypatch.setattr(ex, name, lambda *a, **k: "")
    monkeypatch.setattr(ex, "_measured_lately", lambda *a: True)
    assert ex._over_start({"ops": [LINE]}, LINE, 0, 0.0, setup.ledger, judge=False)
    assert ex._hover_op == ""
    tick = _dispatched_tick(ex, monkeypatch, setup, 30.0175)
    tick(0)
    assert ex.machine.on and ex._stop_why is None


def test_a_look_never_reads_from_an_earlier_hover_over_its_stroke(setup, monkeypatch):
    """A depth hold hovers over the first stroke, samples and dips; the stroke's own pass then looks over that start.
    The look goes before this pass's hover, so the hold's hover opens no window for it: a transient read during the
    samples is not the look's to stop on."""
    ex = _retracking(setup, monkeypatch)
    ex.clock = Ticking(10.)
    ex.stack["page"].setdefault("surface", {})["mode"] = "fitted"
    ex.stack["page"]["track"]["look_m"] = 0.015
    still, _ = _tile_seen()
    setup.node.marks = [(t, still) for t in (6., 7., 8., 9.)]
    ex._watch_from({"ops": [LINE]})
    ex._hovered(LINE)                                   # the depth hold's hover over LINE
    setup.node.marks.append((11., _tile_seen(dx=0.030)[0]))
    setup.node.marks.extend([(t, still) for t in (12., 20., 29.)])
    ex.clock.t = 30.
    reacquired = []
    monkeypatch.setattr(ex, "_curved", lambda: True)
    monkeypatch.setattr(ex, "_reacquire", lambda *args, **kwargs: reacquired.append(args[2]))
    monkeypatch.setattr(ex, "surface", _level_surface)
    monkeypatch.setattr(ex, "_joins", lambda op, arc: False)
    monkeypatch.setattr(ex, "_skin_tilted", lambda skin: "")
    ex.move = lambda *a, **k: setattr(ex.clock, "t", 31.)
    ex.tracker = SimpleNamespace(cam=object(), correcting=False, skin_here=lambda: _level_ring(0.001))
    ex._look_over({"ops": [LINE]}, LINE, 0.0, setup.ledger)
    assert reacquired == []


def test_a_rehover_after_a_set_up_opens_its_strokes_approach_window(setup, monkeypatch):
    """A set-up forgets the hover before it (_drop_skin); the rehover's first measurement binds the stroke afresh
    (_measure_over), so an exposure between it and dispatch stops the approach as after a plain hover."""
    ex = _retracking(setup, monkeypatch)
    ex.clock, ex.machine = Ticking(30.0), Switch()
    ex._watched = True
    ex._chain_snap = ex.tracker.snapshot()
    ex._hovered(LINE)
    monkeypatch.setattr(ex.tracker, "drop_skin", lambda: None, raising=False)
    setup.node.marks = [(31.0, _tile_seen(dx=0.050)[0])]   # before the set-up: never read near the skin
    ex.clock.t = 33.0
    ex._drop_skin()
    assert ex._hover_op == ""
    ex.clock.t = 35.7175
    ex._measure_over(LINE, f"{LINE['id']}-rehover", np.zeros(2), None, 0.0, setup.ledger)
    assert ex._hover_op == LINE["id"] and ex._hover_at == 35.7175
    setup.node.marks.append((36.0, _tile_seen(dx=0.028)[0]))
    tick = _dispatched_tick(ex, monkeypatch, setup, 36.0175)
    tick(0)
    assert not ex.machine.on and "27.9 mm off the approaching stroke" in ex._stop_why


def _watched_hover_retry(setup, monkeypatch):
    ex = _retracking(setup, monkeypatch)
    ex.clock, ex.machine = Ticking(20.), Switch()
    ex.wrist_port = SimpleNamespace()
    ex.stack["page"]["track"]["stop_m"] = 0.005
    setup.node.marks = [(t, ex.marks) for t in (16., 17., 18., 19.)]
    ex._watch_from({"ops": [LINE]})
    assert ex._watched
    return ex


def _tick_after_hover_retry(ex, setup, monkeypatch):
    assert ex._over_start({"ops": [LINE]}, LINE, 0, 0., setup.ledger, judge=True)
    tick = _dispatched_tick(ex, monkeypatch, setup, ex.clock.now() + 0.02)
    tick(0)


def test_unread_rehover_keeps_a_move_during_processing_when_its_print_vouches(setup, monkeypatch):
    ex = _watched_hover_retry(setup, monkeypatch)
    # Three still exposures while clear bring the arm back for a fresh hover.
    ex.clock.then = lambda t: setup.node.marks.append((t, ex.marks))
    ex.tracker.verdicts = [None, None, None, None]
    read = ex.tracker.at_hover

    def wrist_read(name, op_id, xy):
        if name.endswith("-rehover"):
            assert ex.clock.now() == 23.
            # Its gauge missed but its frame saw the print at the held position.
            ex.tracker.held = [[0., 0., 0.]]
            ex.tracker.prints = [[0., 0., 0.]]
            setup.node.marks.append((23.1, _tile_seen(dx=0.028)[0]))
            ex.clock.t = 23.3
        return read(name, op_id, xy)

    monkeypatch.setattr(ex.tracker, "at_hover", wrist_read)
    _tick_after_hover_retry(ex, setup, monkeypatch)
    assert [name for name, _, _ in ex.tracker.hovers][-2:] == ["s0000-rehover", "s0000-hover2"]
    assert any("the page stays" in msg for _, _, msg in setup.node.events)
    assert not ex.machine.on and "27.9 mm off the approaching stroke" in ex._stop_why


def test_successful_rehover_excludes_a_move_while_the_view_was_clear(setup, monkeypatch):
    ex = _watched_hover_retry(setup, monkeypatch)
    moved, _ = _tile_seen(dx=0.028)
    ex.tracker.verdicts = [None, None, "added"]

    def clear(ledger):
        ex.clock.then = lambda t: setup.node.marks.append((t, moved if t == 21. else ex.marks))

    monkeypatch.setattr(ex, "clear_view", clear)
    _tick_after_hover_retry(ex, setup, monkeypatch)
    assert [name for name, _, _ in ex.tracker.hovers] == ["s0000-hover", "s0000-hover2", "s0000-rehover"]
    assert ex._stop_why is None and ex.machine.on


@pytest.mark.parametrize("moved_on_retry", [False, True])
def test_retried_hover_travel_excludes_a_move_during_the_continue_decision(setup, monkeypatch, moved_on_retry):
    ex = _watched_hover_retry(setup, monkeypatch)
    setup.io.script = [("error", 0, {}, None), ("ok", 1, {}, None)]

    def decide(reason, ledger):
        assert reason == "latched"
        setup.node.marks.extend([(21., _tile_seen(dx=0.028)[0]), (22., ex.marks)])
        ex.clock.t = 24.
        setup.io.at_tick[0] = arrive
        return rules.CONTINUE

    def arrive():
        if moved_on_retry:
            setup.node.marks.append((24.5, _tile_seen(dx=0.040)[0]))
        ex.clock.t = 25.

    monkeypatch.setattr(ex, "wait_decision", decide)
    _tick_after_hover_retry(ex, setup, monkeypatch)
    assert len(setup.io.executed) == 2 and len(ex.tracker.hovers) == 1
    if moved_on_retry:
        assert not ex.machine.on and "39.9 mm off the approaching stroke" in ex._stop_why
    else:
        assert ex._stop_why is None and ex.machine.on


def test_a_rise_seen_during_travel_to_an_existing_gauge_hold_stops_the_approach(setup, monkeypatch):
    ex, _ = _hop_executor(setup, monkeypatch)
    _retracking(setup, monkeypatch)
    ex.clock = Ticking(46.6)
    ex._watching = ex._watched = True
    ex.page_record["touches"] = [{"xy": [0.0, 0.0]}]
    setup.io.q[2] = 0.060

    def sheet_rose():
        ex.clock.sleep(0.4)
        setup.node.marks.append((ex.clock.now(), _tile_seen(lift=0.005)[0]))

    setup.io.at_tick[0] = sheet_rose
    with pytest.raises(ex_mod.SheetMoved, match="5.0 mm"):
        ex._hold_travel(2, _stand(0.024, 0.010))
    assert setup.io.q[2] == pytest.approx(0.060)


def test_a_hold_the_arm_settled_an_encoder_count_off_hops_and_one_moved_off_lifts_first_and_says_so(setup, monkeypatch):
    """The arm settles a joint an encoder count after a hold's travel (up to 0.31 mm at the tip after 29 of the
    2026-10-20 tattoo's 56 holds): compared with the measured tip at 0.1 mm, half the hold changes neither hopped nor
    lifted and travelled straight at the holds' height. The stand its travel commanded is the hold's, within
    HOP_AT_M; a pen farther off it, moved since by anything but a lift, lifts off first and the event says why."""
    ex, travels = _hop_executor(setup, monkeypatch)
    ex._hold_travel(0, _stand(0.0, 0.010))
    setup.io.q[:3] += [0.00015, 0.0, -0.0001]                              # settled one count
    ex._hold_travel(1, _stand(0.035, 0.010))
    assert travels[-1] is not None and setup.lifts == []
    setup.io.q[2] += 0.004
    ex._hold_travel(2, _stand(0.0, 0.010))
    assert travels[-1] is None and setup.lifts == [MOTION["touch"]["lift_m"]]
    assert [text for kind, _, text in setup.node.events if kind == "replan"] == [
        "touch 2: no hop from touch 1 (the pen stands 4.0 mm off its stand): lifted off it first"]


def test_a_hop_a_latch_stopped_goes_on_up_and_over_from_where_it_stopped(setup, monkeypatch):
    """Continued after a latch, a hop is planned again up and over from where the arm stopped, never straight across
    at the height it had risen to."""
    ex, travels = _hop_executor(setup, monkeypatch)
    ex._hold_travel(0, _stand(0.0, 0.010))
    setup.io.script = [("latched", 2, {"latched": 1.0, "latch_reason": 1.0}, None)]
    operator = Operator(ex, rules.CONTINUE)
    ex._hold_travel(1, _stand(0.035, 0.010))
    assert operator.replies() == [(True, "")] and len(travels) == 3 and travels[-1] is not None
    assert np.allclose(setup.io.q[:3], [0.035, 0.0, 0.010]) and setup.lifts == []


@pytest.mark.parametrize("why", ["refused", "dips", "turns"])
def test_a_hop_the_arm_cannot_follow_dipping_or_turning_lifts_off_the_hold_first(setup, monkeypatch, why):
    """A hop the planner refuses, that would pass nearer the page than either end, or whose pen turns: the hold the pen
    stands at lifts along the page's normal as before, and the next hold is a straight travel from the lift's top."""
    ex, travels = _hop_executor(setup, monkeypatch, refuse=why == "refused", dip_m=0.020 if why == "dips" else 0.0)
    ex._hold_travel(0, _stand(0.0, 0.010))
    ex._hold_travel(1, _stand(0.035, 0.010, turn=0.05 if why == "turns" else 0.0))
    assert setup.lifts == [MOTION["touch"]["lift_m"]] and travels[-1] is None
    assert (len(travels) == 3) == (why != "turns")                        # the hop was planned, then not taken
    said = {"refused": "the tip trails its reference by 9.99 mm", "dips": "it passes", "turns": "its pen turns 0.050 rad"}
    assert [text for kind, _, text in setup.node.events if kind == "replan" and said[why] in text
            and text.startswith("touch 1: no hop from touch 0")]
    assert np.allclose(setup.io.q[:3], [0.035, 0.0, 0.010])


def test_a_pre_planned_hover_travel_starts_where_the_arm_stands(setup):
    """The hover travel pre-planned from the last stroke's untrimmed end, the arm 1.2 mm under it on the operator's
    trim (up to 2.0 mm, 2026-10-20, closed by the controller within 10 ms): it starts at the arm's joints and is the
    plan again after tatbot_motion.plan.START_BLEND_S."""
    from concurrent.futures import Future

    ex, io = setup.ex, setup.io
    t = np.linspace(0.0, 1.0, 101)
    q = np.zeros((101, 7))
    q[:, 0], q[:, 2] = np.linspace(0.0, 0.02, 101), 0.010
    travel = tatbot_motion.Trajectory(FakeKin.joint_names, t, q, np.zeros_like(q), q[:, :3].copy(), np.full(101, np.nan),
                                      np.full(101, 2, np.uint8))
    planned = Future()
    planned.set_result((travel, None))
    ex._preplan = ("s0000", planned, True, None)
    io.q = np.array([0.0, 0.0, 0.0088, 0.0, 0.0, 0.0, 0.0])
    out = ex._pre_travel(LINE)
    assert np.allclose(out.q[0], io.q) and np.allclose(out.tip[0], io.q[:3])
    later = t >= tatbot_motion.plan.START_BLEND_S
    assert np.allclose(out.q[later], q[later]) and np.allclose(travel.q, q)   # the pre-plan itself is left as it was


def test_gauge_holds_lift_off_the_last_only(setup, monkeypatch):
    """page.height.gauge use: the gauge holds are the touches, and each but the last leaves its lift to the next's
    travel (_hold_travel)."""
    ex = setup.ex
    ex.camera = np.eye(4)
    monkeypatch.setattr(ex, "_gauge_point", lambda i, xy, paper, above, heading, ledger=None: [np.array([*xy, 0.0])])
    contacts = ex.page_touches([[0.0, 0.0], [0.02, 0.0], [0.0, 0.02]])
    assert len(contacts) == 3 and setup.lifts == [MOTION["touch"]["lift_m"]]


# --- curved hover skin watch (ArmExecutor._skin_watch) ----------------------------------------------------------


class StubRigid(StubTracker):
    """A curved page's tracker stub with scripted hover skin heights over the field."""

    def __init__(self, ex, readings):
        super().__init__([0.0, 0.0])
        self.ex, self.skin, self.readings = ex, None, list(readings)

    def at_hover(self, name, op_id, plan_xy):
        self.hovers.append((name, op_id, np.asarray(plan_xy, float)))
        _, skin_m = self.readings.pop(0) if self.readings else ((0.0, 0.0), 0.0)
        surface, at = self.ex.surface(), np.asarray(plan_xy, float)
        points, normals = surface.lift(at + np.random.default_rng(0).uniform(-0.012, 0.012, (80, 2)))
        self.skin = None if skin_m is None else points + skin_m * normals
        return "added"


def _curved_hovering(setup, monkeypatch, readings, line=None):
    """The curved executor (a 40 mm forearm along page y, its field fitted) with hover stops;
    the page setup keeps that page, and the planners take the surface. (ex, the stroke, plans' surfaces, set-ups)"""
    from tatbot_session import curved

    ex, program, _ = _curved_executor(setup, monkeypatch)
    ex._install_surface(ex._fit_surface(program, ex.used()))
    field = ex.surface_field
    ex.stack["page"]["track"] = {"hover_stop": True, "second_view_m": 0.005, "mode": "correct"}
    ex.motion = {**MOTION, "approach": {**MOTION["approach"], "final_m": 0.005}}
    ex.io.q = np.array([0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0])

    def keep_page(program, touch, ledger=None):
        ex.camera, ex.correction, ex.surface_field, ex._surface_chart = np.eye(4), np.eye(4), field, None
    monkeypatch.setattr(ex, "setup_page", keep_page)
    monkeypatch.setattr(ex, "_stroke_hold", lambda *a, **k: None)   # the fixture's holds (_stroke_holding's tests)
    surfaces = []

    def plan_op(op, *, base_from_page, q_seed, kin, motion, speed_m_s, from_arc_m=0.0, pen_down_at_start=False,
                lift_at_end=True, pen=None, surface=None, lean=None, design_points_m=None, free_yaw_fallback=False):
        setup.calls.append({"op": op["id"], "points": np.asarray(op["points_m"], float), "seed": q_seed.copy()})
        surfaces.append(surface)
        return line_traj(op, from_arc_m)

    def plan_hover(op, *, base_from_page, q_seed, kin, motion, from_arc_m=0.0, pen=None, surface=None, lean=None,
                   look_m=0.0, design_points_m=None, free_yaw_fallback=False):
        setup.hovers.append({"op": op["id"], "start": np.asarray(op["points_m"][0], float)})
        q = np.array([q_seed, q_seed], float)
        q[1, :3] = [*op["points_m"][0], 0.01]
        return SimpleNamespace(t=np.array([0.0, 1.0]), q=q, qd=np.zeros((2, 7)), tip=q[:, :3],
                               arc_m=np.full(2, np.nan), phase=np.full(2, 1, np.uint8), info={"hover": True})
    monkeypatch.setattr(tatbot_motion, "plan_op", plan_op, raising=False)
    monkeypatch.setattr(tatbot_motion, "plan_hover", plan_hover, raising=False)
    ex.tracker = StubRigid(ex, readings)
    pages, again = [], None
    monkeypatch.setattr(ex, "_new_page", lambda program, touch, ledger: (pages.append(touch), keep_page(program, touch),
                                                                         ex._page_fresh()))   # setup_page's

    def restart(cls, ex_, since=0.0, centre=None):
        nonlocal again
        again = StubRigid(ex_, [])
        return again
    monkeypatch.setattr(ex_mod.track.Tracker, "start", classmethod(restart))
    stroke = line or {"op": "stroke", "id": "s0000", "closed": False, "points_m": [[0.0, 0.0], [0.0, 0.012]]}
    assert curved.config(ex.stack)["mode"] == "fitted" and ex._hover_on()
    return ex, stroke, surfaces, pages


@pytest.mark.parametrize("skin_m, mode, set_up", [(0.0022, "press", False), (0.003, "press", True),
                                                  (-0.003, "press", False), (0.003, "hover", True)])
def test_the_skin_under_a_curved_hover_is_read_against_the_field(setup, monkeypatch, skin_m, mode, set_up):
    """Past skin_m (2 mm) a warning (the depth keys trim it). Past skin_stop_m (2.5 mm) over the field the skin is not
    the one its hold read: the page is set up again at once, no pause, an inking pen's or a rehearsal's alike (the
    owner, 2026-11-19: one path; a rehearsal hovering over a raised mount stood ~1 mm over it). A skin 3 mm under it,
    within skin_stop_under_m, warns."""
    ex, stroke, _, pages = _curved_hovering(setup, monkeypatch, [((0.0, 0.0), skin_m)])
    ex.motion["pen"] = {**ex.motion["pen"], "mode": mode, "hover": {"height_m": 0.008, "settle_s": 0.0}}
    setup.io.script = [("ok", 1, {}, None)] * 2 + [("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [stroke]}, setup.ledger, touch=False) == "complete"
    texts = [(kind, text) for kind, _, text in setup.node.events if "the skin about the tip" in text]
    assert texts and f"{abs(skin_m) * 1e3:.2f} mm {'over' if skin_m > 0 else 'under'} the field" in texts[0][1]
    assert not any(kind == "pause" for kind, _ in texts) and pages == ([False] if set_up else [])
    assert ("sets the page up afresh" in texts[0][1]) == set_up
    assert set_up or "past page.surface.rigid.skin_m" in texts[0][1]


@pytest.mark.parametrize("gap, stopped", [(0.0022, False), (0.0028, True)])
def test_a_carried_pages_first_skin_reading_moves_it_only_within_the_depth_stop(setup, monkeypatch, gap, stopped):
    ex, stroke, _, pages = _curved_hovering(setup, monkeypatch, [((0.0, 0.0), gap)])
    monkeypatch.setattr(ex, "workspace", lambda: {})
    monkeypatch.setattr(ex, "surface", lambda: _level_surface(ex.used()))
    ex.tracker.at_hover("s0000-hover", "s0000", np.zeros(2))
    ex._fresh, ex._carry_unread, old = False, True, ex.used()
    assert ex._skin_watch({"ops": [stroke]}, stroke, 0, setup.ledger)   # both a stop and a carry need a new look
    assert not ex._carry_unread and ex._skins == []
    if stopped:
        assert pages == [False] and np.allclose(ex.used(), old)
        return
    assert pages == [] and (np.linalg.inv(old) @ ex.used())[2, 3] == pytest.approx(gap)
    assert "the carry's error along its normal" in setup.node.events[-1][2]
    assert setup.ledger.rows()[-1]["event"] == "page"
    lifted = ex.used()
    ex.tracker.at_hover("next-hover", stroke["id"], np.zeros(2))
    assert not ex._skin_watch({"ops": [stroke]}, stroke, 0, setup.ledger)
    assert np.allclose(ex.used(), lifted) and pages == []


def _watching(setup, monkeypatch, skin_m, quick=False):
    """_curved_hovering with an inking pen and one hover's skin reading: watch(trim in key presses, + up, as on_key
    keeps it; the side the hover before read past its stop) -> (set up?, what the hover said), on that same reading.
    quick (a sweep's hundreds of readings): the frame reads skin_m itself, and a set-up is only counted."""
    ex, stroke, _, pages = _curved_hovering(setup, monkeypatch, [((0.0, 0.0), skin_m)])
    ex.motion["pen"] = {**ex.motion["pen"], "mode": "press"}
    ex.pen, tracker, trim = tatbot_motion.pen_down(ex.motion, None), ex.tracker, [0.0]   # draw()'s: the ride is on
    tracker.at_hover("s0000-hover", "s0000", np.zeros(2))
    monkeypatch.setattr(ex, "trim_target", lambda: trim[0])
    if quick:
        monkeypatch.setattr(ex_mod.curved, "stopped_gaps", lambda surface, skin: (skin_m, None))
        monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append(False))

    def watch(steps):
        trim[0], ex.tracker, ex._fresh = steps * MOTION["pen"]["trim"]["step_m"], tracker, False
        pages.clear()
        set_up = ex._skin_watch({"ops": [stroke]}, stroke, 0, setup.ledger)
        assert pages == ([False] if set_up else [])
        return set_up, ([""] + [text for _, _, text in setup.node.events if "the skin about the tip" in text])[-1]
    return ex, watch


def test_a_skin_reading_past_its_stop_under_the_field_sets_the_page_up_at_once(setup, monkeypatch):
    """A mount moved 52 mm and turned 56 deg (2026-11-18), followed in its plane by the wrist's readings, read its skin
    14.25 mm under the field at the next hover, and the stroke rode that high. A reading past skin_stop_under_m sets
    the page up at once: no second hover is waited for (the owner, 2026-11-19: one path)."""
    _, watch = _watching(setup, monkeypatch, -0.014, quick=True)
    assert watch(0)[0] is True


@pytest.mark.parametrize("skin_m", [0.0, 0.00245, 0.00265, 0.00405, -0.00495, -0.00515,
                                    -0.00805])
def test_the_skin_watch_judges_a_skin_alike_at_every_trim(setup, monkeypatch, skin_m):
    """review, 2026-10-21: judged net of the keys, a skin 0.1-0.5 mm over set the page up at once with the trim at
    -2.0..-2.5 mm, and one press past -2.5 stopped any skin under 2.5 mm over from setting it up. Across the whole
    +-4 mm trim, press by press, the skin's part is judged as at trim 0: keys pressed its way never set the page up
    nor keep it from it, keys pressed against it only take theirs out, so deeper keys never weaken the deep side. Past
    either stop the page is set up at once, whatever the hover before read (the owner, 2026-11-19: one path)."""
    _, watch = _watching(setup, monkeypatch, skin_m, quick=True)
    step, limit = MOTION["pen"]["trim"]["step_m"], MOTION["pen"]["trim"]["limit_m"]
    most = int(limit / step + 1e-6)
    deep = {}
    for steps in range(most, -most - 1, -1):
        trim = steps * step
        deep[steps] = watch(steps)[0]
        assert deep[steps] == (skin_m > 0.0025 + max(trim, 0.0) or skin_m < -0.005 - max(-trim, 0.0))   # at once
    if skin_m >= 0:
        assert all(deep[s] == deep[0] for s in deep if s <= 0)          # alike at every deep trim
        assert all(deep[s] <= deep[s - 1] for s in deep if s > -most)   # never weaker as the keys press deeper
    else:
        assert all(deep[s] == deep[0] for s in deep if s >= 0)          # keys up never set up a sunk skin


def test_the_skin_under_a_curved_hover_is_read_with_the_strokes_corrected_too(setup, monkeypatch):
    """page.surface.track_correct on (no rigid watch): the hover's skin is still read against the field. On
    2026-10-18 a forearm read 4.4 mm under its field from its first hover, and its strokes went down 2-6 mm off before
    the off-plan pause five strokes later: a hover that reads it past skin_stop_under_m (5 mm since every stop was
    doubled) sets the page up again at once."""
    ex, stroke, _, pages = _curved_hovering(setup, monkeypatch, [((0.0, 0.0), -0.0055), ((0.0, 0.0), -0.0055)])
    rigid = ex.tracker

    class Correcting(StubTracker):
        def at_hover(self, name, op_id, plan_xy):
            rigid.at_hover(name, op_id, plan_xy)
            self.skin = rigid.skin
            return super().at_hover(name, op_id, plan_xy)
    ex.tracker = Correcting([0.0, 0.0])
    assert ex._hover_on()
    second = {**stroke, "id": "s0001", "points_m": [[0.0, 0.004], [0.0, 0.010]]}
    setup.io.script = [("ok", 1, {}, None), ("ok", 10, {}, UP), ("ok", 1, {}, None), ("ok", 10, {}, UP)]
    assert draw_strokes(ex, {"ops": [stroke, second]}, setup.ledger, touch=False) == "complete"
    said = [text for _, _, text in setup.node.events if "the skin about the tip" in text]
    assert len(said) == 3 and "5.50 mm under the field" in said[0] and "sets the page up afresh" in said[0]
    assert pages == [False] and all("0.00 mm" in t and "sets the page up" not in t for t in said[1:])   # read again
    assert not any(kind == "pause" for kind, _, _ in setup.node.events)


def _riding_hovers(setup, monkeypatch, readings, ops=None, mode="press"):
    """_curved_hovering with every stroke's planned pen recorded: (ex, program, pens: [(op id, height_m)], pages)."""
    ex, stroke, _, pages = _curved_hovering(setup, monkeypatch, readings)
    ex.motion["pen"] = {**ex.motion["pen"], "mode": mode, "hover": {"height_m": 0.008, "settle_s": 0.0}}
    planned, pens, first = tatbot_motion.plan_op, [], ex.tracker

    def restart(cls, ex_, since=0.0, centre=None):   # a page set up again: the next readings on the same hover list
        again = StubRigid(ex_, [])
        again.readings, again.hovers = first.readings, first.hovers
        return again
    monkeypatch.setattr(ex_mod.track.Tracker, "start", classmethod(restart))

    def plan_op(op, **kw):
        pens.append((op["id"], kw["pen"].height_m))
        return planned(op, **kw)
    monkeypatch.setattr(tatbot_motion, "plan_op", plan_op, raising=False)
    return ex, {"ops": ops or [stroke]}, pens, pages


def _rides(ledger):
    return {row["op"]: row.get("ride_m", 0.0) for row in ledger.rows() if row.get("event") == "sent"}


@pytest.mark.parametrize("skin_m, mode, ride_m", [(0.0015, "press", 0.0015), (-0.002, "press", 0.0),
                                                  (0.0015, "hover", 0.0)])
def test_a_curved_inking_stroke_rides_higher_by_the_skin_its_hover_read_over_the_field(setup, monkeypatch, skin_m,
                                                                                       mode, ride_m):
    """2026-10-20, the forearm tattoo: 17 of its 34 hovers read the skin 1.0-2.3 mm over the field, under the 2.5 mm
    net stop, and each stroke went in that much past its plan. The stroke now rides higher by the skin its hover read
    over the field; never lower (a skin under it), and a rehearsal's hover rides as planned."""
    ex, program, pens, pages = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), skin_m)], mode=mode)
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    assert pages == [] and pens == [("s0000", pytest.approx(ex.pen.height_m + ride_m, abs=1e-9))]
    assert _rides(setup.ledger) == {"s0000": pytest.approx(ride_m, abs=1e-9)}
    assert any(f"rides {ride_m * 1e3:.2f} mm higher" in t for _, _, t in setup.node.events) == bool(ride_m)


@pytest.mark.parametrize("tilt_m, pages_set", [(0.0025, []), (0.0045, [False])])
def test_a_curved_stroke_rides_the_skin_its_hover_read_along_its_path(setup, monkeypatch, tilt_m, pages_set):
    """The tiny heart (2026-10-21): its skin sank on one lobe and rose on the other under one field while the hover's
    ring about the tip read it level, and one half went deep where the other missed. Each hover's skin 8-40 mm about the
    tip (track.Tracker.wide) is now read along the stroke's own path: the stroke rides it, up freely, under its plan at
    most 1 mm, one line said; a skin past 4 mm off the field along it (2 mm until 2026-10-23) sets the page up again
    before the stroke (not at a fresh page's first hover, the rehover after that set-up), which then rides the skin
    read again."""
    from tatbot_session import curved

    line = [{"op": "stroke", "id": f"s000{k}", "closed": False, "points_m": [[0.0, 0.004 * k], [0.0, 0.004 * k + 0.012]]}
            for k in range(2)]
    ex, program, pens, pages = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), 0.0)] * 4, ops=line)
    surfaces, planned = [], tatbot_motion.plan_op

    def plan_op(op, **kw):
        surfaces.append((op["id"], kw.get("surface")))
        return planned(op, **kw)
    monkeypatch.setattr(tatbot_motion, "plan_op", plan_op, raising=False)
    at_hover, rng = StubRigid.at_hover, np.random.default_rng(9)

    def tilted(self, name, op_id, plan_xy):   # the first stroke's skin level, the second's tilting along it
        out = at_hover(self, name, op_id, plan_xy)
        start = np.asarray(next(o for o in line if o["id"] == op_id)["points_m"][0], float)
        uv = start + np.c_[rng.uniform(-0.004, 0.004, 3000), rng.uniform(-0.003, 0.015, 3000)]
        points, normals = self.ex.surface().lift(uv)
        skin = (0.0 if op_id == "s0000" else tilt_m) * np.clip((uv[:, 1] - start[1] - 0.006) / 0.006, -1.0, 1.0)
        self.wide = [*getattr(self, "wide", []), (self.ex.clock.now(), op_id, points + skin[:, None] * normals)]
        return out
    monkeypatch.setattr(StubRigid, "at_hover", tilted)
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    assert pages == pages_set
    said = [t for _, _, t in setup.node.events if "rides its skin" in t]
    assert len(said) == 2 and f"set up again for it: {'yes' if pages_set else 'no'}" in said[1]
    rode = [s for op_id, s in surfaces if op_id == "s0001"][-1]
    assert isinstance(rode, curved.Ridden)
    ends = rode.at(np.array(line[1]["points_m"])) + _rides(setup.ledger)["s0001"]
    assert ends[0] == pytest.approx(-0.001, abs=1e-6)            # where it sank: 1 mm under its plan at most
    assert ends[1] == pytest.approx(tilt_m, abs=0.0004)          # where it rose: followed
    assert not isinstance(next(s for op_id, s in surfaces if op_id == "s0000"), curved.Ridden)   # level: as planned


def _borrowing(setup, monkeypatch):
    """A curved riding executor on Ticking time, a 10 mm stroke whose own hover reads only its last 2 mm (the pen hides
    8 mm about its tip), and skin frames standing `off` over the field over the rest of it."""
    ex, program, _, _ = _riding_hovers(setup, monkeypatch, [])
    ex.clock = Ticking(1000.0)
    path = np.c_[np.zeros(11), np.linspace(0.0, 0.010, 11)]
    surface, rng = ex.surface(), np.random.default_rng(4)

    def frame(lo, hi, off):
        uv = np.c_[rng.uniform(-0.003, 0.003, 2000), rng.uniform(lo, hi, 2000)]
        points, normals = surface.lift(uv)
        return points + off * normals
    return ex, path, frame


def test_a_strokes_blind_start_borrows_the_skin_an_earlier_strokes_frame_read_on_its_page(setup, monkeypatch):
    """slow-10mm (2026-10-21): 7-10 mm strokes lie mostly inside the 8 mm the pen hides from its own hover. Their unread
    points take the skin the page's frames of earlier strokes read (hovers, second views, lifts), newest first, within
    profile_keep_s; their own hover's reading stands where it reads; a frame from before the page was set up again, or
    older than that, lends nothing, and those points ride their fallback, never under the plan."""
    ex, path, frame = _borrowing(setup, monkeypatch)
    own = (999.0, "s0001", frame(0.008, 0.013, -0.0004))
    ex.tracker.wide = [(990.0, "s0000", frame(-0.003, 0.013, -0.0008)), (995.0, "s0000", frame(-0.003, 0.013, -0.0006)),
                       own]
    part, ride = ex._profile("s0001", path, 0.0002)
    assert np.isfinite(part).all()
    assert part[0] == pytest.approx(-0.0006, abs=0.0002) and part[-1] == pytest.approx(-0.0004, abs=0.0002)  # newest
    ex.tracker.wide = [(930.0, "s0000", frame(-0.003, 0.013, -0.0008)), own]          # 70 s old: past 60 s
    part, ride = ex._profile("s0001", path, 0.0002)
    assert not np.isfinite(part[:4]).any() and np.all(ride[:4] >= 0.0002 - 1e-12)
    ex.tracker.wide = [(995.0, "s0000", frame(-0.003, 0.013, -0.0008)), own]
    ex._page_fresh()                                                                     # set up again: all gone
    assert ex._profile("s0001", path, 0.0002) is None
    ex.tracker.wide = [(995.0, "s0000", frame(-0.003, 0.013, -0.0008))]                 # no own reading: as before
    assert ex._profile("s0001", path, 0.0002) is None


@pytest.mark.parametrize("lent_m, used", [(-0.0006, True), (0.0008, False)])
def test_a_stroke_its_own_hover_reads_none_of_rides_a_lent_frame_only_where_it_agrees_with_its_own_skin(
        setup, monkeypatch, lent_m, used):
    """slow-10mm: the own hover reads none of a 10 mm stroke (its views reach only past the 8 mm the pen hides), only
    the skin beyond it. A lent frame builds its whole profile when its skin agrees with those views' within
    profile_agree_m (1 mm: a minute's ~0.8 mm drift and the views' 0.03-0.10 mm scatter); one 1.2 mm off it lends
    nothing, and the stroke rides its fallback as before."""
    ex, path, frame = _borrowing(setup, monkeypatch)
    ex.tracker.wide = [(995.0, "s0000", frame(-0.003, 0.018, lent_m)), (999.0, "s0001", frame(0.012, 0.018, -0.0004))]
    got = ex._profile("s0001", path, 0.0002)
    if not used:
        assert got is None
        return
    part, ride = got
    assert np.isfinite(part).all() and np.allclose(part, lent_m, atol=0.0002) and np.allclose(ride, lent_m, atol=0.0002)


def test_a_fresh_pages_first_hover_past_the_stop_sets_it_up_again_at_once(setup, monkeypatch):
    """The fake skin (2026-11-19): a mount raised after its stroke's hold read 4.93 and then 3.44 mm over the field at
    the first hovers on fresh holds, and the old first-hover floor ("read so on fresh holds") let the strokes go on, the
    rehearsal's pen ~1 mm over the skin. Every hover judges alike (the owner: one path): the first one on a fresh page
    past skin_stop_m sets it up again at once, and the rehover on the page set up again goes on when its skin reads
    on the field."""
    line = [{"op": "stroke", "id": f"s000{k}", "closed": False, "points_m": [[0.0, 0.004 * k], [0.0, 0.004 * k + 0.012]]}
            for k in range(2)]
    ex, program, pens, pages = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), 0.0034), ((0.0, 0.0), 0.0),
                                                                   ((0.0, 0.0), 0.0)], ops=line)
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    assert [h[0] for h in ex.tracker.hovers] == ["s0000-hover", "s0000-rehover", "s0001-hover"]
    assert pages == [False]
    said = [t for _, _, t in setup.node.events if "the skin about the tip" in t]
    assert "3.40 mm over the field" in said[0] and "sets the page up afresh" in said[0]
    assert not any("fresh holds" in t for t in said)


def test_a_first_hover_past_the_stop_sets_the_page_up_on_any_field(setup, monkeypatch):
    """Run 21 (2026-11-18): a page whose field fitted one hold's skin of five read its skin 5.01 mm over the field at
    its first hover, and a first-hover floor let the stroke go down. An inking pen's first hover past skin_stop_m sets
    the page up at once, whether every hold's skin is in its field or one is off the print."""
    ex, stroke, _, pages = _curved_hovering(setup, monkeypatch, [((0.0, 0.0), 0.005)])
    ex.motion["pen"] = {**ex.motion["pen"], "mode": "press"}
    ex.pen = tatbot_motion.pen_down(ex.motion, None)
    ex.tracker.at_hover("s0000-hover", "s0000", np.zeros(2))
    monkeypatch.setattr(ex_mod.curved, "stopped_gaps", lambda surface, skin: (0.005, None))
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append(False))
    monkeypatch.setattr(ex, "trim_target", lambda: 0.0)
    surface = ex.page_record.get("surface")
    for rms in ([0.0003], [0.0003, None]):
        report = {**((surface or {}).get("report") or {}), "patch_rms_m": rms}
        ex.page_record = {**ex.page_record, "gauge": [{"touch": 0}], "surface": {**(surface or {}), "report": report}}
        ex._fresh = True
        pages.clear()
        assert ex._skin_watch({"ops": [stroke]}, stroke, 0, setup.ledger) is True and pages == [False]


def test_a_hover_that_reads_no_skin_rides_by_the_hovers_about_its_path_or_the_stop(setup, monkeypatch):
    """review, 2026-10-21: a hover whose gauge reads no skin (15 on 2026-10-19's forearm runs) put its stroke down on the
    bare field. It rides by the most the page's hovers within RIDE_AROUND_M of its path read over the field, and with
    none skin_stop_m higher. A stroke whose path, past its own hover's ring (RIDE_AROUND_M from its start), passes
    within RIDE_NEAR_M of a hover that read more rides by that: a forearm's crown read 3 mm over its flanks."""
    line = [{"op": "stroke", "id": "s0000", "closed": False, "points_m": [[0.0, 0.0], [0.0, 0.012]]},
            {"op": "stroke", "id": "s0001", "closed": False, "points_m": [[0.0, 0.010], [0.0, 0.020]]},
            {"op": "stroke", "id": "s0002", "closed": False, "points_m": [[0.004, -0.030], [0.004, 0.005]]},
            {"op": "stroke", "id": "s0003", "closed": False, "points_m": [[0.030, 0.0], [0.030, 0.012]]}]
    ex, program, pens, pages = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), 0.0012), ((0.0, 0.0), None),
                                                                   ((0.0, 0.0), 0.0004), ((0.0, 0.0), None)], ops=line)
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    rides = _rides(setup.ledger)
    assert rides["s0000"] == pytest.approx(0.0012) and rides["s0001"] == pytest.approx(0.0012)   # within 20 mm
    assert rides["s0002"] == pytest.approx(0.0012)        # 30 mm on, its path passes 4 mm from s0000's hover
    assert rides["s0003"] == pytest.approx(0.0025)        # nothing read within 20 mm: skin_stop_m
    assert pages == [] and any("rides page.surface.rigid.skin_stop_m 2.5 mm higher" in t for _, _, t in setup.node.events)


def test_a_continuation_joined_pen_down_keeps_its_chains_ride_and_a_preplan_at_another_ride_is_planned_again(
        setup, monkeypatch):
    """A stroke and the continuation it joins pen-down ride at one height, the most read over both their paths, so the
    continuation joins where the tip stands (no descent unmeasured); the next stroke's pre-plan, made at that ride and
    here with no approach to ease the difference in over (_folded), is planned again at its own."""
    line = [{"op": "stroke", "id": "s0000", "closed": False, "points_m": [[0.0, 0.0], [0.0, 0.012]]},
            {"op": "stroke", "id": "s0001", "closed": False, "continues": True, "points_m": [[0.0, 0.012], [0.0, 0.024]]},
            {"op": "stroke", "id": "s0002", "closed": False, "points_m": [[0.0, 0.026], [0.0, 0.03]]}]
    ex, program, pens, pages = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), 0.001), ((0.0, 0.0), 0.0)], ops=line)
    ex._skins.append((time.monotonic(), np.array([0.0, 0.018]), 0.0016, "s9999"))   # an earlier hover by s0001's path
    ex.clock = SimpleNamespace(now=time.monotonic, utc=time.time, sleep=lambda s: None)
    setup.io.script = [("ok", 1, {}, None), ("ok", 10, {}, None), ("ok", 10, {}, None), ("ok", 1, {}, None),
                       ("ok", 10, {}, UP)]
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    assert [h[0] for h in ex.tracker.hovers] == ["s0000-hover", "s0002-hover"]       # the continuation joined
    rides = _rides(setup.ledger)
    assert rides["s0000"] == rides["s0001"] == pytest.approx(0.0016) and rides["s0002"] == 0.0
    heights = dict(pens)
    assert heights["s0002"] == pytest.approx(ex.pen.height_m)                        # planned again, unridden
    assert [op for op, _ in pens].count("s0002") == 2


def _approach_plan(op, descent_s=3.0, standoff_m=0.010):
    """A stroke plan from its hover: down the page's normal from the standoff over descent_s, then along its line."""
    t = np.linspace(0.0, descent_s + 1.0, 41)
    line = line_traj(op, n=41).tip
    down = t <= descent_s
    tip = np.column_stack([np.where(down, line[0, 0], line[:, 0]), np.where(down, line[0, 1], line[:, 1]),
                           np.where(down, standoff_m * (1.0 - t / descent_s), 0.0)])
    arc = np.where(down, 0.0, np.linspace(0.0, geometry.stroke_length(op["points_m"]), 41))
    return stroke_plan(t, tip, arc, np.where(down, 3, 5).astype(np.uint8))


@pytest.mark.parametrize("ride_mm, trim_mm, folds", [(0.0, 0.0, True), (1.6, 0.0, True), (-1.0, 0.0, True),
                                                     (1.6, -3.0, True), (3.0, 0.0, False), (-1.6, -3.0, False)])
def test_a_preplan_at_another_ride_is_sent_by_the_difference_when_it_eases_in_before_the_needles_near_the_skin(
        riding, monkeypatch, ride_mm, trim_mm, folds):
    """review, 2026-10-21: a stroke's ride is set at its own hover, its pre-plan at the ride before, and the ride
    planned the stroke again at dispatch on 67 of the forearm tattoo's 112 stroke pairs, 2-6 s each at the hover with
    the machine on. The pre-plan is sent by the difference along the depth axis as the trim is, eased in before the tip
    comes FOLD_CLEAR_M more than any lift over its first pen-down point, within the trim's limit; else planned again."""
    import dataclasses
    from concurrent.futures import Future

    ex = riding.ex
    ex.pen, ex.resource = tatbot_motion.pen_down(RIDE, PEN), {"id": "fitted", "dip": None, "tool": {}}
    ex.trims["fitted"], ex._ride = trim_mm * 1e-3, ("s0000", 0.0005 + ride_mm * 1e-3)
    pre, done = _approach_plan(LINE), Future()
    done.set_result((None, pre))
    ex._preplan = ("s0000", done, True, None, dataclasses.replace(ex.pen, height_m=ex.pen.height_m + 0.0005))
    monkeypatch.setattr(ex, "lift_at_end", lambda *a, **k: True)
    fresh = []
    monkeypatch.setattr(ex, "plan", lambda *a, **k: fresh.append(a) or line_traj(LINE))
    traj, sent = ex.dispatch_plan({"ops": [LINE]}, LINE, 0.0)
    assert (traj is pre and not fresh) == folds and ex._fold == pytest.approx(ride_mm * 1e-3 if folds else 0.0)
    if folds:   # the needles go down by the stroke's own ride: the first pen-down knot that much higher (+) or lower
        k = int(np.flatnonzero(pre.phase == 5)[0])
        assert sent.tip[k, 2] - pre.tip[k, 2] == pytest.approx((ride_mm + trim_mm) * 1e-3)
        assert sent.info["trim"].settled_s() <= float(pre.t[k])
    assert any("its pre-plan sent" in t for _, _, t in riding.node.events) == (ride_mm != 0 and abs(ride_mm + trim_mm) < 4)


def test_a_preplan_made_during_a_folded_stroke_is_planned_at_that_strokes_own_plan(riding, monkeypatch):
    """The next pre-plan starts at the running plan's end, which is at the ride that plan was made at: it is planned
    there and folded on, so a continuation joined pen-down keeps its chain's depth instead of easing back under it."""
    ex = riding.ex
    ex.pen, ex._ride, ex._fold = tatbot_motion.pen_down(RIDE, PEN), ("s0000", 0.0016), -0.0006
    pens = []
    monkeypatch.setattr(ex, "_preplanned", lambda program, op, seed, lift, snap, hover, pen: pens.append(pen))
    monkeypatch.setattr(ex, "lift_at_end", lambda *a, **k: True)
    ex.preplan({"ops": [LINE, dict(LINE2, continues=True)]}, 0, np.zeros(7), [])
    ex._preplan[1].result()
    assert pens[0].height_m == pytest.approx(ex.pen.height_m + 0.0022)


@pytest.mark.parametrize("skin_mm, keys_mm, used_mm", [
    (-0.15, -4.0, -2.65),   # read 0.15 mm under the field: the keys' -4.0 held 2.5 mm past it
    (-4.06, -4.0, -4.0),    # read 4.06 mm under: the keys' whole depth
    (-0.25, -2.7, -2.7),    # within the cap: as keyed
    (0.25, -4.0, -2.5),     # read over the field: the ride lifts the stroke by it, the trim no deeper than 2.5 mm
    (None, -4.0, -2.5),     # no skin read about it: as if at the field
    (-1.0, 0.7, 0.7)])      # keys pressed up: as keyed
def test_a_needle_strokes_trim_goes_past_skin_stop_m_only_as_far_as_the_skin_read_along_it_sank(setup, monkeypatch, skin_mm,
                                                                                                keys_mm, used_mm):
    """review, 2026-10-21: with the +-4 mm trim one trim per cartridge carried depth keyed for one sunk stretch of a
    forearm onto strokes it was never pressed for, up to the 3RL's needles 3.0 mm past the gauged skin. A needle
    cartridge's stroke takes the trim no deeper than skin_stop_m (2.5 mm, the operator's deepest rung) past its plan over
    the highest skin read along it, says when that holds the keys back, and the sent row keeps the cap."""
    ex, program, _, pages = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), None if skin_mm is None else skin_mm * 1e-3)],
                                          mode="ride")
    _needles(setup, monkeypatch)
    ex.trims["fitted"] = keys_mm * 1e-3
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete" and pages == []
    cap = -0.0025 + min(0.0, skin_mm or 0.0) * 1e-3
    assert _trims_sent(setup.ledger, setup.io.executed) == {"s0000": (pytest.approx(cap), pytest.approx(used_mm * 1e-3))}
    held = [text for kind, _, text in setup.node.events if kind == "pen_trim" and " held at " in text]
    assert held == ([f"fitted {keys_mm:+.2f} mm held at {used_mm:+.2f} mm on s0000: the needles go no deeper than "
                     "page.surface.rigid.trim_stop_m past its plan, " +
                     (f"the skin read along it {skin_mm:+.2f} mm over it at most" if skin_mm is not None
                      else "no skin read at its own hover")] if used_mm > keys_mm else [])
    assert ex.trims == {"fitted": pytest.approx(keys_mm * 1e-3)}   # the keys' own trim stays theirs


def test_the_trims_cap_is_trim_stop_m_where_the_stack_names_one_and_the_skin_watch_keeps_skin_stop_m(setup, monkeypatch):
    """stack.yaml's page.surface.rigid.trim_stop_m (3 mm) is the depth keys' cap alone: keys at -4.0 over skin read on
    the field hold at -3.0, where a stack that names none holds them at its skin_stop_m."""
    ex, program, _, _ = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), 0.0)], mode="ride")
    _needles(setup, monkeypatch)
    ex.stack["page"]["surface"]["rigid"] = {**ex.stack["page"]["surface"].get("rigid", {}), "trim_stop_m": 0.003}
    ex.trims["fitted"] = -0.004
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    assert _trims_sent(setup.ledger, setup.io.executed) == {"s0000": (pytest.approx(-0.003), pytest.approx(-0.003))}
    assert ex_mod.curved.config(ex.stack)["rigid"]["skin_stop_m"] == 0.0025


def test_a_needle_strokes_trim_is_held_by_the_highest_skin_read_along_its_path_and_a_needleless_pens_never(setup, monkeypatch):
    """The cap takes the readings the stroke's ride lifts it by: a stroke whose own hover read the skin 4 mm under the
    field, but whose path passes a hover that read it on the field, goes no deeper than skin_stop_m past its plan there.
    A pen with no needles (its tip out of its tube, riding) takes the keys as they are."""
    line = [{"op": "stroke", "id": "s0000", "closed": False, "points_m": [[0.0, 0.0], [0.0, 0.012]]},
            {"op": "stroke", "id": "s0001", "closed": False, "points_m": [[0.004, -0.030], [0.004, 0.005]]},
            {"op": "stroke", "id": "s0002", "closed": False, "points_m": [[0.030, 0.0], [0.030, 0.012]]}]
    ex, program, _, _ = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), 0.0), ((0.0, 0.0), -0.004),
                                                            ((0.0, 0.0), -0.004)], ops=line, mode="ride")
    _needles(setup, monkeypatch)
    ex.trims["fitted"] = -0.004
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    sent = _trims_sent(setup.ledger, setup.io.executed)
    assert sent["s0001"] == (pytest.approx(-0.0025), pytest.approx(-0.0025))   # 30 mm on, 4 mm from s0000's hover
    assert sent["s0002"] == (pytest.approx(-0.0065), pytest.approx(-0.004))    # its own hover only: 4 mm sunk
    monkeypatch.setattr(ex_mod.config, "tool_datasheet", lambda repo, tool_id, arm=None: PEN)
    ex.prepare_pen({})
    assert ex.pen.machine and ex._cap_for([0.0]) is None and ex._capped(ex._cap_for([0.0])) == pytest.approx(-0.004)


def test_a_needle_stroke_whose_own_hover_read_no_skin_takes_skin_stop_m_whatever_its_neighbours_read(setup, monkeypatch):
    """review, 2026-10-21: a stroke whose own hover read no skin took its cap from the hovers about its path, so keys
    pressed to -4.0 over a neighbour read 4 mm sunk reached it, 10 mm on, at their whole depth with nothing said. Its
    neighbours' readings still lift it (none here: read under), but its trim goes no deeper than skin_stop_m, and the
    hold names why."""
    line = [{"op": "stroke", "id": "s0000", "closed": False, "points_m": [[0.0, 0.0], [0.0, 0.012]]},
            {"op": "stroke", "id": "s0001", "closed": False, "points_m": [[0.0, 0.010], [0.0, 0.020]]}]
    ex, program, _, pages = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), -0.004), ((0.0, 0.0), None)], ops=line,
                                           mode="ride")
    _needles(setup, monkeypatch)
    ex.trims["fitted"] = -0.004
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete" and pages == []
    assert _rides(setup.ledger) == {"s0000": 0.0, "s0001": 0.0}
    assert _trims_sent(setup.ledger, setup.io.executed) == {"s0000": (pytest.approx(-0.0065), pytest.approx(-0.004)),
                                                            "s0001": (pytest.approx(-0.0025), pytest.approx(-0.0025))}
    held = [(op, text) for kind, op, text in setup.node.events if kind == "pen_trim" and " held at " in text]
    assert held == [("s0001", "fitted -4.00 mm held at -2.50 mm on s0001: the needles go no deeper than "
                              "page.surface.rigid.trim_stop_m past its plan, no skin read at its own hover")]
    assert ex.trims == {"fitted": pytest.approx(-0.004)}


def test_keys_pressed_past_a_strokes_cap_change_nothing_on_the_arm_and_say_where_it_holds(setup, monkeypatch):
    """A press deeper than the stroke in hand takes is the keys' (a ledger row, the next stroke may take it) but leaves
    the running goal as it is, and its event says where the stroke holds it; a press back within the cap moves it."""
    ex, program, _, _ = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), 0.0)], mode="ride")
    _needles(setup, monkeypatch)
    ex.trims["fitted"], ex.ledger = -0.0025, setup.ledger
    setup.io.at_tick = {2: lambda: ex.on_key("down"), 4: lambda: ex.on_key("up")}
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    said = [text for kind, _, text in setup.node.events if kind == "pen_trim"]
    assert said[0].startswith("fitted -2.60 mm of ±4.0, held at -2.50 mm by the skin read along the stroke: the path ")
    assert said[1].startswith("fitted -2.50 mm of ±4.0: the path ") and setup.io.replaced == []
    assert [(r["trim_m"]) for r in setup.ledger.rows() if r["event"] == "pen_trim"] == [-0.0026, -0.0025]
    ex.on_key("up")
    assert ex.trim_in_use() == pytest.approx(-0.0024)


def test_a_mid_draw_set_up_eases_a_trim_kept_past_skin_stop_m_back_to_it(setup, monkeypatch):
    """A set-up's fresh field has no skin read sunk: a trim kept deeper than skin_stop_m goes back to it, with a
    pen_trim row a resume starts from and an event; a trim within it stays."""
    ex, program, _, pages = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), 0.003), ((0.0, 0.0), -0.004)], mode="ride")
    _needles(setup, monkeypatch)
    ex.trims.update(fitted=-0.0038, other=-0.002)
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    assert pages == [False] and ex.trims == {"fitted": pytest.approx(-0.0025), "other": -0.002}
    assert [(r["cartridge"], r["trim_m"], r["eased_from_m"]) for r in setup.ledger.rows() if r["event"] == "pen_trim"] == [
        ("fitted", -0.0025, -0.0038)]
    assert ("pen_trim", "fitted -3.80 mm eased back to -2.50 mm: the page was set up again, and a deeper trim reaches "
            "only where the hovers read the skin sunk") in [(kind, text) for kind, _, text in setup.node.events]
    assert _trims_sent(setup.ledger, setup.io.executed) == {"s0000": (pytest.approx(-0.0065), pytest.approx(-0.0025))}


@pytest.mark.parametrize("mode", ["press", "hover"])
def test_a_print_the_wrist_reads_nowhere_ends_an_inking_curved_pages_hover_stops_for_the_print_only(setup, monkeypatch,
                                                                                                  mode):
    """A print the wrist read at no hold nor hover ended every later hover stop, and with them the skin watch: the
    strokes went down on the setup's field unread. An inking pen's hovers go on for the skin alone (no print reading,
    no set-up for it), each stroke riding by it; a rehearsal's end as before."""
    line = [{"op": "stroke", "id": f"s000{k}", "closed": False, "points_m": [[0.0, 0.03 * k], [0.0, 0.03 * k + 0.01]]}
            for k in range(2)]
    ex, program, pens, pages = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), 0.0008), ((0.0, 0.0), 0.0011)],
                                              ops=line, mode=mode)
    stub, rng = ex.tracker, np.random.default_rng(0)
    stub.field.samples = []

    def at_hover(name, op_id, plan_xy):   # the skin read about the tip, the print nowhere
        stub.hovers.append((name, op_id, np.asarray(plan_xy, float)))
        points, normals = ex.surface().lift(np.asarray(plan_xy, float) + rng.uniform(-0.012, 0.012, (80, 2)))
        stub.skin = points + stub.readings.pop(0)[1] * normals
    monkeypatch.setattr(stub, "at_hover", at_hover)
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    inks = mode == "press"
    assert [h[0] for h in ex.tracker.hovers] == (["s0000-hover", "s0001-hover"] if inks else ["s0000-hover"])
    assert _rides(setup.ledger) == ({"s0000": pytest.approx(0.0008), "s0001": pytest.approx(0.0011)} if inks
                                    else {"s0000": 0.0, "s0001": 0.0})
    assert pages == [] and any(("the hovers read the skin alone" if inks else "no more hover stops") in t
                               for _, _, t in setup.node.events)


def test_a_tracker_that_fails_after_a_lift_is_started_again_on_an_inking_curved_page(setup, monkeypatch):
    """A failure after a stroke's lift ended tracking for the goal, and every later hover stop with it; on an inking
    curved page the wrist camera is opened again (Tracker.start), and without it each stroke rides by the readings it
    has (_ride_over)."""
    line = [{"op": "stroke", "id": f"s000{k}", "closed": False, "points_m": [[0.0, 0.03 * k], [0.0, 0.03 * k + 0.01]]}
            for k in range(2)]
    ex, program, pens, pages = _riding_hovers(setup, monkeypatch, [((0.0, 0.0), 0.0), ((0.0, 0.0), 0.0009)], ops=line)

    def fail(stub):
        raise RuntimeError("the D405 stopped")
    ex.tracker.on_lift, first = fail, ex.tracker
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    assert ex.tracker is not first and [h[0] for h in first.hovers] == ["s0000-hover", "s0001-hover"]
    assert _rides(setup.ledger)["s0001"] == pytest.approx(0.0009)
    texts = [t for _, _, t in setup.node.events]
    assert any("the D405 stopped; not tracking" in t for t in texts) and any(t == "track: started again" for t in texts)


def test_a_rehearsal_resource_hovers_at_its_own_height_clear_of_the_needles(setup, monkeypatch):
    """ros_program.rehearsal: pen_mode hover at the resource's hover_height_m, the machine off; a hover lower than a
    needle cartridge's reach past its tube plus 1 mm is refused before anything moves."""
    ex = setup.ex
    ex.motion = {**MOTION, "pen": {**MOTION["pen"], "hover": {"height_m": 0.008, "settle_s": 0.0}}}
    monkeypatch.setattr(ex_mod.config, "tool_datasheet", lambda repo, tool_id, arm=None: SimpleNamespace(raw={"needle_reach_mm": 4.0}))
    resource = {"id": "fitted", "tool": {"id": "pen"}, "pen_mode": "hover", "hover_height_m": 0.006,
                "dip": None, "slot": None}
    ex.prepare_resource(resource)
    assert ex.pen.mode == "hover" and ex.pen.height_m == pytest.approx(0.006) and not ex.pen.machine
    with pytest.raises(RuntimeError, match="needles"):
        ex.prepare_resource({**resource, "hover_height_m": 0.0045})


def test_prepare_pen_hover_without_machine_skips_tool_datasheet(setup):
    """Hover mode with no machine switch never runs the machine and must not require a tool datasheet on disk."""
    ex = setup.ex
    ex.motion = {**MOTION, "pen": {**MOTION["pen"], "mode": "hover", "hover": {"height_m": 0.006, "settle_s": 0.0}}}
    assert ex.machine is None
    ex.prepare_pen({})
    assert ex.pen.mode == "hover" and ex.pen.height_m == pytest.approx(0.006) and ex.pen.machine is False


def test_prepare_pen_hover_with_machine_enables_only_powered_needle_cartridges(setup, monkeypatch):
    """Hover mode with a machine switch loads the tool datasheet, enables the machine and verifies the switch for
    powered needle cartridges, and leaves the machine off for needleless or non-powered tools."""
    ex = setup.ex
    ex.motion = {**MOTION, "pen": {**MOTION["pen"], "mode": "hover", "hover": {"height_m": 0.006, "settle_s": 0.0}}}
    waits, answers = [], [True]
    switch = Switch()
    orig_wait = switch.wait

    def fake_wait(on, timeout_s):
        waits.append((on, timeout_s))
        return orig_wait(on, timeout_s) if answers[0] else False

    switch.wait = fake_wait
    ex.machine = switch

    monkeypatch.setattr(ex_mod.config, "tool_datasheet", lambda repo, tool_id, arm=None: NEEDLES)
    ex.prepare_pen({})
    assert ex.pen.mode == "hover" and ex.pen.height_m == pytest.approx(0.006) and ex.pen.machine is True
    assert waits == [(False, pytest.approx(ex._confirm_s()))]

    waits.clear()
    answers[0] = False
    with pytest.raises(RuntimeError, match="switch does not answer"):
        ex.prepare_pen({})
    assert waits == [(False, pytest.approx(ex._confirm_s()))]
    answers[0] = True

    waits.clear()
    ex.resource = {"id": "probe", "needleless": True, "tool": {"id": "pen"}}
    ex.prepare_pen({})
    assert ex.pen.machine is False and waits == []
    ex.resource = None

    needleless_spec = SimpleNamespace(tool_id="probe", stroke_m=0.004, raw={"needleless": True})
    monkeypatch.setattr(ex_mod.config, "tool_datasheet", lambda repo, tool_id, arm=None: needleless_spec)
    ex.prepare_pen({})
    assert ex.pen.machine is False and waits == []

    passive_spec = SimpleNamespace(tool_id="marker", stroke_m=None, raw={})
    monkeypatch.setattr(ex_mod.config, "tool_datasheet", lambda repo, tool_id, arm=None: passive_spec)
    ex.prepare_pen({})
    assert ex.pen.machine is False and waits == []


TILE_WORLD = geometry.rpy_matrix([0, 0, 0.67], [np.radians(218.0), 0, 0])   # the overhead's frame from _tile_seen's page


def _tile_seen(dx=0.0, turn_deg=0.0, ids=(7, 8, 22), lift=0.0, tilt=(0.0, 0.0)):
    """geometry.page_marks of a 3 x 4 grid of 12 mm markers (16.5 mm pitch) seen 38 deg off the camera's axis at
    0.67 m, slid dx along the print, turned about its centre and lifted along its normal (lift + tilt . xy at each
    corner); the grid's printed corners."""
    printed = {i: np.array([[x, y], [x + 0.012, y], [x + 0.012, y - 0.012], [x, y - 0.012]])
               for i, (x, y) in zip((8, 22, 12, 7, 15, 23), [(-0.0225 + 0.0165 * c, 0.03075 - 0.0165 * r)
                                                             for r in range(2) for c in range(3)], strict=True)}
    c, s = np.cos(np.radians(turn_deg)), np.sin(np.radians(turn_deg))
    seen = {}
    for i in ids:
        xy = printed[i] @ np.array([[c, -s], [s, c]]).T + [dx, 0.0]
        local = np.c_[xy, lift + xy @ np.asarray(tilt, float), np.ones(4)]
        world = (TILE_WORLD @ local.T).T[:, :3]
        seen[i] = np.c_[world[:, :2] / world[:, 2:], np.linalg.norm(world, axis=1)]
    return seen, printed


class Ticking:
    """The executor's clock in a test: sleep advances it and hands the overhead's next reading in (`then`)."""

    def __init__(self, t, then=None):
        self.t, self.then = float(t), then

    def now(self):
        return self.t

    utc = now

    def sleep(self, seconds):
        self.t += seconds
        if self.then is not None:
            self.then(self.t)


def _read(node, t0, t1, **move):
    """The overhead reading the print's markers once a second over [t0, t1), moved as _tile_seen moves them."""
    node.marks += [(float(t), _tile_seen(**move)[0]) for t in range(t0, t1)]


def test_refresh_page_judges_the_sheet_by_its_markers_never_the_overhead_pose(setup, monkeypatch):
    """2026-10-19: a still forearm's overhead pose, its tilt from one plane over the visible part of a curved skin,
    read 5.4 mm, 13.8 deg with the arm over the print and stopped a hover draw; its markers had not moved 0.2 mm. A
    sheet slid or turned past page.replan_* (a curved page's watch total, 20 mm) or risen past WATCH_RISE_M (4 mm) is
    set up again at once; a smaller one only once it has lasted (geometry.sheet_watch)."""
    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = dict(STACK, page=dict(STACK["page"], source="constellation"))
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.clock = still, 0.0, Ticking(100.0)
    pages = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append(why))
    node.camera = geometry.rpy_matrix([0, 0, 0.0054], [np.radians(13.7), 0, 0])   # the plane's tilt, not a move

    def at_once(**move):
        node.marks = [(float(t), _tile_seen(**move)[0]) for t in range(95, 100)]
        ex.refresh_page({"ops": [LINE]}, None)
    at_once()
    at_once(ids=(8, 15))                                     # one marker in common: no reading, as a lost page
    at_once(lift=0.002, dx=0.002)                            # 2 mm up, 2 mm along: neither
    assert pages == []
    at_once(dx=0.055)                                        # the sheet slid 55 mm
    assert "54.8 mm, -0.5 deg from its setup" in pages[0]       # its markers read on the oblique view
    at_once(turn_deg=11.0)                                   # or turned 11 deg on the skin
    assert ", +11.0 deg from its setup" in pages[1]
    at_once(lift=0.035)                                      # 35 mm, under page.replan_*: risen past WATCH_RISE_M
    assert "+35.0 mm along its normal, past 4 mm" in pages[2] and len(pages) == 3
    monkeypatch.setattr(ex, "_curved", lambda: True)          # a curved page: past its watch's total, 20 mm
    at_once(dx=0.0205)
    assert "20.4 mm, -0.2 deg from its setup" in pages[3] and len(pages) == 4 and ex.clock.t == 100.0


def test_a_page_the_wrist_led_is_watched_by_the_overheads_readings_since_not_the_ones_before(setup, monkeypatch):
    """The rig, 2026-11-12: a holder pushed 19 mm under the pen, the page following the wrist's readings to 0.5 mm
    within 15 s. The overhead's readings from before the push then stood a stroke's stop off the followed page, "held
    122 s", and the page was re-tracked for 26 s more. After a wrist-led follow the watch judges the overhead's
    readings since: these read the sheet a millimetre from the page, and nothing is set up."""
    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = dict(STACK, page=dict(STACK["page"], source="constellation"))
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.clock = still, 0.0, Ticking(100.0)
    pages = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append(why))
    _read(node, 40, 94)                       # the sheet still
    _read(node, 95, 100, dx=0.019)            # then where the push left it
    ex.slid = geometry.translation([0.018, 0.0, 0.0])   # the page followed the wrist's readings there
    monkeypatch.setattr(ex, "_rebase", lambda ledger, why, op_id="": pytest.fail("a fired watch is never rebased"))
    ex._wrist_led = 94.5
    ex.refresh_page({"ops": [LINE]}, setup.ledger)
    assert pages == []
    # judged by all of them, the old ones' place fires the watch: the page is set up again
    ex._wrist_led = -np.inf
    ex.refresh_page({"ops": [LINE]}, setup.ledger)
    assert len(pages) == 1 and "mm off the page, held" in pages[0]


def test_a_move_the_markers_read_is_waited_for_lifted_and_set_up_again_only_if_it_lasts(setup, monkeypatch):
    """2026-10-20: breathing in must not set the page up again for the arm to move back. An 8 mm step read
    for 6 s waits at the stroke's top, the pen lifted and the machine off: one that stays is set up again once held
    10 s; one the person moves back is not, and the stroke goes on. Nothing waits for an operator."""
    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = dict(STACK, page=dict(STACK["page"], source="constellation"))
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at = still, 0.0
    pages = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append(why))
    for back, ended in ((None, 109.0), (103, 108.0)):           # the person moves back at 103 s, or does not
        node.marks = []
        _read(node, 40, 94)
        _read(node, 94, 100, dx=0.008)
        ex.clock = Ticking(99.0, lambda t, back=back: _read(node, int(t), int(t) + 1, dx=0.0 if back and t >= back else 0.008))
        ex.refresh_page({"ops": [LINE]}, setup.ledger)
        waited = [text for _, _, text in node.events if "waiting up to 15 s" in text]
        assert waited and "8.0 mm off the page" in waited[-1] and setup.lifts and ex.waiting is None
        assert ex.clock.t == ended and len(pages) == 1
    assert "8.0 mm off the page, held 10 s" in pages[0]


def test_a_move_waited_for_with_the_print_hidden_clears_the_overheads_view_and_comes_back(setup, monkeypatch):
    """2026-10-20: the right forearm's strokes had no overhead reading in the 15 s before them, the lifted pen over the
    print hiding it, so a move read before it waited out its 15 s unread and set the page up again. With no reading in
    CLEAR_S the arm clears the overhead's view and waits for the markers there: a person who moved back keeps the page
    (the arm goes back to ready to draw on), one who stayed has it set up again."""
    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = dict(STACK, page=dict(STACK["page"], source="constellation"))
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at = still, 0.0
    pages, views = [], []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append(why))
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None: views.append("clear"))
    monkeypatch.setattr(ex, "go_ready", lambda ledger=None: views.append("ready"))
    for stays in (False, True):
        node.marks, views[:] = [], []
        _read(node, 40, 94)
        _read(node, 94, 100, dx=0.008)                      # an 8 mm step read 6 s, then the pen hides the print
        ex.clock = Ticking(99.0, lambda t, stays=stays: views and _read(node, int(t), int(t) + 1, dx=0.008 * stays))
        ex.refresh_page({"ops": [LINE]}, setup.ledger)
        assert views == (["clear"] if stays else ["clear", "ready"]) and ex.clock.t == (109.0 if stays else 106.0)
    assert len(pages) == 1 and "8.0 mm off the page, held 10 s" in pages[0]


def test_setup_keeps_where_the_overhead_read_the_markers_and_a_resume_is_judged_by_them(setup):
    import copy

    ex, node = setup.ex, setup.node
    still, ex._printed = _tile_seen()
    node.marks = [(0.5, _tile_seen(dx=0.002)[0])] + [(time.monotonic() + 10.0, still)] * 3
    ex.overhead_at = 1.0
    ex._mark_reference(ex.overhead_at)                        # the readings since setup began, not the one before
    assert sorted(ex.page_record["overhead_marks"]) == ["22", "7", "8"]
    assert np.allclose(ex.marks[22], still[22])
    node.page_pose_live = True
    ex.stack = copy.deepcopy(STACK)
    ex.stack["page"].update(source="constellation")
    page = {"camera_at_setup": np.eye(4).tolist(), "correction": np.eye(4).tolist(), "overhead": np.eye(4).tolist(),
            "overhead_marks": copy.deepcopy(ex.page_record["overhead_marks"])}
    node.camera = geometry.rpy_matrix([0, 0, 0.004], [np.radians(14.0), 0, 0])   # the pose tilts; the markers stay
    ex.marks = None
    assert ex.restore_page(page) and ex.marks is not None
    node.marks.append((time.monotonic() + 20.0, _tile_seen(dx=0.007)[0]))
    node.marks.append((time.monotonic() + 21.0, _tile_seen(dx=0.007)[0]))
    node.marks.append((time.monotonic() + 22.0, _tile_seen(dx=0.007)[0]))
    assert not ex.restore_page(page)                          # 7 mm: past RETAIN_M (6 mm), set up again
    assert "7.0 mm" in node.events[-1][2]
    node.marks += [(time.monotonic() + 30.0 + k, _tile_seen(lift=-0.0035)[0]) for k in range(3)]
    assert not ex.restore_page(page)                          # sunk 3.5 mm, past RETAIN_RISE_M: its old field is not kept
    assert "-3.5 mm along the page's normal" in node.events[-1][2]
    ex.stack["page"]["track"] = {"mode": "correct", "hover_stop": True, "retrack_m": 0.050}
    ex.marks, ex.slid = None, np.eye(4)
    assert ex.restore_page(page)                              # with hover stops to confirm it: carried, field and all
    assert any("carried by its markers' move" in text for _, _, text in node.events[-3:]) and ex._retracked == "resume"
    node.marks += [(time.monotonic() + 40.0 + k, _tile_seen(dx=0.070)[0]) for k in range(5)]
    assert not ex.restore_page(page)                          # 70 mm: past retrack_m, set up afresh


def test_a_hover_judges_whether_the_sheet_left_by_its_markers_never_the_overhead_pose(setup):
    """2026-10-19, hovering over a forearm print: every overhead pose after setup (53 of 53) tilted past the wrist fit's
    reach while the print's markers stayed, so a hover whose wrist read no print set the page up again. Still markers
    keep the page whatever the fresh pose's tilt; a 12 mm slide that has lasted, or no reading since the pen left the
    page, may have left; one read for 4 s is waited out (_waited), and the person moving back keeps the page."""
    import copy

    ex, node = setup.ex, setup.node
    ex.clock = Ticking(15.0)   # the marker watch's whole pending interval, without a wall-clock wait
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"], ex.stack["page"]["track"] = "real", {"mode": "correct"}
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.inked_at = still, 1.0
    node.camera = geometry.rpy_matrix([0, 0, 0.0054], [np.radians(13.7), 0, 0])   # fresh, and tilted by the plane
    node.marks = [(2.0, still)] * 5
    assert not ex._sheet_may_have_left()
    node.marks = []
    _read(node, 2, 14, dx=0.012)
    assert ex._sheet_may_have_left()
    node.marks = []
    _read(node, 2, 10)
    _read(node, 10, 16, dx=0.012)
    ex.clock = Ticking(15.0, lambda t: _read(node, int(t), int(t) + 1))   # back at once
    assert not ex._sheet_may_have_left() and ex.clock.t == 21.0
    ex.inked_at = 30.0
    assert ex._sheet_may_have_left()                                     # nothing read since the pen left the page


def test_the_overheads_watch_follows_the_markers_drift_never_its_pose_and_the_field_carries_the_rest(setup, monkeypatch):
    """Before each stroke the page follows the sheet's drift by its markers' 20 s median, in the page's own plane, once
    it moves the drawing past 1 mm; below that the filter carries it (the overhead's marker moves, track.Tracker._feed).
    A still forearm's pose tilted 13.7 deg by its plane moves nothing, with hover stops or without; a pen at the page,
    nothing."""
    import copy

    def unfollowed():   # the markers' move the page has not followed, in the page's plane (the page in use is I)
        return (ex.sheet_slide() @ np.linalg.inv(ex.slid))[np.ix_([0, 1, 3], [0, 1, 3])]

    ex, node = setup.ex, setup.node
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"], ex.stack["page"]["track"] = "real", {"mode": "correct", "hover_stop": True}
    ex.stack["page"]["surface"] = {"follow_m": 0.0015, "follow_rad": 0.015}
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at = still, 0.0
    node.measured = [(1.0, geometry.rpy_matrix([0, 0, 0.0054], [np.radians(13.7), 0, 0]))] * 5
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    monkeypatch.setattr(ex, "_follow_overhead", lambda *a, **k: pytest.fail("the overhead's pose read"))
    monkeypatch.setattr(ex, "_hover_on", lambda: True)
    program = {"ops": [LINE]}
    node.marks = [(1.0, still)] * 5
    ex._watch_sheet(program, LINE, 0.0, setup.ledger)
    assert np.allclose(ex.used(), np.eye(4)) and np.allclose(unfollowed(), np.eye(3), atol=1e-9)
    node.marks += [(30.0, _tile_seen(dx=0.0008)[0])] * 5                 # 0.8 mm: the field's, not the page's
    ex._watch_sheet(program, LINE, 0.0, setup.ledger)
    assert np.allclose(ex.used(), np.eye(4)) and np.allclose(unfollowed()[:2, 2], [0.0008, 0.0], atol=1e-4)
    node.marks += [(60.0, _tile_seen(dx=0.004)[0])] * 5
    ex._watch_sheet(program, {**LINE, "continues": True}, 0.0, setup.ledger)   # a pen at the page: nothing
    ex._watch_sheet(program, LINE, 0.004, setup.ledger)
    assert np.allclose(ex.used(), np.eye(4))
    ex._watch_sheet(program, LINE, 0.0, setup.ledger)
    assert np.allclose(ex.used(), geometry.translation([0.004, 0.0]), atol=1e-3)   # in the page's plane, no tilt
    assert np.allclose(unfollowed(), np.eye(3), atol=1e-6) and setup.ledger.rows()[-1]["event"] == "page"
    assert np.allclose(ex._followed()[:2, 2], [0.004, 0.0], atol=1e-3) and ex._sheet_watch(program) == (None, "")


def test_a_curved_follow_that_a_turned_print_would_put_under_the_skin_sets_up_when_inking(setup, monkeypatch):
    """2026-10-20 review: the overhead reads a forearm slid across itself and one turned about its own axis (the print
    going round a skin whose shape stays) alike, and a follow carries the skin's shape with the page; were it a turn,
    the strokes on one flank would go under the skin. A 4.5 mm follow across a 40 mm radius would put a turned print's
    skin 1.1 mm over strokes 12 mm out, inside page.track.watch roll_m (3 mm since 2026-11-18, when 1 mm set a
    forearm up afresh on a reading inside the overhead's own sigma): it follows, and each stroke's hover reads the
    skin it rides. Past a roll_m of 1 mm an inking pen has the page set up again instead (the holds measure which);
    a rehearsal follows and says so; along the arm the two agree and it follows."""
    import copy

    from tatbot_motion.surface import fit_height

    ex, node = setup.ex, setup.node
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"], ex.stack["page"]["track"] = "real", {"mode": "correct"}
    still, ex._printed = _tile_seen()
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    monkeypatch.setattr(ex, "_curved", lambda: True)
    pages = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append(why))
    program = {"ops": [{**LINE, "points_m": [[-0.012, 0.0], [0.012, 0.0]]}]}   # flank to flank across x
    grid = np.stack(np.meshgrid(np.linspace(-0.03, 0.03, 31), np.linspace(-0.04, 0.04, 41)), -1).reshape(-1, 2)
    across = fit_height(np.c_[grid, -12.5 * grid[:, 0] ** 2])   # h = -x^2 / 2R, R = 40 mm
    along = fit_height(np.c_[grid, -12.5 * grid[:, 1] ** 2])    # its axis along x
    for field, mode, roll_m in ((across, "press", None), (across, "press", 0.001), (across, "hover", 0.001),
                                (along, "press", 0.001)):
        ex.stack["page"]["track"]["watch"] = {} if roll_m is None else {"roll_m": roll_m}
        ex.camera = ex.overhead = np.eye(4)
        ex.correction, ex.slid, ex.surface_field, ex._surface_chart = np.eye(4), np.eye(4), field, None
        ex.marks, ex.overhead_at, ex.motion = still, 0.0, dict(MOTION, pen=dict(MOTION["pen"], mode=mode))
        node.marks, before = [(1.0, _tile_seen(dx=0.0045)[0])] * 5, len(node.events)
        ex._watch_sheet(program, LINE, 0.0, setup.ledger)
        followed = [text for _, _, text in node.events[before:] if "the page follows it" in text]
        if field is across and mode == "press" and roll_m:
            assert not followed and np.allclose(ex.used(), np.eye(4))
            assert "a print turned round the arm reads alike and would stand the skin 1.1 mm over" in pages[-1]
        else:
            assert len(followed) == 1 and np.allclose(ex.used()[:2, 3], [0.0045, 0.0], atol=2e-4)
            assert ("(inking, the overhead sees the sheet +4.5" in followed[0]) == (mode == "hover")
    assert len(pages) == 1


def test_a_resume_keeps_the_slide_its_page_followed_by_the_markers(setup, monkeypatch):
    """A page that followed its markers' 2.5 mm slide is restored where it went, and its reference stays setup's
    markers: restored with no slide followed, the next watch moved it 2.5 mm again (to 5 mm, the sheet at 2.5), and a
    set-up kept it there too."""
    import copy

    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"], ex.stack["page"]["track"] = "real", {"mode": "correct"}
    ex.stack["page"].update(source="constellation", surface={"follow_m": 0.0015})
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at = still, 0.0
    ex.page_record = {"camera_at_setup": np.eye(4).tolist(), "correction": np.eye(4).tolist(), "overhead": np.eye(4).tolist(),
                      "overhead_marks": {str(i): c.tolist() for i, c in still.items()}}
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    node.marks = [(time.monotonic() + 2.0, _tile_seen(dx=0.0025)[0])] * 5
    assert ex._follow_overhead({}, LINE, setup.ledger) == "followed"
    page, followed = copy.deepcopy(ex.page_record), ex.used()
    assert ex.restore_page(page) and np.allclose(ex.used(), followed)
    assert np.allclose(ex.page_overhead(), page["overhead"]) and ex._follow_overhead({}, LINE, setup.ledger) is None
    assert np.allclose(ex._kept_page()[:3, 3], followed[:3, 3], atol=2e-4)


def test_page_callbacks_exclude_another_page_writer_but_admit_other_subscriptions(monkeypatch):
    rclpy = pytest.importorskip("rclpy")
    from tatbot_session import node as session

    stack = dict(STACK, hardware="fake", arms=[], estop={"source": "mock"}, touch={"enabled": False})
    monkeypatch.setattr(session.config, "load_stack", lambda _: stack)
    rclpy.init()
    try:
        node = session.SessionNode()
        try:
            page = next(sub for sub in node.subscriptions if sub.topic_name == session.names.PAGE_TOPIC)
            joints = next(sub for sub in node.subscriptions if sub.topic_name == session.names.JOINT_STATES_TOPIC)
            group = page.callback_group
            assert group.beginning_execution(page)
            try:
                assert not group.can_execute(page)
                assert joints.callback_group.can_execute(joints)
            finally:
                group.ending_execution(page)
            assert group.can_execute(page)
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()


def test_pose_watch_requires_a_comparable_displacement(setup):
    setup.ex.camera = setup.ex.overhead = np.eye(4)
    setup.node.camera[0, 3] = np.nan
    assert setup.ex._moved_by_pose()


def test_on_a_page_the_wrist_placed_blind_an_unread_hover_goes_on_and_three_in_a_row_set_it_up_again(setup, monkeypatch):
    """A page the wrist placed whose print the overhead reads nowhere (marks {}): each hover that read no print cleared
    the view, waited MARKS_S for readings that could not come and set the page up again (~4 min a stroke on the
    inked forearm). UNREAD_SETUP - 1 in a row go on, the page in use kept; the UNREAD_SETUP'th sets it up again."""
    ex, node = setup.ex, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.tracker.verdicts = [None] * 6
    ex.MARKS_S = 0
    pages = []
    monkeypatch.setattr(ex, "setup_page", lambda program, touch, ledger=None: (
        setattr(ex, "camera", np.eye(4)), setattr(ex, "correction", np.eye(4)), setattr(ex, "marks", {})))
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None: node.events.append(("clear", "", "")))
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append((op_id, why)))
    ops = [{**LINE, "id": f"s000{k}", "points_m": [[0.0, 0.004 * k], [0.02, 0.004 * k]]} for k in range(3)]
    assert draw_strokes(ex, {"ops": ops}, setup.ledger, touch=False) == "complete"
    assert [h[0] for h in ex.tracker.hovers] == ["s0000-hover", "s0000-hover2", "s0001-hover", "s0001-hover2",
                                                 "s0002-hover", "s0002-hover2", "s0002-rehover"]
    assert len(pages) == 1 and "no print under the hover" in pages[0][1] and ("clear", "", "") in node.events
    texts = [t for _, _, t in node.events]
    assert sum("in a row), and the overhead reads none: the stroke goes on" in t for t in texts) == 2


def _heading(page, yaw):
    """A tool-down rotation (4 x 4) whose x axis turns `yaw` from page's x in its plane."""
    out, x, z = np.eye(4), page[:3, :3] @ [np.cos(yaw), np.sin(yaw), 0.0], -page[:3, 2]
    out[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    assert ex_mod.ready.heading_yaw(page, out) == pytest.approx(yaw)
    return out


def test_the_overheads_readings_off_the_page_neither_enter_its_reference_nor_move_it(setup, monkeypatch):
    """2026-10-20, a silicone run: the overhead read a second copy of the print 0.5-0.64 m off the sheet seven times;
    one read markers the sheet's readings had not, which went into the watch's reference as the copy's (every later
    reading then put the sheet 154 mm off), and three of the newest five read a 128 mm rise. A reading with a marker
    past the print's reach of the page in use's centre (its farthest printed corner and MARKS_REACH_M, 0.2 m) is no
    reading of the sheet: the reference is the sheet's and nothing fires; read as before, both would. A 55 mm and a
    150 mm slide still read (review: past 50 mm, a limb's 59-69 mm slide went unread). Before a page is known every
    reading counts."""
    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = dict(STACK, page=dict(STACK["page"], source="constellation"))
    ex.camera = ex.overhead = np.eye(4)
    every = (7, 8, 22, 12, 15, 23)
    (still, ex._printed), sheet = _tile_seen(), _tile_seen(ids=every)[0]
    other, risen = _tile_seen(dx=0.5, ids=(12, 15, 23))[0], _tile_seen(dx=0.45, lift=0.25)[0]
    pages = []
    for read_all in (False, True):
        if read_all:                                                              # as before the filter
            monkeypatch.setattr(ex, "_marks", lambda since, page=None: node.measured_marks(since))
        monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append(why))
        node.marks = [(1.0, still), (2.0, other), (3.0, still)]
        ex._mark_reference(0.0)
        assert sorted(ex.marks) == sorted((7, 8, 22, 12, 15, 23) if read_all else (7, 8, 22))
        node.marks += [(float(t), sheet) for t in range(40, 95)] + [(95.0, risen), (96.0, sheet), (97.0, risen),
                                                                     (98.0, sheet), (99.0, risen)]
        ex.overhead_at = ex.marked_at = 4.0
        ex.clock = Ticking(100.0)
        ex.refresh_page({"ops": [LINE]}, setup.ledger)
        assert len(pages) == read_all
        node.marks = node.marks[:-5]
        ex.refresh_page({"ops": [LINE]}, setup.ledger)
        assert len(pages) == 2 * read_all and (not read_all or "mm, " in pages[-1])
    assert "along its normal, past 4 mm" in pages[0]                      # WATCH_RISE_M
    monkeypatch.undo()
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append(why))
    ex._mark_reference(0.0)
    for dx, n, said in ((0.055, 3, "54.8 mm"), (0.15, 4, "149.5 mm")):   # a limb's slide reads, past 50 mm too
        ex.marked_at, node.marks = 4.0, [(float(t), _tile_seen(dx=dx)[0]) for t in range(95, 100)]
        ex.refresh_page({"ops": [LINE]}, setup.ledger)
        assert len(pages) == n and said in pages[-1]
    ex.camera = None
    assert len(ex._marks(0.0)) == 5


def test_a_reference_up_to_the_holds_reads_a_move_after_them_that_one_at_the_end_hides(setup):
    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = dict(STACK, page=dict(STACK["page"], source="constellation"))
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    node.marks = [(float(t), still) for t in range(10, 20)] + [(float(t), _tile_seen(dx=0.03)[0]) for t in range(25, 40)]
    ex.clock = Ticking(40.0)
    ex._mark_reference(5.0)                                        # at the end: the moved sheet
    assert ex._sheet_watch({"ops": [LINE]}) == (None, "") and ex.marked_at == 40.0
    ex._mark_reference(5.0, until=20.0)
    assert np.allclose(ex.marks[22], still[22]) and ex.marked_at == 20.0
    verdict, why = ex._sheet_watch({"ops": [LINE]})
    assert verdict == "fire" and why.startswith("29.") and "mm off the page, held 1" in why
    ex._mark_reference(30.0, until=20.0)                           # no reading by then: as at the end
    assert ex.marked_at == 40.0 and abs(ex_mod._median_move(ex._mark_moves(since=30.0))[0]) < 1e-6


def test_the_marker_reference_takes_the_markers_the_arm_hid_from_the_setups_still_readings(setup):
    """A forearm (2026-10-24): the newest 20 s of its setup's readings, the arm over the print at its holds, saw
    markers 3 and 6 alone, the earlier ones 3, 6 and 16; after a 45 mm move the overhead read 6 and 16, or 9 and 16,
    and one reading in ten shared two markers with the reference. An earlier reading that reads the sheet where the
    newest do puts its other markers in it (and one it then shares two with, in turn); one 2 mm off does not."""
    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = dict(STACK, page=dict(STACK["page"], source="constellation"))
    ex.camera = ex.overhead = np.eye(4)
    _, ex._printed = _tile_seen()
    node.marks = [(1.0, _tile_seen(ids=(7, 8, 22))[0]), (2.0, _tile_seen(ids=(8, 22, 12))[0]),
                  (3.0, _tile_seen(dx=0.002, ids=(8, 22, 15))[0])] + [(float(t), _tile_seen(ids=(7, 8))[0])
                                                                     for t in range(30, 40)]
    ex._mark_reference(0.0)
    assert sorted(ex.marks) == [7, 8, 12, 22] and sorted(ex.page_record["overhead_marks"]) == ["12", "22", "7", "8"]
    assert np.allclose(ex.marks[22], _tile_seen()[0][22]) and np.allclose(ex.marks[12], _tile_seen(ids=(12,))[0][12])
    node.marks += [(float(t), _tile_seen(dx=0.045, ids=(8, 22))[0]) for t in range(50, 53)]
    assert [round(m[0], 3) for _, m in ex._timed_moves(45.0)] == [0.045] * 3
    assert ex._timed_moves(45.0, marks={i: ex.marks[i] for i in (7, 8)}) == []   # as the reference was kept before


def test_a_long_hover_has_the_watch_judge_the_sheet_again_before_the_stroke_goes_down(setup):
    """A forearm moved 45 mm under the pen (2026-10-24): its hover cleared the overhead's view and waited 41 s, the
    readings that came in meanwhile read the move, and the stroke went down on the judgement from before the hover.
    After a hover stop of HOVER_WATCH_S the watch judges again (a move fired or not yet held, a rise past
    WATCH_RISE_M); a still sheet, or a short hover (refresh_page judges it at the next stroke), goes on."""
    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = dict(STACK, page=dict(STACK["page"], source="constellation"))
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.marked_at, program = still, 0.0, 0.0, {"ops": [LINE]}
    _read(node, 20, 30)
    ex.clock = Ticking(40.0)
    assert not ex._moved_meanwhile(program, 20.0, LINE["id"])
    _read(node, 50, 57, dx=0.045)                       # the pen left the overhead's view at 50
    ex.clock = Ticking(57.0)
    assert not ex._moved_meanwhile(program, 50.0, LINE["id"])
    assert ex._moved_meanwhile(program, 45.0, LINE["id"])
    assert "judged again before the stroke goes down" in node.events[-1][2]


def test_a_sheet_moved_while_the_arm_was_at_the_palette_reads_as_the_next_strokes_check_reads_it(setup):
    """The dip's return asks moved_off_work before it goes back to the page standoff (cap.Cycle.back): the overhead's
    readings of the print's markers judged as refresh_page will judge them, without acting on them. No move on a
    still sheet, before a set-up watched a drawing, or on a fixed page."""
    ex, node = setup.ex, setup.node
    node.page_pose_live = True
    ex.stack = dict(STACK, page=dict(STACK["page"], source="constellation"))
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.marked_at, program = still, 0.0, 0.0, {"ops": [LINE]}
    _read(node, 20, 30)
    ex.clock = Ticking(30.0)
    assert ex.moved_off_work() == ""                    # no set-up has watched a drawing yet
    ex._watch_pts = ex._drawing(program)
    assert ex.moved_off_work() == ""                    # a still sheet
    _read(node, 40, 47, dx=0.045)                       # moved 45 mm while the arm was away
    ex.clock = Ticking(47.0)
    assert ex.moved_off_work().startswith("the print's markers read the sheet")
    ex.stack = dict(STACK, page=dict(STACK["page"], source="fixed"))
    assert ex.moved_off_work() == ""


def test_a_stroke_whose_hover_saw_the_sheet_move_goes_round_its_checks_again_once(setup, monkeypatch):
    ex, calls = setup.ex, []
    monkeypatch.setattr(ex, "refresh_page", lambda program, ledger, op_id="": calls.append("refresh"))
    monkeypatch.setattr(ex, "_hover_stop", lambda program, op, from_arc, ledger, index=0: calls.append("hover"))
    monkeypatch.setattr(ex, "_moved_meanwhile", lambda program, began, op_id: calls.append("judged") or True)
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert calls == ["refresh", "hover", "judged", "refresh", "hover"]
    assert [r["event"] for r in setup.ledger.rows()] == ["sent", "done"]


def _retracking(setup, monkeypatch, retrack_m=0.05):
    """An executor tracking a constellation page by its markers, kept at setup still, with page.track.retrack_m."""
    import copy

    ex = setup.ex
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.node.page_pose_live = True
    ex.stack["page"].update(source="constellation")
    ex.stack["page"]["track"].update(mode="correct", retrack_m=retrack_m)
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.marked_at, ex.page_record = still, 0.0, 0.0, copy.deepcopy(ex.page_record or {})
    monkeypatch.setattr(ex, "lift_off", lambda what, ledger=None: None)
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None: setup.node.events.append(("test", "", "cleared")))
    monkeypatch.setattr(ex, "workspace", lambda: {})
    return ex


def _reading_clock(node, start=100., **move):
    """One overhead exposure of the moved sheet on each wait tick."""
    return Ticking(start, lambda t: node.marks.append((t, _tile_seen(**move)[0])))


@pytest.mark.parametrize("move", ["overhead", "confirmed", "raise"])
def test_a_page_move_drops_the_previous_skin_before_the_next_ride(setup, monkeypatch, move):
    ex = _retracking(setup, monkeypatch)
    op = _stroke_at("next", 0., 0.)
    program = {"ops": [LINE, op]}
    ledger = setup.ledger
    ex.clock = Ticking(100.)
    ex.pen = tatbot_motion.PenDown("ride", 0.0017, 0., 0.0034, 0.003)
    ex._skins = [(99., np.zeros(2), 0.0003, op["id"])]
    ex._ride, ex._trim_cap = (op["id"], 0.006), -0.0055
    ex._ridden = ({op["id"]}, np.zeros((2, 2)), np.zeros(2))
    ex._fresh, ex._held_for, ex._hover_at = True, op["id"], 99.
    ex._skin_level = (99., 0.)
    ex.tracker.skin = np.zeros((60, 3))
    ex.tracker.wide = [(99., op["id"], ex.tracker.skin)]
    ex.tracker.drawing_tilt = {op["id"]: (99., 0.)}
    ex.stack["page"]["track"]["hover_every_s"] = 30.
    monkeypatch.setattr(ex, "_overhead_vouches", lambda *a: True)
    assert ex._measured_lately(program, op, 1, 0.)
    old = ex.used()
    if move == "confirmed":
        ex.stack["page"]["track"].update(stop_m=0.005, fold_m=0.0025)
        ex.tracker.field.moved[0, 2] = 0.004
        assert [ex._follow_filter(program, ledger, f"s{i}") for i in range(3)] == [False, False, True]
    elif move == "raise":
        ex._raise_carried(0.003, ledger, op["id"])
    else:
        ex._follow_sheet(geometry.translation([0.004, 0., 0.]), ledger, op["id"])

    assert not np.allclose(ex.used(), old)
    assert ex._skins == [] and ex.tracker.skin is None and ex.tracker.wide == []
    assert ex._ride == ("", 0.) and ex._ridden is None
    assert ex._trim_cap == ex._cap_for([]) and not ex._fresh and not ex._held_for
    assert not ex._wrist_level(90.) and ex._stroke_tilt(op["id"]) is None
    assert not ex._measured_lately(program, op, 1, 0.)
    monkeypatch.setattr(ex, "_rides_measured", lambda: True)
    ex._ride_over(program, 1, 0.)
    assert ex._ride == (op["id"], ex_mod.curved.config(ex.stack)["rigid"]["skin_stop_m"])
    assert ex._trim_cap == pytest.approx(-0.0025)


def test_a_sheet_slid_during_the_last_hold_is_watched_from_where_the_holds_read_it(setup, monkeypatch):
    """Run c265 (2026-11-19): four holds read the sheet in place, the owner slid it 41 mm during the fifth (one frame,
    no print), the page was placed by the four, and the watch's reference, taken when the holds were done, was the
    slid sheet: the overhead measured the whole move and the watch saw none, and both strokes drew 40 mm off. The
    reference is the overhead's reading where the holds that placed the page read the sheet, so the watch reads the
    slide (the set-up's own watch stops such a set-up first: _set_up)."""
    ex, node = _retracking(setup, monkeypatch), setup.node
    still, slid = _tile_seen()[0], _tile_seen(dx=0.041)[0]
    node.marks = [(float(t), still) for t in range(10, 29)] + [(float(t), slid) for t in range(36, 51)]
    sure = {"accepted": True, "markers": 6, "margin": 1.0, "turn_rad": 0.0}
    holds = [{"touch": k, "t": 19.0 + 5 * k, "point": [0.0, 0.0, 0.0],
              "print": {**sure, "tip_m": [0.0, 0.0, 0.01]}} for k in range(4)]
    holds.append({"touch": 4, "t": 39.0, "frames": 1, "unused": True, "point": [0.0, 0.0, 0.0], "print": None})
    ex.page_record = {"holds": {"used": True}, "gauge": holds, "surface": {"report": {}}}
    assert ex._placed_at(50.0) == 34.0                       # hold 3's: the newest that read the print and placed it
    ex._mark_reference(0.0, ex._placed_at(50.0))
    assert [round(m[0], 3) for _, m in ex._timed_moves(ex.marked_at)][-3:] == [0.041] * 3   # the watch reads it
    ex._mark_reference(0.0, 50.0)                            # as it was: the slid sheet taken for the page's
    assert all(m[0] < 0.001 for _, m in ex._timed_moves(ex.marked_at))


def test_a_sheet_moved_during_the_set_up_stops_it_retracts_waits_and_sets_up_afresh(setup, monkeypatch):
    """The owner (2026-11-19): when the sheet moves, the arm stops, retracts up, and waits for it to come back; a set-up
    went on holding a moved mount and carried its holds 53.6 mm, -115.9 deg (run cf0a). A set-up that reads a move
    (SheetMoved) lifts off, clears the overhead's view, waits until the sheet is still, and is made afresh where it
    lies, no page kept; a sheet moving at SETUP_MOVES set-ups is not drawn on; a cancel while it waits ends the goal."""
    ex, node = setup.ex, setup.node
    done, moves = [], ["touch 3's gauge frames 1.39 mm apart"]

    def setup_page(program, touch, ledger):
        done.append(("set up", ex._again, ex._afresh, ex._watching))
        ex._again, ex._afresh = False, False
        if moves:
            raise ex_mod.SheetMoved(moves.pop(0))
    monkeypatch.setattr(ex, "setup_page", setup_page)
    monkeypatch.setattr(ex, "_retract", lambda ledger: done.append("lift"))
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None, *, after_retract: done.append("clear"))
    monkeypatch.setattr(ex, "_wait_still", lambda program, ledger: done.append("still"))
    ex._set_up({"ops": [LINE]}, True, setup.ledger)
    assert done == [("set up", False, False, True), "lift", "clear", "still", ("set up", True, True, True)]
    assert not ex._watching
    said = [t for _, _, t in node.events]
    assert "the sheet moved during the set-up: touch 3's gauge frames 1.39 mm apart: the arm retracts and waits for " \
        "it to be still" in said and any("set up afresh where it lies" in t for t in said)
    moves[:] = ["the overhead read the sheet 41.0 mm, +0.0 deg from where it lay as it began"] * ex.SETUP_MOVES
    with pytest.raises(RuntimeError, match="moved during each of 5 set-ups"):
        ex._set_up({"ops": [LINE]}, True, setup.ledger)
    ex.marks = {0: np.zeros((4, 2))}
    monkeypatch.setattr(ex, "stopping", lambda: True)
    with pytest.raises(ex_mod.Cancelled):
        ex_mod.ArmExecutor._wait_still(ex, {"ops": [LINE]}, setup.ledger)


def test_empty_setup_refusal_is_recorded_before_the_fresh_page(setup, monkeypatch):
    ex = setup.ex
    moves = iter(["sheet moved before the first hold", ""])
    monkeypatch.setattr(ex, "_overhead_moved", lambda **kw: next(moves))
    monkeypatch.setattr(ex, "_retract", lambda ledger: None)
    monkeypatch.setattr(ex, "clear_view", lambda *args, **kw: None)
    monkeypatch.setattr(ex, "_wait_still", lambda *args: None)
    monkeypatch.setattr(ex, "workspace", lambda: {})
    ex._new_page({"ops": []}, False, setup.ledger)
    aborted, accepted = setup.ledger.rows()
    assert aborted["event"] == "page_aborted" and accepted["event"] == "page"
    assert aborted["page"]["refused_surface"]["reason"] == "sheet moved before the first hold"
    assert aborted["page"]["refused_surface"]["report"] is None
    assert "used" not in aborted["page"] and "refused_surface" not in accepted["page"]
    np.testing.assert_array_equal(accepted["page"]["used"], ex.used())


def _watched_holds(ex, monkeypatch, reads):
    """The set-up's watch on, no overhead, a flat page; each hold's reading from `reads` (the real ones' keys), kept
    in the page record as _gauge_hold keeps it: returns the holds made."""
    made = []

    def gauge_hold(i, at, stand, prior, heading, ledger=None, frame=None):
        read = {"touch": i, "t": float(i), "point": [*at, 0.0], "prior": np.eye(4).tolist(), **reads[i]}
        made.append(i)
        ex.page_record.setdefault("gauge", []).append(read)
        return read
    monkeypatch.setattr(ex, "_gauge_hold", gauge_hold)
    monkeypatch.setattr(ex, "_curved", lambda: False)
    ex._watching, ex._watched, ex._watch_pts, ex.page_record = True, False, np.zeros((5, 2)), {"gauge": []}
    return made


@pytest.mark.parametrize("moved_at, reading, why", [
    (0, {"heights_m": [0.0100, 0.0105, 0.01139], "spread_m": 0.00139}, "touch 0's gauge frames 1.39 mm apart"),
    (4, {"print": {"accepted": True, "markers": 5, "turn_rad": 0.0, "tip_m": [0.033, 0.007, 0.01]}},
     "touch 4 read the print 40.0 mm, +0.0 deg from where the holds before read it")])
def test_a_set_up_stops_at_the_hold_that_reads_the_sheet_moved_with_no_hold_after_it(setup, monkeypatch, moved_at,
                                                                                    reading, why):
    """Every hold's reading is watched as it is made: its gauge frames apart (moving under them) or its print read
    away from where the holds before read it (its skin: below). A move at the first hold or the last stops the set-up
    there: no hold is made after it."""
    ex = setup.ex
    still = {"height_m": 0.010, "spread_m": 0.0002, "frames": 3, "heights_m": [0.0100, 0.0101, 0.0102]}
    layout = [(0.0, 0.0), (-0.007, -0.007), (0.007, -0.007), (0.007, 0.007), (-0.007, 0.007)]
    reads = [{**still, "print": {"accepted": True, "markers": 5, "turn_rad": 0.0, "tip_m": [x, y, 0.01]}}
             for x, y in layout]
    reads[moved_at] = {**reads[moved_at], **reading}
    made = _watched_holds(ex, monkeypatch, reads)
    with pytest.raises(ex_mod.SheetMoved, match=re.escape(why)):
        for i, xy in enumerate(layout):
            ex._gauge_try(i, np.asarray(xy), 0.010, 0.010, np.eye(4), np.eye(4))
    assert made == list(range(moved_at + 1))


def test_a_strokes_hold_that_alone_reads_the_print_far_off_is_left_out_for_its_hover_to_decide(setup, monkeypatch):
    """A koi's still print, its markers inked over (ros-draw run 0f57, 2026-11-21): one stroke's hold read the print
    5.6 mm from the holds before and the page was set up afresh, the strokes' readings of seconds before all on the
    print. With the tracker correcting, a reading within STANDS_S and none held, such a hold's print is left out (no
    vote in the page's place, no seed in the filter) and nothing stops: the stroke's hover is the second reading. With
    a reading held, or none lately, it stops the hold as a set-up's does."""
    ex = setup.ex
    still = {"height_m": 0.010, "spread_m": 0.0002, "frames": 3, "heights_m": [0.0100, 0.0101, 0.0102]}
    layout = [(0.0, 0.0), (-0.007, -0.007), (0.007, -0.007)]
    far = {"print": {"accepted": True, "markers": 5, "turn_rad": 0.0, "tip_m": [0.013, -0.007, 0.01]}}
    why = "touch 2 read the print 6.0 mm, +0.0 deg from where the holds before read it"

    def holds(tracker, now):
        reads = [{**still, "print": {"accepted": True, "markers": 5, "turn_rad": 0.0, "tip_m": [x, y, 0.01]}}
                 for x, y in layout]
        reads[2] = {**reads[2], **far}
        _watched_holds(ex, monkeypatch, reads)
        ex.tracker, ex.clock, ex._lone_holds = tracker, Ticking(now), set()
        for i, xy in enumerate(layout):
            ex._gauge_try(i, np.asarray(xy), 0.010, 0.010, np.eye(4), np.eye(4))
    tracker = StubTracker([0.0, 0.0])
    tracker.field.samples = [(100.0, np.zeros(2), np.zeros(2))]
    holds(tracker, 105.0)
    assert ex.page_record["gauge"][2]["print"] is None and ex.page_record["gauge"][2]["height_m"] == 0.010
    assert ex._lone_holds == {"gauge-2"} and any(why + ", alone" in text for _, _, text in setup.node.events)
    agreement = ex.page_record["gauge"][1]["print_delta"]
    np.testing.assert_allclose(agreement["step_m"], [0., 0.], atol=1e-12)
    assert agreement["overhead_off_m"] is None and "print_delta" not in ex.page_record["gauge"][2]
    (apart,) = ex.page_record["hold_apart"]   # what the disagreement looked like, for page.json
    assert apart["t"] == ex.page_record["gauge"][2]["t"]
    assert apart["touch"] == 2 and np.linalg.norm(apart["step_m"]) == pytest.approx(0.006)
    assert apart["height_m"] == 0.010 and apart["overhead_off_m"] is None and json.dumps(apart)
    said = [text for _, _, text in setup.node.events if text.startswith("hold apart: touch 2 at ")]
    assert len(said) == 1 and "10.0 mm over its skin: the print (" in said[0] and "off touch 0 at" in said[0]
    for tracker, now in ((StubTracker([0.0, 0.0]), 100.0 + ex.STANDS_S + 1.0), (StubTracker([0.0, 0.0]), 105.0), (None, 105.0)):
        if tracker is not None:
            tracker.field.samples = [(100.0, np.zeros(2), np.zeros(2))]
            tracker.field.held = (0.006, 104.0) if now == 105.0 else tracker.field.held
        with pytest.raises(ex_mod.SheetMoved, match=re.escape(why)):
            holds(tracker, now)


def test_a_strokes_hold_that_reads_the_print_past_a_misreads_reach_stops_it_whatever_the_strokes_read(setup, monkeypatch):
    """sim2, 2026-11-27 (a curved half-skin moved 30 mm and 12 deg between two strokes): the next stroke's hold read
    the print 31.5 mm from the holds before, and the strokes' readings, taken on the sheet before it moved, had it
    left out as one reading alone. Its skin was kept: the page was fitted to holds from both sides of the move, and
    the pen came down to 6.5 mm over the skin where it keeps 10. What the strokes read before a move says nothing of
    the sheet after it. A lone hold is left to its hover only within LONE_MAX_M, the farthest a still sheet's hold
    has read (8-10 mm, 2026-11-24); past it the hold stops as a set-up's does and the page is set up afresh."""
    ex = setup.ex
    still = {"height_m": 0.010, "spread_m": 0.0002, "frames": 3, "heights_m": [0.0100, 0.0101, 0.0102]}
    layout = [(0.0, 0.0), (-0.007, -0.007), (0.007, -0.007)]

    def holds(far_xy):
        reads = [{**still, "print": {"accepted": True, "markers": 5, "turn_rad": 0.0, "tip_m": [x, y, 0.01]}}
                 for x, y in layout]
        reads[2]["print"]["tip_m"] = [*far_xy, 0.01]
        _watched_holds(ex, monkeypatch, reads)
        ex.tracker, ex.clock, ex._lone_holds = StubTracker([0.0, 0.0]), Ticking(105.0), set()
        ex.tracker.field.samples = [(100.0, np.zeros(2), np.zeros(2))]   # the strokes read the print 5 s ago
        for i, xy in enumerate(layout):
            ex._gauge_try(i, np.asarray(xy), 0.010, 0.010, np.eye(4), np.eye(4))
    holds((0.007 + 0.009, -0.007))   # 9 mm: within a still sheet's own, its hover decides
    assert ex._lone_holds == {"gauge-2"} and ex.page_record["gauge"][2]["print"] is None
    why = "touch 2 read the print 31.0 mm, +0.0 deg from where the holds before read it"
    with pytest.raises(ex_mod.SheetMoved, match=re.escape(why)):
        holds((0.007 + 0.031, -0.007))
    assert ex._lone_holds == set() and ex.page_record["gauge"][2]["print"] is not None   # nothing of it left out
    assert not any(why + ", alone" in text for _, _, text in setup.node.events) and ex.LONE_MAX_M == 0.010


def _two_holds(ex, monkeypatch, second, age=5.0):
    """A stroke's hold (touch 1) with the print reading `second` after one that read the print in place, the strokes'
    readings `age` s old and nothing held: what a lone hold's dismissal asks for (_print_stands). Returns its try."""
    def read(p):
        return {"height_m": 0.010, "spread_m": 0.0002, "frames": 3, "heights_m": [0.010] * 3, "print": p}
    sure = {"accepted": True, "markers": 5, "turn_rad": 0.0, "tip_m": [0.0, 0.0, 0.01]}
    _watched_holds(ex, monkeypatch, [read(dict(sure)), read(second)])
    ex.tracker, ex.clock, ex._lone_holds = StubTracker([0.0, 0.0]), Ticking(100.0 + age), set()
    ex.tracker.field.samples = [(100.0, np.zeros(2), np.zeros(2))]

    def hold(i, at=(0.0, 0.0)):
        return ex._gauge_try(i, np.asarray(at, float), 0.010, 0.010, np.eye(4), np.eye(4))
    hold(0)
    return hold


@pytest.mark.parametrize("print_read", [
    {"tip_m": [float("nan"), 0.0, 0.01]}, {"tip_m": [0.0, float("inf"), 0.01]}, {"turn_rad": float("nan")},
    {"tip_m": None}, {"tip_m": [0.0]}, {"tip_m": [[0.0, 0.0, 0.01]]}, {"turn_rad": None}, "no tip_m", "no turn_rad"],
    ids=["nan tip", "inf tip", "nan turn", "null tip", "short tip", "nested tip", "null turn", "no tip", "no turn"])
def test_a_holds_accepted_print_that_holds_no_pose_is_a_hold_that_read_no_print(setup, monkeypatch, print_read):
    """NaN compares false with every limit: an accepted print whose tip was NaN read neither within
    page.track.stop_m of the holds before nor past LONE_MAX_M, so it was one alone, left to its hover on what the
    strokes had read, and one without a tip raised KeyError out of the set-up. An accepted reading that is no point
    and angle is no reading of the print: the hold is one that read none, its skin kept, and says so."""
    ex = setup.ex
    p = {"accepted": True, "markers": 5, "turn_rad": 0.0, "tip_m": [0.0, 0.0, 0.01]}
    if isinstance(print_read, dict):
        p.update(print_read)
    else:
        del p[print_read.removeprefix("no ")]
    hold = _two_holds(ex, monkeypatch, p)
    hold(1)
    last = ex.page_record["gauge"][-1]
    assert last["print"] is None and "print_delta" not in last and ex._lone_holds == set()
    assert "hold_apart" not in ex.page_record and ex._read_place(last) is None
    assert sum("touch 1: its accepted print reading holds no pose" in text for _, _, text in setup.node.events) == 1


def test_a_hold_is_one_alone_only_at_a_distance_that_is_a_number(setup, monkeypatch):
    """A hold is left to its hover as one alone when it reads the print at most LONE_MAX_M from the holds before, a
    distance that must be a number: one of the holds before whose pose went NaN made the median distance NaN, and
    a hold 31 mm off was left out as one alone. Such a hold has no place and no vote; neither has a hold that stood
    at no place itself, and its distance, no number, stops the set-up. A hold that read no print says nothing."""
    ex = setup.ex
    far = {"accepted": True, "markers": 5, "turn_rad": 0.0, "tip_m": [0.031, 0.0, 0.01]}
    hold = _two_holds(ex, monkeypatch, far)
    ex.page_record["gauge"].insert(0, {**ex.page_record["gauge"][0], "touch": 9, "print": {
        "accepted": True, "markers": 5, "turn_rad": 0.0, "tip_m": [float("nan"), 0.0, 0.01]}})
    with pytest.raises(ex_mod.SheetMoved, match=re.escape("touch 1 read the print 31.0 mm, +0.0 deg")):
        hold(1)
    assert ex._lone_holds == set()
    hold = _two_holds(ex, monkeypatch, {**far, "tip_m": [0.0, 0.0, 0.01]})
    with pytest.raises(ex_mod.SheetMoved, match="touch 1 read the print nan mm"):
        hold(1, at=(float("nan"), 0.0))
    assert ex._lone_holds == set()
    hold = _two_holds(ex, monkeypatch, None)   # an ordinary hold that read no print: no place, nothing said of it
    said = len(setup.node.events)
    hold(1)
    last = ex.page_record["gauge"][-1]
    assert last["print"] is None and "print_delta" not in last and ex._lone_holds == set()
    assert not any("holds no pose" in text or "hold apart" in text for _, _, text in setup.node.events[said:])


def _voting_hold(ex, cameras):
    """A stroke's hold (touch 1) read by `cameras` ((its reading of the print, its role), the session camera's
    first), each read and waiting for the hold's vote (_settle), after a hold that read the print in place; the
    set-up's watch on, no overhead. Returns the hold."""
    def hold(i, p=None):
        return {"touch": i, "point": [0.0, 0.0, 0.0], "prior": np.eye(4).tolist(), "print": p, "frames": 3,
                "height_m": 0.010, "heights_m": [0.010] * 3, "spread_m": 0.0002}

    def read(p, role):
        future = Future()
        future.set_result((p, {}, {"role": role}))
        return future
    before, made = hold(0, {"accepted": True, "markers": 5, "turn_rad": 0.0, "tip_m": [0.0, 0.0, 0.01]}), hold(1)
    ex.page_record, ex._later = {"gauge": [before, made]}, [(made, [read(p, role) for p, role in cameras])]
    ex._watching, ex._watched = True, False
    return made


NO_POSE = {"nan tip": {"tip_m": [float("nan"), 0.0, 0.01]}, "inf turn": {"turn_rad": float("inf")},
           "short tip": {"tip_m": [0.0]}, "tip without its height": {"tip_m": [0.031, 0.0]}, "null tip": {"tip_m": None},
           "no tip": "tip_m", "no turn": "turn_rad"}


def _no_pose(p, how):
    """The print reading `p` with no pose, `how` (NO_POSE)."""
    bad = dict(p)
    bad.update(NO_POSE[how]) if isinstance(NO_POSE[how], dict) else bad.pop(NO_POSE[how])
    return bad


@pytest.mark.parametrize("session", [True, False], ids=["the session camera's", "the further camera's"])
@pytest.mark.parametrize("how", list(NO_POSE))
def test_a_camera_whose_reading_holds_no_pose_has_no_vote_in_its_hold(setup, how, session):
    """page.locate.cameras reads each hold by two wrist cameras, one vote of them (_one_vote), which averaged their
    tips and turns before anything looked at them. One camera read the print 31 mm from the hold before, sure of
    it; the other's accepted reading carried a NaN tip, the hold's averaged tip was NaN, a hold that then read no
    print, and the 31 mm reading stopped nothing. A reading with no tip or turn raised KeyError out of the set-up,
    one with a tip of another length ValueError. Each camera's reading is looked at before the vote: one that holds
    no pose is that camera reading nothing, said, and the other camera's stands as it does beside a camera that
    read none."""
    ex = setup.ex
    far = {"accepted": True, "markers": 5, "turn_rad": 0.0, "tip_m": [0.031, 0.0, 0.01]}
    bad = _no_pose(far, how)
    cameras = [(bad, "wrist_1"), (far, "wrist_2")] if session else [(far, "wrist_1"), (bad, "wrist_2")]
    hold = _voting_hold(ex, cameras)
    with pytest.raises(ex_mod.SheetMoved, match=re.escape("touch 1 read the print 31.0 mm, +0.0 deg")):
        ex._setup_watch(hold)
    assert hold["print"] == far and hold["print_cameras"] == [bad, far][::1 if session else -1]   # as each read
    role = "wrist_1" if session else "wrist_2"
    assert [text for _, _, text in setup.node.events if "holds no pose" in text] == [
        f"touch 1: {role}'s accepted print reading holds no pose (tip_m {bad.get('tip_m')!r}, turn_rad "
        f"{bad.get('turn_rad')!r}): it has no vote in the hold's print"]


def test_a_hold_none_of_whose_cameras_reads_a_pose_read_no_print_and_two_that_do_are_averaged(setup):
    """Every camera's accepted reading without a pose: the hold read no print (its skin kept), each said, and the
    set-up goes on. Two that hold one vote as before: their tips and turns averaged."""
    ex = setup.ex
    far = {"accepted": True, "markers": 5, "turn_rad": 0.0, "tip_m": [0.031, 0.0, 0.01]}
    hold = _voting_hold(ex, [(_no_pose(far, "nan tip"), "wrist_1"), (_no_pose(far, "no turn"), "wrist_2")])
    ex._setup_watch(hold)
    assert hold["print"] is None and "print_delta" not in hold and ex._read_place(hold) is None
    texts = [text for _, _, text in setup.node.events]
    assert sum("accepted print reading holds no pose" in text for text in texts) == 2
    assert "touch 1: its frames place no print: no marker of it decoded" in texts
    hold = _voting_hold(ex, [(far, "wrist_1"), ({**far, "tip_m": [0.033, 0.002, 0.01], "turn_rad": 0.02}, "wrist_2")])
    with pytest.raises(ex_mod.SheetMoved, match=re.escape("touch 1 read the print 32.0 mm, -0.6 deg")):
        ex._setup_watch(hold)
    assert np.allclose(hold["print"]["tip_m"], [0.032, 0.001, 0.01]) and hold["print"]["cameras"] == 2
    assert hold["print"]["turn_rad"] == pytest.approx(0.01) and np.allclose(hold["print"]["offsets_m"], [[-0.002, -0.002]])


@pytest.mark.parametrize("how", list(NO_POSE))
def test_a_saved_print_that_holds_no_pose_places_no_page(setup, monkeypatch, how):
    """The holds place the page by every saved print with a tip (_hold_page), whether or not a set-up's watch read
    them first: a flat resume's holds are placed unwatched (_regauge). One without a tip raised KeyError out of the
    placement, and a NaN one went into the holds' median. Such a print places nothing, said; the others place the
    page as they did, and a print that gives no turn (an older reader's) still gives its tip."""
    ex = setup.ex
    monkeypatch.setattr(ex, "_curved", lambda: False)
    assert not ex._watching
    sent = [(-0.01, -0.01), (0.01, -0.01), (0.01, 0.01), (-0.01, 0.01)]
    holds = [{"touch": k, "xy": list(xy), "point": [*xy, 0.0],
              "print": {"tip_m": [xy[0] + 0.002, xy[1] - 0.001, 0.010], "margin": 1.0, "markers": 5, "accepted": True,
                        **({"turn_rad": 0.0} if k else {})}} for k, xy in enumerate(sent)]
    bad = _no_pose({**holds[0]["print"], "turn_rad": 0.0}, how)
    turnless = how == "no turn"   # no turn is no fault here: its tip places the page with the others'
    ex.page_record = {"gauge": [*holds, {"touch": 4, "xy": [0.0, 0.0], "point": [0.0, 0.0, 0.0], "print": bad}]}
    ex._setup_watch(ex.page_record["gauge"][-1])   # the watch off: nothing reads the print before the placement
    page = ex._hold_page(np.eye(4), np.eye(4), keep_prior=True).install(ex)
    placed = ex.page_record["holds"]
    assert placed["used"] and placed["holds"] + placed["dropped"] == (5 if turnless else 4)
    assert np.allclose(placed["shift_m"], [0.002, -0.001]) and np.allclose(page[:2, 3], [-0.002, 0.001])
    said = [text for _, _, text in setup.node.events if "holds no pose" in text]
    assert said == ([] if turnless else [f"touch 4: its print reading holds no pose (tip_m {bad.get('tip_m')!r}, "
                                         f"turn_rad {bad.get('turn_rad')!r}): not used to place the page"])


def test_two_under_supported_overhead_frames_do_not_clear_observed_roll(setup):
    ex = setup.ex
    _hovering(ex)
    ex.marks, ex._printed = _tile_seen()
    ex.camera = ex.overhead = np.eye(4)
    ex.overhead_at, ex.inked_at, ex._hover_at, ex.clock = 0., 2., 3., Ticking(16.)
    rolled = _tile_seen(tilt=(0.12, 0.))[0]
    two_markers = {i: rolled[i] for i in (7, 8)}
    setup.node.marks = [(12., rolled), (13., rolled), (14., rolled), (15., two_markers), (16., two_markers)]
    assert "tilted" in (ex._seen_off(LINE["points_m"]) or "")


def test_wrist_level_after_one_bad_overhead_reading_but_before_real_roll(setup):
    ex = setup.ex
    _hovering(ex)
    ex.marks, ex._printed = _tile_seen()
    ex.camera = ex.overhead = np.eye(4)
    ex.overhead_at, ex.inked_at, ex._hover_at, ex.clock = 0., 2., 3., Ticking(16.)
    rolled = _tile_seen(tilt=(0.12, 0.))[0]
    # First reading is a spurious tilt. The wrist is level. Then the skin really rolls.
    setup.node.marks = [(14., rolled), (15., rolled), (16., rolled)]
    ex._skin_level = (14.5, np.radians(0.4))
    assert "tilted" in (ex._seen_off(LINE["points_m"]) or "")


def test_a_supported_late_roll_survives_thin_reads_and_a_full_window_roll_survives_level_reads(setup):
    ex = setup.ex
    _hovering(ex)
    ex.marks, ex._printed = _tile_seen()
    ex.camera = ex.overhead = np.eye(4)
    ex.overhead_at, ex.inked_at, ex._hover_at, ex.clock = 0., 2., 3., Ticking(20.)
    rolled = _tile_seen(tilt=(0.12, 0.))[0]
    thin = {i: rolled[i] for i in (7, 8)}
    for frames in ([ex.marks] * 8 + [rolled] * 3 + [thin] * 2, [rolled] * 8 + [ex.marks] * 3):
        setup.node.marks = list(enumerate(frames, start=4))
        assert "tilted" in (ex._seen_off(LINE["points_m"]) or "")


def test_the_overheads_tilt_says_nothing_while_the_wrist_reads_the_skin_level(setup):
    """The same koi: the overhead read its still print tilted 5.8 and 5.6 deg as two strokes began, each stopped and
    the page set up afresh, while the wrist read the skin 0.2-0.5 deg off its field. A wrist reading within LEVEL_S
    under half MOVED_RAD, no older than the overhead's readings of the tilt, overrules them; one from before them (a
    sheet rolled since: sim2 test_tilt_move), a stale one, or one that reads a tilt itself, does not."""
    ex, node = setup.ex, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"], ex.stack["page"]["track"]["mode"] = "real", "correct"
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, ex.inked_at, ex._hover_at, ex.clock = still, 0.0, 100.0, 103.0, Ticking(107.0)
    points = np.asarray(LINE["points_m"], float)
    node.marks = [(float(t), still) for t in range(80, 104)] + [(float(t), _tile_seen(tilt=(0.12, 0.0))[0])
                                                                 for t in (104, 105, 106)]
    assert "tilted 6.8 deg" in ex._seen_off(points)
    ex._skin_level = (105.0, np.radians(0.4))
    assert ex._seen_off(points) is None
    ex._skin_level = (103.5, np.radians(0.4))                 # read before the overhead's first reading of the tilt
    assert "tilted" in ex._seen_off(points)
    ex.clock = Ticking(105.5 + ex.LEVEL_S + 1.0)              # and one from during it, gone stale
    ex._skin_level = (105.5, np.radians(0.4))
    node.marks += [(float(t), _tile_seen(tilt=(0.12, 0.0))[0]) for t in range(107, 118)]
    assert "tilted" in ex._seen_off(points)
    ex.clock = Ticking(107.0)
    ex._skin_level = (106.0, np.radians(4.0))
    assert "tilted" in ex._seen_off(points)


def test_a_first_hold_far_over_the_skin_is_no_move_a_step_landing_far_from_its_aim_is(setup, monkeypatch):
    """Run 9332 (2026-11-19, a forearm): the first hold on a fresh page stood touch.start_above_m (10 mm) over the
    overhead's page, which reads a forearm's skin 4.7-9.3 mm high, read it 17.67 mm under the tip, and was taken for a
    move: the page set up afresh, again and again. A hold's skin is a move only against where the wrist's readings
    before put it: a first try steps down by its reading (_step); a try after a step that lands MOVED_SKIN_M from the
    step's aim is one."""
    ex = setup.ex

    def firm(h):
        return {"height_m": h, "heights_m": [h - 0.0002, h, h + 0.0002], "spread_m": 0.0004, "frames": 6}
    for heights, moved in (([0.01767, 0.01262, 0.0101], None), ([0.01767, 0.01850], "5.8 mm")):
        reads, stands = [firm(h) for h in heights], []

        def gauge_hold(i, at, stand, prior, heading, ledger=None, frame=None, reads=reads, stands=stands):
            stands.append(stand)
            return {"touch": i, "t": 0.0, "point": [*at, 0.0], **reads[len(stands) - 1]}
        monkeypatch.setattr(ex, "_gauge_hold", gauge_hold)
        monkeypatch.setattr(ex, "_curved", lambda: True)
        ex._watching, ex._watched, ex._watch_pts, ex._provisional = True, False, np.zeros((5, 2)), None
        ex.page_record = {"gauge": []}
        if moved is None:
            read, _ = ex._gauge_try(0, np.zeros(2), 0.010, 0.010, np.eye(4), np.eye(4))
            assert read["height_m"] == 0.0101 and np.allclose(stands, [0.010, 0.005, 0.00258])   # stepped down
        else:
            with pytest.raises(ex_mod.SheetMoved, match="touch 0 read the skin 5.8 mm from where the wrist's readings "
                                                        "before put it"):
                ex._gauge_try(0, np.zeros(2), 0.010, 0.010, np.eye(4), np.eye(4))


def test_the_overhead_reads_a_sheet_moved_since_the_set_up_began(setup, monkeypatch):
    """The overhead's newest readings (two or three within WATCH_RECENT_S, each) past page.track.stop_m at the drawing
    or MOVED_RAD from where the page in use has the print's markers read a move; still ones, or one alone, do not, nor
    a move the page has followed (a stroke's hold after a follow)."""
    ex, node = _retracking(setup, monkeypatch), setup.node
    still, slid = _tile_seen()[0], _tile_seen(dx=0.041)[0]
    ex.clock = Ticking(30.0)
    node.marks = [(float(t), still) for t in range(20, 30)]
    ex._watch_from({"ops": [LINE]})
    assert ex._watched and ex._overhead_moved() == ""
    node.marks += [(29.5, slid)]
    assert ex._overhead_moved() == ""                         # one reading alone
    node.marks += [(29.8, slid), (30.0, slid)]
    assert re.match(r"the overhead read the sheet 4[01]\.\d mm, [+-]0\.\d deg from where the page has it",
                    ex._overhead_moved())
    used = ex.used()
    ex.slid = used @ np.array([[1.0, 0, 0, 0.041], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]) @ np.linalg.inv(used)
    assert ex._overhead_moved() == ""                         # followed: where the page has it
    # Out-of-plane tilt whose median rise cancels still trips _overhead_moved, _risen_or_tilted and _seen_off.
    ex.slid = np.eye(4)
    tilted = _tile_seen(tilt=(0.0, 0.145))[0]                 # ~8.2 deg roll
    node.marks = [(float(t), still) for t in range(20, 30)] + [(30.0, tilted)]
    assert ex._overhead_moved() == ""                         # one tilted reading alone
    node.marks += [(30.5, tilted), (31.0, tilted)]
    ex.clock = Ticking(31.0)
    ex._hover_at = ex.inked_at = 19.9  # the same stroke watched the still sheet for ten turns first
    ex._skin_level = (29.8, np.radians(0.4))  # its last level frame was captured before the roll
    assert "tilted" in ex._overhead_moved()
    assert "tilted" in ex._risen_or_tilted()
    assert "tilted" in (ex._seen_off(ex._watch_pts) or "")


def test_a_tilted_sheet_reads_as_a_plane_and_a_carry_stands_the_page_on_it(setup, monkeypatch):
    """A pad tilted ~17 deg read +7.9 mm along its normal by its median rise alone, and a carry by that put its skin
    4.9 mm off the field six strokes on (2026-11-18). The markers' corners rise as a plane over the print; a resume's
    carry (_carry_lift) stands the page on it: its rise at the page's origin and the least turn onto it."""
    ex = _retracking(setup, monkeypatch)
    ref, printed = _tile_seen()
    now, _ = _tile_seen(lift=0.003, tilt=(0.3, -0.1))
    moved = geometry.marks_moved(ref, now, printed, TILE_WORLD[:3, 2])
    assert np.allclose(moved[6], (0.003, 0.3, -0.1), atol=1e-6)
    assert geometry.marks_moved(ref, {i: c for i, c in now.items() if i != 22}, printed, TILE_WORLD[:3, 2])[6] is None
    lift = ex._carry_lift([moved] * 5, 0.003)
    tilt = np.degrees(np.arccos(np.clip(lift[:3, 2] @ [0.0, 0.0, 1.0], -1.0, 1.0)))
    assert tilt == pytest.approx(np.degrees(np.arctan(np.hypot(0.3, 0.1))), abs=0.05)
    assert lift[2, 3] == pytest.approx(0.003, abs=1e-4)   # the plane's rise at the page's origin
    flat = ex._carry_lift([geometry.marks_moved(ref, _tile_seen(lift=0.003)[0], printed, TILE_WORLD[:3, 2])] * 5, 0.003)
    assert np.allclose(flat, geometry.translation([0.0, 0.0, 0.003]))   # under TILT_MIN_RAD: the median rise alone


def test_a_resume_carrys_markers_may_bend_as_far_as_retrack_bend_m(setup, monkeypatch):
    """A rigid fake skin's markers read 6.1 mm bent off their rigid move, past the watch's bend_m (6 mm), and a carry
    the hover would have confirmed went to a 2:44 set-up (2026-11-18). page.track.retrack_bend_m bounds a resume
    carry's bend alone (_resume_carry); without it, bend_m as before."""
    ex = _retracking(setup, monkeypatch)
    assert ex._retrack_bend() == ex._watch()["bend_m"]
    ex.stack["page"]["track"]["retrack_bend_m"] = 0.010
    assert ex._retrack_bend() == 0.010


def test_wait_still_ignores_pre_wait_overhead_exposures_during_blackout(setup, monkeypatch, tmp_path):
    """Five still overhead exposures from before a move/blackout (within gate_s=10 s)
    must not end _wait_still as 'the overhead read the sheet still' while the overhead is dark."""
    ex, node = _retracking(setup, monkeypatch), setup.node
    ex.run_dir = tmp_path
    ex.stack["page"]["track"]["away"] = {"retreat_s": 4.0, "say_s": 30.0}
    # Pre-move overhead readings at 42..46 s; overhead goes dark at 46.1 s (move at 46.2 s).
    node.marks = [(float(t), _tile_seen()[0]) for t in range(42, 47)]
    # Wrist sees nothing for 2 ticks (e.g. sheet still moving / out of view), then 3 still reads.
    wrist_script = iter([None, None, (0.404, 0.001), (0.4041, 0.0011), (0.4040, 0.0009)])

    def read_wrist(program):
        p = next(wrist_script)
        return ("wrist_1", np.asarray(p), 0.0) if p is not None else None

    monkeypatch.setattr(ex, "_wrist_sheet", read_wrist)
    monkeypatch.setattr(ex, "_call_back", lambda program: False)
    ex.clock, node.events[:] = Ticking(51.8625), []

    ex._wait_still({"ops": [LINE]}, setup.ledger)

    texts = [text for _, _, text in node.events]
    assert not any("the overhead read the sheet still" in t for t in texts)
    assert any("wrist_1 read the sheet still: the wait ends" in t for t in texts)
    assert ex.clock.t >= 55.8625   # waited for 2 unread + 3 agreeing wrist reads, not 0 s
    rows = [json.loads(line) for line in (tmp_path / "wait.jsonl").read_text().splitlines()]
    ended = [r for r in rows if "ended_by" in r]
    assert ended and ended[-1]["ended_by"] == "wrist_1" and ended[-1]["since_s"] >= 51.8625


def test_a_move_that_never_settles_ends_the_wait_unread(setup, monkeypatch):
    """Replayed (2026-10-24), the first five readings after a set-up's call read a limb still moving 46 mm off that
    settled 19 mm off: a move's wait (_settled_moves) whose readings keep disagreeing ends at WAIT_S with none."""
    ex, node = _retracking(setup, monkeypatch), setup.node
    monkeypatch.setattr(ex, "_wrist_sheet", lambda program: None)

    def unsettled(t):
        node.marks.append((t, _tile_seen(dx=0.03 + 0.006 * (t % 2))[0]))

    ex.clock = Ticking(100.0, unsettled)
    assert ex._settled_moves({"ops": [LINE]}, since=ex.clock.now()) is None
    assert ex.clock.t == 100.0 + ex.WAIT_S and ("test", "", "cleared") not in node.events   # the arm stays clear


def test_a_moves_wait_counts_the_wrists_reads_and_leaves_the_arm_clear(setup, monkeypatch, tmp_path):
    """Run 9332 (2026-11-19, a forearm): the overhead read the print in 7 of 15 samples with the arm clear, and called
    the sheet away at once after a stop. The wait before a page is set up afresh (_wait_still) counts the wrist's
    reads from where the arm waits as the overhead's: the sheet is there while either read it within retreat_s, and
    still once WRIST_STILL_READS of them agree; the arm stays clear, never back over the page before the move. Each
    read, unread ones too, and the camera that ended the wait are rows of the run's wait.jsonl."""
    ex, node = _retracking(setup, monkeypatch), setup.node
    ex.run_dir = tmp_path
    ex.stack["page"]["track"]["away"] = {"retreat_s": 4.0, "say_s": 30.0}
    node.marks = [(float(t), _tile_seen()[0]) for t in range(80, 85)]   # the overhead's last, before the stop
    readied = []
    monkeypatch.setattr(ex, "go_ready", lambda ledger=None: readied.append(True))
    monkeypatch.setattr(ex, "_call_back", lambda program: False)
    for script, away in (([(0.300, 0.0), (0.3005, 0.0004), (0.3003, -0.0003)], False),   # read at every look
                         ([None] * 6 + [(0.350, 0.02)] * 3, True)):                     # unread 6 s, back still
        reads = list(script)
        monkeypatch.setattr(ex, "_wrist_sheet", lambda program, reads=reads: (
            ("the session camera", np.asarray(reads.pop(0)), 0.0) if reads and reads[0] is not None
            else reads.pop(0) if reads else None))
        ex.clock, node.events[:] = Ticking(100.0), []
        assert ex._settled_moves({"ops": [LINE]}, since=ex.clock.now()) is not None
        texts = [text for _, _, text in node.events]
        assert any(t.startswith("no camera reads the sheet: the arm waits clear of it") for t in texts) == away
        assert not readied and ("test", "", "cleared") not in node.events   # clear already, and kept clear
        assert any(t == "the session camera read the sheet still: the wait ends" for t in texts)
    assert ex._away_s == pytest.approx(ex.clock.t - 84.0)   # gone since the overhead's last reading
    rows = [json.loads(line) for line in (tmp_path / "wait.jsonl").read_text().splitlines()]
    looks = [r for r in rows if "ended_by" not in r]
    assert len(looks) == 3 + 9 and sum(r["camera"] is None for r in looks) == 6
    assert looks[0]["camera"] == "the session camera" and looks[0]["centre_m"] == pytest.approx([0.300, 0.0])
    assert [r["ended_by"] for r in rows if "ended_by" in r] == ["the session camera"] * 2


def test_a_sheet_taken_away_waits_clear_of_the_view_until_it_is_back_still(setup, monkeypatch):
    """The owner's seamless break (2026-11-18): a limb taken out to stretch and put back. Unread page.track.away
    retreat_s, the arm waits clear of the view however long it takes, no holds, saying so every say_s, until the sheet
    is back and still (then set up afresh where it lies: _wait_still, _reacquire)."""
    ex, node = _retracking(setup, monkeypatch), setup.node
    ex.stack["page"]["track"]["away"] = {"retreat_s": 4.0, "say_s": 30.0}
    monkeypatch.setattr(ex, "_wrist_sheet", lambda program: None)
    node.marks = [(float(t), _tile_seen()[0]) for t in range(80, 85)]   # read still at setup, then gone

    def back(t):   # put back at 200 s, 80 mm on, and still
        if t >= 200.0 and len(node.marks) < 10:
            node.marks.extend((float(k), _tile_seen(dx=0.08)[0]) for k in range(200, 205))
    ex.clock = Ticking(100.0, back)
    assert ex._settled_moves({"ops": [LINE]}, since=ex.clock.now()) is not None
    texts = [text for _, _, text in node.events]
    assert any(t.startswith("no camera reads the sheet: the arm waits clear of it") for t in texts)
    assert any(t.startswith("waiting for the sheet: away") for t in texts) and ex._away_s >= 100.0


def test_a_sheet_moved_in_view_is_waited_out_for_moving_s_with_the_away_config(setup, monkeypatch):
    """With page.track.away set, a sheet the overhead keeps reading but moving waits moving_s for its readings to agree,
    not WAIT_S (15 s): one still moving at 15 s was set up afresh, 1:17 of pen up (2026-11-18)."""
    ex, node = _retracking(setup, monkeypatch), setup.node
    ex.stack["page"]["track"]["away"] = {"retreat_s": 4.0, "moving_s": 60.0}
    monkeypatch.setattr(ex, "_wrist_sheet", lambda program: None)

    def moving_then_still(t):   # a reading a second, moving until 140 s, then still
        node.marks.append((t, _tile_seen(dx=0.02 + (0.004 * (int(t) % 2) if t < 140.0 else 0.0))[0]))
    node.marks = []
    ex.clock = Ticking(100.0, moving_then_still)
    assert ex._settled_moves({"ops": [LINE]}, since=ex.clock.now()) is not None
    assert 140.0 <= ex.clock.t <= 150.0 and ex._away_s is None


def _timed_events(node, clock_of):
    """node.event that also keeps the executor's clock time of each event: [(t, text)]."""
    timed, event = [], node.event

    def keep(kind, *, arm="", op_id="", text=""):
        timed.append((clock_of(), text))
        event(kind, arm=arm, op_id=op_id, text=text)
    node.event = keep
    return timed


def test_a_sheet_away_is_counted_from_its_last_reading_not_from_the_waits_start(setup, monkeypatch):
    """Run 0d44 (2026-11-18): the sheet last read at 16:12:54 was called away at 16:13:19, the wait having begun at
    about 16:13:00. A sheet the overhead last read retreat_s or more before the wait is away at once, and its time away
    runs from that last reading."""
    ex, node = _retracking(setup, monkeypatch), setup.node
    ex.stack["page"]["track"]["away"] = {"retreat_s": 4.0, "say_s": 10.0}
    monkeypatch.setattr(ex, "_wrist_sheet", lambda program: None)
    node.marks = [(float(t), _tile_seen()[0]) for t in range(80, 85)]   # last read at 84 s

    def back(t):
        if t >= 130.0 and len(node.marks) < 10:
            node.marks.extend((float(k), _tile_seen(dx=0.02)[0]) for k in range(130, 135))
    ex.clock = Ticking(100.0, back)
    timed = _timed_events(node, lambda: ex.clock.t)
    assert ex._settled_moves({"ops": [LINE]}, since=ex.clock.now()) is not None
    away_at = next(t for t, text in timed if text.startswith("no camera reads the sheet"))
    said = next(text for _, text in timed if text.startswith("waiting for the sheet: away"))
    assert away_at == 100.0 and said == "waiting for the sheet: away 26 s"   # said at 110 s, gone since 84 s
    assert ex._away_s == pytest.approx(ex.clock.t - 84.0)


def test_a_hovering_pens_resume_carries_farther_than_an_inking_ones(setup, monkeypatch):
    """2026-11-14: a skin pushed 78 mm and 37 deg under a rehearsal was set up afresh, about two minutes each of four
    times. A hovering pen inks nothing on a far carry's error, so a resume carries its page up to
    page.track.retrack_hover_m and retrack_hover_rad; an inking pen's keeps retrack_m and RETRACK_RAD."""
    ex = _retracking(setup, monkeypatch)
    ex.stack["page"]["track"].update(retrack_hover_m=0.15, retrack_hover_rad=1.0)
    assert ex.motion["pen"]["mode"] != "hover" and ex._retrack_limits() == (0.05, ex.RETRACK_RAD)
    ex.motion = {**ex.motion, "pen": {**ex.motion["pen"], "mode": "hover"}}
    assert ex._retrack_limits() == (0.15, 1.0)
    ex.stack["page"]["track"]["retrack_m"] = 0.0   # 0: never carried, whatever the hovering pen's limits
    assert ex._retrack_limits() == (0.0, ex.RETRACK_RAD)


def test_set_up_again_ends_a_carrys_confirmation(setup, monkeypatch):
    ex, made = setup.ex, []
    monkeypatch.setattr(ex, "_new_page", lambda program, touch, ledger: made.append("afresh"))
    monkeypatch.setattr(ex, "lift_off", lambda what, ledger=None: None)
    ex._retracked = LINE["id"]
    ex._reacquire({"ops": [LINE]}, setup.ledger, "the skin reads deeper", LINE["id"])
    assert made == ["afresh"] and ex._retracked is None


@pytest.mark.parametrize("verdicts, afresh", [(["added"], False), (["held", "held"], True)])
def test_a_carried_page_stands_once_a_hovers_reading_is_taken_on_it(setup, monkeypatch, verdicts, afresh):
    """A resume's carried page (_carry_retained) stands once a hover's wrist reading is taken on it; one no hover
    confirms is set up afresh."""
    ex, pages = setup.ex, []
    program = {"ops": [LINE]}
    ex.clock = _reading_clock(setup.node, dx=0.03)

    def move_sheet(program, ledger, op_id):
        _retracking(setup, monkeypatch)
        ex._retracked, ex._carry_unread, ex._carry_located = "resume", ex.motion["pen"]["mode"] == "hover", False
        ex.tracker.verdicts = list(verdicts)

    monkeypatch.setattr(ex, "refresh_page", move_sheet)
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append(why))
    assert draw_strokes(ex, program, setup.ledger, touch=False) == "complete"
    assert pages == (["no wrist reading of the print confirmed the re-tracked page"] if afresh else [])
    said = any("the wrist reads the print on the re-tracked page: it stands" in e[2] for e in setup.node.events)
    assert said != afresh and (ex._retracked is None) != afresh


def test_a_resume_sets_a_curved_page_kept_without_markers_up_again(setup, monkeypatch):
    """A curved page saved before the overhead's markers were kept has only the overhead's pose to judge it by, whose
    tilt is a plane's over the skin: it is set up again, without waiting on the overhead. One with its markers is kept
    where they still read."""
    ex, program, skin = _curved_executor(setup, monkeypatch)
    setup.node.page_pose_live = True
    ex.stack["page"]["source"] = "constellation"
    page = {"camera_at_setup": np.eye(4).tolist(), "correction": np.eye(4).tolist(), "overhead": np.eye(4).tolist()}
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None: pytest.fail("no view to clear"))
    assert not ex.restore_page(page)
    assert "a curved page kept without the overhead's markers" in setup.node.events[-1][2]
    still, ex._printed = _tile_seen()
    setup.node.marks = [(time.monotonic() + 1.0, still)] * 3
    assert ex.restore_page({**page, "overhead_marks": {str(i): c.tolist() for i, c in still.items()}})


def test_clearing_the_cameras_view_lifts_under_the_snag_guard_then_swings_to_rest_without_it(riding, monkeypatch):
    """At rest the joints lie ~1 deg off REST against their stops, the tip 4.4 mm off its command: the guard, armed
    through the swing, latched there and the run ended (silicone practice, 2026-10-21)."""
    ex, io = riding.ex, riding.io
    ex._snag, ex.camera, order = ex_mod.names.GUARD_SNAG, None, []
    io.q = np.array([0.3, 0.8, 0.6, 0.0, 0.4, 0.0, 0.0])
    monkeypatch.setattr(ex, "lift_off", lambda what, ledger=None: order.append(("lift", ex._snag)))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger=None: order.append(("move", ex._snag)))
    ex.clear_view()
    assert order == [("lift", ex_mod.names.GUARD_SNAG), ("move", ex_mod.names.GUARD_NONE)]
    assert io.writes[-1] == {"guard_mode": ex_mod.names.GUARD_NONE}


def test_a_snag_trip_at_rest_has_no_pen_to_withdraw(riding, monkeypatch):
    ex, io = riding.ex, riding.io
    io.q = np.asarray(XARM.rest) + [0.0, 0.0166, 0.0128, 0.0, 0.0, -0.019, 0.0]
    monkeypatch.setattr(ex, "lift_plan", lambda *a, **k: pytest.fail("no withdraw from rest"))
    assert ex._withdraw("", False) and io.unlatches == 1


def test_a_lift_the_arm_cannot_follow_along_the_normal_goes_along_the_pen(riding, monkeypatch):
    from tatbot_motion.clik import PlanError

    ex, asked = riding.ex, []

    def plan(distance, direction=None):
        asked.append((distance, direction is None))
        if direction is None:
            raise PlanError("the tip trails its reference by 19.43 mm at t=4.01 s")
        return "along the pen"

    monkeypatch.setattr(ex, "lift_plan", plan)
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger=None: asked.append(make()))
    ex.lift("s0114 lift before the dip")
    assert asked == [(MOTION["touch"]["lift_m"], True), (MOTION["touch"]["lift_m"], False), "along the pen"]


def _lifts_planned_up_to(ex, monkeypatch, longest_m):
    """ex.lift_plan as the planner gives it, for lifts no longer than longest_m: a longer one is a PlanError (those
    before landing on 2026-10-21 trailed their reference 19 and 31 mm). Returns the (length, along the page's normal)
    asked, in order."""
    from tatbot_motion.clik import PlanError

    asked, real = [], ex.lift_plan

    def plan(distance, direction=None):
        asked.append((round(distance, 4), direction is None))
        if distance > longest_m + 1e-9:
            raise PlanError("the tip trails its reference by 31.24 mm at t=4.40 s")
        return real(distance, direction)

    monkeypatch.setattr(ex, "lift_plan", plan)
    return asked


def test_a_landing_lift_that_plans_no_way_rises_in_steps_along_the_pen_before_the_sweep(setup, monkeypatch):
    """The lift before landing tries the skin's normal and the pen at its length and at half, then goes up in 5 mm
    steps along the pen, each from the joints the arm measures, until the tip clears; only then the driver lands.
    On 2026-10-21 one lift failed and the landing swept from the skin."""
    ex, io, node = setup.ex, setup.io, setup.node
    _pen_down(monkeypatch)
    ex.camera = np.eye(4)                                                  # the tip on the page
    asked = _lifts_planned_up_to(ex, monkeypatch, ex.LIFT_STEP_M)
    assert ex._land_now() == (True, "landed and idle") and io.lands == 1
    assert asked == [(0.04, True), (0.04, False), (0.02, True), (0.02, False)] + [(0.005, False)] * 8
    assert io.q[2] == pytest.approx(ex.LAND_CLEAR_M) and len(io.executed) == 8
    assert [text for kind, _, text in node.events if kind == "error"] == [
        "lift before landing: the tip trails its reference by 31.24 mm at t=4.40 s"]


def test_a_landing_no_lift_plans_for_holds_the_needles_off_the_sweep_until_a_person_decides(riding, monkeypatch):
    """No lift at all from the skin: the landing's wrist turn would sweep the needles over it, so the arm holds there
    with the machine off and the land says why, as an event too. Every automatic land holds again there (on a5bf49f8c
    `tatbot ros draw`'s own land after the draw was the second land and swept within seconds): a draw's, a Land
    action's. A person's first decide holds too and says why (on 538ada44c it swept from the wrapper's hold, which no
    person had read); their decide at a hold said to them lands from it, so the arm is never stuck."""
    ex, io, node = riding.ex, riding.io, riding.node
    _pen_down(monkeypatch)
    ex.camera, io.q = np.eye(4), np.array([0.01, 0.0, 0.002, 0.0, 0.0, 0.0, 0.0])
    ex.machine.set(True)
    _lifts_planned_up_to(ex, monkeypatch, 0.0)
    with pytest.raises(ex_mod.Landed, match="not landing: no lift off the skin plans from here"):
        ex.land()                                                        # a draw's: a wait's timeout, a tool change
    assert io.lands == 0 and io.executed == [] and not ex.machine.on
    ok, why = ex.decide(rules.LAND)                                      # the Land action `tatbot ros draw` sends after
    assert not ok and why.startswith("not landing: no lift off the skin plans from here (the tip trails")
    assert "decide land" in why and io.lands == 0 and node.events[-1] == ("error", "", why)
    assert not ex._land_now()[0] and io.lands == 0                       # ros down, a set-up's: still held
    ok, why = ex.decide(rules.LAND, asked=True)                          # the station's stop: said to the person
    assert not ok and why.endswith("decide land` again lands from here") and io.lands == 0
    assert not ex.decide(rules.LAND)[0] and io.lands == 0                # an automatic land between: still said
    assert ex.decide(rules.LAND, asked=True) == (True, "landed and idle") and io.lands == 1
    assert [text for kind, _, text in node.events if "as a person decided" in text] == [
        "landing from the hold as a person decided: no lift planned off the skin"]


def test_the_land_action_never_lands_from_a_hold_and_the_decide_service_does(riding, monkeypatch):
    """`tatbot ros draw` ends with the Land action, as `ros down` and a set-up do: an automatic land. A person lands
    through the Decide service (`tatbot ros decide land`, the station's land after a tap on its screen)."""
    from tatbot_interfaces.srv import Decide
    from tatbot_session.node import SessionNode

    ex, io = riding.ex, riding.io
    _pen_down(monkeypatch)
    ex.camera, io.q = np.eye(4), np.array([0.01, 0.0, 0.002, 0.0, 0.0, 0.0, 0.0])
    _lifts_planned_up_to(ex, monkeypatch, 0.0)
    gate = GoalGate(ex)
    gate.stack["safety"] = STACK["safety"]
    handle = SimpleNamespace(request=SimpleNamespace(arms=["xarm"], clear_of_skin=False),
                             publish_feedback=lambda feedback: None, succeed=lambda: None)
    for _ in range(2):
        assert list(MethodType(SessionNode._land, gate)(handle).landed) == [False] and io.lands == 0
    for accepted in (False, True):   # a person's first is said the hold; their next lands
        response = MethodType(SessionNode._decide, gate)(Decide.Request(arm="xarm", decision=Decide.Request.LAND),
                                                         Decide.Response())
        assert response.accepted == accepted and io.lands == int(accepted)


def test_a_person_s_first_land_holds_and_a_hold_the_arm_moved_from_is_said_again(riding, monkeypatch):
    """A person's decide lands from a hold only once it was said there: their first holds and says why, and an arm
    moved since (or a goal run since) holds and says it again."""
    ex, io = riding.ex, riding.io
    _pen_down(monkeypatch)
    ex.camera, io.q = np.eye(4), np.array([0.01, 0.0, 0.002, 0.0, 0.0, 0.0, 0.0])
    _lifts_planned_up_to(ex, monkeypatch, 0.0)
    assert not ex.decide(rules.LAND, asked=True)[0] and io.lands == 0
    io.q[3] += 0.02
    assert not ex.decide(rules.LAND, asked=True)[0] and io.lands == 0
    assert ex.begin_goal()
    ex.end_goal()
    assert not ex.decide(rules.LAND, asked=True)[0] and io.lands == 0
    assert ex.decide(rules.LAND, asked=True)[0] and io.lands == 1


def test_a_landing_step_that_fails_after_it_planned_steps_again_and_holds_short_of_twice_the_near_scrape(
        setup, monkeypatch):
    """A step that planned but failed or latched (not on the snag guard) is planned again from the measured joints, as
    one that did not plan; the landing never sweeps from where it stopped. A tip left under LAND_HOLD_M holds: on
    2026-10-13 the sweep from the 10 mm standoff nearly scraped the needles across the skin."""
    ex, io = setup.ex, setup.io
    _pen_down(monkeypatch)
    ex.camera = np.eye(4)
    _lifts_planned_up_to(ex, monkeypatch, ex.LIFT_STEP_M)
    io.script = [("ok", 1, {}, None), ("failed", 0, {}, None), ("latched", 0, {"latched": 1.0, "latch_reason": 1.0}, None)]
    assert ex._land_now() == (True, "landed and idle")
    assert io.q[2] == pytest.approx(ex.LAND_CLEAR_M) and io.unlatches == 1 and len(io.executed) == 10
    io.q, io.safety["landed"] = np.zeros(7), 0.0
    io.script = [("ok", 1, {}, None), ("ok", 1, {}, None)] + [("failed", 0, {}, None)] * 9
    ok, why = ex._land_now()
    assert not ok and why.startswith("not landing") and io.q[2] == pytest.approx(0.010) and io.lands == 1


def test_a_snag_held_needle_s_landing_lift_goes_on_at_half_and_in_steps_under_the_guard_then_clear_of_the_skin(
        riding, monkeypatch):
    """The needle out a standoff along the pen, then on along the skin's normal to LAND_CLEAR_M like any landing,
    under the guard throughout: on 538ada44c the sweep began from the standoff, where it nearly scraped (2026-10-13)."""
    ex, io = riding.ex, riding.io
    _pen_down(monkeypatch)
    ex.camera, ex.pen = np.eye(4), tatbot_motion.pen_down(RIDE, PEN)
    io.safety.update(SNAG)
    asked = _lifts_planned_up_to(ex, monkeypatch, 0.005)
    assert ex._land_now() == (True, "landed and idle") and io.unlatches == 1
    assert asked == ([(0.01, False), (0.005, False), (0.005, False), (0.03, True), (0.03, False), (0.015, True),
                      (0.015, False)] + [(0.005, False)] * 6) and io.q[2] == pytest.approx(ex.LAND_CLEAR_M)
    assert io.writes == [{"guard_mode": 3}, {"guard_mode": 0}]          # armed through all, off for the landing


def test_the_land_after_a_snag_hold_withdraws_along_the_pen_under_the_guard_again(riding, monkeypatch):
    """A snag-tripped needle no lift planned for holds; the draw then disarms the guard and its latch is gone, yet the
    next land still withdraws the needle a standoff along the pen under the guard (2026-10-08), not 40 mm along the
    skin's normal unguarded."""
    ex, io = riding.ex, riding.io
    _pen_down(monkeypatch)
    ex.camera, ex.pen, io.q = np.eye(4), tatbot_motion.pen_down(RIDE, PEN), np.array(IN_SKIN, float)
    io.safety.update(SNAG)
    _lifts_planned_up_to(ex, monkeypatch, 0.0)
    assert not ex._land_now()[0] and io.writes == [{"guard_mode": 3}]
    ex.snag_guard(False)                                                 # the draw's end
    monkeypatch.delattr(ex, "lift_plan")
    asked = _lifts_planned_up_to(ex, monkeypatch, 1.0)
    assert ex._land_now() == (True, "landed and idle") and asked == [(0.01, False), (0.0305, True)]
    assert io.writes == [{"guard_mode": 3}, {"guard_mode": 0}, {"guard_mode": 3}, {"guard_mode": 0}]


def test_a_landing_no_lift_plans_for_after_gauge_holds_holds_too(setup, monkeypatch):
    """The gauge holds' hop (_hop_from) and a refused landing (_land_hold) keep their own state: one attribute held
    both, so after a set-up's holds (every tattoo's) the landing's hold check failed on the hop's tuple and the
    landing swept from the skin anyway."""
    ex, io = setup.ex, setup.io
    _pen_down(monkeypatch)
    _hop_executor(setup, monkeypatch)
    ex._hold_travel(0, _stand(0.0, 0.010))
    io.q = np.array([0.0, 0.0, 0.002, 0.0, 0.0, 0.0, 0.0])                 # the tip 2 mm over the skin
    _lifts_planned_up_to(ex, monkeypatch, 0.0)
    ok, why = ex._land_now()
    assert not ok and why.startswith("not landing: no lift off the skin plans from here") and io.lands == 0
    assert not [text for kind, _, text in setup.node.events if "inhomogeneous" in text]


@pytest.mark.parametrize("case", ["snag", "latch", "high"])
def test_a_latch_the_driver_keeps_holds_a_landing_that_would_sweep_from_near_the_skin(riding, monkeypatch, case):
    """The driver lands from its latch but refuses the unlatch a lift needs once the arm stands 0.05 rad off the latched
    pose, as when the work drags a snag-held needle: 538ada44c landed from there and swept the work along. It holds as
    when no lift plans; a tip LAND_HOLD_M over the skin lands, as any landing does."""
    ex, io = riding.ex, riding.io
    _pen_down(monkeypatch)
    ex.camera, ex.pen = np.eye(4), tatbot_motion.pen_down(RIDE, PEN)
    io.q = np.array(IN_SKIN, float) if case == "snag" else np.array([0.0121, 0.0, 0.002, 0, 0, 0, 0], float)
    io.q[2] += 0.028 if case == "high" else 0.0
    io.safety.update(SNAG if case == "snag" else {"latched": 1.0, "latch_reason": 1.0})
    monkeypatch.setattr(io, "unlatch", lambda: (False, "the driver kept the latch (unlatch refused: command steps from "
                                                       "the held pose)"))
    ok, why = ex._land_now()
    assert (ok, io.lands) == (True, 1) if case == "high" else (
        not ok and "the driver kept the latch" in why and io.lands == 0 and io.executed == [])
    if case != "high":
        assert not ex.decide(rules.LAND, asked=True)[0] and io.lands == 0    # said to a person first
        assert ex.decide(rules.LAND, asked=True)[0] and io.lands == 1        # then it lands as they decided


def test_a_draw_whose_landing_was_refused_ends_not_landed_and_held(riding, monkeypatch):
    """The run's outcome said "landed (not landing: ...)" for an arm left holding over the skin."""
    from tatbot_session import drawrun

    ex, io = riding.ex, riding.io
    _pen_down(monkeypatch)
    ex.camera, io.q = np.eye(4), np.array([0.01, 0.0, 0.002, 0.0, 0.0, 0.0, 0.0])
    _lifts_planned_up_to(ex, monkeypatch, 0.0)
    monkeypatch.setattr(ex, "draw", lambda program, ledger, **kw: ex.land())
    out = drawrun.draw(ex, {}, riding.ledger, from_op="", touch=False)
    assert out.startswith("not landed, held (not landing: no lift off the skin plans from here") and io.lands == 0
    io.q[2] = 0.05
    assert drawrun.draw(ex, {}, riding.ledger, from_op="", touch=False) == "landed (landed and idle)"


def test_a_stack_that_knows_no_page_holds_a_pen_it_withdrew_short_of_withdraw_m(setup, monkeypatch):
    """With no page known the pen comes out approach.withdraw_m along its axis, the tip having sagged 9-13 mm into the
    skin (2026-10-08): 538ada44c landed once a standoff of it was out. A withdraw left short holds."""
    ex, io = setup.ex, setup.io
    assert ex.camera is None
    _lifts_planned_up_to(ex, monkeypatch, ex.LIFT_STEP_M)
    io.script = [("ok", 1, {}, None)] * 2 + [("failed", 0, {}, None)] * 8
    ok, why = ex._land_now()
    assert not ok and why.startswith("not landing") and io.lands == 0 and len(io.executed) == 10


@pytest.mark.parametrize("where", ["over", "high", "beside", "far", "unknown"])
def test_a_stack_that_knows_no_page_withdraws_and_holds_only_a_tip_the_cameras_page_puts_near_the_skin(
        setup, monkeypatch, where):
    """2026-10-21 joint_3 bench: a stack restarted for a tuning knew no page; the tip stood 0.51 m over the skin and
    0.25 m beside the print, the pen pointing up and out, and the 30 mm withdraw along it needed joint_1 past its stop:
    the landing held as if the needles were in the skin. The cameras' page, measured within page.max_lost_s, says
    where the skin is: off the print and LAND_CLEAR_M round it, or that far over it, the arm lands as it stands. Over
    the print the withdraw stands, and one left short holds under LAND_HOLD_M; with no page at all, as before."""
    ex, io, node = setup.ex, setup.io, setup.node
    _pen_down(monkeypatch)
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "size_m": [0.045, 0.063]}}
    tip = {"over": [0.01, 0.02, -0.005], "high": [0.01, 0.02, 0.025], "beside": [0.0, 0.075, 0.002],
           "far": [-0.24, -0.11, 0.51], "unknown": [-0.24, -0.11, 0.51]}[where]
    io.q = np.array([*tip, 0.0, 0.0, 0.0, 0.0])                          # away from rest
    node.camera = None if where == "unknown" else node.camera
    asked = _lifts_planned_up_to(ex, monkeypatch, 0.0)                  # no lift plans: joint_1 on its stop
    ok, why = ex._land_now()
    held = where in ("over", "unknown")
    assert ex.camera is None and (ok, io.lands, bool(asked)) == ((False, 0, True) if held else
                                                                (True, 1, where == "high"))
    assert why.startswith("not landing: no lift off the skin plans") if held else why == "landed and idle"


@pytest.mark.parametrize("y, lands", [(0.02, False), (0.075, True)])
def test_a_landing_beside_the_print_neither_lifts_along_its_normal_nor_holds(setup, monkeypatch, y, lands):
    """The page in use's plane runs on past the print: a tip beside it under LAND_CLEAR_M lifted along its normal and,
    no lift planning, held as if over the skin. Off the print and LAND_CLEAR_M round it the arm lands as it stands;
    over it the lift and the hold stand."""
    ex, io = setup.ex, setup.io
    _pen_down(monkeypatch)
    ex.camera = np.eye(4)
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "size_m": [0.045, 0.063]}}
    io.q = np.array([0.0, y, 0.005, 0.0, 0.0, 0.0, 0.0])
    asked = _lifts_planned_up_to(ex, monkeypatch, 0.0)
    ok, why = ex._land_now()
    assert (ok, io.lands, bool(asked)) == ((True, 1, False) if lands else (False, 0, True))


def test_a_fresh_run_seeds_its_blind_search_from_the_newest_earlier_run_of_its_print(setup, monkeypatch, tmp_path):
    """2026-10-21: after a stack restart a fresh run on a 2x2 forearm piece the overhead cannot read had no page to aim
    the wrist at and waited page.wait_s to refuse. The newest earlier run's placed page of the same print, under
    SEED_MAX_AGE_S, seeds it, whatever cartridge placed it (2026-11-10: the red's 7RL after the black's 3RL, on a
    print the black inked past the overhead's reading); another print's, an older one, or this run's own does not."""
    import copy
    import os

    ex = setup.ex
    ex.stack = copy.deepcopy(STACK)
    ex.stack["page"]["pattern_id"] = "page-a"
    workspace = {"tool": "lutin-3rl-bugpin"}
    monkeypatch.setattr(ex, "workspace", lambda: workspace)

    def run(name, pattern, age_s, placed_with=workspace):
        d = tmp_path / "ros-draw" / name
        d.mkdir(parents=True)
        page = {"id": name, "pattern_id": pattern, "camera_at_setup": np.eye(4).tolist(),
                "correction": np.eye(4).tolist(), "holds": {"used": True}}
        (d / "ledger.jsonl").write_text(json.dumps({"arm": "xarm", "event": "page", "workspace": placed_with,
                                                    "page": page}) + "\n")
        t = os.path.getmtime(d / "ledger.jsonl") - age_s
        os.utime(d / "ledger.jsonl", (t, t))

    run("old-same", "page-a", ex.SEED_MAX_AGE_S + 60)
    run("new-other", "page-b", 10)
    run("mid-same", "page-a", 600)
    ex.run_dir = tmp_path / "ros-draw" / "this"
    ex.run_dir.mkdir()
    assert ex._seed_page()["id"] == "mid-same"
    run("newer-other-cartridge", "page-a", 300, placed_with={"tool": "lutin-7rl"})
    assert ex._seed_page()["id"] == "newer-other-cartridge"
    ex.stack["page"]["pattern_id"] = "page-c"
    assert ex._seed_page() is None
    ex.run_dir = None
    assert ex._seed_page() is None


# --- a surface source's freshness (ports.SurfaceSource): the skin's rise since a plan's surface ---------------

class _Skin:
    """A surface source's surface: the page's plane, risen by `rise(point)` metres along its normal."""

    def __init__(self, rise=lambda p: 0.0):
        self.rise = rise

    def lift(self, uv, offset_m=0.0):
        uv = np.atleast_2d(np.asarray(uv, float))
        z = np.array([self.rise(p) for p in uv]) + offset_m
        return np.column_stack([uv, z]), np.tile([0.0, 0.0, 1.0], (len(uv), 1))


def _on_a_source(riding, monkeypatch, fresh):
    """The executor with a pre-plan of LINE made on a level skin, and a surface source that now reads `fresh`."""
    import dataclasses
    from concurrent.futures import Future

    ex = riding.ex
    ex.pen, ex.resource = tatbot_motion.pen_down(RIDE, PEN), {"id": "fitted", "dip": None, "tool": {}}
    ex.trims["fitted"], ex._ride = 0.0, ("s0000", 0.0005)
    pre, done = _approach_plan(LINE), Future()
    done.set_result((None, pre))
    ex._preplan = ("s0000", done, True, None, dataclasses.replace(ex.pen, height_m=ex.pen.height_m + 0.0005))
    ex.surface_source, ex._planned_on = SimpleNamespace(snapshot=lambda op=None: fresh), {LINE["id"]: _Skin()}
    monkeypatch.setattr(ex, "lift_at_end", lambda *a, **k: True)
    planned_again = []
    monkeypatch.setattr(ex, "plan", lambda *a, **k: planned_again.append(a) or line_traj(LINE))
    return ex, pre, planned_again


@pytest.mark.parametrize("rise_mm, bend_mm, sent_as_planned", [(0.0, 0.0, True), (0.4, 0.0, True), (-0.4, 0.0, True),
                                                               (0.4, 0.2, True), (0.4, 0.8, False), (4.5, 0.0, False)])
def test_a_preplan_on_a_surface_source_is_sent_by_its_skins_rise_since_and_planned_again_when_the_skin_changed_shape(
        riding, monkeypatch, rise_mm, bend_mm, sent_as_planned):
    """The simulator's tracked runs (2026-11-12): a pre-plan takes its surface while the stroke before it draws, and
    its stroke missed a moving skin by the skin's move since. At dispatch the source's newest skin is read over the
    stroke's points: its mean rise goes out with the pre-plan as the ride's fold does, and a skin whose shape changed
    past page.surface.source_replan_m (0.3 mm), or risen past the trim's limit, is planned again."""
    end = np.asarray(LINE["points_m"], float)[-1, :2]
    fresh = _Skin(lambda p: (rise_mm + bend_mm * (float(np.linalg.norm(p - end)) < 1e-9)) * 1e-3)
    ex, pre, planned_again = _on_a_source(riding, monkeypatch, fresh)
    mean = (rise_mm + bend_mm / len(LINE["points_m"])) * 1e-3
    traj, sent = ex.dispatch_plan({"ops": [LINE]}, LINE, 0.0)
    assert (traj is pre and not planned_again) == sent_as_planned
    if sent_as_planned:
        k = int(np.flatnonzero(pre.phase == 5)[0])
        assert ex._rise == pytest.approx(mean) and ex._fold == 0.0
        assert sent.tip[k, 2] - pre.tip[k, 2] == pytest.approx(mean)       # the needles go down on the risen skin
        assert sent.info["trim"].settled_s() <= float(pre.t[k])
    else:
        assert any("since the pre-plan" in t for _, _, t in riding.node.events)


def test_a_stroke_goal_follows_its_surface_sources_skin_and_a_plan_keeps_its_surface_when_told_to(riding, monkeypatch):
    fresh = _Skin()
    ex, pre, _ = _on_a_source(riding, monkeypatch, fresh)
    _, sent = ex.dispatch_plan({"ops": [LINE]}, LINE, 0.0)
    fresh.rise = lambda p: 0.0004
    ex._follow_surface(LINE, 0.0)
    assert ex._rise == pytest.approx(0.0004)
    target = ex._retarget(pre)(1.0, sent)                       # the trim's retarget eases the running goal to it
    assert target is not None and target.info["trim"].end_m == pytest.approx(0.0004)
    fresh.rise = lambda p: 0.00043
    ex._follow_surface(LINE, 0.0)
    assert ex._rise == pytest.approx(0.0004)                    # under FOLLOW_STEP_M: the estimate's own scatter
    fresh.rise = lambda p: 0.0100
    ex._follow_surface(LINE, 0.0)
    assert ex._rise == pytest.approx(float(RIDE["pen"]["trim"]["limit_m"]))   # never past the trim's limit
    for mode, rise in (("dispatch", 0.0005), ("off", None)):
        monkeypatch.setitem(ex.stack["page"], "surface", {**(ex.stack["page"].get("surface") or {}),
                                                          "source_follow": mode})
        ex._rise, fresh.rise = 0.0, lambda p: 0.0005
        ex._follow_surface(LINE, 0.0)
        assert ex._rise == 0.0                                  # dispatch and off: a running goal is left as sent
        got = ex._risen(LINE)
        assert (got is None) if rise is None else np.allclose(got, rise)


def test_write_frames_stamps_sim_clock(riding, tmp_path):
    """`_write_frames(..., utc=...)` sets the `.npz` mtime so `Tracker._seed(since)` sees holds stamped on a simulator
    clock."""
    ex = riding.ex

    color = np.zeros((16, 16, 3), np.uint8)
    depth = np.zeros((16, 16), np.uint16)
    utc = 1_800_000_123.5
    ex._write_frames(tmp_path, "gauge-c0", [color], [depth], np.zeros(7), {"serial": "sim"}, False, utc)
    npz = tmp_path / "gauge-c0.npz"
    assert npz.is_file()
    assert abs(npz.stat().st_mtime - utc) < 1e-2


def test_sensing_property_caches_no_sensing_for_an_arm_without_wrist_cameras(setup, monkeypatch):
    """ArmExecutor.sensing must pass self.arm to gauge.wrist so an arm without wrist cameras caches NoSensing."""
    from tatbot_session import gauge

    ex = setup.ex
    ex._sensing, ex._stack_sensing = None, None
    ex.stack["hardware"] = "real"
    ex.stack["sensing"] = {"wrist": "auto"}
    monkeypatch.setattr(gauge, "_carries_wrist_cameras", lambda arm: False)
    calls = 0
    real_sensing = gauge.sensing

    def counted(stack, executor):
        nonlocal calls
        calls += 1
        return real_sensing(stack, executor)

    monkeypatch.setattr(gauge, "sensing", counted)
    first = ex.sensing
    second = ex.sensing
    assert first.wrist == "none"
    assert second is first
    assert calls == 1


def test_executor_joins_hovers_and_draws_at_the_corrected_resume_vertex(tmp_path):
    from tatbot_motion import Kinematics, PenDown, plan

    page = np.eye(4)
    page[:3, 3] = [.4, 0., .15]
    kin = Kinematics.from_repo(arm="xarm")
    ex = ex_mod.ArmExecutor(FakeNode(page), FakeIO(), kin, tatbot_motion.load_motion(), STACK, tmp_path)
    ex.camera, ex.pen = page, PenDown(plan.HOVER, 0., 0.)
    op = {**LINE, "points_m": [[0., 0.], [.010, 0.], [.020, 0.]]}
    corrected = [[0., 0.], [.014, .002], [.020, 0.]]
    snap = SimpleNamespace(corrected=lambda op: ({**op, "points_m": corrected}, None))
    ex.tracker = SimpleNamespace(correcting=True, snapshot=lambda: snap)
    target = page.copy()
    target[:3, 3] += [*corrected[1], 0.]
    target[:3, :3] = plan.pen_rotation(page, kin.fk(REST)[:3, :3])
    ex.io.q = kin.solve(target, REST)
    assert ex._joins(op, .010)
    hover = ex.plan_hover(op, ex.io.q, snap, from_arc=.010)
    np.testing.assert_allclose(hover.tip[-1], target[:3, 3] + page[:3, 2] * ex.motion["approach"]["standoff_m"],
                               atol=1e-5)
    draw = ex.plan({"draw_ends": "stop"}, op, .010, True, ex.io.q, snap=snap)
    assert draw.info["joined"]
    assert draw.info["stroke_m"] == pytest.approx(np.linalg.norm(np.subtract(corrected[2], corrected[1])))


def test_corrected_ride_chain_starts_at_the_resumed_design_vertex(setup, monkeypatch):
    pts = [[0., 0.], [.010, 0.], [.020, .010]]
    corrected = [[0., 0.], [.013, .001], [.020, .010]]
    snap = SimpleNamespace(corrected=lambda op: ({**op, "points_m": corrected}, None))
    monkeypatch.setattr(setup.ex, "_snap", lambda op: snap)
    _, path = setup.ex._chain({"ops": [{**LINE, "points_m": pts}]}, 0, .010)
    np.testing.assert_allclose(path[0], corrected[1], atol=1e-12)


def test_closed_stroke_closing_segment_used_by_print_under_hold_due_hover_and_chain(setup, monkeypatch):
    """Closed strokes return to their first point: _print_under, _hold_due, _hover_stop and _chain must include it."""
    ex = setup.ex
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    square = {"id": "sq", "op": "stroke", "closed": True,
              "points_m": [[0.0, 0.0], [0.02, 0.0], [0.02, 0.02], [0.0, 0.02]]}

    # On the closing edge midpoint (0, 0.01), which is 10 mm from the open 3-sided polyline
    read = SimpleNamespace(accepted=False, found=True, tip_xy=np.array([0.0, 0.01]))
    assert ex._print_under(square, read) is True

    # Resuming at arc 0.070 (midpoint of closing edge (0, 0.01)) with a hold only at (0, 0.02) > HOLD_SHARE_M away
    monkeypatch.setattr(ex, "_curved", lambda: True)
    monkeypatch.setattr(ex, "_joins", lambda op, from_arc: False)
    ex.page_record["touches"] = [{"xy": [0.0, 0.02]}]
    ex.HOLD_SHARE_M = 0.005
    assert ex._hold_due(square, 0.07) is True

    # _chain from arc 0.0 includes points along the closing edge (x == 0, 0.005 <= y <= 0.015)
    _, dense = ex._chain({"ops": [square]}, 0, 0.0)
    assert np.min(np.linalg.norm(dense - np.array([0.0, 0.01]), axis=1)) < 0.001

    # _hover_stop at arc 0.07 passes the closing edge midpoint (0, 0.01) as plan_xy, not the clamped last vertex
    seen = []
    ex.tracker = StubTracker([0.0, 0.0])
    monkeypatch.setattr(ex, "_hover_on", lambda: True)
    monkeypatch.setattr(ex, "_pre_travel", lambda op: None)
    monkeypatch.setattr(ex, "_measure_over", lambda op, name, plan_xy, *a, **k: seen.append(np.array(plan_xy)) or "added")
    monkeypatch.setattr(ex, "_follow_filter", lambda *a, **k: False)
    monkeypatch.setattr(ex, "_set_up_over", lambda *a, **k: False)
    ex._hover_stop({"ops": [square]}, square, 0.07, setup.ledger, 0)
    assert len(seen) == 1 and np.allclose(seen[0], [0.0, 0.01])


def test_hover2_after_stroke_hold_travels_to_second_view_instead_of_reusing_start(setup, monkeypatch):
    """After _stroke_hold sets _held_for, a second-view measurement (-hover2) must travel to the shifted view
    rather than skipping travel because _second_view preserves op['id']."""
    ex = setup.ex
    ex.stack["page"]["track"] = {"mode": "correct", "hover_stop": True, "second_view_m": 0.005, "stop_m": 0.005}
    op = _stroke_at("s0003", 0.010, 0.0)
    moved_ops, measured = [], []

    class Field:
        samples = [1]

        def jump(self):
            return 0.008

    tracker = SimpleNamespace(
        correcting=True, rigid=None, field=Field(),
        snapshot=lambda: None,
        at_hover=lambda name, op_id, plan_xy: measured.append((name, np.asarray(plan_xy, float).copy())) or "added",
        hover_begins=lambda: None,   # the look from the second view is this hover's first view
    )
    ex.tracker = tracker
    monkeypatch.setattr(ex, "_hover_on", lambda: True)
    monkeypatch.setattr(ex, "_pre_travel", lambda o: None)
    monkeypatch.setattr(ex, "_follow_filter", lambda program, ledger, op_id: True)
    monkeypatch.setattr(ex, "_rehover", lambda *a, **k: None)
    monkeypatch.setattr(ex, "plan_hover", lambda o, *a, **k: moved_ops.append(np.asarray(o["points_m"], float)[0].copy()) or "plan")
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())

    ex._held_for = op["id"]
    ex._hover_stop({"ops": [op]}, op, 0.0, setup.ledger, 0)
    assert len(moved_ops) == 1 and np.allclose(moved_ops[0], [0.005, 0.0])
    assert len(measured) == 1 and measured[0][0] == "s0003-hover2" and np.allclose(measured[0][1], [0.005, 0.0])
    assert ex._held_for == ""


def test_setup_page_clears_stale_lone_holds_held_for_and_carry_state(setup, monkeypatch):
    """A fresh setup_page must clear per-page state (_lone_holds, _held_for, _carry_unread, _carry_located)
    so a fresh page neither drops gauge-0 from seeding nor treats a skin rise as a carry error."""
    ex = setup.ex
    ex._lone_holds = {"gauge-0", "gauge-2"}
    ex._held_for = "s0001"
    ex._retracked = "previous stroke"
    ex._carry_unread = True
    ex._carry_located = True

    ex.setup_page({"ops": [LINE]}, False, setup.ledger)
    reacquired, raised = [], []
    monkeypatch.setattr(ex, "_reacquire", lambda *a, **k: reacquired.append(a))
    assert not ex._retrack_unread({"ops": [LINE]}, LINE, "held", setup.ledger)
    assert ex._lone_holds == set()
    assert ex._held_for == ""
    assert ex._carry_unread is False
    assert ex._carry_located is False

    # Confirm the consequence: a 4 mm skin rise on the fresh page triggers reacquire, not _raise_carried
    base = ex.used()
    pts = _level_ring(.004) @ base[:3, :3].T + base[:3, 3]
    ex.tracker = SimpleNamespace(skin=pts, wide=[])
    monkeypatch.setattr(ex, "_curved", lambda: True)
    monkeypatch.setattr(ex, "_raise_carried", lambda *a, **k: raised.append(a))
    monkeypatch.setattr(ex, "_skin_tilted", lambda skin: None)
    monkeypatch.setattr(ex, "surface", lambda: _level_surface(base))
    assert ex._skin_watch({"ops": [LINE]}, LINE, 0, setup.ledger) is True
    assert len(reacquired) == 1 and not raised


def _fitted_edge_ring(name: str):
    from tatbot_motion.surface import HeightField, PageSurface

    with np.load(Path(__file__).with_name("fitted_edge_rings.npz"), allow_pickle=False) as data:
        field = HeightField(tuple(float(v) for v in data[f"{name}_extent"]), data[f"{name}_coeffs"],
                            float(data[f"{name}_stiffness"]))
        return PageSurface(data[f"{name}_used"], field), data[f"{name}_ring"]


def _synthetic_edge_frame(height: float, shift: float, angle: float = np.pi, centre=(0.016, 0.0)):
    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import gauge

    field = HeightField((-0.020, -0.036, 0.017, 0.001), np.full((4, 4), height))
    surface = PageSurface(np.eye(4), field)
    theta = np.linspace(-angle, angle, 200, endpoint=False)
    xy = np.column_stack([0.014 * np.cos(theta), 0.014 * np.sin(theta)]) + centre
    ring = np.column_stack([xy, np.full(200, height + shift)])
    frame = gauge.Frame(None, np.array([*centre, height + shift]), np.array([0.0, 0.0, 1.0]), 0.0, ring)
    tcp = np.eye(4)
    tcp[:3, 3] = [*centre, height]
    job = {"surface": surface, "cal": {"tip_cam_m": tcp[:3, 3]}, "used": np.eye(4),
           "move_tcp": tcp, "base_from_camera": np.eye(4)}
    inside = int(np.all((xy >= field.extent[:2]) & (xy <= field.extent[2:]), axis=1).sum())
    return job, frame, inside


def _edge_looks(setup, monkeypatch, surface, ring):
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    op = _stroke_at("edge", 0.016, 0.)
    program = {"ops": [op]}
    ex.stack["page"]["track"] = {"look_m": 0.015}
    ex.tracker = SimpleNamespace(cam=object(), correcting=False, skin=ring, skin_here=lambda: ring, wide=[])
    monkeypatch.setattr(ex, "surface", lambda: surface)
    monkeypatch.setattr(ex, "used", lambda: surface.base)
    monkeypatch.setattr(ex, "move", lambda *args: None)
    stops = []
    monkeypatch.setattr(ex, "_reacquire", lambda *args: stops.append(args[2]))
    ex._look_over(program, op, 0., setup.ledger)
    high = bool(stops)
    stops.clear()
    low = ex._skin_watch(program, op, 0, setup.ledger)
    assert low == bool(stops)
    return ex, high, low


@pytest.mark.parametrize("rise, angle", [(3.10, 4), (-5.60, -4), (5., 14), (-6., -14)])
def test_asymmetric_ring_stops_at_both_looks(setup, monkeypatch, rise, angle):
    job, frame, inside = _synthetic_edge_frame(0.0001, rise / 1000.)
    ring = frame.patch.copy()
    ring[:, 2] += (ring[:, :2] - [0.016, 0.]) @ np.full(2, 1 / np.sqrt(2)) * np.tan(np.radians(angle))
    assert inside == 55
    ex, high, low = _edge_looks(setup, monkeypatch, job["surface"], ring)
    assert high and low
    assert ex._skins[0][2] == pytest.approx(ex_mod.curved.skin_gap(job["surface"], ring))


@pytest.mark.parametrize("name, high, low, supported", [
    ("low_rise_a", True, True, False), ("low_rise_b", True, True, False), ("low_rise_c", True, True, False),
    ("low_fall", True, True, True), ("low_still_supported", False, False, True),
    ("low_still_unsupported", True, False, False), ("high_still_supported", False, False, True),
    ("high_still_unsupported", True, False, False),
])
def test_saved_edge_ring_stop_and_ride_evidence(setup, monkeypatch, name, high, low, supported):
    ex, high_stop, low_stop = _edge_looks(setup, monkeypatch, *_fitted_edge_ring(name))
    assert (high_stop, low_stop) == (high, low) and bool(ex._skins) == supported


@pytest.mark.parametrize("plane_mm, rise_mm, stop", [(0, 0, False), (-4, 0, False), (4, 5, True), (-4, -6, True)])
def test_stopped_looks_preserve_both_votes_when_the_plane_shifts(setup, monkeypatch, plane_mm, rise_mm, stop):
    from tatbot_motion.surface import HeightField, PageSurface

    surf, ring = _fitted_edge_ring("low_still_supported")
    base = surf.base.copy()
    normal = base[:3, 2]
    base[:3, 3] += plane_mm / 1000. * normal
    shifted = PageSurface(base, HeightField(surf.height.extent, surf.height.coeffs - plane_mm / 1000.))
    _, high, low = _edge_looks(setup, monkeypatch, shifted, ring + rise_mm / 1000. * normal)
    assert (high, low) == (stop, stop)


def test_unsupported_hover_expires_carry_and_supplies_no_trim_or_hover_skip(setup, monkeypatch):
    job, frame, inside = _synthetic_edge_frame(0.0001, 0.001, 0.8 * np.pi)
    assert inside == 41
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.tracker = StubTracker([0., 0.])
    ex.tracker.skin, ex.tracker.wide = frame.patch, []
    op = _stroke_at("edge", 0.016, 0.)
    program = {"ops": [LINE, op]}
    ex.stack["page"]["track"] = {"mode": "correct", "hover_stop": True, "hover_every_s": 30.}
    ex.page_record["touches"] = [{"xy": [0.016, 0.]}]
    ex._carry_unread, ex._hover_at = True, ex.clock.now()
    monkeypatch.setattr(ex, "surface", lambda: job["surface"])
    monkeypatch.setattr(ex, "_overhead_vouches", lambda *a: True)
    caps, stops = [], []
    monkeypatch.setattr(ex, "_cap_for", lambda read: caps.append(read) or -0.0025)
    monkeypatch.setattr(ex, "_reacquire", lambda *args: stops.append(args[2]))
    assert ex._measured_lately(program, op, 1, 0.)
    since = ex._unseen_since()
    assert not ex._skin_watch(program, op, 1, setup.ledger)
    assert ex._unseen_since() >= since
    assert not ex._carry_unread and not ex._skins and caps == [[]]
    assert not ex._measured_lately(program, op, 1, 0.)
    _, later, inside = _synthetic_edge_frame(0.0001, 0.005, centre=(0., -0.017))
    assert inside == 200
    ex.tracker.skin = later.patch
    assert ex._skin_watch(program, op, 1, setup.ledger) and len(stops) == 1
    assert ex.used()[2, 3] == pytest.approx(0.)


@pytest.mark.parametrize("first, second", [((0., .0022), (0., -.006)), ((.0022, 0.), (.004, 0.))])
def test_either_high_gap_can_require_confirmation_and_stop_it(setup, monkeypatch, first, second):
    job, frame, _ = _synthetic_edge_frame(0., 0.)
    surface = job["surface"]
    xy = frame.patch[:, :2]
    inside = np.all((xy >= surface.height.extent[:2]) & (xy <= surface.height.extent[2:]), axis=1)
    rings = iter(np.column_stack([xy, np.where(inside, fitted, whole)]) for fitted, whole in (first, second))
    ex, waits = setup.ex, []
    ex.machine = Switch()
    ex.tracker = SimpleNamespace(skin_here=lambda: next(rings))
    monkeypatch.setattr(ex, "surface", lambda: surface)
    monkeypatch.setattr(ex.clock, "sleep", lambda dt: waits.append((dt, ex.machine.is_off())))
    cfg = ex_mod.curved.config(ex.stack)["rigid"]
    gap, why = ex._look_skin(cfg)
    assert not why and gap == pytest.approx(next(x for x in second if x)) and waits == [(ex.LOOK_CONFIRM_S, True)]


def test_whole_ring_stop_vetoes_a_supported_carry(setup, monkeypatch):
    job, frame, inside = _synthetic_edge_frame(.004, .001)
    assert inside == 55
    ext = job["surface"].height.extent
    xy = frame.patch[:, :2]
    in_mask = np.all((xy >= ext[:2]) & (xy <= ext[2:]), axis=1)
    ring = frame.patch.copy()
    # Out-of-extent skin genuinely rose +5 mm over the extrapolated z=0.004 field while in-extent stayed +1 mm.
    ring[~in_mask, 2] = .004 + .005
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.tracker = StubTracker([0., 0.])
    ex.tracker.skin, ex.tracker.wide = ring, []
    monkeypatch.setattr(ex, "surface", lambda: job["surface"])
    stops = []
    monkeypatch.setattr(ex, "_reacquire", lambda *args: stops.append(args[2]))
    ex._carry_unread = True
    assert ex._skin_watch({"ops": [LINE]}, LINE, 0, setup.ledger)
    assert len(stops) == 1 and "whole ring" in stops[0]
    assert not ex._carry_unread and ex.used()[2, 3] == pytest.approx(0.)
    assert ex._skins[0][2] == pytest.approx(.001)


@pytest.mark.parametrize("centre, angle, majority_inside", [
    ((0.012, -0.015), np.pi, True),
    ((0.016, 0.0), np.pi, False),
    ((0.016, 0.0), 0.8 * np.pi, False),
])
def test_moving_ring_evaluates_full_ring_against_extrapolated_surface(centre, angle, majority_inside):
    """Moving ring always evaluates the full ring via heights_over_extrapolated (no flat-plane fallback on
    constant-height surfaces, and no >=50% clipping that hides genuine out-of-extent rim drop)."""
    from tatbot_session import track
    from tatbot_session.ports import Phase

    job, frame, inside = _synthetic_edge_frame(.004, 0., angle, centre=centre)
    job["phase"] = Phase.PHASE_DRAW
    assert (inside >= 100) is majority_inside and 0 < inside < 200
    tilt, moving = track._moving_skin(job, lambda: frame)
    assert moving == pytest.approx(0., abs=1e-9)
    assert tilt == pytest.approx(0., abs=1e-9)
    # Displace the out-of-extent portion -5 mm below the extrapolated field: even with >=50% inside,
    # the unclipped moving ring reflects the rim drop rather than erasing it.
    ext = job["surface"].height.extent
    in_mask = np.all((frame.patch[:, :2] >= ext[:2]) & (frame.patch[:, :2] <= ext[2:]), axis=1)
    dropped = frame.patch.copy()
    dropped[~in_mask, 2] -= 0.005
    frame.patch = dropped
    tilt2, moving2 = track._moving_skin(job, lambda: frame)
    assert tilt2 is not None and tilt2 > 0.0
    assert moving2 < -0.0005


def test_hold_record_preserves_the_commands_decisions_and_event_bytes_through_retries(setup, monkeypatch):
    from tatbot_motion.surface import HeightField
    from tatbot_session import hold_record

    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "surface": {"mode": "fitted"}, "height": {"gauge": "use"}}}
    ex.camera, ex.clock = np.eye(4), Ticking(5)
    ex.surface_field = HeightField()
    ex._provisional = object()
    ex._watching, ex._watched = True, False
    monkeypatch.setattr(ex, "_hold_start", lambda *args: .010)
    def print_at(point):
        return {"accepted": True, "markers": 5, "tip_m": [*point[:2], .01], "turn_rad": 0.}

    def hold_print(read, raw, q, prior, curved_page, further):
        read.update(prior=prior.tolist(), print=print_at(read["point"]))

    monkeypatch.setattr(ex, "_hold_tip", hold_print)
    commands = []
    monkeypatch.setattr(ex, "_hold_travel", lambda i, pose, ledger: commands.append([i, pose.tolist()]))
    x, y = np.meshgrid(np.linspace(-.008, .008, 13), np.linspace(-.008, .008, 13))
    patch = np.column_stack([x.ravel(), y.ravel(), .002 + .10 * x.ravel()])
    observed = hold_record.observe

    def episode(record):
        # First move down to the target height, then retry sideways on a thin reading.
        # A second touch takes the existing early spread stop, before the tilt watch.
        samples = iter([[.014] * 3, [.010], [.010] * 3, [.010, .012, .014]])

        def gauge(*args, **kwargs):
            return SimpleNamespace(heights_m=next(samples), point_base=[.020, 0., .002], normal_base=[0., 0., 1.],
                                   patch_base=patch, raw=None, further=[])
        ex._sensing = SimpleNamespace(wrist="real", ready=lambda arm: True, gauge=gauge)
        earlier = {"touch": 0, "xy": [0., 0.], "point": [0., 0., .002], "prior": np.eye(4).tolist(),
                   "print": print_at([0., 0.])}
        ex.page_record = {"setup_index": 2, "surface": {"field_index": 3}, "gauge": [earlier],
                          "touches": [{"xy": [0., 0.]}]}
        ex._hold_fit = (np.eye(4), [{"xy": [0., 0.], "patch": patch, "tip": np.zeros(3)}])
        ex._skin_level = (-np.inf, 0.)
        ex._hold_low = 0.
        commands.clear()
        setup.node.events.clear()
        monkeypatch.setattr(hold_record, "observe", record)
        where = ex._gauge_point(1, [.020, 0.], {"known": False}, .010, np.eye(4))
        with pytest.raises(ex_mod.SheetMoved) as moved:
            ex._gauge_point(2, [.035, 0.], {"known": False}, .010, np.eye(4))
        hold_record.aborted(ex, moved.value, "s1")
        hold_record.after_retract(ex)
        rows = ex.page_record["gauge"][1:]
        extra = {"first_attempt", "side_step", "height_step", "setup_index", "skin_tilt_rad", "skin_gap_m",
                 "nearest_hold_m", "base_from_page", "field_index", "print_delta"}
        old_rows = [{k: v for k, v in r.items() if k not in extra} for r in rows]
        payload = [commands, setup.node.events, np.asarray(where).tolist(), str(moved.value), ex._skin_level, old_rows]
        return json.dumps(payload, sort_keys=True, allow_nan=False).encode(), rows

    baseline, _ = episode(lambda *args, **kwargs: None)
    current, rows = episode(observed)
    assert current == baseline
    assert [(r["side_step"], r["height_step"], r["first_attempt"]) for r in rows] == [
        (0, 0, True), (0, 1, False), (1, 0, False), (0, 0, True)]
    assert "print_delta" in rows[0] and "print_delta" not in rows[-1]
    assert all(r["skin_tilt_rad"] == pytest.approx(np.arctan(.1)) and
               r["skin_gap_m"] == pytest.approx(.002, abs=.0001) for r in rows)


def test_a_setup_disagreement_survives_fresh_setup_and_is_recorded_after_its_retract(setup, monkeypatch):
    ex, ledger = setup.ex, setup.ledger
    sequence = []
    stopped = {"setup_index": 0, "gauge": [{"touch": 0}], "hold_apart": [{"touch": 0, "turn_rad": .1}]}

    def place(program, touch, ledger):
        if not sequence:
            ex.page_record = stopped
            moved = ex_mod.SheetMoved("print disagreement")
            moved.finish_hold = lambda: sequence.append("measure stopped hold")
            raise moved
        sequence.append("fresh setup")
        ex.page_record = {"setup_index": 1, "used": np.eye(4).tolist()}

    monkeypatch.setattr(ex, "setup_page", place)
    monkeypatch.setattr(ex, "workspace", lambda: {})
    monkeypatch.setattr(ex, "_retract", lambda ledger: sequence.append("retract"))
    monkeypatch.setattr(ex, "clear_view", lambda *a, **kw: sequence.append("clear view"))
    monkeypatch.setattr(ex, "_wait_still", lambda *a: sequence.append("wait"))
    ex._new_page({"ops": []}, False, ledger)
    assert sequence == ["retract", "measure stopped hold", "clear view", "wait", "fresh setup"]
    discarded, fresh = ledger.rows()
    assert discarded["event"] == "page_aborted" and discarded["page"] == stopped
    assert fresh["event"] == "page" and fresh["page"]["setup_index"] == 1
    assert not ex._aborted_pages


def test_a_stalled_first_patch_writer_leaves_landing_and_the_next_goal_free(setup, monkeypatch, tmp_path):
    from tatbot_session import hold_record

    ex = setup.ex
    saving, release, landed = threading.Event(), threading.Event(), threading.Event()
    finished = threading.Event()

    def stalled(*args):
        saving.set()
        release.wait(5.)
        finished.set()

    def land():
        landed.set()
        return True, "landed"

    monkeypatch.setattr(hold_record, "_save", stalled)
    monkeypatch.setattr(ex, "_land_now", land)
    assert ex.begin_goal()
    try:
        read = {"setup_index": 0, "touch": 1, "t": 1.}
        assert hold_record._submit(tmp_path, read, np.zeros((4, 3)), None, None, None, None)
        assert saving.wait(1.)
        ex.land_requested = True
        ex.end_goal()
        assert landed.is_set() and not finished.is_set()
        assert ex.begin_goal()
        ex.end_goal()
    finally:
        release.set()


def test_spread_stop_defers_hold_tilt_recompute_until_after_retract(setup, monkeypatch):
    from tatbot_motion.surface import HeightField
    from tatbot_session import curved, hold_record

    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "surface": {"mode": "fitted"}, "height": {"gauge": "use"}}}
    ex.camera, ex.clock = np.eye(4), Ticking(5)
    ex.surface_field = HeightField()
    ex._provisional = object()
    ex._watching, ex._watched = True, False
    ex.page_record = {"setup_index": 0, "surface": {"field_index": 0}, "touches": [{"xy": [0., 0.]}]}
    monkeypatch.setattr(ex, "_hold_start", lambda *args: .010)
    monkeypatch.setattr(ex, "_hold_travel", lambda *args: None)
    monkeypatch.setattr(ex, "_hold_tip", lambda *args: None)
    x, y = np.meshgrid(np.linspace(-.008, .008, 13), np.linspace(-.008, .008, 13))
    patch = np.column_stack([x.ravel(), y.ravel(), .002 + .10 * x.ravel()])
    ex._sensing = SimpleNamespace(
        wrist="real", ready=lambda arm: True,
        gauge=lambda *a, **kw: SimpleNamespace(heights_m=[.010, .012, .014], point_base=[.020, 0., .002],
                                               normal_base=[0., 0., 1.], patch_base=patch, raw=None, further=[]))
    order = []
    real_tilt = curved.skin_tilt

    def tracked_tilt(*args):
        order.append("skin_tilt")
        return real_tilt(*args)

    monkeypatch.setattr(curved, "skin_tilt", tracked_tilt)
    monkeypatch.setattr(ex, "_retract", lambda ledger: order.append("retract"))
    monkeypatch.setattr(ex, "clear_view", lambda *a, **kw: order.append("clear_view"))
    monkeypatch.setattr(ex, "_wait_still", lambda *a: None)
    with pytest.raises(ex_mod.SheetMoved) as moved:
        ex._gauge_point(1, [.020, 0.], {"known": False}, .010, np.eye(4))
    assert order == []   # tilt recompute must not run before retract
    hold_record.aborted(ex, moved.value, "s1")
    ex._retract_for_setup({"ops": []}, setup.ledger)
    assert order == ["retract", "skin_tilt", "clear_view"]
    row = json.loads(ex._aborted_pages[-1])
    assert row["event"] == "page_aborted"
    assert row["page"]["gauge"][0]["skin_tilt_rad"] == pytest.approx(np.arctan(.10), abs=1e-4)


@pytest.mark.parametrize(("positive", "negative", "expected"), [(0.8, 0.9, 90), (0.40, 0.42, 90), (0.4, 0.8, -90)])
def test_ready_keeps_locate_sign_on_the_refined_prescribed_axis(setup, monkeypatch, positive, negative, expected):
    ex = setup.ex
    ex._heading_deg = 90
    ex.camera = geometry.rpy_matrix([0.40, 0, 0.1], [0.1, 0, 0.2])
    # Without a locate preference the negative sign wins on headroom.
    monkeypatch.setattr(setup.node, "base_from_world", lambda arm: None)
    monkeypatch.setattr(ex_mod.ready, "_heading_margins", lambda kin, page, *args, pose_ok=None: (
        lambda h: (0.2, positive if ex_mod.ready.heading_yaw(page, h) > 0 else negative)))
    assert ex_mod.ready.heading_yaw(ex.used(), ex.pen_heading()) == pytest.approx(-np.pi / 2)
    ex._located_heading = ex_mod.ready._heading(np.eye(4), np.pi / 2)
    assert np.degrees(ex_mod.ready.heading_yaw(ex.used(), ex.pen_heading())) == pytest.approx(expected)


@pytest.mark.parametrize("headroom_deg", [20, 35])
def test_ready_reports_only_low_selected_roll_headroom(setup, monkeypatch, headroom_deg):
    ex = setup.ex
    ex._heading_deg = 90
    ex.camera = np.eye(4)
    monkeypatch.setattr(ex_mod.ready, "_heading_margins", lambda kin, page, *args, pose_ok=None: (
        lambda h: (0.1, np.radians(headroom_deg)) if ex_mod.ready.heading_yaw(page, h) > 0 else (-np.inf, -np.inf)))
    assert ex_mod.ready.heading_yaw(ex.used(), ex.pen_heading()) == pytest.approx(np.pi / 2)
    messages = [msg for kind, _, msg in setup.node.events if kind == ex_mod.Event.KIND_PAGE]
    if headroom_deg < 35:
        assert any("+90.0 deg" in msg and "20.0 deg of last-joint roll headroom" in msg for msg in messages)
    else:
        assert not messages


def test_prescribed_setup_refuses_even_with_an_older_ready_pose(setup, monkeypatch):
    ex = setup.ex
    ex._heading_deg = 0
    ex._located_heading = np.eye(4)
    old = {"heading": np.eye(4).tolist(), "q": REST.tolist()}
    ex.page_record = {"carried": {"ready": old}}
    ex.camera = np.eye(4)
    monkeypatch.setattr(ex_mod.ready, "_heading_margins", lambda *a, pose_ok=None: lambda h: (-np.inf, -np.inf))
    with pytest.raises(ValueError, match="neither axial direction"):
        ex.pen_heading()
    assert not ex.io.writes


def test_prescribed_heading_reacquires_a_confirmed_move_before_following(setup, monkeypatch):
    ex = setup.ex
    ex._heading_deg = 90
    ex.tracker = SimpleNamespace()
    monkeypatch.setattr(ex, "_take_skin_stop", lambda ahead: None)
    recovery = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id: recovery.append(op_id))
    assert ex._stopped_before_follow({}, setup.ledger, "s1")
    assert recovery == ["s1"]


def test_read_moved_stops_vertical_lift_on_existing_curved_surface_before_stepping_higher(setup, monkeypatch):
    from tatbot_motion.surface import HeightField

    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "surface": {"mode": "fitted"}}}
    ex.camera, ex.clock = np.eye(4), Ticking(60.0)
    ex.surface_field = HeightField()
    ex._watching, ex._watched = True, False
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}], "gauge": []}
    x, y = np.meshgrid(np.linspace(-0.015, 0.015, 13), np.linspace(-0.015, 0.015, 13))
    ex._patches[4] = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 0.008)])
    read = {"touch": 4, "frames": 3, "height_m": 0.0026, "heights_m": [0.0026, 0.0026, 0.0026],
            "spread_m": 0.0, "tcp": np.eye(4).tolist(), "point": [0.0, 0.0, 0.008]}
    with pytest.raises(ex_mod.SheetMoved, match="over the field"):
        ex._setup_watch(read, None)


@pytest.mark.parametrize(("overhead_rise", "gap", "reason"), [
    (None, 0.0052, "over the field.*skin_stop_m"),
    (None, -0.006, "under the field.*skin_stop_under_m"),
    (0.0, -0.006, "under the field.*skin_stop_under_m"),
    (0.020, 0.0, "the overhead read the sheet 20.0 mm higher"),
])
def test_hold_travel_stop_checks_available_overhead_and_wrist_reads(setup, monkeypatch, overhead_rise, gap, reason):
    from tatbot_motion.surface import HeightField

    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "surface": {"mode": "fitted"}}}
    ex.camera, ex.clock = np.eye(4), Ticking(58.5)
    ex.surface_field = HeightField()
    ex._watching, ex._watched, ex.marks = True, False, None
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    if overhead_rise is not None:
        ex._watched, ex.marks = True, {"print": object()}
        readings = iter([[], [], [(58.5, (0.0, 0.0, 0.0, overhead_rise))]])
        monkeypatch.setattr(ex, "_timed_moves", lambda since: next(readings))
        monkeypatch.setattr(ex, "_overhead_moved", lambda **kw: "")
    seen = [(0.0, 0.0005), (0.0, gap)]
    ex.tracker = SimpleNamespace(watch_skin=lambda surface, period: seen.pop(0), finish_watch=lambda: None)
    stop = ex._hold_travel_stop()
    assert stop() is False
    with pytest.raises(ex_mod.SheetMoved, match=reason):
        stop()


def test_watch_skin_polls_on_cadence_and_clears_on_finish(monkeypatch):
    from concurrent.futures import Future

    from tatbot_session import track

    class InlinePool:
        def submit(self, fn, *args):
            f = Future()
            f.set_result(fn(*args))
            return f

    now = [10.0]
    job, frame, _ = _synthetic_edge_frame(0.004, -0.006, centre=(0.0, -0.017))
    tr = track.Tracker.__new__(track.Tracker)
    tr.ex = SimpleNamespace(clock=SimpleNamespace(now=lambda: now[0]), used=lambda: job["used"],
                            kin=SimpleNamespace(fk=lambda q: job["move_tcp"]), skin_tilt=lambda: None,
                            event=lambda *a, **kw: None)
    tr.cal = job["cal"]
    tr._grabber = InlinePool()
    tr.pool = InlinePool()
    tr._approach_grab = tr._approach_skin = None
    tr._approach_at = -np.inf
    grabs = []
    tr._grab_moving = lambda: grabs.append(now[0]) or (None, None, {}, np.zeros(7), (now[0], now[0]), None, [])
    tr._camera = lambda q: job["base_from_camera"]
    monkeypatch.setattr(track.gauge, "measure", lambda depth, bgr, meta, cal, *, curved: frame)

    assert tr.watch_skin(job["surface"], 0.25) == pytest.approx((0.0, -0.006))
    assert grabs == [10.0]
    now[0] = 10.10
    assert tr.watch_skin(job["surface"], 0.25) is None
    assert grabs == [10.0]
    now[0] = 10.25
    assert tr.watch_skin(job["surface"], 0.25) == pytest.approx((0.0, -0.006))
    assert grabs == [10.0, 10.25]
    tr.finish_watch()
    assert tr._approach_at == -np.inf and tr._approach_grab is None and tr._approach_skin is None


def test_pen_down_caps_ride_height_from_measured_needle_reach():
    motion = {"pen": {"mode": "ride", "ride": {"fraction": 0.425, "settle_s": 0.0}}}
    base_raw = {"calibration": {"contact_reference": "tube_end"}, "needle_reach_mm": 1.71}
    unmeasured = SimpleNamespace(tool_id="t", stroke_m=0.004, tip_out_at_top_m=None, raw=base_raw)
    measured_short = SimpleNamespace(tool_id="t", stroke_m=0.004, tip_out_at_top_m=None,
                                     raw={**base_raw, "_measured_needle_reach_mm": 1.71})
    measured_long = SimpleNamespace(tool_id="t", stroke_m=0.004, tip_out_at_top_m=None,
                                    raw={**base_raw, "needle_reach_mm": 4.0, "_measured_needle_reach_mm": 4.0})
    assert tatbot_motion.pen_down(motion, unmeasured).height_m == pytest.approx(0.0017)
    assert tatbot_motion.pen_down(motion, measured_long).height_m == pytest.approx(0.0017)
    short = tatbot_motion.pen_down(motion, measured_short)
    assert short.height_m == pytest.approx(0.00021)
    assert short.reach_m - short.height_m == pytest.approx(0.0015)
    # Implausibly short optical reach (< 1.5 mm, e.g. dark-background truncation) must not crush ride height to 0.2 mm
    truncated = SimpleNamespace(tool_id="t", stroke_m=0.004, tip_out_at_top_m=None,
                                raw={**base_raw, "needle_reach_mm": 0.97, "_measured_needle_reach_mm": 0.97})
    assert tatbot_motion.pen_down(motion, truncated).height_m == pytest.approx(0.0017)


def test_narrow_asymmetric_design_gets_both_flank_warmup_holds(setup, monkeypatch):
    ex, held, placed, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["surface"]["warmup_holds"] = 4
    ops = [
        _stroke_at("s0000", -0.0026, -0.0276),
        _stroke_at("s0001", -0.0014, 0.0310),
        _stroke_at("s0002", -0.0095, -0.0050),
        _stroke_at("s0003", 0.0094, -0.0062),
    ]
    ex._stroke_hold({"ops": ops}, ops[0], 0.0, setup.ledger)
    assert len(held) == 4 and placed == [4]
    xs = [xy[0] for _, xy in held]
    assert min(xs) <= -0.009 and max(xs) >= 0.009


def test_no_surf_hover_prefers_fresh_marker_gap_over_stale_distant_neighbor(setup, monkeypatch):
    ex = setup.ex
    ex.pen = tatbot_motion.PenDown("ride", 0.00021, 0.0, 0.004, 0.00171)
    ex.resource = {"id": "kuro", "dip": None, "tool": {"id": "lutin-5rl-mast"}}
    ex.stack["page"]["surface"] = {"mode": "fitted", "rigid": {"skin_stop_m": 0.0025}}
    ex.surface_field = _level_surface()
    monkeypatch.setattr(ex, "_rides_measured", lambda: True)
    monkeypatch.setattr(ex, "_profile", lambda *a, **k: None)
    ex.tracker = SimpleNamespace(hover_print_gap=("s0005", 0.0002), correcting=False)
    # Stale high outlier 15 mm away from an earlier stroke; s0005 itself read no_surf but has fresh marker gap +0.2 mm.
    ex._skins = [(ex.clock.now() - 60.0, np.array([0.015, 0.0]), 0.0021, "s0001")]
    op = _stroke_at("s0005", 0.0, 0.0)
    ex._ride_over({"ops": [op]}, 0, 0.0)
    assert ex._ride == ("s0005", pytest.approx(0.0002))


@pytest.mark.parametrize("shift_m, turn_deg", [(0.007, 0.0), (0.0, 6.0)], ids=["slide-7mm", "turn-6deg"])
def test_flat_follow_filter_reacquires_afresh_past_stop_m_or_turn_and_keeps_sub_stop_tracking(
        setup, monkeypatch, shift_m, turn_deg):
    """On a free-heading page with stop_m enabled, _follow_filter past stop_m or MOVED_RAD retracts, waits for
    stillness, resets slid and sets up afresh (preserving prior_correction for _level_prior's XY carry on fitted
    pages); sub-stop_m offsets still stay in the filter."""
    ex = setup.ex
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["hardware"] = "real"
    ex.stack["page"]["track"].update(stop_m=0.005, fold_m=0.0025)
    ex.camera = ex.overhead = np.eye(4)
    prior = geometry.translation([0.003, -0.002, 0.0])
    ex.prior_correction = prior.copy()
    assert ex._heading_deg is None
    c, s = np.cos(np.radians(turn_deg)), np.sin(np.radians(turn_deg))
    ex.tracker.field.moved = np.array([[c, -s, shift_m], [s, c, 0.0], [0.0, 0.0, 1.0]])
    done = []
    _moving(ex, monkeypatch, done)
    assert ex._follow_filter({"ops": [LINE]}, setup.ledger, "s0003")
    assert done == ["lift", "clear", "still", "afresh"]
    assert np.allclose(ex.slid, np.eye(4)) and np.allclose(ex.prior_correction, prior)
    assert not hasattr(ex.tracker, "follows")
    ex.tracker.field.moved = np.array([[1.0, 0.0, 0.004], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert not ex._follow_filter({"ops": [LINE]}, setup.ledger, "s0004") and len(done) == 4


@pytest.mark.parametrize("move, expect_afresh", [
    ({"dx": 0.004}, False),
    ({"dx": 0.006}, True),
    ({"turn_deg": 6.0}, True),
], ids=["drift-4mm", "slide-6mm", "turn-6deg"])
def test_flat_follow_marks_reacquires_afresh_past_stop_m_or_turn_and_follows_sub_stop_drift(
        setup, monkeypatch, move, expect_afresh):
    """On a flat free-heading page with stop_m enabled, _follow_marks follows sub-stop_m marker drift in-plane (4 mm)
    but retracts and sets up afresh once the unfollowed marker step crosses stop_m (6 mm, under watch.off_m) or
    MOVED_RAD (6 deg)."""
    import copy

    ex, node = setup.ex, setup.node
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"] = "real"
    ex.stack["page"]["track"] = {"mode": "correct", "hover_stop": True, "stop_m": 0.005}
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at = still, 0.0
    ex.tracker = StubTracker([0.0, 0.0])
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    done = []
    _moving(ex, monkeypatch, done)
    node.marks = [(float(t), _tile_seen(**move)[0]) for t in (10, 11, 12, 13, 14)]
    assert ex._follow_marks({"ops": [LINE]}, setup.ledger, "s0003")
    if expect_afresh:
        assert done == ["lift", "clear", "still", "afresh"]
        assert np.allclose(ex.slid, np.eye(4)) and np.allclose(ex.used(), np.eye(4))
    else:
        assert done == [] and np.allclose(ex.used()[:2, 3], [0.004, 0.0], atol=1e-3)


def test_flat_watch_marks_reacquires_afresh_when_stop_m_enabled(setup, monkeypatch):
    """With page.track.stop_m enabled on a flat free-heading page, _watch_marks never rebases a fired move onto the
    page and never carries the page: both a waited move and a rise/tilt retract and set up afresh."""
    ex, node = _retracking(setup, monkeypatch), setup.node
    ex.stack["page"]["track"]["stop_m"] = 0.005
    done = []
    _moving(ex, monkeypatch, done)
    monkeypatch.setattr(ex, "_rebase", lambda *a, **k: pytest.fail("must not rebase when stop_m is enabled"))
    # Even when ex.slid matches the markers past replan_translation_m, the fired watch reacquires.
    ex.slid = geometry.translation([0.06, 0.0, 0.0])
    node.marks = [(float(t), _tile_seen(dx=0.06)[0]) for t in range(70, 100)]
    ex.clock = Ticking(100.0)
    ex.refresh_page({"ops": [LINE]}, setup.ledger, LINE["id"])
    assert done == ["lift", "clear", "still", "afresh"]
    # A normal rise also retracts and sets up afresh rather than carrying the page.
    done.clear()
    ex.slid = np.eye(4)
    node.marks = [(float(t), _tile_seen(dx=0.02, lift=-0.008)[0]) for t in range(95, 100)]
    ex.refresh_page({"ops": [LINE]}, setup.ledger, LINE["id"])
    assert done == ["lift", "clear", "still", "afresh"]


def test_flat_unread_hover_reacquires_afresh_when_stop_m_enabled(setup, monkeypatch):
    """With page.track.stop_m enabled on a flat free-heading page, an unread hover whose sheet may have left retracts
    and sets up afresh rather than carrying the page."""
    ex = _retracking(setup, monkeypatch)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    done = []
    _moving(ex, monkeypatch, done)
    monkeypatch.setattr(ex, "_measure_over", lambda *a, **k: None)
    monkeypatch.setattr(ex, "_print_stays", lambda op: False)
    monkeypatch.setattr(ex, "_fresh_skin_moves", lambda since: [1, 2, 3])
    monkeypatch.setattr(ex, "_sheet_may_have_left", lambda program, ledger: True)
    monkeypatch.setattr(ex, "_stroke_hold", lambda *a, **k: None)
    ex._unread_hover({"ops": [LINE]}, LINE, np.zeros(2), 0.0, setup.ledger, again=False)
    assert done == ["lift", "clear", "still", "afresh"]


@pytest.mark.parametrize("heading_deg, expect_reset", [(90.0, True), (None, False)], ids=["heading-90", "free-heading"])
def test_curved_retract_for_setup_resets_prior_correction_only_with_prescribed_heading(
        setup, monkeypatch, heading_deg, expect_reset):
    """On a curved (fitted) page, _retract_for_setup must still clear prior_correction and set _afresh when a
    prescribed heading is active, while leaving prior_correction untouched for free-heading curved retracts."""
    import copy

    ex = setup.ex
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"] = "real"
    ex.stack["page"]["surface"] = {"mode": "fitted"}
    ex.stack["page"]["track"] = {"mode": "correct", "hover_stop": True, "stop_m": 0.005}
    ex.camera = ex.overhead = np.eye(4)
    ex._heading_deg = heading_deg
    ex._afresh = heading_deg is None
    prior = geometry.translation([0.003, -0.002, 0.0])
    ex.prior_correction = prior.copy()
    monkeypatch.setattr(ex, "_drop_reads", lambda: None)
    monkeypatch.setattr(ex, "_retract", lambda ledger: None)
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None, **kw: None)
    monkeypatch.setattr(ex, "_wait_still", lambda program, ledger: None)
    assert ex._curved()
    ex._retract_for_setup({"ops": [LINE]}, setup.ledger)
    if expect_reset:
        assert ex._afresh and np.allclose(ex.prior_correction, np.eye(4))
    else:
        assert np.allclose(ex.prior_correction, prior)


def test_a_move_retract_drops_the_trackers_unread_frames_before_it_waits_for_the_sheet(setup, monkeypatch):
    """A stroke's frame still with the workers as a move stopped it was logged by Tracker.close after the retract and
    the wait for the sheet to be still (sim2, 2026-12-05): _retract_for_setup drops it before either."""
    ex = setup.ex
    order = []
    ex.tracker = SimpleNamespace(drop_unread=lambda: order.append("drop") or 1)
    monkeypatch.setattr(ex, "_retract", lambda ledger: order.append("retract"))
    monkeypatch.setattr(ex, "clear_view", lambda *a, **kw: order.append("clear_view"))
    monkeypatch.setattr(ex, "_wait_still", lambda *a: order.append("wait_still"))
    ex._retract_for_setup({"ops": [LINE]}, setup.ledger)
    assert order == ["drop", "retract", "clear_view", "wait_still"]

    def broken():
        raise RuntimeError("worker gone")
    order.clear()
    before = len(setup.node.events)
    ex.tracker = SimpleNamespace(drop_unread=broken)   # tracking is a log: the retract goes on
    ex._retract_for_setup({"ops": [LINE]}, setup.ledger)
    assert order == ["retract", "clear_view", "wait_still"]
    assert any(
        kind == ex_mod.Event.KIND_ERROR and text == "track: unread frames not dropped: worker gone"
        for kind, _, text in setup.node.events[before:]
    )


@pytest.mark.parametrize("move, expect_afresh", [
    ({"dx": 0.004}, False),
    ({"dx": 0.006}, True),
    ({"turn_deg": 6.0}, True),
], ids=["drift-4mm", "slide-6mm", "turn-6deg"])
def test_curved_follow_marks_reacquires_afresh_past_stop_m_or_turn_and_follows_sub_stop_drift(
        setup, monkeypatch, move, expect_afresh):
    """On a curved (fitted) page with stop_m enabled, _follow_marks follows sub-stop_m drift (4 mm) in-plane
    but retracts and sets up afresh past stop_m (6 mm) or MOVED_RAD (6 deg)."""
    import copy

    ex, node = setup.ex, setup.node
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"] = "real"
    ex.stack["page"]["surface"] = {"mode": "fitted"}
    ex.stack["page"]["track"] = {"mode": "correct", "hover_stop": True, "stop_m": 0.005}
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at = still, 0.0
    ex.tracker = StubTracker([0.0, 0.0])
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    done = []
    _moving(ex, monkeypatch, done)
    node.marks = [(float(t), _tile_seen(**move)[0]) for t in (10, 11, 12, 13, 14)]
    assert ex._curved()
    assert ex._follow_marks({"ops": [LINE]}, setup.ledger, "s0003")
    if expect_afresh:
        assert done == ["lift", "clear", "still", "afresh"]
        assert np.allclose(ex.slid, np.eye(4)) and np.allclose(ex.used(), np.eye(4))
    else:
        assert done == [] and np.allclose(ex.used()[:2, 3], [0.004, 0.0], atol=1e-3)


def _markerless_flat(setup, monkeypatch, stop_m):
    """A flat free-heading page whose print's markers are not kept (marks None: the overhead's poses watch it), with
    page.track.stop_m `stop_m`, its moves recorded by _moving and a lift-off recorded too."""
    import copy

    ex = setup.ex
    ex.node.page_pose_live = True
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"] = "real"
    ex.stack["page"].update(source="constellation", surface={"follow_m": 0.0015, "follow_rad": 0.015,
                                                             "follow_max_m": 0.020, "follow_max_rad": 0.2})
    ex.stack["page"]["track"] = {"mode": "correct", "stop_m": stop_m, "follow_m": 0.0015, "follow_rad": 0.015,
                                 "follow_max_m": 0.020, "follow_max_rad": 0.2}
    ex.camera = ex.overhead = np.eye(4)
    ex.marks, ex.overhead_at, ex.slid, ex.page_record = None, 0.0, np.eye(4), {}
    ex.tracker = StubTracker([0.0, 0.0])
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    done = []
    _moving(ex, monkeypatch, done)
    monkeypatch.setattr(ex, "lift_off", lambda what, ledger=None: done.append("lift_off"))
    assert ex._heading_deg is None
    return ex, done


def _pose(dx=0.0, turn_deg=0.0):
    c, s = np.cos(np.radians(turn_deg)), np.sin(np.radians(turn_deg))
    pose = geometry.translation([dx, 0.0, 0.0])
    pose[:2, :2] = [[c, -s], [s, c]]
    return pose


@pytest.mark.parametrize("stop_m, move, expect", [
    (0.005, {"dx": 0.003}, "followed"),
    (0.005, {"dx": 0.008}, "afresh"),
    (0.005, {"turn_deg": 7.0}, "afresh"),
    (0.005, {"dx": 0.030}, "afresh"),
    (0.0, {"dx": 0.008}, "followed"),
], ids=["drift-3mm", "slide-8mm", "turn-7deg", "past-follow-max-30mm", "stop-off-slide-8mm"])
def test_markerless_follow_overhead_reacquires_afresh_past_stop_m_or_turn_and_follows_sub_stop_drift(
        setup, monkeypatch, stop_m, move, expect):
    """A page without its print's markers kept is watched by the overhead's poses (_follow_overhead). With
    page.track.stop_m enabled its drift is followed in place only within stop_m and MOVED_RAD, as the markers' drift
    is (_follow_marks): an 8 mm slide or a 7 deg turn, under follow_max (20 mm, 0.2 rad), retracts, waits and sets the
    page up afresh rather than following in place, and so does a move past follow_max. stop_m 0 follows it."""
    ex, done = _markerless_flat(setup, monkeypatch, stop_m)
    poses = [_pose(**move)] * 5
    monkeypatch.setattr(setup.node, "measured_pages", lambda arm, since: poses, raising=False)
    said = ex._follow_overhead({"ops": [LINE]}, LINE, setup.ledger)
    if expect == "afresh":
        assert said == "set up" and done == ["lift", "clear", "still", "afresh"]
        assert np.allclose(ex.used(), np.eye(4)) and np.allclose(ex.slid, np.eye(4))
    else:
        assert said == "followed" and done == []
        assert np.allclose(ex.used()[:2, 3], [move["dx"], 0.0], atol=1e-6)


def test_markerless_pose_move_past_replan_retracts_and_sets_up_afresh_when_stop_m_enabled(setup, monkeypatch):
    """A page without its print's markers kept whose overhead pose reads the sheet past page.replan_* (refresh_page,
    _moved_by_pose) is a confirmed move: with page.track.stop_m enabled a flat page retracts, waits for the sheet to
    be still and sets up afresh (_reacquire_move), as a marker-watched page does, never lifting off to a kept page."""
    ex, done = _markerless_flat(setup, monkeypatch, 0.005)
    setup.node.camera = _pose(dx=0.060)
    assert "past page.replan_*" in ex._moved_by_pose()
    ex.refresh_page({"ops": [LINE]}, setup.ledger, LINE["id"])
    assert done == ["lift", "clear", "still", "afresh"]


def test_rehover_skin_watch_trusts_print_stays_and_depth_advisory_flags_shallow(setup, monkeypatch):
    """When freshly inked dark skin hides surface depth on a rehover (fitted=None, whole=None), _skin_watch trusts
    _print_stays(op) instead of looping into _reacquire; when _print_stays is False it still reacquires."""
    ex = setup.ex
    reacquired = []
    monkeypatch.setattr(ex, "_reacquire", lambda *a, **k: reacquired.append(a[2]))
    monkeypatch.setattr(ex, "surface", lambda: None)
    ex.tracker = SimpleNamespace(skin=None)
    monkeypatch.setattr(ex, "_print_stays", lambda op: True)
    assert ex._skin_watch({"ops": [LINE]}, LINE, 0, setup.ledger, require_gap=True) is False
    assert reacquired == []
    monkeypatch.setattr(ex, "_print_stays", lambda op: False)
    assert ex._skin_watch({"ops": [LINE]}, LINE, 0, setup.ledger, require_gap=True) is True
    assert len(reacquired) == 1 and "rehover reads no skin gap" in reacquired[0]
    # Shallow nominal depth warning (< 0.75 mm) vs normal depth
    ex.pen = SimpleNamespace(reach_m=0.00281, height_m=0.00131)
    assert "warning: nominal needle depth +0.50 mm" in ex._depth_advisory(0.0010)
    assert "warning" not in ex._depth_advisory(0.0) and "+1.50 mm" in ex._depth_advisory(0.0)


def test_read_under_checks_seen_off_on_new_overhead_exposure_without_waiting_for_moved_every_s(setup, monkeypatch):
    """A newly arrived overhead marker exposure triggers _seen_off immediately in _read_under without waiting for
    MOVED_EVERY_S, skips redundant checks when no new exposure arrived, and syncs a fresh wrist level reading first."""
    ex = setup.ex
    _hovering(ex)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.tracker = WatchingTracker()
    ex._chain_snap = ex.tracker.snapshot()
    ex.machine = Switch()
    ex.machine.set(True)
    ex.marks, ex._printed = _tile_seen()
    ex.camera = ex.overhead = np.eye(4)
    ex.overhead_at, ex.inked_at, ex._hover_at = 0.0, 2.0, 3.0
    ex.clock = Ticking(15.0)
    still = _tile_seen()[0]
    rolled = _tile_seen(tilt=(0.14, 0.0))[0]
    setup.node.marks = [(13.0, still), (14.0, still), (15.0, rolled)]

    seen_calls = []
    real_seen_off = ex._seen_off

    def counted_seen_off(points):
        seen_calls.append(ex.clock.now())
        return real_seen_off(points)

    monkeypatch.setattr(ex, "_seen_off", counted_seen_off)
    state = {"moved": 0.9}
    ex._read_under(LINE, SimpleNamespace(t=[1.0], arc_m=[0.0]), 0, state)
    assert ex._stop_why is None and len(seen_calls) == 1

    # No new overhead exposure and < MOVED_EVERY_S elapsed: _seen_off is not re-evaluated.
    ex._read_under(LINE, SimpleNamespace(t=[1.1], arc_m=[0.0]), 0, state)
    assert ex._stop_why is None and len(seen_calls) == 1

    # A 2nd tilted exposure arrives with a fresh level wrist reading ready: wrist level is synced before _seen_off.
    ex.clock = Ticking(16.0)
    setup.node.marks.append((16.0, rolled))
    ex.tracker.drawing_tilt = {LINE["id"]: (15.8, np.radians(0.3))}
    ex._read_under(LINE, SimpleNamespace(t=[1.15], arc_m=[0.0]), 0, state)
    assert ex._stop_why is None and len(seen_calls) == 2

    # Next tilted exposure arrives with a non-level wrist reading: stops immediately before MOVED_EVERY_S.
    ex.clock = Ticking(17.0)
    setup.node.marks.append((17.0, rolled))
    ex.tracker.drawing_tilt = {LINE["id"]: (16.8, np.radians(7.7))}
    ex._read_under(LINE, SimpleNamespace(t=[1.2], arc_m=[0.0]), 0, state)
    assert len(seen_calls) == 3
    assert f"while {LINE['id']} draws" in (ex._stop_why or "")
    assert "tilted" in (ex._stop_why or "") and ex.machine.on is False


def test_instroke_single_step_skin_tilt_stops_immediately_and_resets_across_attempts(setup):
    """Single-step moving-frame skin tilt > SKIN_TILT_STEP_RAD stops immediately in _read_under (including
    sign-reversing slopes), ignores <= 2.68 deg curved/non-rigid steps, catches late finished-stroke steps,
    and resets cleanly across stroke attempts, lifts and page resets."""
    from tatbot_session import track

    ex = setup.ex
    _hovering(ex)
    ex.motion = {**ex.motion, "pen": {**ex.motion["pen"], "mode": "ride"}}   # press skips tilt steps (below)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.machine = Switch()
    ex.machine.set(True)

    def make_tracker():
        t = track.Tracker.__new__(track.Tracker)
        t.ex, t.correcting, t.stroke_s = ex, True, 0.5
        t.drawing, t.drawing_tilt, t.drawing_gap = {}, {}, {}
        t.drawing_tilt_step, t._tilt_prev = {}, {}
        t.drawn_far, t._drawn_end, t.ends = None, {}, []
        t.skin, t.wide, t.hover_print_gap = None, [], None
        t.print_held, t.printed, t._stroke_print = [], [], {}
        t.pending, t._grabs, t._grabber = [], [], None
        t._fallback_req, t._fallback_announced = None, {}
        t.lift_reading = False
        t.while_drawing = lambda op, arc, **k: False
        t.snapshot_drawing = lambda: ex._chain_snap
        t.drain = lambda *a, **k: None
        t._take = lambda *a, **k: None
        t.field = SimpleNamespace(clear=lambda: None, retracked=lambda *a: None, jump=lambda *a: 0.0)
        return t

    ex.tracker = trk = make_tracker()
    ex._chain_snap = object()
    traj = SimpleNamespace(t=[1.0], arc_m=[0.0])

    # Curved/non-rigid ramp: 0.4 -> 3.0 -> 5.6 deg (each step 2.6 deg <= 2.68 deg < 4.0 deg) never false-trips.
    trk.start_stroke(LINE["id"])
    for t_s, deg in ((10.0, 0.4), (10.5, 3.0), (11.0, 5.6)):
        slope = [float(np.tan(np.radians(deg))), 0.0]
        track.Tracker._say(trk, {"moving": True, "skin_tilt_rad": np.radians(deg), "skin_slope": slope},
                           "", LINE["id"], t_s)
    ex._read_under(LINE, traj, 0, {"moved": 0.9})
    assert ex._stop_why is None and ex.machine.on is True

    # Reset across attempts: new attempt starting at 0.3 deg after previous attempt ended at 5.6 deg does not trip.
    trk.start_stroke(LINE["id"])
    track.Tracker._say(trk, {"moving": True, "skin_tilt_rad": np.radians(0.3),
                             "skin_slope": [float(np.tan(np.radians(0.3))), 0.0]}, "", LINE["id"], 11.5)
    ex._read_under(LINE, traj, 0, {"moved": 0.9})
    assert ex._stop_why is None

    # Stale gap (> 1.25 s) does not compare across a pause.
    track.Tracker._say(trk, {"moving": True, "skin_tilt_rad": np.radians(5.5),
                             "skin_slope": [float(np.tan(np.radians(5.5))), 0.0]}, "", LINE["id"], 15.0)
    ex._read_under(LINE, traj, 0, {"moved": 0.9})
    assert ex._stop_why is None

    # Rigid tilt step > 4.0 deg (1.8 -> 7.7 deg, +5.9 deg) stops immediately without waiting for MOVED_EVERY_S.
    trk.start_stroke(LINE["id"])
    for t_s, deg in ((20.0, 1.8), (20.5, 7.7)):
        slope = [float(np.tan(np.radians(deg))), 0.0]
        track.Tracker._say(trk, {"moving": True, "skin_tilt_rad": np.radians(deg), "skin_slope": slope},
                           "", LINE["id"], t_s)
    ex._read_under(LINE, traj, 0, {"moved": 0.9})
    assert "tilted 5.9 deg in one step" in (ex._stop_why or "") and ex.machine.on is False

    # Sign-reversing rigid tilt (+2.5 -> -2.5 deg: scalar Δ=0, vectorial step=5.0 deg) also stops immediately.
    ex._stop_why = None
    ex.machine.set(True)
    trk.start_stroke(LINE["id"])
    track.Tracker._say(trk, {"moving": True, "skin_tilt_rad": np.radians(2.5),
                             "skin_slope": [float(np.tan(np.radians(2.5))), 0.0]}, "", LINE["id"], 25.0)
    track.Tracker._say(trk, {"moving": True, "skin_tilt_rad": np.radians(2.5),
                             "skin_slope": [-float(np.tan(np.radians(2.5))), 0.0]}, "", LINE["id"], 25.5)
    ex._read_under(LINE, traj, 0, {"moved": 0.9})
    assert "tilted 5.0 deg in one step" in (ex._stop_why or "") and ex.machine.on is False

    # Late step on a finished stroke is caught by _take_skin_stop for a different active stroke, and drop_skin clears it.
    ex._stop_why = None
    trk.start_stroke("s0009")
    for t_s, deg in ((30.0, 0.5), (30.5, 6.2)):
        track.Tracker._say(trk, {"moving": True, "skin_tilt_rad": np.radians(deg)}, "", "s0009", t_s)
    assert "under s0009 tilted 5.7 deg in one step" in (ex._take_skin_stop(LINE["id"]) or "")
    assert ex._take_skin_stop(LINE["id"]) is None

    # after_lift and drop_skin clear _tilt_prev so subsequent strokes start clean.
    trk.start_stroke(LINE["id"])
    track.Tracker._say(trk, {"moving": True, "skin_tilt_rad": np.radians(0.2)}, "", LINE["id"], 35.0)
    trk.after_lift(LINE)
    assert LINE["id"] not in trk._tilt_prev
    track.Tracker._say(trk, {"moving": True, "skin_tilt_rad": np.radians(6.0)}, "", LINE["id"], 35.5)
    assert trk.drawing_tilt_step == {}
    trk.drop_skin()
    assert trk._tilt_prev == {} and trk.drawing_tilt_step == {}


def _spy_transit(monkeypatch):
    """Every transit.tucked_move the executor asks for, with its keywords, answered by the real one."""
    from tatbot_session import transit

    asked, real = [], transit.tucked_move

    def spy(kin, motion, q_from, q_to, rate_hz, phase=2, **kw):
        asked.append(kw)
        return real(kin, motion, q_from, q_to, rate_hz, phase, **kw)

    monkeypatch.setattr(transit, "tucked_move", spy)
    return asked


def test_the_ready_and_clear_moves_go_by_the_transit_with_the_guard(tmp_path, monkeypatch):
    """The ready move and the move to rest are pen-up transits (transit.tucked_move), judged by the arm's guard
    (io.clearance) and kept as high over the page as the straight move (_no_lower)."""
    ex, run, _, _ = _ready_executor(tmp_path, monkeypatch, high_q3=0.0)
    ex.io.clearance = lambda arm, rows: None
    asked = _spy_transit(monkeypatch)
    ex.go_ready()
    assert asked and len(run) >= 1
    assert all(kw["clearance"] is ex.io.clearance and kw["arm"] == ex.arm and kw["accept"].func == ex._no_lower
               for kw in asked)
    asked.clear()
    monkeypatch.setattr(ex, "move", lambda make, phase, label, ledger=None: make())
    monkeypatch.setattr(ex, "lift_off", lambda *a, **k: None)
    monkeypatch.setattr(ex, "lowest_over_page", lambda traj, page=None: 1.0)
    ex.clear_view()
    assert asked and asked[-1]["clearance"] is ex.io.clearance


def test_a_transit_by_the_tuck_says_so_once_per_goal(setup):
    """On the xArm's kinematics the far ready move from rest goes by the tuck, and one console line says it, however
    often the move is planned again for the same goal; a goal no tuck reaches says the straight move goes to the
    guard."""
    from tatbot_motion.clik import Kinematics

    ex = setup.ex
    ex.kin = Kinematics.from_repo()
    ex.camera = None
    rest = ex._rest()
    far = np.array([1.665771, 1.859717, -1.354722, 0.914022, 1.927297, 1.562172, 0.289434])
    for _ in range(2):
        way = ex._transit(rest, far)
    said = [text for _, _, text in setup.node.events if "tuck" in text]
    assert way.info["tuck_share"] == 1.0 and len(said) == 1
    assert said[0].startswith("travel by the tuck (1.0 of the rest's fold), a sweep joint turns 2.22 rad")
    setup.io.clearance = lambda arm, rows: "refused"
    ex._transit(far, rest)
    said = [text for _, _, text in setup.node.events if "tuck" in text]
    assert len(said) == 2 and said[1].startswith("no tuck passes (a sweep joint turns 2.22 rad")


FAR_READY_Q = np.array([1.665771, 1.859717, -1.354722, 0.914022, 1.927297, 1.562172, 0.289434])


def _tuck_lines(setup):
    return [text for _, _, text in setup.node.events if "tuck" in text]


def _real_transits(setup):
    from tatbot_motion.clik import Kinematics

    ex = setup.ex
    ex.kin, ex.camera = Kinematics.from_repo(), None
    return ex, ex._rest()


def test_a_transit_by_the_tuck_is_told_again_after_a_straight_move(setup):
    """Back to rest by the tuck, out a little straight, back to rest by the tuck from elsewhere: two lines, not
    one (a goal's every clear_view ends at rest)."""
    ex, rest = _real_transits(setup)
    ex._transit(FAR_READY_Q, rest)
    assert "tucked" not in ex._transit(rest, rest + 0.1).info
    ex._transit(FAR_READY_Q, rest)
    assert [text.startswith("travel by the tuck") for text in _tuck_lines(setup)] == [True, True]


def test_a_goal_no_tuck_reaches_is_told_after_one_that_tucked_to_it(setup):
    """A move to rest by the tuck, then the same move with no tuck passing: the guard's straight move is told."""
    ex, rest = _real_transits(setup)
    ex._transit(FAR_READY_Q, rest)
    setup.io.clearance = lambda arm, rows: "refused"
    ex._transit(FAR_READY_Q, rest)
    said = _tuck_lines(setup)
    assert len(said) == 2 and said[1].startswith("no tuck passes (a sweep joint turns 2.22 rad")


def test_each_goal_tells_its_transits_by_the_tuck_again(setup):
    ex, rest = _real_transits(setup)
    ex._transit(rest, FAR_READY_Q)
    ex._transit(rest, FAR_READY_Q)
    assert len(_tuck_lines(setup)) == 1
    assert ex.begin_goal()
    ex._transit(rest, FAR_READY_Q)
    assert len(_tuck_lines(setup)) == 2


@pytest.mark.parametrize("straight_mm, way_mm, floor_mm, takes", [
    (-20.0, -10.0, None, False),   # the straight move dips under the page: a tuck under it is not taken either
    (-20.0, 50.0, None, True),
    (10.0, 6.0, None, True),       # over half the standoff (5 mm), the ready and clear moves' floor
    (10.0, 6.0, 7.5, False),       # under half a locate view's clearance (to_view's floor)
    (10.0, 8.0, 7.5, True),
    (3.0, 3.0, None, True),        # as high as a straight move under the floor
])
def test_a_tuck_is_taken_as_high_as_the_straight_move_or_the_callers_floor_never_under_the_page(
        setup, monkeypatch, straight_mm, way_mm, floor_mm, takes):
    ex = setup.ex
    ex.camera = np.eye(4)
    way, straight = object(), object()
    monkeypatch.setattr(ex, "lowest_over_page", lambda traj, page=None: (way_mm if traj is way else straight_mm) / 1e3)
    ex.motion = {**ex.motion, "approach": {**ex.motion["approach"], "standoff_m": 0.010}}
    floor = None if floor_mm is None else floor_mm / 1e3
    assert ex._no_lower(way, straight, floor) is takes


def test_a_raised_far_branch_retract_clears_the_view_by_the_base_swing(setup):
    """Retracted over a raised page on the far branch, the tip above rest's: the move to rest raised to its height
    would cross IK branches straight (through the overhead light, test_transit), so with no keep-outs loaded the
    view is cleared by the base swing at the retracted height, not by the elevated rest."""
    ex, rest = _real_transits(setup)
    setup.io.q = np.array([2.528546, -1.306324, -1.427481, 1.359505, 1.840748, -1.659619, 1.035101])
    setup.io.clearance = lambda arm, rows: None
    q0 = setup.io.q.copy()
    ex.clear_view(after_retract=True)
    assert len(setup.io.executed) == 1
    traj = setup.io.executed[0]
    assert np.allclose(traj.q[:, 1:], q0[1:]) and abs(float(traj.q[-1, 0] - q0[0])) > ex.REST_RAD
    events = [text for _, _, text in setup.node.events]
    assert any("swinging the base" in text for text in events)
    assert not any("above rest" in text for text in events)


def test_constellation_reacquire_always_runs_new_page_afresh(setup, monkeypatch):
    """_reacquire on any constellation page always retracts and runs full _new_page afresh,
    even when _afresh starts False and overhead/wrist would otherwise have matched."""
    from scipy.spatial.transform import Rotation
    from tatbot_session.constellation import (
        CameraIntrinsics,
        ConstellationReference,
        WristObservation,
        project_points,
    )

    ex = setup.ex
    ex.stack["hardware"] = "real"
    ex.stack["page"]["source"] = "constellation"
    ex.stack["page"]["surface"] = {"mode": "fitted"}

    corners = {
        414: np.array([[0.30, 0.00, 0.05], [0.312, 0.00, 0.05], [0.312, 0.012, 0.05], [0.30, 0.012, 0.05]]),
        415: np.array([[0.34, 0.02, 0.05], [0.352, 0.02, 0.05], [0.352, 0.032, 0.05], [0.34, 0.032, 0.05]]),
        444: np.array([[0.30, 0.04, 0.05], [0.312, 0.04, 0.05], [0.312, 0.052, 0.05], [0.30, 0.052, 0.05]]),
    }
    ov_bias = {m: np.array([[0.002, -0.001, 0.003]] * 4) for m in corners}
    ref = ConstellationReference(corners, ov_bias)
    init_frame = np.eye(4, dtype=float)
    init_frame[:3, 3] = [0.32, 0.02, 0.05]

    program = {"ops": [CLEAR_LINE], "page": {"kind": "constellation", "constellation": {
        "profile": "scalp_rigid", "frame": init_frame.tolist(), "reference": ref.to_dict(),
    }}}
    ex.setup_page(program, False, setup.ledger)

    # Even with valid shifted overhead + wrist observations, _reacquire must run full _new_page afresh
    r_shift = Rotation.from_euler("z", 6.0, degrees=True).as_matrix()
    t_shift = np.array([0.015, -0.005, 0.002])
    ov_shifted = {m: c @ r_shift.T + t_shift + ov_bias[m] for m, c in corners.items()}
    intr = CameraIntrinsics(np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]]))
    t_cam = np.eye(4, dtype=float)
    t_cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_cam[:3, 3] = [0.335, 0.015, 0.22]
    w_px = {m: project_points(c @ r_shift.T + t_shift, t_cam, intr) for m, c in corners.items()}

    retract_calls, lift_calls, new_page_calls = [], [], []
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    monkeypatch.setattr(ex, "_retract_for_setup", lambda prog, ledg: retract_calls.append(bool(ex._afresh)))
    monkeypatch.setattr(ex, "lift_off", lambda *a, **k: lift_calls.append(a))
    monkeypatch.setattr(ex, "_stop_tracking", lambda: None)
    monkeypatch.setattr(ex, "_ease_trims", lambda ledg, msg: None)
    monkeypatch.setattr(ex, "_new_page", lambda prog, touch, ledg: new_page_calls.append((bool(ex._again), bool(ex._afresh))))
    started_trk = StubTracker([0.0, 0.0])
    started_trk.constellation = None
    monkeypatch.setattr(ex_mod.track.Tracker, "start", classmethod(lambda cls, _ex, since=0.0, centre=None: started_trk))
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: ov_shifted)
    if hasattr(ex, "_relock_wrist_confirm"):
        monkeypatch.setattr(ex, "_relock_wrist_confirm", lambda pred, ids, cfg, ledg: [WristObservation("wrist_1", t_cam, intr, w_px)])

    # 1) Curved constellation page with _afresh=False (in-stroke move stop via _leave_stopped)
    ex._afresh = False
    ex._reacquire(program, setup.ledger, "correction moved during stroke")
    assert retract_calls == [True] and lift_calls == []
    assert new_page_calls == [(True, True)]

    # 2) Non-curved constellation page with _afresh=False also retracts and runs _new_page afresh
    retract_calls.clear()
    new_page_calls.clear()
    monkeypatch.setattr(ex, "_curved", lambda: False)
    ex._afresh = False
    ex._reacquire(program, setup.ledger, "non-curved constellation move")
    assert retract_calls == [True] and lift_calls == []
    assert new_page_calls == [(True, True)]
    assert not hasattr(ex, "_try_fast_relock_constellation")


def _native_unread_fixture(setup, monkeypatch):
    """Build a native-constellation executor with carried holds and an active stroke for unread-abort tests."""
    from tatbot_session.constellation import ConstellationReference, OverheadObservation

    ex, node = setup.ex, setup.node
    ex.stack["hardware"] = "real"
    ex.stack["page"]["source"] = "constellation"
    ex.stack["page"]["surface"] = {"mode": "fitted"}
    ex.stack["page"]["track"] = {
        **(ex.stack["page"].get("track") or {}),
        "mode": "correct",
        "stop_m": 0.005,
        "reach_m": 0.020,
        "reach_rad": 0.10,
    }
    node.page_pose_live = False

    sq = 0.006 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=float)
    corners = {
        414: sq + [0.30, 0.00, 0.05],
        415: sq + [0.34, 0.02, 0.05],
        444: sq + [0.30, 0.04, 0.05],
    }
    bias = {m: np.zeros((4, 3)) for m in corners}
    ref = ConstellationReference(corners, bias)
    init_frame = np.eye(4, dtype=float)
    init_frame[:3, 3] = [0.32, 0.02, 0.05]
    program = {
        "ops": [CLEAR_LINE],
        "page": {
            "kind": "constellation",
            "constellation": {
                "profile": "scalp_rigid",
                "frame": init_frame.tolist(),
                "overhead": init_frame.tolist(),
                "reference": ref.to_dict(),
            },
        },
    }
    ex.clock = Ticking(5.0)
    ex.setup_page(program, False, setup.ledger)
    ex.clock = Ticking(20.0)
    ex.overhead_at, ex.inked_at, ex._hover_at, ex._skin_since = 5.0, 10.0, 14.0, 5.0
    ex.tracker = StubTracker([0.0, 0.0])
    ex.tracker.constellation = ex._constellation_tracker
    ex._chain_snap = ex.tracker.snapshot()
    ex.machine = Switch()
    ex.machine.set(True)
    # Seed pre-move carried gauge holds and fitted surface state.
    ex.page_record["touches"] = [{"xy": [0.0, 0.0], "contact": [0.32, 0.02, 0.05]}]
    ex._patches = {0: np.zeros((10, 3))}
    ex.surface_field = object()
    ex._afresh = False

    history: list[tuple[float, OverheadObservation]] = []
    latest = [None]
    monkeypatch.setattr(node, "measured_constellations", lambda arm, since: [(t, o) for t, o in history if since < t <= ex.clock.now()], raising=False)
    monkeypatch.setattr(node, "constellation_overhead", lambda arm, max_age_s=None: latest[0], raising=False)
    monkeypatch.setattr(node, "first_constellation_after_retirement", lambda: -np.inf, raising=False)
    monkeypatch.setattr(node, "retire_constellation", lambda: None, raising=False)
    return ex, node, program, corners, history, latest


@pytest.mark.parametrize("overhead_recovers", [True, False], ids=["recovers-fresh", "stays-blind"])
def test_native_constellation_wrist_unread_abort_sets_afresh_clears_holds_and_stops_when_blind(
    setup, monkeypatch, overhead_recovers,
):
    """After a mid-stroke wrist-unread stop with unvouched (<2 marker) or blind overhead on native constellation,
    _moved_under must mark _afresh=True, _leave_stopped must retract/wait and run full fresh setup clearing carried
    holds (requiring a new gauge hold before approach), and keep the run stopped if overhead stays blind."""
    from tatbot_session.constellation import OverheadObservation

    ex, _, program, corners, history, latest = _native_unread_fixture(setup, monkeypatch)
    # 3 unread wrist frames + 1-marker overhead exposure after the first unread frame (unvouched, <2 markers)
    ex.tracker.drawing = {
        CLEAR_LINE["id"]: [
            ex_mod.track.StrokeReading(t, False, np.zeros(2), False, None, True, None)
            for t in (18.0, 18.5, 19.0)
        ]
    }
    one_marker = OverheadObservation({414: corners[414]}, captured_at=19.2)
    history[:] = [(19.2, one_marker)]
    latest[0] = one_marker

    ex._read_under(CLEAR_LINE, SimpleNamespace(t=[1.0], arc_m=[0.005]), 0, {"moved": 0.0})
    assert ex._stop_why is not None and "read no print under the pen" in ex._stop_why
    assert ex._afresh is True
    assert not ex.machine.on
    assert not hasattr(ex, "_try_fast_relock_constellation")

    calls = []
    prior_ref = ex._constellation_ref
    prior_setup_index = ex._setup_index
    monkeypatch.setattr(ex, "_retract_for_setup", lambda prog, ledg: calls.append(("retract", bool(ex._afresh))))
    monkeypatch.setattr(ex, "_stop_tracking", lambda: calls.append(("stop_tracking", True)))
    monkeypatch.setattr(ex, "_ease_trims", lambda ledg, msg: None)
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    monkeypatch.setattr(ex, "clear_view", lambda *a, **k: None)
    monkeypatch.setattr(ex, "go_ready", lambda *a, **k: calls.append(("go_ready", True)))
    monkeypatch.setattr(ex, "_constellation_wrist_active", lambda: False)
    monkeypatch.setattr(
        ex,
        "_capture_constellation_overhead",
        lambda *a, **k: ({m: c + [0.025, -0.010, 0.0] for m, c in corners.items()} if overhead_recovers else {}),
    )
    monkeypatch.setattr(
        ex_mod.track.Tracker,
        "start",
        classmethod(lambda cls, _ex, since=0.0, centre=None: StubTracker([0.0, 0.0])),
    )

    if overhead_recovers:
        ex._leave_stopped(program, CLEAR_LINE, 0.005, False, setup.ledger)
        assert ("retract", True) in calls
        assert ex._setup_index == prior_setup_index + 1
        assert ex._constellation_ref is not prior_ref
        assert ex.page_record["touches"] == []
        assert ex._patches == {}
        assert ex.surface_field is None
        assert ex._hold_due(CLEAR_LINE, 0.005) is True
    else:
        with pytest.raises(RuntimeError, match="no overhead constellation stickers"):
            ex._leave_stopped(program, CLEAR_LINE, 0.005, False, setup.ledger)
        assert ("retract", True) in calls
        assert ("go_ready", True) not in calls


def test_native_constellation_wrist_unread_vouched_and_still_controls_do_not_stop(setup, monkeypatch):
    """When native overhead vouches (>=2 calibrated markers in place after the first unread frame) or wrist gauge
    reads bare skin within WATCH_RISE_M, _moved_under must not stop and must leave _afresh=False."""
    from tatbot_session.constellation import OverheadObservation

    ex, node, _, corners, history, latest = _native_unread_fixture(setup, monkeypatch)
    ex.tracker.drawing = {
        CLEAR_LINE["id"]: [
            ex_mod.track.StrokeReading(t, False, np.zeros(2), False, None, True, None)
            for t in (18.0, 18.5, 19.0)
        ]
    }
    vouch_obs = OverheadObservation({414: corners[414], 415: corners[415]}, captured_at=19.2)
    history[:] = [(19.2, vouch_obs)]
    latest[0] = vouch_obs

    assert ex._moved_under(CLEAR_LINE, 0.005) is None
    assert ex._afresh is False
    assert sum("it draws on the page as measured" in text for _, _, text in node.events) == 1

    # Bare skin read within WATCH_RISE_M also keeps drawing without setting _afresh even when overhead is blind.
    history.clear()
    latest[0] = None
    ex.tracker.drawing = {
        CLEAR_LINE["id"]: [
            ex_mod.track.StrokeReading(t, False, np.zeros(2), False, None, True, -0.0004)
            for t in (18.0, 18.5, 19.0)
        ]
    }
    assert ex._moved_under(CLEAR_LINE, 0.006) is None
    assert ex._afresh is False


def test_constellation_may_have_left_rejects_lost_unalignable_and_moved_newest_overhead(setup, monkeypatch):
    """_constellation_may_have_left must treat lost overhead, <2-marker/unalignable newest exposure, or a newest
    moved exposure after earlier still reads as sheet-may-have-left, while preserving False on vouched still reads."""
    from tatbot_session.constellation import OverheadObservation

    ex, _, _, corners, history, latest = _native_unread_fixture(setup, monkeypatch)
    still = OverheadObservation({414: corners[414], 415: corners[415]}, captured_at=18.0)

    # 1) Vouched still control -> False (no false stop)
    history[:] = [(18.0, still)]
    latest[0] = still
    assert ex._constellation_may_have_left() is False

    # 2) Empty overhead history (blind) -> True
    history[:] = []
    latest[0] = None
    assert ex._constellation_may_have_left() is True

    # 3) Overhead reported lost after an earlier still exposure -> True
    history[:] = [(18.0, still)]
    latest[0] = None
    assert ex._constellation_may_have_left() is True

    # 4) Newest exposure has <2 markers after an earlier still exposure (or tied at same stamp) -> True
    one_marker = OverheadObservation({414: corners[414]}, captured_at=19.0)
    history[:] = [(18.0, still), (19.0, one_marker)]
    latest[0] = one_marker
    assert ex._constellation_may_have_left() is True
    history[:] = [(19.0, still), (19.0, one_marker)]
    assert ex._constellation_may_have_left() is True

    # 5) Newest exposure deformed >30 mm (unalignable) after an earlier still exposure -> True
    deformed = OverheadObservation({414: corners[414], 415: corners[415] + [0.0, 0.0, 0.090]}, captured_at=19.2)
    history[:] = [(18.0, still), (19.2, deformed)]
    latest[0] = deformed
    assert ex._constellation_may_have_left() is True

    # 6) Newest exposure moved 30 mm (> reach_m=20 mm) after two earlier still exposures -> True
    moved = OverheadObservation({m: corners[m] + [0.030, 0.0, 0.0] for m in (414, 415)}, captured_at=19.5)
    history[:] = [
        (17.0, OverheadObservation({414: corners[414], 415: corners[415]}, captured_at=17.0)),
        (18.0, still),
        (19.5, moved),
    ]
    latest[0] = moved
    assert ex._constellation_may_have_left() is True

    # 7) With tracking not correcting (mode=log) -> False even when overhead is blind/lost
    ex.stack["page"]["track"]["mode"] = "log"
    history[:] = []
    latest[0] = None
    assert ex._constellation_may_have_left() is False


def test_constellation_reacquire_seeds_restarted_tracker_from_fresh_setup_pose(tmp_path, monkeypatch):
    """After _leave_stopped -> _reacquire -> _new_page -> _start_tracking on a configured-reference constellation
    with wait_for_entry_s > 0, the restarted Tracker's ConstellationTracker must inherit the freshly aligned setup
    pose so partial collinear visibility does not trigger a false tilt stop while a subsequent real roll still stops."""
    from scipy.spatial.transform import Rotation
    from tatbot_session import state
    from tatbot_session.constellation import ConstellationReference, OverheadObservation

    square = 0.006 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=float)
    pivot = np.array([0.32, 0.02, 0.05], dtype=float)
    xy = [(-0.045, 0.0), (0.0, 0.0), (0.045, 0.0), (0.0, 0.06)]
    corners = {414 + i: square + pivot + [x, y, 0.0] for i, (x, y) in enumerate(xy)}
    ref = ConstellationReference(corners, {m: np.zeros((4, 3), dtype=float) for m in corners})
    r_10 = Rotation.from_euler("x", 10.0, degrees=True).as_matrix()
    t_10 = pivot - r_10 @ pivot
    moved = {m: c @ r_10.T + t_10 for m, c in corners.items()}
    frame = np.eye(4, dtype=float)
    frame[:3, 3] = pivot + [0.0, -0.035, 0.0]
    cfg = {
        "profile": "forearm_medium",
        "frame": frame.tolist(),
        "reference": ref.to_dict(),
        "wait_for_entry_s": 30.0,
    }
    program = {"page": {"kind": "constellation", "constellation": cfg}, "ops": []}

    class _Clock:
        def __init__(self):
            self.t = 5.0

        def now(self):
            return self.t

        utc = now

        def sleep(self, dt):
            self.t += dt

    ex = state.bare(ex_mod.ArmExecutor)
    ex.arm, ex.repo, ex.run_dir = "xarm", Path(__file__).resolve().parents[3], tmp_path
    ex.stack = {"page": {
        "source": "constellation",
        "constellation": cfg,
        "track": {"mode": "correct", "stop_m": 0.005},
        "size_m": [0.08, 0.10],
        "clear_m": [0.06, 0.08],
    }}
    ex._sensing = SimpleNamespace(wrist="real")
    ex.clock = _Clock()
    visible = corners

    def measured_constellations(arm, since):
        return [
            (float(i), OverheadObservation(visible, captured_at=float(i)))
            for i in range(int(ex.clock.now()) + 1)
            if i > since
        ]

    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: OverheadObservation(visible, captured_at=ex.clock.now()),
        measured_constellations=measured_constellations,
    )
    ex.wrist_port = SimpleNamespace(
        calibration=lambda *_: {"tip_cam_m": [0.0, 0.0, 0.0]},
        turn=None,
        readers=lambda *_: SimpleNamespace(shutdown=lambda **k: None),
    )
    ex._settle = lambda: None
    ex.take_camera = lambda: SimpleNamespace(close=lambda: None)
    ex.cancelled = lambda: False
    ex.event = lambda *a, **k: None
    ex._retract_for_setup = lambda *a: None
    ex._clear_overhead_for_setup = lambda *a: None
    ex.stop_preplan = ex.machine_off = lambda: None
    ex.snag_guard = ex._ease_trims = ex._prewarm_camera = ex.go_ready = lambda *a, **k: None
    ex.workspace = lambda: {}
    ex._again, ex._afresh = False, False
    ex._stop_why = "print correction moved"
    ledger = SimpleNamespace(append=lambda *a, **k: None)

    monkeypatch.setattr(ex_mod.track.ReadingLog, "start", lambda *a, **k: None)
    ex.setup_page(program, False)
    ex._start_tracking(program, ledger, ex.clock.utc())
    try:
        # Simulate a 10 deg roll and mid-draw recovery through _leave_stopped -> _reacquire -> _new_page -> _start_tracking.
        visible = moved
        ex.clock.sleep(10.0)
        ex._leave_stopped(program, {"id": "s0002"}, 0.01, False, ledger)

        tr = ex.tracker
        tr._record = lambda *a, **k: None
        assert tr.constellation is not None
        np.testing.assert_allclose(tr.constellation._anchor_rot, ex._constellation_tracker._anchor_rot, atol=1e-6)
        np.testing.assert_allclose(tr.constellation._last_rot, r_10, atol=1e-3)
        np.testing.assert_allclose(tr.constellation._last_trans, t_10, atol=1e-4)
        np.testing.assert_allclose(ex._overhead_held, np.eye(4), atol=1e-12)

        # Occlude the off-axis sticker (417) while the page remains stationary at its 10 deg setup pose:
        # must be accepted without a false move stop.
        subset = {m: moved[m] for m in (414, 415, 416)}
        ex.node.constellation_overhead = lambda *a, **k: OverheadObservation(subset, captured_at=ex.clock.now())
        row = {"op_id": "s0002"}
        tr._solve_constellation_for_log(ex.clock.now(), row, None, np.zeros(2))
        assert row["accepted"] is True
        assert ex._take_oop_tilt_stop() is None

        # Positive control: a further real 10 deg roll (20 deg total) with all 4 markers visible must trigger the stop.
        r_20 = Rotation.from_euler("x", 20.0, degrees=True).as_matrix()
        t_20 = pivot - r_20 @ pivot
        rolled_further = {m: c @ r_20.T + t_20 for m, c in corners.items()}
        ex.clock.sleep(1.0)
        ex.node.constellation_overhead = lambda *a, **k: OverheadObservation(rolled_further, captured_at=ex.clock.now())
        row2 = {"op_id": "s0002"}
        tr._solve_constellation_for_log(ex.clock.now(), row2, None, np.zeros(2))
        assert row2["accepted"] is True
        stop_why = ex._take_oop_tilt_stop()
        assert stop_why is not None and "10.0" in stop_why
    finally:
        ex._stop_tracking()


def test_constellation_head_prior_stationary_and_shifted(setup, monkeypatch):
    """_relock_constellation_priors passes setup-time _constellation_head_ref (never self.overhead)
    so a stationary head yields identity prior and zero corruption even when /tatbot/head differs from self.overhead."""
    import dataclasses

    from geometry_msgs.msg import PoseWithCovarianceStamped
    from scipy.spatial.transform import Rotation
    from tatbot_description import names
    from tatbot_session.constellation import ConstellationReference
    from tatbot_session.node import SessionNode

    ex = setup.ex
    ex.stack["hardware"] = "real"
    ex.stack["page"]["source"] = "constellation"

    @dataclasses.dataclass
    class _PenCfg:
        mode: str = "hover"
        machine: bool = False

    ex.pen = _PenCfg()

    corners = {
        414: np.array([[0.30, 0.00, 0.05], [0.312, 0.00, 0.05], [0.312, 0.012, 0.05], [0.30, 0.012, 0.05]]),
        415: np.array([[0.34, 0.02, 0.05], [0.352, 0.02, 0.05], [0.352, 0.032, 0.05], [0.34, 0.032, 0.05]]),
        444: np.array([[0.30, 0.04, 0.05], [0.312, 0.04, 0.05], [0.312, 0.052, 0.05], [0.30, 0.052, 0.05]]),
    }
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    init_frame = np.eye(4, dtype=float)
    init_frame[:3, 3] = [0.32, 0.02, 0.05]

    # Attach real SessionNode head_pose/head_prior methods onto a lightweight node stub
    snode = SessionNode.__new__(SessionNode)
    import threading
    ros_ns = [1_000_000_000]
    snode.clock = ex.clock
    snode.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=ros_ns[0]))
    snode._obs_lock = threading.Lock()
    snode._head_pose = None
    snode._head_stamp_ns = 0
    snode.base_from_world = lambda arm, frame=names.WORLD: np.eye(4)

    def publish_head(pos, rot_z_deg: float, stamp_ns: int):
        ros_ns[0] = stamp_ns
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = names.base_frame("xarm")
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, 1_000_000_000)
        msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = pos
        quat = Rotation.from_euler("z", rot_z_deg, degrees=True).as_quat()
        msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = quat
        msg.pose.covariance[0] = 0.0012 ** 2
        msg.pose.covariance[21] = 0.009 ** 2
        snode._on_head(msg)

    ex.node.head_pose = snode.head_pose
    ex.node.head_prior = snode.head_prior

    # Head sits at (0.35, 0.12, 0.20) rotated 90 deg relative to self.overhead
    publish_head((0.35, 0.12, 0.20), 90.0, 100_000_000)

    program = {"ops": [CLEAR_LINE], "works_on": "person", "page": {"kind": "constellation", "constellation": {
        "profile": "scalp_rigid", "frame": init_frame.tolist(), "reference": ref.to_dict(),
    }}}
    ex.setup_page(program, False, setup.ledger)
    assert ex._constellation_head_ref is not None

    # Stationary head -> prior must be identity (zero bogus 90 deg / 0.47 m delta)
    priors = ex._relock_constellation_priors()
    assert len(priors) == 1 and priors[0].valid
    np.testing.assert_allclose(priors[0].rot, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(priors[0].trans, np.zeros(3), atol=1e-9)

    # Head shifts by [+0.020, -0.010, 0.005] -> head_prior reports exact relative shift
    publish_head((0.37, 0.11, 0.205), 90.0, 200_000_000)
    priors_moved = ex._relock_constellation_priors()
    assert len(priors_moved) == 1 and priors_moved[0].valid
    np.testing.assert_allclose(priors_moved[0].rot, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(priors_moved[0].trans, [0.020, -0.010, 0.005], atol=1e-9)


def _setup_constellation_exec(setup, *, profile: str = "scalp_rigid"):
    from tatbot_session.constellation import ConstellationReference

    ex = setup.ex
    ex.clock = Ticking(50.0)
    ex.stack["hardware"] = "real"
    ex.stack["page"]["source"] = "constellation"
    ex.stack["page"]["track"] = {"mode": "correct", "stop_m": 0.005, "hover_stop": True}
    ex.stack["page"]["surface"] = {"mode": "fitted"}

    corners = {
        414: np.array([[0.30, 0.012, 0.05], [0.312, 0.012, 0.05], [0.312, 0.00, 0.05], [0.30, 0.00, 0.05]]),
        415: np.array([[0.34, 0.032, 0.05], [0.352, 0.032, 0.05], [0.352, 0.02, 0.05], [0.34, 0.02, 0.05]]),
        444: np.array([[0.30, 0.052, 0.05], [0.312, 0.052, 0.05], [0.312, 0.04, 0.05], [0.30, 0.04, 0.05]]),
        445: np.array([[0.34, 0.062, 0.05], [0.352, 0.062, 0.05], [0.352, 0.05, 0.05], [0.34, 0.05, 0.05]]),
    }
    ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    init_frame = np.eye(4, dtype=float)
    init_frame[:3, 3] = [0.32, 0.03, 0.05]
    program = {"ops": [CLEAR_LINE], "page": {"kind": "constellation", "constellation": {
        "profile": profile, "frame": init_frame.tolist(), "reference": ref.to_dict(),
        "marker_sizes_m": {str(m): 0.012 for m in corners},
    }}}
    ex.setup_page(program, False, setup.ledger)
    return ex, program, corners


@pytest.fixture
def constellation_watch(setup, monkeypatch):
    """A set-up page on a node with only the ROS constellation history interface."""
    import copy

    from tatbot_session.constellation import OverheadObservation

    setup.ex.stack = copy.deepcopy(setup.ex.stack)
    monkeypatch.delattr(FakeNode, "measured_marks")
    ex, program, corners = _setup_constellation_exec(setup)
    history = []
    ex.node.measured_constellations = lambda arm, since: [(t, obs) for t, obs in history if t > since]
    monkeypatch.setattr(ex, "workspace", lambda: {})
    ex._goal_page(program, [], False, setup.ledger)

    def expose(t, offset, *, ids=None, rotation=None):
        rot = np.eye(3) if rotation is None else rotation
        points = {m: c @ rot.T + offset for m, c in corners.items() if ids is None or m in ids}
        history.append((t, OverheadObservation(points)))

    return ex, expose


def test_constellation_approach_stops_on_its_own_hovers_slide(constellation_watch, setup, monkeypatch):
    ex, expose = constellation_watch
    ex.clock.t = 51.0
    ex._hovered(CLEAR_LINE)
    expose(51.5, [0.012, 0., 0.])
    ex.machine = Switch()
    tick = _dispatched_tick(ex, monkeypatch, setup, 52.)
    tick(0)
    assert not ex.machine.on
    assert "12.0 mm off the approaching stroke" in ex._stop_why
    assert ex._afresh


def test_constellation_approach_consumes_only_eligible_exposures(constellation_watch):
    ex, expose = constellation_watch
    ex.node.first_constellation_after_retirement = lambda: 52.
    ex.clock.t = 50.5
    ex._hovered(LINE2)
    expose(51., [0.030, 0., 0.])  # retired
    expose(52., [0.030, 0., 0.])  # before this stroke's dispatch
    ex.clock.t = 52.5
    slide = ex._approach_slide(CLEAR_LINE)
    expose(53., [0.030, 0., 0.], ids={414})
    expose(54., [0., 0., 0.008])  # depth scatter alone says nothing about slide
    ex.clock.t = 54.
    assert slide() == ""
    expose(55., [0.012, 0., 0.])
    ex.clock.t = 55.
    assert "12.0 mm" in slide(advance=False)
    assert "12.0 mm" in slide()
    assert slide() == ""


def test_constellation_slide_reads_a_late_shove_that_the_median_since_the_hover_outvotes(constellation_watch):
    """The depth hold's overhead watch (codex review B2): 20 still exposures through a long dwell, then 3 shifted
    12 mm. The median since the hover stays on the still ones (_seen_off_constellation reads no move); the slide
    reads each new exposure on its own and stops at the first shifted one, across any number of polls."""
    ex, expose = constellation_watch
    ex.clock.t = 50.5
    ex._hovered(CLEAR_LINE)
    slide = ex._approach_slide(CLEAR_LINE)
    for k in range(20):
        expose(51. + k, [0.0003, 0., 0.])
        ex.clock.t = 51. + k
        assert slide() == ""
    for k in range(3):
        expose(71. + k, [0.012, 0., 0.])
    ex.clock.t = 74.
    assert ex._seen_off_constellation(np.asarray(CLEAR_LINE["points_m"], float)) is None
    assert "12.0 mm off the approaching stroke" in slide()


@pytest.mark.parametrize("wrist", [False, True], ids=["overhead", "overhead-and-wrist"])
@pytest.mark.parametrize("move", ["rise", "tilt", "turn", "still"])
def test_depth_hold_confirms_recent_overhead_motion(constellation_watch, wrist, move):
    """A wrist tick can notice each individual exposure while the overhead still needs several to confirm motion."""
    from scipy.spatial.transform import Rotation

    ex, expose = constellation_watch
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    ex.clock.t = 50.5
    ex._hovered(CLEAR_LINE)
    ex.machine = Switch()
    ex.machine.set(True)
    ex.tracker = StubTracker([0.0, 0.0]) if wrist else None
    if wrist:
        ex._chain_snap = ex.tracker.snapshot()
    times = np.arange(46) * 0.5
    traj = SimpleNamespace(t=times, phase=np.full(len(times), ex_mod.P.PHASE_DRAW), arc_m=np.zeros(len(times)))
    tick = ex._hold_ticker({"ops": [CLEAR_LINE]}, CLEAR_LINE, traj, ex._approach_slide(CLEAR_LINE))
    rotation = Rotation.from_euler("z" if move == "turn" else "y", 8, degrees=True).as_matrix()
    pivot = ex.used()[:3, 3]
    for i, t in enumerate(times):
        ex.clock.t = 51.0 + t
        if i % 2 == 0:
            offset = np.array([0.0, 0.0, 0.001 * (-1) ** (i // 2)])
            rot = None
            if i >= 40 and move in ("tilt", "turn"):
                rot, offset = rotation, pivot - rotation @ pivot
            elif i >= 40 and move == "rise":
                offset[2] = 0.012
            expose(ex.clock.t, offset, rotation=rot)
        tick(i)
        if i < 40 or move == "still":
            assert ex._stop_why is None and ex.machine.on
    if move != "still":
        assert ex.machine.is_off() and "overhead" in ex._stop_why
        assert {"rise": "+12.0 mm along its normal", "tilt": "tilted 8.0 deg", "turn": "8.0 deg"}[move] in ex._stop_why


@pytest.mark.parametrize("offset", [[0.012, 0., 0.], [0., 0., 0.009]])
def test_constellation_setup_watch_needs_consecutive_recent_poses(constellation_watch, offset):
    ex, expose = constellation_watch
    ex._watching = True
    expose(49., offset)  # before the new reference
    expose(51., offset)
    ex.clock.t = 51.
    ex._setup_watch()
    expose(52., [0., 0., 0.])
    expose(53., offset)
    expose(54., offset)
    ex.clock.t = 54.
    ex._setup_watch()  # a still exposure among the newest three
    expose(55., offset)
    ex.clock.t = 55.
    with pytest.raises(ex_mod.SheetMoved, match="overhead"):
        ex._setup_watch()
    assert ex._afresh
    ex.clock.t = 61.
    assert ex._overhead_moved() == ""


def test_existing_hold_travel_stops_on_two_large_overhead_slides(setup, monkeypatch):
    ex = _retracking(setup, monkeypatch)
    ex.stack["page"]["track"]["stop_m"] = 0.005
    ex.clock, ex._watching = Ticking(30.), True
    still = _tile_seen()[0]
    setup.node.marks = [(float(t), still) for t in range(20, 31)]
    ex._watch_from({"ops": [LINE]})
    check = ex._hold_travel_stop()
    setup.node.marks.append((31., _tile_seen(dx=0.028)[0]))
    ex.clock.t = 31.
    assert not check()
    setup.node.marks.append((32., _tile_seen(dx=0.041)[0]))
    ex.clock.t = 32.
    with pytest.raises(ex_mod.SheetMoved, match="the overhead read the sheet"):
        check()
    assert ex._afresh


def test_constellation_hold_confirms_two_large_slides_only_at_an_existing_hold(constellation_watch):
    ex, expose = constellation_watch
    ex._watching = True
    ex.stack["page"].setdefault("track", {})["stop_m"] = 0.005
    for stamp, dx in [(51., 0.028), (52., 0.), (53., 0.041)]:
        expose(stamp, [dx, 0., 0.])
    ex.clock.t = 53.
    ex.page_record["touches"] = [{"xy": [0., 0.]}]
    ex._setup_watch()  # a single outlier on each side of a stationary exposure
    expose(54., [0.012, 0., 0.])
    ex.clock.t = 54.
    ex._setup_watch()  # one of the pair is only moderately off
    expose(55., [0., 0., 0.])
    expose(56., [0.028, 0., 0.])
    expose(57., [0.041, 0., 0.])
    ex.clock.t = 57.
    ex.page_record["touches"] = []
    ex._setup_watch()  # initial setup keeps its ordinary consensus
    ex.page_record["touches"] = [{"xy": [0., 0.]}]
    with pytest.raises(ex_mod.SheetMoved, match="the overhead read the sheet"):
        ex._setup_watch()
    assert ex._afresh


def test_constellation_setup_watch_confirms_two_tilts_at_existing_hold(constellation_watch):
    from scipy.spatial.transform import Rotation

    ex, expose = constellation_watch
    ex._watching = True
    ex.page_record["touches"] = [{"xy": [0., 0.]}]
    ex.slid[:3, 3] = [0.030, 0., 0.]
    expose(51., ex.slid[:3, 3])
    expose(52., ex.slid[:3, 3])
    ex.clock.t = 52.
    assert ex._overhead_moved() == ""  # both exposures agree with the followed page
    roll = Rotation.from_euler("x", 8., degrees=True).as_matrix()
    centre = ex.used()[:3, 3]
    offset = centre - roll @ centre + roll @ ex.slid[:3, 3]
    expose(53., offset, rotation=roll)
    ex.clock.t = 53.
    assert ex._overhead_moved() == ""
    expose(54., offset, rotation=roll)
    ex.clock.t = 54.
    assert "tilted 8.0 deg" in ex._overhead_moved()


def test_constellation_placement_checks_strokes_where_page_trim_draws_them(setup):
    """The sticker guard checks the strokes on used(), the page set up moved by page.trim: CLEAR_LINE ends 6.5 mm
    short of sticker 415's quiet zone + margin, so a 7 mm trim along page x carries it in and the placement is
    refused, and the same trim along -x keeps it clear."""
    import copy

    setup.ex.stack = copy.deepcopy(setup.ex.stack)   # the fixture's stack is the module's STACK: copy before mutating
    ex, program, _ = _setup_constellation_exec(setup)   # trim 0: placed

    def trimmed(xy):
        ex.stack["page"]["trim"] = {"xarm": xy}

    trimmed([0.007, 0.0])
    with pytest.raises(RuntimeError, match="constellation placement refused: stroke s0000 overlaps fiducial sticker 415"):
        ex.setup_page(program, False, setup.ledger)
    trimmed([-0.007, 0.0])
    ex.setup_page(program, False, setup.ledger)
    assert ex.page_record["source"] == "constellation"


def test_constellation_wait_still_overhead_poses_and_single_marker_rejection(setup):
    """_wait_still in constellation mode uses RETRACK_POSES overhead frames (no 5 s blind sleep)
    and rejects 1-marker depth noise frames until 5 >=2-marker frames settle."""
    from tatbot_session.constellation import OverheadObservation

    ex, program, corners = _setup_constellation_exec(setup)
    history: list[tuple[float, OverheadObservation]] = []
    retired_at = [0.0]
    ex.node.constellation_cursor = lambda: ex.clock.now()
    ex.node.retire_constellation = lambda: retired_at.__setitem__(0, ex.clock.now())
    ex.node.first_constellation_after_retirement = lambda: retired_at[0] + 0.01
    ex.node.constellation_last_seen_at = lambda since=-np.inf: max((t for t, _ in history if t > since), default=None)
    ex.node.measured_constellations = lambda arm, since: [(t, o) for t, o in history if t > since]
    ex.node.camera_page = lambda arm: pytest.fail("must not call camera_page in constellation mode")

    slept = []
    orig_sleep = ex.clock.sleep

    def step_sleep(dt: float):
        slept.append(dt)
        orig_sleep(dt)
        now = ex.clock.now()
        if len(slept) <= 5:
            # 1-marker frames must be rejected (no yaw constraint)
            history.append((now, OverheadObservation({414: corners[414] + [0.02, 0.0, 0.0]})))
        else:
            # Partial subsets (>= 2 markers) at new settled position (+20 mm X)
            subset = (414, 415) if len(slept) % 2 == 0 else (444, 445, 414)
            history.append((now, OverheadObservation({m: corners[m] + [0.02, 0.0, 0.0] for m in subset})))

    ex.clock.sleep = step_sleep
    ex._wait_still(program, setup.ledger)
    assert slept == [1.0] * 10
    assert ex._still_from > 50.0


def _render_constellation_bgr(corners: dict[int, np.ndarray], t_bc: np.ndarray, k: np.ndarray) -> np.ndarray:
    import cv2
    from tatbot_session.constellation import CameraIntrinsics, project_points

    img = np.full((720, 1280, 3), 230, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    src = np.array([[0, 0], [64, 0], [64, 64], [0, 64]], np.float32)
    intr = CameraIntrinsics(k)
    for tag_id, c4 in corners.items():
        uv = np.asarray(project_points(c4, t_bc, intr), np.float32)
        marker = draw_marker(dictionary, tag_id, 64)
        h_mat = cv2.getPerspectiveTransform(src, uv)
        warped = cv2.warpPerspective(marker, h_mat, (1280, 720), borderValue=230)
        mask = cv2.warpPerspective(np.full((64, 64), 255, np.uint8), h_mat, (1280, 720), borderValue=0) > 0
        img[mask] = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)[mask]
    return img


def test_constellation_wait_still_wrist_fallback_with_peel_exclusion_and_100mm_shift(setup, tmp_path, monkeypatch):
    """During overhead blackout, _wait_still falls back to _wrist_still / _wrist_sheet with peeled marker excluded
    and a 100 mm constellation shift."""
    from tatbot_session import inspect as ins

    ex, program, corners = _setup_constellation_exec(setup)
    ex.run_dir = tmp_path
    ex._sync_constellation_exclude([415])
    ex.node.constellation_cursor = lambda: ex.clock.now()
    ex.node.retire_constellation = lambda: None
    ex.node.first_constellation_after_retirement = lambda: 0.0
    ex.node.constellation_last_seen_at = lambda since=-np.inf: None
    ex.node.measured_constellations = lambda arm, since: []
    ex.node.camera_page = lambda arm: pytest.fail("must not call camera_page")

    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    t_bc = np.eye(4, dtype=float)
    t_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bc[:3, 3] = [0.42, 0.03, 0.22]
    # Shift by +100 mm in X, and shift peeled marker 415 by 50 mm separately (must be ignored by exclusion)
    shifted = {m: c + ([0.15, 0.0, 0.0] if m == 415 else [0.10, 0.0, 0.0]) for m, c in corners.items()}
    bgr = _render_constellation_bgr(shifted, t_bc, k)
    depth_m = np.full((720, 1280), 0.17, np.float32)
    meta = {"color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5}, "depth_units_m": 1.0, "aligned_to_color": True}

    fake_cam = SimpleNamespace(
        depth_metadata=meta, raw_depth=[depth_m],
        grab_both=lambda n, fresh=True: ([bgr] * n, [depth_m] * n),
    )
    monkeypatch.setattr(ins, "session_role", lambda: "wrist_1")
    monkeypatch.setattr(ins, "camera_frame", lambda arm: "wrist_1_optical")
    ex.kin = SimpleNamespace(fk=lambda q: np.eye(4), frame=lambda q, f: t_bc)
    monkeypatch.setattr(ex, "tracks", lambda: True)
    ex.tracker = SimpleNamespace(cam=fake_cam, cal=None, correcting=True)

    ex._wait_still(program, setup.ledger)
    assert ex._wrist_role == "wrist_1"
    rows = [json.loads(line) for line in (ex.run_dir / "wait.jsonl").read_text().splitlines()]
    assert any(r.get("ended_by") == "wrist_1" for r in rows)
    assert any(r.get("centre_m") is not None and abs(r["centre_m"][0] - 0.42) < 0.002 for r in rows)
    assert any("rms_px" in r and "rms_m" not in r for r in rows if r.get("camera") == "wrist_1")


def test_constellation_away_retreat_moving_and_body_ends_wait(setup, monkeypatch):
    """away.retreat_s, away.moving_s, and _body_ends_wait operate in constellation mode without camera_page."""
    from tatbot_session import body

    ex, program, _ = _setup_constellation_exec(setup)
    ex._on_person = True
    ex.stack["page"]["track"]["away"] = {"retreat_s": 2.0, "moving_s": 5.0, "carry_m": 0.15, "say_s": 10.0}
    ex.stack["page"]["body"] = {"mode": "shorten"}
    ex.node.constellation_cursor = lambda: ex.clock.now()
    ex.node.retire_constellation = lambda: None
    ex.node.first_constellation_after_retirement = lambda: 0.0
    ex.node.constellation_last_seen_at = lambda since=-np.inf: None
    ex.node.measured_constellations = lambda arm, since: []
    ex.node.camera_page = lambda arm: pytest.fail("must not call camera_page")
    ex.node.choose_sheet = lambda arm, xy: pytest.fail("must not call choose_sheet")
    ex.node.base_from_world = lambda arm: np.eye(4)
    ex.node.body = body.Watch()
    monkeypatch.setattr(ex.node.body, "back", lambda now, since, near: "hand steady")
    monkeypatch.setattr(ex, "_wrist_sheet", lambda prog: None)

    ex._wait_still(program, setup.ledger)
    events = [text for _, _, text in setup.node.events]
    assert any("no camera reads the sheet" in t for t in events)
    assert any("hand steady: the wait ends" in t for t in events)


def test_over_a_practice_part_the_person_behind_the_bench_is_not_read(setup):
    """No program of silicone, and none told practice, reads the body observer or the head tracker: not to end a wait,
    not in its log, not as a constellation's prior, not for a way or a heading."""
    ex, node = setup.ex, setup.node
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "body": {"mode": "shorten"}}}
    ex.clock, ex.camera, ex._still_from = Ticking(100.0), np.eye(4), 90.0
    node.base_from_world = lambda arm: np.eye(4)

    def asked(*a, **k):
        pytest.fail("the person was read")

    node.body = SimpleNamespace(back=asked, read=asked, bones=asked, before=asked)
    ex._on_person = False
    ex._body_since = 0.0
    assert ex._body_ends_wait() == "" and ex._person() is None
    ex._note_body(90.0, "the stack reads the sheet still")
    assert not any("body" in t for _, _, t in node.events)
    ex._constellation_head_ref, node.head_prior = np.eye(4), asked
    assert ex._relock_constellation_priors() == []


def test_constellation_refresh_page_and_moved_off_work_never_call_camera_page(setup, monkeypatch):
    """refresh_page and moved_off_work detect constellation moves and trigger _reacquire_move without camera_page."""
    from tatbot_session.constellation import OverheadObservation

    ex, program, corners = _setup_constellation_exec(setup)
    ex.clock.sleep(2.0)
    obs = [OverheadObservation({m: c + [0.012, 0.0, 0.0] for m, c in corners.items()})]
    ex.node.measured_constellations = lambda arm, since: [(51.0, o) for o in obs]
    ex.node.first_constellation_after_retirement = lambda: 0.0
    ex.node.camera_page = lambda arm: pytest.fail("must not call camera_page")

    ex._watch_pts = ex._drawing(program)
    why_off = ex.moved_off_work()
    assert "constellation overhead reads the sheet" in why_off

    reacq = []
    monkeypatch.setattr(ex, "_reacquire_move", lambda prog, ledg, why, op_id="": reacq.append(why))
    ex.refresh_page(program, setup.ledger, "s0000")
    assert len(reacq) == 1 and "constellation overhead" in reacq[0]


def test_constellation_midstroke_peel_gate_triggers_reacquire_move(setup, monkeypatch):
    """Mid-stroke _read_under stops and sets _afresh=True on peel stop, triggering _reacquire via _leave_stopped."""
    ex, program, _ = _setup_constellation_exec(setup)
    ex.machine = SimpleNamespace(on=False, set=lambda on: None, is_off=lambda: True)
    ex.tracker = SimpleNamespace(while_drawing=lambda op, arc: False, correcting=True,
                                 drawing_tilt={}, drawing_tilt_step={})
    ex._peel_reacquire_why = "constellation sticker peel gate ({415: 18.2, 444: 19.1})"
    reacq = []
    monkeypatch.setattr(ex, "_reacquire", lambda prog, ledg, why, op_id="": reacq.append((bool(ex._afresh), why)))

    ex._read_under(CLEAR_LINE, SimpleNamespace(t=[1.0], arc_m=[0.005]), 0, {"moved": 0.0})
    assert ex._stop_why is not None and "peel gate" in ex._stop_why and ex._afresh is True
    ex._leave_stopped(program, CLEAR_LINE, 0.005, False, setup.ledger)
    assert len(reacq) == 1 and reacq[0][0] is True and "peel gate" in reacq[0][1]


def test_hover_peel_hard_stop_single_reacquire_no_second_view_and_afresh_when_stop_m_zero(setup, monkeypatch):
    """Hover peel hard-stop returns immediately from _hover_stop without calling _unread_hover/_second_view,
    triggering _reacquire_move exactly once with _afresh=True even when stop_m == 0."""
    ex, program, _ = _setup_constellation_exec(setup)
    ex.stack["page"]["track"]["stop_m"] = 0.0
    ex._afresh = False
    ex._hover_on = lambda: True
    ex._joins = lambda op, arc: False
    ex._pre_travel = lambda op: None
    ex._second_view = lambda *a, **k: pytest.fail("_second_view must not be called on hover peel hard-stop")
    ex.refresh_page = lambda *a, **k: None
    ex._off_plan = lambda *a, **k: None
    ex._off_clear = lambda *a, **k: None
    ex._watch_sheet = lambda *a, **k: None
    ex._measured_lately = lambda *a, **k: False
    ex._look_over = lambda *a, **k: None
    ex._stroke_hold = lambda *a, **k: None
    ex._moved_meanwhile = lambda *a, **k: False
    ex.tracker = SimpleNamespace(
        field=SimpleNamespace(jump=lambda *a: 0.0, samples=[]),
        constellation=ex._constellation_tracker,
        log_ready=lambda: None,
    )

    def peel_measure(*a, **k):
        ex._peel_reacquire_why = "constellation sticker peel gate ({414: 22.0, 415: 19.0})"
        return None

    ex._measure_over = peel_measure
    reacquires = []
    ex._reacquire_move = lambda prog, ledg, why, op_id="": reacquires.append((bool(ex._afresh), why))

    ok = ex._over_start(program, CLEAR_LINE, 0, 0.0, setup.ledger, True)
    assert ok is False
    assert len(reacquires) == 1
    assert reacquires[0][0] is True and "peel gate" in reacquires[0][1]


def test_constellation_away_filters_single_tag_noise_and_guards_measured_pages(setup, monkeypatch):
    """_left_at/_while_away ignore stray single-tag constellation detections, and constellation mode never
    invokes node.measured_pages via _follow_unread/sheet_slide/Tracker._overhead."""
    from tatbot_session.constellation import OverheadObservation
    from tatbot_session.track import Tracker

    ex, program, corners = _setup_constellation_exec(setup)
    # Away timer must ignore stray 1-tag frames in both _left_at and _while_away
    ex.stack["page"]["track"]["away"] = {"retreat_s": 2.0, "moving_s": 5.0, "carry_m": 0.15, "say_s": 10.0}
    ex.clock = Ticking(100.0)
    ex.overhead_at = 50.0
    ex.node.measured_constellations = lambda arm, since: [(99.5, OverheadObservation({414: corners[414]}))]
    ex.node.first_constellation_after_retirement = lambda: 0.0
    # Only 1-tag reading at 99.5 -> ignored by _left_at (falls back to began=97.0 -> gone)
    assert ex._left_at(97.0) == 97.0
    # In _while_away, stray 1-tag reading does not flip until away from inf
    until, _, _ = ex._while_away(program, 97.0, 100.0, 100.0)
    assert until == float("inf")

    # _follow_unread, sheet_slide, and Tracker._overhead never call node.measured_pages in constellation mode
    ex.marks = None
    ex.node.measured_pages = lambda *a, **k: pytest.fail("must not call measured_pages in constellation mode")
    ex._follow_unread(program, CLEAR_LINE, setup.ledger)
    assert ex.sheet_slide() is None
    trk = Tracker.__new__(Tracker)
    trk.ex = ex
    assert trk._overhead(ex.used()) is None


def test_moved_by_constellation_ignores_uncalibrated_and_collinear_roll_noise_but_detects_real_move(setup):
    """_moved_by_constellation ignores uncalibrated markers & 2-marker roll jitter (<2 mm, <1 deg),
    while detecting +12 mm translation and 10 deg in-plane yaw."""
    from scipy.spatial.transform import Rotation
    from tatbot_session.constellation import ConstellationReference, OverheadObservation

    ex, program, _ = _setup_constellation_exec(setup, profile="forearm_medium")
    # 415/471 collinear along X-Y, 469/473 off-center 47 mm pair 150 mm from origin; only 415 & 471/469/473 calibrated
    def sq(cx: float, cy: float, cz: float = 0.05, s: float = 0.012) -> np.ndarray:
        h = 0.5 * s
        return np.array([[cx - h, cy - h, cz], [cx + h, cy - h, cz], [cx + h, cy + h, cz], [cx - h, cy + h, cz]])

    corners = {415: sq(0.31, 0.06, s=0.020), 471: sq(0.45, 0.08, s=0.020), 469: sq(0.37, 0.21), 473: sq(0.415, 0.20)}
    ex.clock.sleep(1.0)
    obs_t = ex.clock.now() - 0.2
    # 1) Partial bias {415} only -> uncalibrated {469, 473} with 15 mm bias must NOT trigger false move
    ex._constellation_ref = ConstellationReference(corners, {415: np.zeros((4, 3))})
    ex.node.first_constellation_after_retirement = lambda: 0.0
    ex.node.measured_constellations = lambda arm, since: [(
        obs_t,
        OverheadObservation({469: corners[469] + [0.005, 0.015, 0.003], 473: corners[473] + [0.004, 0.014, 0.002]}),
    )]
    ex.camera = np.eye(4, dtype=float)
    ex.camera[:3, 3] = [0.38, 0.07, 0.05]
    ex.slid = np.eye(4, dtype=float)
    draw_pts = np.array([[-0.02, -0.02], [0.02, 0.02]])
    assert ex._moved_by_constellation(draw_pts) == ""

    # 2) Full bias, noisy 2-marker off-center pair [469, 473] with out-of-plane slope -> < 2 mm & < 1 deg (no move)
    ex._constellation_ref = ConstellationReference(corners, {m: np.zeros((4, 3)) for m in corners})
    ex.node.measured_constellations = lambda arm, since: [(
        obs_t,
        OverheadObservation({
            469: corners[469] + np.array([[0.0, 0.0, 0.0015], [0.0, 0.0, 0.0015], [0.0, 0.0, 0.0025], [0.0, 0.0, 0.0025]]),
            473: corners[473] + np.array([[0.0, 0.0, -0.0015], [0.0, 0.0, -0.0015], [0.0, 0.0, -0.0005], [0.0, 0.0, -0.0005]]),
        }),
    )]
    assert ex._moved_by_constellation(draw_pts) == ""

    # 3) Real +12 mm translation on 2 markers -> triggers move
    ex.node.measured_constellations = lambda arm, since: [(
        obs_t,
        OverheadObservation({415: corners[415] + [0.012, 0.0, 0.0], 471: corners[471] + [0.012, 0.0, 0.0]}),
    )]
    why_t = ex._moved_by_constellation(draw_pts)
    assert "constellation overhead reads the sheet" in why_t and "12.0 mm" in why_t

    # 4) Real 10 deg in-plane yaw on 2 markers -> triggers move
    r_yaw = Rotation.from_euler("z", 10.0, degrees=True).as_matrix()
    ctr = 0.5 * (corners[415].mean(axis=0) + corners[471].mean(axis=0))
    ex.node.measured_constellations = lambda arm, since: [(
        obs_t,
        OverheadObservation({m: (corners[m] - ctr) @ r_yaw.T + ctr for m in (415, 471)}),
    )]
    why_r = ex._moved_by_constellation(draw_pts)
    assert "constellation overhead reads the sheet" in why_r and "10.0 deg" in why_r


@pytest.mark.parametrize("pen_height_m, expected_look_m", [
    (0.0017, 0.015),   # riding: 1.7 + 10 + 15 = 26.7 mm <= LOOK_MAX_HEIGHT_M (28 mm), unchanged
    (0.006, 0.012),    # 6 mm rehearsal: 6 + 10 + 12 = 28.0 mm
    (0.010, 0.008),    # 10 mm rehearsal: 10 + 10 + 8 = 28.0 mm (avoids outer-ring clipping at 35 mm)
    (0.014, 0.004),    # 14 mm rehearsal: 14 + 10 + 4 = 28.0 mm (previously 39.0 mm -> clipped SUPPORT_M = 40 mm!)
    (0.019, 0.0),      # 19 mm rehearsal: hover is already 29 mm, still runs _look_over at hover before _stroke_hold
])
def test_look_over_caps_total_height_so_high_standoff_never_clips_gauge_support_ring(
        setup, monkeypatch, pen_height_m, expected_look_m):
    """_look_over bounds pen.height_m + approach.standoff_m + look_m to LOOK_MAX_HEIGHT_M (28 mm) so high-standoff
    rehearsals (e.g. 14 mm + 10 mm + 15 mm = 39 mm > sqrt(SUPPORT_M^2 - CORE_M^2) = 39.19 mm on convex flanks)
    keep 100% of the [8, 20] mm ring inside gauge.SUPPORT_M while preserving full 15 mm look_m on riding strokes."""
    from tatbot_session import gauge

    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.motion = {**ex.motion, "approach": {**ex.motion["approach"], "standoff_m": 0.010}}
    ex.pen = SimpleNamespace(height_m=pen_height_m)
    ex.stack["page"]["track"] = {"look_m": 0.015}
    looks = []
    ex.tracker = SimpleNamespace(cam=object(), correcting=False, skin_here=lambda: _level_ring(0.0002))
    monkeypatch.setattr(ex, "surface", _level_surface)
    monkeypatch.setattr(ex, "plan_hover", lambda op, seed, snap, from_arc=0.0, look=0.0: looks.append(look))
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    op = _stroke_at("s0002", 0.0, 0.0)
    ex._look_over({"ops": [op]}, op, 0.0, setup.ledger)
    assert looks == [pytest.approx(expected_look_m, abs=1e-9)]
    total_h = pen_height_m + 0.010 + looks[0]
    outer_ring = gauge.CORE_M + gauge.RING_M
    assert np.hypot(total_h, outer_ring) < gauge.SUPPORT_M - 0.004   # full [8, 20] mm ring stays well inside 40 mm
    said = [t for _, _, t in setup.node.events if "s0002's look" in t]
    assert said and f"{expected_look_m * 1e3:.0f} mm over its hover" in said[-1]
    # Disabled look_m (0.0) still skips _look_over completely.
    looks.clear()
    ex.stack["page"]["track"] = {"look_m": 0.0}
    ex._look_over({"ops": [op]}, op, 0.0, setup.ledger)
    assert looks == []


def test_fixed_mode_rejects_constellation_active_even_with_constellation_program(setup, monkeypatch, tmp_path):
    """With stack page.source == 'fixed', default-compiled constellation programs (page.kind == 'constellation')
    must never hijack _is_constellation_active, _wait_still, _sheet_may_have_left, or _watch_sheet."""
    import tatbot_ink
    from tatbot_contracts.artwork import freeze_artwork
    from tatbot_contracts.paths import freeze_program
    from tatbot_session.track import Tracker

    geom = {
        "canvas_m": {"width": 0.02, "height": 0.02},
        "inks": [{"id": "black", "color_srgb": [0.0, 0.0, 0.0]}],
        "layers": [{
            "id": "layer-0", "ink_id": "black",
            "elements": [{"id": "path-0-0", "kind": "path", "closed": False, "fill": False,
                          "width_m": 0.0005, "deposition": 1, "points_m": [[0.002, 0.01], [0.018, 0.01]]}],
        }],
        "negative_space_masks": [],
    }
    prog_doc = freeze_program(geom, source_sha256="a" * 64, name="fixture", adapter="dbv3-batik-paths/1")[0]
    art = freeze_artwork(
        prog_doc, name="fixture",
        source={"kind": "fixture", "identifier": "synthetic-paths", "license": None,
                "attribution": None, "generation": None},
        conversion={"adapter": "dbv3-batik-paths/1", "recipe_sha256": "b" * 64, "chord_error_m": 0.000005},
    )
    art_path = tmp_path / "art.json"
    art_path.write_text(json.dumps(art))
    compiled = tatbot_ink.compile(art_path, repo=Path(__file__).resolve().parents[3])
    assert compiled["page"]["kind"] == "constellation"

    ex = setup.ex
    ex.stack["page"]["source"] = "fixed"
    ex.stack["page"]["track"] = {"mode": "correct"}
    ex.page_record = {"source": "fixed"}
    ex.node.page_pose_live = False
    ex.camera = np.eye(4)
    ex.overhead = np.eye(4)
    ex.marks = None

    assert ex._is_constellation_active(compiled) is False
    assert ex._is_constellation_active() is False
    assert Tracker._constellation_page_active(ex) is False

    slept = []
    monkeypatch.setattr(ex.clock, "sleep", lambda dt: slept.append(float(dt)))
    monkeypatch.setattr(ex, "_settled_moves", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("_settled_moves must not run in fixed mode")))
    ex._wait_still(compiled, setup.ledger)
    assert slept == [ex.STILL_WAIT_S]

    monkeypatch.setattr(ex, "_constellation_overhead_poses", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("_constellation_overhead_poses must not run in fixed mode")))
    monkeypatch.setattr(ex.node, "camera_page", lambda arm: (np.eye(4), {"source": "fixed"}))
    assert ex._sheet_may_have_left(compiled, setup.ledger) is False

    followed = []
    monkeypatch.setattr(ex, "tracks", lambda: True)
    monkeypatch.setattr(ex, "_hover_on", lambda: False)
    monkeypatch.setattr(ex, "_follow_overhead", lambda *a, **k: followed.append("follow_overhead"))
    ex._watch_sheet(compiled, LINE, 0.0, setup.ledger)
    assert followed == ["follow_overhead"]

    ex.stack["page"]["source"] = "constellation"
    assert ex._is_constellation_active(compiled) is True
    assert Tracker._constellation_page_active(ex) is True


def test_curved_second_look_elevates_to_safe_height_and_still_outlier_does_not_false_stop(setup, monkeypatch):
    """On a curved page, _second_look after a held hover must travel at elevated clearance (look_m / preserving
    current height over skin up to LOOK_MAX_HEIGHT_M) rather than descending toward possibly-moved skin, while
    a single-frame wrist outlier on a still curved skin still takes _second_look and does not false-stop."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.motion = {**ex.motion, "approach": {**ex.motion["approach"], "standoff_m": 0.010}}
    ex.pen = SimpleNamespace(height_m=0.0017)
    ex.stack["page"]["track"] = {
        "mode": "correct", "hover_stop": True, "second_view_m": 0.005, "stop_m": 0.005, "look_m": 0.015,
    }
    ex.marks = None
    op = _stroke_at("s0002", -0.02165, -0.017)

    looks, hovers, reacquired = [], [], []

    class Field:
        samples = [1]

        def jump(self, after=-np.inf):
            return 0.017 if hovers == ["s0002-hover"] else 0.0

        def sheet(self):
            return np.eye(3)

    verdicts = ["held", "added"]
    ex.tracker = SimpleNamespace(
        correcting=True, field=Field(), skin=None,
        snapshot=lambda: None,
        hover_begins=lambda: None,
        at_hover=lambda name, op_id, plan_xy: hovers.append(name) or verdicts.pop(0),
    )
    monkeypatch.setattr(ex, "_hover_on", lambda: True)
    monkeypatch.setattr(ex, "_pre_travel", lambda o: None)
    monkeypatch.setattr(ex, "_set_up_over", lambda *a, **k: False)
    monkeypatch.setattr(ex, "_reacquire_move", lambda *a, **k: reacquired.append(a))
    monkeypatch.setattr(ex, "_reacquire", lambda *a, **k: reacquired.append(a))
    monkeypatch.setattr(ex, "plan_hover", lambda o, seed, snap, from_arc=0.0, look=0.0: looks.append(look) or "plan")
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())

    # 1) Single-frame outlier on still curved skin (right after touch hold): hover2 elevates to look_m = 0.015, no stop.
    ex._held_for = op["id"]
    ex._hover_stop({"ops": [op]}, op, 0.0, setup.ledger, 0)
    assert hovers == ["s0002-hover", "s0002-hover2"]
    assert looks == [pytest.approx(0.015, abs=1e-9)]
    assert reacquired == []

    # 2) Even when look_m is 0.0, _second_look preserves current tip height over fitted surface (never descends).
    looks.clear()
    ex.stack["page"]["track"]["look_m"] = 0.0
    ex.camera = np.eye(4)
    monkeypatch.setattr(ex, "tcp", lambda q=None: np.eye(4))
    monkeypatch.setattr(ex, "_over", lambda pt, page=None: 0.016)
    ex.tracker.at_hover = lambda name, op_id, plan_xy: "added"
    assert ex._second_look(op, np.array([-0.02165, -0.017]), "held", 0.0, setup.ledger) == "added"
    assert looks == [pytest.approx(0.016 - 0.0117, abs=1e-9)]

    # 3) On a flat page (_curved() False), _second_look keeps look = 0.0.
    looks.clear()
    monkeypatch.setattr(ex, "_curved", lambda: False)
    assert ex._second_look(op, np.array([-0.02165, -0.017]), "held", 0.0, setup.ledger) == "added"
    assert looks == [0.0]


@pytest.mark.parametrize("mode", ["constellation", "marks"])
def test_held_hover_corroborated_by_fresh_overhead_retracts_immediately_without_second_look(setup, monkeypatch, mode):
    """When a held wrist hover reads past stop_m AND fresh overhead independently corroborates an in-plane move
    past stop_m / MOVED_RAD, retract immediately without traveling to hover2. When overhead is still, purely
    out-of-plane tilted, or occluded, fall through to safe-height _second_look with zero added false stops."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.motion = {**ex.motion, "approach": {**ex.motion["approach"], "standoff_m": 0.010}}
    ex.pen = SimpleNamespace(height_m=0.0017)
    ex.stack["page"]["track"] = {
        "mode": "correct", "hover_stop": True, "second_view_m": 0.005, "stop_m": 0.005, "look_m": 0.015,
    }
    ex.camera = np.eye(4)
    ex.correction = np.eye(4)
    ex.slid = np.eye(4)
    ex.overhead_at = 1.0
    ex._wrist_led = -np.inf
    ex._still_from = -np.inf
    ex._jump_seen = -np.inf
    ex.clock.t = 17.4
    op = _stroke_at("s0002", -0.02165, -0.017)
    program = {"ops": [op]}

    def make_se3(dx=0.0, dy=0.0, yaw=0.0, pitch=0.0):
        c, s = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        m = np.eye(4)
        m[:3, :3] = rz @ ry
        m[0, 3], m[1, 3] = dx, dy
        return m

    def make_mark_move(dx=0.0, dy=0.0, yaw=0.0):
        c, s = np.cos(yaw), np.sin(yaw)
        m2 = np.array([[c, -s, dx], [s, c, dy], [0.0, 0.0, 1.0]])
        return (np.array([dx, dy]), yaw, m2, 0.0, 0.0, 5)

    def run_case(ov_poses, ov_marks, verdicts, jump_m=0.033):
        hovers, looks, reacquired, rehovers = [], [], [], []
        script = list(verdicts)

        class Field:
            samples = [1]

            def jump(self, after=-np.inf):
                return jump_m if hovers == ["s0002-hover"] else 0.0

            def sheet(self):
                return np.eye(3)

        ex.tracker = SimpleNamespace(
            correcting=True, field=Field(), skin=None,
            snapshot=lambda: None,
            hover_begins=lambda: None,
            at_hover=lambda name, op_id, plan_xy: hovers.append(name) or script.pop(0),
        )
        ex.marks = {1: np.zeros((4, 3))} if mode == "marks" else None
        monkeypatch.setattr(ex, "_is_constellation_active", lambda prog=None: mode == "constellation")
        monkeypatch.setattr(ex, "_constellation_overhead_poses", lambda since, **k: list(ov_poses))
        monkeypatch.setattr(ex, "_fresh_skin_moves", lambda since: list(ov_marks))
        monkeypatch.setattr(ex, "_hover_on", lambda: True)
        monkeypatch.setattr(ex, "_pre_travel", lambda o: None)
        monkeypatch.setattr(ex, "_set_up_over", lambda *a, **k: False)
        monkeypatch.setattr(ex, "_follow_filter", lambda *a, **k: False)
        monkeypatch.setattr(ex, "_reacquire_move", lambda p, led, why, oid="": reacquired.append((oid, why)))
        monkeypatch.setattr(ex, "_rehover", lambda *a, **k: rehovers.append(True))
        monkeypatch.setattr(ex, "plan_hover", lambda o, seed, snap, from_arc=0.0, look=0.0: looks.append(look) or "plan")
        monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
        ex._held_for = op["id"]
        ex._hover_stop(program, op, 0.0, setup.ledger, 0)
        return hovers, looks, reacquired, rehovers

    # 1) Corroborated shove (+30 mm X, +12 mm Y, -12 deg): immediate retract, no hover2 travel.
    hovers, looks, reacquired, rehovers = run_case(
        [(17.0, make_se3(0.030, 0.012, np.radians(-12.0)))],
        [(17.0, make_mark_move(0.030, 0.012, np.radians(-12.0)))],
        ["held"],
    )
    assert hovers == ["s0002-hover"] and looks == [] and len(reacquired) == 1 and rehovers == [True]

    # 2) Still overhead (or pure out-of-plane 6 deg tilt in constellation mode): NO immediate retract;
    # falls through to safe-height hover2 -> added -> zero false stop.
    hovers, looks, reacquired, rehovers = run_case(
        [(17.0, make_se3(0.0005, -0.0004, np.radians(0.4), pitch=np.radians(6.0)))],
        [(17.0, make_mark_move(0.0005, -0.0004, np.radians(0.4)))],
        ["held", "added"],
        jump_m=0.017,
    )
    assert hovers == ["s0002-hover", "s0002-hover2"] and looks == [pytest.approx(0.015)]
    assert reacquired == [] and rehovers == []

    # 3) Occluded / absent overhead: falls through to safe-height hover2 -> moved.
    hovers, looks, reacquired, rehovers = run_case([], [], ["held", "moved"])
    assert hovers == ["s0002-hover", "s0002-hover2"] and looks == [pytest.approx(0.015)]
    assert reacquired == [] and rehovers == []


def test_take_gap_stop_accounts_for_stroke_ride_lift():
    """Mid-stroke _take_gap_stop subtracts the stroke's upward ride lift so a lifted stroke does not false-abort."""
    from tatbot_session import state
    from tatbot_session.executor import ArmExecutor

    ex = state.bare(ArmExecutor)
    ex.stack = {"page": {"surface": {"mode": "fitted", "rigid": {"skin_stop_m": 0.0025, "skin_stop_under_m": 0.005}}}}
    ex._ride = ("s0002", 0.0014)
    # 2.8 mm over the static field while riding +1.4 mm higher -> +1.4 mm net excess (< 2.5 mm) -> no stop
    ex.tracker = SimpleNamespace(drawing_gap={("s0002", .0014): [0.0028]})
    assert ex._take_gap_stop() is None
    # 4.1 mm over the static field while riding +1.4 mm higher -> +2.7 mm net excess (> 2.5 mm) -> stops
    ex.tracker = SimpleNamespace(drawing_gap={("s0002", .0014): [0.0041]})
    why = ex._take_gap_stop()
    assert why is not None and "net of +1.4 mm ride" in why and "skin_stop_m" in why
    # Unrelated stroke op_id does not get s0002's ride lift
    ex.tracker = SimpleNamespace(drawing_gap={("s0003", 0.): [0.0028]})
    why_other = ex._take_gap_stop()
    assert why_other is not None and "skin_stop_m" in why_other






def test_a_limb_taken_out_while_the_ready_move_is_planned_is_waited_for(setup, monkeypatch):
    """A wait read the sheet still and the page is locked on its stickers; the limb is taken out while the ready
    move is planned. The arm is not sent to where it was: the set-up stops as a move stops it, waits, and lays the
    page where the limb comes back."""
    from tatbot_session.constellation import OverheadObservation

    ex, program, corners = _setup_constellation_exec(setup)
    ex.stack["page"]["constellation"] = {"wait_for_entry_s": 30.0}
    ex.stack["page"]["track"]["away"] = {"retreat_s": 4.0}
    setup.io.q = np.array(ex.kin.arm_model.rest, float)   # clear of the overhead's view, as a retract leaves it
    back = np.array([0.020, 0.0, 0.0])
    history = [(50.0 + 0.2 * i, OverheadObservation(dict(corners))) for i in range(21)]   # at rest until 54 s
    ex.node.wait_constellation_overhead = lambda *a, **k: None
    ex.node.measured_constellations = lambda arm, since: [(t, o) for t, o in history if since < t <= ex.clock.t]
    readied, waits = [], []

    def go_ready(ledger=None, before=None):
        ex.clock.sleep(8.0)   # the ready move, planned
        before()
        readied.append(ex.clock.t)

    def wait_for_it(prog, ledg):   # the wait: the limb is back at 80 s, 20 mm along, and read still
        waits.append(ex.clock.t)
        history.extend((80.0 + 0.2 * i, OverheadObservation({m: c + back for m, c in corners.items()}))
                       for i in range(200))
        ex.clock.t = 81.0

    monkeypatch.setattr(ex, "go_ready", go_ready)
    monkeypatch.setattr(ex, "_retract_for_setup", wait_for_it)
    monkeypatch.setattr(ex, "workspace", lambda: {})
    was = ex.camera[:3, 3].copy()
    ex.clock.t, ex._again, ex._afresh = 52.0, True, True
    ex._set_up(program, False, setup.ledger)

    assert len(waits) == 1 and 60.0 < waits[0] < 63.0        # stopped with the move planned, 8 s on
    assert len(readied) == 1 and readied[0] > 89.0           # and sent only once the limb was back
    np.testing.assert_allclose(ex.camera[:3, 3], was + back, atol=1e-6)
    said = [text for _, _, text in setup.node.events]
    assert any("the sheet moved during the set-up: the overhead has read no two of the sheet's stickers "
               "[414, 415, 444, 445] for 4 s" in text for text in said)


def test_a_retract_from_where_the_last_one_parked_the_arm_sends_nothing(setup):
    """A set-up stopped before its arm left for the page (the sheet gone as the ready move was planned) retracts
    from where the last retract parked it, clear of the overhead's view: there is nothing to lift off."""
    ex = setup.ex
    ex.camera = np.eye(4)
    parked = np.array(ex.kin.arm_model.rest, float)
    parked[1] += 0.5   # raised over rest, as a retract's clearing parks it
    setup.io.q, ex._retract_cleared_q = parked.copy(), parked.copy()
    assert not ex._at_rest() and ex._stands_clear()
    ex._retract(setup.ledger)
    assert setup.io.executed == []
    setup.io.q = parked + [0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]   # anywhere else it lifts as it did
    assert not ex._stands_clear()


def test_preplan_is_deferred_until_post_draw_lift_or_lead_window(setup, monkeypatch):
    """Next-stroke pre-planning waits until the post-draw lift (ignoring any initial liftoff PHASE_LIFT)
    or within PREPLAN_LEAD_S of goal end, so tracking updates arriving during the stroke feed into the next plan."""
    from tatbot_motion import plan

    ex, io = setup.ex, setup.io
    # Build a 4.0 s trajectory with: initial liftoff PHASE_LIFT (0..0.4s), TRAVEL (0.8..1.2s),
    # DESCEND (1.6s), DRAW (2.0..2.8s), post-draw PHASE_LIFT (3.2..4.0s).
    t = np.linspace(0.0, 4.0, 11)
    tip = np.column_stack([np.linspace(0.0, 0.02, 11), np.zeros(11), np.zeros(11)])
    arc = np.array([np.nan, np.nan, np.nan, np.nan, np.nan, 0.0, 0.01, 0.02, np.nan, np.nan, np.nan])
    phase = np.array([
        plan.PHASE_LIFT, plan.PHASE_LIFT, plan.PHASE_TRAVEL, plan.PHASE_TRAVEL, plan.PHASE_DESCEND,
        plan.PHASE_DRAW, plan.PHASE_DRAW, plan.PHASE_DRAW, plan.PHASE_LIFT, plan.PHASE_LIFT, plan.PHASE_LIFT,
    ], np.uint8)
    long_traj = stroke_plan(t, tip, arc, phase)
    long_traj.info["point_arc_m"] = [0.0, 0.02]

    orig_plan_op = tatbot_motion.plan_op
    monkeypatch.setattr(tatbot_motion, "plan_op",
                        lambda op, **kw: long_traj if op["id"] == "s0000" else orig_plan_op(op, **kw))

    ticks_seen = []
    preplan_at_tick = []
    orig_preplan = ex.preplan

    def spy_preplan(program, index, seed, rows):
        preplan_at_tick.append((index, len(ticks_seen) - 1, ex._constellation_warp))
        return orig_preplan(program, index, seed, rows)

    monkeypatch.setattr(ex, "preplan", spy_preplan)

    # Simulate a mid-stroke tracking warp arriving at tick 6 (during DRAW, before post-draw PHASE_LIFT at tick 8)
    orig_ticker = ex._ticker

    mid_warp = SimpleNamespace(locked=False, tag="mid_stroke_warp")

    def spy_ticker(program, index, op, traj, ledger):
        inner = orig_ticker(program, index, op, traj, ledger)

        def wrapped(i):
            if index == 0:
                ticks_seen.append(i)
                if i == 6:
                    ex._constellation_warp = mid_warp
            return inner(i)

        return wrapped

    monkeypatch.setattr(ex, "_ticker", spy_ticker)

    io.script = [("ok", 10, {}, None), ("ok", 10, {}, None)]
    assert draw_strokes(ex, {"ops": [LINE, LINE2]}, setup.ledger, touch=False) == "complete"

    # For s0000 (index 0): must NOT fire at initial PHASE_LIFT (tick 0, 1) or during DRAW (ticks 5..7);
    # must fire at tick 8 (the first post-draw PHASE_LIFT tick, t=3.2s, remaining=0.8s > PREPLAN_LEAD_S=0.5s),
    # and must observe the warp that arrived at tick 6.
    s0_preplans = [entry for entry in preplan_at_tick if entry[0] == 0]
    assert len(s0_preplans) == 1
    assert s0_preplans[0][1] == 8
    assert s0_preplans[0][2] is mid_warp

    # Also verify a pen-down continuation (no post-draw PHASE_LIFT) triggers within PREPLAN_LEAD_S of goal end.
    preplan_at_tick.clear()
    ticks_seen.clear()
    no_lift_phase = np.full(11, plan.PHASE_DRAW, np.uint8)
    no_lift_traj = stroke_plan(t, tip, np.linspace(0.0, 0.02, 11), no_lift_phase)
    no_lift_traj.info["point_arc_m"] = [0.0, 0.02]
    monkeypatch.setattr(tatbot_motion, "plan_op",
                        lambda op, **kw: no_lift_traj if op["id"] == "s0002" else orig_plan_op(op, **kw))
    io.script = [("ok", 10, {}, None), ("ok", 10, {}, None)]
    assert draw_strokes(ex, {"ops": [dict(LINE, id="s0002"), dict(LINE2, id="s0003")]},
                        setup.ledger, touch=False) == "complete"
    # t = [0.0, 0.4, ..., 3.2, 3.6, 4.0]: remaining <= 0.5 s first holds at tick 9 (t = 3.6 s, remaining = 0.4 s)
    s2_preplans = [entry for entry in preplan_at_tick if entry[0] == 0]
    assert len(s2_preplans) == 1
    assert s2_preplans[0][1] == 9


def _install_streaming_handoff(ex, io):
    """Equip FakeIO with streaming handoff support for fly-to-fly chaining unit tests."""
    state = {"next": None, "cancels": 0}
    io.cancel_handoff = lambda: state.update(next=None, cancels=state["cancels"] + 1)
    orig_execute = io.execute

    def streaming_execute(traj, *, should_stop=None, on_tick=None, watch_latch=True, retarget=None, handoff=None):
        if state["next"] is traj:
            state["next"] = None
            return orig_execute(traj, should_stop=should_stop, on_tick=on_tick, watch_latch=watch_latch, retarget=retarget)
        io.executed.append(traj)
        io.active, io.active_start_s = traj, time.monotonic()
        spliced = None
        for i in range(len(traj.t)):
            if on_tick:
                on_tick(i)
            elapsed = float(traj.t[i])
            if spliced is None and handoff is not None:
                if ex._preplan is not None and not ex._preplan[1].done():
                    ex._preplan[1].result(timeout=2.0)
                spliced = handoff(elapsed, io.active)
            if spliced is not None and elapsed >= float(traj.t[spliced[0]]):
                state["next"] = spliced[1]
                io.q = np.asarray(io.active.q[spliced[0]], float)
                return "chained", spliced[0], "chained"
        io.q = np.asarray(io.active.q[-1], float)
        return "ok", len(traj.t) - 1, "scripted"

    io.execute = streaming_execute


def test_fly_to_fly_chaining_splices_when_ready_and_falls_back_when_adaptive_untracked(setup, monkeypatch):
    """When IO supports handoff, a fly_end stroke preplans the next stroke with hop_from_fly=True from
    fly_end_t and hands off seamlessly when adaptive tracking logged an in-stroke reading; when adaptive
    tracking has no in-stroke reading, it declines to splice and falls back to normal standoff lift."""
    from tatbot_motion import plan

    ex, io = setup.ex, setup.io
    t = np.linspace(0.0, 2.0, 21)
    tip = np.column_stack([np.linspace(0.0, 0.02, 21), np.zeros(21), np.zeros(21)])
    arc = np.where((t >= 0.4) & (t <= 1.2), np.linspace(0.0, 0.02, 21), np.nan)
    phase = np.where(t < 0.4, plan.PHASE_TRAVEL, np.where(t <= 1.2, plan.PHASE_DRAW, plan.PHASE_LIFT)).astype(np.uint8)

    hop_calls = []

    def plan_op_spy(op, **kw):
        hop_calls.append((op["id"], bool(kw.get("hop_from_fly", False))))
        tr = stroke_plan(t, tip, arc, phase)
        if kw.get("q_seed") is not None:
            tr.q[0] = np.asarray(kw["q_seed"], float)
        tr.info.update(point_arc_m=[0.0, 0.02], ends={"start": "fly", "end": "fly", "why": []}, fly_end_t=1.6)
        return tr

    monkeypatch.setattr(tatbot_motion, "plan_op", plan_op_spy, raising=False)
    _install_streaming_handoff(ex, io)

    # Adaptive tracker with an accepted in-stroke reading on s0000, but NOT on s0001
    chained_lifts, normal_lifts = [], []
    ex.tracker = SimpleNamespace(
        correcting=False,
        lift_reading="adaptive",
        _lift_mode=lambda: "adaptive",
        _drawn_end={"s0000": np.zeros(2)},
        _take=lambda wait=False: None,
        drain=lambda wait=False: None,
        drop_skin=lambda: None,
        while_drawing=lambda *a, **k: False,
        drawing_gap={},
        drawing_tilt={},
        drawing_tilt_step={},
        after_chained_lift=lambda op: chained_lifts.append(op["id"]),
        after_lift=lambda op, **kw: normal_lifts.append(op["id"]),
    )

    op3 = {**LINE, "id": "s0002"}
    assert draw_strokes(ex, {"ops": [LINE, LINE2, op3]}, setup.ledger, touch=False) == "complete"
    # s0000 -> s0001 chained cleanly (s0001 planned with hop_from_fly=True, s0000 used after_chained_lift)
    assert ("s0001", True) in hop_calls
    assert chained_lifts == ["s0000"]
    # s0001 had no _drawn_end reading -> declined to splice -> finished normal lift into s0002
    assert "s0001" in normal_lifts
