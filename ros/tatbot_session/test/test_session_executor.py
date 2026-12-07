"""ArmExecutor decisions without ROS I/O: latch mid-stroke -> aborted arc -> continue resumes there;
continue refused after the arm moved; resume timeout lands; pre-plan reuse versus dispatch drift; a page
that moves far is set up again; three touches fit the page plane; a Decide answers only the wait it was made for; a
latch in a stroke's final lift finishes the stroke; landing lifts a pen that is down first; a landed arm is refused
every goal. The arm I/O, kinematics and planner are small fakes;
the driver itself is only exercised on hardware and through the mock end-to-end test."""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import tatbot_motion
from tatbot_description import arm_model
from tatbot_session import executor as ex_mod
from tatbot_session import geometry, rules
from tatbot_session.ledger import Ledger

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
        the trajectory to its end. A stop request (should_stop) cancels it at that tick. A retarget is offered at
        every tick, at that knot's time."""
        self.executed.append(traj)
        self.active, self.active_start_s = traj, time.monotonic()
        status, index, safety, q = self.script.pop(0) if self.script else ("ok", len(traj.t) - 1, {}, None)
        for i in range(index + 1):
            if on_tick:
                on_tick(i)
            if i in self.at_tick:
                self.at_tick.pop(i)()
            if should_stop is not None and should_stop():
                status, index = "cancelled", i
                break
            new = retarget(float(traj.t[i]), self.active) if retarget else None
            if new is not None:
                self.replaced.append((float(traj.t[i]), new))
                self.active = new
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
    calls = []

    def plan_op(op, *, base_from_page, q_seed, kin, motion, speed_m_s, from_arc_m=0.0, pen_down_at_start=False,
                lift_at_end=True, pen=None, design_points_m=None):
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
    ex = ex_mod.ArmExecutor(node, io, FakeKin(), MOTION, STACK, tmp_path)
    ex.go_ready = lambda ledger=None: None
    ex.tool_id = "pen"
    return SimpleNamespace(ex=ex, io=io, node=node, calls=calls, lifts=lifts, hovers=hovers,
                           ledger=Ledger(tmp_path / "ledger.jsonl"))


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


def test_page_motion_past_the_threshold_sets_the_page_up_again_where_the_overhead_places_it(setup):
    """Owner, 2026-10-19: "big move should set up again". The pen at the page lifts along its normal first, then the
    page is set up as at a first setup: the overhead's fresh pose places it, and the new page is the ledger's."""
    ex, node = setup.ex, setup.node
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
    ex.workspace, ex.camera = dict, np.eye(4)
    node.camera = geometry.rpy_matrix([0.049, 0, 0], [0, 0, 0.16])
    ex.refresh_page({"ops": [LINE]}, setup.ledger)  # within the threshold: nothing happens
    assert not node.waits and setup.lifts == []
    node.camera = geometry.rpy_matrix([0.1123, 0, 0], [0, 0, np.pi / 2])   # a quarter turn and 112 mm away
    ex.refresh_page({"ops": [LINE]}, setup.ledger)
    assert setup.lifts == [MOTION["touch"]["lift_m"]] and np.allclose(ex.used(), node.camera)
    assert [row["event"] for row in setup.ledger.rows()] == ["page"]
    assert any("112.3 mm, 90.0 deg (by its pose)" in text and "setting the page up again" in text
               for _, _, text in node.events)
    ex.refresh_page({"ops": [LINE]}, setup.ledger)  # the set-up page is where the overhead reads the sheet
    assert len(node.waits) == 1


def test_a_page_that_moves_before_a_stroke_is_set_up_again_and_the_stroke_goes_down_on_it(setup):
    ex, io, node = setup.ex, setup.io, setup.node
    ex.stack, ex.workspace = dict(STACK, page=dict(STACK["page"], source="stencil")), dict
    real_setup = ex.setup_page

    def setup_page(program, touch, ledger):
        real_setup(program, touch, ledger)
        node.camera = geometry.rpy_matrix([0.0, 0.1123, 0], [0, 0, 0])  # jumps once the run has its page

    ex.setup_page = setup_page
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger, touch=False) == "complete"
    assert [row["event"] for row in setup.ledger.rows()] == ["page", "sent", "done"]
    assert np.allclose(ex.used(), node.camera)
    assert set(np.asarray(io.executed[0].phase).tolist()) == {6} and len(io.executed) == 2   # the lift, the stroke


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

    def draw_knots(build, *_args):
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
    setup.node.page_info = {"source": "lost", "pattern_id": "stencil-x", "measured_age_s": age}
    with pytest.raises(RuntimeError, match="give the overhead cameras a clear view"):
        setup.ex.setup_page({"ops": [LINE]}, True)
    assert setup.io.script == [] and setup.io.unlatches == 0   # refused before any motion


def test_a_draw_waits_for_the_cameras_to_measure_a_page_the_arm_uncovered(setup):
    """The second side of a held pair found the coded print lost at once; it was measured 3.3 min later."""
    setup.ex.stack = {**setup.ex.stack, "page": {**setup.ex.stack["page"], "wait_s": 240.0}}
    setup.node.page_info = {"source": "lost", "pattern_id": "stencil-x", "measured_age_s": 618.0}
    setup.node.later_info = {"source": "measured", "pattern_id": "stencil-x", "measured_age_s": 0.0}
    setup.ex.setup_page({"ops": [LINE]}, False)
    assert setup.node.waits == [10.0, 230.0]
    assert any("waiting up to 230 s" in text for _, _, text in setup.node.events)


def test_a_lost_page_is_waited_for_from_rest_so_the_arm_does_not_hide_it(setup):
    """After a cancel the arm held over the print and the anchoring camera never saw it again (2026-09-28)."""
    setup.ex.stack = {**setup.ex.stack, "page": {**setup.ex.stack["page"], "wait_s": 240.0}}
    setup.node.page_info = {"source": "lost", "pattern_id": "stencil-x", "measured_age_s": 60.0}
    setup.node.later_info = {"source": "measured", "pattern_id": "stencil-x", "measured_age_s": 0.0}
    setup.io.q = np.array([0.02, 0.01, 0.0, 0.3, 0.1, 1.2, 0.004])      # stopped over the page
    setup.ex.setup_page({"ops": [LINE]}, False)
    np.testing.assert_allclose(setup.io.q[:6], REST[:6])            # moved to rest, holding
    assert setup.io.q[6] == REST[6] and setup.io.lands == 0
    moves = len(setup.io.writes)
    setup.ex.setup_page({"ops": [LINE]}, False)                         # already at rest: no motion
    assert len(setup.io.writes) == moves and np.allclose(setup.io.q[:6], REST[:6])


def test_the_pen_lifts_first_and_a_rest_path_that_dips_is_not_taken(setup):
    setup.ex.stack = {**setup.ex.stack, "page": {**setup.ex.stack["page"], "wait_s": 240.0}}
    setup.node.page_info = {"source": "lost", "pattern_id": "stencil-x", "measured_age_s": 60.0}
    setup.ex.camera = np.eye(4)                                          # the page this goal drew on
    setup.io.q = np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])         # pen on the paper
    with pytest.raises(RuntimeError, match="give the overhead cameras a clear view"):
        setup.ex.setup_page({"ops": [LINE]}, False)
    assert setup.lifts == [pytest.approx(0.010)]                         # lifted along the page normal
    assert any("not moving" in text for _, _, text in setup.node.events)  # the fake FK path meets the page


def test_a_page_still_lost_after_the_wait_is_refused_and_a_cancel_stops_the_wait(setup):
    setup.ex.stack = {**setup.ex.stack, "page": {**setup.ex.stack["page"], "wait_s": 240.0}}
    setup.node.page_info = {"source": "lost", "pattern_id": "stencil-x", "measured_age_s": 618.0}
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
    ex2, run2, _, _ = _ready_executor(tmp_path, monkeypatch, high_q3=0.0)
    ex2._approach_high = True
    monkeypatch.setattr(ex2, "lowest_over_page", lambda traj, page=None: -0.001)
    with pytest.raises(RuntimeError, match="not moving"):
        ex2.go_ready()
    assert not run2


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


HOLD = {**RIDE, "pen": {**RIDE["pen"], "trim": {**RIDE["pen"]["trim"], "hold": {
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
    assert texts[0].startswith("depth hold at the start of s2: the needle runs with no ink, pen at +1.00 mm")
    assert "depth taken: pen draws at +0.80 mm; dipping" in texts
    held = len(io.executed)
    assert ex.draw(program, drawing.ledger, touch=False) == "complete" and len(io.executed) == held   # all done
    again = {**program, "ops": [*program["ops"], _stroke("s4", "black")]}
    assert ex.draw(again, drawing.ledger, touch=False) == "complete" and len(_hold_goals(io.executed)) == 1
    silicone, other = {**program, "substrate": "silicon_skin"}, Ledger(drawing.ledger.path.with_name("other.jsonl"))
    assert ex.draw(silicone, other, touch=False) == "complete" and len(_hold_goals(io.executed)) == 1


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
    assert any(t.startswith("depth taken at 3 samples") and "a flat page" in t for t in texts)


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


def test_a_holds_print_is_read_behind_its_step_on_what_the_reading_held_and_in_place_before_the_holds_vote(
        setup, monkeypatch):
    """Reading the print in a hold's frames (inspect.hold_tip) took 1-2 s at every reading before its step was decided
    (2026-10-20). It is read in the background on what the reading held when made: on a curved page the first hold's
    skin (else the reading's own) with the camera turned by its calibration, on a flat one neither; the reading's
    record holds it once settled, which the holds' vote (_hold_page) waits for. The markers are read in every colour
    frame the hold took (gauge.WristGauge._pooled's fourth), the gauge's own when it kept none."""
    from tatbot_session import curved
    from tatbot_session import inspect as ins

    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "locate": {"holds": True}}}   # not the shared STACK's
    gate, seen = threading.Event(), {}

    def hold_tip(colors, frames, meta, tip_cam, cam_from_page, page, tile, surface=None, markers=None, every=None,
                 axis_cam=None, curved=False, near_m=0.0):
        gate.wait(5.0)
        k = 0 if every else 1          # both reads run once the gate opens, in either order: each is named by its frames
        seen[k] = (surface, cam_from_page, every)
        return {"tip_m": [0.001 * (k + 1), 0.0, 0.010], "margin": 1.0, "markers": 6, "accepted": True, "turn_rad": 0.0}
    monkeypatch.setattr(ins, "print_artwork", lambda pattern_id: "tile")
    monkeypatch.setattr(ins, "hold_tip", hold_tip)
    monkeypatch.setattr(curved, "load_turn", lambda arm: np.array([0.0, 0.0, np.pi / 2]))
    monkeypatch.setattr(ex.kin, "frame", lambda q, name: np.eye(4), raising=False)
    raw, first = (([None], None, {}), [None], {"tip_cam_m": [0.0, 0.0, 0.1]}), SimpleNamespace()
    ex._provisional = first
    reads = [{"touch": k, "xy": [0.0, 0.0], "point": [0.0, 0.0, 0.0]} for k in range(2)]
    ex._hold_tip(reads[0], (([None], None, {}, ["every frame"]), *raw[1:]), np.zeros(7), np.eye(4), True)
    ex._provisional = SimpleNamespace()                                    # a later skin: not what it held
    ex._hold_tip(reads[1], raw, np.zeros(7), np.eye(4), False)
    assert reads[0]["print"] is None and reads[1]["print"] is None         # its step goes on meanwhile
    gate.set()
    ex.page_record = {"gauge": reads}
    ex._hold_page(np.eye(4), np.eye(4)).install(ex)
    assert reads[0]["print"]["tip_m"][0] == 0.001 and reads[1]["print"]["tip_m"][0] == 0.002
    assert seen[0][0] is first and not np.allclose(seen[0][1], np.eye(4))  # the skin, the camera turned
    assert seen[1][0] is None and np.allclose(seen[1][1], np.eye(4))       # flat: neither
    assert seen[0][2] == ["every frame"] and seen[1][2] is None


def test_a_hold_whose_map_places_no_print_is_placed_by_its_markers_own_depth(setup, monkeypatch):
    """A mount moved and tilted during the holds (2026-11-18): each hold's map, rectified over the hold's page and the
    first hold's skin, kept 1 marker of the 9-11 it decoded, and the holds placed nothing. Its markers lifted by the
    frame's own depth (track.print_read) place the hold: the gauge's tip through their pose in the camera, said so;
    a map that places the print is kept, the lifted read not asked."""
    from tatbot_session import inspect as ins

    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "locate": {"holds": True}}}
    mapped, asked = [{"tip_m": [0.0, 0.0, 0.0], "margin": 0.0, "markers": 1, "ids": [400], "rms_m": 0.001,
                      "accepted": False}], []
    pose = np.eye(4)
    pose[:3, 3] = [0.002, -0.001, 0.15]   # the print 150 mm out along the camera's axis, 2 mm aside

    def print_read(job, tile=None, markers=None):
        asked.append(job)
        return {"print_fit": [0.0, 0.0, 0.01], "print_sol": {
            "cam_from_print": pose.tolist(), "markers": 7, "ids": [400, 401, 402, 403, 404, 405, 406], "rms_m": 0.0007,
            "accepted": True, "score": 1.0, "margin": 1.0, "theta_rad": 0.01}}
    monkeypatch.setattr(ins, "print_artwork", lambda pattern_id: "tile")
    monkeypatch.setattr(ins, "hold_tip", lambda *a, **k: mapped[0])
    monkeypatch.setattr(ex_mod.track, "print_read", print_read)
    monkeypatch.setattr(ex.kin, "frame", lambda q, name: np.eye(4), raising=False)
    raw = (([np.zeros((4, 4, 3))], [np.ones((4, 4))], {}), [None], {"tip_cam_m": [0.0, 0.0, 0.1555]})
    read = {"touch": 3, "xy": [0.0, 0.0], "point": [0.0, 0.0, 0.0]}
    ex._hold_tip(read, raw, np.zeros(7), np.eye(4), False)
    ex._settle()
    got = read["print"]
    assert got["lifted"] and got["accepted"] and got["markers"] == 7 and got["map_markers"] == 1
    (support,) = read["print_support"]
    assert support["ids"] == got["ids"] and support["lifted"] and support["role"] == "session"
    assert np.allclose(got["tip_m"], [-0.002, 0.001, 0.0055]) and got["turn_rad"] == 0.01
    assert asked[0]["depth"] is raw[0][1][0] and asked[0]["used"] is not None
    assert "the page's map kept 1 of the print's markers; their own depth places it by 7 (0.70 mm rms)" in \
        setup.node.events[-1][2]
    mapped[0], asked[:] = {**mapped[0], "markers": 6, "accepted": True, "margin": 1.0, "turn_rad": 0.0}, []   # MAP_MIN_MARKERS: trusted
    ex._hold_tip(read, raw, np.zeros(7), np.eye(4), False)
    ex._settle()
    assert not asked and not read["print"].get("lifted")


def test_a_holds_earlier_reading_not_yet_read_is_cancelled_when_it_reads_again(setup, monkeypatch):
    """Run 21 (2026-11-18): a moved mount's holds stepped down 3-4 times each, every reading queued its print read
    (and the lifted one where the map failed), and the placement waited 66 s for them, 8-27 s a read. A hold votes by
    its last reading: an earlier reading of the same touch whose read has not begun is cancelled and reads nothing."""
    from concurrent.futures import ThreadPoolExecutor

    from tatbot_session import inspect as ins

    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "locate": {"holds": True}}}
    gate, done = threading.Event(), []

    def hold_tip(colors, frames, meta, tip_cam, cam_from_page, page, tile, surface=None, markers=None, every=None,
                 axis_cam=None, curved=False, near_m=0.0):
        gate.wait(5.0)
        done.append(colors[0])
        return {"tip_m": [0.0, 0.0, 0.010], "margin": 1.0, "markers": 6, "accepted": True, "turn_rad": 0.0}
    monkeypatch.setattr(ins, "print_artwork", lambda pattern_id: "tile")
    monkeypatch.setattr(ins, "hold_tip", hold_tip)
    monkeypatch.setattr(ex.kin, "frame", lambda q, name: np.eye(4), raising=False)
    ex._reads = ThreadPoolExecutor(max_workers=1)   # the first read holds the one worker
    reads = [{"touch": 3, "xy": [0.0, 0.0], "point": [0.0, 0.0, 0.0]} for _ in range(3)]
    for k, read in enumerate(reads):
        ex._hold_tip(read, (([k], None, {}), [None], {"tip_cam_m": [0.0, 0.0, 0.1]}), np.zeros(7), np.eye(4), False)
    gate.set()
    ex._settle()
    assert done == [0, 2] and reads[1]["print"] is None and reads[2]["print"]["accepted"]   # the middle one cancelled
    assert reads[0]["print"]["accepted"]                                                    # begun: read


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
    ex._cam = SimpleNamespace(preview=SimpleNamespace(cameras=[lower]))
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
    reads = iter([read, None])

    def hold(i, at, stand, *a, **kw):
        stands.append(stand)
        return next(reads)

    monkeypatch.setattr(ex, "_gauge_hold", hold)
    ex._gauge_try(0, [0, 0], 0.010, 0.010, np.eye(4), np.eye(4))
    assert stands == pytest.approx([0.010, 0.018])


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


def test_each_locate_view_is_read_by_the_further_cameras_too(setup, monkeypatch):
    """page.locate.cameras: at each locate view the further cameras read the print from the same pose, at their own
    URDF pose; their fits join the views' (combine_views), are recorded under the locate's "further", and one that
    reads the print counts as the view reading it."""
    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "size_m": [0.045, 0.063], "pattern_id": "p"}}
    cfg = {"poses": 2, "wrist_floor_m": 0.002, "wrist_floor_rad": 0.01, "overhead_sigma_m": 0.004,
           "overhead_sigma_rad": 0.026}
    _locate_fakes(ex, monkeypatch, lambda az: 180.0)
    lower = SimpleNamespace(name="lower")
    fit = {"tx_m": 0.002, "ty_m": 0.0, "theta_rad": 0.0, "sigma": [0.001, 0.001, 0.01], "sides": ["markers"]}
    monkeypatch.setattr(ex, "_view_read", lambda cam, *a, **k: (np.zeros((4, 4, 3), np.uint8), fit if cam is lower
                                                                else None, "" if cam is lower else "no marker read"))
    asked = []
    monkeypatch.setattr(ex, "_further_frames", lambda name, q, count, every=False: asked.append(
        (name, count)) or [(LOWER, lower, ([np.zeros((4, 4, 3), np.uint8)], [], {}))])
    page, record = ex.wrist_locate(np.eye(4), cfg)
    assert [(f["view"], f["camera"], f["fit"]) for f in record["further"]] == [(0, "wrist_1", fit),
                                                                              (1, "wrist_1", fit)]
    assert record["wrist"]["poses"] == 2 and record["wrist"]["tx_m"] == pytest.approx(0.002)
    assert [v["fit"] for v in record["views"]] == [None, None] and asked[0] == (None, 5)   # none written: no name


def test_the_locate_plans_its_views_about_the_page_tilted_ten_degrees_at_most(setup, monkeypatch):
    """2026-10-20: the overhead's page of a forearm print tilted 19-20 deg (the chord plane of its markers in view)
    and no locate view about it was reachable, both set-ups saying "no view read the print's markers"; replayed with
    its tilt capped at 10 deg, 22 and 24 were. The views are planned about the page turned the least toward level, to
    10 deg from the base's z, its centre kept; a page tilted less is planned about as it is; the locate says how many views
    it reached."""
    import sys
    from types import SimpleNamespace

    from tatbot_session import inspect as ins

    ex = setup.ex
    ex.stack["page"] = {**ex.stack["page"], "size_m": [0.045, 0.063]}
    planned = []
    monkeypatch.setattr(ins, "aim", lambda kin, solve, page, *a, **k: planned.append(np.array(page)))
    monkeypatch.setattr(ex, "wrist_camera", lambda serial: SimpleNamespace(close=lambda: None))
    monkeypatch.setitem(sys.modules, "tatbot_cli", SimpleNamespace(ros_depth=SimpleNamespace()))
    said = []
    monkeypatch.setattr(ex, "event", lambda kind, text, *a: said.append(text))
    cfg = {"poses": 1, "wrist_floor_m": 0.002, "wrist_floor_rad": 0.01}
    for tilt in (20.0, 5.0):
        prior = ins.rpy_matrix([0.32, 0.09, 0.1], [np.radians(tilt), 0.0, np.radians(30.0)])
        page, record = ex.wrist_locate(prior, cfg)
        assert np.allclose(page, prior) and record["views"] == [] and "0 views of the print reached" in said[-1]
        n = planned[-1][:3, 2]
        assert np.allclose(planned[-1][:3, 3], prior[:3, 3])
        assert np.degrees(np.arccos(n[2])) == pytest.approx(min(tilt, 10.0), abs=1e-6)
        assert abs(n @ np.cross(prior[:3, 2], [0, 0, 1.0])) < 1e-9   # turned toward level, not aside
        assert planned[-1][:3, 0] @ prior[:3, 0] > np.cos(np.radians(10.0))


def _locate_fakes(ex, monkeypatch, answer):
    """wrist_locate with no motion and no camera: inspect.aim answers `answer(azimuths in deg, or None)` (a view's
    azimuth, or None for none reached) and records each search; every view read reads no marker."""
    import sys

    from tatbot_session import inspect as ins

    searched = []
    monkeypatch.setattr(ex, "clock", Ticking(0.0))   # simulated camera settling on already-fake motion

    def aim(kin, solve, page, xy, q, *, azimuths=None, **k):
        if "tilts_deg" not in k:   # the oblique views after the top-down ones: none reached
            return None
        searched.append(None if azimuths is None else [round(float(v)) for v in np.degrees(azimuths)])
        found = answer(searched[-1])
        return None if found is None else (np.zeros(7), {"azimuth_deg": float(found), "tilt_deg": 40.0})
    frames = ([np.zeros((4, 4, 3), np.uint8)], [np.zeros((4, 4))])
    cam = SimpleNamespace(close=lambda: None, grab_both=lambda n, observe=None, fresh=False: frames)
    monkeypatch.setattr(ins, "aim", aim)
    monkeypatch.setattr(ex, "wrist_camera", lambda serial: cam)
    monkeypatch.setitem(sys.modules, "tatbot_cli", SimpleNamespace(ros_depth=SimpleNamespace(
        observe=lambda io: None, retain=lambda *a, **k: (None, {"reason": "none"}, None))))
    monkeypatch.setattr(ex, "lowest_over_page", lambda traj, page=None: 1.0)
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger=None: None)
    monkeypatch.setattr(ex, "_view_read", lambda *a: (frames[0][0], None, "no marker of the print read"))
    monkeypatch.setattr(ex.kin, "frame", lambda q, name: np.eye(4), raising=False)
    return searched


def test_the_locate_searches_about_the_last_first_view_first_and_stops_once_no_view_is_reached(setup, monkeypatch,
                                                                                               tmp_path):
    """Every view was searched before the arm moved, 41-45 s on the ros node (2026-10-20), and when none was
    reachable it was searched again, alike, for each of three poses (117-122 s, 2026-10-20). The first view is searched about
    the azimuth the last setup reached its first at (the carried paper's), every view only when none is reached there;
    the views after it about the first, as before; and a search of every view that reaches none ends the locate."""
    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "size_m": [0.045, 0.063], "pattern_id": "p"}}
    cfg = {"poses": 3, "wrist_floor_m": 0.002, "wrist_floor_rad": 0.01}
    searched = _locate_fakes(ex, monkeypatch, lambda az: None)
    page, record = ex.wrist_locate(np.eye(4), cfg)
    assert searched == [None] and record["views"] == []                  # no hint: every view, once
    ex.carried = {"arm": "xarm", "pattern_id": "p", "view_base_deg": 240.0}
    searched = _locate_fakes(ex, monkeypatch, lambda az: az[1] if az else 210.0)
    ex.wrist_locate(np.eye(4), cfg)
    assert searched == [[225, 240, 255], [255, 270, 285], [225, 210, 195]]   # the hint reached: no search of all
    searched = _locate_fakes(ex, monkeypatch, lambda az: 180.0 if az is None else None if 240 in az else az[0])
    _, record = ex.wrist_locate(np.eye(4), cfg)
    assert searched == [[225, 240, 255], None, [195, 210, 225], [165, 150, 135]]
    assert [v["azimuth_deg"] for v in record["views"]] == [180.0, 195.0, 165.0]
    ex.carried["pattern_id"] = "another print"                          # the reach is the arm's, whichever print
    searched = _locate_fakes(ex, monkeypatch, lambda az: None)
    ex.wrist_locate(np.eye(4), cfg)
    assert searched == [[225, 240, 255], None]


def test_the_locate_reads_from_over_the_page_centre_first_and_its_top_down_views_only_when_that_reads_too_little(
        setup, monkeypatch):
    """2026-10-24: the top-down views took ~30 s of view search and two ~5.5 rad swings of a 160 s setup, on prints the
    overhead had placed within a few mm. The locate first stands the pen square to the page over its centre at each of
    page.locate.over_m in turn (inspect.over_centre) at the ready move's heading and seed (_ready_for), until
    page.locate.over_enough camera reads place the print; the top-down views only after, numbered on. A view that
    would see none of the print's markers is not moved to, and each one's depth is kept for the first hold."""
    from tatbot_session import inspect as ins

    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "size_m": [0.045, 0.063], "pattern_id": "p"}}
    fit = {"tx_m": 0.001, "ty_m": 0.0, "theta_rad": 0.0, "sigma": [0.001, 0.001, 0.01], "sides": ["markers"]}
    heading, seed, lower = ins.rpy_matrix([0.0, 0.0, 0.0], [np.pi, 0.0, 0.3]), np.full(7, 0.2), SimpleNamespace()
    monkeypatch.setattr(ex, "_ready_for", lambda page, pattern: (heading, seed))
    monkeypatch.setattr(ex, "_skin_seen", lambda cam, depths, q: {})
    cfg = {"over_m": [0.05, 0.10], "over_enough": 2, "poses": 2, "wrist_floor_m": 0.002, "wrist_floor_rad": 0.01,
           "overhead_sigma_m": 0.004, "overhead_sigma_rad": 0.026}

    def run(reads, further=True, seen=lambda h: 6):
        searched, overs = _locate_fakes(ex, monkeypatch, lambda az: 200.0 if az is None else az[0]), []

        def over(kin, solve, page, xy, q, h, *, height_m, seed, **k):
            overs.append((height_m, h is heading, seed is seed_))
            return np.full(7, height_m), {"over_m": height_m, "seen": seen(height_m)}
        monkeypatch.setattr(ins, "over_centre", over)
        monkeypatch.setattr(ex, "_view_read", lambda cam, *a, **k: (np.zeros((4, 4, 3), np.uint8),
                                                                    fit if reads(cam) else None, "no marker read"))
        monkeypatch.setattr(ex, "_further_frames", lambda name, q, count, every=False: [
            (LOWER, lower, ([np.zeros((4, 4, 3), np.uint8)], [], {}))] if further else [])
        ex._over_skin = []
        _, record = ex.wrist_locate(np.eye(4), cfg)
        return [h for h, *same in overs if all(same)], searched, [v.get("over_m") for v in record["views"]], record
    seed_ = seed
    overs, searched, views, record = run(lambda cam: True)          # both D405s read it from 50 mm: done
    assert overs == [0.05] and searched == [] and views == [0.05] and record["wrist"]["poses"] == 2
    assert len(ex._over_skin) == 1
    overs, searched, views, _ = run(lambda cam: True, further=False)   # the session camera alone: up to 100 mm
    assert overs == [0.05, 0.10] and searched == [] and views == [0.05, 0.10] and len(ex._over_skin) == 2
    overs, searched, views, _ = run(lambda cam: False)               # neither reads it: the top-down views after
    assert overs == [0.05, 0.10] and len(searched) == 2 and views == [0.05, 0.10, None, None]
    assert any(text.startswith("locate view 2: one reachable") for _, _, text in setup.node.events)
    overs, searched, views, _ = run(lambda cam: True, seen=lambda h: 0 if h < 0.08 else 3)   # none in view at 50 mm
    assert overs == [0.05, 0.10] and views == [0.10] and searched == []


def test_the_over_centre_view_and_the_ready_move_share_a_heading_and_branch(tmp_path, monkeypatch):
    """The over-centre view goes at the heading and IK seed the ready move will take (_ready_for): searched on a new
    page and kept for the ready move (pen_heading takes it unsearched), so the ready move under it only descends (0.15-0.22
    rad over 37 setups' pages, 2026-10-24); on a page with a carried ready pose on the same print, that pose's."""
    import functools

    pytest.importorskip("pinocchio")
    from tatbot_description import robot_description
    from tatbot_motion.clik import Kinematics
    from tatbot_session import inspect as ins

    kin = Kinematics(robot_description(arms=("xarm",)), "xarm")
    page = np.eye(4)
    page[:3, :3] = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]   # the print's x along the base's -y
    page[:3, 3] = [0.400, 0.013, 0.150]
    ex = ex_mod.ArmExecutor(FakeNode(np.eye(4)), FakeIO(), kin, MOTION, STACK, tmp_path)
    ex.camera, ex.correction, ex.page_record = page.copy(), np.eye(4), {}
    monkeypatch.setattr(ex, "_dip_heading", lambda: None)
    searched, search = [], ex_mod.ready.pen_heading
    monkeypatch.setattr(ex_mod.ready, "pen_heading", lambda *a, **k: searched.append(1) or search(*a, **k))
    heading, seed = ex._ready_for(page, "p")
    assert len(searched) == 1 and np.allclose(seed[:6], POSTURE_TARGET[:6])
    view = ins.over_centre(kin, functools.partial(ex_mod.ready.solve_ik, iterations=100), page, (0.0, 0.0),
                           ex.io.measured(), heading, frame=ins.camera_frame("xarm"), clearance_m=0.015,
                           height_m=0.050, seed=seed)
    assert view is not None and np.allclose(ex.pen_heading(), heading) and len(searched) == 1
    q = ex_mod.ready.solve_ik_seeded(kin, geometry.tool_down_pose(ex.used(), [0.0, 0.0], 0.010, ex.pen_heading()),
                                     ex._ready_seed())
    assert np.max(np.abs(q[:6] - view[0][:6])) < 0.3
    turned = geometry.tool_down_pose(page, [0.0, 0.0], 0.010, ins.rpy_matrix([0.0, 0.0, 0.0], [np.pi, 0.0, 0.5]))
    ex.carried = {"arm": "xarm", "pattern_id": "p", "camera": page.tolist(), "plane": [0.0, 0.0, 1.0, -0.150],
                  "utc_s": ex.clock.utc(), "ready": {"q": [0.1] * 7, "heading": turned.tolist()}}
    ex._located_heading = None
    heading, seed = ex._ready_for(page, "p")
    assert len(searched) == 1 and np.allclose(heading, turned) and np.allclose(seed[:6], 0.1)
    assert ex._located_heading is None and ex._ready_for(page, "another print")[1][0] == pytest.approx(POSTURE_TARGET[0])


def _turned(deg: float) -> np.ndarray:
    out = np.eye(4)
    out[:2, :2] = [[np.cos(np.radians(deg)), -np.sin(np.radians(deg))], [np.sin(np.radians(deg)), np.cos(np.radians(deg))]]
    return out


def test_the_first_views_hint_is_carried_in_the_arms_base_and_turned_onto_the_next_page(setup, monkeypatch, tmp_path):
    """A view's azimuth is the page's and its reach the arm's: carried as the page's, a print turned 87-125 deg since its
    last setup searched every view, 63-83 s on the ros node, four setups running (2026-10-24). The first view's azimuth
    is carried about the base's z too and turned onto the next page, on another print alone; on the same print beside
    its own (which markers the tool hides is the print's), that alone when the two lie within 15 deg; a file carried
    before, by its page."""
    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "size_m": [0.045, 0.063], "pattern_id": "p"}}
    ex.page_record = {"touches": [{"tcp": np.eye(4).tolist()}],                # an over-centre view first
                      "locate": {"overhead": _turned(30.0).tolist(), "views": [{"over_m": 0.05}, {"azimuth_deg": 195.0}]}}
    ex.run_dir = tmp_path / "ros-draw" / "run"
    ex._carry_paper(_turned(31.0), {"pattern_id": "p"})
    carried = json.loads((tmp_path / "page-touched-xarm.json").read_text())
    assert carried["view_base_deg"] == pytest.approx(225.0) and carried["view_deg"] == 195.0
    ex.carried = None                                                       # a restarted stack: the carried file's
    assert ex._view_hint(np.eye(4), "q") == pytest.approx([225.0])         # another print: the base's alone
    assert ex._view_hint(_turned(-64.0), "q") == pytest.approx([289.0])    # turned: the same reach
    assert ex._view_hint(_turned(-64.0), "p") == pytest.approx([195.0, 289.0])
    assert ex._view_hint(_turned(25.0), "p") == pytest.approx([195.0])     # the print as it was: its own alone
    ex.carried, ex.run_dir = ex._carried(), None                           # the locate keeps no views here
    cfg = {"poses": 1, "wrist_floor_m": 0.002, "wrist_floor_rad": 0.01}
    searched = _locate_fakes(ex, monkeypatch, lambda az: az[1] if az else None)
    ex.wrist_locate(_turned(125.0), cfg)
    assert searched == [[180, 195, 210, 85, 100, 115]]                     # both, in one search
    ex.page_record = {"touches": [{"tcp": np.eye(4).tolist()}], "locate": {"views": []}}
    ex._carry_paper(_turned(90.0), {"pattern_id": "q"})                    # no view this setup: the last one's kept
    assert ex.carried["view_base_deg"] == pytest.approx(225.0) and ex.carried["view_deg"] == 195.0
    ex.carried = {"arm": "xarm", "camera": _turned(-72.0).tolist(), "view_deg": 300.0}   # carried by its page
    assert ex._view_hint(_turned(125.0), "p") == pytest.approx([103.0])
    ex.carried = {"arm": "left", "view_base_deg": 225.0}
    assert ex._view_hint(np.eye(4), "p") == []


@pytest.mark.parametrize("top_down", [True, False])
def test_the_locate_looks_down_on_the_page_near_the_pen_down_pose_before_any_oblique_view(setup, monkeypatch, top_down):
    """2026-10-21: views 35-40 deg off from 0.18-0.22 m saw a forearm print's 12 mm markers 20-35 px and squashed and
    read none (the print is kept facing up). Each view is sought first straight down (inspect.top_down: the
    page levelled, within 10 deg of the base's z from 0.19 m), and only when none is reached obliquely as before."""
    from tatbot_session import inspect as ins

    ex, grids = setup.ex, []
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "size_m": [0.045, 0.063], "pattern_id": "p"}}
    _locate_fakes(ex, monkeypatch, lambda az: None)

    def aim(kin, solve, page, xy, q, *, azimuths=None, **k):
        grids.append({key: k[key] for key in ins.TOP_DOWN if key in k})
        return (np.zeros(7), {"azimuth_deg": 200.0, "tilt_deg": 5.0}) if top_down == bool(grids[-1]) else None
    monkeypatch.setattr(ins, "aim", aim)
    tilted = geometry.rpy_matrix([0.3, 0.0, 0.1], [0.15, 0.0, 0.4])
    _, record = ex.wrist_locate(tilted, {"poses": 1, "wrist_floor_m": 0.002, "wrist_floor_rad": 0.01})
    assert len(record["views"]) == 1 and grids[0] == ins.TOP_DOWN and grids[1:] == ([] if top_down else [{}])


def test_the_locates_views_are_chosen_by_the_markers_they_see_past_the_tool(setup, monkeypatch):
    """2026-10-22: the locate's views put the silicone tile behind the tool; chosen by the markers they see
    (inspect.markers_seen, the fitted tool's footprint), straight down from as high as the print's smallest marker
    keeps its size and looking aside of it, three views over it saw 22-23 of its 23 where two 50 deg views saw 14-18."""
    from tatbot_session import inspect as ins

    ex, calls = setup.ex, []
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "size_m": [0.045, 0.063], "pattern_id": "p"}}
    _locate_fakes(ex, monkeypatch, lambda az: None)
    tile = SimpleNamespace(ids=[0], corners={0: np.zeros((4, 2))}, sides_m={0: 0.018})
    monkeypatch.setattr(ins, "print_artwork", lambda pattern: tile)
    monkeypatch.setattr(ins, "tool_footprint", lambda *a: np.zeros((720, 1280), bool))
    monkeypatch.setattr(ex_mod.config, "tool_datasheet", lambda repo, tool_id, arm=None: SimpleNamespace(profile=[]))
    cam = ex.wrist_camera("")
    monkeypatch.setattr(ex, "wrist_camera", lambda serial: SimpleNamespace(**vars(cam), k=np.diag([651.0, 651.0, 1.0])))

    def aim(kin, solve, page, xy, q, *, azimuths=None, **k):
        calls.append(k)
        return (np.zeros(7), {"azimuth_deg": 200.0, "tilt_deg": 5.0}) if len(calls) == 1 else None
    monkeypatch.setattr(ins, "aim", aim)
    ex.wrist_locate(np.eye(4), {"poses": 2, "wrist_floor_m": 0.002, "wrist_floor_rad": 0.01})
    down, oblique = calls[0], calls[2]
    assert callable(down["see"]) and down["around"] == ins.AROUND and down["distances_m"] == (0.19, 0.27)
    assert callable(oblique["see"]) and "around" not in oblique and "distances_m" not in oblique


@pytest.mark.parametrize("case", ["read", "exhausted", "no depth", "overhead pose"])
def test_a_blind_locate_reading_no_marker_searches_the_skin_the_overhead_depth_reads(setup, monkeypatch, case):
    """2026-10-21, a forearm print inked over: the overhead read no marker, the blind locate's two views over the last
    page read none, and the set-up refused. Its views reading nothing, a locate the overhead placed no page for searches
    on over the skin the overhead's depth reads (taken at rest): a view over each search point with skin under it, its
    page raised over that skin (and its way judged on that page), until one reads the print's markers, which place the
    page as any view's do. A search that reads none, or no depth to aim it, leaves the last page standing as before (the
    set-up then refuses as before); a locate about an overhead pose searches nothing."""
    from tatbot_session import inspect as ins

    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "size_m": [0.045, 0.063], "pattern_id": "p"}}
    _locate_fakes(ex, monkeypatch, lambda az: 200.0)
    planned, judged, read, said = [], [], [], []

    def aim(kin, solve, page, xy, q, *, azimuths=None, **k):
        planned.append((np.array(page), [float(v) for v in xy]))
        return np.zeros(7), {"azimuth_deg": 200.0, "tilt_deg": 40.0}

    sol = {"tx_m": 0.002, "ty_m": -0.041, "theta_rad": 0.03, "sigma": [0.001, 0.001, 0.005], "sides": []}

    def view_read(*a):
        read.append(a[5])
        hit = case == "read" and len(read) == 4   # the 2nd search view
        return np.zeros((4, 4, 3), np.uint8), (sol if hit else None), "" if hit else "no marker of the print read"

    x, y = np.meshgrid(np.arange(-0.06, 0.061, 0.002), np.arange(0.0, 0.081, 0.002))   # skin 4 mm up, toward +y
    skin = np.c_[x.ravel(), y.ravel(), np.full(x.size, 0.004)]
    monkeypatch.setattr(ins, "aim", aim)
    monkeypatch.setattr(ex, "_view_read", view_read)
    monkeypatch.setattr(ex, "lowest_over_page", lambda traj, page=None: judged.append(page) or 1.0)
    monkeypatch.setattr(ex, "event", lambda kind, text, *a: said.append(text))
    monkeypatch.setattr(ex, "_overhead_skin", lambda page, ledger=None: "no reply" if case == "no depth" else
                        pytest.fail("searched about an overhead pose") if case == "overhead pose" else skin)
    prior = geometry.rpy_matrix([0.32, 0.05, 0.07], [0.0, 0.0, 0.4])
    cfg = {"poses": 2, "wrist_floor_m": 0.002, "wrist_floor_rad": 0.01, "overhead_sigma_m": 0.005,
           "overhead_sigma_rad": 0.02}
    page, record = ex.wrist_locate(prior, cfg, alone=case != "overhead pose")
    if case in ("no depth", "overhead pose"):
        assert len(record["views"]) == 2 and "search" not in record and np.allclose(page, prior)
        assert ("wrist search: no overhead depth to aim it (no reply)" in said) == (case == "no depth")
        return
    aims = record["search"]
    assert len(aims) == 9 and np.allclose(aims[0]["xy"], [0.0, 0.04]) and all(a["rise_m"] == pytest.approx(0.012)
                                                                               for a in aims)   # centred on the skin
    assert "wrist search: the overhead's depth reads skin under 9 of 9 points about the last page, the views raised " \
           "up to 12.0 mm over it: 9 more locate views" in said
    for (aimed, xy), at in zip(planned[2:], aims, strict=False):   # each search view over its own skin, raised
        assert xy == at["xy"] and np.allclose(aimed, prior @ geometry.translation([0.0, 0.0, at["rise_m"]]))
    assert judged[:2] == [None, None] and all(np.allclose(j, a) for j, (a, _) in zip(judged[2:], planned[2:], strict=True))
    assert read[2][0][3] == pytest.approx(0.0315 + 0.010 + 0.04)   # the print read as far as it may have moved
    if case == "exhausted":
        assert len(record["views"]) == 11 and np.allclose(page, prior) and record["wrist"] is None
        assert said[-1].startswith("wrist locate: 11 views of the print reached, none read its markers; the last page")
        return
    assert len(record["views"]) == 4 and record["views"][3]["search"] == aims[1]
    assert abs(aims[1]["xy"][0]) == pytest.approx(0.0325) and aims[1]["xy"][1] == pytest.approx(0.04)   # beside it
    assert "wrist search: view 3 over the skin {:+.0f} +40 mm from the last page read the print's markers".format(
        aims[1]["xy"][0] * 1e3) in said
    assert np.allclose(page, prior @ np.linalg.inv(ins.correction_matrix(0.002, -0.041, 0.03)))


def test_the_search_reads_the_overheads_depth_in_the_last_pages_frame_or_says_why_not(setup, monkeypatch):
    """The overhead's capture (the D555 owner's, over the bus) deprojected, carried into the arm's base by the world
    transform and into the page's frame; without a capture or a transform, why, and no search."""
    from tatbot_bridge import capture

    ex, closed = setup.ex, []
    intrinsics = {"schema": "tatbot.camera-intrinsics/1", "fx": 50.0, "fy": 50.0, "ppx": 30.0, "ppy": 20.0}
    shot = {"depth_m": np.ones((40, 60), np.float32), "metadata": {"attributes": {"intrinsics": json.dumps(intrinsics)}}}

    class Camera:
        def __init__(self, repo):
            pass

        def capture(self, after_ns):
            return shot

        def close(self):
            closed.append(True)
    monkeypatch.setattr(capture, "Camera", Camera)
    cleared = []   # the arm at rest first, out of the overhead's view (2026-10-21: it stood over the piece)
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None: cleared.append(len(closed)))
    down = geometry.rpy_matrix([0.1, 0.0, 1.2], [np.pi, 0.0, 0.0])   # looking straight down from 1.2 m
    monkeypatch.setattr(ex.node, "base_from_world", lambda arm: down, raising=False)
    points = ex._overhead_skin(geometry.translation([0.1, 0.0, 0.19]))
    assert closed and points.shape == (600, 3) and np.allclose(points[:, 2], 0.01)
    assert np.allclose(points[:, :2].mean(axis=0), [-0.02, 0.02])   # every second pixel's mean: one pixel off centre
    monkeypatch.setattr(ex.node, "base_from_world", lambda arm: None, raising=False)
    assert ex._overhead_skin(np.eye(4)) == "no transform to the arm's base"
    monkeypatch.setattr(Camera, "capture", lambda self, after_ns: (_ for _ in ()).throw(RuntimeError("no reply")))
    assert ex._overhead_skin(np.eye(4)) == "no reply" and len(closed) == 3 and cleared == [0, 1, 2]


@pytest.mark.parametrize("off_mm, deg, views, aside", [(34.9, 0.0, 2, True), (0.0, 7.7, 2, True),
                                                     (5.0, 1.0, 2, False), (34.9, 7.7, 1, False)])
def test_the_locate_sets_aside_an_overhead_pose_two_wrist_views_read_past_three_sigmas(setup, monkeypatch, off_mm, deg,
                                                                                      views, aside):
    """2026-10-20, a resume: the overhead's first pose came while its poses jumped 35-80 mm frame to frame; two wrist
    views read the print 34.9 mm, 7.7 deg from it, and the fused page stood 7 mm off the print (the holds' 7.8 mm
    shift then came within 1.2 mm of their curved limit). Past three sigmas of the two (13.4 mm or 5.4 deg here) by two
    views or more the wrist's own estimate places the page; nearer, or by one view, the two are fused as before."""
    from tatbot_session import inspect as ins

    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "size_m": [0.045, 0.063], "pattern_id": "p"}}
    cfg = {"poses": views, "wrist_floor_m": 0.002, "wrist_floor_rad": 0.0175, "overhead_sigma_m": 0.004,
           "overhead_sigma_rad": 0.026}
    _locate_fakes(ex, monkeypatch, lambda az: 200.0 if az is None else az[0])
    read = (-off_mm / 1e3, 0.0, -np.radians(deg))
    sol = {"tx_m": read[0], "ty_m": read[1], "theta_rad": read[2], "sigma": [0.001, 0.001, 0.005], "sides": "lr"}
    monkeypatch.setattr(ex, "_view_read", lambda *a: (np.zeros((4, 4, 3), np.uint8), dict(sol), ""))
    prior = geometry.rpy_matrix([0.32, 0.04, 0.003], [0.0, 0.0, -1.55])
    page, record = ex.wrist_locate(prior, cfg)
    fused = read if aside else [ins.fuse([((0.0, 0.0, 0.0), (0.004, 0.004, 0.026)),
                                          (read, (0.002, 0.002, 0.0175))])[k] for k in ("tx_m", "ty_m", "theta_rad")]
    assert np.allclose(page, prior @ np.linalg.inv(ins.correction_matrix(*fused)))
    assert record["fused"]["overhead_set_aside"] is aside and len(record["views"]) == views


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
    ex.tracker.drawing_gap = {LINE["id"]: [-0.0059]}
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
    t._grabs.append((f"{op['id']}-draw-0", op["id"], np.zeros(2), grab))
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
    t._grabs.append((f"{op['id']}-draw-0", op["id"], np.zeros(2), grab))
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


def test_a_look_that_reads_no_skin_sets_the_page_up_afresh_at_once(setup, monkeypatch):
    """No skin under a stroke's look where the field has it: the sheet left (four runs on 2026-11-19, the mount lifted
    away each time). The arm retracts and waits at once, rather than going on to hover over the empty table."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["track"] = {"look_m": 0.015}
    done = []
    ex.tracker = SimpleNamespace(cam=object(), correcting=False, skin_here=lambda: None)
    monkeypatch.setattr(ex, "surface", _level_surface)
    monkeypatch.setattr(ex, "plan_hover", lambda op, seed, snap, from_arc=0.0, look=0.0: None)
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": done.append(why))
    op = _stroke_at("s0002", 0.0, 0.0)
    ex._look_over({"ops": [op]}, op, 0.0, setup.ledger)
    assert len(done) == 1 and "reads no skin where the page has it: the sheet may have left" in done[0]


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
    prog["page"] = {"kind": "stencil", "size_m": [0.120, 0.120], "clear_m": [0.100, 0.100]}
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
    """When the elevated look's curved gauge ring drops out over dark ink, agreeing stencil markers in that same frame
    confirm the page within the height and lateral stops instead of wiping the filter; out-of-bounds or missing markers
    still trigger _reacquire."""
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.stack["page"]["track"] = {"look_m": 0.015, "stop_m": 0.005}
    done = []
    ex.tracker = SimpleNamespace(cam=object(), correcting=False, skin_here=lambda: None,
                                 print_here=lambda surface: seen)
    monkeypatch.setattr(ex, "surface", _level_surface)
    monkeypatch.setattr(ex, "plan_hover", lambda op, seed, snap, from_arc=0.0, look=0.0: None)
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger: make())
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": done.append(why))
    op = _stroke_at("s0081", 0.0, 0.0)
    ex._look_over({"ops": [op]}, op, 0.0, setup.ledger)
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
    ex.tracker.drawing_gap = {LINE["id"]: [-0.001]}
    ex._read_under(LINE, traj, 0, state)
    assert ex._stop_why is None
    ex.tracker.drawing_gap.setdefault(LINE["id"], []).append(-0.020)
    ex._read_under(LINE, traj, 0, state)
    assert "20.0 mm under the field" in (ex._stop_why or "")
    ex._stop_why, state["moved"] = None, 0.9
    ex.tracker.drawing_gap.setdefault(LINE["id"], []).append(0.004)
    ex._read_under(LINE, traj, 0, state)
    assert "4.0 mm over the field" in (ex._stop_why or "")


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
    ex.tracker.drawing_gap = {LINE["id"]: gaps}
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
    stub._grabber, stub._drawn_end, stub.lift_reading = None, {}, False
    ex._chain_snap = stub.snapshot()
    ex.machine = Switch()
    ex.machine.set(True)
    reasons = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id: reasons.append(why))

    def late_frame(*args, **kwargs):
        ex_mod.track.Tracker._say(stub, {"moving": True, "skin_tilt_rad": np.radians(25.), "skin_gap_m": .0001},
                                  "", LINE["id"], ex.clock.now())

    stub.after_lift = MethodType(ex_mod.track.Tracker.after_lift, stub)
    stub.drain = late_frame
    ex._track_lift({"ops": [LINE, next_op]}, LINE, setup.ledger)
    if next_op is CONT:
        assert ex.machine.on
        stub.while_drawing = late_frame
        ex._read_under(CONT, SimpleNamespace(t=[1.], arc_m=[0.]), 0, {"moved": .9})
        reasons.append(ex._stop_why)
    assert len(reasons) == 1 and f"under {LINE['id']} reads tilted 25.0" in (reasons[0] or "")
    assert ex.machine.log == [True, False]
    ex._drop_skin()
    assert ex._take_skin_stop() is None


@pytest.mark.parametrize("next_read_fails", [False, True])
def test_a_depth_breach_drained_after_lift_requires_a_fresh_page(setup, monkeypatch, next_read_fails):
    ex = setup.ex
    ex.tracker = StubTracker([0., 0.])
    def after_lift(op):
        ex.tracker.drawing_gap = {op["id"]: [-.028, .0001]}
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
    ex.tracker.drawing_gap = {LINE["id"]: [-0.025]}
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


@pytest.mark.parametrize("risen", [False, True])
def test_a_continue_after_a_latch_lifts_and_measures_the_skin_again_before_the_needle_goes_back(setup, monkeypatch, risen):
    """An e-stop or a latch mid-stroke leaves the needle at the skin, and a person may move while the arm waits: continue
    rejoined the stroke pen-down where it stopped, unmeasured (the hover stop skipped a pen within final_m of the page,
    and every pen-down continuation). Now the pen lifts along the page's normal first, the overhead's markers are read
    (a skin risen 9 mm sets the page up again), the hover measures over where the stroke goes on, a continuation's too,
    and only then the needle goes down, from its arc (re-approached, never joined)."""
    ex, io, node = setup.ex, setup.io, setup.node
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["page"]["source"], ex.workspace = "stencil", dict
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


def test_the_body_ends_a_wait_only_once_it_has_said_back_for_a_while(setup):
    """page.body.mode shorten: a wait for a still sheet ends when the arm has stood still and back for BODY_STILL_S, on
    an inked run as on a rehearsal. Mode log, a watch that raises or that says no ends nothing, and the page set-up that
    follows is untouched."""
    ex, node = setup.ex, setup.node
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


def test_a_page_lost_in_the_overheads_clear_view_is_the_one_sheet_it_reads_there(setup):
    """2026-11-14: the bridge follows a sheet only within page.copies same_m of its last reading, so one pushed 57 mm
    under the arm stood lost in plain view for 5 min 15 s. With the arm clear, the one sheet read within rehome_m of
    where the page stood is asked for as the page; one farther, none, or a page not lost, is not."""
    ex, node = setup.ex, setup.node
    ex.stack = dict(STACK, page=dict(STACK["page"], copies={"same_m": 0.05, "rehome_m": 0.15}))
    ex.clock = Ticking(10.0)
    node.camera_page = lambda arm: (np.eye(4), {"source": "lost"})
    assert not ex._rehome() and ex.clock.t == 15.0 and not node.chosen   # no sheet read alone: REHOME_S waited out
    node.lone = np.array([0.2, 0.0, 0.0])
    assert not ex._rehome() and not node.chosen                          # 200 mm off: another mount's
    node.lone = np.array([0.05, -0.03, 0.0])
    assert ex._rehome() and node.chosen[0][0] == ex.arm and np.allclose(node.chosen[0][1], [0.05, -0.03])
    assert "58 mm from where the page stood" in node.events[-1][2]
    node.camera_page = lambda arm: (np.eye(4), {"source": "measured"})
    assert not ex._rehome() and len(node.chosen) == 1


def test_a_lost_page_with_the_print_read_only_now_and_then_is_still_rehomed(setup):
    """Round a bottle (2026-11-22) the overhead read the print in one frame of three to five: three turns in a row
    never read it and the lone sheet was never asked for. Turns that read nothing are skipped, and while any turn reads
    a sheet the wait goes on to REHOME_WAIT_S; with nothing read it ends at REHOME_S, as before."""
    ex, node = setup.ex, setup.node
    ex.stack = dict(STACK, page=dict(STACK["page"], copies={"same_m": 0.05, "rehome_m": 0.15}))
    node.camera_page = lambda arm: (np.eye(4), {"source": "lost"})
    sheet = np.array([0.03, 0.0, 0.0])
    ex.clock = Ticking(10.0, lambda t: node.in_view.append((t, [sheet])) if t % 4 == 0 else None)
    assert not ex._rehome() and ex.clock.t == 10.0 + ex.REHOME_WAIT_S   # a sheet read: waited on, never alone enough
    node.in_view.clear()
    ex.clock = Ticking(10.0)
    assert not ex._rehome() and ex.clock.t == 15.0                     # nothing read: REHOME_S, as before


def test_a_lost_page_with_sheets_in_view_the_bridge_refuses_names_them_for_sheet_at(setup, monkeypatch):
    """ros-touch 998d (2026-11-22): the bridge still followed a spare that had left the view, the overhead read the
    bottle's sheet in plain view, and the set-up waited 55 s to refuse with "give the overhead a clear view". Once
    REFUSED_TURNS turns read sheets while the bridge holds no page the wait ends, and the refusal names each sheet
    for --sheet-at; with none read it waits as before."""
    from tatbot_session.executor import SheetsInView

    ex, node = setup.ex, setup.node
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil", wait_s=60.0))
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None, **kw: None)
    monkeypatch.setattr(ex, "_rehome", lambda: False)
    lost = (np.eye(4), {"source": "lost", "measured_age_s": 400.0})

    def wait(arm, timeout, max_lost_s=None, should_stop=None, since=None):
        end = ex.clock.now() + timeout
        while ex.clock.now() < end and not (should_stop and should_stop()):
            ex.clock.sleep(1.0)
        return lost
    monkeypatch.setattr(node, "wait_camera_page", wait)
    sheet = np.array([0.4036, -0.0224, 0.03])
    ex.clock = Ticking(100.0, lambda t: node.in_view.append((t, [sheet])) if t >= 115 and t % 3 == 0 else None)
    with pytest.raises(SheetsInView, match=r"reads 1 sheet\(s\) of the print, none of them the page .*at 404,-22 mm.*"
                                            r"--sheet-at=404,-22"):
        ex._wait_page()
    assert ex.clock.t < 130.0                                          # three turns that read it, not 60 s
    node.in_view.clear()
    ex.clock = Ticking(100.0)
    with pytest.raises(RuntimeError, match="give the overhead cameras a clear view") as plain:
        ex._wait_page()
    assert not isinstance(plain.value, SheetsInView) and ex.clock.t == 160.0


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
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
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
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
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
    ex.stack = copy.deepcopy(STACK)
    ex.stack["page"].update(source="stencil")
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
    ex.stack = copy.deepcopy(STACK)
    ex.stack["page"].update(source="stencil", pattern_id="stencil-a", static_run="black")
    black = tmp_path / "ros-draw" / "black"
    black.mkdir(parents=True)
    located = np.eye(4)
    located[0, 3] = 0.0068
    page = {"pattern_id": "stencil-a", "camera_at_setup": located.tolist(), "correction": np.eye(4).tolist(),
            "locate": {"overhead": np.eye(4).tolist()}, "holds": {"used": True}}
    (black / "ledger.jsonl").write_text(json.dumps({"arm": ex.arm, "event": "page", "workspace": {"tool": "3rl"},
                                                    "page": page}) + "\n")
    ex.run_dir = tmp_path / "ros-draw" / "red"
    ex.run_dir.mkdir()
    kept = ex._static_page()
    assert kept["camera_at_setup"] == page["camera_at_setup"]
    node.camera = None                                                    # the overhead reads no print
    assert ex.restore_page(kept) and np.allclose(ex.camera, located)
    ex.stack["page"]["pattern_id"] = "stencil-b"
    with pytest.raises(RuntimeError, match="placed no page of stencil-b"):
        ex._static_page()
    ex.stack["page"]["static_run"] = "missing"
    with pytest.raises(RuntimeError, match="no ledger"):
        ex._static_page()


def test_a_resume_clears_the_view_for_a_sheet_the_arm_hides_and_keeps_the_holds_placed_page(setup, monkeypatch):
    """2026-10-06: the arm stopped over the print, the overhead saw no fresh pose, and the page set up again without
    readable holds landed 7.7 mm from the first half on an unmoved sheet."""
    import copy

    ex, node = setup.ex, setup.node
    ex.stack = copy.deepcopy(STACK)
    ex.stack["page"].update(source="stencil", wait_s=1.0)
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
    assert any("would dip below the retracted tip; holding high for the cameras" in text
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
    ex._carry_paper(np.eye(4), {"pattern_id": "stencil-forearm"})
    assert ex.carried["plane"] is None and ex.carried["pattern_id"] == "stencil-forearm"
    carried = ex._carried_paper(np.eye(4), {"pattern_id": "stencil-forearm"})
    assert carried is not None and "offset_m" not in carried


def test_a_curved_page_refuses_a_writing_height_reference_before_the_arm_moves(setup, monkeypatch):
    """ros_writing_height measures along the overhead pose's plane and reads the page's locate record, which a curved
    page has none of: it raised KeyError after the arm stood over its first hold. A curved page's depth is its field's
    (the ride, trim_stop_m, the depth holds)."""
    ex, program, _ = _curved_executor(setup, monkeypatch)
    with pytest.raises(ValueError, match="writing-height reference is a flat page's"):
        ex.draw({**program, "resources": [], "writing_height_reference": {"lift_m": 0.001}}, setup.ledger, touch=False)
    assert not ex.io.executed


def test_a_curved_hold_with_no_skin_fitted_is_not_read_on_a_plane():
    """A curved page's first hold before its skin is fitted: the gauge's plane through the tip stands 2.9 mm off a
    40 mm forearm 15 mm out, so no map is rectified on it (the markers' own depth reads the frame instead)."""
    from tatbot_session import inspect as ins

    def fails(*args, **kwargs):
        raise AssertionError("snapped onto a plane")

    frame = SimpleNamespace(n=[0.0, 0.0, -1.0], c=[0.0, 0.0, 0.1])
    original, ins.snap_to_plane = ins.snap_to_plane, fails
    try:
        assert ins.hold_tip([None], [frame], {}, [0.0, 0.0, 0.1], np.eye(4), {"size_m": [0.05, 0.05]}, object(),
                            curved=True) is None
    finally:
        ins.snap_to_plane = original


def test_curved_continuation_checks_the_start_along_the_configured_pen_axis(setup, monkeypatch):
    ex, program, _ = _curved_executor(setup, monkeypatch)
    ex.stack["page"]["surface"]["pen_lean_deg"] = 90.0
    ex._install_surface(ex._fit_surface(program, ex.used()))
    ex.pen = tatbot_motion.PenDown(tatbot_motion.HOVER, 0.006, 0.0)
    monkeypatch.setattr(tatbot_motion, "joins", tatbot_motion.plan.joins)
    op = {**LINE, "continues": True, "points_m": [[0.012, 0.0], [0.012, 0.01]]}
    surface = ex.surface()
    skin, normal = surface.lift(op["points_m"][:1])
    square = surface.base[:3, 2]
    ex.io.q[:3] = skin[0] + square * (ex.pen.height_m / (square @ normal[0]))
    assert ex._joins(op, 0.0)
    ex.io.q[:3] = skin[0] + ex.pen.height_m * normal[0]
    assert not ex._joins(op, 0.0)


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
    ex.stack["page"].update(source="stencil")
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
    ex.stack["page"].update(source="stencil", surface={"mode": "fitted"})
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
    assert prior_clearance * 1000 == pytest.approx(12.89, abs=.01)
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


def test_after_a_move_no_blind_page_is_approached_and_the_first_hold_goes_up_and_over(setup, monkeypatch):
    """After a move only the overhead's fresh page places the sheet: never the last page raised (BLIND_LIFT_M), whose
    height is the skin's before the move, and the page's first hold travels up and over (READY_HIGH_M out along the
    normal at either end) onto its stand. A set-up again for no move may still start from the last page."""
    ex = setup.ex

    class StopError(Exception):
        pass
    asked = []

    def wait_page(ledger=None, clear=False, last=None, *, after_retract=False):
        asked.append(last)
        raise StopError
    monkeypatch.setattr(ex, "_wait_page", wait_page)
    monkeypatch.setitem(ex.stack["page"], "source", "stencil")
    monkeypatch.setattr(ex, "_last_page", lambda again: {"camera_at_setup": np.eye(4).tolist()})
    monkeypatch.setattr(ex, "_kept_page", lambda: None)
    for afresh in (True, False):
        ex._again, ex._afresh = True, afresh
        with pytest.raises(StopError):
            ex.setup_page({"ops": [LINE]}, False)
        assert (asked[-1] is None) == afresh and ex._approach_high == afresh
    monkeypatch.setattr(ex, "_curved", lambda: True)   # a curved page: every set-up so, a goal's first too
    ex._again = ex._afresh = False
    with pytest.raises(StopError):
        ex.setup_page({"ops": [LINE]}, False)
    assert asked[-1] is None and ex._approach_high

    def blind(ledger=None, clear=False, last=None, *, after_retract=False):
        raise RuntimeError("no page pose for xarm (page.source stencil)")
    monkeypatch.setattr(ex, "_wait_page", blind)
    with pytest.raises(RuntimeError, match=r"no page pose for xarm .*: a page set up afresh .* is placed by the "
                                           r"overhead's fresh page alone.*the run stops"):
        ex.setup_page({"ops": [LINE]}, False)
    travels = []
    monkeypatch.setattr(ex, "_hop_plan", lambda seed, start, hop, rise=None: travels.append((hop, rise)) or "plan")
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger=None, **kwargs: make())
    ex._approach_high, ex._hop_from = True, None
    ex._hold_travel(0, np.eye(4))
    assert travels == [(True, ex.READY_HIGH_M)] and not ex._approach_high
    ex._hop_from = None   # lifted off it
    ex._hold_travel(1, np.eye(4))
    assert travels[-1] == (False, None)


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


def test_a_far_curved_hold_steps_down_by_5_mm_three_times_at_most_and_the_holds_after_it_start_there(setup,
                                                                                                    monkeypatch):
    """Silicone's first hold read 18 mm on agreeing frames: the tip goes down 5 mm, reads again where it aimed, and
    3 mm more; the holds after it, with no skin of its about them (_hold_start), start 5 mm over there and come down
    one step. A skin 30 mm under the tip takes three 5 mm steps and is read 15 mm under it; one that reads 3 mm off
    where the step aimed takes no second step."""
    ex, _, made = _gauged(setup, monkeypatch, _still_skin([18.03, 17.98, 18.0, 17.99, 18.0]), fresh=True, patches=False)
    assert ex._gauge_point(0, [0.0, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [m[2] for m in made] == pytest.approx([0.010, 0.005, 0.00202]) and ex._hold_low == pytest.approx(0.00798)
    assert ex._gauge_point(1, [0.01, 0.0], {"known": False, "level": 0.0}, 0.010, np.eye(4))
    assert [m[2] for m in made[3:]] == pytest.approx([0.00702, 0.00202])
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


def test_a_rise_on_frames_that_disagree_holds_for_the_holds_tries_and_the_holds_after_it_once_confirmed(setup,
                                                                                                        monkeypatch):
    """A reading whose frames disagree, one of them 3 mm under the tip, raises it 7 mm at once, and the hold's next
    try starts there; only a firm reading sets where the holds after it start (with no first hold's skin about them):
    none, and the next hold starts 5 mm over where the first began; one at the raised stand, and it starts 5 mm over
    that."""
    rise, apart = [3.0, 9.0, 12.0, 14.0, 16.0], [13.0, 8.5, 11.0, 12.0, 15.0]
    for tries, low, next_at in (([apart, apart], 0.0, 0.015), ([[11.0] * 5], -0.007, 0.022)):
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


@pytest.mark.parametrize("reading", ["tilt_on_arrival", "slide_visible_after_grab"])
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
        ex.clock.t = 15.3
        return _level_ring(0.001)

    ex.move = arrive
    ex.tracker = SimpleNamespace(cam=object(), correcting=False, skin_here=slow_skin)
    ex._look_over({"ops": [LINE]}, LINE, 0.0, setup.ledger)
    assert len(reacquired) == 1
    if reading == "tilt_on_arrival":
        assert not grabs and "tilted" in reacquired[0]
    else:
        assert grabs == [True] and "off the approaching stroke" in reacquired[0]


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
                lift_at_end=True, pen=None, surface=None, lean=None, design_points_m=None):
        setup.calls.append({"op": op["id"], "points": np.asarray(op["points_m"], float), "seed": q_seed.copy()})
        surfaces.append(surface)
        return line_traj(op, from_arc_m)

    def plan_hover(op, *, base_from_page, q_seed, kin, motion, from_arc_m=0.0, pen=None, surface=None, lean=None,
                   look_m=0.0, design_points_m=None):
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
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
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
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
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
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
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
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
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
    ex.stack = copy.deepcopy(STACK)
    ex.stack["page"].update(source="stencil")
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
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"], ex.stack["page"]["track"] = "real", {"mode": "correct"}
    ex.stack["page"].update(source="stencil", surface={"follow_m": 0.0015})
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


def test_a_mid_draw_set_up_holds_on_the_last_holds_height_and_normal_whatever_the_overheads_tilt(setup):
    """2026-10-19: one of ten mid-draw re-setups took the overhead's pose with the arm over the sheet, tilted 11.5 deg
    and raised 3.8 mm, and its holds stood that far off the skin. Set up again, the page is the one in use moved in its
    own plane as the markers put the sheet: an overhead tilted 12 deg and raised 4 mm moves neither its normal nor its
    height, a 4 mm slide along the print moves it 4 mm. A first setup takes the overhead's pose."""
    ex, node = setup.ex, setup.node
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
    held = geometry.rpy_matrix([0.3, 0.05, 0.03], [0.02, -0.03, 0.4])    # the page the last holds placed
    ex.camera, ex.correction = np.eye(4), held
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at, node.world = still, 0.0, held @ np.linalg.inv(TILE_WORLD)   # it reads that page
    node.camera = held @ geometry.rpy_matrix([0, 0, 0.004], [np.radians(12.0), 0, 0])
    node.marks = [(time.monotonic() + 1.0, _tile_seen(dx=0.004)[0])] * 3
    ex._again = True
    ex.setup_page({"ops": [LINE]}, False, setup.ledger)
    d = np.linalg.inv(held) @ ex.used()
    assert np.allclose(d[:3, 2], [0, 0, 1], atol=1e-6) and np.allclose(d[:3, 3], [0.004, 0.0, 0.0], atol=2e-4)
    assert any("the overhead's pose not read" in text for _, _, text in node.events)
    ex.setup_page({"ops": [LINE]}, False, setup.ledger)                  # a first setup: the overhead places it
    assert np.allclose(ex.used(), node.camera) and node.since == [None, None]   # neither cleared the view for it


def test_a_mid_draw_set_up_of_a_risen_or_sunk_sheet_is_placed_by_the_overhead_as_at_a_first_setup(setup):
    """A limb lifted 30 mm reads ~23 mm of slide across the overhead's rays: kept on the last holds' height its holds
    would stand 20 mm in the skin and its locate views low over it. Its corners read the rise along the page's normal,
    and past RISE_M the overhead's pose, which rose with the sheet, places the page as at a first setup. 3 mm keeps
    it: its holds stand 7 mm over the skin and are held again there."""
    ex, node = setup.ex, setup.node
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
    ex.camera, ex.correction = np.eye(4), np.eye(4)
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at = still, 0.0
    node.marks = [(time.monotonic() + 1.0, _tile_seen(lift=0.003)[0])] * 3
    kept = ex._kept_page()
    assert kept is not None and np.allclose(kept[:3, 2], [0, 0, 1]) and abs(kept[2, 3]) < 1e-9
    for lift in (0.030, -0.010):
        node.marks = [(time.monotonic() + 1.0, _tile_seen(lift=lift)[0])] * 3
        assert ex._kept_page() is None
        assert f"{lift * 1e3:+.1f} mm along the page's normal" in node.events[-1][2]
    for seen in (_tile_seen(dx=0.055), _tile_seen(turn_deg=11.0)):   # a big move is never kept, risen or not
        node.marks = [(time.monotonic() + 1.0, seen[0])] * 3
        assert ex._kept_page() is None and "page.replan_*" in node.events[-1][2]
    node.camera = geometry.translation([0.0, 0.0, 0.030])
    ex._again = True
    ex.setup_page({"ops": [LINE]}, False, setup.ledger)
    assert np.allclose(ex.used(), node.camera)


@pytest.mark.parametrize("rise", [0.006, 0.012])
def test_a_risen_limb_set_up_mid_draw_starts_from_the_overheads_risen_page_never_the_paper_touched_before(setup,
                                                                                                         monkeypatch, rise):
    """Review, 2026-10-19: a limb lifted 6-14 mm mid-draw was set up again from the overhead, but the paper this run's
    first setup touched (within page.carry_move_m of the risen pose) put the ready move and the holds' prior back on
    the old skin: a curved first hold 10 mm over it stood 2 mm in a limb lifted 12 mm. A mid-draw set-up carries no
    paper's height, and a first setup none the cameras' page stands past RISE_M from along its normal; both keep the
    page's ready pose (its IK branch and pen heading)."""
    ex, node = setup.ex, setup.node
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
    ex.camera, ex.correction = np.eye(4), np.eye(4)
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at = still, 0.0
    ready = {"q": [0.1] * 7, "heading": np.eye(4).tolist()}
    ex.carried = {"arm": ex.arm, "pattern_id": node.page_info["pattern_id"], "camera": np.eye(4).tolist(),
                  "plane": [0.0, 0.0, 1.0, 0.0], "utc_s": ex.clock.utc(), "run": "first", "ready": ready}   # skin at z 0
    node.marks = [(time.monotonic() + 1.0, _tile_seen(lift=rise)[0])] * 3
    node.camera = geometry.translation([0.0, 0.0, rise])     # the overhead's pose rose with the limb
    seen = {}
    monkeypatch.setattr(ex, "go_ready", lambda ledger=None: seen.update(ready=float(ex.used()[2, 3])))

    def touches(points_xy, ledger=None, known=False, program=None):
        seen.update(prior=float((ex.camera @ ex.prior_correction)[2, 3]), known=known)
        return []

    monkeypatch.setattr(ex, "page_touches", touches)
    ex._again = True
    ex.setup_page({"ops": [LINE]}, True, setup.ledger)
    assert seen == {"ready": pytest.approx(rise), "prior": pytest.approx(rise), "known": False}
    assert ex._page_ready() == ready
    for z, carried in ((rise, False), (0.002, True)):        # a run's first setup: the paper only while it stands
        node.camera = geometry.translation([0.0, 0.0, z])
        ex.setup_page({"ops": [LINE]}, True, setup.ledger)
        assert seen["known"] is carried and seen["prior"] == pytest.approx(0.0 if carried else z, abs=1e-9)
        assert ex._page_ready() == ready
    texts = [text for _, _, text in node.events]
    assert f"the cameras' page stands {rise * 1e3:+.1f} mm along its normal from where run first touched the paper: " \
           "its height not carried" in texts and sum("the paper as run first touched it" in text for text in texts) == 1


class _LocatedError(Exception):
    pass


def test_a_curved_page_set_up_afresh_starts_on_the_overheads_page_never_the_last_skins_height(setup, monkeypatch):
    """2026-10-20: a silicone's set-up left a correction 9.1 mm under the overhead's page and 5.2 deg off it, and the
    stack's next set-up, a live forearm the overhead reads 4.7-6.1 mm over its skin, would take it as its prior: its
    ready pose and first hold 6.6-9.0 mm over the skin, the ready move's floor 1.6-4 mm (the night before, so, a first
    hold 7.6 mm over a forearm). A curved page set up afresh starts on the overhead's own page, the last correction's
    XY offset in its plane kept: the locate's clearance (no old field), the ready move and the holds are judged
    there, and no carried paper's height moves it. A flat page carries the paper as before."""
    ex, program, skin = _curved_executor(setup, monkeypatch)
    ex._install_surface(ex._fit_surface(program, ex.used()))  # the last set-up's field
    ex.stack["page"].update(source="stencil", locate={"wrist": True})
    ex._sensing = SimpleNamespace(wrist="real", ready=lambda arm: False)
    overhead = geometry.rpy_matrix([0.32, 0.05, 0.10], [0.1, 0.0, 0.4])
    n = overhead[:3, 2]
    setup.node.camera = overhead
    setup.node.marks = [(time.monotonic() + 10.0, _tile_seen()[0])]   # three markers: the overhead's tilt is read
    ex.carried = {"arm": ex.arm, "pattern_id": setup.node.page_info["pattern_id"], "camera": overhead.tolist(),
                  "plane": [*n.tolist(), 0.008 - float(n @ overhead[:3, 3])], "utc_s": ex.clock.utc(), "run": "silicone"}
    seen = {}

    def wrist_locate(prior, cfg, ledger=None, program=None, surface=None, alone=False):
        seen.update(view=ex.used(), clear=ex.surface())
        return prior, {}

    def touches(points_xy, ledger=None, known=False):   # a flat page's set-up holds
        seen.update(known=known)
        raise _LocatedError

    def placed(program, ledger, contacts):   # where the page is placed: a curved page's strokes then hold on it
        seen.update(prior=ex.camera @ ex.prior_correction, contacts=contacts)
        raise _LocatedError

    monkeypatch.setattr(ex, "wrist_locate", wrist_locate)
    monkeypatch.setattr(ex, "go_ready", lambda ledger=None: seen.update(ready=ex.used(), field=ex.surface()))
    monkeypatch.setattr(ex, "page_touches", touches)
    monkeypatch.setattr(ex, "_place_by_holds", placed)
    ex.correction = ex.prior_correction = geometry.rpy_matrix([0.0039, 0.0051, -0.0091], np.radians([5.2, 0.0, 2.0]))
    ex.page_record["holds"] = {"used": True}   # the last page its holds placed: its offset carries (_offset_carries)
    with pytest.raises(_LocatedError):
        ex.setup_page(program, True, setup.ledger)
    level = overhead @ geometry.translation([0.0039, 0.0051, 0.0])
    assert all(np.allclose(seen[k], level) for k in ("ready", "prior")) and seen["field"] is None
    assert "view" not in seen   # a curved page takes no locate views: its strokes' holds read the print
    texts = [text for _, _, text in setup.node.events]
    assert "known" not in seen and seen["contacts"] == []   # no set-up holds on a curved page
    assert not any("the paper as run silicone" in text for text in texts)
    assert any("its holds start on the overhead's page, not -9.1 mm, 5.2 deg off it as the last's" in t for t in texts)
    monkeypatch.setattr(ex, "_curved", lambda: False)                         # a flat page: the paper's height

    def flat_touches(points_xy, ledger=None, known=False):
        seen.update(known=known, prior=ex.camera @ ex.prior_correction)
        raise _LocatedError
    monkeypatch.setattr(ex, "page_touches", flat_touches)
    with pytest.raises(_LocatedError):
        ex.setup_page(program, True, setup.ledger)
    assert seen["known"] and np.allclose(seen["prior"], overhead @ geometry.translation([0.0, 0.0, -0.008]))


def test_a_page_set_up_afresh_starts_on_no_page_an_earlier_set_up_placed(setup, monkeypatch):
    """2026-11-29: a curved set-up's three holds stood near one line (1.2 mm across 21 mm) and their plane placed the
    page 69.5 deg tilted, its yaw reading 53.7 deg; the hovers then read the print far from it and the arm set up
    afresh on a sheet that had not moved. The new set-up's first placement, with no hold yet, took the last page the
    holds placed (`placed`, moved by the overhead's markers as still) and its first two holds stood 53.7 deg turned
    from the overhead's fresh page about the drawing. A set-up afresh (after a move, or any curved page) starts on the
    overhead's fresh page: nothing an earlier set-up placed is used near the skin, so `_placed_moved` revives none."""
    ex, program, _ = _curved_executor(setup, monkeypatch)
    ex.stack["page"].update(source="stencil")
    ex._sensing = SimpleNamespace(wrist="real", ready=lambda arm: False)
    overhead = geometry.translation([0.05, 0.0, 0.0])            # where the overhead reads the print's markers
    setup.node.camera = overhead
    still, ex._printed = _tile_seen()
    setup.node.marks = [(time.monotonic() + 10.0, still)] * 3   # the sheet as still as when it was last placed
    stale = overhead @ geometry.rpy_matrix([0.0, 0.0, 0.0], [0.0, 0.0, np.radians(53.7)])
    ex.placed = {"page": stale, "marks": still}                  # the last set-up's page, its markers then
    ex.correction = ex.prior_correction = np.eye(4)
    seen = {}

    def fit_surface(program, base):   # the page the set-up's first hold is made on
        seen["page"] = base
        raise _LocatedError

    monkeypatch.setattr(ex, "wrist_locate", lambda prior, cfg, **kw: (prior, {}))
    monkeypatch.setattr(ex, "go_ready", lambda ledger=None: None)
    monkeypatch.setattr(ex, "_fit_surface", fit_surface)
    with pytest.raises(_LocatedError):
        ex.setup_page(program, True, setup.ledger)
    held = np.linalg.inv(ex.camera) @ seen["page"]
    assert np.degrees(abs(np.arctan2(held[1, 0], held[0, 0]))) < 0.1
    assert not any("the page is the last one they placed" in t for _, _, t in setup.node.events)


@pytest.mark.parametrize("ids", [(7, 8), (), (7, 8, 22)])
def test_a_curved_page_the_overhead_reads_by_under_three_markers_starts_level_about_them(setup, monkeypatch, ids):
    """Round a bottle (2026-11-22) the overhead read two of the print's markers, ~12 px each: its page stood 35 deg from
    the base's z, the first hold read the skin 72 deg off it and its first hover 5.1 mm off, and the run set the page up
    afresh, 20 deg the other way. Under geometry.TILT_MARKERS markers (none read is under) a curved page starts level,
    its turn kept, about the markers' corners, which stay where they were on it; the sheet watch keeps the overhead's
    own pose. With three or more the overhead's tilt stands, as on a forearm."""
    ex, program, _ = _curved_executor(setup, monkeypatch)
    ex.stack["page"]["source"] = "stencil"
    overhead = geometry.rpy_matrix([0.004, -0.003, 0.012], [0.45, -0.30, 0.40])   # ~32 deg off level, turned 0.4 rad
    setup.node.camera = overhead
    setup.node.marks = [(time.monotonic() + 10.0, _tile_seen(ids=ids)[0] if ids else {})]
    seen = {}

    def placed(program, ledger, contacts):
        seen.update(prior=ex.camera @ ex.prior_correction, overhead=ex.overhead)
        raise _LocatedError
    monkeypatch.setattr(ex, "go_ready", lambda ledger=None: seen.update(ready=ex.used()))
    monkeypatch.setattr(ex, "_place_by_holds", placed)
    ex.correction = ex.prior_correction = np.eye(4)
    with pytest.raises(_LocatedError):
        ex.setup_page(program, True, setup.ledger)
    texts = [text for _, _, text in setup.node.events]
    assert np.allclose(seen["overhead"], overhead)                         # the watch's reference: the overhead's own
    if len(ids) >= geometry.TILT_MARKERS:
        assert np.allclose(seen["prior"], overhead) and not any("starts level" in t for t in texts)
        return
    page = seen["prior"]
    assert np.allclose(seen["ready"], page) and np.allclose(page[:3, 2], [0.0, 0.0, 1.0])
    x = overhead[:3, 0] - overhead[2, 0] * np.array([0.0, 0.0, 1.0])
    assert np.allclose(page[:3, 0], x / np.linalg.norm(x))                # its turn about the base's z kept
    if ids:   # the markers' corners (the print at the base's origin) keep their place on the page
        printed = _tile_seen(ids=ids)[1]
        pivot = np.r_[np.concatenate([printed[i] for i in ids]).mean(axis=0), 0.0, 1.0]
        assert np.allclose(page @ np.linalg.inv(overhead) @ pivot, pivot, atol=1e-9)
        assert not np.allclose(page[:3, 3], overhead[:3, 3], atol=1e-3)    # not the page's origin
    else:
        assert np.allclose(page[:3, 3], overhead[:3, 3])
    words = f"the overhead read {len(ids)} of the print's markers, under 3: its page's tilt, "
    assert any(t.startswith(words) and "deg from the base's z, not believed; the page starts level" in t for t in texts)


@pytest.mark.parametrize("move", [{"dx": 0.055}, {"lift": 0.055}, {"turn_deg": 11.0}, {"lift": 0.012}, {"lift": -0.006}])
def test_a_big_move_mid_draw_sets_the_page_up_again_where_the_overhead_places_it_and_the_draw_goes_on(setup, monkeypatch,
                                                                                                    move):
    """Owner, 2026-10-19: "big move should set up again". A sheet the markers read past page.replan_* (slid or lifted
    55 mm, turned 11 deg), or risen or sunk past RISE_M (a limb lifted 12 mm: the hover, 10 mm over the old page, stood
    in it), is set up again first in the stroke's loop, before the watch or a hover moves the arm over
    it: the pen lifts along the page's normal, the arm clears the overhead's view, the pose the overhead then measures
    places the page as at a first setup (never kept on the last holds' height, never the pose it read with the arm over
    the sheet), and the stroke goes down on it."""
    ex, node = setup.ex, setup.node
    ex.stack, ex.workspace = dict(STACK, page=dict(STACK["page"], source="stencil")), dict
    still, ex._printed = _tile_seen()
    node.marks = [(time.monotonic() + 10.0, still)] * 3
    order, real_setup, real_clear = [], ex.setup_page, ex.clear_view
    moved = geometry.rpy_matrix([0.04, 0.0, 0.01], [0.0, 0.0, 0.2])

    def setup_page(program, touch, ledger):
        order.append("set up")
        real_setup(program, touch, ledger)
        if len(order) == 1:   # the sheet moves once the run has its page; the arm over it tilts the overhead's plane
            node.camera = moved @ geometry.rpy_matrix([0, 0, 0.004], [np.radians(11.5), 0, 0])
            node.marks = [(time.monotonic() + 20.0, _tile_seen(**move)[0])] * 5

    def clear_view(ledger=None):
        order.append("clear view")
        real_clear(ledger)
        node.camera = moved   # the arm off the sheet

    ex.setup_page = setup_page
    monkeypatch.setattr(ex, "clear_view", clear_view)
    for name in ("_watch_sheet", "_hover_stop"):
        monkeypatch.setattr(ex, name, lambda *a, _name=name, **k: order.append(_name))
    assert draw_strokes(ex, {"ops": [LINE]}, setup.ledger) == "complete"
    assert order == ["set up", "set up", "clear view", "_watch_sheet", "_hover_stop"]
    assert setup.lifts == [MOTION["touch"]["lift_m"]] and node.since[0] is None and node.since[1] is not None
    assert np.allclose(ex.used(), moved)                     # the overhead's pose measured after the clear placed it
    assert [row["event"] for row in setup.ledger.rows()] == ["page", "sent", "done"]
    texts = [text for _, _, text in node.events]
    assert any(text.startswith("track: the print's markers read the sheet") and "setting the page up again" in text
               for text in texts)
    assert any("the overhead places the page, as at a first setup" in text for text in texts)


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


def test_delayed_overhead_exposures_cannot_vouch_for_a_finished_stroke():
    pytest.importorskip("rclpy")
    from tatbot_interfaces.msg import Page
    from tatbot_session.node import SessionNode

    ros_clock = SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_000_101_000_000_000))
    node = SimpleNamespace(clock=Ticking(101.), get_clock=lambda: ros_clock, pages={}, page_history={}, page_measured_at={}, page_stamp_ns={},
                           stack={"page": {"pattern_id": "p"}})
    msg = Page(pattern_id="p", source=Page.SOURCE_MEASURED,
               support_json=json.dumps({"markers": {"ids": [7]}, "anchor_points_m": [[0, 0, 1]] * 4}))
    for ns in [100_000_000, 200_000_000, 300_000_000]:
        msg.pose.header.stamp.sec, msg.pose.header.stamp.nanosec = 1_000_100, ns
        SessionNode._on_page(node, msg)
    marks = SessionNode.measured_marks(node, since=100.2)
    assert [t for t, _ in marks] == pytest.approx([100.3])
    assert node.page_measured_at["p"] == pytest.approx(100.3)


@pytest.mark.parametrize("rewind_executor", [False, True])
def test_fresh_page_wait_refuses_the_pre_move_pose_after_exposure_clock_rollback(rewind_executor):
    pytest.importorskip("rclpy")
    from tatbot_interfaces.msg import Page
    from tatbot_session.node import SessionNode

    clock = Ticking(30)
    ros = SimpleNamespace(nanoseconds=1000 * 10**9)
    node = SimpleNamespace(clock=clock, get_clock=lambda: SimpleNamespace(now=lambda: ros),
                           pages={}, page_history={}, page_measured_at={}, page_stamp_ns={}, retired_page_stamp_ns=0,
                           stack={"page": {"pattern_id": "p", "source": "stencil"}},
                           _base_from_page=lambda msg, arm: msg.pose.pose.pose.position.x)
    node.camera_page = MethodType(SessionNode.camera_page, node)

    def expose(wall, x):
        msg = Page(pattern_id="p", source=Page.SOURCE_MEASURED)
        msg.pose.header.stamp.sec = wall
        msg.pose.pose.pose.position.x = x
        SessionNode._on_page(node, msg)

    expose(1000, 0.)
    clock.t = 20. if rewind_executor else 31.
    ros.nanoseconds = 990 * 10**9
    expose(990, .025)
    wait = MethodType(SessionNode.wait_camera_page, node)
    assert wait("xarm", .1, max_lost_s=.05, since=clock.t - .5) is None
    assert len(node.page_history["p"]) == 1

    def recovered(_):
        clock.t, ros.nanoseconds = 32., 1001 * 10**9
        expose(1001, .025)

    clock.then = recovered
    pose, info = wait("xarm", 1., max_lost_s=.05, since=clock.t)
    assert pose == .025 and info["source"] == "measured"


@pytest.fixture
def exposure_stream():
    pytest.importorskip("rclpy")
    from tatbot_interfaces.msg import Page
    from tatbot_session.node import SessionNode

    clock = Ticking(30.)
    ros = SimpleNamespace(nanoseconds=1000 * 10**9)
    node = SessionNode.__new__(SessionNode)
    node.clock = clock
    node.get_clock = lambda: SimpleNamespace(now=lambda: ros)
    node.pages, node.page_history, node.page_in_view = {}, {}, {}
    node.page_measured_at, node.page_stamp_ns, node.retired_page_stamp_ns = {}, {}, 0
    node.stack = {"page": {"pattern_id": "p", "source": "stencil"}}
    node.base_from_world = lambda *args: np.eye(4)

    def send(stamp_ns, x, *, held=False, marks=None):
        msg = Page(pattern_id="p", source=Page.SOURCE_LOST if held else Page.SOURCE_MEASURED)
        msg.pose.header.stamp.sec, msg.pose.header.stamp.nanosec = divmod(stamp_ns, 10**9)
        msg.pose.pose.pose.position.x = x
        msg.pose.pose.pose.orientation.w = 1.
        if marks:
            msg.support_json = json.dumps({"markers": {"ids": list(marks)},
                                           "anchor_points_m": [geometry.corners_3d(m).tolist() for m in marks.values()]})
        node._on_page(msg)

    return node, clock, ros, send


@pytest.mark.parametrize("prior,change,receipt,exposure", [
    ((29., 999.), 1000., 1000.2, 999.95),     # ROS steps during delivery
    ((35., 1005.), 1000., 1000.4, 999.95),    # a cached reading is ahead of the rewound session
    ((29., 1000.), 1000.8, 1001.2, 1000.9),   # exposed at 29.9, then ROS steps back before the change
])
def test_pre_move_markers_cannot_vouch_for_unread_skin_after_a_clock_step(setup, exposure_stream, monkeypatch,
                                                                          prior, change, receipt, exposure):
    ex = _retracking(setup, monkeypatch)
    node, ex.clock, ros, send = exposure_stream
    node.base_from_world, node.event = setup.node.base_from_world, setup.node.event
    ex.node = node
    ex.clock.t, ros.nanoseconds = prior[0], round(prior[1] * 1e9)
    send(ros.nanoseconds, 0., marks=ex.marks)
    ex.clock.t, ros.nanoseconds = 30., round(change * 1e9)
    ex._drop_skin()
    ex.clock.t, ros.nanoseconds = 30.4, round(receipt * 1e9)
    send(round(exposure * 1e9), 0., marks=ex.marks)
    assert node.measured_marks(30.05)
    assert not ex._unread_in_place(LINE, 30.05)
    ex.clock.t, ros.nanoseconds = 36., 1006 * 10**9
    send(ros.nanoseconds, 0., marks=ex.marks)
    assert ex._unread_in_place(LINE, 35.5)


def test_fresh_pose_wait_uses_the_same_page_change_as_the_marker_watch(exposure_stream, setup):
    node, clock, ros, send = exposure_stream
    ex = setup.ex
    ex.node, ex.clock = node, clock
    clock.t, ros.nanoseconds = 29., 1000 * 10**9
    send(ros.nanoseconds, 0.)
    clock.t, ros.nanoseconds = 30., 1000_800_000_000
    ex._drop_skin()

    def deliver(receipt_ns, exposure_ns, x):
        def callback(_):
            clock.then = None
            ros.nanoseconds = receipt_ns
            send(exposure_ns, x)
        clock.then = callback

    deliver(1000_950_000_000, 1000_900_000_000, .025)  # exposed before the move on the old ROS clock
    assert node.wait_camera_page("xarm", .2, since=clock.now()) is None
    deliver(1001_400_000_000, 1001_400_000_000, .030)
    pose, info = node.wait_camera_page("xarm", .2, since=clock.now())
    assert pose[0, 3] == .030 and info["source"] == "measured"


def test_rewinding_the_clock_cannot_replay_a_slide_on_the_next_approach(setup, exposure_stream, monkeypatch):
    ex = _retracking(setup, monkeypatch)
    node, ex.clock, ros, send = exposure_stream
    node.base_from_world = setup.node.base_from_world
    ex.node, ex._watched = node, True
    approach = ex._approach_slide(LINE)
    moved = _tile_seen(dx=.030)[0]
    ex.clock.t, ros.nanoseconds = 31., 1001 * 10**9
    send(ros.nanoseconds, 0., marks=moved)
    assert "off the approaching stroke" in approach()
    ex.clock.t, ros.nanoseconds = 20., 990 * 10**9
    retry = ex._approach_slide(LINE)
    assert not retry()
    ex.clock.t, ros.nanoseconds = 32., 1002 * 10**9
    send(ros.nanoseconds, 0., marks=moved)
    assert "off the approaching stroke" in retry()


def test_measured_pose_is_dated_at_exposure_and_pre_move_exposure_is_refused_post_move(exposure_stream):
    node, clock, ros, send = exposure_stream
    # A measured pose delivered 350 ms after capture is dated at exposure, not receipt.
    send(ros.nanoseconds - 350_000_000, 0.)
    assert node.page_measured_at["p"] == pytest.approx(29.65)
    assert node.page_history["p"][-1][0] == pytest.approx(29.65)

    # Clearance ends at t=31.0 (ros=1001s); a delayed pre-move exposure from 1000.6s arriving during the
    # post-move wait must never be accepted as post-move.
    clock.t, ros.nanoseconds = 31.0, 1001 * 10**9
    cleared_at = clock.now()

    def deliver_pre_move(_):
        clock.then = None
        ros.nanoseconds = 1001 * 10**9 + 200_000_000
        send(1000 * 10**9 + 600_000_000, .015)

    clock.then = deliver_pre_move
    assert node.wait_camera_page("xarm", .3, max_lost_s=5., since=cleared_at) is None

    # A genuine post-move exposure captured after clearance is accepted.
    def deliver_post_move(_):
        clock.then = None
        ros.nanoseconds = 1001 * 10**9 + 600_000_000
        send(1001 * 10**9 + 300_000_000, .030)

    clock.then = deliver_post_move
    pose, info = node.wait_camera_page("xarm", .3, max_lost_s=5., since=cleared_at)
    assert pose[0, 3] == pytest.approx(.030) and info["source"] == "measured"


def test_reordered_exposure_preserves_the_newer_pose_and_its_matching_hold(exposure_stream):
    node, clock, ros, send = exposure_stream
    first = ros.nanoseconds
    send(first, 0.)
    clock.t += 1.
    ros.nanoseconds += 10**9
    send(ros.nanoseconds, .030)
    send(first, 0.)
    pose, info = node.camera_page("xarm")
    assert pose[0, 3] == .030 and info["source"] == "measured"
    send(ros.nanoseconds, .030, held=True)
    pose, info = node.camera_page("xarm")
    assert pose[0, 3] == .030 and info["source"] == "lost"
    assert len(node.page_history["p"]) == 2


def test_future_exposure_leaves_the_last_pose_and_allows_the_next_current_one(exposure_stream):
    node, clock, ros, send = exposure_stream
    first = ros.nanoseconds
    send(first, 0.)
    clock.t += .1
    ros.nanoseconds += 100_000_000
    # Even a stream longer than the marker history must leave room for a current exposure.
    for offset in range(node.page_history["p"].maxlen + 1):
        send(ros.nanoseconds + 10**9 + offset, .030)
    assert node.camera_page("xarm")[0][0, 3] == 0.
    assert node.page_stamp_ns["p"] == first and node.page_measured_at["p"] == 30.
    send(ros.nanoseconds, .010)
    assert node.camera_page("xarm")[0][0, 3] == .010
    assert len(node.page_history["p"]) == 2


def test_pose_watch_requires_a_comparable_displacement(setup):
    setup.ex.camera = setup.ex.overhead = np.eye(4)
    setup.node.camera[0, 3] = np.nan
    assert setup.ex._moved_by_pose()


def test_a_duplicate_exposure_under_cross_clock_jitter_enters_history_only_once():
    pytest.importorskip("rclpy")
    from tatbot_interfaces.msg import Page
    from tatbot_session.node import SessionNode

    ros_now = iter([1_000_101_000_020_000, 1_000_101_010_002_000])
    mono_now = iter([101., 101.010])
    node = SimpleNamespace(clock=SimpleNamespace(now=lambda: next(mono_now)),
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=next(ros_now))),
                           pages={}, page_history={}, page_measured_at={}, page_stamp_ns={})
    msg = Page(pattern_id="p", source=Page.SOURCE_MEASURED)
    msg.pose.header.stamp.sec, msg.pose.header.stamp.nanosec = 1_000_100, 500_000_000
    SessionNode._on_page(node, msg)
    SessionNode._on_page(node, msg)
    assert len(node.page_history["p"]) == 1


def test_a_new_callback_cannot_make_a_pose_already_read_by_the_wait_fresh():
    pytest.importorskip("rclpy")
    from tatbot_session.node import SessionNode

    node = SimpleNamespace(clock=Ticking(12.), stack={"page": {"pattern_id": "p"}},
                           page_measured_at={"p": 9.}, page_stamp_ns={"p": 9 * 10**9}, retired_page_stamp_ns=0,
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=10 * 10**9)))
    seen = iter(["older", "newer"])

    def camera_page(arm):
        pose = next(seen)
        node.page_stamp_ns["p"] = 11 * 10**9
        node.page_measured_at["p"] = 11.   # a callback arrives while the pose is transformed
        return pose, {"source": "measured"}

    node.camera_page = camera_page
    assert SessionNode.wait_camera_page(node, "xarm", 1., since=10.)[0] == "newer"


def test_the_nodes_page_wait_since_a_time_takes_only_a_pose_measured_after_it():
    """A page the overhead places mid-draw is one it measured after the arm cleared its view: the newest measured pose
    from before cannot satisfy the wait, even at its deadline."""
    pytest.importorskip("rclpy")
    from tatbot_session.node import SessionNode

    now = {"t": 10.0, "arrives": None}

    def sleep(seconds):
        now["t"] += seconds
        if now["arrives"] is not None and now["t"] >= now["arrives"]:
            node.page_measured_at["p"] = now["t"]
            node.page_stamp_ns["p"] = round(now["t"] * 1e9)

    node = SimpleNamespace(stack={"page": {"pattern_id": "p"}}, page_measured_at={"p": 9.0}, page_stamp_ns={"p": 9 * 10**9},
                           retired_page_stamp_ns=0,
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=round(now["t"] * 1e9))),
                           clock=SimpleNamespace(now=lambda: now["t"], sleep=sleep),
                           camera_page=lambda arm: (np.eye(4), {"source": "measured"}))
    wait = MethodType(SessionNode.wait_camera_page, node)
    assert wait("xarm", 1.0, 5.0) is not None and now["t"] == 10.0          # no `since`: the newest, at once
    assert wait("xarm", 1.0, 5.0, since=9.5) is None and now["t"] > 11.0  # none after it: at the deadline
    now["arrives"] = now["t"] + 0.3
    assert wait("xarm", 5.0, 5.0, since=now["t"]) is not None
    assert node.page_measured_at["p"] == now["t"] < now["arrives"] + 0.15     # the one measured after it


def test_a_sheet_moved_while_the_machine_pause_waits_is_measured_again_before_its_stroke(riding, monkeypatch):
    """The machine's pause before a riding stroke waits for the operator, as often as not with the e-stop pressed and
    hands on the limb. Continue goes back to the top of the stroke's loop: the sheet is measured again (the move check,
    the watch, the hover) before the machine is asked again, so a sheet moved 55 mm in the pause is set up again and the
    stroke goes down on it, never on the page measured before the pause."""
    ex, node = riding.ex, riding.node
    ex.stack, ex.workspace = dict(STACK, page=dict(STACK["page"], source="stencil")), dict
    still, ex._printed = _tile_seen()
    node.marks = [(time.monotonic() + 10.0, still)] * 3
    order, real_setup = [], ex.setup_page

    def setup_page(program, touch, ledger):
        order.append("set up")
        real_setup(program, touch, ledger)

    class Paused(Switch):   # its first start is refused while the operator puts the limb down 55 mm away
        def request(self, on):
            first = on and not self.log
            self.starts = not first
            if first:
                node.camera = geometry.rpy_matrix([0.04, 0.0, 0.01], [0.0, 0.0, 0.2])
                node.marks = [(time.monotonic() + 20.0, _tile_seen(dx=0.055)[0])] * 5
            return super().request(on)

    ex.setup_page, ex.machine = setup_page, Paused()
    for name in ("_watch_sheet", "_hover_stop"):
        monkeypatch.setattr(ex, name, lambda *a, _name=name, **k: order.append(_name))
    operator = Operator(ex, rules.CONTINUE)
    assert draw_strokes(ex, {"ops": [LINE], "tool": PROGRAM_TOOL}, riding.ledger) == "complete"
    assert operator.replies() == [(True, "")]
    assert order == ["set up", "_watch_sheet", "_hover_stop"] * 2 and np.allclose(ex.used(), node.camera)
    assert [row["event"] for row in riding.ledger.rows()] == ["decision", "page", "sent", "done"]
    assert ex.machine.log == [True, False, True, False]


def test_a_lost_sheet_decides_nothing_and_a_set_up_that_cannot_measure_the_sheet_refuses(setup, monkeypatch):
    """Page motion's one stop is a sheet no camera measures. With no overhead reading sharing two markers with setup
    (the arm over the print hides them) the move decides nothing, as a lost page; a set-up whose overhead has no fresh
    pose within page.wait_s refuses, as a first setup does, the pen lifted along the page's normal first."""
    ex, node = setup.ex, setup.node
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil", wait_s=1.0))
    ex.camera = ex.overhead = np.eye(4)
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    still, ex._printed = _tile_seen()
    ex.marks, ex.overhead_at = still, 0.0
    node.marks = [(1.0, _tile_seen(ids=(8, 15))[0])] * 5    # one marker in common
    ex.refresh_page({"ops": [LINE]}, setup.ledger)
    assert not node.waits and setup.lifts == []
    node.marks = [(2.0, _tile_seen(dx=0.055)[0])] * 5
    node.page_info = {"source": "lost", "measured_age_s": 300.0}
    with pytest.raises(RuntimeError, match="lost for 300 s"):
        ex.refresh_page({"ops": [LINE]}, setup.ledger)
    assert setup.lifts == [MOTION["touch"]["lift_m"]] and not setup.ledger.rows()


def _blind(setup, monkeypatch, reads=True):
    """A stencil page the gauge holds placed (`in_use`), its overhead now reading no print (the page lost 300 s), the
    gauge in use with page.locate.holds; each hold (page_touches) reads the skin where the page in use has it and, with
    `reads`, the tip on the print 2 mm along the page's x from where the prior it stood on puts it. Returns (the page
    in use, the record, what the holds saw: their prior)."""
    ex, node = setup.ex, setup.node
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil", wait_s=240.0, locate={"holds": True}))
    monkeypatch.setattr(ex, "_gauge_ready", lambda: True)
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None: node.events.append(("clear", "", "")))
    in_use = geometry.rpy_matrix([0.004, -0.002, 0.003], [0.01, -0.02, 0.2])
    record = {"camera_at_setup": in_use.tolist(), "correction": np.eye(4).tolist(), "overhead": np.eye(4).tolist(),
              "pattern_id": "stencil-x", "holds": {"used": True},
              "ready": {"q": [0.1] * 7, "heading": np.eye(4).tolist()}}
    ex.camera, ex.correction, ex.page_record = in_use, np.eye(4), dict(record)
    ex.marks, ex._printed = _tile_seen()
    node.page_info, node.marks = {"source": "lost", "pattern_id": "stencil-x", "measured_age_s": 300.0}, []
    seen = {}

    def touches(points_xy, ledger=None, known=False, program=None):
        seen["prior"] = prior = ex.camera @ ex.prior_correction
        points = [(in_use @ [*xy, 0.0, 1.0])[:3] for xy in points_xy]
        for i, (xy, point) in enumerate(zip(points_xy, points, strict=True)):
            at = (np.linalg.inv(prior) @ [*point, 1.0])[:2]
            ex.page_record["touches"].append({"xy": list(xy), "contact": point.tolist(), "method": "wrist gauge"})
            tip = {"tip_m": [at[0] + 0.002, at[1], 0.0], "markers": 4} if reads else None
            ex.page_record.setdefault("gauge", []).append({"touch": i, "xy": list(xy), "point": point.tolist(),
                                                           "print": tip})
        return points

    monkeypatch.setattr(ex, "page_touches", touches)
    monkeypatch.setattr(ex, "_touch_layout", lambda program: np.array(
        [[-0.01, -0.01], [0.01, -0.01], [0.01, 0.01], [-0.01, 0.01], [0.0, 0.0]]))
    return in_use, record, seen


@pytest.mark.parametrize("reads", [True, False])
def test_a_set_up_the_overhead_cannot_place_starts_from_the_last_page_and_the_holds_place_it(setup, monkeypatch, reads):
    """2026-10-20, a forearm tattoo: a mid-draw set-up waited for the overhead, which no longer read the inked print,
    and was cancelled; the wrist read 4-7 of its markers at every hold. With the gauge's holds to place it, a set-up
    whose overhead measures no page after 10 s from rest starts from the page in use raised 8 mm along its normal (its
    first hold and views as high over a limb risen since as on the overhead's page): the holds move it onto the print,
    its watch's reference waits for the overhead, and nothing is carried for the next run. Its ready pose is a new
    page's, never the last page's (the dips' heading first; the forearm's ran at -112 deg, 2026-10-20 review). Holds
    that read nothing place no page: not drawn."""
    ex, node = setup.ex, setup.node
    in_use, record, seen = _blind(setup, monkeypatch, reads)
    searched, dips, asked = geometry.rpy_matrix([0.3, 0.0, 0.1], [np.pi, 0.0, -0.8]), np.diag([1.0, -1.0, -1.0]), []
    monkeypatch.setattr(ex_mod.ready, "pen_heading", lambda *a, prefer=None, **k: asked.append(prefer) or searched)
    ex._again = True
    if not reads:
        with pytest.raises(RuntimeError, match=r"the overhead reads no print and the gauge holds did not place the "
                           r"page on it \(0 of 5 holds read it, 0 by two markers or more; three must agree\): not drawn; "
                           r"give the cameras a print they can read"):
            ex.setup_page({"ops": [LINE]}, True, setup.ledger)
        return
    ex.setup_page({"ops": [LINE]}, True, setup.ledger)
    assert node.waits == [10.0, 10.0] and node.since[0] is not None              # from rest, 20 s, never 240
    assert np.allclose(seen["prior"], in_use @ geometry.translation([0.0, 0.0, ex.BLIND_LIFT_M]))
    assert np.allclose(np.linalg.inv(in_use) @ ex.used(), geometry.translation([-0.002, 0.0, 0.0]), atol=1e-9)
    assert ex.page_record["source"] == "wrist" and "ready" not in ex.page_record
    monkeypatch.setattr(ex, "_dip_heading", lambda: dips)
    assert np.allclose(ex.pen_heading(), searched) and asked == [dips]           # searched, the dips' heading first
    assert ex.marks == {} and ex.page_record["overhead_marks"] == {} and ex.carried is None
    assert np.allclose(ex.overhead, np.eye(4))                                  # the watch's last reference
    texts = [text for _, _, text in node.events]
    assert any("the overhead reads no print, so the wrist and the gauge holds place the page" in t for t in texts)


def test_a_resume_the_overhead_cannot_place_starts_from_its_retained_page_without_page_wait_s(setup, monkeypatch):
    """A blind resume waited page.wait_s twice (restore_page, then the set-up), about 8 min, then refused. With the
    gauge's holds it waits 10 s from where the arm stopped and 10 s from rest in each, and the holds place the page
    from the retained one, raised 15 mm (its limb may have been put back since); without them the set-up refuses as
    before. The next goal starts from no retained page until its own draw finds one."""
    ex, node = setup.ex, setup.node
    in_use, record, seen = _blind(setup, monkeypatch)
    ex.camera, ex.page_record, ex._resumed = None, {}, record
    assert not ex.restore_page(record)
    ex.setup_page({"ops": [LINE]}, True, setup.ledger)
    assert node.waits == [10.0, 10.0, 10.0, 10.0]
    assert np.allclose(seen["prior"], in_use @ geometry.translation([0.0, 0.0, ex.BLIND_RESUME_LIFT_M]))
    assert np.allclose(np.linalg.inv(in_use) @ ex.used(), geometry.translation([-0.002, 0.0, 0.0]), atol=1e-9)
    assert ex.begin_goal() and ex._resumed is None                              # a later goal's own, never this one's
    ex.end_goal()
    monkeypatch.setattr(ex, "_gauge_ready", lambda: False)
    node.waits = []
    with pytest.raises(RuntimeError, match="lost for 300 s"):
        ex.setup_page({"ops": [LINE]}, True, setup.ledger)
    assert node.waits == [10.0, 230.0]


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


@pytest.mark.parametrize("prescribed", [False, True])
def test_the_holds_offset_a_set_up_carries_turns_with_the_pens_heading(setup, monkeypatch, prescribed):
    """The holds' offset carried from the last page (_level_prior, on a page the overhead places) is the gauge tip's
    ~7 mm across the pen axis: five runs' pages read it 85-103 deg from their ready heading
    at headings -15 to -106 deg (2026-10-20). Carried onto holds a new page makes at the dips' heading (-45 against the
    tattoo's -105) unturned, it stood them ~8.7 mm off; turned about the page's normal with the heading, they stand
    where the last page's stood."""
    ex, program, _ = _curved_executor(setup, monkeypatch)
    ex.stack["page"].update(source="stencil", wait_s=240.0, locate={"wrist": True, "holds": True}, height={})
    ex._sensing = SimpleNamespace(wrist="real", ready=lambda arm: True)
    monkeypatch.setattr(ex, "_gauge_ready", lambda: True)
    monkeypatch.setattr(ex, "clear_view", lambda ledger=None: None)
    overhead = geometry.rpy_matrix([0.32, 0.05, 0.07], [0.1, 0.0, 0.4])
    wrist = {"tx_m": 0.003, "ty_m": -0.001, "theta_rad": 0.01, "sigma": [0.001, 0.001, 0.005], "poses": 2}
    own = overhead @ np.linalg.inv(geometry.rpy_matrix([0.003, -0.001, 0.0], [0.0, 0.0, 0.01]))
    off = geometry.rpy_matrix([0.0064, -0.002, 0.0], [0.0, 0.0, np.radians(0.84)])
    record = {"camera_at_setup": own.tolist(), "correction": off.tolist(), "holds": {"used": True},
              "locate": {"overhead": overhead.tolist(), "wrist": wrist}, "ready": {"q": [0.0] * 7,
                                                                                    "heading": _heading(own, np.radians(-105.0)).tolist()}}
    if prescribed:
        program = {**program, "page": {"heading_deg": 135}}
        # Both signs clear the page. The wrist has more headroom at -45 degrees.
        monkeypatch.setattr(ex_mod.ready, "_heading_margins", lambda kin, page, *args: (
            lambda h: (0.2, 1.0 if ex_mod.ready.heading_yaw(page, h) < 0 else 0.5)))
    seen, turn = {}, np.radians(60.0)
    ex.page_record, ex.prior_correction = dict(record), off.copy()   # the last page's correction carried in its plane
    setup.node.page_info, setup.node.camera = {"source": "stencil", "pattern_id": "stencil-x"}, own
    ex.camera = None

    def wrist_locate(prior, cfg, ledger=None, program=None, surface=None, alone=False):
        return prior, {"views": [], "wrist": wrist, "fused": wrist}

    def go_ready(ledger=None):   # the new page's heading, 60 deg on from the last's
        heading = ex.pen_heading() if prescribed else _heading(ex.camera, np.radians(-45.0))
        ex._record_ready(heading, np.zeros(7))
        if prescribed:
            assert ex._stroke_heading()["heading_rad"] == pytest.approx(np.radians(-45.0))

    def placed(program, ledger, contacts):   # the page the strokes' holds are made on
        seen["prior"] = ex.camera @ ex.prior_correction
        raise _LocatedError

    monkeypatch.setattr(ex, "wrist_locate", wrist_locate)
    monkeypatch.setattr(ex, "go_ready", go_ready)
    monkeypatch.setattr(ex, "_place_by_holds", placed)
    with pytest.raises(_LocatedError):
        ex.setup_page(program, True, setup.ledger)
    held = np.linalg.inv(ex.camera) @ seen["prior"]
    c, s_ = np.cos(turn), np.sin(turn)
    assert np.allclose(held[:2, 3], np.array([[c, -s_], [s_, c]]) @ off[:2, 3], atol=1e-9)
    assert np.allclose(held[:3, :3], np.eye(3), atol=1e-9)
    assert any("turned +60 deg with the pen's heading" in t for _, _, t in setup.node.events)


def test_a_page_the_wrist_placed_takes_its_markers_once_the_overhead_reads_them_again(setup, monkeypatch):
    """A page placed with the overhead blind keeps no marker reference (its readings from before are another sheet's
    place): no move is judged until three readings come within follow_s, then the reference is the sheet as they read
    it, the page in use standing for it, in a page row for a resume."""
    ex, node = setup.ex, setup.node
    _blind(setup, monkeypatch)
    ex._again, ex.workspace = True, dict
    ex.setup_page({"ops": [LINE]}, True, setup.ledger)
    pages = []
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="": pages.append(why))
    ex.clock = Ticking(ex.marked_at + 40.0)
    _read(node, int(ex.marked_at) + 30, int(ex.marked_at) + 32, dx=0.009)    # two: no reference yet
    ex.refresh_page({"ops": [LINE]}, setup.ledger)
    assert ex.marks == {} and pages == [] and not setup.ledger.rows()
    _read(node, int(ex.marked_at) + 32, int(ex.marked_at) + 33, dx=0.009)
    ex.refresh_page({"ops": [LINE]}, setup.ledger)
    assert np.allclose(ex.marks[22], _tile_seen(dx=0.009)[0][22]) and pages == []
    assert [row["event"] for row in setup.ledger.rows()] == ["page"] and ex.page_record["overhead_marks"]
    assert ex_mod._median_move(ex._mark_moves()) is None                                     # judged from here on
    _read(node, int(ex.clock.t) + 1, int(ex.clock.t) + 4, dx=0.009)
    assert ex_mod._median_move(ex._mark_moves())[0] < 1e-6


def test_the_overheads_readings_off_the_page_neither_enter_its_reference_nor_move_it(setup, monkeypatch):
    """2026-10-20, a silicone run: the overhead read a second copy of the print 0.5-0.64 m off the sheet seven times;
    one read markers the sheet's readings had not, which went into the watch's reference as the copy's (every later
    reading then put the sheet 154 mm off), and three of the newest five read a 128 mm rise. A reading with a marker
    past the print's reach of the page in use's centre (its farthest printed corner and MARKS_REACH_M, 0.2 m) is no
    reading of the sheet: the reference is the sheet's and nothing fires; read as before, both would. A 55 mm and a
    150 mm slide still read (review: past 50 mm, a limb's 59-69 mm slide went unread). Before a page is known every
    reading counts."""
    ex, node = setup.ex, setup.node
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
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


def test_the_marker_reference_is_the_sheet_the_holds_placed_the_page_on(setup, monkeypatch):
    """The overhead's markers are kept as the holds placed the page on the sheet, not as the setup began; a sheet
    that moves after, under a curved page's check holds (_fit_surface), reads as a move from them (2026-10-24: a mount
    slid 65 mm there was the reference taken at the set-up's end, and its first stroke went down 65 mm off)."""
    ex, node = setup.ex, setup.node
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
    still, ex._printed = _tile_seen()
    began = time.monotonic()
    node.marks = [(began - 30.0, _tile_seen(dx=0.004)[0])]             # before the setup began
    monkeypatch.setattr(ex, "_hold_page", lambda touched, prior, keep_prior=False, turned=0.0: node.marks.extend(
        [(time.monotonic(), still)] * 3) or ex_mod._HoldPlacement(touched, None, None))  # read through the holds that place the page
    monkeypatch.setattr(ex, "_fit_surface", lambda program, ledger=None: node.marks.extend(
        [(time.monotonic() + 1.0 + k, _tile_seen(dx=0.03)[0]) for k in range(3)]))   # slid under the check holds
    ex.setup_page({"ops": [LINE]}, False, setup.ledger)
    assert np.allclose(ex.marks[22], still[22]) and ex.page_record["overhead_marks"]["22"] == still[22].tolist()
    assert began < ex.marked_at < time.monotonic()
    assert [round(m[0], 3) for _, m in ex._timed_moves(ex.marked_at)] == [0.03] * 3   # the watch reads the slide


def test_a_reference_up_to_the_holds_reads_a_move_after_them_that_one_at_the_end_hides(setup):
    ex, node = setup.ex, setup.node
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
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
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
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
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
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
    ex.stack = dict(STACK, page=dict(STACK["page"], source="stencil"))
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
    """An executor tracking a stencil by its markers, kept at setup still, with page.track.retrack_m."""
    import copy

    ex = setup.ex
    ex.tracker = StubTracker([0.0, 0.0])
    _hovering(ex)
    ex.stack["page"].update(source="stencil")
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


@pytest.mark.parametrize("move", ["overhead", "confirmed", "locate", "raise"])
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
    elif move == "locate":
        ex.stack["page"]["locate"] = {"wrist": True}
        ex._sensing = SimpleNamespace(wrist="real")
        ex.tracker.cam = object()
        monkeypatch.setattr(ex, "go_ready", lambda ledger: None)
        monkeypatch.setattr(ex, "wrist_locate", lambda *a, **k: (old, {"wrist": {"tx_m": 0.004,
                                                                                "ty_m": 0., "theta_rad": 0.}}))
        assert ex._locate_carried(program, ledger, op["id"])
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


def test_a_locate_view_that_sees_the_sheet_moved_stops_the_set_up(setup, monkeypatch):
    """The locate's views are watched too: the overhead reading the sheet moved at one stops the set-up after it."""
    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "size_m": [0.045, 0.063], "pattern_id": "p"}}
    cfg = {"poses": 3, "wrist_floor_m": 0.002, "wrist_floor_rad": 0.01, "overhead_sigma_m": 0.004,
           "overhead_sigma_rad": 0.026}
    _locate_fakes(ex, monkeypatch, lambda az: 180.0)
    views = []
    monkeypatch.setattr(ex, "_view_read", lambda cam, *a, **k: views.append(cam) or (
        np.zeros((4, 4, 3), np.uint8), None, "no marker read"))
    monkeypatch.setattr(ex, "_overhead_moved", lambda **kw: "the overhead read the sheet 41.0 mm, +0.0 deg from where it "
                                                      "lay as it began")
    ex._watching = True
    with pytest.raises(ex_mod.SheetMoved, match="41.0 mm"):
        ex.wrist_locate(np.eye(4), cfg)
    assert len(views) == 1                                    # no view after the one that read it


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


def test_a_carry_no_hover_confirms_is_located_by_the_wrists_views_once_before_a_set_up(setup, monkeypatch):
    """A tilted mini stencil carried 39 mm (2026-11-18) stood 10-25 mm off the overhead's pose: the hover read one
    marker of it, and the page was set up afresh, 1:27. Unconfirmed, the carried page is first located by the set-up's
    wrist views over it (by the tracker's camera, on the carried field's chart), the page moving in its plane by the
    wrist's own reading, a hover's reading still to confirm it; unconfirmed again, or with no view reading the print,
    it is set up afresh."""
    ex, node = _retracking(setup, monkeypatch), setup.node
    ex.stack["page"]["locate"] = {"wrist": True}
    ex._sensing = SimpleNamespace(wrist="real", ready=lambda arm: True)
    ex.tracker.cam = "the tracker's camera"
    ex._retracked, ex._carry_located, ex.page_record["retracked"] = LINE["id"], False, [{"why": "away"}]
    from tatbot_session import inspect as ins

    lent, set_up, wrist = [], [], [{"tx_m": -0.010, "ty_m": 0.0098, "theta_rad": 0.02}]
    monkeypatch.setattr(ex, "wrist_locate", lambda prior, cfg, ledger=None, program=None, surface=None, alone=False: (
        lent.append((ex.setup_camera(), cfg)) or (prior, {"wrist": wrist[0]})))
    monkeypatch.setattr(ex, "go_ready", lambda ledger=None: None)
    monkeypatch.setattr(ex, "_reacquire", lambda program, ledger, why, op_id="", **k: set_up.append(why))
    old = ex.used()
    assert ex._retrack_unread({"ops": [LINE]}, LINE, "held", setup.ledger) and not set_up
    assert lent == [("the tracker's camera", {"wrist": True})] and ex._cam is None   # lent, and back to the tracker
    assert np.allclose(np.linalg.inv(old) @ ex.used(), np.linalg.inv(ins.correction_matrix(-0.010, 0.0098, 0.02)))
    assert ex._retracked == LINE["id"] and ex.tracker.retracks[-1] == (
        ex.RETRACK_SHEET_M, ex.RETRACK_SHEET_RAD)
    assert "the wrist's views over it read the print +10.0 -9.8 mm -1.1 deg from it" in node.events[-1][2]
    assert setup.ledger.rows()[-1]["page"]["retracked"][-1]["located"] == [-0.010, 0.0098, 0.02]
    assert ex._retrack_unread({"ops": [LINE]}, LINE, None, setup.ledger) and len(lent) == 1   # once a carry
    assert set_up == ["no wrist reading of the print confirmed the re-tracked page"]
    ex._carry_located, wrist[0] = False, None                                                 # no view read it
    assert ex._retrack_unread({"ops": [LINE]}, LINE, None, setup.ledger) and len(set_up) == 2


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


def test_stillness_excludes_pre_stop_exposures_delivered_after_a_clock_step(setup, monkeypatch, exposure_stream):
    ex = _retracking(setup, monkeypatch)
    node, ex.clock, ros, send = exposure_stream
    node.base_from_world, node.event = setup.node.base_from_world, setup.node.event
    ex.node = node
    before = ros.nanoseconds
    monkeypatch.setattr(ex, "_wrist_sheet", lambda program: None)

    def deliver(t):
        # ROS stepped back during delivery. Frames taken before the stop can
        # acquire session timestamps after it even though their raw stamps precede it.
        ros.nanoseconds = before + round((t - 35.) * 1e9)
        send(ros.nanoseconds, 0., marks=ex.marks)

    ex.clock.then = deliver
    ex._wait_still({"ops": [LINE]}, setup.ledger)
    assert [t for t, _ in node.measured_marks(30.)] == list(range(31, 41))
    assert ex.clock.now() == 40. and ex._still_from == 36.


def test_first_returning_page_can_be_moving_after_the_wrist_read_it_still(setup, monkeypatch, exposure_stream):
    """Characterize the gap between accepting a still wrist series and placing the next setup page."""
    ex = _retracking(setup, monkeypatch)
    node, ex.clock, ros, send = exposure_stream
    node.event = setup.node.event
    ex.node = node
    program = {"ops": [LINE]}
    monkeypatch.setattr(ex, "_wrist_sheet", lambda program: ("wrist_1", np.zeros(2), 0.))
    ex._wait_still(program, setup.ledger)
    assert any("wrist_1 read the sheet still" in text for _, _, text in setup.node.events)
    settled = ex.clock.now()

    def overhead_returns(t):
        # The sheet starts sliding at 20 mm/s when the wrist series ends. The D555
        # gets its first view a second later, while the slide is still in progress.
        ros.nanoseconds = round((1000. + t - settled) * 1e9)
        if t >= settled + 1.:
            send(ros.nanoseconds, 0.020 * (t - settled))

    ex.clock.then = overhead_returns
    pose, info = ex._wait_page(setup.ledger, clear=True)
    assert info["source"] == "measured" and pose[0, 3] >= 0.020
    assert len(node.page_history["p"]) == 1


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


def test_a_sheet_put_back_past_the_bridges_reach_is_rehomed_while_away(setup, monkeypatch):
    """Run 0d44 (2026-11-18): put back ~50 mm from where the page stood, past the bridge's same_m, the sheet stayed
    lost in the overhead's plain view and the wait would never have ended. While away, the one sheet in the overhead's
    clear view within page.copies rehome_m is the page (_rehome), and once the bridge reads it there still the wait
    ends."""
    ex, node = _retracking(setup, monkeypatch), setup.node
    monkeypatch.setattr(ex, "_wrist_sheet", lambda program: None)
    ex.stack["page"]["track"]["away"] = {"retreat_s": 4.0}
    ex.stack["page"]["copies"] = {"same_m": 0.05, "rehome_m": 0.15}
    monkeypatch.setattr(node, "camera_page", lambda arm: (node.camera, {"source": "lost"}))
    node.marks = [(float(t), _tile_seen()[0]) for t in range(80, 85)]

    def put_back(t):   # in view from 120 s, 90 mm on: the bridge reads it as the page once it was asked to
        node.lone = node.camera[:3, 3] + np.array([0.09, 0.0, 0.0]) if t >= 120.0 else None
        if node.chosen and len(node.marks) < 10:
            node.marks.extend((t - k, _tile_seen(dx=0.09)[0]) for k in range(4, -1, -1))
    ex.clock = Ticking(100.0, put_back)
    assert ex._settled_moves({"ops": [LINE]}, since=ex.clock.now()) is not None
    texts = [text for _, _, text in node.events]
    assert any("90 mm from where the page stood (page.copies rehome_m 150 mm): that sheet is the page" in t for t in texts)
    assert len(node.chosen) == 1 and any(t == "the overhead read the sheet still: the wait ends" for t in texts)


def test_a_wrist_camera_that_reads_the_returned_print_names_its_sheet_to_the_bridge(setup, monkeypatch):
    """The owner (2026-11-18): waiting for the limb, look with all three cameras. When the overhead reads no lone
    sheet (a hand over it, or a spare in view), the wrist cameras read the print from where the arm waits, and the
    first that places it names the sheet there to the bridge; a reading farther than rehome_m is said and left."""
    from tatbot_session import inspect as ins

    ex, node = _retracking(setup, monkeypatch), setup.node
    ex.stack["page"]["track"]["away"] = {"retreat_s": 4.0}
    ex.stack["page"]["copies"] = {"same_m": 0.05, "rehome_m": 0.15}
    ex.stack["page"].setdefault("locate", {})["cameras"] = []
    monkeypatch.setattr(node, "camera_page", lambda arm: (node.camera, {"source": "lost"}))
    monkeypatch.setattr(ex, "tracks", lambda: True)
    monkeypatch.setattr(ins, "print_artwork", lambda pattern_id: object())
    monkeypatch.setattr(ins, "camera_frame", lambda arm, stream="color": "cam")
    monkeypatch.setattr(ex.kin, "frame", lambda q, frame: np.eye(4), raising=False)
    grabs = []
    ex.tracker.cam = SimpleNamespace(grab_both=lambda n, fresh=False: grabs.append(n) or ([np.zeros((4, 4, 3))] * n, []))
    reads = iter([None, {"tx_m": 0.30, "ty_m": 0.0, "theta_rad": 0.0}, {"tx_m": 0.06, "ty_m": -0.08, "theta_rad": 0.1}])
    monkeypatch.setattr(ex, "_view_read", lambda *a, **k: (None, next(reads, None), ""))
    node.marks = [(float(t), _tile_seen()[0]) for t in range(80, 85)]
    ex.clock, used = Ticking(100.0), ex.used()
    # each look of the away wait while no camera reads the sheet back (_while_away): none, then 300 mm off, then 100
    assert [ex._call_back({"ops": [LINE]}) for _ in range(3)] == [False, False, True]
    texts = [text for _, _, text in node.events]
    assert any("reads the print 300 mm from where the page stood, past page.copies rehome_m 150 mm" in t for t in texts)
    assert any("reads the print 100 mm from where the page stood, from where the arm waits: the overhead's sheet "
               "there is the page" in t for t in texts)
    assert len(node.chosen) == 1 and np.allclose(
        node.chosen[0][1], (used @ np.linalg.inv(ins.correction_matrix(0.06, -0.08, 0.1)))[:2, 3])
    assert grabs and all(n == ex.AWAY_FRAMES for n in grabs)
    taken = len(grabs)   # a cancelled draw's wait reads no camera: a fresh grab waits up to 5 s a frame
    monkeypatch.setattr(ex, "stopping", lambda: True)
    assert ex._wrist_sheet({"ops": [LINE]}) is None and len(grabs) == taken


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
    ex.stack["page"]["source"] = "stencil"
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
    ex.stack["page"]["pattern_id"] = "stencil-a"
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

    run("old-same", "stencil-a", ex.SEED_MAX_AGE_S + 60)
    run("new-other", "stencil-b", 10)
    run("mid-same", "stencil-a", 600)
    ex.run_dir = tmp_path / "ros-draw" / "this"
    ex.run_dir.mkdir()
    assert ex._seed_page()["id"] == "mid-same"
    run("newer-other-cartridge", "stencil-a", 300, placed_with={"tool": "lutin-7rl"})
    assert ex._seed_page()["id"] == "newer-other-cartridge"
    ex.stack["page"]["pattern_id"] = "stencil-c"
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


def test_print_tile_prefers_wrist_port_and_write_frames_stamps_sim_clock(riding, tmp_path):
    """A wrist port's tile (e.g. a simulator's print) serves `_print_tile` without looking up an installed reference
    on disk, and `_write_frames(..., utc=...)` sets the `.npz` mtime so `Tracker._seed(since)` sees holds stamped on
    a simulator clock."""
    ex = riding.ex
    sentinel = SimpleNamespace(corners={1: np.zeros((4, 2))})
    ex.wrist_port = SimpleNamespace(tile=sentinel)
    assert ex._print_tile("no-such-pattern-id") is sentinel

    color = np.zeros((16, 16, 3), np.uint8)
    depth = np.zeros((16, 16), np.uint16)
    utc = 1_800_000_123.5
    ex._write_frames(tmp_path, "gauge-c0", [color], [depth], np.zeros(7), {"serial": "sim"}, False, utc)
    npz = tmp_path / "gauge-c0.npz"
    assert npz.is_file()
    assert abs(npz.stat().st_mtime - utc) < 1e-2


def test_wrist_sheet_inverts_the_view_fit_to_place_a_moved_and_turned_print(setup, monkeypatch):
    """_wrist_sheet places a returned print using the inverse of _view_read's correction (p_print = R q + t),
    matching wrist_locate and _locate_carried rather than applying (tx_m, ty_m) directly."""
    import sys

    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    from tatbot_session import inspect as ins

    sys.path.insert(0, str(ins.repo_root(None) / "scripts/vision"))
    import stencil_tile
    from fiducials import stencil

    ink, record = stencil_tile.build("forearm", 0)
    tile = stencil.tile(record)
    (ox, oy), (tw, th) = record["tile_origin_in_stencil_mm"], record["tile_mm"]

    ex = setup.ex
    ex.camera = geometry.rpy_matrix([0.35, -0.05, 0.02], [0.0, 0.0, 0.25])
    ex.correction = np.eye(4)
    ex.stack["page"]["size_m"] = [0.111, 0.1575]
    ex.stack["page"].setdefault("locate", {})["cameras"] = []
    ex.stack["page"].setdefault("track", {})["away"] = {"retreat_s": 4.0, "carry_m": 0.15}
    used = ex.used()

    shift_m, turn_rad = (0.045, -0.030), np.radians(22.0)
    base_from_print = used @ geometry.rpy_matrix([shift_m[0], shift_m[1], 0.0], [0.0, 0.0, turn_rad])
    base_from_cam = ins.look_at(used, (0.0, 0.0), tilt_rad=0.0, azimuth_rad=0.0, distance_m=0.28)
    cam_from_print = np.linalg.inv(base_from_cam) @ base_from_print

    k = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    ppm = float(stencil_tile.PPM)
    px_to_print = np.array([
        [1e-3 / ppm, 0.0, (0.5 / ppm - tw / 2.0 - ox) * 1e-3],
        [0.0, -1e-3 / ppm, (th / 2.0 + oy - 0.5 / ppm) * 1e-3],
        [0.0, 0.0, 1.0],
    ])
    homography = k @ cam_from_print[:3, [0, 1, 3]] @ px_to_print
    gray = cv2.warpPerspective((90 + ink.astype(np.float32) * (210 - 90) / 255).astype(np.uint8),
                               homography, (640, 480), borderValue=255)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    monkeypatch.setattr(ex, "tracks", lambda: True)
    monkeypatch.setattr(ex, "_curved", lambda: False)
    monkeypatch.setattr(ex, "_print_tile", lambda pattern_id: tile)
    monkeypatch.setattr(ins, "camera_frame", lambda arm, stream="color": "cam")
    monkeypatch.setattr(ex.kin, "frame", lambda q, frame: base_from_cam, raising=False)
    ex.tracker = SimpleNamespace(cam=SimpleNamespace(
        k=k, dist=np.zeros(5), grab_both=lambda n, fresh=False: ([bgr.copy() for _ in range(n)], [])))

    found = ex._wrist_sheet({"ops": [LINE]})
    assert found is not None
    _, xy, dist = found
    assert np.allclose(xy, base_from_print[:2, 3], atol=0.002)
    assert dist == pytest.approx(float(np.hypot(*shift_m)), abs=0.002)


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


@pytest.mark.parametrize("plane_mm, rise_mm, stop", [(0, 0, False), (-4, 0, True), (4, 5, True), (-4, -6, True)])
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
    ex, _, _, _ = _stroke_holding(setup, monkeypatch)
    ex.tracker = StubTracker([0., 0.])
    ex.tracker.skin, ex.tracker.wide = frame.patch, []
    monkeypatch.setattr(ex, "surface", lambda: job["surface"])
    stops = []
    monkeypatch.setattr(ex, "_reacquire", lambda *args: stops.append(args[2]))
    ex._carry_unread = True
    assert ex._skin_watch({"ops": [LINE]}, LINE, 0, setup.ledger)
    assert len(stops) == 1 and "whole ring" in stops[0]
    assert not ex._carry_unread and ex.used()[2, 3] == pytest.approx(0.)
    assert ex._skins[0][2] == pytest.approx(.001)


@pytest.mark.parametrize("angle, expected", [(np.pi, 0.), (0.8 * np.pi, None)])
def test_moving_ring_uses_only_fitted_skin(angle, expected):
    from tatbot_session import track

    job, frame, _ = _synthetic_edge_frame(.004, 0., angle)
    _, moving = track._moving_skin(job, lambda: frame)
    assert moving == (None if expected is None else pytest.approx(expected))
    assert np.median(job["surface"].heights_over(frame.patch)) == pytest.approx(.004)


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
    monkeypatch.setattr(ex_mod.ready, "_heading_margins", lambda kin, page, *args: (
        lambda h: (0.2, positive if ex_mod.ready.heading_yaw(page, h) > 0 else negative)))
    assert ex_mod.ready.heading_yaw(ex.used(), ex.pen_heading()) == pytest.approx(-np.pi / 2)
    ex._located_heading = ex_mod.ready._heading(np.eye(4), np.pi / 2)
    assert np.degrees(ex_mod.ready.heading_yaw(ex.used(), ex.pen_heading())) == pytest.approx(expected)


@pytest.mark.parametrize("headroom_deg", [20, 35])
def test_ready_reports_only_low_selected_roll_headroom(setup, monkeypatch, headroom_deg):
    ex = setup.ex
    ex._heading_deg = 90
    ex.camera = np.eye(4)
    monkeypatch.setattr(ex_mod.ready, "_heading_margins", lambda kin, page, *args: (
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
    monkeypatch.setattr(ex_mod.ready, "_heading_margins", lambda *a: lambda h: (-np.inf, -np.inf))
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
    ex.stack = copy.deepcopy(STACK)
    ex.stack["hardware"] = "real"
    ex.stack["page"].update(source="stencil", surface={"follow_m": 0.0015, "follow_rad": 0.015,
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


def test_each_locate_view_is_moved_to_by_the_transit(setup, monkeypatch):
    """The locate's views are reached by pen-up transits, so a view on another IK branch goes by the tuck (the
    outbound sweep through the overhead light, 2026-12-05)."""
    ex = setup.ex
    ex.stack = {**ex.stack, "page": {**ex.stack["page"], "size_m": [0.045, 0.063], "pattern_id": "p"}}
    _locate_fakes(ex, monkeypatch, lambda az: 180.0)
    transits, moved, floors = [], [], []

    def by_transit(q_from, q_to, floor=None):
        transits.append(object())
        floors.append(floor)
        return transits[-1]

    monkeypatch.setattr(ex, "_transit", by_transit)
    monkeypatch.setattr(ex, "move", lambda make, phase, what, ledger=None: moved.append((what, make())))
    ex.wrist_locate(np.eye(4), {"poses": 2, "wrist_floor_m": 0.002, "wrist_floor_rad": 0.01})
    views = [(what, traj) for what, traj in moved if what.startswith("locate view")]
    assert len(views) == 2 and all(any(traj is t for t in transits) for _, traj in views)
    assert floors and floors == pytest.approx([0.0075] * len(floors))   # a tuck keeps half the views' clearance (15 mm), as they do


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


def test_constellation_reacquire_fast_relock_and_fallback(setup, monkeypatch):
    """_reacquire attempts fast Kabsch + 1-view wrist-confirmed re-lock before falling back to _new_page,
    and bypasses fast re-lock when _afresh=True or lock fails (ignoring stale cfg['frame'] on rebuild)."""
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

    program = {"ops": [LINE], "page": {"kind": "constellation", "constellation": {
        "profile": "scalp_rigid", "frame": init_frame.tolist(), "reference": ref.to_dict(),
    }}}
    ex.setup_page(program, False, setup.ledger)

    # Shift the subject by 15 mm + 6 deg yaw
    r_shift = Rotation.from_euler("z", 6.0, degrees=True).as_matrix()
    t_shift = np.array([0.015, -0.005, 0.002])
    ov_shifted = {m: c @ r_shift.T + t_shift + ov_bias[m] for m, c in corners.items()}
    intr = CameraIntrinsics(np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]]))
    t_cam = np.eye(4, dtype=float)
    t_cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_cam[:3, 3] = [0.335, 0.015, 0.22]
    w_px = {m: project_points(c @ r_shift.T + t_shift, t_cam, intr) for m, c in corners.items()}

    new_page_calls = []
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    monkeypatch.setattr(ex, "_retract_for_setup", lambda prog, ledg: None)
    monkeypatch.setattr(ex, "_stop_tracking", lambda: None)
    monkeypatch.setattr(ex, "_ease_trims", lambda ledg, msg: None)
    monkeypatch.setattr(ex, "_new_page", lambda prog, touch, ledg: new_page_calls.append(bool(ex._again)))
    started_trk = StubTracker([0.0, 0.0])
    started_trk.constellation = None
    monkeypatch.setattr(ex_mod.track.Tracker, "start", classmethod(lambda cls, _ex, since=0.0, centre=None: (
        started_trk.set_constellation(ref, profile="scalp_rigid", t0=since) if hasattr(started_trk, "set_constellation") else None,
        started_trk,
    )[-1]))
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: ov_shifted)
    monkeypatch.setattr(ex, "_relock_wrist_confirm", lambda pred, ids, cfg, ledg: [WristObservation("wrist_1", t_cam, intr, w_px)])

    # 1) Fast re-lock succeeds without calling _new_page
    ex._reacquire(program, setup.ledger, "shifted")
    assert new_page_calls == []
    expected_pos = r_shift @ init_frame[:3, 3] + t_shift
    np.testing.assert_allclose(ex.camera[:3, 3], expected_pos, atol=1e-3)

    # 2) Fast re-lock fails when overhead returns empty -> falls back to _new_page with _again=True
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: {})
    ex._reacquire(program, setup.ledger, "lost")
    assert new_page_calls == [True]

    # 3) _afresh=True bypasses fast re-lock even when overhead would succeed
    new_page_calls.clear()
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: pytest.fail("must not relock when _afresh"))
    ex._afresh = True
    ex._reacquire(program, setup.ledger, "afresh move")
    assert new_page_calls == [True]


def test_constellation_fast_relock_active_head_prior_stationary_and_shifted(setup, monkeypatch):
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

    program = {"ops": [LINE], "page": {"kind": "constellation", "constellation": {
        "profile": "scalp_rigid", "frame": init_frame.tolist(), "reference": ref.to_dict(),
    }}}
    ex.setup_page(program, False, setup.ledger)
    assert ex._constellation_head_ref is not None
    setup_idx_before = ex._setup_index

    # Stationary head -> prior must be identity (zero bogus 90 deg / 0.47 m delta)
    priors = ex._relock_constellation_priors()
    assert len(priors) == 1 and priors[0].valid
    np.testing.assert_allclose(priors[0].rot, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(priors[0].trans, np.zeros(3), atol=1e-9)

    # Even with only 1 overhead tag and wrist inactive, fast re-lock has zero corruption
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    monkeypatch.setattr(ex, "_constellation_wrist_active", lambda: False)
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: {414: corners[414]})
    assert ex._try_fast_relock_constellation(program, setup.ledger) is True
    np.testing.assert_allclose(ex.camera[:3, 3], init_frame[:3, 3], atol=1e-6)
    assert ex._setup_index == setup_idx_before + 1
    assert ex.page_record["setup_index"] == ex._setup_index
    assert ex.page_record["pen"] == {"mode": "hover"}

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
    program = {"ops": [LINE], "page": {"kind": "constellation", "constellation": {
        "profile": profile, "frame": init_frame.tolist(), "reference": ref.to_dict(),
        "marker_sizes_m": {str(m): 0.012 for m in corners},
    }}}
    ex.setup_page(program, False, setup.ledger)
    return ex, program, corners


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

    ex._read_under(LINE, SimpleNamespace(t=[1.0], arc_m=[0.005]), 0, {"moved": 0.0})
    assert ex._stop_why is not None and "peel gate" in ex._stop_why and ex._afresh is True
    ex._leave_stopped(program, LINE, 0.005, False, setup.ledger)
    assert len(reacq) == 1 and reacq[0][0] is True and "peel gate" in reacq[0][1]


def test_legacy_stencil_wait_still_preserves_blind_sleep(setup):
    """Legacy stencil mode with marks=None keeps the STILL_WAIT_S blind sleep intact."""
    ex = setup.ex
    ex.stack["page"]["source"] = "stencil"
    ex.page_record = {}
    ex.marks = None
    slept = []
    ex.clock = SimpleNamespace(now=lambda: 10.0, sleep=lambda dt: slept.append(dt))
    ex._wait_still({"ops": [LINE]}, setup.ledger)
    assert slept == [ex.STILL_WAIT_S]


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

    ok = ex._over_start(program, LINE, 0, 0.0, setup.ledger, True)
    assert ok is False
    assert len(reacquires) == 1
    assert reacquires[0][0] is True and "peel gate" in reacquires[0][1]


def test_fast_relock_clears_excluded_markers_and_away_filters_single_tag_noise(setup, monkeypatch):
    """_try_fast_relock_constellation clears stale excluded_markers in page_record, and _left_at/_while_away
    ignore stray single-tag constellation detections."""
    from tatbot_session.constellation import OverheadObservation

    ex, program, corners = _setup_constellation_exec(setup)
    ex.page_record["excluded_markers"] = [414]
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    monkeypatch.setattr(ex, "_constellation_wrist_active", lambda: False)
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: corners)
    monkeypatch.setattr(ex, "go_ready", lambda *a, **k: None)
    assert ex._try_fast_relock_constellation(program, setup.ledger) is True
    assert "excluded_markers" not in ex.page_record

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


def test_fast_relock_isolates_peels_preserves_exclusions_and_guards_measured_pages(setup, monkeypatch):
    """Fast relock isolates 4.0 mm +Z and 5.1 mm lateral peels without clearing excluded_markers, rejects extreme
    or <2-clean peels, and constellation mode never invokes node.measured_pages via _follow_unread/sheet_slide."""
    from tatbot_session.constellation import CameraIntrinsics, WristObservation, project_points
    from tatbot_session.track import Tracker

    ex, program, corners = _setup_constellation_exec(setup)
    intr = CameraIntrinsics(np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]]))
    center = np.mean([c.mean(axis=0) for c in corners.values()], axis=0)
    t_bc = np.eye(4, dtype=float)
    t_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bc[:3, 3] = [center[0], center[1], center[2] + 0.17]

    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    monkeypatch.setattr(ex, "go_ready", lambda *a, **k: None)
    monkeypatch.setattr(ex, "_constellation_wrist_active", lambda: True)

    # 1) 4.0 mm +Z peel on 415 with excluded_markers=[415] -> fast relock isolates 415, preserves excluded_markers, <0.5 mm error
    peel_4mm = {m: c + (np.array([0.0, 0.0, 0.004]) if m == 415 else np.zeros(3)) for m, c in corners.items()}
    w_4mm = [WristObservation("wrist_1", t_bc, intr, {m: project_points(c4, t_bc, intr) for m, c4 in peel_4mm.items()})]
    ex.page_record["excluded_markers"] = [415]
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: peel_4mm)
    monkeypatch.setattr(ex, "_relock_wrist_confirm", lambda *a, **k: w_4mm)
    assert ex._try_fast_relock_constellation(program, setup.ledger) is True
    assert ex.page_record.get("excluded_markers") == [415]
    assert ex._constellation_tracker.active_marker_ids() == [414, 444, 445]
    assert np.linalg.norm(ex.slid[:3, 3]) * 1e3 < 0.5

    # 2) 5.1 mm lateral peel (8 < z <= peel_extreme_sigma_gate=24) -> isolates cleanly instead of rejecting at 8.0
    peel_lat = {m: c + (np.array([0.003, 0.004, 0.001]) if m == 415 else np.zeros(3)) for m, c in corners.items()}
    w_lat = [WristObservation("wrist_1", t_bc, intr, {m: project_points(c4, t_bc, intr) for m, c4 in peel_lat.items()})]
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: peel_lat)
    monkeypatch.setattr(ex, "_relock_wrist_confirm", lambda *a, **k: w_lat)
    assert ex._try_fast_relock_constellation(program, setup.ledger) is True
    assert ex.page_record.get("excluded_markers") == [415]
    assert not ex._constellation_warp.peel_flags

    # 3) Extreme peel (> peel_extreme_sigma_gate) or 2-marker peel -> fast relock rejects cleanly without corrupting page_record
    peel_ext = {m: c + (np.array([0.008, 0.006, 0.0]) if m == 415 else np.zeros(3)) for m, c in corners.items()}
    w_ext = [WristObservation("wrist_1", t_bc, intr, {m: project_points(c4, t_bc, intr) for m, c4 in peel_ext.items()})]
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: peel_ext)
    monkeypatch.setattr(ex, "_relock_wrist_confirm", lambda *a, **k: w_ext)
    assert ex._try_fast_relock_constellation(program, setup.ledger) is False
    assert ex.page_record.get("excluded_markers") == [415]

    # 4) _follow_unread, sheet_slide, and Tracker._overhead never call node.measured_pages in constellation mode
    ex.marks = None
    ex.node.measured_pages = lambda *a, **k: pytest.fail("must not call measured_pages in constellation mode")
    ex._follow_unread(program, LINE, setup.ledger)
    assert ex.sheet_slide() is None
    trk = Tracker.__new__(Tracker)
    trk.ex = ex
    assert trk._overhead(ex.used()) is None


def test_fast_relock_preserves_excluded_marker_at_borderline_3_5mm_peel(setup, monkeypatch):
    """Fast relock keeps previously excluded markers excluded when still peeled at +3.5 mm (< 4.0 sigma)."""
    from tatbot_session.constellation import CameraIntrinsics, WristObservation, project_points

    ex, program, corners = _setup_constellation_exec(setup)
    intr = CameraIntrinsics(np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]]))
    center = np.mean([c.mean(axis=0) for c in corners.values()], axis=0)
    t_bc = np.eye(4, dtype=float)
    t_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bc[:3, 3] = [center[0], center[1], center[2] + 0.17]

    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    monkeypatch.setattr(ex, "go_ready", lambda *a, **k: None)
    monkeypatch.setattr(ex, "_constellation_wrist_active", lambda: True)

    peel_35 = {m: c + (np.array([0.0, 0.0, 0.0035]) if m == 415 else np.zeros(3)) for m, c in corners.items()}
    w_35 = [WristObservation("wrist_1", t_bc, intr, {m: project_points(c4, t_bc, intr) for m, c4 in peel_35.items()})]
    ex.page_record["excluded_markers"] = [415]
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: peel_35)
    monkeypatch.setattr(ex, "_relock_wrist_confirm", lambda *a, **k: w_35)
    assert ex._try_fast_relock_constellation(program, setup.ledger) is True
    assert ex.page_record.get("excluded_markers") == [415]
    assert ex._constellation_tracker.active_marker_ids() == [414, 444, 445]

    # Once 415 returns flat (0.0 mm), fast relock clears excluded_markers cleanly
    w_clean = [WristObservation("wrist_1", t_bc, intr, {m: project_points(c4, t_bc, intr) for m, c4 in corners.items()})]
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: corners)
    monkeypatch.setattr(ex, "_relock_wrist_confirm", lambda *a, **k: w_clean)
    assert ex._try_fast_relock_constellation(program, setup.ledger) is True
    assert "excluded_markers" not in ex.page_record
    assert ex._constellation_tracker.active_marker_ids() == [414, 415, 444, 445]


def test_fast_relock_rigid_profile_borderline_peel_and_noisy_clean_readmission(setup, monkeypatch):
    """On 'rigid' profile, fast relock keeps +3.5 mm peel excluded and re-admits clean 0.0 mm markers under nominal noise."""
    from tatbot_session.constellation import CameraIntrinsics, WristObservation, project_points

    ex, program, corners = _setup_constellation_exec(setup, profile="rigid")
    intr = CameraIntrinsics(np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]]))
    center = np.mean([c.mean(axis=0) for c in corners.values()], axis=0)
    t_bc = np.eye(4, dtype=float)
    t_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bc[:3, 3] = [center[0], center[1], center[2] + 0.17]

    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    monkeypatch.setattr(ex, "go_ready", lambda *a, **k: None)
    monkeypatch.setattr(ex, "_constellation_wrist_active", lambda: True)

    peel_35 = {m: c + (np.array([0.0, 0.0, 0.0035]) if m == 415 else np.zeros(3)) for m, c in corners.items()}
    w_35 = [WristObservation("wrist_1", t_bc, intr, {m: project_points(c4, t_bc, intr) for m, c4 in peel_35.items()})]
    ex.page_record["excluded_markers"] = [415]
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: peel_35)
    monkeypatch.setattr(ex, "_relock_wrist_confirm", lambda *a, **k: w_35)
    assert ex._try_fast_relock_constellation(program, setup.ledger) is True
    assert ex.page_record.get("excluded_markers") == [415]
    assert ex._constellation_tracker.active_marker_ids() == [414, 444, 445]

    readmitted = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        ex.page_record["excluded_markers"] = [415]
        ov_noisy = {m: c + rng.normal(0.0, 0.0012, (4, 3)) for m, c in corners.items()}
        w_noisy = [WristObservation("wrist_1", t_bc, intr, {
            m: project_points(c4, t_bc, intr) + rng.normal(0.0, 0.8, (4, 2)) for m, c4 in corners.items()
        })]
        monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, ov=ov_noisy, **k: ov)
        monkeypatch.setattr(ex, "_relock_wrist_confirm", lambda *a, w=w_noisy, **k: w)
        assert ex._try_fast_relock_constellation(program, setup.ledger) is True
        if "excluded_markers" not in ex.page_record:
            assert ex._constellation_tracker.active_marker_ids() == [414, 415, 444, 445]
            readmitted += 1
    assert readmitted >= 18, f"expected >= 18/20 noisy clean rigid re-admissions, got {readmitted}/20"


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


def test_fast_relock_preserves_touched_correction_and_surface_field_alignment(setup, monkeypatch):
    """_try_fast_relock_constellation preserves Setup 0's touched correction, keeps surface_field aligned
    (no false skin_gap_m jump), resets _followed() origin to I, and transforms holds/patches rigidly."""
    from scipy.spatial.transform import Rotation
    from tatbot_motion.surface import HeightField, PageSurface
    from tatbot_session import curved, geometry
    from tatbot_session.constellation import CameraIntrinsics, WristObservation, project_points
    from tatbot_session.page_filter import PageFilter
    from tatbot_session.track import Tracker

    ex, program, corners = _setup_constellation_exec(setup, profile="forearm_medium")
    monkeypatch.setattr(ex, "workspace", lambda: {"tool": "x"})
    monkeypatch.setattr(ex, "go_ready", lambda *a, **k: None)
    monkeypatch.setattr(ex, "_constellation_wrist_active", lambda: True)

    # Simulate Setup 0 gauge holds: +2.2 mm height + 3.4 deg OOP tilt over initial overhead camera frame
    corr0 = geometry.translation([0.0003, -0.0002, 0.0022])
    corr0[:3, :3] = Rotation.from_euler("xy", [2.5, -2.3], degrees=True).as_matrix()
    ex.correction = corr0.copy()
    ex.prior_correction = corr0.copy()
    used0 = ex.used().copy()
    ex.surface_field = HeightField((-0.05, -0.05, 0.05, 0.05))
    ex._surface_chart = None
    ex._patches = {0: (used0[:3, :3] @ np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]]).T).T + used0[:3, 3]}
    ex._hold_fit = (used0.copy(), [{"xy": [0.0, 0.0], "point": used0[:3, 3].copy(),
                                    "patch": ex._patches[0].copy(), "tip": used0[:3, 3].copy()}])
    ex.page_record.update({
        "touched": (ex.camera @ ex.correction).tolist(),
        "correction": corr0.tolist(),
        "used": used0.tolist(),
        "touches": [{"xy": [0.0, 0.0], "contact": used0[:3, 3].tolist()}],
        "gauge": [{"touch": 0, "xy": [0.0, 0.0], "point": used0[:3, 3].tolist(),
                   "tcp": used0.tolist(), "normal": used0[:3, 2].tolist()}],
        "surface": {"field": ex.surface_field.as_dict(), "base_from_page": used0.tolist()},
    })

    intr = CameraIntrinsics(np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]]))
    center = np.mean([c.mean(axis=0) for c in corners.values()], axis=0)
    t_bc0 = np.eye(4, dtype=float)
    t_bc0[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bc0[:3, 3] = [center[0], center[1], center[2] + 0.17]

    # 1) Stationary fast relock (like a4be): skin_gap on Setup 0 skin points must stay ~0 mm (not ~2.2 mm!)
    w0 = [WristObservation("wrist_1", t_bc0, intr, {m: project_points(c4, t_bc0, intr) for m, c4 in corners.items()})]
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: corners)
    monkeypatch.setattr(ex, "_relock_wrist_confirm", lambda *a, **k: w0)
    assert ex._try_fast_relock_constellation(program, setup.ledger) is True
    np.testing.assert_allclose(ex.correction, corr0, atol=1e-6)
    np.testing.assert_allclose(ex.used(), used0, atol=2e-4)
    np.testing.assert_allclose(ex._followed(), np.eye(3), atol=1e-6)
    grid_uv = np.array([[u, v] for u in np.linspace(-0.02, 0.02, 8) for v in np.linspace(-0.02, 0.02, 8)])
    skin_pts0 = PageSurface(used0, ex.surface_field).lift(grid_uv)[0]
    assert abs(float(curved.skin_gap(ex.surface(), skin_pts0))) * 1e3 < 0.2

    # 2) Rigidly shifted forearm (+18 mm X, -12 mm Y, +5 mm Z, +10 deg yaw) -> relock tracks shift,
    # preserves corr0, resets _followed() to I, keeps surface_field aligned, and _follow_filter does not falsely fire.
    r_shift = Rotation.from_euler("z", 10.0, degrees=True).as_matrix()
    t_shift = np.array([0.018, -0.012, 0.005]) - (r_shift - np.eye(3)) @ center
    m_shift = np.eye(4, dtype=float)
    m_shift[:3, :3], m_shift[:3, 3] = r_shift, t_shift
    ov_moved = {m: c @ r_shift.T + t_shift for m, c in corners.items()}
    t_bc1 = m_shift @ t_bc0
    w1 = [WristObservation("wrist_1", t_bc1, intr, {m: project_points(c4, t_bc1, intr) for m, c4 in ov_moved.items()})]
    monkeypatch.setattr(ex, "_capture_constellation_overhead", lambda *a, **k: ov_moved)
    monkeypatch.setattr(ex, "_relock_wrist_confirm", lambda *a, **k: w1)
    assert ex._try_fast_relock_constellation(program, setup.ledger) is True

    used1_expected = m_shift @ used0
    np.testing.assert_allclose(ex.correction, corr0, atol=1e-5)
    np.testing.assert_allclose(ex.used(), used1_expected, atol=3e-4)
    np.testing.assert_allclose(ex._followed(), np.eye(3), atol=1e-6)
    np.testing.assert_allclose(np.asarray(ex.page_record["used"]), ex.used(), atol=1e-9)
    np.testing.assert_allclose(np.asarray(ex.page_record["surface"]["base_from_page"]), ex.used(), atol=1e-9)
    np.testing.assert_allclose(ex._patches[0][0], used1_expected[:3, 3], atol=3e-4)
    np.testing.assert_allclose(np.asarray(ex.page_record["touches"][0]["contact"]), used1_expected[:3, 3], atol=3e-4)

    skin_pts1 = PageSurface(used1_expected, ex.surface_field).lift(grid_uv)[0]
    assert abs(float(curved.skin_gap(ex.surface(), skin_pts1))) * 1e3 < 0.2

    trk = Tracker.__new__(Tracker)
    trk.field = PageFilter()
    ex.tracker = trk
    assert ex._follow_filter(program, setup.ledger, LINE["id"]) is False




