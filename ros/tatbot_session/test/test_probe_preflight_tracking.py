"""Unit tests for probe preflight, overhead stray guards, peripheral wrist tracking, and contact holds."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_description import repo_root
from tatbot_session import state, track
from tatbot_session.constellation import ConstellationReference, OverheadObservation
from tatbot_session.executor import ArmExecutor
from tatbot_session.executor_track import _TrackMixin
from tatbot_session.ledger import Ledger


class _FakeKin:
    revolute = list(range(7))
    lower = np.full(7, -3.0)
    upper = np.full(7, 3.0)
    arm_model = SimpleNamespace(
        rest=np.zeros(7),
        posture=None,
        wrist=[4, 5, 6],
        of_roles=lambda *r: [0, 1, 2],
    )

    def fk(self, q):
        pose = np.eye(4, dtype=float)
        pose[:3, 3] = [0.4, 0.0, 0.1]
        return pose

    def frame(self, q, frame_name):
        pose = np.eye(4, dtype=float)
        pose[:3, 3] = [0.4, 0.02, 0.18]
        return pose


def _probe_executor(tmp_path):
    src_cfg = repo_root() / "config"
    dst_cfg = tmp_path / "config"
    dst_cfg.mkdir(parents=True)
    for child in src_cfg.iterdir():
        if child.name != "workspace.yaml":
            (dst_cfg / child.name).symlink_to(child)
    (dst_cfg / "workspace.yaml").write_text("xarm:\n  tool_id: eagleview-dual-convex\n")
    (tmp_path / "urdf").symlink_to(repo_root() / "urdf")
    ex = state.bare(ArmExecutor)
    ex.repo = tmp_path
    ex.arm = "xarm"
    ex.run_dir = tmp_path / "run"
    ex.run_dir.mkdir(exist_ok=True)
    ex.cap_state_dir = tmp_path / "cap"
    ex.kin = _FakeKin()
    ex.tool_id = "eagleview-dual-convex"
    ex._draw_goal, ex.resource = True, {"id": "probe", "ink_id": "none", "tool": {"id": "eagleview-dual-convex"}, "pen_mode": "press"}
    ex.stack = {
        "page": {
            "source": "constellation",
            "size_m": [0.128, 0.172],
            "clear_m": [0.09, 0.13],
            "max_lost_s": 5.0,
            "locate": {"camera": "wrist_1", "cameras": ["wrist_2"]},
            "track": {"mode": "correct", "stroke_s": 0.5, "hover_stop": False},
            "constellation": {"profile": "forearm_medium", "max_overhead_range_m": 1.0},
        }
    }
    ex.motion = {
        "approach": {"standoff_m": 0.015, "final_m": 0.01},
        "pen": {"mode": "press", "ride": {"fraction": 0.0},
                "trim": {"limit_m": 0.004, "step_m": 0.0005, "lead_s": 0.1, "speed_m_s": 0.005}},
        "safety": {"max_depth_below_surface_m": 0.005},
    }
    ex.camera = np.eye(4, dtype=float)
    ex.camera[:3, 3] = [0.4, 0.0, 0.0]
    now = [100.0]

    def _sleep(dt):
        now[0] += dt

    ex.clock = SimpleNamespace(now=lambda: now[0], utc=lambda: now[0], sleep=_sleep)
    ex.event = lambda *a, **k: None
    ex._judged = lambda ways, base: [(False, float("inf"), way) for way in ways]   # this kin has no wrist to judge
    return ex


@pytest.mark.parametrize(("tolerance_deg", "turns", "tried"), [
    (0.0, True, [60.0, 240.0]),
    (20.0, True, [60.0, 240.0, 70.0, 250.0, 50.0, 230.0, 80.0, 260.0, 40.0, 220.0]),
    (20.0, False, [60.0, 70.0, 50.0, 80.0, 40.0]),   # a scan that leans one way is never turned round
])
def test_a_prescribed_heading_turns_within_its_tolerance_nearest_first(tmp_path, monkeypatch, tolerance_deg, turns, tried):
    ex = _probe_executor(tmp_path)
    ex._take_heading({"page": {"heading_deg": 60.0, "heading_tolerance_deg": tolerance_deg}})
    monkeypatch.setattr("tatbot_session.ready.default_seed", lambda kin: np.zeros(7))
    yaws = [float(np.radians(60.0))] + [y for y, _ in ex._probe_fan_candidates(np.radians(60.0), np.zeros(7), turns=turns)]
    seen = list(dict.fromkeys(round(float(np.degrees(y)) % 360.0, 1) for y in yaws))
    assert seen == tried


def test_a_heading_the_arm_already_turned_is_searched_from_the_one_asked_for(tmp_path, monkeypatch):
    ex = _probe_executor(tmp_path)
    ex._take_heading({"page": {"heading_deg": 60.0, "heading_tolerance_deg": 20.0}})
    monkeypatch.setattr("tatbot_session.ready.default_seed", lambda kin: np.zeros(7))
    got = [np.degrees(y) % 360.0 for y, _ in ex._probe_fan_candidates(np.radians(260.0), np.zeros(7), turns=False)]
    assert all(abs((g - 240.0 + 180.0) % 360.0 - 180.0) <= 20.0 + 1e-6 for g in got)


LOOK = {"op": "probe_fan", "id": "f0001", "resource_id": "probe", "points_m": [[0.0, 0.0]], "motion": "roll",
        "rock_deg": [-20.0, 20.0], "fan_deg": [-20.0, 20.0], "find_band_mm": [25, 45]}
AIMED = {"op": "probe_fan", "id": "f0002", "resource_id": "probe", "points_m": [[0.0, 0.0]], "motion": "roll",
         "rock_deg": [0.0, 0.0], "fan_deg": [16.0, 16.0], "aim_from": "f0001"}


def _replanned(tmp_path, monkeypatch, op, reaches, *, tolerance_deg=20.0):
    """(the op flown or None, its heading, the event texts) when only `reaches(heading_deg, op)` can be planned."""
    ex, said, flown = _probe_executor(tmp_path), [], []
    ex._take_heading({"page": {"heading_deg": 60.0, "heading_tolerance_deg": tolerance_deg}})
    ex.page_record = {"ready": {"q": np.zeros(7).tolist(), "heading": np.eye(4).tolist(), "yaw_rad": np.radians(60.0)}}
    ex.io = SimpleNamespace(seed=lambda: np.zeros(7))
    ex.event = lambda kind, text, *a: said.append(text)
    monkeypatch.setattr("tatbot_session.ready.default_seed", lambda kin: np.zeros(7))

    def plan(op, common, heading, *a):
        if not reaches(np.degrees(heading["heading_rad"]), op):
            raise RuntimeError("joint 7 limit")
        flown.append(op)
        return "plan"

    ex._plan_op_knots, ex._stance = plan, "taken"
    got = ex._replan_refused(op, {}, {}, False, {}, {}, None, RuntimeError, RuntimeError("joint 7 limit"))
    return (flown[-1] if got else None), np.degrees(ex.page_record["ready"]["yaw_rad"]), said


def test_a_part_out_of_reach_after_the_touch_turns_before_it_tilts_less(tmp_path, monkeypatch):
    op, yaw, said = _replanned(tmp_path, monkeypatch, AIMED, lambda deg, op: deg <= 45.0)
    assert op == AIMED and yaw == pytest.approx(40.0)          # the parts after it keep the turn
    assert "turned -20 deg" in said[-1] and "joint 7 limit" in said[-1]


def test_a_small_turn_comes_before_half_a_turn_round(tmp_path, monkeypatch):
    _, yaw, _ = _replanned(tmp_path, monkeypatch, AIMED, lambda deg, op: abs(deg - 60.0) > 1.0)
    assert abs(yaw - 60.0) == pytest.approx(10.0)              # half round swings the wrist's cameras past the body


@pytest.mark.parametrize(("yaw", "from_there"), [(1.0, True), (1.2, False), (1.2, True)])
def test_a_refused_part_stands_over_the_page_afresh_then_turns_then_both(tmp_path, monkeypatch, yaw, from_there):
    """`yaw` and a stance over the page as it now lies, or not, are the only way the part flies."""
    ex, said, stood, asked = _probe_executor(tmp_path), [], [], []
    ex.page_record = {"ready": {"yaw_rad": 1.0}}
    here, there = np.zeros(7), np.full(7, 0.5)
    ex.io = SimpleNamespace(seed=lambda: there if stood else here)
    ex.event = lambda kind, text, *a: said.append(text)
    ex.go_ready = lambda ledger: stood.append((ex.page_record["ready"]["q"], ex._approach_high))
    ex._preflight_clear_ok = ex._way_to_stand = lambda q: True
    ex._probe_fan_candidates = lambda yaw, seed, turns: [(yaw + 0.2, seed)]
    monkeypatch.setattr("tatbot_session.ready.default_seed", lambda kin: here)
    monkeypatch.setattr("tatbot_session.ready.solve_over", lambda *a: there)

    def plan(op, common, heading, *a):
        asked.append(round(heading["heading_rad"], 3))
        if heading["heading_rad"] != yaw or (from_there and not np.array_equal(common["q_seed"], there)):
            raise RuntimeError("joint 7 limit")
        return "plan"

    def dispatch(program, op, from_arc, rows):
        common = {"q_seed": ex.io.seed()}
        try:
            return ex._plan_op_knots(op, common, {"heading_rad": ex.page_record["ready"]["yaw_rad"]}), None
        except RuntimeError as refused:
            return ex._replan_refused(op, common, {}, False, {}, {}, None, RuntimeError, refused), None

    ex._plan_op_knots, ex.dispatch_plan = plan, dispatch
    assert ex._dispatched({}, LOOK, 0.0, SimpleNamespace(rows=lambda: ())) == ("plan", None)
    assert stood == ([(there.tolist(), True)] if from_there else []) and (1.2 in asked) == (yaw == 1.2)
    assert ex.page_record["ready"]["yaw_rad"] == yaw
    assert ("standing over the page afresh" if from_there else "turned +11 deg") in said[-1]
    assert ex._stance is None and not ex._approach_high
    # A pre-plan, made while the arm draws, moves nothing and turns nothing: it is refused, and the dispatch decides.
    assert ex._replan_refused(LOOK, {}, {}, False, {}, {}, None, RuntimeError, RuntimeError("x")) is None


@pytest.mark.parametrize(("dips_from", "stands"), [((), True), (("here",), True), (("here", "up"), False)])
def test_a_stance_is_one_the_arm_can_get_to(tmp_path, monkeypatch, dips_from, stands):
    """From where it is or from its upright posture; one with neither way there is passed over."""
    ex, start = _probe_executor(tmp_path), {"here": np.zeros(7), "up": np.ones(7)}
    ex.io = SimpleNamespace(seed=lambda: start["here"])
    monkeypatch.setattr("tatbot_session.ready.default_seed", lambda kin: start["up"])
    ex._transit = lambda a, b: a
    ex.lowest_over_page = lambda way: -0.09 if any(way is start[name] for name in dips_from) else 0.03
    monkeypatch.setattr(ex, "_judged", lambda ways, base: [(False, float("inf"), way) for way in ways], raising=False)
    ex._stances, ex._plan_op_knots = (lambda yaws, base: [(1.0, np.full(7, 0.5))]), lambda *a: "plan"
    assert (ex._fresh_stance(LOOK, {}, [1.0], [], None, RuntimeError, easily=False) is not None) == stands


def test_a_part_that_only_a_stance_close_to_the_person_reaches_is_flown_from_there(tmp_path, monkeypatch):
    """Whom it would pass close by is a preference among the ways that reach, never a reason to refuse the only one."""
    from tatbot_motion import PlanError

    ex, said, stood = _probe_executor(tmp_path), [], []
    here, there = np.zeros(7), np.full(7, 0.5)
    ex.page_record = {"ready": {"yaw_rad": 1.0}}
    ex.io, ex.knots = SimpleNamespace(seed=lambda: there if stood else here), lambda traj: traj
    ex.event = lambda kind, text, *a: said.append(text)
    ex.go_ready = lambda ledger: stood.append(ex.page_record["ready"]["q"])
    ex._preflight_clear_ok = ex._way_to_stand = lambda q: True
    ex._person, ex._probe_fan_candidates = (lambda: lambda rows: 0.005), lambda yaw, seed, turns: []
    monkeypatch.setattr("tatbot_session.ready.default_seed", lambda kin: here)
    monkeypatch.setattr("tatbot_session.ready.solve_over", lambda *a: there)

    def plan(op, common, heading, *a):
        if not np.array_equal(common["q_seed"], there):
            raise PlanError("joint 7 limit")
        return SimpleNamespace(q=np.zeros((21, 7)), duration_s=30.0)

    def dispatch(program, op, from_arc, rows):
        common = {"q_seed": ex.io.seed()}
        try:
            return ex._with_room(op, ex._plan_op_knots(op, common, {"heading_rad": 1.0})), None
        except PlanError as refused:
            return ex._replan_refused(op, common, {}, False, {}, {}, None, PlanError, refused), None

    ex._plan_op_knots, ex.dispatch_plan = plan, dispatch
    traj, _ = ex._dispatched({}, LOOK, 0.0, SimpleNamespace(rows=lambda: ()))
    assert traj.duration_s == 30.0 and stood == [there.tolist()]
    assert "standing over the page afresh" in said[0] and "no roomier way" in said[-1]


def test_a_found_angle_out_of_reach_everywhere_is_eased_toward_level(tmp_path, monkeypatch):
    op, yaw, said = _replanned(tmp_path, monkeypatch, AIMED, lambda deg, op: abs(op["fan_deg"][0]) <= 9.0)
    assert op["fan_deg"] == [8.0, 8.0] and yaw == pytest.approx(60.0)
    assert "tilted 50% as far as the angle found" in said[-1]


def test_a_look_round_out_of_reach_everywhere_sweeps_less(tmp_path, monkeypatch):
    op, _, said = _replanned(tmp_path, monkeypatch, LOOK, lambda deg, op: op["rock_deg"][1] <= 15.0)
    assert op["rock_deg"] == [-15.0, 15.0] and "looks round 75% as far" in said[-1]


@pytest.mark.parametrize(("quick", "yaw", "said_so"), [
    (lambda deg, op: deg <= 45.0, 40.0, "turned -20 deg: as asked"),
    (lambda deg, op: False, 70.0, "turned +10 deg, slowly, there is no quicker way: as asked"),   # the least slow one
])
def test_a_look_that_would_crawl_is_flown_so_only_when_there_is_no_other(tmp_path, monkeypatch, quick, yaw, said_so):
    """Past its singularity the wrist took a look at the heart 277 s, not 30, with the person under it (simulated,
    2026-12-27)."""
    from tatbot_motion.clik import PlanError, SlowPlanError

    ex, said = _probe_executor(tmp_path), []
    ex._take_heading({"page": {"heading_deg": 60.0, "heading_tolerance_deg": 20.0}})
    ex.page_record = {"ready": {"yaw_rad": np.radians(60.0)}}
    ex.io, ex.knots = SimpleNamespace(seed=lambda: np.zeros(7)), lambda traj: traj
    ex.event = lambda kind, text, *a: said.append(text)
    monkeypatch.setattr("tatbot_session.ready.default_seed", lambda kin: np.zeros(7))

    def crawls(deg):
        return SlowPlanError("it would take minutes", SimpleNamespace(duration_s=100.0 + abs(deg - 72.0)))

    def plan(op, common, heading, *a):
        if not quick(np.degrees(heading["heading_rad"]), op):
            raise crawls(np.degrees(heading["heading_rad"]))
        return "quick"

    ex._plan_op_knots, ex._stance = plan, "taken"
    got = ex._replan_refused(LOOK, {}, {}, False, {}, {}, None, PlanError, crawls(60.0))
    assert (got == "quick") == (yaw == 40.0) and np.degrees(ex.page_record["ready"]["yaw_rad"]) == pytest.approx(yaw)
    assert said_so in said[-1]


@pytest.mark.parametrize(("room_mm", "yaw", "said_so"), [
    (lambda turn: 40.0 if turn <= -20.0 else -23.0, 40.0, "turned -20 deg: as asked its plan was refused (it would pass -23 mm"),
    (lambda turn: -23.0 + 0.6 * turn if turn <= 20.0 else -40.0, 80.0, "turned +20 deg, close to the person, there is no roomier way"),
    (lambda turn: -23.0 + 0.4 * turn if turn <= 20.0 else -40.0, 60.0, "close to the person, there is no roomier way"),   # by 8 mm
])
def test_a_part_that_would_pass_close_to_the_person_goes_the_roomier_way(tmp_path, monkeypatch, room_mm, yaw, said_so):
    """The touch found a neck 16 deg over: the scan passed the preflight with 20 mm to spare, and the part flown stood
    a camera's housing on the skin (simulated, 2026-12-28). With no roomy way it is flown, never refused."""
    from tatbot_motion import PlanError

    ex, said = _probe_executor(tmp_path), []
    ex._take_heading({"page": {"heading_deg": 60.0, "heading_tolerance_deg": 20.0}})
    ex.page_record = {"ready": {"yaw_rad": np.radians(60.0)}}
    ex.io, ex.knots = SimpleNamespace(seed=lambda: np.zeros(7)), lambda traj: traj
    ex.event = lambda kind, text, *a: said.append(text)
    ex._person = lambda: lambda rows: room_mm(rows[0, 0]) * 1e-3
    ex._judged = lambda ways, base: [(False, room_mm(np.degrees(way[1]) - 60.0) * 1e-3, way) for way in ways]
    monkeypatch.setattr("tatbot_session.ready.default_seed", lambda kin: np.zeros(7))

    def turned(by_deg):
        return SimpleNamespace(q=np.full((21, 7), by_deg), duration_s=30.0)

    ex._plan_op_knots = lambda op, common, heading, *a: turned(round(float(np.degrees(heading["heading_rad"])) - 60.0, 6))
    ex._stance = "taken"
    level = {**LOOK, "fan_deg": [0.0, 0.0], "rock_deg": [0.0, 0.0]}      # nothing to look round less
    with pytest.raises(PlanError) as close:
        ex._with_room(level, turned(0.0))
    got = ex._replan_refused(level, {}, {}, False, {}, {}, None, PlanError, close.value)
    assert np.degrees(ex.page_record["ready"]["yaw_rad"]) == pytest.approx(yaw) and got.q[0, 0] == pytest.approx(yaw - 60.0)
    assert said_so in said[-1]


def test_a_part_that_says_its_own_tilt_is_refused_when_no_turn_reaches_it(tmp_path, monkeypatch):
    own = {k: v for k, v in AIMED.items() if k != "aim_from"}
    assert _replanned(tmp_path, monkeypatch, own, lambda deg, op: False)[0] is None


def test_preflight_probe_fans_recovers_opposite_heading_and_refuses_before_touching(tmp_path, monkeypatch):
    from tatbot_motion import contact as motion_contact

    ex = _probe_executor(tmp_path)
    ex._heading_deg = 60.0
    ex._approach_high = True
    yaw_60 = float(np.radians(60.0))
    ex.page_record = {"ready": {"q": np.zeros(7).tolist(), "heading": np.eye(4).tolist(), "yaw_rad": yaw_60}}
    q_now = [np.array([-2.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])]
    ex.io = SimpleNamespace(seed=lambda: q_now[0].copy(), measured=lambda: q_now[0].copy())
    moved = []

    def fake_go_ready(ledger=None):
        moved.append(ex.page_record["ready"]["yaw_rad"])
        q_now[0] = np.array(ex.page_record["ready"]["q"], float)

    ex.go_ready = fake_go_ready
    monkeypatch.setattr("tatbot_session.ready.solve_ik_seeded", lambda kin, pose, seed: np.zeros(7))

    seen_calls = []

    def fake_preflight(ops, *, q_seed, heading_rad, **kw):
        seen_calls.append(([o["id"] for o in ops], round(float(np.degrees(heading_rad)) % 360.0, 1)))
        if abs((np.degrees(heading_rad) - 240.0 + 180.0) % 360.0 - 180.0) < 1.0:
            return {"complete": True, "rows": [{"id": o["id"]} for o in ops]}
        return {"complete": False, "rows": [], "refused": "f0002", "reason": "joint 5 limit"}

    monkeypatch.setattr(motion_contact, "preflight_fans", fake_preflight)
    program = {
        "ops": [
            {"op": "probe_fan", "id": "f0001", "resource_id": "probe", "points_m": [[0.0, 0.0]]},
            {"op": "probe_fan", "id": "f0002", "resource_id": "probe", "points_m": [[0.01, 0.0]]},
            {"op": "probe_fan", "id": "f0003", "resource_id": "probe", "aim_from": "f0002", "points_m": [[0.02, 0.0]]},
        ]
    }
    ledger = Ledger(tmp_path / "ledger.jsonl", ex.clock)
    ex._preflight_probe_fans(program, [], 0, ledger)
    assert seen_calls[0] == (["f0001", "f0002"], 60.0)
    assert seen_calls[-1] == (["f0001", "f0002"], 240.0)
    assert len(moved) == 1 and pytest.approx(np.degrees(moved[0]) % 360.0) == 240.0

    # When even opposite heading fails, preflight raises before any skin touch
    monkeypatch.setattr(motion_contact, "preflight_fans",
                        lambda *a, **k: {"complete": False, "rows": [], "refused": "f0002", "reason": "joint 5 limit"})
    with pytest.raises(RuntimeError, match="preflight refused f0002 before skin contact"):
        ex._preflight_probe_fans(program, [], 0, ledger)


@pytest.mark.parametrize("rooms,turned", [
    ({60: 0.012, 70: 0.015, 50: 0.040, 80: 0.060}, 50),     # the first with room enough
    ({60: 0.012, 70: 0.015, 50: 0.024, 80: 0.020}, 50),     # none has: the roomiest
    ({60: 0.012, 70: 0.015, 50: 0.018, 80: 0.020}, None),   # no more room than a centimetre anywhere: as asked
    ({60: 0.031, 70: 0.100, 50: 0.100, 80: 0.100}, None),   # room enough where it stands
    ({60: 0.012}, None),                                    # the arm can fly it nowhere else: never a refusal
])
def test_a_scan_turns_off_the_person_where_it_may(tmp_path, monkeypatch, rooms, turned):
    """The wrist camera's mount came to a neck's shoulder as the lens rolled (simulated, 2026-12-27)."""
    from tatbot_motion import contact as motion_contact

    ex, said, stood = _probe_executor(tmp_path), [], []
    ex._heading_deg, ex._heading_tolerance_deg, ex._approach_high = 60.0, 20.0, False
    ex.page_record = {"ready": {"q": [0.0] * 7, "heading": np.eye(4).tolist(), "yaw_rad": float(np.radians(60.0))}}
    ex.io = SimpleNamespace(seed=lambda: np.zeros(7), measured=lambda: np.zeros(7))
    ex.go_ready = lambda ledger=None: stood.append(round(np.degrees(ex.page_record["ready"]["yaw_rad"])))
    ex.event = lambda kind, text, *a: said.append(text)
    ex._person = lambda: lambda rows: None
    monkeypatch.setattr("tatbot_session.ready.solve_ik_seeded", lambda kin, pose, seed: np.zeros(7))

    def preflight(ops, *, heading_rad, near, **kw):
        room = rooms.get(round(np.degrees(heading_rad)))
        return ({"complete": True, "rows": [], "person_m": room} if near is not None and room is not None else
                {"complete": False, "rows": [], "refused": "f0001", "reason": "joint 5 limit"})

    monkeypatch.setattr(motion_contact, "preflight_fans", preflight)
    ops = [{"op": "probe_fan", "id": "f0001", "resource_id": "probe", "points_m": [[0.0, 0.0]], "fan_deg": [0.0, 20.0]}]
    ex._preflight_probe_fans({"ops": ops}, [], 0, Ledger(tmp_path / "ledger.jsonl", ex.clock))
    assert stood == ([turned] if turned else [])
    assert ("from the person; switched to" in said[-1]) if turned else ("clear at +60.0 deg" in said[-1])


def test_overhead_stray_id_and_range_guard_drops_far_and_unenrolled_markers(tmp_path):
    ex = _probe_executor(tmp_path)
    events = []
    ex.event = lambda kind, text, *a: events.append(text)
    def square(c):
        return (np.array([[-0.006, -0.006, 0.0], [0.006, -0.006, 0.0],
                          [0.006, 0.006, 0.0], [-0.006, 0.006, 0.0]]) + np.asarray(c, float))
    raw = {
        104: square([0.42, 0.05, 0.0]),
        401: square([1.15, 0.20, 0.0]),   # > 1.0 m stray
        462: square([0.40, 1.05, 0.0]),   # > 1.0 m stray
    }
    allowed = set(range(100, 587))
    kept = ex._filter_overhead_corners(raw, allowed)
    assert sorted(kept) == [104]
    assert "401" in events[0] and "462" in events[0]

    # Wait / capture ignores an observation holding only out-of-range strays
    far_only = OverheadObservation(corners_base={401: raw[401], 462: raw[462]}, sigma_m=0.0012,
                                   source="overhead", captured_at=100.0)
    ex.node = SimpleNamespace(
        wait_constellation_overhead=lambda *a, **k: far_only,
        measured_constellations=lambda *a, **k: [(100.0, far_only)],
    )
    assert ex._capture_constellation_overhead(allowed, [0.012], pool_s=0.1) == {}

    # Live _fresh_constellation_obs sanitizes stray IDs safely
    mixed = OverheadObservation(corners_base=raw, sigma_m=0.0012, source="overhead", captured_at=100.0)
    ex._constellation_ref = ConstellationReference({104: raw[104], 105: square([0.45, 0.05, 0.0])})
    ex.node.measured_constellations = lambda *a, **k: [(100.0, mixed)]
    cleaned = ex._fresh_constellation_obs(99.0)
    assert len(cleaned) == 1 and sorted(cleaned[0][1].corners_base) == [104]

    # Enrolled site narrows allowed_ids both on first setup and re-setup
    ex._enrolled_constellation = lambda prog: {"site": "neck", "stickers": {"104": {}, "105": {}}}
    enrolled, narrowed = ex._enrolled_setup_scan({"site": "neck"}, allowed)
    assert enrolled is not None and narrowed == {104, 105}


def test_peripheral_wrist_tracking_runs_for_ungaugeable_probe_on_constellation(tmp_path, monkeypatch):
    import json

    from tatbot_session import gauge
    from tatbot_session import inspect as ins

    ex = _probe_executor(tmp_path)
    ex._cam = object()
    ex._constellation_ref = ConstellationReference({
        104: np.array([[0.38, -0.05, 0.0], [0.39, -0.05, 0.0], [0.39, -0.04, 0.0], [0.38, -0.04, 0.0]]),
        105: np.array([[0.42, 0.05, 0.0], [0.43, 0.05, 0.0], [0.43, 0.06, 0.0], [0.42, 0.06, 0.0]]),
    })
    ex._is_constellation_active = lambda prog=None: True
    ex._curved = lambda: True
    ex._followed = lambda: np.eye(3)
    ex._sensing = SimpleNamespace(wrist="real")
    ex.wrist_on = lambda: True
    ex.io = SimpleNamespace(seed=lambda: np.zeros(7), measured=lambda: np.zeros(7))

    assert ex._ungaugeable() is True
    assert ex._constellation_wrist_active() is True

    # Pen gauge from another tool with independent hand-eye strips pen tip_cam_m
    cal_file = tmp_path / "wrist-gauge-xarm-wrist_1.json"
    cal_file.write_text(json.dumps({
        "measured_with": "lutin-7rl",
        "tip_cam_m": [0.01, 0.0, 0.14],
        "tip_mount_m": [0.0, 0.0, 0.08],
        "mount_from_camera": np.eye(4).tolist(),
        "independent_hand_eye": True,
        "source": "wristcam",
    }))
    monkeypatch.setattr(gauge, "calibration_path", lambda arm, role="": cal_file)
    pri_cal = ex._constellation_primary_cal()
    assert pri_cal.get("independent_hand_eye") is True and "tip_cam_m" not in pri_cal

    fake_cam = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(ins, "tracking_camera", lambda _ex: fake_cam)
    fake_pool = SimpleNamespace(shutdown=lambda **k: None)
    monkeypatch.setattr(track.Tracker, "_acquire_pool", staticmethod(lambda _ex, _port: (fake_pool, False)))
    ex.track_pool = lambda: fake_pool
    ex._settle = lambda: None
    events = []
    ex.event = lambda kind, text, *a: events.append(text)
    monkeypatch.setattr(track, "_read_meta", lambda *a: None, raising=False)
    monkeypatch.setattr(track, "ReadingLog", SimpleNamespace(start=lambda *a: None))

    _TrackMixin._start_tracking(ex, {"page": {"kind": "constellation"}}, None, 0.0)
    try:
        assert ex.tracker is not None
        assert ex.tracker.ungaugeable is True
        assert ex.tracker.tip_cam is None
        assert ex.tracker._depth_reader is None
        assert [v["role"] for v in ex.tracker.views] == ["wrist_2"]
        assert len(ex.tracker.field.samples) > 0
        # 1-point probe_fan end off_line guard + skip pen skin watch / look_over
        assert track.off_line([[0.0, 0.0]], np.array([0.003, 0.004])) == pytest.approx(0.005)
        assert ex._skin_watch({}, {"id": "f0001"}, 0, None) is False
        assert track._gauged({"ungaugeable": True, "cal": {"tip_cam_m": [0.0, 0.0, 0.1]}})() is None
    finally:
        ex._stop_tracking()

    # Without an active constellation, ungaugeable still disables wrist tracking cleanly
    ex._constellation_ref = None
    _TrackMixin._start_tracking(ex, {}, None, 0.0)
    assert ex.tracker is None


FAN = {"op": "probe_fan", "id": "f0001", "resource_id": "probe", "points_m": [[0.0, 0.0]], "press_m": 0.003}


def _contact(tmp_path):
    """`scan(*lines)`: a part holding the lens at one spot after another, its pictures heard deep on that many lines
    under 150 lines of ringing; whether the next part touches the skin again first."""
    from tatbot_motion import plan as plan_mod

    ex = _probe_executor(tmp_path)
    now, ex.said = [100.0], []
    ex.clock = SimpleNamespace(now=lambda: now[0], utc=lambda: now[0], sleep=lambda s: None)
    ex.event = lambda kind, text, *a: ex.said.append(text)
    status = {"source": "probe", "fitted": {"tool_id": "eagleview-dual-convex"}, "link": {"frame_s_ago": 0.05},
              "contact": {"coupled_lines": 160, "lines": 160}}

    def scan(*lines, op=FAN, pictures=10, status_age_s=0.0, dwells=True, rocked=None, ends=None, before=30, each=None, roll=None, tap=None, settled=None, stale=None, **said):
        n, op = len(lines), op if rocked is None else {**op, "rock_deg": rocked}
        traj = SimpleNamespace(phase=np.tile([plan_mod.PHASE_DRAW if dwells else plan_mod.PHASE_SETTLE, plan_mod.PHASE_TRAVEL], n),
                               arc_m=np.repeat(np.arange(n) if dwells else np.full(n, np.nan), 2))
        tick, spots = ex._spot_ticks(op, traj, lambda i: None)
        ex.ultrasound_status = (now[0], status)
        if stale:
            tick, spots = ex._spot_ticks(op, SimpleNamespace(phase=np.array([plan_mod.PHASE_DRAW, plan_mod.PHASE_TRAVEL]),
                                                             arc_m=np.zeros(2)), lambda i: None)
            now[0] += 1.0
            ex.ultrasound_status = (now[0], {**status, "contact": stale})
            tick(1)
        if settled:
            tick, spots = ex._spot_ticks(op, SimpleNamespace(phase=np.array([plan_mod.PHASE_DRAW, plan_mod.PHASE_SETTLE]),
                                                             arc_m=np.zeros(2)), lambda i: None)
            tick(1)
            now[0] += 0.5
            ex.ultrasound_status = (now[0], {**status, "contact": settled})
            tick(0)
        for k, heard in enumerate(lines):
            if each:
                said = {"contact": {"coupled_lines": each[k], "lines": 160}}
            if tap and k:
                pictures, said = tap, {"contact": {}}
            for hears in roll if roll else [heard] * pictures if ends is None else [heard] * before + [ends] * (42 - before):
                now[0] += 0.08
                tick(2 * k)
                if not stale:
                    ex.ultrasound_status = (now[0], {**status, **said})
                ex.echo_profiles.append((now[0], [0b1 | (1 << 6 if r < hears else 0) for r in range(160)], 5.0, None))
            now[0] += 1.0
            tick(2 * k + 1)
            ex.echo_profiles.append((now[0], [0] * 160, 5.0, None))   # the air on the way to the next says nothing
        ex.ultrasound_status = (now[0] - status_age_s, {**status, **said, "contact": {"coupled_lines": 0}})   # lifted off
        assert len(spots) == (n if dwells else 0)
        ex._force_probe_hold = False
        ex._judge_probe_contact(op, spots)
        return ex._force_probe_hold

    return ex, scan


def test_a_part_that_loses_contact_touches_the_skin_again_before_the_next(tmp_path):
    ex, scan = _contact(tmp_path)
    assert scan(150, 130) is False                          # 85 % of the most: held
    assert scan(140, 120) is True                           # the status still says 160 of 160 coupled
    ex.page_record = {"touches": [{"xy": [0.0, 0.0], "contact": [0.4, 0.0, 0.0]}]}
    ex._curved, ex._joins = lambda: True, lambda op, arc: False
    assert ex._hold_due(FAN, 0.0) is True
    assert scan(0) is True                                  # the air


def test_contact_that_cannot_be_judged_asks_for_no_touch(tmp_path):
    ex, scan = _contact(tmp_path)
    assert scan(0, 0, contact={"coupled_lines": 0}) is True   # the first part after a touch, all in the air
    assert scan(0, pictures=3, dwells=False, contact={"coupled_lines": 0}) is True   # a fan of no dwell
    assert scan(0, pictures=3, contact={"coupled_lines": 40, "lines": 160}) is True   # a tap too short for its pictures to be judged
    assert scan(30, contact={"coupled_lines": 40, "lines": 160}) is True   # no better spot since the touch to hold it against
    assert scan(100, contact={"coupled_lines": 113, "lines": 160}) is False   # the status wanders so far on skin
    ex._probe_peak_lines.clear()
    assert scan(0, 3) is False                              # a head that never hears this deep
    assert scan(150) is False
    assert scan(150, stale={"coupled_lines": 4}) is False    # read in the air on the way there, none since
    ex._probe_peak_lines.clear()
    assert scan(150, ends=60, before=10) is True            # the first spot since the touch, most of it in the air
    ex._probe_peak_lines.clear()
    rolled = [150] * 12 + [90] * 40 + [150] * 12            # tilted, it hears deep on fewer
    assert scan(150, roll=rolled) is False and scan(150, roll=rolled) is False
    assert scan(150, roll=rolled[:-12] + [90] * 12) is True   # level again at its end, and still fewer
    assert scan(150, ends=60) is True                       # the last second in the air
    assert scan(150, 60, op={**FAN, "fan_deg": [-20.0, 20.0]}) is True and scan(60) is True   # that range is the default
    assert scan(90, rocked=[0.0, 0.0]) is True              # the same roll, written out
    assert scan(60, pictures=3) is False                    # too few pictures to say, but the status does
    assert scan(60, pictures=3, settled={"coupled_lines": 160, "lines": 160}, contact={}) is False   # read as it settled there
    assert scan(150, 150, 150, pictures=4, each=[40, 40, 160]) is True   # a good last tap does not make up for the others
    assert scan(150, 60, tap=3) is True                     # a last tap with neither, after a spot with both
    assert scan(60, pictures=3, contact={}) is True         # and when it does not
    assert scan(60, pictures=3, settled={"coupled_lines": 0}, contact={"reference": False}) is True   # a zero is not unsaid
    assert scan(150, pictures=4, contact={"coupled_lines": 0}, link={"frame_s_ago": 0.4}) is True   # too short, and all it
    assert scan(150, pictures=4, contact={"coupled_lines": 0}, link={"frame_s_ago": 0.0}, latency_s=0.4) is True
    ex._probe_peak_lines.clear()                            # was told of is a picture from the way there
    assert scan(150, contact={"coupled_lines": 0}, link={"frame_s_ago": 1.2}) is False
    level = {**FAN, "fan_deg": [0.0, 0.0], "rock_deg": [20.0, 20.0]}
    flat = {**FAN, "fan_deg": [0.0, 0.0]}
    assert scan(150, op=flat) is False and scan(80, op={**flat, "motion": "roll"}) is True   # the same dwell
    assert scan(80, op={**FAN, "fan_deg": [12.0, 12.0], "motion": "wobble"}) is True
    ex._probe_peak_lines.clear()
    assert scan(150, op=level) is False and scan(90, op={**level, "motion": "roll"}) is False   # only a roll tilts there
    assert scan(90, op={**FAN, "rock_deg": [-15.0, 15.0]}) is False   # a wider roll is held against its own spots
    assert scan(60, source="sim") is False and scan(60, fitted=None) is False and scan(60, head_mismatch=True) is False
    assert scan(150) is False
    assert scan(60, status_age_s=10.0, contact={}) is False   # which head is on is not known
    assert scan(60, status_age_s=10.0) is True              # it was as it pressed
    assert scan(60, status_age_s=10.0, contact={"coupled_lines": 0, "lines": 160}) is True


def test_no_trim_takes_a_pressed_probe_past_the_depth_bound(tmp_path):
    ex = _probe_executor(tmp_path)
    ex.pen, ex.trim_in_use = SimpleNamespace(machine=False, reach_m=None, mode="press"), lambda: -0.004
    plan = SimpleNamespace(axis=np.array([[0.0, 0.0, 1.0]]), info={"probe_fan": True, "min_height_m": -0.0036})
    assert ex._plan_trim(plan) == pytest.approx(-0.00135)   # 1.4 mm to the 5 mm bound, less the joints' rounding
    plan.axis[:] = [0.0, 0.5, np.sqrt(0.75)]
    assert ex._plan_trim(plan) == pytest.approx(-0.00135 * np.sqrt(0.75))
    assert ex._plan_trim(SimpleNamespace(info={})) == -0.004


def _skin_at(ex, up_m, turn_rad=0.0):
    pose = np.eye(4)
    pose[1:3, 1:3] = [[np.cos(turn_rad), -np.sin(turn_rad)], [np.sin(turn_rad), np.cos(turn_rad)]]
    pose[2, 3] = up_m
    ex._sticker_warp = (ex._hover_at + 3.0, SimpleNamespace(se3=pose))


def test_a_tilt_as_the_touch_lifts_sets_the_page_up(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover(0.0, placed=False) == ([], True)
    ex._hover_stop = lambda *a: _skin_at(ex, 0.0, turn_rad=np.radians(8.0))
    assert hover(0.0, asked=True) == (["touch", "set up"], False)


def test_tilt_counts_from_the_set_up_when_the_first_hover_read_nothing(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover(placed=False) == ([], True)
    assert hover(0.0, turn_rad=np.radians(8.0)) == (["set up"], False)


def test_the_first_part_does_not_go_down_on_skin_that_tilted_as_its_touches_lifted(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover(0.0, turn_rad=np.radians(8.0), placed=False) == (["set up"], False)


def test_a_touch_no_reading_came_before_is_judged_by_the_hover_after_it(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover(0.0, placed=False) == ([], True)
    ex._hover_stop = lambda *a: _skin_at(ex, 0.003)         # risen before the touch, or as it lifted
    assert hover() == (["touch", "set up"], False)          # it may also have sunk, been touched and risen again
    ex._hover_stop = lambda *a: _skin_at(ex, 0.003, turn_rad=np.radians(8.0))
    assert hover() == (["touch", "set up"], False)


def test_stickers_first_seen_again_over_a_touch_nobody_timed_set_the_page_up(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover() == (["touch"], True)
    assert hover(0.009) == (["set up"], False)              # a touch would start 1 mm over it


def test_the_newest_camera_to_read_the_stickers_is_believed(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover(0.0, placed=False) == ([], True)
    ex._hover_stop = lambda *a: _skin_at(ex, 0.003)
    assert hover() == (["touch", "set up"], False)


def test_a_sweep_in_parts_does_not_stay_pressed_on_skin_that_moved(tmp_path, monkeypatch):
    import tatbot_motion

    ex, hover = _hovering(tmp_path)
    ex._joins = lambda op, arc: type(ex)._joins(ex, op, arc)
    monkeypatch.setattr(tatbot_motion, "joins", lambda *a, **k: True)
    ex.camera, ex._snap, ex.tcp, ex._ride_pen, ex._on_surface = np.eye(4), lambda op: None, lambda q: np.eye(4), lambda: None, lambda op: {}
    ex.io = SimpleNamespace(seed=lambda: None)
    monkeypatch.setattr("tatbot_session.executor_track._tracked_path", lambda op, snap: (op, {}))
    part = {**FAN, "op": "stroke", "continues": True}
    ex._probe_touch_warp = np.eye(4)
    _skin_at(ex, 0.001)
    assert ex._joins(part, 0.0) is True
    ex._constellation_warp = SimpleNamespace(se3=np.eye(4) + 0.003 * np.outer([0, 0, 1, 0], [0, 0, 0, 1]))
    assert ex._joins(part, 0.0) is False                    # solved since, on one sticker
    ex._sticker_warp, ex._probe_touch_warp = None, None     # never on two
    assert ex._joins(part, 0.0) is False
    ex._constellation_warp = None                           # no sticker at all: as ever
    assert ex._joins(part, 0.0) is True
    ex._probe_touch_warp = np.eye(4)
    ex._constellation_warp = None
    _skin_at(ex, 0.003)
    assert ex._joins(part, 0.0) is False
    _skin_at(ex, 0.0, np.radians(9.0))                      # rolled about the line: as high as it was
    assert ex._joins(part, 0.0) is False
    ex._probe_touch_warp = None                             # read now, not when it was touched
    assert ex._joins(part, 0.0) is False


def test_small_rises_after_a_touch_add_up(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover(0.0, placed=False) == ([], True)
    ex._hover_stop = lambda *a: _skin_at(ex, 0.0014)
    assert hover(0.0, asked=True) == (["touch"], True)
    ex._hover_stop = lambda *a: None
    assert hover(0.0028) == (["touch"], True)


def test_a_hover_holds_back_a_touch_its_reading_has_not_judged(tmp_path):
    ex, hover = _hovering(tmp_path)
    real, held = type(ex)._stroke_hold, []
    ex._take_peel_stop, ex._take_skin_stop = lambda: None, lambda **k: None
    ex._hold_due = lambda op, arc: True
    ex.stop_preplan = lambda: held.append("touch")
    ex.machine_off = lambda: (_ for _ in ()).throw(StopIteration)
    ex._hover_stop = lambda *a: real(ex, {}, FAN, 0.0, None)   # as a rehover does
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    assert ex._hover_clears({}, FAN, 0, 0.0, None) and held == [] and ex._probe_hovering is False
    with pytest.raises(StopIteration):
        real(ex, {}, FAN, 0.0, None)
    ex.page_record = {"touches": []}                        # a page set up at the hover gets its own touches
    with pytest.raises(StopIteration):
        ex._hover_clears({}, FAN, 0, 0.0, None)
    assert held == ["touch", "touch"] and ex._probe_hovering is False


def test_what_was_read_between_the_touch_and_the_hover_counts(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover(0.0, placed=False) == ([], True)
    now = [0.0]
    ex.clock = SimpleNamespace(now=lambda: now[0])

    def touch(*a):
        now[0] = ex._hover_at + 5.0
        ex.done.append("touch")

    def rises_before_the_hover(*a):
        _skin_at(ex, 0.003)
        ex._sticker_warp = (now[0] - 0.1, ex._sticker_warp[1])   # as it lifted, before the hold had returned
        ex._hover_at = now[0] + 0.2

    ex._stroke_hold, ex._hover_stop = touch, rises_before_the_hover
    assert hover(0.0, asked=True) == (["touch", "set up"], False)


def test_skin_that_moves_at_every_touch_is_given_up_not_touched_without_end(tmp_path):
    ex, hover = _hovering(tmp_path)
    for _ in range(ex.SETUP_MOVES):
        assert hover(0.012, placed=False) == (["set up"], False)
    with pytest.raises(RuntimeError, match="Steady it"):
        hover(0.012, placed=False)
    assert hover(0.012, placed=False, op={**FAN, "id": "f0002"}) == (["set up"], False)


def test_a_probe_hovers_at_any_pace(tmp_path):
    ex, _ = _hovering(tmp_path)
    del ex._hover_on
    ex.tracker, ex.stack = SimpleNamespace(correcting=True, ungaugeable=True), {"page": {"track": {"hover_stop": False}}}
    assert ex._hover_on() is True and ex._probe_watched(FAN, 0.0)
    ex._ungaugeable = lambda: False
    assert ex._hover_on() is False                          # a pen keeps its pace's choice


def test_a_page_set_up_afresh_at_the_second_hover_is_judged_too(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover(0.0, placed=False) == ([], True)

    def afresh(*a):
        ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
        _skin_at(ex, 0.0, turn_rad=np.radians(7.0))

    ex._hover_stop = afresh
    assert hover(-0.002) == (["touch", "set up"], False)


def test_a_probe_whose_cameras_failed_touches_the_skin_before_every_part(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert not ex._probe_lost_stickers(FAN, 0.0)
    ex.tracker, ex._constellation_tracker, ex.page_record = None, object(), {"touches": [{"xy": [0.0, 0.0]}]}
    assert ex._probe_lost_stickers(FAN, 0.0)
    ex._constellation_tracker = None                        # a page set up with no stickers: as ever
    assert not ex._probe_lost_stickers(FAN, 0.0)


def test_a_failed_cameras_last_reading_of_a_touch_nobody_timed_sets_the_page_up(tmp_path):
    ex, hover = _hovering(tmp_path)
    ex._read_and_stop = ex.refresh_page = ex._off_plan = ex._off_clear = ex._watch_sheet = ex._look_over = lambda *a: None
    ex._take_peel_stop, ex._take_skin_stop, ex._measured_lately = lambda: None, lambda **k: None, lambda *a: False
    ex.tracker, ex._constellation_tracker, ex.page_record = None, object(), {"touches": [{"xy": [0.0, 0.0]}]}
    _skin_at(ex, 0.012)
    assert not ex._over_start({}, FAN, 0, 0.0, None, False) and ex.done == ["set up"]


def test_a_tilt_the_set_up_already_holds_is_not_a_new_one(tmp_path):
    ex, hover = _hovering(tmp_path)
    hover(0.0, turn_rad=np.radians(8.0))
    ex._setup_slid = ex._sticker_warp[1].se3                  # a saved lock, laid on the skin as it stood
    assert hover(0.0, turn_rad=np.radians(8.0), placed=False) == ([], True)
    assert hover(0.0, turn_rad=np.radians(8.0)) == ([], True)
    assert hover(0.0) == (["set up"], False)


def test_the_arm_does_not_travel_over_skin_whose_height_no_touch_can_tell(tmp_path):
    ex, hover = _hovering(tmp_path)
    now = lambda: ex._probe_warp(ex._hover_at)   # noqa: E731
    assert ex._probe_in_reach({}, FAN, None, now(), travels=True)     # nothing read since: the hover asks for a touch
    _skin_at(ex, 0.012)
    assert not ex._probe_in_reach({}, FAN, None, now(), travels=True) and ex.done == ["set up"]


def test_stops_the_second_hover_finds_are_answered_before_the_scan(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover(0.0, placed=False) == ([], True)
    ex._take_peel_stop = lambda: "a sticker peeled"
    assert hover(0.0, asked=True) == (["touch", "set up"], False)


def test_skin_sunk_past_a_touchs_reach_is_set_up_again(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover(0.0, placed=False) == ([], True)
    assert hover(-0.012) == (["set up"], False)


def test_small_tilts_between_touches_add_up(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover(0.0, placed=False) == ([], True)
    assert hover(0.0, turn_rad=np.radians(3.0), asked=True) == (["touch"], True)
    assert hover(0.0, turn_rad=np.radians(6.0)) == (["set up"], False)


def _hovering(tmp_path):
    """An executor at a tracked probe's hover, whose touches and new set-ups land in `ex.done`."""
    ex = _probe_executor(tmp_path)
    ex.tracker, ex._hover_at, ex.done, ex.said = SimpleNamespace(ungaugeable=True), 100.0, [], []
    ex.event = lambda kind, text, *a: ex.said.append(text)
    ex.clock = SimpleNamespace(now=lambda: ex._hover_at + 2.0)   # a touch ends after what its hover read, before _skin_at
    ex._hover_on, ex._joins = lambda: True, lambda op, arc: False
    ex.cancelled = lambda: False
    ex._stroke_hold = lambda *a: ex.done.append("touch")
    ex._reacquire_move = lambda *a: ex.done.append("set up")
    ex._hover_stop = lambda *a: None                        # the skin stays as the touch lifts
    ex.clear_view = lambda ledger=None: ex.done.append("lifted off")

    def hover(up_m=None, *, turn_rad=0.0, op=FAN, asked=False, placed=True):
        ex.done.clear()
        ex._hover_at += 10.0
        if up_m is not None:
            pose = np.eye(4)
            pose[0, 0], pose[0, 2], pose[2, 0], pose[2, 2] = (np.cos(turn_rad), np.sin(turn_rad), -np.sin(turn_rad),
                                                             np.cos(turn_rad))
            about = ex.used()[:3, 3]
            pose[:3, 3] = about - pose[:3, :3] @ about + [0.0, 0.0, up_m]
            ex._sticker_warp = (ex._hover_at + 0.5, SimpleNamespace(se3=pose))
        ex._hold_due = lambda op, arc: asked
        ex._force_probe_hold = asked
        going = ex._probe_retouch({}, op, 0, 0.0, None, placed)
        return ex.done[:], going

    return ex, hover


def test_the_stickers_time_a_probes_next_touch(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover(0.003, placed=False) == (["touch"], True)   # risen as its own touches lifted, or before: not known which
    ex._setup_slid = ex._sticker_warp[1].se3
    assert hover(0.003, placed=False) == ([], True)
    ex._setup_slid = np.eye(4)
    assert hover(0.001, placed=False) == ([], True)
    assert hover(-0.003) == (["touch"], True) and "-3.0 mm from where the last touch met it" in ex.said[-1]
    assert hover(-0.001) == (["touch"], True)
    assert hover(-0.001) == ([], True)                      # measured from the touch that asked for
    row = {**FAN, "points_m": [[0.0, 0.0], [0.04, 0.0]]}
    assert hover(-0.001, turn_rad=0.05, op=row) == (["set up"], False)   # turned about its first spot: 2 mm at the last
    assert hover(-0.001, turn_rad=0.05, op=row, asked=True) == (["set up"], False)   # whatever the last part asked for
    assert hover(-0.001, turn_rad=np.radians(8.0)) == (["set up"], False)   # about its only spot: no height says so
    assert hover(0.006) == (["set up"], False)              # risen 7 mm: a touch would start 3 mm over it
    assert hover(-0.001, asked=True) == (["touch"], True) and "lost contact" in ex.said[-1]
    ex._hover_stop = lambda *a: _skin_at(ex, 0.002)
    assert hover(-0.001, asked=True) == (["touch", "set up"], False)   # and moved 3 mm as the touch lifted
    assert ex._probe_watched({**FAN, "op": "stroke"}, 0.0)  # a sweep drawn as a stroke too
    ex.resource = {**ex.resource, "pen_mode": "hover"}
    assert ex._probe_watched(FAN, 0.0)                      # a rehearsal runs 1 mm over the skin: it must know its height


def test_a_touch_on_a_placed_page_waits_for_the_hover(tmp_path):
    ex, hover = _hovering(tmp_path)
    ex._read_and_stop = ex.refresh_page = ex._off_plan = ex._off_clear = ex._watch_sheet = ex._look_over = lambda *a: None
    ex._take_peel_stop, ex._take_skin_stop = lambda: None, lambda **k: None
    ex._measured_lately = lambda *a: False
    ex._stroke_hold = lambda *a: ex.done.append("touch")
    ex._hover_stop = lambda *a: ex.done.append("hover")
    ex.page_record, ex._force_probe_hold = {"touches": []}, True
    assert ex._over_start({}, FAN, 0, 0.0, None, False) and ex.done == ["touch", "hover"]
    ex.done.clear()
    ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
    assert ex._over_start({}, FAN, 0, 0.0, None, False) and ex.done == ["hover", "touch", "hover"]   # read again after
    ex.done.clear()

    def set_up_afresh(*a):   # the hover itself found the page moved: set up, touched and read again there
        ex.page_record = {"touches": [{"xy": [0.0, 0.0]}]}
        ex.done.append("hover")

    ex._hover_stop, ex._force_probe_hold = set_up_afresh, False
    assert ex._over_start({}, FAN, 0, 0.0, None, False) and ex.done == ["hover"]
    ex.done.clear()
    ex._probe_touch_warp = np.eye(4)
    risen = np.eye(4)
    risen[2, 3] = 0.012
    ex._sticker_warp = (ex._hover_at + 1.0, SimpleNamespace(se3=risen))      # read as the arm left the last part: no travel into it
    assert not ex._over_start({}, FAN, 0, 0.0, None, False) and ex.done == ["set up"]
    ex.done.clear()
    ex._ungaugeable = lambda: False
    ex._over_start({}, {**FAN, "op": "stroke"}, 0, 0.0, None, False)
    assert ex.done == ["touch", "hover"]                    # a pen's own hold, as ever


def test_a_touch_of_skin_that_may_have_moved_starts_from_the_hovers_height(tmp_path):
    ex = _probe_executor(tmp_path)
    ex.motion["approach"]["standoff_m"] = 0.010
    ex.motion["touch"] = {"face_start_above_m": 0.005, "face_next_above_m": 0.005}
    ex._face_skin = [np.array([0.4, 0.0, 0.0])]
    assert ex._face_start(ex.used()) == pytest.approx(0.005)
    ex._force_probe_hold = True
    assert ex._face_start(ex.used()) == pytest.approx(0.010)


def test_a_hover_that_reads_no_stickers_touches_again_but_never_without_pictures(tmp_path):
    ex, hover = _hovering(tmp_path)
    assert hover() == (["touch"], True)                     # a resumed page: its touches are old
    assert hover(placed=False) == ([], True)                # the page's own touches, nothing read yet at all
    assert hover(0.0) == ([], True)                         # where the set-up read it, touched since
    assert hover(0.0) == ([], True)
    assert hover() == (["touch"], True)                     # the last hover's reading says nothing of this one
    ex.stack["hardware"], ex.pictured_at, now = "real", 0.0, [ex.clock.now()]
    ex.clock = SimpleNamespace(now=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
    with pytest.raises(RuntimeError, match="software is not running"):
        hover()
    assert ex.done == ["lifted off"]


def test_a_probes_older_touches_move_with_the_skin_a_new_one_meets(tmp_path):
    ex = _probe_executor(tmp_path)
    def touch(x, up):
        return {"xy": [x, 0.0], "contact": [0.4 + x, 0.0, up]}
    out = ex._carried_touches([touch(0.0, 0.001), touch(0.01, -0.001), touch(0.0, -0.007)], 1)
    assert [t["contact"][2] for t in out] == pytest.approx([-0.009, -0.007])   # sunk 8 mm; one of a spot, the relief kept
    still = ex._carried_touches([touch(0.0, -0.002), touch(0.01, 0.002), touch(0.0, -0.002)], 1)
    assert sorted(t["contact"][2] for t in still) == pytest.approx([-0.002, 0.002])   # a low spot touched again: no move


def test_a_probes_page_takes_no_height_from_the_stickers(tmp_path):
    """The touches put the page on the sunk skin; the stickers' sink since the set-up, added to it, would press as deep again."""
    ex = _probe_executor(tmp_path)
    pose = np.eye(4)
    pose[2, 3] = -0.007
    ex._constellation_warp = SimpleNamespace(locked=True, se3=pose, rot=pose[:3, :3], trans=pose[:3, 3], _alpha=None)
    ex._constellation_ref = object()
    ex.tracker, ungaugeable = None, ex._ungaugeable         # a camera that failed leaves its last reading behind
    ex._ungaugeable = lambda: False
    assert ex.surface() is not None
    ex._ungaugeable = ungaugeable
    assert ex.surface() is None                             # the flat page the touches placed


def test_an_id_misread_on_another_sticker_is_dropped(tmp_path):
    ex = _probe_executor(tmp_path)
    said = []
    ex.event = lambda kind, text, *a: said.append(text)
    flat = np.array([[-0.0075, 0.0075, 0.0], [0.0075, 0.0075, 0.0], [0.0075, -0.0075, 0.0], [-0.0075, -0.0075, 0.0]])
    true, beside = flat + [0.40, 0.03, 0.05], flat + [0.42, 0.03, 0.05]

    def seen(corners):
        return OverheadObservation(corners_base=corners, sigma_m=0.0012, source="overhead", captured_at=100.0)

    rows = [(100.0 + k, seen({210: true, 211: beside})) for k in range(5)] + [(106.0, seen({401: true + 0.0004}))]
    ex.node = SimpleNamespace(wait_constellation_overhead=lambda *a, **k: rows[0][1],
                              measured_constellations=lambda *a, **k: rows)
    assert sorted(ex._capture_constellation_overhead(set(range(100, 587)), [0.015], pool_s=0.1)) == [210, 211]
    assert any("dropped 401" in text for text in said)
    rows[:] = [(100.0 + k, seen({210: true})) for k in range(5)] + [(106.0, seen({210: true + [0.02, 0, 0], 211: true}))]
    assert sorted(ex._capture_constellation_overhead(set(range(100, 587)), [0.015], pool_s=0.1)) == [210, 211]   # moved skin


def test_the_face_does_not_carry_the_page_a_probe_scans(tmp_path):
    ex = _probe_executor(tmp_path)
    face = SimpleNamespace(valid=True)
    ex.node, ex._constellation_head_ref = SimpleNamespace(head_prior=lambda *a, **k: face), np.eye(4)
    ex.tracker, ex._on_person = SimpleNamespace(ungaugeable=False), True
    assert ex._relock_constellation_priors() == [face]
    ex._on_person = False                        # a silicone head: the face seen is whoever stands behind it
    assert ex._relock_constellation_priors() == []
    ex._on_person, ex.tracker.ungaugeable = True, True
    assert ex._relock_constellation_priors() == []


def test_a_scan_that_leans_to_one_side_is_never_turned_round(tmp_path, monkeypatch):
    from tatbot_motion import contact as motion_contact

    ex = _probe_executor(tmp_path)
    ex._heading_deg = 60.0
    ex.page_record = {"ready": {"q": np.zeros(7).tolist(), "heading": np.eye(4).tolist(), "yaw_rad": np.radians(60.0)}}
    ex.io = SimpleNamespace(seed=lambda: np.full(7, 0.5), measured=lambda: np.full(7, 0.5))
    monkeypatch.setattr("tatbot_session.ready.solve_ik_seeded", lambda kin, pose, seed: np.zeros(7))
    tried = []
    monkeypatch.setattr(motion_contact, "preflight_fans", lambda ops, *, heading_rad, **k: tried.append(
        round(np.degrees(heading_rad)) % 360) or {"complete": False, "rows": [], "refused": "f0001", "reason": "joint 5"})
    level = ([-12.0, -12.0], "sweep", {60, 240})             # a sweep of no width is not flown
    for fan, motion, headings in (([-12.0, -12.0], "roll", {60}), ([-4.0, 4.0], "sweep", {60, 240}), level,
                                  ([-12.0, -12.0], "wobble", {60, 240})):
        tried.clear()
        with pytest.raises(RuntimeError, match="before skin contact"):
            ex._preflight_probe_fans({"ops": [{**FAN, "fan_deg": fan, "motion": motion}]}, [], 0, Ledger(tmp_path / "l.jsonl", ex.clock))
        assert set(tried) == headings


def test_a_leaning_scan_is_not_turned_round_at_dispatch_either(tmp_path):
    ex = _probe_executor(tmp_path)
    asked = []
    ex.io = SimpleNamespace(clearance=lambda arm, q: asked.append(1) or "forearm meets the bench")
    ex._rehead_from = lambda: 0.0
    traj = SimpleNamespace(q=np.zeros((2, 7)), info={})
    ex.knots = lambda t: t
    ex._rehead_to_clear({**FAN, "fan_deg": [-12.0, -12.0], "motion": "roll"}, traj, {}, False, lambda *a, **k: traj, RuntimeError)
    assert not asked
    ex._rehead_to_clear({**FAN, "find_band_mm": [25, 45]}, traj, {}, False, lambda *a, **k: traj, RuntimeError)
    assert not asked                                        # nor the roll whose best angle a later part taps at
    ex._rehead_to_clear(FAN, traj, {}, False, lambda *a, **k: traj, RuntimeError)
    assert len(asked) == 1 + len(ex._REHEAD_OFFSETS_RAD)


def test_draw_body_preflights_probe_fans_before_run_ops(tmp_path, monkeypatch):
    from tatbot_motion import contact as motion_contact
    from tatbot_session import cap

    ex = _probe_executor(tmp_path)
    ex.io = SimpleNamespace(seed=lambda: np.zeros(7), measured=lambda: np.zeros(7), flag=lambda k: False)
    ex.machine_off = lambda: None
    ex.snag_guard = lambda on: None
    ex.prepare_resource = lambda res: None
    ex._installed = lambda prog, rows, start: ex.resource
    ex._await_pictures = lambda: ""
    ex._goal_page = lambda prog, rows, touch, ledger: None
    run_ops_called = []
    ex._start_tracking = lambda *a: run_ops_called.append("track")
    ex._run_ops = lambda *a: run_ops_called.append("run_ops")
    monkeypatch.setattr(cap, "in_cap", lambda *a: None)
    monkeypatch.setattr(cap, "guard_station", lambda *a: None)
    monkeypatch.setattr(cap, "prime_station", lambda *a: None)
    monkeypatch.setattr("tatbot_session.ready.solve_ik_seeded", lambda kin, pose, seed: np.zeros(7))
    monkeypatch.setattr(motion_contact, "preflight_fans",
                        lambda *a, **k: {"complete": False, "rows": [], "refused": "f0001", "reason": "joint 5"})
    program = {
        "resources": [ex.resource],
        "ops": [{"op": "probe_fan", "id": "f0001", "resource_id": "probe", "points_m": [[0.0, 0.0]]}],
    }
    ledger = Ledger(tmp_path / "ledger.jsonl", ex.clock)
    with pytest.raises(RuntimeError, match="preflight refused f0001 before skin contact"):
        ex._draw_body(program, ledger, touch=False)
    assert run_ops_called == []
    ex._await_pictures = lambda: "the ultrasound software is not running"
    ex._goal_page = lambda *a: run_ops_called.append("touched")
    with pytest.raises(RuntimeError, match="^scan refused: the ultrasound software is not running"):
        ex._draw_body(program, ledger, touch=False)
    assert run_ops_called == []


@pytest.mark.parametrize(("weight", "pool_s"), [(0.1, 0.1), (0.1, 0.0), (0.0, 0.1), (0.0, 0.0)])
def test_a_set_up_counts_a_sticker_only_the_curved_model_reads(tmp_path, weight, pool_s):
    ex = _probe_executor(tmp_path)
    ex.stack["page"]["track"]["curved_weight"] = weight
    flat = np.array([[-0.0075, 0.0075, 0.0], [0.0075, 0.0075, 0.0], [0.0075, -0.0075, 0.0], [-0.0075, -0.0075, 0.0]])
    elbow, wrist = flat + [0.21, 0.11, 0.06], flat + [0.34, 0.23, 0.04]
    seen = OverheadObservation(corners_base={199: elbow}, captured_at=100.0, curved_base={198: wrist, 199: elbow + 0.0011})
    ex.node = SimpleNamespace(wait_constellation_overhead=lambda *a, **k: seen,
                              measured_constellations=lambda *a, **k: [(100.0 + k, seen) for k in range(5)])
    got = ex._capture_constellation_overhead(set(range(100, 587)), [0.015], pool_s=pool_s)
    if not weight:   # the model carried, not used
        assert sorted(got) == [199]
        return
    np.testing.assert_allclose(got[198], wrist)
    np.testing.assert_allclose(got[199], elbow + 0.0001)   # 1 part in 11 the model's


def _limb_over(ex, height_m: float) -> None:
    """A measured limb's skin over the page: a forearm's crown, `height_m` up at the page's centre."""
    from tatbot_motion.site_prior import SitePrior
    from tatbot_motion.surface import fit_height

    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-0.05, 0.05, 41), np.linspace(-0.07, 0.07, 57)))
    skin = fit_height(np.c_[x, y, height_m - 12.0 * x * x], stiffness=1.0, min_points=30, reject_m=0.003, rounds=1)
    ex._limb_prior = ({}, np.eye(4))
    ex._limb_site_prior = (ex._limb_prior, SitePrior(site_id="measured-limb", principal_curvatures_m_inv=(0.0, 0.0),
                                                     anchor_face=-1, field=skin))


def _in_the_air(ex, *, touch: bool) -> list:
    """`ex` in a rehearsal's draw goal, the run's touches on or off; the touches it makes."""
    touched = []
    ex.io = SimpleNamespace(measured=lambda: np.zeros(7), seed=lambda: np.zeros(7))
    ex.motion["pen"]["mode"], ex.stack["touch"] = "hover", {"enabled": touch}
    ex.page_record = {"touches": []}
    ex.page_touches = lambda points, ledger=None, first=0: touched.append(first) or [np.zeros(3)]
    return touched


def test_a_probes_hover_with_touches_off_holds_on_the_measured_limb(tmp_path):
    ex = _probe_executor(tmp_path)
    touched = _in_the_air(ex, touch=False)
    _limb_over(ex, 0.006)
    ex.camera = ex.camera.copy()
    ex.camera[:3, 3] = [0.4, 0.1, 0.05]
    [point] = ex._hold_once(0, np.array([0.02, 0.01]), None)
    np.testing.assert_allclose(point, [0.42, 0.11, 0.05 + 0.006 - 12.0 * 0.02**2], atol=3e-4)
    assert touched == [] and ex.page_record["touches"][0]["method"] == "measured limb"
    np.testing.assert_allclose(ex.page_record["touches"][0]["contact"], point)
    # skin that moved a little is hovered over, never touched again
    assert ex._probe_touch_due({"id": "s0", "points_m": [[0.0, 0.0]]}, 0.0, np.eye(4)) == ""


@pytest.mark.parametrize("limb", [False, True])
def test_a_probes_hover_with_touches_off_needs_the_skin_measured_there(tmp_path, limb):
    ex = _probe_executor(tmp_path)
    touched = _in_the_air(ex, touch=False)
    if limb:
        _limb_over(ex, 0.006)
    with pytest.raises(RuntimeError, match="no measured limb gives the skin"):
        ex._hold_once(0, np.array([0.08, 0.0]), None)
    assert touched == [] and ex.page_record["touches"] == []


@pytest.mark.parametrize(("mode", "touch"), [("hover", True), ("press", False)])
def test_a_probe_still_touches_when_it_presses_or_touches_are_on(tmp_path, mode, touch):
    ex = _probe_executor(tmp_path)
    touched = _in_the_air(ex, touch=touch)
    ex.motion["pen"]["mode"] = mode
    _limb_over(ex, 0.006)
    ex._hold_once(2, np.zeros(2), None)
    assert touched == [2]
