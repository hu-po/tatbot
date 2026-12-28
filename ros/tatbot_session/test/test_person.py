"""The person the body observer sees (tatbot_session.body): a shape for the guard to measure, and the executor's choice
among the ways and headings it could take. Never a refusal, and nothing at all over a practice part."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pinocchio")
pytest.importorskip("coal")
from tatbot_contracts.ros_program import works_on_person
from tatbot_description import arm_model, repo_root
from tatbot_motion import Kinematics, load_motion
from tatbot_motion.collision import Guard
from tatbot_session import body, ready, transit
from tatbot_session.executor import ArmExecutor

REST = np.array(arm_model.for_arm("xarm").rest)


def told(*rows):
    """A page message with body turns: (stamp s, {bone: (x, y, z in m, seen)})."""
    return json.dumps({"body": {"turns": [{"stamp_ns": int(t * 1e9), "age_s": 0.0, "joints": {}, "bones": {
        n: [*(1000.0 * np.asarray(at[:3], float)), int(at[3])] for n, at in bones.items()}} for t, bones in rows]}})


def test_a_program_works_on_a_person_when_told_so_or_by_its_skin():
    assert works_on_person({"substrate": "human_skin"})
    assert not any(works_on_person(p) for p in (None, {}, {"substrate": "silicon_skin"}, {"substrate": None}))
    assert not works_on_person({"substrate": "human_skin", "works_on": "practice"})
    assert works_on_person({"substrate": "silicon_skin", "works_on": "person"})


def test_a_joint_is_where_the_turns_that_saw_it_had_it_and_a_guess_only_where_none_did():
    watch = body.Watch()
    watch.add(10.0, told((9.0, {"Hips": (0, 0, 0, 0), "LeftHand": (1, 0, 0, 1)}),
                         (9.4, {"Hips": (0.2, 0, 0, 0), "LeftHand": (9, 9, 9, 0)}),
                         (9.8, {"Hips": (0.1, 0, 0, 0), "LeftHand": (1.02, 0, 0, 1)})))
    at = watch.bones(10.0)
    assert np.allclose(at["Hips"], [0.1, 0, 0]) and np.allclose(at["LeftHand"], [1.01, 0, 0])
    assert watch.history == []                       # no arm joint of theirs was seen by the page: no hand to wait for
    assert watch.bones(10.0 + body.BONES_KEPT_S + 1.0) == {} and body.Watch().bones(0.0) == {}


def test_the_shape_is_posts_between_the_joints_there_are_in_the_arms_base():
    base = np.eye(4)
    base[:3, 3] = [1.0, 0.0, 0.0]
    parts = body.shapes({"Hips": np.zeros(3), "Chest": np.array([0, 0.4, 0]), "LeftHand": np.ones(3)}, base)
    [post, *balls] = parts
    assert post[:2] == ("Hips to Chest", "post") and np.allclose(post[2], [1.0, 0.4, 0.0]) and post[4] == pytest.approx(0.4)
    assert {(name, kind) for name, kind, *_ in balls} == {("Hips", "sphere"), ("Chest", "sphere")}
    assert body.shapes({}, base) == []


def _standing(turn=None):
    """The joints that say which way a person faces: upright, looking along -y; or turned."""
    at = {"Hips": (0, 0, 0), "Neck1": (0, 0, .45), "Head": (0, -.02, .56), "HeadEnd": (0, -.02, .72),
          "LeftEye": (.03, -.1, .62), "RightEye": (-.03, -.1, .62), "LeftArm": (.18, 0, .42), "RightArm": (-.18, 0, .42),
          "LeftLeg": (.09, 0, -.05), "LeftShin": (.09, 0, -.48), "LeftFoot": (.09, 0, -.88), "LeftToeBase": (.09, -.13, -.93)}
    return {name: (np.eye(3) if turn is None else turn) @ np.array(p, float) for name, p in at.items()}


def _outside(point, parts) -> float:
    """How far a point stands outside the balls (m)."""
    return min(np.linalg.norm(np.asarray(point) - part[2]) - part[3] for part in parts if part[1] == "sphere")


def test_the_shape_has_a_chest_a_chin_and_a_calf_on_the_side_the_person_faces():
    chest, chin, calf, back = (.08, -.15, .32), (0, -.115, .50), (.09, .085, -.62), (0, .20, .32)
    for turn in (np.eye(3), np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]]), np.diag([-1.0, -1.0, 1.0])):
        parts = body.shapes(_standing(turn), np.eye(4))
        assert all(_outside(turn @ np.array(p), parts) < 0.02 for p in (chest, chin, calf))
        assert _outside(turn @ np.array(back), parts) > 0.03


def test_a_part_whose_joints_do_not_say_which_way_it_faces_gets_its_post_alone():
    at = _standing()
    del at["LeftEye"], at["LeftToeBase"], at["RightArm"]
    assert not [name for name, *_ in body.shapes(at, np.eye(4)) if "flesh" in name]


@pytest.fixture(scope="module")
def kin():
    return Kinematics.from_repo(repo_root())


@pytest.fixture(scope="module")
def guard():
    return Guard.from_registrations(None, {"xarm": np.eye(4)}, load_motion(), {"xarm": REST})


class _Seen(body.Watch):
    """A person who lies where `at` says."""

    def __init__(self, at):
        super().__init__()
        self.at = at

    def bones(self, now):
        return self.at


def _executor(kin, guard, at, *, on_person=True):
    ex = ArmExecutor.__new__(ArmExecutor)
    ex.arm, ex.kin, ex.motion, ex.knot_rate, ex._on_person = "xarm", kin, load_motion(), 100.0, on_person
    ex.said = []
    ex.event = lambda kind, text, *a, **k: ex.said.append(text)
    ex.clock = SimpleNamespace(now=lambda: 0.0)
    ex.node = SimpleNamespace(guard=guard, body=_Seen(at), base_from_world=lambda arm, world=None: np.eye(4))
    ex._no_lower, ex._refused = (lambda other, way, floor: True), (lambda other: False)
    return ex


def _over_the_wrist(kin, guard):
    """A straight move, and a person's forearm under the middle of it, clear of both its ends."""
    q_from, q_to = REST.copy(), REST.copy()
    q_to[0] += 1.2
    way = ready.pen_up_joint_move(kin, load_motion(), q_from, q_to, 100.0)
    flange = kin.fk(way.q[len(way.q) // 2])[:3, 3]
    out = flange / np.linalg.norm(flange[:2]) * [1, 1, 0]
    at = {"LeftForeArm": flange - 0.10 * out + [0, 0, 0.05], "LeftHand": flange + 0.12 * out + [0, 0, 0.05]}
    return way, q_from, q_to, at


def test_another_way_is_taken_that_keeps_farther_from_the_person(kin, guard):
    way, q_from, q_to, at = _over_the_wrist(kin, guard)
    ex = _executor(kin, guard, at)
    near = ex._person()
    assert near(way.q) < ex.PERSON_CLEAR_M < near(way.q[:1])
    found = ex._clear_of_person(way, q_from, q_to)
    assert near(found.q) > near(way.q) + ex.PERSON_GAIN_M and np.allclose(found.q[[0, -1]], way.q[[0, -1]], atol=1e-6)
    assert "another way there" in ex.said[0]


def test_a_person_never_stops_a_move(kin, guard):
    """With no better way, the same one: nobody the camera sees is a reason to refuse."""
    way, q_from, q_to, at = _over_the_wrist(kin, guard)
    ex = _executor(kin, guard, at)
    ex._refused = lambda other: True
    assert ex._clear_of_person(way, q_from, q_to) is way and ex.said == []


def test_with_nobody_seen_or_over_a_practice_part_the_way_is_the_straight_one(kin, guard):
    way, q_from, q_to, at = _over_the_wrist(kin, guard)
    for ex in (_executor(kin, guard, {}), _executor(kin, guard, at, on_person=False)):
        assert ex._person() is None and ex._clear_of_person(way, q_from, q_to) is way and ex.said == []


def test_the_guard_measures_the_person_and_refuses_nothing_for_them(kin, guard):
    way, _q_from, _q_to, at = _over_the_wrist(kin, guard)
    before = guard.pose_clearance_m("xarm", way.q[len(way.q) // 2])
    guard.set_person(body.shapes(at, np.eye(4)), "xarm")
    assert guard.person_gap_m("xarm", way.q) < 0.05
    assert guard.pose_clearance_m("xarm", way.q[len(way.q) // 2]) == before
    guard.set_person([], "xarm")
    assert guard.person_gap_m("xarm", way.q) == np.inf


def test_a_heading_with_room_for_the_person_is_asked_for_first_and_one_without_still_does(kin, guard):
    way, _q_from, _q_to, at = _over_the_wrist(kin, guard)
    q = way.q[len(way.q) // 2]
    ex = _executor(kin, guard, at)
    tests = [ok for ok, _least in ex._heading_tests(10.0)]
    alone = [ok for ok, _least in _executor(kin, guard, at, on_person=False)._heading_tests(10.0)]
    assert len(tests) == len(alone) + 2
    assert not tests[0](q) and not tests[1](q)                       # over the forearm: not first ...
    assert [ok(q) for ok in tests[2:]] == [ok(q) for ok in alone]    # ... and then as with nobody there


def test_of_the_headings_it_could_scan_from_only_the_roomier_ones_are_planned(kin, guard):
    """Each is judged by the poses where the look tilts farthest; a full plan takes seconds, and somebody lies there."""
    from tatbot_session import geometry

    base = np.eye(4)
    base[:3, 3] = kin.fk(REST)[:3, 3] * [1, 1, 0] + [0, 0, 0.05]
    fan = {"op": "probe_fan", "id": "f0001", "points_m": [[0.0, 0.0]], "fan_deg": [-20, 20], "rock_deg": [-10, 10]}
    yaws = [(float(yaw), REST) for yaw in np.radians(range(0, 360, 30))]
    stand = ready.solve_ik_seeded(kin, geometry.tool_down_pose(base, [0, 0], 0.0, ready._heading(base, 0.0)), REST)
    wrist = kin.fk(stand)[:3, 3] + [0.09, 0.0, 0.12]          # the person's hand, to one side of the wrist
    ex = _executor(kin, guard, {"LeftForeArm": wrist, "LeftHand": wrist + [0.05, 0.0, 0.05]})
    rows = ex._judged([(fan, *at) for at in yaws], base)
    assert [way[1] for _, _, way in rows] == [yaw for yaw, _ in yaws]
    rooms = {way[1]: room for hard, room, way in rows if not hard}
    assert len({round(room, 3) for room in rooms.values()}) > 1
    planned = []

    def flown(fans, at, _base, _check):
        planned.append(at[0])
        return REST, None, {"complete": True, "person_m": rooms[at[0]]}

    ex._probe_fan_candidates = lambda *_a, **_k: yaws
    ex._probe_heading_at, ex._stand_at_probe_heading = flown, lambda *_a: {"complete": True}
    assert ex._scan_off_person([fan], {"person_m": -1.0}, base, (0.0, REST), None, None, turns=True)
    enough = [yaw for yaw, _ in yaws if rooms.get(yaw, -1.0) >= ex.PERSON_HEADING_M[0]]
    assert planned == [enough[0] if enough else max(rooms, key=rooms.get)]     # as roomy as judged: none after it


def _under_its_ends(kin):
    """A move whose way was planned down through a point 12 cm under both its ends: into the bed beside an arm."""
    q_from, q_to = REST.copy(), REST.copy()
    q_from[0], q_to[0] = -0.5, 0.5
    low = np.array(kin.fk(REST), float)
    low[2, 3] -= 0.12
    via = ready.solve_ik_seeded(kin, low, REST)
    legs = [ready.pen_up_joint_move(kin, load_motion(), a, b, 100.0) for a, b in ((q_from, via), (via, q_to))]
    return transit.concat(legs), q_from, q_to


def _under(way):
    return min(way.tip[0, 2], way.tip[-1, 2]) - way.tip[:, 2].min()


def test_a_way_over_a_person_does_not_go_down_past_its_own_ends(kin, guard):
    way, q_from, q_to = _under_its_ends(kin)
    ex = _executor(kin, guard, {})
    assert _under(way) > 0.10
    found = ex._above_its_ends(way, q_from, q_to)
    assert _under(found) <= ex.DIPS_M and np.allclose(found.q[[0, -1]], way.q[[0, -1]], atol=1e-6)
    assert "under its ends" in ex.said[0]
    # With no other way it goes as it was, and a pen over a practice part is left alone.
    ex._refused = lambda other: True
    assert ex._above_its_ends(way, q_from, q_to) is way
    pen = _executor(kin, guard, {}, on_person=False)
    pen._ultrasound, pen.resource = (lambda resource: False), None
    assert pen._above_its_ends(way, q_from, q_to) is way
