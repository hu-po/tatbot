"""Pen-up transits between far-apart postures go by the tuck (transit.tucked_move), checked against the calibrated
rig's keep-outs (the overhead camera on its boom since 2026-12-18) and its palette as it stood on 2026-12-05/06: its
registration, its station fix, its stencil's page and the joints of three recorded sweeps. A straight move from rest
to a far-branch ready pose pressed the palette's e-stop with the dual-D405 bracket's camera; the hub's parts stand
nearer the tool and pass that palette, so the same palette raised 40 mm (RAISED) stands in for one in their way. The
two other sweeps swung the wrist through the light then on the overhead camera's pole."""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("pinocchio")
coal = pytest.importorskip("coal")
from tatbot_description import arm_model, repo_root  # noqa: E402
from tatbot_description.transforms import rpy_matrix  # noqa: E402
from tatbot_motion import Kinematics, load_motion, station  # noqa: E402
from tatbot_motion.collision import Guard, load_keepouts  # noqa: E402
from tatbot_motion.testing import marker_fitted  # noqa: E402
from tatbot_session import geometry, ready, transit  # noqa: E402

pytestmark = pytest.mark.usefixtures("use_capped_palette")

RIG_SPEC = "config/sim2/rig-scene-obstacles.yaml"
WORLD_FROM_BASE = np.array([[0.676166, 0.293741, -0.675660, -0.327273], [0.428760, -0.902675, 0.036646, -0.165659],
                            [-0.599137, -0.314474, -0.736302, 0.815931], [0.0, 0.0, 0.0, 1.0]])
REST = np.array(arm_model.for_arm("xarm").rest)
# the station fix in the base (the overhead's tag, 2026-12-05): the palette, its e-stop on its edge toward rest
PALETTE = np.array([[-0.987787, 0.155813, 0.0, 0.437172], [-0.155813, -0.987787, 0.0, -0.202965],
                    [0.0, 0.0, 1.0, -0.195669], [0.0, 0.0, 0.0, 1.0]])
# the same palette 40 mm higher: on the recorded far-ready sweep the hub's V8 marker holder, its lowest part on +X,
# passes the palette's tag 18 mm off; this high the tag stands in its way
RAISED = PALETTE.copy()
RAISED[2, 3] += 0.040
# the stencil's page as the overhead placed it, and the far-branch ready pose 60 mm over its centre that the straight
# move from rest was headed for: the recorded joints run along a straight line from rest through the pose the e-stop
# froze, and this pose (the tool square to the page) lies on it, joint 1 2.2 rad from rest's
PAGE = np.array([[-0.171998, -0.984894, -0.020006, 0.426698], [0.984817, -0.172398, 0.020335, 0.095259],
                 [-0.023477, -0.016205, 0.999593, -0.171250], [0.0, 0.0, 0.0, 1.0]])
FROZE = np.array([0.59886, 0.88555, -0.71347, 0.74164, 1.00861, 1.18941, -0.38597])
FAR_READY = np.array([1.665771, 1.859717, -1.354722, 0.914022, 1.927297, 1.562172, 0.289434])
# the earlier run's joints: over the stencil at its end (the elbow dropped) and its first view of the page
DROPPED = np.array([2.557846, -1.667713, -1.897979, 1.319231, 1.391374, -1.259567, -0.976047])
FIRST_VIEW = np.array([2.699079, -1.235652, -2.135840, 1.286177, 1.752387, -0.963965, -0.990280])
# a near-branch ready pose over the same page, the elbow up, which every joint reaches from rest by 1.04 rad at most
NEAR_READY_SEED = np.array([0.49, 0.65, -0.19, 0.85, 0.45, 0.21, -1.85])
MOVING = ("base_link", "tool", "tattoo_needle")   # the guard's skip: the bodies it checks against the keep-outs
WIDE_M = 0.050   # the margin the tucked sweeps keep from the surveyed envelopes and station parts
RATE = 100.0


@pytest.fixture(scope="module")
def kin():
    return Kinematics.from_repo(repo_root())


@pytest.fixture(scope="module")
def rig():
    """The rig's guard: the arm by its registration, the spec's keep-outs in its base."""
    guard = Guard.from_registrations(None, {"xarm": WORLD_FROM_BASE}, load_motion(), {"xarm": REST})
    arm, parts = load_keepouts(repo_root() / RIG_SPEC)
    guard.set_keepouts(parts, arm)
    return guard


@pytest.fixture(scope="module")
def palette(capped_repo):
    """The station's parts by the fix (the e-stop, the palette's camera and tag, the probe, every cap), in the
    guard's world, as a dip places them: merged palette v9's, which was on the rig for the recorded sweeps."""
    urdf, caps = station.palette_files(capped_repo)
    zones = station.parts(PALETTE, station.inkcap_rims(urdf, caps, base_from_palette=PALETTE),
                          urdf)
    parts = station.station_world_parts(zones, WORLD_FROM_BASE, float(PALETTE[2, 3]))
    names = [part[0] for part in parts]
    assert {"palette_camera", "palette_camera_mount"} <= set(names)
    assert sum(name.startswith("inkcap_") for name in names) == 17
    return parts


def _gaps(guard, rows, extra=()) -> dict:
    """{part: its closest approach} of the arm's moving bodies through `rows`, every keep-out and `extra` part."""
    with guard._lock:
        return guard.scene.parts_clearances("xarm", np.asarray(rows), guard._keepouts + list(extra), skip=MOVING,
                                            max_step_rad=0.005)


def _straight(kin, a, b):
    return ready.pen_up_joint_move(kin, load_motion(), a, b, RATE)


def test_the_sweep_joints_are_the_xarms_rolls_but_the_pens_spin(kin):
    assert transit.roll_joints(kin) == [0, 2, 4, 6]
    assert transit.sweep_joints(kin) == [0, 2, 4]
    tucked = transit.tuck(kin, DROPPED)
    assert np.allclose(tucked[[1, 3, 5]], REST[[1, 3, 5]]) and np.allclose(tucked[[0, 2, 4, 6]], DROPPED[[0, 2, 4, 6]])
    assert np.allclose(transit.tuck(kin, DROPPED, 0.5)[[1, 3, 5]], 0.5 * REST[[1, 3, 5]])


@pytest.mark.parametrize("pose,tag_gap", [
    (PALETTE, 0.0184),
    (rpy_matrix([0.4239, -0.2040, -0.19409], [0, 0, -3.0129]), 0.0153),
    (RAISED, -0.0143),
], ids=["original-fix", "later-fix", "raised"])
def test_the_recorded_ready_sweep_lies_on_the_far_ready_pose_and_meets_the_palette_only_raised(kin, tmp_path, pose,
                                                                                               tag_gap):
    """The e-stop froze the arm on the straight line from rest to FAR_READY, where the dual-D405 bracket's camera went
    29 mm into the original e-stop envelope and 41 mm into the later overhead fix's stand-in. The hub carries no camera
    on +X, and its V8 marker holder there, its nearest part, passes the palette's tag 18 and 15 mm off, past the guard's
    10, and the e-stop over 40 mm: the stand-in passes the sweep. Raised 40 mm, the palette's tag takes the holder 14 mm
    into its envelope and the stand-in refuses the sweep. The Pi enclosure keeps 28 mm off the holder."""
    line = FROZE - REST
    s = float(line @ (FAR_READY - REST) / (line @ line))
    assert s == pytest.approx(1.9, abs=0.02) and np.allclose(REST + s * line, FAR_READY, atol=0.04)
    over = PAGE[:3, 2] @ (np.asarray(kin.fk(FAR_READY))[:3, 3] - PAGE[:3, 3])
    assert over == pytest.approx(0.060, abs=1e-3)
    straight = _straight(kin, REST, FAR_READY)
    registration = tmp_path / "registration.json"
    registration.write_text(json.dumps({"world_from_arm_base": WORLD_FROM_BASE.tolist()}))
    fix = station.from_poses("xarm", [pose], "2026-12-08T20:15:00Z", repo_root() / "urdf/merged_palette_v9.urdf",
                             "overhead_tag")
    station.save_guard_fix("xarm", fix)
    with marker_fitted():   # the V8 on the tool port, as these clearances were measured
        rig, text = Guard.from_stack(None, {"arms": ["xarm"], "registration": {"xarm": str(registration)},
                                           "hardware": "real"}, load_motion())
    assert "stand-in" in text
    gaps = _gaps(rig, straight.q, rig._station)
    assert gaps["palette_tag"].raw_m == pytest.approx(tag_gap, abs=0.002)
    assert gaps["palette_tag"].body_a == "xarm/hub_module_0"
    assert gaps["palette_pi_box"].raw_m == pytest.approx(0.0275, abs=0.0002)
    why = rig.refusal("xarm", straight.q)
    if tag_gap < 0.0:
        assert why is not None and "hub_module_0" in why and "from palette_tag" in why
    else:
        assert why is None and gaps["palette_estop"].raw_m > 0.040


@pytest.mark.parametrize("guarded", [True, False], ids=["keepouts", "no_keepouts"])
def test_rest_to_the_far_ready_pose_goes_by_the_rests_fold_wide_of_the_palette(kin, rig, palette, guarded):
    """With the keep-outs loaded or not (the stack's are opt-in), the move turns joint 1 2.2 rad: by the tuck, the
    arm folded as it parks while it turns, over 40 mm off the camera allowance and 180 mm off the e-stop."""
    clearance = rig.refusal if guarded else None
    way = transit.tucked_move(kin, load_motion(), REST, FAR_READY, RATE, clearance=clearance, arm="xarm")
    assert way.info["tuck_share"] == 1.0 and "turns 2.22 rad" in way.info["why"]
    assert np.allclose(way.q[0], REST) and np.allclose(way.q[-1], FAR_READY)
    gaps = _gaps(rig, way.q, palette)
    _check_tuck_gaps(gaps, .040)
    assert gaps["palette_estop"].raw_m > 0.18
    assert rig.refusal("xarm", way.q) is None


def _check_tuck_gaps(gaps, mount_min):
    assert min(g.raw_m for k, g in gaps.items() if not k.startswith("overhead/")) > WIDE_M
    assert min(g.raw_m for k, g in gaps.items() if k.startswith("overhead/")) > mount_min


@pytest.mark.parametrize("ends", [(DROPPED, REST), (REST, FIRST_VIEW)], ids=["back", "out"])
def test_the_recorded_sweeps_onto_another_branch_go_by_the_tuck(kin, rig, palette, ends):
    """The straight outbound swing enters the light allowance. The tucked route clears both ways."""
    straight = _straight(kin, *ends)
    if ends[0] is REST:
        assert "overhead/panel_back" in rig.refusal("xarm", straight.q)
    else:
        assert rig.refusal("xarm", straight.q) is None
    way = transit.tucked_move(kin, load_motion(), *ends, RATE, clearance=rig.refusal, arm="xarm")
    assert way.info["tuck_share"] == 1.0 and "another IK branch" in way.info["why"]
    gaps = _gaps(rig, way.q, palette)
    _check_tuck_gaps(gaps, .048 if ends[0] is REST else WIDE_M)
    assert rig.refusal("xarm", way.q) is None
    assert way.t[-1] < 2.0 * straight.t[-1]


def test_a_near_ready_move_from_rest_goes_straight_at_no_cost(kin, rig, palette):
    """The elbow-up ready pose over the same page (+Y of rest, joint 1 turning 1.04 rad): straight, the very move it
    always was, the elbow over 50 mm off both the housing and the new hardware allowances."""
    tcp = np.eye(4)
    tcp[:3, 0] = PAGE[:3, 0]
    near = ready.solve_ik_seeded(kin, geometry.tool_down_pose(PAGE, [0.0, 0.0], 0.060, tcp), NEAR_READY_SEED)
    assert float(np.max(np.abs(near - REST)[[0, 2, 4]])) < transit.REST_SWING_RAD
    straight = _straight(kin, REST, near)
    way = transit.tucked_move(kin, load_motion(), REST, near, RATE, clearance=rig.refusal, arm="xarm")
    assert "tucked" not in way.info and "untucked" not in way.info
    assert way.t[-1] == straight.t[-1] and np.array_equal(way.q, straight.q)
    gaps = _gaps(rig, way.q, palette)
    assert gaps.pop("d555_housing").raw_m > 0.05
    assert min(g.raw_m for k, g in gaps.items() if k.startswith("overhead/")) > 0.05
    assert min(g.raw_m for k, g in gaps.items() if not k.startswith("overhead/")) > 0.1


def test_the_pens_own_spin_never_tucks(kin):
    """Joint 7 turning 3 rad, from rest or anywhere, sweeps nothing: straight."""
    for start in (REST, DROPPED):
        spun = start.copy()
        spun[6] += -3.0 if spun[6] > 0 else 3.0
        assert transit.needs_tuck(kin, start, spun) is None
        way = transit.tucked_move(kin, load_motion(), start, spun, RATE)
        assert "tucked" not in way.info


def test_out_of_rest_the_tuck_starts_nearer(kin):
    """1.5 rad of joint 1 out of rest (over the palette) tucks; the same 1.5 rad elsewhere does not, 1.8 does."""
    out = REST.copy()
    out[0] += 1.55
    assert "out of or into rest" in transit.needs_tuck(kin, REST, out)
    assert "out of or into rest" in transit.needs_tuck(kin, out, REST)
    away = np.array([0.3, 0.6, 0.0, 0.9, 0.0, 0.3, 0.0])
    turned = away.copy()
    turned[0] += 1.55
    assert transit.needs_tuck(kin, away, turned) is None
    turned[0] = away[0] + 1.85
    assert "another IK branch" in transit.needs_tuck(kin, away, turned)


def test_a_near_move_the_guard_refuses_goes_by_the_tuck(kin):
    """A near move (no sweep joint over 1 rad) whose straight way the guard refuses is tried by the tuck."""
    motion = load_motion()
    a = np.array([0.3, 0.6, 0.0, 0.9, 0.0, 0.3, 0.0])
    b = a + [0.8, -0.2, 0.3, 0.1, -0.4, 0.2, 0.5]
    straight = _straight(kin, a, b)

    def refuse_straight(arm, rows):
        return "the keep-out" if len(rows) == len(straight.q) and np.allclose(rows, straight.q) else None

    way = transit.tucked_move(kin, motion, a, b, RATE, clearance=refuse_straight, arm="xarm")
    assert way.info["tuck_share"] == 1.0 and way.info["why"] == "the straight move is refused: the keep-out"
    assert np.allclose(way.q[-1], b)
    assert "tucked" not in transit.tucked_move(kin, motion, a, b, RATE).info   # no guard: straight


def test_with_no_tuck_passing_the_straight_move_goes_to_the_guard(kin):
    motion = load_motion()
    asked = []

    def refuse(arm, rows):
        asked.append(arm)
        return "no"

    way = transit.tucked_move(kin, motion, REST, FAR_READY, RATE, clearance=refuse, arm="xarm")
    assert asked == ["xarm"] * len(transit.FOLDS)   # far: the straight move is not asked first
    assert "tucked" not in way.info and "turns 2.22 rad" in way.info["untucked"]
    assert np.array_equal(way.q, _straight(kin, REST, FAR_READY).q)


def test_a_tucked_way_the_executor_does_not_accept_is_not_taken(kin, rig):
    seen = []

    def higher(way, straight):
        seen.append(way.info.get("tucked"))
        return False

    way = transit.tucked_move(kin, load_motion(), DROPPED, REST, RATE, clearance=rig.refusal, arm="xarm",
                              accept=higher)
    assert len(seen) == len(transit.FOLDS) and "tucked" not in way.info


@pytest.mark.parametrize("ends", ["rest", "rest_nudged", "half_tuck"])
def test_a_move_that_starts_folded_at_its_goal_falls_back_to_the_straight_move(kin, ends):
    """A move from rest to rest (or within 1e-6 rad of it, or from a tuck to itself) has no leg to fold through:
    with the guard refusing it, the straight move goes back to the guard, as for every move no tuck passes."""
    start = {"rest": REST, "rest_nudged": REST, "half_tuck": transit.tuck(kin, REST, 0.5)}[ends]
    goal = start + (5e-7 if ends == "rest_nudged" else 0.0)
    way = transit.tucked_move(kin, load_motion(), start, goal, RATE, clearance=lambda arm, rows: "refused",
                              arm="xarm")
    assert "tucked" not in way.info and "the straight move is refused: refused" in way.info["untucked"]
    assert np.allclose(way.q[-1], goal)
    with pytest.raises(ValueError, match="no legs"):
        transit.concat([])


# a hold over a raised page (its centre 80 mm over the base, the pen 60 mm over it, square to it and turned a
# quarter), on the far branch DROPPED's elbow took: the tip 36 mm over rest's, joint 1 3.1 rad from rest's
RAISED_FAR = np.array([2.528546, -1.306324, -1.427481, 1.359505, 1.840748, -1.659619, 1.035101])


def _executor_stand_in(kin):
    """What ArmExecutor's retreats from a retracted hold read of the executor: its kinematics, joints, guard,
    and retreat limits/fractions."""
    from types import SimpleNamespace

    from tatbot_session.executor import ArmExecutor

    io = SimpleNamespace(seed=lambda: RAISED_FAR.copy(), clearance=None)
    keep = {name: getattr(ArmExecutor, name)
            for name in ("REST_RAD", "CLEAR_REST_LIFT_M", "CLEAR_SWING_MIN_R_M", "_BASE_SWING_FRACTIONS")}
    ex = SimpleNamespace(kin=kin, io=io, motion=load_motion(), knot_rate=RATE, arm="xarm", **keep)
    return ArmExecutor, ex


def test_a_raised_far_branch_retreat_is_blocked_by_the_camera_and_light(kin, rig, palette):
    """The old hold already intersects the housing. A base swing deepens the RGB window overlap."""
    ex_cls, ex = _executor_stand_in(kin)
    rest_pose = np.asarray(kin.fk(REST), float)
    tip_z = float(np.asarray(kin.fk(RAISED_FAR))[2, 3])
    assert tip_z - float(rest_pose[2, 3]) == pytest.approx(0.036, abs=0.001)
    target = rest_pose.copy()
    target[2, 3] = tip_z
    raised_rest = ready.solve_ik_seeded(kin, target, REST)
    straight = _straight(kin, RAISED_FAR, raised_rest)
    assert float(np.min(straight.tip[:, 2] - straight.tip[0, 2])) >= -1e-6
    held = _gaps(rig, RAISED_FAR[None, :])["d555_housing"]
    assert held.body_a == "xarm/link6_0" and held.raw_m == pytest.approx(-0.048, abs=0.002)
    assert "overhead/panel_diffuser" in rig.refusal("xarm", straight.q)
    assert "another IK branch" in transit.needs_tuck(kin, RAISED_FAR, raised_rest)

    assert ex_cls._elevated_rest_move(ex, REST, tip_z) == (None, 0.0)
    swung, _ = ex_cls._base_swing_move(ex, REST)
    assert np.allclose(swung.q[:, 1:], RAISED_FAR[1:])
    assert float(np.max(np.abs(swung.tip[:, 2] - tip_z))) < 2e-3
    assert "overhead/d555_rgb" in rig.refusal("xarm", swung.q)
    assert "overhead/d555_body" in rig.refusal("xarm", swung.q[::-1])
    ex.io.clearance = rig.refusal
    assert ex_cls._base_swing_move(ex, REST) == (None, 0.0)
    gaps = _gaps(rig, swung.q, palette)
    assert gaps.pop("d555_housing").raw_m == pytest.approx(held.raw_m)
    assert min(g.raw_m for k, g in gaps.items() if not k.startswith("overhead/")) > 0.1
