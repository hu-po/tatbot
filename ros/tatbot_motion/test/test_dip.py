"""Palette dips with the real URDF and CLIK: the cap from the current assets, the tool as a body of revolution, the
dwell over the declared ink, and every phase planned and checked at its control ticks."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tatbot_motion import Kinematics, load_motion
from tatbot_motion import plan as pplan
from tatbot_motion.dip import (
    Cap,
    Dip,
    Tool,
    check_tick,
    plan_approach,
    plan_axial,
    plan_return,
    read_cap,
    return_miss,
)

REPO = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.usefixtures("use_capped_palette")
DOWN = np.diag([1.0, -1.0, -1.0])   # a tcp pointing down the base's -z


def settings(**changes):
    return {'above_ink_m': .0005, 'dwell_s': .4, 'hover_m': .004, 'speed_m_s': .01, 'wall_margin_m': .0015,
            'mm_per_dip': 40.0, **changes}


def cone():
    """A cartridge-like body: 16 mm across far up, tapering to a 1.25 mm end."""
    return Tool.from_profile([[-.01, .016], [.038, .016], [.073, .00125]])


def make_dip(*, cap=None, tool=None, level=.006, rotation=DOWN, **changes):
    cap = cap or Cap('inkcap_large_1', np.eye(4), .0005, .014, .007)
    return Dip(cap, tool or cone(), settings(**changes.pop('recipe', {})), level, rotation, **changes)


@pytest.mark.parametrize('mutation', ['parent', 'moving', 'duplicate'])
def test_cap_does_not_ignore_a_changed_urdf_joint(tmp_path, mutation):
    import xml.etree.ElementTree as ET

    (tmp_path / 'urdf').mkdir()
    (tmp_path / 'config').mkdir()
    for rel in ('config/palette.yaml', 'config/palette_geometry.json', 'config/workspace.yaml'):
        (tmp_path / rel).write_bytes((REPO / rel).read_bytes())
    (tmp_path / 'config/tools').symlink_to(REPO / 'config/tools')   # the fitted tool, whose palette is the ink one
    root = ET.parse(REPO / 'urdf/merged_palette_v9.urdf').getroot()
    joint = next(j for j in root.iter('joint') if j.find('child').get('link') == 'inkcap_medium_1')
    if mutation == 'parent':
        joint.find('parent').set('link', 'palette_camera')
    elif mutation == 'moving':
        joint.set('type', 'revolute')
    else:
        root.append(copy.deepcopy(joint))
    ET.ElementTree(root).write(tmp_path / 'urdf/merged_palette_v9.urdf')
    with pytest.raises(ValueError, match='fixed directly|exactly one'):
        read_cap(tmp_path, 'inkcap_medium_1', np.eye(4))


def test_the_tool_is_measured_up_from_its_end():
    tool = cone()
    assert tool.heights[0] == 0 and tool.radius_at(0) == pytest.approx(.00125)
    assert tool.radius_at(.035) == pytest.approx(.016) and tool.widest(.002) == pytest.approx(tool.radius_at(.002))
    pose = np.eye(4)
    pose[:3, :3] = DOWN
    pose[2, 3] = .05
    assert tool.lowest(pose) == pytest.approx(.05)   # pointing down, its end is lowest
    pose[:3, :3] = Rotation.from_rotvec([math.radians(30), 0, 0]).as_matrix() @ DOWN
    assert tool.lowest(pose) < .05                   # tilted, a wider ring hangs lower than the end
    with pytest.raises(ValueError, match='increasing'):
        Tool.from_profile([[.02, .01], [.01, .001]])


def test_the_dwell_holds_the_tools_end_just_over_the_declared_ink():
    dip = make_dip(level=.006)
    assert dip.dwell_height_m == pytest.approx(.0005 + .006 + .0005)
    assert dip.local(dip.dwell) == pytest.approx((dip.dwell_height_m, 0.0))
    assert dip.local(dip.hover) == pytest.approx((.014 + .004, 0.0))
    np.testing.assert_allclose(dip.dwell[:3, 2], [0, 0, -1], atol=1e-12)   # down the cap's axis
    assert dip.in_cap(dip.dwell) and not dip.in_cap(dip.hover)
    # the cone 7.5 mm into a 14 mm bore: its radius there plus the wall margin leaves the rest
    assert dip.slack_m == pytest.approx(.007 - float(dip.tool.radius_at(.014 - dip.dwell_height_m)) - .0015)


def test_a_tilted_cap_turns_the_tool_down_its_own_axis():
    support = np.eye(4)
    support[:3, :3] = Rotation.from_rotvec([.1, 0, 0]).as_matrix()
    dip = make_dip(cap=Cap('inkcap_large_1', support, .0005, .014, .007))
    np.testing.assert_allclose(dip.dwell[:3, 2], -support[:3, 2], atol=1e-12)


@pytest.mark.parametrize(('changes', 'message'), [
    ({'level': 0.0}, 'over the inner floor'),
    ({'level': .0136}, 'over the inner floor'),
    ({'cap': Cap('inkcap_small_1', np.eye(4), .0005, .010, .0035), 'level': .002}, 'bore beyond its wall margin'),
    ({'recipe': {'above_ink_m': -.001}}, 'nonnegative'),
    ({'reach_m': .0004}, 'never touch it'),
    ({'reach_m': .009, 'level': .002}, "fill it deeper"),
])
def test_a_dip_that_cannot_work_is_refused_before_anything_moves(changes, message):
    with pytest.raises(ValueError, match=message):
        make_dip(**changes)


def test_the_3rl_nozzle_fits_every_cap_size_filled_well(capped_repo):
    import sys

    sys.path.insert(0, str(REPO / 'scripts' / 'lib'))
    import tool_spec
    from tatbot_contracts.dip import resolve_dip

    sheet = tool_spec.load_tool('lutin-3rl-bugpin', REPO)
    tool, recipe = Tool.from_profile(sheet.profile), resolve_dip(sheet.raw['dip'], 'nighthawk_black')
    slack = []
    for slot in ('inkcap_large_1', 'inkcap_medium_1', 'inkcap_small_1'):
        cap = read_cap(capped_repo, slot, np.eye(4))
        for level in (.0005, .7 * (cap.rim_m - cap.inner_floor_m)):   # nearly empty, and filled well
            slack.append(Dip(cap, tool, recipe, level, DOWN).slack_m)
    assert min(slack) > 0.0005
    assert slack[0] > slack[2] > slack[4]   # the small cap leaves the least room


@pytest.fixture(scope='module')
def kin():
    return Kinematics.from_repo(arm='xarm')


@pytest.fixture(scope='module')
def motion():
    return load_motion()


@pytest.fixture
def reachable(kin):
    """A cap the xArm can reach, a page beside it, and a start pose 1 mm above the page."""
    support = np.eye(4)
    support[:3, 3] = [.39, -.14, .11]
    q0 = np.array(kin.arm_model.rest)
    dip = make_dip(cap=Cap('inkcap_large_1', support, .0005, .014, .007), rotation=kin.fk(q0)[:3, :3])
    start = dip.hover.copy()
    start[:3, :3] = Rotation.from_rotvec([.12, .2, -.1]).as_matrix() @ start[:3, :3]
    start[:3, 3] = [.40, .0, .16]
    page = start.copy()
    page[:3, :3] = start[:3, :3] @ DOWN
    page[:3, 3] -= .001 * page[:3, 2]
    return dip, kin.solve(start, q0), page


def geometry_angle(a, b):   # the rotation between two poses (rad)
    r = np.asarray(a)[:3, :3].T @ np.asarray(b)[:3, :3]
    return float(np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)))


def run(dip, plan, *, check=None):
    stages = []

    def seen(stage, rows):
        stages.append((stage, np.array(rows)))
        if check:
            check(stage, rows)

    return plan(seen), stages


def test_approach_lifts_rises_crosses_turning_and_comes_down_the_axis(kin, motion, reachable):
    dip, seed, page = reachable
    top = .145
    traj, stages = run(dip, lambda check: plan_approach(dip, q_seed=seed, kin=kin, motion=motion, base_from_page=page,
                                                        station_top_m=top, check=check))
    assert [stage for stage, _ in stages] == ['page_lift', 'rise', 'transit', 'hover']
    assert list(traj.info['stages_s']) == [s for s, _ in stages] and traj.info['dip_phase'] == 'approach'
    assert np.isnan(traj.arc_m).all() and not (traj.phase == pplan.PHASE_DRAW).any()
    poses = {stage: [kin.fk(q) for q in rows] for stage, rows in stages}
    lift = poses['page_lift']
    assert page[:3, 2] @ (lift[-1][:3, 3] - page[:3, 3]) >= motion['approach']['standoff_m'] - 1e-4
    # nothing turns or crosses until the whole tool is over the station: the crossing turns to the dip's attitude
    assert min(dip.tool.lowest(p) for p in poses['transit']) > top
    assert geometry_angle(poses['rise'][-1], poses['transit'][0]) < 1e-3
    assert geometry_angle(poses['transit'][-1], dip.hover) < 1e-3
    end = kin.fk(traj.q[-1])
    assert dip.local(end)[1] < 1e-3 and dip.local(end)[0] == pytest.approx(dip.hover_height_m, abs=1e-3)
    np.testing.assert_allclose(traj.info['return_tcp'], lift[-1], atol=2e-3)


@pytest.fixture
def s1_hold(motion, capped_repo):
    """The measured gauge hold, palette and first stroke of a four-stroke S1 dry-dip program."""
    import tool_spec
    from tatbot_description.transforms import rpy_matrix
    from tatbot_motion import station

    seed = np.array([1.059802, -.468886, -1.068028, .517726, -.628468, .920227, -1.8516])
    page = rpy_matrix([.319426, -.016369, .028565], [.05277, .08748, 1.55938])
    palette = rpy_matrix([.246536, .174253, .011140], [0., 0., 1.97093])
    cap = read_cap(capped_repo, 'inkcap_small_1', palette)
    urdf = station.fitted_palette_urdf(capped_repo)
    parts = station.parts(palette, palette_urdf=urdf)
    top = max(centre[2] + (0. if post else radius) for _, centre, radius, post in parts)
    rotation = Rotation.from_euler('z', -30, degrees=True).as_matrix() @ DOWN
    tool = Tool.from_profile(tool_spec.load_tool('lutin-3rl-bugpin', REPO).profile)
    dip = make_dip(cap=cap, tool=tool, rotation=rotation, recipe={'hover_m': .008})
    op = {'id': 's0002', 'op': 'stroke', 'points_m': [[-.010, -.004], [-.010, .002]]}
    pen = {**motion['pen'], 'mode': 'hover', 'hover': {**motion['pen']['hover'], 'height_m': .008}}
    motion = {**motion, 'pen': pen}
    return seed, page, dip, top, op, motion


@pytest.mark.parametrize('planner', ['hover', 'stroke', 'travel'])
def test_page_plans_from_s1_gauge_hold(kin, s1_hold, planner):
    seed, page, _, _, op, motion = s1_hold
    args = {'q_seed': seed, 'kin': kin, 'motion': motion}
    if planner == 'travel':
        target = kin.fk(seed)
        target[2, 3] += .005
        traj = pplan.plan_travel(base_from_tcp=target, **args)
    elif planner == 'stroke':
        traj = pplan.plan_op(op, base_from_page=page, speed_m_s=.0035, **args)
    else:
        traj = pplan.plan_hover(op, base_from_page=page, **args)
    assert traj.duration_s > 0


def test_two_s1_dry_dips_with_the_intervening_page_stroke(kin, s1_hold):
    seed, page, dip, top, op, motion = s1_hold
    args = {'kin': kin, 'motion': motion}
    margin = motion['clik']['joint_limit_margin_rad']

    def guarded(stage, rows):
        assert np.all(rows >= kin.lower + margin) and np.all(rows <= kin.upper - margin)

    def round_trip(start):
        approach = plan_approach(dip, q_seed=start, base_from_page=page, station_top_m=top, check=guarded, **args)
        standoff = np.asarray(approach.info['return_tcp'])
        back = plan_return(dip, q_seed=approach.q[-1], return_tcp=standoff, station_top_m=top, check=guarded, **args)
        for traj, target in ((approach, dip.hover), (back, standoff)):
            end = kin.fk(traj.q[-1])
            assert np.linalg.norm(end[:3, 3] - target[:3, 3]) < motion['clik']['max_model_error_m']
            assert geometry_angle(end, target) < motion['clik']['max_orientation_error_rad']
        return back.q[-1]

    first_return = round_trip(seed)
    target = kin.fk(first_return)
    target[2, 3] += .005
    pplan.plan_travel(base_from_tcp=target, q_seed=first_return, **args)
    pplan.plan_op(op, base_from_page=page, q_seed=first_return, speed_m_s=.0035, **args)
    hover = pplan.plan_hover(op, base_from_page=page, q_seed=first_return, **args)
    stroke = pplan.plan_op(op, base_from_page=page, q_seed=hover.q[-1], speed_m_s=.0035, **args)
    round_trip(stroke.q[-1])


@pytest.mark.parametrize('via', [None, (0., 0.)])
def test_s1_unreachable_touch_heading(kin, s1_hold, via):
    from tatbot_motion.clik import JointLimitError

    seed, page, dip, top, _, motion = s1_hold
    reversed_dip = make_dip(cap=dip.cap, tool=dip.tool, rotation=np.diag([-1., 1., -1.]), recipe={'hover_m': .008})
    with pytest.raises(JointLimitError, match='joint7 reaches its guarded limit'):
        plan_approach(reversed_dip, q_seed=seed, base_from_page=page, via_xy=via, station_top_m=top,
                      kin=kin, motion=motion, check=lambda *_: None)


def test_the_drop_onto_the_cap_keeps_to_its_own_speed(kin, motion, reachable):
    """2026-10-25: the drop down the cap's axis to the hover came at travel speed (120 mm/s) and its stop 8 mm over the
    rim rang +-1.2 mm; approach.cap_drop_m_s bounds that leg alone."""
    dip, seed, page = reachable

    def drop(cap):
        approach = {k: v for k, v in motion['approach'].items() if k != 'cap_drop_m_s'}
        m = {**motion, 'approach': approach if cap is None else {**approach, 'cap_drop_m_s': cap}}
        _, stages = run(dip, lambda check: plan_approach(dip, q_seed=seed, kin=kin, motion=m, base_from_page=page,
                                                         station_top_m=.145, check=check))
        legs = {stage: np.array([kin.fk(q)[:3, 3] for q in rows]) for stage, rows in stages}
        speed = {s: np.max(np.linalg.norm(np.diff(p, axis=0), axis=1)) * motion['control_rate_hz'] for s, p in legs.items()}
        return np.linalg.norm(legs['hover'][-1] - legs['hover'][0]), speed
    length, free = drop(None)
    _, capped = drop(0.02)
    assert length > 0.01 and capped['hover'] <= 0.02 * 1.05 < free['hover']
    assert capped['transit'] == pytest.approx(free['transit'], rel=0.05)


def test_an_approach_via_a_page_point_goes_there_along_the_standoff_and_returns_there(kin, motion, reachable):
    """From a stroke's end at a corner of the silicone tile joint 3 met its limit on the way to the cap (2026-10-25):
    via_xy takes the pen along the standoff to over a page point first, and the return comes back there."""
    dip, seed, page = reachable
    traj, stages = run(dip, lambda check: plan_approach(dip, q_seed=seed, kin=kin, motion=motion, base_from_page=page,
                                                        station_top_m=.145, check=check, via_xy=(-0.01, 0.02)))
    assert [stage for stage, _ in stages] == ['page_lift', 'inward', 'rise', 'transit', 'hover']
    there = kin.fk(stages[1][1][-1])
    local = np.linalg.inv(page) @ np.append(there[:3, 3], 1.0)
    np.testing.assert_allclose(local[:3], [-0.01, 0.02, motion['approach']['standoff_m']], atol=1e-3)
    np.testing.assert_allclose(np.asarray(traj.info['return_tcp'])[:3, 3], there[:3, 3], atol=1e-3)


def test_the_axial_phases_go_down_and_up_the_axis(kin, motion, reachable):
    dip, _, _ = reachable
    seed = kin.solve(dip.hover, np.array(kin.arm_model.rest))
    for phase, feedback in (('descend', pplan.PHASE_DESCEND), ('dwell', pplan.PHASE_SETTLE),
                            ('retract', pplan.PHASE_LIFT)):
        traj, stages = run(dip, lambda check, p=phase, q=seed: plan_axial(dip, p, q_seed=q, kin=kin, motion=motion,
                                                                          check=check))
        assert set(traj.phase) == {feedback} and traj.info['dip_phase'] == phase
        positions = np.array([kin.fk(q)[:3, 3] for q in traj.q])
        np.testing.assert_allclose((positions - positions[0])[:, :2], 0, atol=motion['clik']['max_model_error_m'])
        assert sum(len(rows) - 1 for _, rows in stages) + 1 == traj.info['samples'] > len(traj.q)
        seed = traj.q[-1]
        if phase == 'descend':
            assert dip.local(kin.fk(seed))[0] == pytest.approx(dip.dwell_height_m, abs=2e-4)
        if phase == 'dwell':
            assert traj.duration_s >= dip.settings['dwell_s']
    assert dip.local(kin.fk(seed))[0] == pytest.approx(dip.hover_height_m, abs=2e-4)


def test_a_drain_rises_the_axis_to_over_the_rim_and_holds_there(kin, motion, reachable):
    """After the dwell a draining dip rises until its end stands drain_above_rim_m over the rim and holds drain_s,
    on the axis throughout; a dip without a drain_s has no such phase."""
    plain, _, _ = reachable
    with pytest.raises(ValueError, match='no drain_s'):
        plan_axial(plain, 'drain', q_seed=kin.solve(plain.dwell, np.array(kin.arm_model.rest)), kin=kin,
                   motion=motion)
    dip = Dip(plain.cap, plain.tool, {**plain.settings, 'drain_s': 1.2, 'drain_above_rim_m': .003},
              plain.dwell_height_m - plain.cap.inner_floor_m - plain.settings['above_ink_m'], plain.rotation)
    assert dip.dwell_height_m == pytest.approx(plain.dwell_height_m)
    assert dip.drain_height_m == pytest.approx(dip.cap.rim_m + .003) and dip.drain_s == 1.2
    seed = kin.solve(dip.dwell, np.array(kin.arm_model.rest))
    traj, stages = run(dip, lambda check: plan_axial(dip, 'drain', q_seed=seed, kin=kin, motion=motion, check=check))
    assert [name for name, _ in stages] == ['drain_rise', 'drain'] and traj.info['dip_phase'] == 'drain'
    assert list(dict.fromkeys(traj.phase.tolist())) == [pplan.PHASE_LIFT, pplan.PHASE_SETTLE]
    rise_s, end_s = traj.info['stages_s']['drain_rise'], traj.info['stages_s']['drain']
    assert end_s - rise_s == pytest.approx(1.2, abs=2 * motion['dt_s'] if 'dt_s' in motion else .05)
    heights = np.array([dip.local(kin.fk(q)) for q in traj.q])
    assert heights[-1, 0] == pytest.approx(dip.drain_height_m, abs=2e-4)
    assert (np.diff(heights[:, 0]) > -1e-5).all() and heights[:, 1].max() < motion['clik']['max_model_error_m'] + 1e-4
    held = heights[traj.t >= rise_s + 1e-9, 0]
    np.testing.assert_allclose(held, dip.drain_height_m, atol=2e-4)
    up = plan_axial(dip, 'retract', q_seed=traj.q[-1], kin=kin, motion=motion)
    assert dip.local(kin.fk(up.q[-1]))[0] == pytest.approx(dip.hover_height_m, abs=2e-4)


def test_an_interrupted_descent_retracts_along_the_axis_and_cannot_dwell(kin, motion, reachable):
    dip, _, _ = reachable
    seed = kin.solve(dip.hover, np.array(kin.arm_model.rest))
    down = plan_axial(dip, 'descend', q_seed=seed, kin=kin, motion=motion)
    stopped = down.q[len(down.q) * 3 // 4]
    with pytest.raises(ValueError, match='from its dwell height'):
        plan_axial(dip, 'dwell', q_seed=stopped, kin=kin, motion=motion)
    up = plan_axial(dip, 'retract', q_seed=stopped, kin=kin, motion=motion)
    np.testing.assert_allclose(kin.fk(up.q[-1])[:2, 3], kin.fk(stopped)[:2, 3], atol=motion['clik']['max_model_error_m'])
    assert not dip.in_cap(kin.fk(up.q[-1]))


def test_the_return_leaves_up_the_axis_and_restores_the_page_standoff(kin, motion, reachable):
    dip, seed, page = reachable
    entered = plan_approach(dip, q_seed=seed, kin=kin, motion=motion, base_from_page=page, station_top_m=.145,
                            check=lambda *a: None)
    target = np.asarray(entered.info['return_tcp'])
    traj, stages = run(dip, lambda check: plan_return(dip, q_seed=entered.q[-1], kin=kin, motion=motion,
                                                      return_tcp=target, station_top_m=.145, check=check))
    assert [stage for stage, _ in stages] == ['cap_exit', 'transit', 'page_return']
    turned = kin.fk(stages[1][1][-1])   # the crossing ends over the page at its attitude, at the safe height
    assert geometry_angle(turned, target) < 1e-3 and min(dip.tool.lowest(kin.fk(q)) for q in stages[1][1]) > .035
    first = kin.fk(entered.q[-1])
    for q in stages[0][1]:
        pose = kin.fk(q)
        assert dip.local(pose)[1] < dip.local(first)[1] + motion['clik']['max_model_error_m']
    assert return_miss(kin.fk(traj.q[-1]), target) is None
    assert traj.info['return_tcp'] == target.tolist()


@pytest.mark.parametrize(('shift_m', 'turn_rad', 'missed'), [
    (.0019, .0, False), (.0021, .0, True), (.0, .0095, False), (.0, .0105, True),
    (.00166, .0052, False),   # the second miss that ended a tattoo (2026-10-20): within twice the old bounds
])
def test_a_return_is_judged_against_twice_the_stroke_join_and_the_clik_bound(shift_m, turn_rad, missed):
    target = np.eye(4)
    target[:3, :3] = DOWN
    pose = target.copy()
    pose[:3, 3] += [shift_m, 0, 0]
    pose[:3, :3] = DOWN @ Rotation.from_rotvec([0, 0, turn_rad]).as_matrix()
    assert (return_miss(pose, target) is not None) is missed


def test_ticks_off_the_axis_under_the_dwell_or_low_over_the_station_are_faults(reachable):
    dip, _, _ = reachable
    off = dip.dwell.copy()
    off[:3, 3] += [dip.slack_m + .0002, 0, 0]
    with pytest.raises(ValueError, match="off the cap's axis"):
        check_tick(dip, 'dwell', off, .035)
    check_tick(dip, 'cap_exit', off, .035)   # leaving rises from wherever the tool is
    low = dip.dwell.copy()
    low[:3, 3] -= dip.cap.axis * .0015
    with pytest.raises(ValueError, match='under its dwell height'):
        check_tick(dip, 'descend', low, .035)
    settled = dip.dwell.copy()
    settled[:3, 3] -= dip.cap.axis * .0006   # the arm settles a little into its dwell: going in and leaving pass
    check_tick(dip, 'dwell', settled, .035)
    check_tick(dip, 'retract', low, .035)   # leaving starts wherever the dwell left the tool
    floor = dip.at(dip.cap.inner_floor_m + .0002)
    with pytest.raises(ValueError, match="cap's floor"):
        check_tick(dip, 'retract', floor, .035)
    with pytest.raises(ValueError, match="station's top"):
        check_tick(dip, 'transit', dip.hover, dip.hover[2, 3])
    check_tick(dip, 'dwell', dip.dwell, .035)


def test_a_refused_check_or_an_unworkable_cap_never_reaches_the_controller(kin, motion, reachable, monkeypatch):
    dip, seed, page = reachable
    published = []
    monkeypatch.setattr(pplan, 'to_knots', lambda *a: published.append(a))

    def refuse(stage, rows):
        raise RuntimeError('the station refused the approach')

    with pytest.raises(RuntimeError, match='station refused'):
        plan_approach(dip, q_seed=seed, kin=kin, motion=motion, base_from_page=page, station_top_m=.145, check=refuse)
    with pytest.raises(ValueError, match='finite station top'):
        plan_approach(dip, q_seed=seed, kin=kin, motion=motion, base_from_page=page, station_top_m=math.nan,
                      check=lambda *a: None)
    support = dip.cap.base_from_cap.copy()
    support[:3, :3] = np.diag([1., -1., -1.])
    upside_down = make_dip(cap=Cap('inkcap_large_1', support, .0005, .014, .007))
    with pytest.raises(ValueError, match='upward cap axis'):
        plan_approach(upside_down, q_seed=seed, kin=kin, motion=motion, base_from_page=page, station_top_m=.145,
                      check=lambda *a: None)
    assert not published


def test_a_travel_the_clik_cannot_track_is_planned_again_slower(kin, motion, reachable, monkeypatch):
    from tatbot_motion import dip as dips
    from tatbot_motion.clik import PlanError

    dip, seed, page = reachable
    real, speeds = pplan._solve, []

    def lagging(build, *args, **kwargs):
        legs = build({})
        speeds.append(float(np.linalg.norm(np.diff(legs[1].p, axis=0), axis=1).max()))
        if len(speeds) == 1:
            raise PlanError('the tip trails its reference by 1.51 mm at t=5.30 s')
        return real(build, *args, **kwargs)

    monkeypatch.setattr(pplan, '_solve', lagging)
    plan_approach(dip, q_seed=seed, kin=kin, motion=motion, base_from_page=page, station_top_m=.145, check=lambda *a: None)
    assert len(speeds) == 2 and speeds[1] < 0.6 * speeds[0]
    monkeypatch.setattr(pplan, '_solve', lambda *a, **k: (_ for _ in ()).throw(PlanError('joint 3 reaches its limit')))
    with pytest.raises(PlanError, match='limit'):   # only a lagging tip is worth a slower try
        dips.plan_axial(dip, 'descend', q_seed=seed, kin=kin, motion=motion)


def test_a_cap_filled_nearly_to_its_rim_is_dipped_just_under_the_rim():
    """2026-10-13: caps declared 8.5 mm deep in 9.5 refused the 11RL's dip; a full cap must not prevent drawing."""
    from tatbot_motion.dip import RIM_UNDER_M

    dip = make_dip(level=.013)
    assert dip.dwell_height_m == pytest.approx(dip.cap.rim_m - RIM_UNDER_M)
    assert dip.dwell_height_m < dip.cap.inner_floor_m + .013 + dip.settings['above_ink_m']


@pytest.mark.parametrize('slot', ['rinse_cup', 'inkcap_large_1'])
def test_no_approach_is_returned_when_the_complete_routes_are_refused(kin, motion, reachable, slot):
    dip, seed, page = reachable
    entry = make_dip(cap=Cap(slot, dip.cap.base_from_cap, .0005, .014, .007))
    tried = []

    def refuse(traj):
        tried.append(traj.tip[-1])
        return 'wrist inside keep-out'

    with pytest.raises(RuntimeError, match='wrist inside keep-out'):
        plan_approach(entry, q_seed=seed, kin=kin, motion=motion, base_from_page=page, station_top_m=.145,
                      check=lambda *args: None, refusal=refuse)
    assert len(tried) == (2 if slot == 'rinse_cup' else 1)
    if slot == 'rinse_cup':
        assert np.linalg.norm(tried[1] - tried[0]) == pytest.approx(entry.slack_m / 2, abs=1e-4)
