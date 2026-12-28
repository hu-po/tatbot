"""plan_op and plan_hover on a curved page (tatbot_motion.surface): on a flat surface exactly the plane's plan; on a
forearm's curve every drawing knot at the pen's height along its own normal, the pen along that normal, or square to
the page until the normal leans past PenLean.max_deg."""
import numpy as np
import pytest
import tatbot_motion as tm
from tatbot_motion import timelaw as tl
from tatbot_motion.surface import PageSurface, fit_height

SPEED = 0.0035
R = 0.040


@pytest.fixture(scope="module")
def kin():
    return tm.Kinematics.from_repo(arm="xarm")


@pytest.fixture(scope="module")
def motion():
    motion = tm.load_motion()
    pen = {**motion["pen"], "mode": tm.PRESS, tm.PRESS: {**motion["pen"][tm.PRESS], "lift_m": 0.0}}
    return {**motion, "knot_rate_hz": motion["control_rate_hz"], "pen": pen,
            "draw": {**motion["draw"], "ends": tm.STOP}}


@pytest.fixture(scope="module")
def page():
    base_from_page = np.eye(4)
    base_from_page[:3, 3] = [0.400, 0.0, 0.150]
    return base_from_page


@pytest.fixture(scope="module")
def forearm(page):
    """A forearm of radius 40 mm under the page, its crest along page y through the page's origin."""
    xy = np.stack(np.meshgrid(np.linspace(-0.022, 0.022, 23), np.linspace(-0.03, 0.03, 21)), -1).reshape(-1, 2)
    return PageSurface(page, fit_height(np.c_[xy, np.sqrt(R ** 2 - xy[:, 0] ** 2) - R]))


def _seed(kin, page):
    q = np.array(kin.arm_model.rest)
    target = np.eye(4)
    target[:3, :3] = tm.plan.pen_rotation(page, kin.fk(q)[:3, :3])
    target[:3, 3] = (page @ [0.0, 0.0, 0.01, 1.0])[:3]
    return kin.solve(target, q)


def _stroke(points):
    return {"op": "stroke", "id": "s0001", "closed": False, "continues": False, "points_m": points}


ACROSS = [[-0.012, 0.004], [0.012, 0.004]]   # round the arm: two points, 24 mm apart


def test_a_flat_surface_plans_exactly_the_planes_stroke(kin, motion, page):
    q0 = _seed(kin, page)
    plane = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED)
    flat = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED,
                      surface=PageSurface(page))
    assert np.array_equal(plane.q, flat.q) and np.array_equal(plane.tip, flat.tip) and "surface" not in flat.info


def test_a_stroke_round_a_forearm_rides_its_curve_along_each_points_normal(kin, motion, page, forearm):
    q0 = _seed(kin, page)
    traj = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED,
                      surface=forearm)
    drawing = traj.phase == tm.plan.PHASE_DRAW
    gaps = np.array([forearm.height_over(tip)[0] for tip in traj.tip[drawing]])
    assert traj.info["surface"] and np.max(np.abs(gaps)) < 1e-4           # on the skin all the way round (CLIK)
    heights = (traj.tip[drawing] - page[:3, 3]) @ page[:3, 2]
    assert heights.max() - heights[0] > 0.0015   # over the crest, 1.8 mm above the chord a plane's line would cut
    for k in np.flatnonzero(drawing)[::20]:
        normal = forearm.height_over(traj.tip[k])[1]
        tool = kin.fk(traj.q[k])[:3, 2]
        assert np.degrees(np.arccos(np.clip(-tool @ normal, -1, 1))) < 1.0   # the pen along the skin's normal
        assert np.allclose(traj.axis[k], normal, atol=0.02)                # and its depth axis
    angle = np.degrees(np.arccos(np.clip(traj.axis[drawing][0] @ traj.axis[drawing][-1], -1, 1)))
    assert 30.0 < angle < 40.0                                              # 24 mm of arc at 40 mm: 34 deg
    uv = forearm.chart.to_chart((np.linalg.inv(page) @ np.c_[traj.tip[drawing], np.ones(drawing.sum())].T).T[:, :2])
    assert np.isclose(uv[0, 0], -0.012, atol=2e-4) and np.isclose(uv[-1, 0], 0.012, atol=2e-4)   # print mm, not shadow


def test_a_fading_stroke_round_a_forearm_rises_along_each_points_normal(forearm):
    """Round a curve a whip's deposition lift goes along each point's own normal, as the pen's height does."""
    whip = dict(_stroke(ACROSS), deposition=[1.0, 0.0])
    points, _ = tm.plan.surface_points(whip, forearm, 0.0, 0.002)
    gaps = np.array([forearm.height_over(p)[0] for p in points])
    np.testing.assert_allclose(gaps, np.linspace(0.0, 0.002, len(points)), atol=2e-5)


def test_fading_dot_and_vertical_fade_keep_their_lift_on_a_curved_surface(forearm):
    """Subdividing a curved stroke via np.unique(arc) previously collapsed zero-length 2D chords, dropping the
    skin-level start of a fading dot and turning a vertical end fade into a diagonal."""
    dot = dict(_stroke([[0.0, 0.0], [0.0, 0.0]]), deposition=[1.0, 0.0])
    dot_pts, _ = tm.plan.surface_points(dot, forearm, 0.0, 0.002)
    assert len(dot_pts) == 2
    dot_gaps = np.array([forearm.height_over(p)[0] for p in dot_pts])
    np.testing.assert_allclose(dot_gaps, [0.0, 0.002], atol=2e-5)
    tail = dict(_stroke([[-0.004, 0.0], [0.004, 0.0], [0.004, 0.0]]), deposition=[1.0, 1.0, 0.0])
    tail_pts, _ = tm.plan.surface_points(tail, forearm, 0.0, 0.002)
    tail_gaps = np.array([forearm.height_over(p)[0] for p in tail_pts])
    np.testing.assert_allclose(tail_gaps[:-1], 0.0, atol=2e-5)
    assert tail_gaps[-1] == pytest.approx(0.002, abs=2e-5)


def test_the_approach_and_the_hover_come_down_the_starts_normal(kin, motion, page, forearm):
    q0 = _seed(kin, page)
    traj = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED,
                      surface=forearm)
    start, n0 = forearm.lift([ACROSS[0]], 0.0)
    descent = traj.tip[traj.phase == tm.plan.PHASE_DESCEND]
    off = descent - start[0]
    along = off @ n0[0]
    across = np.linalg.norm(off - np.outer(along, n0[0]), axis=1)
    final_mask = along <= motion["approach"]["final_m"] + 1e-6
    assert np.any(final_mask) and np.max(across[final_mask]) < 2e-4         # final descent straight down the normal
    assert np.max(across) < 0.005                                           # blended approach corner stays within fillet
    hover = tm.plan_hover(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, surface=forearm)
    end = hover.tip[-1]
    assert np.isclose(forearm.height_over(end)[0], motion["approach"]["standoff_m"], atol=1e-4)
    assert np.allclose(hover.axis[-1], n0[0], atol=1e-6)
    assert np.degrees(tl.rotation_angle(kin.fk(hover.q[-1])[:3, :3].T @ kin.fk(traj.q[traj.phase ==
                                                                           tm.plan.PHASE_SETTLE][0])[:3, :3])) < 1.0


def test_a_hover_with_a_look_height_stands_that_much_higher_and_its_stroke_comes_down_from_there(kin, motion, page,
                                                                                                   forearm):
    """page.track.look_m (the owner, 2026-11-19: never travel to a height the skin may have left): the hover stands
    look_m over the standoff along the start's normal, so a skin risen since it was measured is read before the pen
    goes near it, and the stroke planned from it comes down that normal through the standoff as from any hover."""
    q0 = _seed(kin, page)
    _, n0 = forearm.lift([ACROSS[0]], 0.0)
    hover = tm.plan_hover(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, surface=forearm,
                          look_m=0.015)
    assert np.isclose(forearm.height_over(hover.tip[-1])[0], motion["approach"]["standoff_m"] + 0.015, atol=1e-4)
    assert np.allclose(hover.axis[-1], n0[0], atol=1e-6)
    traj = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=hover.q[-1], kin=kin, motion=motion,
                      speed_m_s=SPEED, surface=forearm)
    heights = [forearm.height_over(tip)[0] for tip in traj.tip[traj.phase != tm.plan.PHASE_DRAW]]
    assert max(heights) <= motion["approach"]["standoff_m"] + 0.015 + 2e-4   # down from the look, never higher


def test_joins_is_plan_ops_own_join_on_a_curve(kin, motion, page, forearm):
    """tatbot_motion.joins answers what plan_op does with a pen-down start on the surface: a continuation from its
    chain's end joins and draws; the same tip 5 mm up the normal (lifted after a stop) is a descent."""
    first = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=_seed(kin, page), kin=kin, motion=motion,
                       speed_m_s=SPEED, surface=forearm, lift_at_end=False)
    cont = {**_stroke([ACROSS[1], [0.012, 0.012]]), "continues": True}
    for q, up in ((first.q[-1], 0.0), (None, 0.005)):
        tip = first.tip[-1] + up * forearm.height_over(first.tip[-1])[1]
        q = q if q is not None else kin.solve(np.r_[np.c_[kin.fk(first.q[-1])[:3, :3], tip], [[0, 0, 0, 1]]],
                                              first.q[-1])
        traj = tm.plan_op(cont, base_from_page=page, q_seed=q, kin=kin, motion=motion, speed_m_s=SPEED,
                          surface=forearm, pen_down_at_start=True)
        assert traj.info["joined"] == tm.joins(cont, kin.fk(q)[:3, 3], base_from_page=page, motion=motion,
                                               surface=forearm) == (up == 0.0)


def test_leaning_90_deg_the_pen_holds_the_pages_square_along_the_curve(kin, motion, page, forearm):
    """PenLean(90): the tip rides the curve as before, along each point's normal at the pen's height, but the pen
    holds the page's square (the pose the gauge holds measured the skin in) through the stroke and its hover."""
    q0 = _seed(kin, page)
    turned = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED,
                        surface=forearm)
    square = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED,
                        surface=forearm, lean=tm.PenLean(90.0))
    drawing = square.phase == tm.plan.PHASE_DRAW
    gaps = np.array([forearm.height_over(tip)[0] for tip in square.tip[drawing]])
    assert np.max(np.abs(gaps)) < 1e-4                                      # still on the skin all the way round
    for k in np.flatnonzero(drawing)[::20]:
        assert -kin.fk(square.q[k])[:3, 2] @ page[:3, 2] > np.cos(np.radians(0.5))   # square to the page
        assert np.allclose(square.axis[k], forearm.height_over(square.tip[k])[1], atol=0.02)   # depth along the normal
    assert np.allclose(turned.tip[turned.phase == tm.plan.PHASE_DRAW][[0, -1]], square.tip[drawing][[0, -1]], atol=1e-4)
    hover = tm.plan_hover(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, surface=forearm,
                          lean=tm.PenLean(90.0))
    assert -kin.fk(hover.q[-1])[:3, 2] @ page[:3, 2] > np.cos(np.radians(0.5))


@pytest.mark.parametrize("height_m", [0.0017, 0.006, 0.012])
def test_a_pen_held_square_over_a_curve_stands_where_its_own_axis_meets_the_strokes_line(kin, motion, page, forearm,
                                                                                         height_m):
    """Two hover drawings of one triskele on a curved mini mount (2026-11-21) read the tip 0.56 mm off the line at the
    print's edges from ~8 mm up and 0.90 mm from ~14 mm: each point stood its height along the skin's normal, the pen
    square to the page, so the pen's axis met the skin the height times the slope's tangent beside the line. The
    pen's end now stands that high over the skin with its axis through the stroke's own print point: round a 40 mm
    forearm, 17 deg of slope at the stroke's ends, the axis' foot stays on the line at every height."""
    q0 = _seed(kin, page)
    pen = tm.plan.PenDown(tm.HOVER, height_m, 0.0)
    square = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED,
                        surface=forearm, lean=tm.PenLean(90.0), pen=pen)
    drawing = np.flatnonzero(square.phase == tm.plan.PHASE_DRAW)
    feet = np.array([forearm.along(square.tip[k], kin.fk(square.q[k])[:3, 2])[0] for k in drawing[::20]])
    assert np.max(np.abs(feet[:, 1] - 0.004)) < 5e-5 and feet[0, 0] < -0.0115 and feet[-1, 0] > 0.0115   # on its line
    gaps = np.array([forearm.height_over(square.tip[k])[0] for k in drawing[::20]])
    assert np.max(np.abs(gaps - height_m)) < 0.03 * height_m + 2e-5   # as high over the skin as along its normal
    normal = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED,
                        surface=forearm, pen=pen)   # turned to every normal: the same points as ever
    ends = normal.tip[normal.phase == tm.plan.PHASE_DRAW][[0, -1]]
    assert np.allclose([forearm.height_over(tip)[0] for tip in ends], height_m, atol=5e-5)


def test_a_liftoff_with_no_foot_under_the_tip_rises_the_standoff_up_the_pages_normal(motion, page, forearm):
    """A steep field's normal search can run off it (2026-10-21, the pen back from a dip): a non-finite gap or normal
    lifts the whole standoff along the page's normal instead of failing as a leg with no length."""
    tip, rot = (page @ [0.0, 0.0, 0.004, 1.0])[:3], np.eye(3)

    class Lost:
        base = forearm.base

        def height_over(self, point):
            return float("nan"), np.full(3, np.nan)

    legs = tm.plan._surface_liftoff(tip, rot, Lost(), motion, 1.0)
    standoff = float(motion["approach"]["standoff_m"])
    assert len(legs) == 1 and np.allclose(legs[0].p[-1], tip + standoff * page[:3, 2], atol=1e-6)
    assert np.allclose(legs[0].axis, page[:3, 2])


def test_flying_ends_on_a_forearm_come_down_along_the_ends_normals(kin, motion, page, forearm):
    """draw.ends: fly on a curved page: between the insets the pen is on the skin, outside the stroke it is over the
    marking band, and it is at the draw speed wherever it is inside the band."""
    flying = {**motion, "draw": {**motion["draw"], "ends": "fly"}}
    fly = tm.plan.stroke_ends(flying)
    q0 = _seed(kin, page)
    traj = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=flying, speed_m_s=SPEED,
                      surface=forearm, clear_m=[0.1, 0.1])
    assert traj.info["surface"] and traj.info["ends"] == {"start": "fly", "end": "fly", "why": []}
    gaps = np.array([forearm.height_over(tip)[0] for tip in traj.tip])
    drawn = traj.phase == tm.plan.PHASE_DRAW
    arc = traj.arc_m[drawn]
    length = arc[-1]
    between = (arc > fly.inset_m + 2e-4) & (arc < length - fly.inset_m - 2e-4)
    assert np.abs(gaps[drawn][between]).max() < 1e-4
    dt = traj.t[1] - traj.t[0]
    speed = np.r_[0.0, np.linalg.norm(np.diff(traj.tip, axis=0), axis=1) / dt]
    assert speed[gaps < fly.band_m - 1e-4].min() > 0.98 * SPEED
    assert gaps[speed < 0.5 * SPEED].min() > fly.band_m          # every ease and vertical leg over the band
    assert gaps.min() > -1e-4 and gaps[-1] == pytest.approx(motion["approach"]["standoff_m"], abs=5e-4)
    turned = np.einsum("nij,j->ni", np.array([kin.fk(q)[:3, :3] for q in traj.q[drawn][::200]]), [0.0, 0.0, 1.0])
    normals = np.array([forearm.height_over(tip)[1] for tip in traj.tip[drawn][::200]])
    assert np.einsum("ni,ni->n", turned, -normals).min() > 0.999   # the pen along each point's normal as it draws


def _deg(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(np.asarray(a) * np.asarray(b), axis=-1), -1.0, 1.0)))


def test_pen_lean_holds_the_square_inside_its_cone_and_leans_only_past_it():
    """PenLean.axes: the page's square wherever the normal is within max_deg of it; past that the least lean that
    keeps the pen max_deg off the normal, toward it. 0 is the normal itself, 90 the square."""
    square = np.array([0.0, 0.0, 1.0])
    th = np.radians([-40.0, -15.0, -5.0, 0.0, 10.0, 20.0, 35.0])
    normals = np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], axis=1)
    axes = tm.PenLean(15.0).axes(normals, square)
    off_square = _deg(axes, square)
    np.testing.assert_allclose(off_square, [25.0, 0.0, 0.0, 0.0, 0.0, 5.0, 20.0], atol=1e-9)
    assert np.all(_deg(axes, normals) <= 15.0 + 1e-9)                       # never more than 15 deg off the skin
    assert np.all(np.sign(axes[:, 0]) == np.sign(np.round(normals[:, 0] * (off_square > 0), 12)))   # toward it
    np.testing.assert_allclose(tm.PenLean(0.0).axes(normals, square), normals, atol=1e-12)
    np.testing.assert_allclose(tm.PenLean(90.0).axes(normals, square), np.repeat(square[None], len(th), 0), atol=1e-12)


def test_pen_lean_smooths_the_fields_bumps_along_the_stroke_before_it_leans():
    """A normal wobbling 4 deg every 2 mm about a steady 30 deg lean: unsmoothed the pen wobbles with it, smoothed by a
    local line fit over 5 mm either side it stands steady at the lean's 15 deg."""
    arc = np.arange(0.0, 0.040, 0.0005)
    th = np.radians(30.0 + 4.0 * np.sin(2 * np.pi * arc / 0.002))
    normals = np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], axis=1)
    square = np.array([0.0, 0.0, 1.0])
    raw = tm.PenLean(15.0).axes(normals, square, arc)
    smooth = tm.PenLean(15.0, smooth_m=0.005).axes(normals, square, arc)
    inner = slice(12, -12)   # clear of the ends, where the window is one-sided
    assert np.ptp(_deg(raw[inner], square)) > 7.0
    assert np.ptp(_deg(smooth[inner], square)) < 0.5
    assert np.allclose(_deg(smooth[inner], square), 15.0, atol=0.5)


def test_a_stroke_round_a_forearm_leans_the_pen_only_past_the_cone_and_its_hover_starts_it_so(kin, motion, page,
                                                                                            forearm):
    """PenLean(15) across 24 mm of a 40 mm forearm (the skin's normal 17 deg either side of the page's at the ends):
    the tip rides the skin exactly as when the pen follows every normal, the pen stands square to the page through
    the middle and leans only near the ends, never more than 15 deg off the skin, turning far less than the 34 deg
    the normal does; the hover stands it as the stroke starts."""
    q0 = _seed(kin, page)
    lean = tm.PenLean(15.0, smooth_m=0.005)
    follow = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED,
                        surface=forearm)
    leaned = tm.plan_op(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, speed_m_s=SPEED,
                        surface=forearm, lean=lean)
    drawing = leaned.phase == tm.plan.PHASE_DRAW
    gaps = np.array([forearm.height_over(tip)[0] for tip in leaned.tip[drawing]])
    assert np.max(np.abs(gaps)) < 1e-4                                      # on the skin all the way round
    assert np.allclose(follow.tip[follow.phase == tm.plan.PHASE_DRAW][[0, -1]], leaned.tip[drawing][[0, -1]], atol=1e-4)
    pen = np.array([-kin.fk(q)[:3, 2] for q in leaned.q[drawing]])
    normal = np.array([forearm.height_over(tip)[1] for tip in leaned.tip[drawing]])
    assert np.all(_deg(pen, normal) < 15.0 + 1.0)                           # within the cone of the skin
    x = (leaned.tip[drawing] - page[:3, 3]) @ page[:3, 0]
    middle = np.abs(x) < 0.008                                              # the normal within 11.5 deg of the page's
    assert np.all(_deg(pen[middle], page[:3, 2]) < 0.5)                    # square there: no turn at all
    swing = _deg(pen[0], pen[-1])
    assert 1.0 < swing < 8.0                                                # 34 deg of skin, a few of pen
    np.testing.assert_allclose(leaned.axis[drawing], normal, atol=0.02)     # the depth axis still the normal
    hover = tm.plan_hover(_stroke(ACROSS), base_from_page=page, q_seed=q0, kin=kin, motion=motion, surface=forearm,
                          lean=lean)
    settle = kin.fk(leaned.q[leaned.phase == tm.plan.PHASE_SETTLE][0])[:3, :3]
    assert np.degrees(tl.rotation_angle(kin.fk(hover.q[-1])[:3, :3].T @ settle)) < 0.5


def test_joins_on_a_curve_uses_pen_lean_axis_offset(motion, page, forearm):
    """On a curved page with PenLean, _surface_stroke offsets along the pen axis rather than the skin normal;
    joins() must agree with _surface_stroke's start, not surface_points' normal offset (~1.9 mm away at 6 mm hover)."""
    pen = tm.PenDown(tm.HOVER, 0.006, 0.0)
    lean = tm.PenLean(90.0)
    op = {**_stroke([[0.012, 0.0], [0.012, 0.01]]), "continues": True}
    start = tm.plan._surface_stroke(op, forearm, pen, 0.0, 0.0, lean)[0][0]
    normal_start = tm.plan.surface_points(op, forearm, pen.height_m, pen.fade_m, 0.0)[0][0]
    assert np.linalg.norm(start - normal_start) > motion["dispatch_drift"]["start_tolerance_m"]
    assert tm.joins(op, start, base_from_page=page, motion=motion, pen=pen, surface=forearm, lean=lean)
    assert not tm.joins(op, normal_start, base_from_page=page, motion=motion, pen=pen, surface=forearm, lean=lean)


def test_trim_with_interpolates_normal_when_cut_lies_inside_first_segment():
    """Cutting within the first segment preserves vertex count (len(out) == len(poly)); _trim_with must still
    interpolate the starting normal at from_arc_m instead of returning normals[0]."""
    poly = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0]])
    normals = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    out, out_n = tm.plan._trim_with(poly, normals, 0.005)
    assert len(out) == len(poly) and np.allclose(out[0], [0.005, 0.0, 0.0])
    np.testing.assert_allclose(out_n[0], np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0), atol=1e-12)
    np.testing.assert_allclose(out_n[1:], normals[1:])


def test_page_addresses_and_lifted_run_length_on_a_fading_resume(kin, motion, page):
    # A flat page with a fading mark lifts one leg of the programmed polyline.
    op = {**_stroke([[-.010, 0], [0, 0], [.010, 0]]), "deposition": [1., 0., 0.]}
    height = .010 * np.tan(np.radians(30.))
    pen = tm.PenDown(mode=tm.PRESS, height_m=0., settle_s=0., fade_m=height)
    first_leg = np.hypot(.01, height)
    traj = tm.plan_op(op, base_from_page=page, q_seed=_seed(kin, page), kin=kin, motion=motion,
                      from_arc_m=.004, pen=pen, speed_m_s=SPEED)
    assert traj.info["point_arc_m"] == pytest.approx([0., .01, .02])
    assert traj.info["stroke_m"] == pytest.approx(.6 * first_leg + .01)
    assert np.nanmax(traj.arc_m) == pytest.approx(traj.info["point_arc_m"][-1])


def test_subdivision_preserves_the_input_vertices_and_their_page_addresses(kin, motion, page, forearm):
    op = _stroke([[-.012, .004], [-.003, .004], [.012, .004]])
    traj = tm.plan_op(op, base_from_page=page, q_seed=_seed(kin, page), kin=kin, motion=motion,
                      surface=forearm, speed_m_s=SPEED)
    poly, _ = tm.plan.surface_points(op, forearm, 0.)
    vertices, _ = forearm.lift(op["points_m"])
    idx = [np.argmin(np.linalg.norm(poly - vertex, axis=1)) for vertex in vertices]
    np.testing.assert_allclose(poly[idx], vertices, atol=1e-12)
    np.testing.assert_allclose(traj.info["point_arc_m"], tl.arc_lengths(op["points_m"]), atol=1e-12)


@pytest.mark.parametrize("blend", [0., 0.0002])
def test_coincident_vertices_share_a_page_address_and_retain_their_vertical_motion(page, forearm, blend):
    op = dict(_stroke([[0., 0.], [0., 0.], [0., 0.], [0., 0.008], [0.006, 0.008]]),
              deposition=[1., 0., 1., 1., 1.])
    pen = tm.PenDown(tm.PRESS, 0., 0., fade_m=0.002)
    for surface in (None, forearm):
        poly, *_, addresses = tm.plan._stroke_geometry(op, page, surface, pen, blend, 0., tm.plan.TURN_TO_NORMALS, np.eye(3))
        np.testing.assert_allclose(tl.arc_lengths(poly)[:3], [0., 0.002, 0.004], atol=1e-12)
        np.testing.assert_allclose(addresses.page_at(np.array([0., .001, .003, .004])), 0., atol=1e-12)
        assert addresses.lifted_at(0.) == 0.
        assert addresses.lifted_at(.000001) > .004
        assert addresses.page[-1] == pytest.approx(.014)


@pytest.mark.parametrize("curved_first, stop_at", [(True, .0118), (False, .0122)])
def test_refit_resumes_at_the_same_design_point_on_either_side_of_a_vertex(kin, motion, page, forearm,
                                                                          curved_first, stop_at):
    op = _stroke([[-.012, 0.], [0., 0.], [.012, 0.]])
    pen = tm.PenDown(tm.HOVER, .008, 0.)
    old, new = (forearm, None) if curved_first else (None, forearm)
    stopped = {**motion, "draw": {**motion["draw"], "ends": tm.STOP}}

    def path_and_addresses(surface):
        if surface is None:
            return tm.plan.page_points(op, page, pen.height_m), tl.arc_lengths(op["points_m"])
        uv, _ = tm.plan._surface_uv(op, None, 0.)
        return tm.plan.surface_points(op, surface, pen.height_m)[0], uv[:, 0] + .012

    first, u = path_and_addresses(old)
    traj = tm.plan_op(op, base_from_page=page, surface=old, kin=kin, q_seed=_seed(kin, page), motion=stopped,
                      speed_m_s=SPEED, pen=pen)
    assert not traj.info["slowdowns"]
    _, distances, _, _ = tm.plan.drawing_time_law(first, SPEED, stopped)
    design = np.interp(distances, tl.arc_lengths(first), u)
    k = np.argmin(abs(design - stop_at))
    saved = traj.arc_m[traj.phase == tm.PHASE_DRAW][k]
    assert saved == pytest.approx(design[k], abs=1e-6)

    full, u = path_and_addresses(new)
    expected = np.array([np.interp(design[k], u, xyz) for xyz in full.T])
    cut = tm.plan._stroke_geometry(op, page, new, pen, 0., saved, tm.plan.TURN_TO_NORMALS, np.eye(3))[0]
    np.testing.assert_allclose(cut[0], expected, rtol=0, atol=1e-6)
    vertex = full[np.argmin(abs(u - .012))]
    assert bool(np.any(np.linalg.norm(cut - vertex, axis=1) < 1e-6)) == (design[k] < .012)
    assert tm.joins(op, expected, base_from_page=page, surface=new, motion=motion, pen=pen, from_arc_m=saved)


def test_blended_closed_curve_round_trip_at_corners_and_on_the_implicit_return(page, forearm):
    op = dict(_stroke([[0., 0.], [.009, 0.], [.009, .008], [0., .008]]), closed=True)
    radius = .001
    pts = np.asarray(op["points_m"] + [op["points_m"][0]])
    rounded, material = tm.plan.blend_corners(pts, radius)
    _, _, source = tm.plan._stroke_samples(op, None, radius, curved=True)
    # The half turn on the tangent fillet stands for the original corner. The
    # rounded polyline and the design have different lengths at that location.
    middle = np.flatnonzero(np.isclose(material, .009, atol=1e-14))[0]
    assert np.linalg.norm(rounded[middle] - pts[1]) > .0004
    assert material[-1] == pytest.approx(tl.polyline_length(pts))
    pen = tm.PenDown(tm.HOVER, .005, 0.)
    full = tm.plan.surface_points(op, forearm, pen.height_m, blend_m=radius)[0]
    for address in (.00875, .009, .0168, .0295, .034):
        length = np.interp(address, source, tl.arc_lengths(full))
        expected = tl.resample_polyline_by_arclength(full, [length])[0][0]
        cut, *_, arc = tm.plan._stroke_geometry(op, page, forearm, pen, radius, address,
                                                tm.plan.TURN_TO_NORMALS, np.eye(3))
        np.testing.assert_allclose(cut[0], expected, atol=1e-9)
        assert arc.page_at(length) == pytest.approx(address, abs=1e-9)


def test_a_closing_chord_collapsed_by_tracking_maps_to_the_final_tcp(page):
    design = [[0., 0.], [.01, 0.], [.001, 0.]]
    op = dict(_stroke([[0., 0.], [.01, 0.], [0., 0.]]), closed=True)
    path, _, _, arc = tm.plan._stroke_path(op, page, None, tm.PenDown(tm.PRESS, 0., 0.), 0., 0.,
                                          tm.plan.TURN_TO_NORMALS, design)
    assert arc.page[-1] == pytest.approx(.02)
    np.testing.assert_allclose(arc.lifted_at([.019, .0195, .02]), tl.polyline_length(path), atol=1e-12)
    assert arc.page_at(tl.polyline_length(path)) == pytest.approx(.019)


def test_tracking_correction_keeps_the_original_vertex_addresses(kin, motion, page):
    design = [[-.010, 0], [0., 0.], [.010, 0.]]
    corrected = _stroke([[-.010, 0], [.002, 0.], [.010, 0.]])
    traj = tm.plan_op(corrected, design_points_m=design, from_arc_m=.01, base_from_page=page,
                      kin=kin, q_seed=_seed(kin, page), motion=motion, speed_m_s=SPEED)
    assert traj.info["point_arc_m"] == pytest.approx([0., .01, .02])
    assert traj.info["stroke_m"] == pytest.approx(.008)
    tip = (page @ [.002, 0., 0., 1.])[:3]
    assert tm.joins(corrected, tip, design_points_m=design, from_arc_m=.01, base_from_page=page, motion=motion)
    hover = tm.plan_hover(corrected, design_points_m=design, from_arc_m=.01, base_from_page=page,
                          kin=kin, q_seed=_seed(kin, page), motion=motion)
    np.testing.assert_allclose(hover.tip[-1], tip + page[:3, 2] * motion["approach"]["standoff_m"], atol=1e-4)


@pytest.mark.parametrize("reverse", [False, True])
def test_a_vertical_fade_stops_at_its_end_of_a_flying_line(kin, motion, page, forearm, reverse):
    points = [[0., 0.], [0., 0.], [0., 0.], [0., 0.012]]
    deposition = [1., 1., 0., 0.]
    if reverse:
        points, deposition = points[::-1], deposition[::-1]
    op = dict(_stroke(points), deposition=deposition)
    fly = {**motion, "draw": {**motion["draw"], "ends": tm.FLY}}
    pen = tm.PenDown(tm.PRESS, 0., 0., fade_m=0.002)
    traj = tm.plan_op(op, base_from_page=page, surface=forearm, q_seed=_seed(kin, page), kin=kin,
                      motion=fly, pen=pen, speed_m_s=SPEED, clear_m=[0.06, 0.06])
    ends = traj.info["ends"]
    assert (ends["start"], ends["end"]) == ((tm.FLY, tm.STOP) if reverse else (tm.STOP, tm.FLY))
    assert forearm.heights_over(traj.tip).min() >= -1e-5


def test_tracked_fade_resumes_at_the_entry_to_a_blended_corner(kin, motion, page):
    # The corrected first chord is 12 mm long. Its 2 mm fillet starts 5/6 of
    # the way along the original 6 mm chord and 5/6 of the way up the fade.
    design = [[0., 0.], [.006, 0.], [.006, .012]]
    op = dict(_stroke([[0., 0.], [.012, 0.], [.012, .012]]), deposition=[1., 0., 1.], generation_width_m=.004)
    motion = {**motion, "corners": {**motion["corners"], "blend_radius_m": .002}}
    traj = tm.plan_op(op, base_from_page=page, q_seed=_seed(kin, page), kin=kin, motion=motion,
                      from_arc_m=.005, speed_m_s=SPEED, pen=tm.PenDown(tm.HOVER, 0., 0., fade_m=.003),
                      design_points_m=design)
    first = np.flatnonzero(traj.phase == tm.PHASE_DRAW)[0]
    np.testing.assert_allclose(traj.tip[first] - page[:3, 3], [.010, 0., .0025], atol=1e-5)


def test_flat_blended_resume_uses_the_original_corner_address(kin, motion, page):
    op = dict(_stroke([[0., 0.], [.012, 0.], [.012, .012]]), generation_width_m=.004)
    motion = {**motion, "corners": {**motion["corners"], "blend_radius_m": .002}}
    traj = tm.plan_op(op, base_from_page=page, q_seed=_seed(kin, page), kin=kin, motion=motion,
                      from_arc_m=.014, speed_m_s=SPEED)
    # 2 mm after the corner is the exit tangent. The remaining line is straight.
    first = np.flatnonzero(traj.phase == tm.PHASE_DRAW)[0]
    np.testing.assert_allclose(traj.tip[first] - page[:3, 3], [.012, .002, 0.], atol=1e-5)
    finish = traj.info["finish_knot"]
    threshold = .024 - motion["resume_reapproach_m"]
    assert traj.arc_m[finish - 1] < threshold <= traj.arc_m[finish]


def test_out_of_range_addresses_select_the_endpoints_of_the_lifted_path():
    arc = tm.plan._StrokeArc(np.array([0., .01]), np.array([0., .013]))
    np.testing.assert_array_equal(arc.lifted_at([-.001, .011]), [0., .013])
    np.testing.assert_array_equal(arc.page_at([-.001, .014]), [0., .01])


def _dense_design_round_a_forearm(seed=0):
    """A design as DBV3 writes one, its vertices 20 to 400 um apart (median about 90), laid out as the curved planner
    lays it (every SURFACE_STEP_M of arc too, beside the vertices), with the normals of a 40 mm forearm the stroke
    runs round and a fitted field's 1 deg bumps: (arc, normals)."""
    rng = np.random.default_rng(seed)
    design = np.cumsum(rng.lognormal(np.log(9e-5), 0.6, 450).clip(2e-5, 4e-4))
    design = np.r_[0.0, design[design < 0.04]]
    grid = np.arange(0.0, design[-1], tm.plan.SURFACE_STEP_M)
    arc = np.sort(np.r_[design, np.setdiff1d(grid, design)])
    th = arc / 0.040 + np.radians(1.0) * np.sin(2 * np.pi * arc / 0.003)
    return arc, np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], axis=1)


def test_pen_lean_turns_the_pen_no_faster_than_the_skin_between_dense_vertices():
    """A dense design's vertices cross a boxcar's edge every 0.1 mm, and its line jumped with each: the pen's axis
    turned up to 600 rad/m between vertices round a forearm whose skin turns 25 rad/m, and near the wrist's
    singularity the joint speed it asked for slowed hover plans up to five-fold (2026-12-17). Smoothed by the kernel,
    the axis turns about as the skin does, every vertex to the next."""
    arc, normals = _dense_design_round_a_forearm()
    axes = tm.PenLean(9.0, smooth_m=0.005).axes(normals, np.array([0.0, 0.0, 1.0]), arc)
    step = np.diff(arc)
    turn = np.radians(_deg(axes[:-1], axes[1:]))
    assert float(np.max(turn[step > 0] / step[step > 0])) < 2.0 * (1.0 / 0.040)


def test_pen_lean_smoothing_follows_a_steady_turn_exactly_at_uneven_vertices():
    """The kernel's line follows a normal turning at a steady rate to within 0.2 deg (a line through a 40 mm radius),
    and returns a steady ramp exactly, at uneven vertices and both ends."""
    arc, _ = _dense_design_round_a_forearm(seed=1)
    th = arc / 0.040
    normals = np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], axis=1)
    smoothed = tm.plan._smooth_along(normals, arc, 0.005)
    assert float(np.max(_deg(smoothed / np.linalg.norm(smoothed, axis=1, keepdims=True), normals))) < 0.2
    steady = np.column_stack([1.0 + 3.0 * arc, -2.0 + 5.0 * arc, np.ones_like(arc)])
    np.testing.assert_allclose(tm.plan._smooth_along(steady, arc, 0.005), steady, atol=1e-12)
    still = np.array([0.0, 0.0, 0.0, 0.004, 0.004, 0.008])
    assert np.isfinite(tm.plan._smooth_along(np.column_stack([still, still, np.ones(6)]), still, 0.005)).all()
