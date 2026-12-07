"""tatbot_motion.surface: a page that may bend, flat as the plane, a curve as its arc lengths."""
import numpy as np
import pytest
from tatbot_motion.surface import HeightField, PageSurface, fit_fields, fit_height, held_out, unfold

R = 0.040   # a forearm's radius


def cylinder(xy):   # a forearm along page y, its crest along x = 0, falling off across x
    xy = np.atleast_2d(xy)
    return np.sqrt(R ** 2 - xy[:, 0] ** 2) - R


def test_a_flat_surface_is_the_plane_point_for_point():
    base = np.eye(4)
    base[:3, 3] = [0.3, 0.05, 0.004]
    s = PageSurface(base)
    uv = np.array([[0.0, 0.0], [0.012, -0.03], [-0.02, 0.04]])
    points, normals = s.lift(uv, 0.003)
    assert s.flat and np.allclose(points, (base @ np.c_[uv, np.full(3, 0.003), np.ones(3)].T).T[:, :3])
    assert np.allclose(normals, [0.0, 0.0, 1.0]) and np.allclose(s.chart.to_plane(uv), uv)
    gap, n = s.height_over(points[1])
    assert np.isclose(gap, 0.003) and np.allclose(n, [0, 0, 1])


def test_a_fit_recovers_a_forearms_curve_and_drops_a_stray_point():
    rng = np.random.default_rng(1)
    xy = rng.uniform([-0.02, -0.04], [0.02, 0.04], (800, 2))
    pts = np.c_[xy, cylinder(xy) + rng.normal(0, 0.0001, len(xy))]
    pts[5, 2] += 0.004
    field = fit_height(pts)
    grid = np.stack(np.meshgrid(np.linspace(-0.018, 0.018, 9), np.linspace(-0.038, 0.038, 9)), -1).reshape(-1, 2)
    assert np.max(np.abs(field(grid) - cylinder(grid))) < 0.00015
    with pytest.raises(ValueError, match="too few"):
        fit_height(pts[:10])


def bends(xy):   # no one shape: a crest that rolls into a shelf on one side, a trough and a second rise on the other
    x, y = np.atleast_2d(xy).T
    return 0.006 * np.exp(-(x / 0.012) ** 2) - 0.003 * np.exp(-((x - 0.022 - 0.1 * y) / 0.007) ** 2) + 0.03 * y * x


def test_a_fit_follows_any_bend_its_points_show():
    """What one polynomial over the whole skin could not: tight bends of both signs side by side (a printed spline
    mount's, a wrist's), met within hundredths of a millimetre, the normals with them."""
    xy = np.random.default_rng(2).uniform(-0.04, 0.04, (6000, 2))
    field = fit_height(np.c_[xy, bends(xy)])
    grid = np.stack(np.meshgrid(np.linspace(-0.036, 0.036, 37), np.linspace(-0.036, 0.036, 37)), -1).reshape(-1, 2)
    assert np.abs(field(grid) - bends(grid)).max() < 3e-5
    step = 1e-6
    slope = np.stack([(bends(grid + [step, 0]) - bends(grid - [step, 0])) / (2 * step),
                      (bends(grid + [0, step]) - bends(grid - [0, step])) / (2 * step)], axis=1)
    assert np.abs(field.gradient(grid) - slope).max() < 0.015   # 0.9 degrees, at the edge of what was measured


def test_a_fit_is_as_stiff_as_its_points_noise_and_no_stiffer_than_the_skin():
    rng = np.random.default_rng(3)
    xy = rng.uniform(-0.04, 0.04, (6000, 2))
    grid = np.stack(np.meshgrid(np.linspace(-0.036, 0.036, 37), np.linspace(-0.036, 0.036, 37)), -1).reshape(-1, 2)
    clean = fit_height(np.c_[xy, bends(xy)])
    noisy = fit_height(np.c_[xy, bends(xy) + rng.normal(0, 0.0003, len(xy))])
    assert noisy.stiffness > clean.stiffness
    assert np.sqrt(np.mean((noisy(grid) - bends(grid)) ** 2)) < 0.0001   # a third of one point's noise
    # holds that each sit their own height off (the arm's error at their pose) are not chased step by step: held
    # out hold by hold, the field through four quadrants 0.2 mm apart stays smoother than through any one of them
    hold = (xy[:, 0] > 0).astype(int) + 2 * (xy[:, 1] > 0)
    stepped = np.c_[xy, cylinder(xy) + np.array([0.0001, -0.0001, -0.0001, 0.0001])[hold]]
    assert fit_height(stepped, groups=hold).stiffness > fit_height(stepped).stiffness
    assert np.abs(fit_height(stepped, groups=hold)(grid) - cylinder(grid)).max() < 0.0003


def test_where_nothing_was_measured_the_field_runs_on_as_a_plane():
    xy = np.random.default_rng(4).uniform([-0.04, -0.04], [0.0, 0.04], (3000, 2))   # the left half only
    field = fit_height(np.c_[xy, cylinder(xy)], extent=(-0.04, -0.04, 0.04, 0.04))
    right = np.stack(np.meshgrid(np.linspace(0.012, 0.04, 15), np.linspace(-0.03, 0.03, 13)), -1).reshape(-1, 2)
    assert np.ptp(field.gradient(right), axis=0).max() < 0.05 and np.abs(field(right)).max() < 0.01
    past = field([[0.06, 0.0], [0.08, 0.0], [0.10, 0.0]])   # and past its extent, along the plane it left on
    assert np.isclose(past[2] - past[1], past[1] - past[0]) and np.allclose(field.gradient([[0.10, 0.0]]),
                                                                            field.gradient([[0.04, 0.0]]))


def test_a_field_is_kept_and_read_back_and_an_older_pages_polynomial_is_read_as_the_same_skin():
    xy = np.random.default_rng(5).uniform(-0.03, 0.03, (2000, 2))
    field = fit_height(np.c_[xy, bends(xy)])
    back = HeightField.from_dict(field.as_dict())
    assert np.array_equal(back(xy), field(xy)) and back.stiffness == field.stiffness and back.extent == field.extent
    assert HeightField().flat and not field.flat and HeightField.from_dict(HeightField().as_dict()).flat
    # a page record written before the spline: h = c . (x/s)^i (y/s)^j, constant and linear terms first
    old = {"degree": 2, "coeffs": [0.001, 0.002, -0.001, -0.004, 0.0005, -0.003], "scale": 0.03,
           "extent": [-0.03, -0.04, 0.03, 0.04]}
    x, y = (xy / 0.03).T
    was = 0.001 + 0.002 * x - 0.001 * y - 0.004 * x * x + 0.0005 * x * y - 0.003 * y * y
    assert np.abs(HeightField.from_dict(old)(xy) - was).max() < 1e-6


def test_the_chart_unrolls_a_cylinder_to_its_arc_lengths():
    xy = np.stack(np.meshgrid(np.linspace(-0.022, 0.022, 23), np.linspace(-0.045, 0.045, 31)), -1).reshape(-1, 2)
    field = fit_height(np.c_[xy, cylinder(xy)])
    chart = unfold(field)
    for x in (0.01, 0.018, -0.015):
        u = chart.to_chart([[x, 0.02]])[0]
        assert abs(u[0] - R * np.arcsin(x / R)) < 0.0002 and abs(u[1] - 0.02) < 0.0002   # across: the arc
    back = chart.to_plane([[0.018, -0.03]])[0]
    assert abs(R * np.arcsin(back[0] / R) - 0.018) < 0.0002 and abs(back[1] + 0.03) < 0.0002


def test_a_curved_surface_lifts_print_points_along_their_own_normals():
    xy = np.stack(np.meshgrid(np.linspace(-0.022, 0.022, 23), np.linspace(-0.045, 0.045, 31)), -1).reshape(-1, 2)
    s = PageSurface(np.eye(4), fit_height(np.c_[xy, cylinder(xy)]))
    arc = 0.016   # 16 mm round the arm from the crest
    points, normals = s.lift([[arc, 0.01]], 0.003)
    angle = arc / R
    expect_n = np.array([np.sin(angle), 0.0, np.cos(angle)])
    expect_p = np.array([R * np.sin(angle), 0.01, R * np.cos(angle) - R]) + 0.003 * expect_n
    assert np.allclose(normals[0], expect_n, atol=0.003) and np.allclose(points[0], expect_p, atol=0.0002)
    gap, n = s.height_over(points[0])
    assert abs(gap - 0.003) < 0.0001 and np.allclose(n, expect_n, atol=0.003)
    assert np.allclose(s.moved(np.eye(4)).lift([[arc, 0.01]], 0.003)[0], points)
    again = PageSurface.from_dict(np.eye(4), s.as_dict())
    assert np.allclose(again.lift([[arc, 0.01]], 0.003)[0], points)
    assert HeightField().flat and not s.flat


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_line_meets_the_skin_where_a_pen_down_its_axis_would_not_where_the_normal_would(sign):
    """A pen 10 mm over a forearm's flank, tilted 15 deg off the skin's normal there, comes down where its axis meets
    the skin (PageSurface.along), about 10 mm x sin(15 deg) from the normal's foot (PageSurface.foot); the line's
    direction either way along it."""
    xy = np.stack(np.meshgrid(np.linspace(-0.022, 0.022, 23), np.linspace(-0.045, 0.045, 31)), -1).reshape(-1, 2)
    s = PageSurface(np.eye(4), fit_height(np.c_[xy, cylinder(xy)]))
    on, n = s.lift([[0.012, 0.005]])
    on, n = on[0], n[0]
    tilt = np.radians(15.0)
    side = np.cross(n, [0.0, 1.0, 0.0])
    axis = -(np.cos(tilt) * n + np.sin(tilt) * side)   # into the skin
    tip = on - 0.010 * axis
    uv, dist = s.along(tip, sign * axis)
    assert np.allclose(uv, s.foot(on)[0], atol=1e-5) and abs(dist - 0.010) < 1e-5
    assert np.linalg.norm(s.foot(tip)[0] - uv) > 0.0015   # the normal's foot, ~2 mm aside on this curve


def test_past_the_fields_extent_a_point_is_measured_from_the_plane():
    """2026-10-08: on a skin pinned over a holder the field's polynomial, carried out to the arm's rest, put the pen
    under the standoff and a resume tried to lift from the rest pose's joint limit."""
    xy = np.stack(np.meshgrid(np.linspace(-0.022, 0.022, 23), np.linspace(-0.045, 0.045, 31)), -1).reshape(-1, 2)
    s = PageSurface(np.eye(4), fit_height(np.c_[xy, cylinder(xy)], extent=(-0.022, -0.045, 0.022, 0.045)))
    gap, n = s.height_over([0.03, -0.12, 0.10])
    assert gap == 0.10 and np.allclose(n, [0.0, 0.0, 1.0])
    inside = s.height_over([0.0, 0.0, 0.003])
    assert abs(inside[0] - 0.003) < 0.0001


def test_far_over_a_curved_skin_a_point_reads_its_height_over_the_nearest_skin():
    """2026-10-23: a tip 42 mm over a forearm's field ran the foot's fixed point off the fitted extent into the
    polynomial's overflow; the NaN height held a landing as one at the skin."""
    xy = np.stack(np.meshgrid(np.linspace(-0.020, 0.020, 21), np.linspace(-0.030, 0.030, 31)), -1).reshape(-1, 2)
    s = PageSurface(np.eye(4), fit_height(np.c_[xy, cylinder(xy)], extent=(-0.020, -0.030, 0.020, 0.030)))
    for x in (-0.019, -0.012, 0.0, 0.015):
        for z in (0.003, 0.020, 0.040, 0.060, 0.100):
            point = [x, 0.01, float(cylinder([x, 0.01])[0]) + z]
            true = np.hypot(point[0], point[2] + R) - R   # to the cylinder's axis, less its radius
            gap, n = s.height_over(point)
            assert np.isfinite(gap) and abs(gap - true) < 0.0003, (x, z, gap, true)
            assert np.isclose(np.linalg.norm(n), 1.0)


def test_many_points_heights_found_together_are_each_points_own():
    """Near the skin, far over it (the fixed point runs away), past the field's extent, and over a flat page."""
    rng = np.random.default_rng(2)
    xy = rng.uniform([-0.02, -0.04], [0.02, 0.04], (800, 2))
    field = fit_height(np.c_[xy, cylinder(xy)], extent=(-0.02, -0.04, 0.02, 0.04))
    base = np.eye(4)
    base[:3, 3] = [0.3, 0.05, 0.004]
    points = np.c_[rng.uniform([-0.03, -0.05], [0.03, 0.05], (60, 2)), rng.uniform(-0.002, 0.06, 60)] + base[:3, 3]
    for s in (PageSurface(base, field), PageSurface(base)):
        assert np.allclose(s.heights_over(points), [s.height_over(p)[0] for p in points], rtol=0, atol=1e-12)


def test_a_field_without_a_hold_is_the_fit_made_afresh_without_it():
    """held_out takes a hold's part out of the whole set's normal equations; the field it gives is the one fit_height
    gives through the other holds' points, stray points among them left out round by round alike."""
    rng = np.random.default_rng(5)
    centres = np.stack(np.meshgrid([-0.015, 0.0, 0.015], [-0.03, 0.0, 0.03]), -1).reshape(-1, 2)
    xy = np.concatenate([c + rng.uniform(-0.015, 0.015, (300, 2)) for c in centres])
    hold = np.repeat(np.arange(len(centres)), 300)
    pts = np.c_[xy, cylinder(xy) + rng.normal(0, 0.0002, len(xy))]
    pts[::40, 2] += 0.004                                     # glare: points far off the skin in every hold
    weights = np.where(np.arange(len(pts)) % 300 == 0, 50.0, 1.0)
    whole = fit_height(pts, weights, groups=hold)
    alone = held_out(pts, weights, hold, whole)
    grid = np.stack(np.meshgrid(np.linspace(-0.03, 0.03, 21), np.linspace(-0.045, 0.045, 21)), -1).reshape(-1, 2)
    for k in (0, 4, 8):                                       # a corner, the centre, the far corner
        rest = hold != k
        afresh = fit_height(pts[rest], weights[rest], extent=whole.extent, groups=hold[rest], stiffness=whole.stiffness)
        assert np.abs(alone[k](grid) - afresh(grid)).max() < 1e-9
    assert np.abs(alone[0](grid) - whole(grid)).max() > 1e-5   # the corner's own skin is what the whole fit adds


def test_the_shared_unknowns_border_the_banded_solve():
    """A camera's turn every point shares (curved.camera_tilt) is solved with the fields: the banded block's border."""
    rng = np.random.default_rng(6)
    centres = np.stack(np.meshgrid([-0.012, 0.0, 0.012], [-0.02, 0.0, 0.02]), -1).reshape(-1, 2)
    hold = np.repeat(np.arange(len(centres)), 400)
    xy = centres[hold] + rng.uniform(-0.015, 0.015, (len(hold), 2))
    d = xy - centres[hold]
    z = cylinder(xy) + 0.02 * d[:, 0] - 0.01 * d[:, 1]         # each hold's skin turned about its own tip
    extent = (*xy.min(axis=0), *xy.max(axis=0))
    fields, turn = fit_fields(z, np.ones(len(z)), [(np.arange(len(z)), xy, extent)], np.c_[-d[:, 1], d[:, 0]],
                              groups=hold)
    assert np.allclose(turn, [0.01, 0.02], atol=2e-4)
    assert np.abs(fields[0](xy) - cylinder(xy)).max() < 0.0002


def test_value_and_gradient_and_lift_local_match_separate_calls():
    xy = np.stack(np.meshgrid(np.linspace(-0.022, 0.022, 23), np.linspace(-0.045, 0.045, 31)), -1).reshape(-1, 2)
    field = fit_height(np.c_[xy, cylinder(xy)])
    h, g = field.value_and_gradient(xy)
    np.testing.assert_array_equal(h, field(xy))
    np.testing.assert_array_equal(g, field.gradient(xy))
    pose = np.eye(4)
    pose[:3, 3] = [0.25, -0.04, 0.012]
    s = PageSurface(pose, field)
    uv = np.array([[0.0, 0.0], [0.012, -0.02], [-0.015, 0.01]])
    local, normals = s.lift_local(uv)
    pts, ns = s.lift(uv)
    np.testing.assert_array_equal(pts, local @ pose[:3, :3].T + pose[:3, 3])
    np.testing.assert_array_equal(ns, normals @ pose[:3, :3].T)


def test_fit_height_and_held_out_handle_single_or_mod_folds_colliding_groups():
    """Groups congruent mod FOLDS (e.g. holds 0 and 5 after intervening holds drop out) or a single surviving
    group previously collapsed into one fold and crashed _Normal.solve with a singular zero matrix."""
    rng = np.random.default_rng(7)
    xy = rng.uniform([-0.02, -0.03], [0.02, 0.03], (400, 2))
    pts = np.c_[xy, cylinder(xy) + rng.normal(0, 0.0001, len(xy))]
    colliding = np.where(xy[:, 0] < 0, 0, 5)
    field_two = fit_height(pts, groups=colliding)
    assert np.max(np.abs(field_two(xy) - cylinder(xy))) < 0.0003
    single = np.zeros(len(pts), int)
    field_one = fit_height(pts, groups=single)
    assert np.max(np.abs(field_one(xy) - cylinder(xy))) < 0.0003
    assert held_out(pts, np.ones(len(pts)), single, field_one) == {}


def test_grouped_fold_errors_on_a_level_offset_surface():
    rng = np.random.default_rng(7)
    xy = rng.uniform(-0.02, 0.02, (400, 2))
    pts = np.c_[xy, np.full(len(xy), 0.001)]
    height = fit_height(pts, groups=np.where(xy[:, 0] < 0, 0, 5))
    np.testing.assert_allclose(height(xy), pts[:, 2], atol=1e-8)


def test_foot_does_not_clamp_points_in_the_chart_margin_collar():
    """Points in the 5 mm chart-margin collar outside extent previously matched `over` but failed `fitted`,
    clamping flat-plane feet onto EXTENT and creating a 5 mm discontinuity on curved surfaces."""
    flat = PageSurface(np.eye(4))
    for x in (0.052, 0.054, -0.053):
        uv, gap, n = flat.foot([x, 0.0, 0.003])
        np.testing.assert_allclose(uv, [x, 0.0], atol=1e-12)
        assert gap == pytest.approx(0.003) and np.allclose(n, [0.0, 0.0, 1.0])
    uv_along, dist = flat.along([0.053, 0.0, 0.010], [0.0, 0.0, -1.0])
    np.testing.assert_allclose(uv_along, [0.053, 0.0], atol=1e-12)
    assert dist == pytest.approx(0.010)
    xy = np.stack(np.meshgrid(np.linspace(-0.020, 0.020, 21), np.linspace(-0.030, 0.030, 31)), -1).reshape(-1, 2)
    curved = PageSurface(np.eye(4), fit_height(np.c_[xy, cylinder(xy)], extent=(-0.020, -0.030, 0.020, 0.030)))
    for y in (0.032, 0.034, 0.036):
        uv, gap, _ = curved.foot([0.0, y, 0.003])
        assert uv[1] == pytest.approx(y, abs=1e-4) and gap == pytest.approx(0.003, abs=1e-4)


def test_a_collar_shadow_can_converge_inside_or_run_away():
    xy = np.stack(np.meshgrid(np.linspace(-0.020, 0.020, 21), np.linspace(-0.030, 0.030, 31)), -1).reshape(-1, 2)
    surface = PageSurface(np.eye(4), fit_height(np.c_[xy, cylinder(xy)]))
    low, high = [0.021, 0., 0.003], [0.021, 0., 0.055]
    # The low point's normal meets the cylinder inside the edge, between grid points.
    x = R * low[0] / np.hypot(low[0], R + low[2])
    np.testing.assert_allclose(surface.foot(low)[0], surface.chart.to_chart([[x, 0.]])[0], atol=2e-5)
    slow = [0.021, 0., 0.017]  # still converging inside the measured field at the iteration limit
    x = R * slow[0] / np.hypot(slow[0], R + slow[2])
    np.testing.assert_allclose(surface.foot(slow)[0], surface.chart.to_chart([[x, 0.]])[0], atol=2e-5)
    np.testing.assert_allclose(surface.foot(high)[0], surface.chart.to_chart(surface._nearest(high))[0])
    assert surface.height_over(high)[0] == high[2]


def test_flat_feet_preserve_gap_dtype_and_invalid_projection():
    flat = PageSurface(np.eye(4))
    xy, gaps, normals = flat._feet(np.empty((0, 3), dtype=np.float32))
    assert (xy.shape, gaps.shape, normals.shape) == ((0, 2), (0,), (0, 3))
    assert (xy.dtype, gaps.dtype, normals.dtype) == (np.float32, np.float64, np.float64)
    xy, gaps, _ = flat._feet(np.array([[0., 0., np.nan]]))
    np.testing.assert_equal(xy[0], flat.height.extent[:2])  # the nearest-grid fallback on invalid height
    assert np.isnan(gaps[0])


def test_fit_fields_extra_penalty_pins_rank_deficient_axis_and_keeps_none_exact():
    """An optional PSD extra_penalty regularizes a rank-deficient shared unknown without perturbing an
    orthogonal identifiable direction; extra_penalty=None stays bit-identical to the default."""
    rng = np.random.default_rng(11)
    centres = np.array([[-0.015, 0.0], [0.015, 0.0]])
    hold = np.repeat(np.arange(2), 400)
    xy = centres[hold] + rng.uniform(-0.018, 0.018, (len(hold), 2))
    d = xy - centres[hold]
    # Cylinder tilted in y: without penalty, w_x (col 0) leaks into the plane slope y.
    z = cylinder(xy) + 0.12 * xy[:, 1] + 0.015 * d[:, 0] - 0.010 * d[:, 1]
    extent = (*xy.min(axis=0), *xy.max(axis=0))
    extra = np.c_[-d[:, 1], d[:, 0]]
    w = np.ones(len(z))
    f_def, t_def = fit_fields(z, w, [(np.arange(len(z)), xy, extent)], extra, groups=hold)
    f_none, t_none = fit_fields(z, w, [(np.arange(len(z)), xy, extent)], extra, groups=hold, extra_penalty=None)
    np.testing.assert_array_equal(t_def, t_none)
    np.testing.assert_array_equal(f_def[0].coeffs, f_none[0].coeffs)

    pen = np.diag([float(w.sum()) * 0.004 ** 2, 0.0])
    _, t_pen = fit_fields(z, w, [(np.arange(len(z)), xy, extent)], extra, groups=hold, extra_penalty=pen)
    assert abs(t_pen[0]) < 1e-5
    assert t_pen[1] == pytest.approx(0.015, abs=3e-4)

    with pytest.raises(ValueError, match="extra_penalty"):
        fit_fields(z, w, [(np.arange(len(z)), xy, extent)], extra, groups=hold, extra_penalty=np.eye(3))
