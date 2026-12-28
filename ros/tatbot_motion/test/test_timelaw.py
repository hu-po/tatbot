"""The time laws ported from the retired scripts/lib/pen_path.py keep their tested behaviour."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from tatbot_motion import plan
from tatbot_motion import timelaw as tl
from tatbot_motion.surface import HeightField, PageSurface

PERIOD = 0.0025


def _off_polyline(points, poly):
    """Largest distance from any point to the polyline (m)."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    worst = 0.0
    for p in points:
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-30), 0.0, 1.0)
        worst = max(worst, float(np.linalg.norm(a + t[:, None] * ab - p, axis=1).min()))
    return worst


def _hatch_stroke():
    return np.array([[0.0, 0.0], [0.006, 0.0], [0.006, 0.0005], [0.0, 0.0005]])


def test_time_law_totals_and_continuity():
    length = 0.0572
    t, s, sdot = tl.time_law(length, 120.0, 2.0, PERIOD)
    assert len(t) == 48000
    assert t[0] == pytest.approx(PERIOD) and t[-1] == pytest.approx(120.0)
    assert s[-1] == pytest.approx(length, abs=1e-12)
    assert np.all(np.diff(s) >= -1e-15)
    cruise = length / 118.0
    assert sdot.max() == pytest.approx(cruise, rel=1e-12)
    assert sdot[-1] == pytest.approx(0.0, abs=1e-9)
    assert np.abs(np.diff(sdot)).max() < cruise * 0.01
    assert np.abs(np.diff(s) / PERIOD - 0.5 * (sdot[1:] + sdot[:-1])).max() < cruise * 0.01
    with pytest.raises(ValueError):
        tl.time_law(length, 3.0, 2.0, PERIOD)


def test_time_law_acceleration_stays_within_the_quintic_peak():
    length, duration, ease = 0.02, 8.0, 2.0
    _, _, sdot = tl.time_law(length, duration, ease, PERIOD)
    cruise = length / (duration - ease)
    accel = np.abs(np.diff(sdot)) / PERIOD
    assert accel.max() <= tl.QUINTIC_PEAK * cruise / ease * 1.01


def test_resample_by_arclength_hits_vertices_and_trim_keeps_the_rest():
    poly = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]])
    points, tangents = tl.resample_polyline_by_arclength(poly, np.array([0.0, 0.5, 1.0, 2.0, 3.0]))
    assert np.allclose(points, [[0, 0], [0.5, 0], [1, 0], [1, 1], [1, 2]])
    assert np.allclose(tangents[1], [1, 0]) and np.allclose(tangents[-1], [0, 1])
    trimmed = tl.trim_polyline(poly, 1.5)
    assert np.allclose(trimmed, [[1.0, 0.5], [1.0, 2.0]])
    assert tl.polyline_length(trimmed) == pytest.approx(1.5)
    assert tl.trim_polyline(poly, 0.0) is poly or np.array_equal(tl.trim_polyline(poly, 0.0), poly)
    dot = np.array([[0.2, 0.3]])
    np.testing.assert_array_equal(tl.trim_polyline(dot, 0.001), dot)


def test_corner_speed_limits_isolated_corner_and_dense_arc():
    retime = tl.Retime()
    poly = np.array([[0.0, 0.0], [0.005, 0.0], [0.005, 0.005]])
    arc, turn = tl.polyline_turn_angles(poly)
    caps = tl.corner_speed_limits(arc, turn, 0.003, retime.corner_accel_m_s2, retime.window_s)
    assert caps[0] == caps[2] == 0.003
    assert caps[1] == pytest.approx(retime.corner_accel_m_s2 * retime.window_s / (math.pi / 2), rel=1e-6)
    radius = 0.0002
    angles = np.radians(np.arange(0.0, 180.0, 2.0))
    arc_poly = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
    poly = np.concatenate([[[radius + 0.005, 0.0]], arc_poly[::-1], [[-radius - 0.005, 0.0]]])
    arc, turn = tl.polyline_turn_angles(poly)
    caps = tl.corner_speed_limits(arc, turn, 0.003, retime.corner_accel_m_s2, retime.window_s)
    middle = caps[len(caps) // 2]
    assert 0.5 * math.sqrt(retime.corner_accel_m_s2 * radius) < middle < 1.5 * math.sqrt(retime.corner_accel_m_s2 * radius)
    doubled = np.repeat(np.array([[0.0, 0.0], [0.005, 0.0], [0.005, 0.005]]), 2, axis=0)
    _, turn2 = tl.polyline_turn_angles(doubled)
    assert np.count_nonzero(turn2) == 1 and turn2.max() == pytest.approx(math.pi / 2)


def test_accel_limited_speeds_respect_budget_and_rest_ends():
    arc = np.linspace(0.0, 0.03, 3001)
    caps = np.full(len(arc), 0.010)
    v = tl.accel_limited_speeds(arc, caps, 0.010, v_start=0.0, v_end=0.0)
    assert v[0] == 0.0 and v[-1] == 0.0 and v.max() == pytest.approx(0.010)
    implied = (v[1:] ** 2 - v[:-1] ** 2) / (2.0 * np.diff(arc))
    assert np.abs(implied).max() <= 0.010 + 1e-9
    s_curve = tl.accel_limited_speeds(arc, caps, 0.010, v_start=0.0, v_end=0.0, jerk=0.05)
    assert np.all(s_curve <= v + 1e-12)
    implied_s = (s_curve[1:] ** 2 - s_curve[:-1] ** 2) / (2.0 * np.diff(arc))
    plateau = np.flatnonzero(s_curve >= 0.010 - 1e-12)
    assert len(plateau) and abs(implied_s[plateau[0] - 1]) < 0.002


def test_corner_time_law_keeps_the_plain_law_on_a_straight_stroke():
    straight = np.array([[0.0, 0.0], [0.012, 0.0]])
    t, s, _ = tl.time_law(0.012, 0.012 / 0.003 + 2.0, 2.0, PERIOD)
    t2, s2, _, info = tl.corner_time_law(straight, 0.003, 2.0, PERIOD, tl.Retime())
    np.testing.assert_array_equal(t2, t)
    np.testing.assert_array_equal(s2, s)
    assert info["added_s"] == 0.0 and info["limited_vertices"] == 0


def test_corner_time_law_slows_corners_preserves_geometry_and_respects_the_budget():
    stroke = _hatch_stroke()
    retime = tl.Retime()
    length = tl.polyline_length(stroke)
    t, s, _, info = tl.corner_time_law(stroke, 0.003, 2.0, PERIOD, retime)
    plain_t, _, _ = tl.time_law(length, length / 0.003 + 2.0, 2.0, PERIOD)
    assert info["limited_vertices"] == 2 and info["added_s"] == pytest.approx(t[-1] - plain_t[-1])
    assert s[-1] == length and np.all(np.diff(s) >= 0.0)
    points, _ = tl.resample_polyline_by_arclength(stroke, s)
    assert _off_polyline(points, stroke) < 1e-12
    speed = np.gradient(s, PERIOD)
    arc, turn = tl.polyline_turn_angles(stroke)
    caps = tl.corner_speed_limits(arc, turn, 0.003, retime.corner_accel_m_s2, retime.window_s)
    for vertex in (1, 2):
        row = int(np.argmin(np.abs(s - arc[vertex])))
        assert speed[row] < caps[vertex] * 1.5 + 5e-5
    assert speed[0] < 1e-4 and abs(speed[-1]) < 1e-4
    assert speed.max() <= 0.003 + 1e-5
    accel = np.gradient(speed, PERIOD)
    away = np.ones(len(s), dtype=bool)
    for vertex in (1, 2):
        away &= np.abs(s - arc[vertex]) > 2e-5
    assert np.abs(accel[away]).max() < retime.corner_accel_m_s2 * 1.2


def test_corner_time_law_keeps_the_tail_ease_and_never_shortens_a_gentle_corner():
    """Tail ticks of a quintic ease move under 1e-9 m each; dropping the endpoint from the dilation grid
    chopped 10-47 ms off the ease-out and made gentle limited corners finish faster than a straight line."""
    retime = tl.Retime()
    angle = math.radians(10.0)
    gentle = np.array([[0.0, 0.0], [0.01, 0.0], [0.01 + 0.01 * math.cos(angle), 0.01 * math.sin(angle)]])
    length = tl.polyline_length(gentle)
    plain_t, _, _ = tl.time_law(length, length / 0.0035 + 2.0, 2.0, PERIOD)
    t, s, _, info = tl.corner_time_law(gentle, 0.0035, 2.0, PERIOD, retime)
    assert info["limited_vertices"] == 1
    assert info["added_s"] > 0.0
    assert t[-1] > plain_t[-1]
    assert s[-1] == pytest.approx(length)


def _z_rotations(angles):
    return np.stack([tl.axis_rotation([0., 0., 1.], angle) for angle in angles])


@pytest.mark.parametrize(("vertex", "noise"), [(0, 0.), (1, 0.), (2, 0.), (2, 1e-15)])
def test_repeated_vertex_inherits_the_moving_chord_rate(vertex, noise):
    arc = np.array([0., 0.005, 0.010])
    angles = np.array([0., 0.100, 0.195])
    repeated = np.insert(arc, vertex + 1, arc[vertex])
    rotations = _z_rotations(np.insert(angles, vertex + 1, angles[vertex] + noise))
    # Check both the vertex grid and a refined grid, including the zero-width interval.
    refined = np.sort(np.r_[repeated, 0.0025, 0.0075])
    for grid, source in ((repeated, None), (refined, repeated)):
        mids = 0.5 * (grid[:-1] + grid[1:])
        expected = np.sin(np.diff(angles)) / np.diff(arc)
        rates = tl.rotation_rates(rotations, grid, rotation_arc=source)
        np.testing.assert_array_equal(rates[:, :2], 0.)
        np.testing.assert_allclose(rates[:, 2], np.where(mids < arc[1], expected[0], expected[1]))
    args = (0.0035, 0.5, PERIOD, tl.Retime())
    clean = tl.corner_time_law(arc[:, None], *args, rotations=_z_rotations(angles), omega_max=0.375)
    actual = tl.corner_time_law(repeated[:, None], *args, rotations=rotations, omega_max=0.375)
    assert actual[3] == clean[3]
    for a, b in zip(actual[:3], clean[:3], strict=True):
        np.testing.assert_array_equal(a, b)


def test_rotation_rates_with_no_moving_chords():
    rates = tl.rotation_rates(_z_rotations([0., 1e-15]), np.zeros(4), rotation_arc=np.zeros(2))
    np.testing.assert_array_equal(rates, np.zeros((3, 3)))


def test_steady_turn_is_limited_by_angular_speed_alone():
    arc = np.array([0., 0.005, 0.010])
    angle_per_m = 2.0
    rotations = _z_rotations(angle_per_m * arc)
    args = (arc[:, None], 0.004, 0.5, PERIOD, tl.Retime())
    _, _, _, uncapped = tl.corner_time_law(*args, rotations=rotations)
    omega_max = 0.004
    t, s, _, info = tl.corner_time_law(*args, rotations=rotations, omega_max=omega_max)
    assert uncapped["added_s"] == 0.
    assert info["added_s"] > 0.
    omega = angle_per_m * np.diff(s) / np.diff(t)
    assert omega.max() == pytest.approx(omega_max, rel=1e-4)
    assert info["limited_vertices"] == len(arc)


@pytest.mark.parametrize("omega_max", [0., -0.1])
def test_nonpositive_angular_speed_leaves_the_angular_acceleration_limit_active(omega_max):
    arc = np.array([0., 0.005, 0.010])
    rotations = _z_rotations([0., 0., 0.1])
    args = (arc[:, None], 0.0035, 0.5, PERIOD, tl.Retime())
    expected = tl.corner_time_law(*args, rotations=rotations)
    actual = tl.corner_time_law(*args, rotations=rotations, omega_max=omega_max)
    assert expected[3]["added_s"] > 0.
    assert actual[3] == expected[3]
    for a, b in zip(actual[:3], expected[:3], strict=True):
        np.testing.assert_array_equal(a, b)


def _boxcar_along(v, arc, half_m):
    """The straight line through the rows within half_m of each row's arc length, there: the pen-lean smoother the
    planner had until 2026-12-17. Its line jumps where a row crosses the window's edge, so a vertex placed just
    inside it turns the pen on a chord as short as the test likes: the short-chord turns these tests give the time
    law. The planner's kernel no longer makes them, but a time law must still bear one."""
    def window(x):
        c = np.cumsum(x, axis=0)
        return np.concatenate([np.zeros((1, *c.shape[1:])), c])

    s = arc - arc[0]
    lo = np.searchsorted(arc, arc - half_m, side="left")
    hi = np.searchsorted(arc, arc + half_m, side="right")
    n, s1, s2 = ((c[hi] - c[lo]) for c in (window(x) for x in (np.ones_like(s), s, s * s)))
    sv, ssv = ((c[hi] - c[lo]) for c in (window(v), window(s[:, None] * v)))
    t1, t2 = s1 - n * s, s2 - 2.0 * s * s1 + n * s * s
    det = n * t2 - t1 * t1
    flat = det <= 1e-18 * np.maximum(n * n, 1.0)
    out = (sv * t2[:, None] - t1[:, None] * (ssv - s[:, None] * sv)) / np.where(flat, 1.0, det)[:, None]
    return np.where(flat[:, None], sv / n[:, None], out)


def _bottle_flank_stroke(ys):
    """A pressed stroke over the bottle fixture's flank at y in `ys`, the pen leaned 9 deg past its normals smoothed
    5 mm either side by _boxcar_along: (polyline, pen axes, the first axis's pen rotation)."""
    fixture = json.loads((Path(__file__).parent / "data/bottle-r33-ring.json").read_text())
    surface = PageSurface(fixture["base_from_page"], HeightField.from_dict(fixture["field"]))
    xy = [[0.018, y] for y in ys]
    poly, normals, _ = plan._surface_stroke({"points_m": xy}, surface, plan.PenDown(plan.PRESS, 0., 0.),
                                            0., 0., plan.PenLean(9.))   # at height 0 the path is the skin itself
    smoothed = _boxcar_along(normals, tl.arc_lengths(poly), 0.005)
    axes = plan.PenLean(9.).axes(smoothed, np.asarray(surface.base, float)[:3, 2])
    r_pen = plan._pen_rotation(axes[0], np.diag([1., -1., -1.]))
    return poly, axes, r_pen


def _rotary_law(poly, rotations):
    retime = tl.Retime(corner_accel_m_s2=0.050, angular_accel_rad_s2=0.5)
    return tl.corner_time_law(poly, 0.0035, 0.5, PERIOD, retime, rotations=rotations, omega_max=0.375)


def _assert_complete_stroke(t, s, speed, poly):
    assert np.isfinite([t, s, speed]).all()
    assert np.all(np.diff(t) > 0.) and np.all(np.diff(s) >= 0.)
    assert s[-1] == tl.arc_lengths(poly)[-1]


@pytest.mark.parametrize("eps", [1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12])
@pytest.mark.parametrize("reverse", [False, True], ids=["start-ease", "end-ease"])
def test_short_bottle_flank_turn_in_an_end_ease(eps, reverse):
    # This y is 5 mm of lifted arc from the start. Move it just inside the second
    # vertex's smoothing window so the short chord carries a turn even as eps shrinks.
    y = -0.010077667989188
    ys = [-0.015, -0.015 + 2.5 * eps, y + eps, 0.015]
    poly, axes, r_pen = _bottle_flank_stroke(ys[::-1] if reverse else ys)
    rotations = np.stack([plan._pen_rotation(a, r_pen) for a in axes])
    first, second = rotations[-2:] if reverse else rotations[:2]
    assert tl.rotation_angle(second @ first.T) > 0.003
    t, s, speed, _ = _rotary_law(poly, rotations)
    _assert_complete_stroke(t, s, speed, poly)
    assert t[-1] < 16.0


@pytest.mark.parametrize(("arc", "angles", "max_duration"), [
    ([0., 1e-10, 0.010], [0., 0.02, 0.02], 4.1),
    ([0., 0.010 - 1e-10, 0.010], [0., 0., 0.02], 4.1),
    ([0., 2e-6], [0., 0.05], 1.14),
], ids=["start-ease", "end-ease", "two-points"])
def test_short_rotary_chord_adds_turn_time_to_the_ease(arc, angles, max_duration):
    poly = np.asarray(arc)[:, None]
    t, s, speed, info = _rotary_law(poly, _z_rotations(angles))
    _assert_complete_stroke(t, s, speed, poly)
    assert t[-1] < max_duration
    # The short chord at cruise takes less than a tick. Allow that tick when
    # comparing its extra time with the time required by the rotary speed limit.
    assert info["added_s"] >= np.sin(angles[-1]) / 0.375 - PERIOD


@pytest.mark.parametrize("eps", [1e-6, 1e-8, 1e-10, 1e-12])
def test_short_chord_across_a_bottle_flank_turn(eps):
    # At this y the 5 mm smoothing window reaches the flank's 35th half-millimetre grid step.
    y = -0.00317946542382942
    poly, axes, r_pen = _bottle_flank_stroke([-0.015, y - eps, y + eps, 0.015])
    rotations = np.stack([plan._pen_rotation(a, r_pen) for a in axes])
    t, s, speed, _ = _rotary_law(poly, rotations)
    assert 15.40 < t[-1] < 15.50
    assert np.isfinite(speed).all() and np.all(np.diff(s) >= 0.)
    assert s[-1] == pytest.approx(tl.polyline_length(poly))
    # Use the draw leg's interpolated axes to measure the turn actually requested on each tick.
    tick_rotations = np.stack([plan._pen_rotation(a, r_pen) for a in plan._along(poly, axes, s)])
    turn = 2 * np.arcsin(np.linalg.norm(np.diff(tick_rotations, axis=0), axis=(1, 2)) / np.sqrt(8.))
    assert (turn / np.diff(t)).max() <= 0.375 * 1.0001  # per-chord rates use the small-angle approximation


def test_flat_corner_timing_is_independent_of_the_rotary_budget():
    args = (_hatch_stroke(), 0.003, 2., PERIOD, tl.Retime())
    expected = tl.corner_time_law(*args)
    actual = tl.corner_time_law(*args, rotations=None, omega_max=1e-6)
    assert actual[3]["duration_s"] == pytest.approx(6.796057503, abs=1e-8)
    assert actual[3] == expected[3]
    for a, b in zip(actual[:3], expected[:3], strict=True):
        assert a.tobytes() == b.tobytes()


def test_pen_up_leg_is_one_continuous_profile_on_the_exact_polyline():
    retime = tl.Retime()
    points = np.array([[0.30, 0.0, 0.15], [0.32, 0.01, 0.15], [0.32, 0.01, 0.125], [0.32, 0.01, 0.12]])
    r0 = np.eye(3)
    r1 = tl.axis_rotation([0.0, 0.0, 1.0], 0.2)
    p, r, chord = tl.pen_up_leg(points, r0, r1, [0.020, 0.010, 0.003], retime, PERIOD,
                                gentle_end=True, include_start=True, omega_max=math.radians(8.0))
    assert _off_polyline(p, points) < 1e-12
    np.testing.assert_allclose(p[0], points[0], atol=1e-12)
    np.testing.assert_allclose(p[-1], points[-1], atol=1e-12)
    assert sorted(set(chord.tolist())) == [0, 1, 2]
    speed = np.linalg.norm(np.gradient(p, PERIOD, axis=0), axis=1)
    assert speed[0] < 1e-4 and speed[-1] < 1e-4
    assert speed[chord == 0].max() <= 0.020 + 1e-5
    assert speed[chord == 1].max() <= 0.010 + 1e-5
    assert speed[chord == 2].max() <= 0.003 + 1e-5
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    assert speed[(arc > 0.001) & (arc < arc[-1] - 0.001)].min() > 1e-4
    np.testing.assert_allclose(r[chord > 0], np.repeat(r1[None], np.count_nonzero(chord > 0), axis=0), atol=1e-12)
    omega = np.array([tl.rotation_angle(b @ a.T) for a, b in zip(r[:-1], r[1:], strict=True)]) / PERIOD
    assert omega.max() <= math.radians(8.0) + 1e-6
    accel = np.linalg.norm(np.gradient(np.gradient(p, PERIOD, axis=0), PERIOD, axis=0), axis=1)
    assert accel[chord == 2][10:-3].max() < retime.touchdown_accel_m_s2 * 1.3
    # tangential acceleration within the pen-up budget (a vertex turns the direction inside the feedforward window)
    away = np.ones(len(p), bool)
    for boundary in np.flatnonzero(np.diff(chord)):
        away[max(0, boundary - 3):boundary + 4] = False
    assert np.abs(np.gradient(speed, PERIOD))[away][5:-5].max() < retime.pen_up_accel_m_s2 * 1.3
    with pytest.raises(ValueError):
        tl.pen_up_leg(np.array([points[1], points[1], points[2]]), r0, r1, [0.010, 0.003], retime, PERIOD)



@pytest.mark.parametrize("length_m", [2e-9, 1e-7, 5e-6, 1e-5])
def test_a_pen_up_leg_shorter_than_its_knot_step_still_moves(length_m):
    """A travel to where the pen already stands, off only by IK round-off, is a leg under one knot step: its
    two ends are at rest, so it needs an interior knot to move at all."""
    retime = tl.Retime()
    points = np.array([[0.30, 0.0, 0.15], [0.30 + length_m, 0.0, 0.15]])
    p, r, chord = tl.pen_up_leg(points, np.eye(3), np.eye(3), [0.05], retime, PERIOD)
    np.testing.assert_allclose(p[-1], points[-1], atol=1e-15)
    assert np.all(np.diff(p[:, 0]) >= 0.0) and np.all(chord == 0)
    assert len(p) * PERIOD < 0.25

def test_pen_up_turn_keeps_the_rotary_budget():
    """pen_path's rotary budget: a leg that turns 0.3 rad changes its angular velocity at <= alpha."""
    points = np.array([[0.30, 0.0, 0.15], [0.31, 0.0, 0.15]])
    r1 = tl.axis_rotation([0.0, 0.0, 1.0], 0.3)
    loose = tl.Retime(angular_accel_rad_s2=0.0)
    retime = tl.Retime()
    _, r_loose, _ = tl.pen_up_leg(points, np.eye(3), r1, [0.12], loose, PERIOD, omega_max=0.1396)
    _, r, _ = tl.pen_up_leg(points, np.eye(3), r1, [0.12], retime, PERIOD, omega_max=0.1396)
    assert len(r) > len(r_loose)
    omega = np.array([tl.rotation_angle(b @ a.T) for a, b in zip(r[:-1], r[1:], strict=True)]) / PERIOD
    window = tl.FEEDFORWARD_WINDOW_TICKS
    change = np.abs(omega[window:] - omega[:-window]) / (window * PERIOD)
    assert change.max() < retime.angular_accel_rad_s2 * 1.3


def test_feedforward_is_centred_and_continuous():
    t = np.arange(400) * PERIOD
    p = np.stack([0.01 * t, np.zeros_like(t), np.zeros_like(t)], axis=1)
    v = tl.feedforward(p, PERIOD)
    np.testing.assert_allclose(v[:, 0], 0.01, atol=1e-12)
    step = np.concatenate([np.zeros((50, 3)), p[:350]])
    v = tl.feedforward(step, PERIOD)
    assert np.abs(np.diff(v[:, 0])).max() <= 0.01 / tl.FEEDFORWARD_WINDOW_TICKS + 1e-12


def test_rotation_helpers():
    a, b = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    r = tl.align_rotation(a, b)
    np.testing.assert_allclose(r @ a, b, atol=1e-12)
    np.testing.assert_allclose(tl.align_rotation(a, -a) @ a, -a, atol=1e-12)
    axis, angle = tl.rotation_log(tl.axis_rotation([0.0, 0.6, 0.8], 0.7))
    np.testing.assert_allclose(axis, [0.0, 0.6, 0.8], atol=1e-12)
    assert angle == pytest.approx(0.7)
    mid = tl.rotation_slerp(np.eye(3), tl.axis_rotation([1.0, 0.0, 0.0], 1.0), [0.5])[0]
    assert tl.rotation_angle(mid) == pytest.approx(0.5)


@pytest.mark.parametrize("angle", [math.pi - 5e-7, math.pi + 5e-7])
def test_travel_turns_the_short_way_on_both_sides_of_a_half_turn(angle):
    axis = np.array([0.0, 0.6, -0.8])
    start = tl.axis_rotation([1.0, 0.0, 0.0], 0.4)
    target = tl.axis_rotation(axis, angle) @ start
    mid, end = tl.rotation_slerp(start, target, [0.5, 1.0])
    shortest = math.remainder(angle, 2 * math.pi)
    np.testing.assert_allclose(mid, tl.axis_rotation(axis, shortest / 2) @ start, atol=1e-9, rtol=0)
    np.testing.assert_allclose(end, target, atol=1e-9, rtol=0)
