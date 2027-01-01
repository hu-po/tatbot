"""tatbot_motion.surface: a page that may bend, flat as the plane, a curve as its arc lengths."""
import numpy as np
from tatbot_motion.surface import HeightField, PageSurface, fit_height

R = 0.040   # a forearm's radius


def cylinder(xy):   # a forearm along page y, its crest along x = 0, falling off across x
    xy = np.atleast_2d(xy)
    return np.sqrt(R ** 2 - xy[:, 0] ** 2) - R


def bends(xy):   # no one shape: a crest that rolls into a shelf on one side, a trough and a second rise on the other
    x, y = np.atleast_2d(xy).T
    return 0.006 * np.exp(-(x / 0.012) ** 2) - 0.003 * np.exp(-((x - 0.022 - 0.1 * y) / 0.007) ** 2) + 0.03 * y * x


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


def test_past_the_fields_extent_a_point_is_measured_from_the_plane():
    """2026-10-08: on a skin pinned over a holder the field's polynomial, carried out to the arm's rest, put the pen
    under the standoff and a resume tried to lift from the rest pose's joint limit."""
    xy = np.stack(np.meshgrid(np.linspace(-0.022, 0.022, 23), np.linspace(-0.045, 0.045, 31)), -1).reshape(-1, 2)
    s = PageSurface(np.eye(4), fit_height(np.c_[xy, cylinder(xy)]))
    gap, n = s.height_over([0.03, -0.12, 0.10])
    assert gap == 0.10 and np.allclose(n, [0.0, 0.0, 1.0])
    inside = s.height_over([0.0, 0.0, 0.003])
    assert abs(inside[0] - 0.003) < 0.0001


def test_far_over_a_curved_skin_a_point_reads_its_height_over_the_nearest_skin():
    """2026-10-23: a tip 42 mm over a forearm's field ran the foot's fixed point off the fitted extent into the
    polynomial's overflow; the NaN height held a landing as one at the skin."""
    xy = np.stack(np.meshgrid(np.linspace(-0.020, 0.020, 21), np.linspace(-0.030, 0.030, 31)), -1).reshape(-1, 2)
    s = PageSurface(np.eye(4), fit_height(np.c_[xy, cylinder(xy)]))
    for x in (-0.019, -0.012, 0.0, 0.015):
        for z in (0.003, 0.020, 0.040, 0.060, 0.100):
            point = [x, 0.01, float(cylinder([x, 0.01])[0]) + z]
            true = np.hypot(point[0], point[2] + R) - R   # to the cylinder's axis, less its radius
            gap, n = s.height_over(point)
            assert np.isfinite(gap) and abs(gap - true) < 0.0003, (x, z, gap, true)
            assert np.isclose(np.linalg.norm(n), 1.0)
