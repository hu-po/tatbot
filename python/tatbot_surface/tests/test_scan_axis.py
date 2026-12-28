"""The body's own long axis, which a scan plan's directions are measured from."""

import numpy as np
import pytest
from tatbot_surface.rig import axis_deg, load_body_rig, long_axis


def test_it_runs_down_each_arm_and_mirrors():
    left, right = long_axis((0.584, -0.010, 0.398)), long_axis((-0.584, -0.010, 0.398))
    assert left[0] > 0.9 and right[0] < -0.9   # out to the hand: the body at rest holds its arms out
    np.testing.assert_allclose(left * [-1, 1, 1], right, atol=0.02)
    assert np.linalg.norm(left) == pytest.approx(1.0)


@pytest.mark.parametrize("point", [(0.054, -0.037, 0.512), (0.0, 0.1, 0.2), (0.12, 0.0, -0.6)])
def test_it_runs_head_to_feet_elsewhere(point):
    assert load_body_rig().rest_vertices[..., 2].max() > 0.6   # Z is up at rest
    np.testing.assert_array_equal(long_axis(point), [0.0, 0.0, -1.0])


def test_the_angle_is_read_in_the_skins_own_frame():
    neck, out, u, v = (0.054, -0.037, 0.512), np.array([0, -1.0, 0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    assert axis_deg(neck, out, u, v) == pytest.approx(-90.0)
    assert axis_deg(neck, out, v, -u) == pytest.approx(180.0)
