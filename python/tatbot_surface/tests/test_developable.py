"""Tests for the developable cone mount surface."""

from __future__ import annotations

import json

import numpy as np
import pytest
from tatbot_surface.developable import Developable
from tatbot_surface.repo import repo_root

DESIGN = repo_root() / "cad" / "half-skin-mount-v4" / "design.json"
pytestmark = pytest.mark.skipif(not DESIGN.is_file(), reason="needs the half-skin mount's CAD design")


def _design() -> dict:
    return json.loads(DESIGN.read_text(encoding="utf-8"))


def test_rays_preserves_fractional_apex_for_integer_and_float32_coordinates():
    surface = Developable(_design(), unit=1e-3)
    expected_ray, expected_cross = surface.rays(0.0)
    assert expected_ray[1] == -surface.apex and expected_cross[2] == surface.apex

    for bad_x, want_ray, want_cross in (
        (0, expected_ray, expected_cross),
        (np.float32(0.0), expected_ray, expected_cross),
        (np.array([0], dtype=np.int64), expected_ray[None], expected_cross[None]),
    ):
        rays, cross = surface.rays(bad_x)
        np.testing.assert_allclose(rays, want_ray, atol=1e-15, rtol=0)
        np.testing.assert_allclose(cross, want_cross, atol=1e-15, rtol=0)


def test_curvature_accepts_sequence_offsets_like_wrap():
    surface = Developable(_design(), unit=1e-3)
    pts = np.array([[0.0, 0.0], [0.01, -0.01]])
    offsets = [0.0, surface.thickness]
    expected = np.array([
        surface.curvature(pts[0], offsets[0]),
        surface.curvature(pts[1], offsets[1]),
    ])
    np.testing.assert_allclose(surface.curvature(pts, offsets), expected, atol=1e-15, rtol=0)
