"""Ink fidelity border registration uses exact 2D rotation rather than small-angle approximation."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from tatbot_contracts import ros_fidelity


def _to_image_px(points_m, extent_m, px_per_mm: float) -> np.ndarray:
    xmin, _, _, ymax = extent_m
    p = np.asarray(points_m, dtype=float).reshape(-1, 2)
    return np.c_[(p[:, 0] - xmin) * 1000 * px_per_mm, (ymax - p[:, 1]) * 1000 * px_per_mm]


@pytest.mark.parametrize("angle_deg", [20.0, 90.0])
def test_registered_uses_exact_rotation_for_nonzero_border_angle(monkeypatch, angle_deg):
    monkeypatch.setenv("TATBOT_REPO", str(Path(__file__).resolve().parents[2]))
    from tatbot_session.inspect import page_grid

    captured = {}
    cv2_stub = types.ModuleType("cv2")
    cv2_stub.INTER_LINEAR = 1

    def fake_remap(image, map_x, map_y, interpolation, **_kwargs):
        captured["map_x"], captured["map_y"] = map_x, map_y
        return image

    cv2_stub.remap = fake_remap
    monkeypatch.setitem(sys.modules, "cv2", cv2_stub)

    extent, ppm = (-0.02, -0.02, 0.02, 0.02), 2.0
    theta = float(np.radians(angle_deg))
    border = {"scale": [1.0, 1.0], "theta_rad": theta, "tx_m": 0.002, "ty_m": -0.001}
    image = np.zeros((80, 80), dtype=np.uint8)
    gx, gy = page_grid(extent, ppm)
    ros_fidelity._registered(image, border, [0.0, 0.0], extent, ppm, gx, gy)

    c, s = np.cos(theta), np.sin(theta)
    rot_inv = np.array([[c, s], [-s, c]])
    expected_raw = (np.c_[gx.ravel(), gy.ravel()] - np.array([0.002, -0.001])) @ rot_inv.T
    expected_uv = _to_image_px(expected_raw, extent, ppm) - 0.5
    np.testing.assert_allclose(captured["map_x"], expected_uv[:, 0].reshape(gx.shape), atol=1e-4)
    np.testing.assert_allclose(captured["map_y"], expected_uv[:, 1].reshape(gy.shape), atol=1e-4)
