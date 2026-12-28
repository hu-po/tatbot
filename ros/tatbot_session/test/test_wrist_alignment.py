"""Paired wrist scene and clearance diagnostics at a stationary pose."""
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_session import wrist_alignment as wa


def test_shared_corner_rays_and_signed_cell_comparison():
    a = {"origin": np.zeros(3), "grid": np.array([[-1., np.nan]]), "rays": {112: np.array([[0., 0., 1.]])}}
    b = {"origin": np.array([.1, .002, 0.]), "grid": np.array([[2., 3.]]), "rays": {112: np.array([[-.1, 0., 1.]])}}
    match = wa.compare(a, b)
    assert match["corner_ray_miss"]["median_abs_mm"] == pytest.approx(2)
    assert match["scene_z_difference"]["median_mm"] == -3 and match["scene_z_difference"]["count"] == 1
    b["rays"] = a["rays"]
    assert wa.compare(a, b)["corner_ray_miss"] == {"count": 0}
    b["rays"] = {}
    assert wa.compare(a, b)["shared_tags"] == []


def test_native_depth_and_reference_are_independent_of_tip(monkeypatch):
    meta = {"serial": "a", "depth_units_m": .0001,
            "intrinsics": {"fx": 200., "fy": 200., "ppx": 32., "ppy": 32., "model": "distortion.none", "coeffs": [0.] * 5},
            "color_from_depth": {"rotation": np.eye(3).ravel().tolist(), "translation_m": [0., 0., .001]}}
    burst = SimpleNamespace(meta=meta, colors=[np.zeros((64, 64, 3), np.uint8)] * 5,
                            raw_depth=[np.full((64, 64), 1000, np.uint16)] * 5)
    camera = np.diag([1., -1., -1., 1.])
    cal = {"serial": "a", "independent_hand_eye": True, "tip_mount_m": [0, 0, -.08],
               "mount_from_camera": camera.tolist(), "tip_cam_m": [0., 0., .079], "offset_m": 0.}
    tcp = np.eye(4)
    tcp[2, 3] = -.08
    monkeypatch.setattr(wa, "tag_rays", lambda *a: {})
    frame = SimpleNamespace(c=np.array([0., 0., .101]), n=np.array([0., 0., -1.]))
    monkeypatch.setattr(wa.gauge.WristGauge, "_measured", lambda *a: [frame])
    for tip_z in (.079, .081):
        cal["tip_cam_m"][2] = tip_z
        record, _ = wa.measure(burst, cal, np.eye(4), tcp, set(), 5, -100.)
        assert record["scene_minus_reference"]["median_mm"] == pytest.approx(-1.)
        assert record["clearance_error"]["median_mm"] == pytest.approx(81 - tip_z * 1000)
    cal["serial"] = "b"
    with pytest.raises(ValueError, match="serial"):
        wa.measure(burst, cal, np.eye(4), tcp, set(), 5)
