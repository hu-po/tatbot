"""Native burst replay on a tilted plane with separate depth and color optics."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tatbot_calib import paired_depth


def _view():
    k = [[360.0, 0, 80], [0, 360.0, 60], [0, 0, 1]]
    rotation = Rotation.from_euler("y", 0.04).as_matrix()
    offset = [0.003, 0.001, 0.002]
    meta = {
        "serial": "sensor", "height": 120, "width": 160,
        "depth_units_m": 1e-4, "aligned_to_color": False,
        "color_intrinsics": {"k": k, "coeffs": [0.] * 5},
        "intrinsics": {"fx": 350, "fy": 350, "ppx": 83, "ppy": 62,
                       "model": "distortion.none", "coeffs": [0.] * 5},
        "color_from_depth": {"rotation_layout": "column_major", "rotation": rotation.flatten(order="F"),
                             "translation_m": offset},
    }
    # A plane at 220 mm on the center color ray. Form native Z by ray-plane intersection.
    y, x = np.mgrid[:120, :160]
    rays = np.stack(((x - 83) / 350, (y - 62) / 350, np.ones_like(x)), axis=-1)
    normal = np.array([0.4, -0.2, 1.0])
    depth = (0.22 - offset @ normal) / (rays @ rotation.T @ normal)
    raw = np.tile(np.rint(depth / 1e-4).astype(np.uint16), (5, 1, 1))
    xy = np.array([[-0.02, -0.02], [0.02, -0.02], [0.02, 0.02], [-0.02, 0.02]])
    pixels = xy * 360 / (0.22 - xy @ normal[:2, None]) + [80, 60]
    return {"pixels": pixels, "k": k, "dist": [0.] * 5, "depth_metadata": meta}, raw


def test_native_diagonal_center_with_holes_and_outliers(tmp_path):
    view, raw = _view()
    raw[:, ::9] = 0
    raw[:, :, ::10] = 3500
    raw[:2] = 65535
    np.savez(tmp_path / "left-7.npz", raw=raw)
    view.update(depth_file="left-7.npz", role="left")
    rows = [{"views": [view], "step": 7}]
    binding = {"eyes": {"left": ("sensor", None)}, "palette": {"edge_m": 0.04}}
    paired_depth.attach(rows, binding, tmp_path)
    result = view["native"]
    np.testing.assert_allclose(result["center_m"], [0, 0, 0.22], atol=1e-5)
    assert result["inliers"] < result["points"]
    assert result["rms_m"] < 1e-4
    rows[0]["step"] = 8
    with pytest.raises(ValueError, match="expected native"):
        paired_depth.attach(rows, binding, tmp_path)


def test_no_color_fallback_for_bad_native_burst():
    view, raw = _view()
    with pytest.raises(ValueError, match="does not match"):
        paired_depth.measure(view, raw, "other", 0.04)
    with pytest.raises(ValueError, match="incomplete"):
        paired_depth.measure(view, raw[:3], "sensor", 0.04)
    with pytest.raises(ValueError, match="insufficient"):
        paired_depth.measure(view, np.zeros_like(raw), "sensor", 0.04)
    raw[:, :, 60:] = 0
    with pytest.raises(ValueError, match="support"):
        paired_depth.measure(view, raw, "sensor", 0.04)
    view["depth_metadata"]["aligned_to_color"] = True
    with pytest.raises(ValueError, match="rectified native"):
        paired_depth.measure(view, raw, "sensor", 0.04)
