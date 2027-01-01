"""Independent metric witnesses for shared native-depth/color-frame conversion."""
import json
from pathlib import Path

import numpy as np
import pytest
from rgbd_geometry import camera_rays, deproject_pixels

# Sixteen pixels deprojected at unit depth by the capture owner's pinned SDK
# (`rs2_deproject_pixel_to_point`, pyrealsense2 2.58.4), one record per
# Brown-Conrady model. The SDK computes in float32, so one ulp of a ray
# component below 1 is 6e-8; the numpy port must land inside that.
SDK_TABLE = json.loads((Path(__file__).parent / 'fixtures' / 'deprojection-sdk-table.json').read_text())
SDK_TABLE_TOLERANCE = 2e-7


@pytest.mark.parametrize('model', ['BrownConrady', 'BrownConradyInverse'])
def test_camera_rays_match_the_sdk_table_for_both_brown_conrady_models(model):
    assert SDK_TABLE['sdk'] == 'pyrealsense2==2.58.4.10922' and len(SDK_TABLE['pixels']) == 16
    record = SDK_TABLE['models'][model]
    intr, expected = record['intrinsics'], np.asarray(record['rays'])
    assert intr['distortion_model'] == model and np.any(intr['distortion_coefficients'])
    pixels = np.asarray(SDK_TABLE['pixels'])
    np.testing.assert_allclose(deproject_pixels(intr, pixels), expected, atol=SDK_TABLE_TOLERANCE, rtol=0)
    rays = camera_rays(json.dumps(intr, sort_keys=True))
    assert rays.shape == (intr['height'], intr['width'], 3) and not rays.flags.writeable
    np.testing.assert_allclose(rays[pixels[:, 1], pixels[:, 0]], expected, atol=SDK_TABLE_TOLERANCE, rtol=0)
    # The two models are distinct conventions, not one formula under two
    # names: swapping the model on the same coefficients moves the rays.
    other = dict(intr, distortion_model=[m for m in SDK_TABLE['models'] if m != model][0])
    assert np.abs(deproject_pixels(other, pixels)-expected).max() > 1e-6
    # Undistortion is the inverse of the lens: the pinhole projection of a
    # deprojected ray does not land on its pixel until the lens is re-applied.
    pinhole = np.column_stack(((pixels[:, 0]-intr['ppx'])/intr['fx'], (pixels[:, 1]-intr['ppy'])/intr['fy']))
    assert np.abs(expected[:, :2]-pinhole).max() > 1e-3
    for unsupported in ('BrownConradyModified', 'KannalaBrandt4'):
        with pytest.raises(ValueError, match='unsupported deprojection'):
            deproject_pixels(dict(intr, distortion_model=unsupported), pixels)
    with pytest.raises(ValueError, match='unsupported deprojection'):
        deproject_pixels(dict(intr, distortion_model='None'), pixels)
