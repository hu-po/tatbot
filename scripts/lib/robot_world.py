"""Robot-world registration uses the URDF root, including fixed arm mounts."""

import numpy as np


def rigid_transform(value):
    """Require a finite SE(3) matrix; an inverse must not disguise bad data."""
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3],
                               np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-6, rtol=0)):
        raise ValueError('robot-world transform must be a finite rigid 4x4 matrix')
    return matrix


_UNSPECIFIED = object()


def root_from_world(record, *, calibration_id=_UNSPECIFIED):
    # Legacy serialized name: the robot-world solve (removed 2026-09-29) fitted Z @ UrdfChain.link_pose,
    # and link_pose already includes root -> arm base. Preserve those bytes and
    # their digests; adding the arm mount again changes the measured geometry.
    if calibration_id is not _UNSPECIFIED and (not calibration_id
            or record.get('calibration_id') != calibration_id):
        raise ValueError('camera and robot-world calibration IDs differ')
    world_from_root = rigid_transform(record['world_from_base'])
    return np.linalg.inv(world_from_root)
