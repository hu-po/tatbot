"""Shared encoder-zero calibration for ROS geometry and wrist-camera poses.

Offsets change the model, never controller encoder values, commands or limits.
Probe fits are increments against the model loaded for that bound workspace.
"""
from __future__ import annotations

import math

from tool_spec import _rpy_matrix

KEY = 'joint_offsets_rad'


def validate_offsets(values, model):
    """One finite offset per joint of the arm's model (scripts/lib/arm_model), zero except on the joints its
    `calibrated_offsets` names; None is all zero."""
    values = [0.] * model.n if values is None else values
    if (not isinstance(values, (list, tuple)) or len(values) != model.n
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
            or any(v != 0 for i, v in enumerate(values) if i not in model.calibrated_offsets)):
        raise ValueError(f'{model.id}: joint offsets require {model.n} finite values, nonzero only on joints '
                         f'{", ".join(map(str, model.calibrated_offsets))}')
    return list(map(float, values))


def _origin_rpy(r):
    """URDF angles of the corrected rotation, with zero yaw at gimbal lock."""
    cos_pitch = math.hypot(r[0][0], r[1][0])
    pitch = math.atan2(-r[2][0], cos_pitch)
    yaw = math.atan2(r[1][0], r[0][0]) if cos_pitch > math.ulp(1.) else 0.
    # Undo yaw. The second row of Ry(pitch) Rx(roll) is (0, cos(roll), -sin(roll))
    # even at vertical pitch, where the third row loses the roll information.
    sy, cy = math.sin(yaw), math.cos(yaw)
    roll = math.atan2(sy*r[0][2] - cy*r[1][2], cy*r[1][1] - sy*r[0][1])
    return roll, pitch, yaw


def apply_origins(joints, prefix, offsets, model):
    """R_origin *= R_axis(offset) makes FK(raw q) equal nominal FK(q+offset).

    prefix None names the joints unprefixed, as a single-arm URDF (the simulator's) does."""
    by_name = {joint.get('name'): joint for joint in joints}
    names = model.joint_names(prefix)
    for i, angle in enumerate(validate_offsets(offsets, model)):
        if angle == 0:
            continue
        joint = by_name[names[i]]
        if joint.get('type') not in ('revolute', 'continuous'):
            raise ValueError('encoder-zero calibration requires a revolute joint')
        origin = joint.find('origin')
        rpy = [float(v) for v in origin.get('rpy', '0 0 0').split()]
        axis = [float(v) for v in joint.find('axis').get('xyz').split()]
        norm = math.sqrt(sum(v*v for v in axis))
        if norm == 0:
            raise ValueError('joint axis is zero')
        x, y, z = [v/norm for v in axis]
        c, s, t = math.cos(angle), math.sin(angle), 1-math.cos(angle)
        rotation = ((t*x*x+c, t*x*y-s*z, t*x*z+s*y),
                    (t*x*y+s*z, t*y*y+c, t*y*z-s*x),
                    (t*x*z-s*y, t*y*z+s*x, t*z*z+c))
        old = _rpy_matrix(rpy)
        r = [[sum(old[a][k]*rotation[k][b] for k in range(3)) for b in range(3)] for a in range(3)]
        origin.set('rpy', ' '.join(map(repr, _origin_rpy(r))))
