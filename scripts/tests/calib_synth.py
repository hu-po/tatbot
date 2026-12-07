"""Synthetic rotation and pose helpers for the tracking tests."""

from __future__ import annotations

import numpy as np


def vector_to_rotation(vector):
    """Rodrigues: an axis-angle vector to a rotation matrix (the fixtures' own)."""
    vector = np.asarray(vector, float)
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    axis = vector / angle
    cross = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)
