"""Poses, the camera's lens, and strokes on a page, as calibration and the close-up look use them.

Every pose is a 4x4 matrix `<arm>/base_link <- X` in metres. A page's origin is its centre, x to the right, y toward
the top of the print, z out of the paper. The tool's +z points toward the paper.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def pose(x) -> np.ndarray:
    """A 4x4 pose from a rotation vector and a translation (6), or a stack of them: how every fit writes a pose."""
    x = np.asarray(x, float)
    out = np.zeros((*x.shape[:-1], 4, 4))
    out[..., :3, :3], out[..., :3, 3], out[..., 3, 3] = Rotation.from_rotvec(x[..., :3]).as_matrix(), x[..., 3:6], 1.0
    return out


def vector(pose) -> np.ndarray:
    """`pose`'s inverse: the rotation vector and the translation (6) of a 4x4 pose."""
    pose = np.asarray(pose, float)
    return np.r_[Rotation.from_matrix(pose[:3, :3]).as_rotvec(), pose[:3, 3]]


def turn_deg(a, b):
    """The angle between two poses' attitudes, or from pose `a` to each of a stack `b`."""
    a, b = np.asarray(a, float)[:3, :3], np.asarray(b, float)[..., :3, :3]
    turned = np.degrees(Rotation.from_matrix(a.T @ b).magnitude())
    return turned if np.ndim(turned) else float(turned)


def project(points_cam, k, dist) -> np.ndarray:
    """The pixels of points in the camera's frame (m), through its lens (`dist` None: none)."""
    import cv2

    points = np.asarray(points_cam, float).reshape(-1, 1, 3)
    return cv2.projectPoints(points, np.zeros(3), np.zeros(3), np.asarray(k, float),
                             None if dist is None else np.asarray(dist, float))[0].reshape(-1, 2)


def tool_down_pose(base_from_page: np.ndarray, xy, height_m: float, current_base_from_tcp: np.ndarray) -> np.ndarray:
    """The tcp over page point xy at height_m along the page's z, its x the current tcp's x laid into the page: the
    wrist does not spin."""
    page, now = np.asarray(base_from_page, float), np.asarray(current_base_from_tcp, float)
    z = -page[:3, 2]
    x = now[:3, 0] - (now[:3, 0] @ z) * z
    if np.linalg.norm(x) < 1e-6:
        x = page[:3, 0]
    x = x / np.linalg.norm(x)
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2] = x, np.cross(z, x), z
    out[:3, 3] = (page @ [xy[0], xy[1], height_m, 1.0])[:3]
    return out


def true_runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Half-open intervals of contiguous true samples."""
    changes = np.flatnonzero(np.diff(np.asarray(flags, bool), prepend=False, append=False))
    return list(zip(changes[::2].tolist(), changes[1::2].tolist(), strict=True))


def stroke_points(op: dict) -> np.ndarray:
    """(N, 2) polyline points (m). A closed stroke returns to its first point, as the arm draws it."""
    raw = np.asarray(op["points_m"], float)
    pts = raw[:, :2] if raw.ndim == 2 else raw.reshape(-1, 2)
    if op.get("closed") and len(pts) > 1 and float(np.linalg.norm(pts[0] - pts[-1])) > 1e-9:
        return np.vstack([pts, pts[:1]])
    return pts
