"""Camera-to-camera calibration. A separate optical square per pair removes arm pose from the fit."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from tatbot_calib import joint_registration, paired_route, wristcam


def _poses(rows):
    poses = np.repeat(np.eye(4)[None], len(rows), axis=0)
    poses[:, :3, :3] = Rotation.from_rotvec(rows[:, 3:]).as_matrix()
    poses[:, :3, 3] = rows[:, :3]
    return poses


def _initial(train, corners):
    import cv2

    guesses = []
    for pixels in train.pixels[0]:
        ok, r, t = cv2.solvePnP(np.ascontiguousarray(corners[:3].T), np.asarray(pixels), *train.optics[0])
        if not ok:
            raise ValueError("cannot initialize the square in the first optical frame")
        guesses.append(wristcam._pose(cv2.Rodrigues(r)[0], t.ravel()))
    return np.stack(guesses)


def _fit(train, corners, seed):
    initial = _initial(train, corners)

    def unpack(x):
        delta = _poses(x.reshape(-1, 6))
        # The first camera defines the reference frame. Only the second can move.
        eyes = np.stack([np.eye(4), np.linalg.inv(delta[0] @ seed)])
        return eyes, initial @ delta[1:]

    def residual(x):
        eyes, tags = unpack(x)
        pixels = train.project_errors(eyes, tags @ corners)
        return np.r_[pixels.ravel(), (train.depth_delta(eyes) / train.pair_scale).ravel()]

    start = np.zeros(6 * (len(initial) + 1))
    fit = least_squares(residual, start, loss="soft_l1", f_scale=wristcam.OUTLIER_PX, x_scale="jac", max_nfev=75)
    if not fit.success or not np.isfinite(fit.x).all() or np.linalg.matrix_rank(fit.jac) < len(start):
        raise ValueError("underconstrained or failed relative depth fit")
    return unpack(fit.x)[0]


def _rms_mm(values):
    return float(1000 * np.sqrt(np.mean(np.square(values))))


def _motion(rotation, translation):
    """Rotation angle and signed travel along its axis survive any fixed change of frame."""
    vector = rotation.as_rotvec()
    angle = np.linalg.norm(vector)
    if not 1e-6 < angle < np.pi - 1e-6:
        raise ValueError("ambiguous rotation axis")
    travel = float(1000 * (vector / angle) @ translation)
    if not np.isfinite(travel):
        raise ValueError("invalid axial travel")
    return {"angle_deg": float(np.degrees(angle)), "axial_mm": travel}


def _contrast(plus, minus, xyz):
    # Map minus into plus. With a stationary square and rigid cameras, the two
    # transforms are conjugate by the unknown camera-to-mount transform.
    fk = np.linalg.solve(plus["base_from_mount"], minus["base_from_mount"])
    a, b = (xyz[row["step"]] for row in (plus, minus))
    centered = [points - points.mean(axis=0) for points in (a, b)]
    if any(np.linalg.matrix_rank(points) < 2 for points in centered):
        raise ValueError("degenerate stereo square")
    rotation, _ = Rotation.align_vectors(*centered)
    shift = a.mean(axis=0) - rotation.apply(b.mean(axis=0))
    return {
        "steps": [plus["step"], minus["step"]],
        "fk": _motion(Rotation.from_matrix(fk[:3, :3]), fk[:3, 3]),
        "stereo": _motion(rotation, shift),
    }


def _score(data, eyes, edge):
    errors, gaps, points = [], [], {}
    for row in data.rows:
        views = [dict(v, base_from_camera=e) for v, e in zip(row["views"], eyes, strict=True)]
        xyz, gap = joint_registration.triangulate(views)
        errors.extend(np.linalg.norm(xyz - np.roll(xyz, 1, axis=0), axis=1) - edge)
        gaps.append(gap)
        points[row["step"]] = xyz
    tilts = []
    for plus, minus in paired_route.opposite_tilts(data.rows):
        try:
            tilts.append(_contrast(plus, minus, points))
        except (ValueError, np.linalg.LinAlgError) as error:
            tilts.append({"steps": [plus["step"], minus["step"]], "unavailable": str(error)})
    return {
        "count": len(gaps),
        "opposite_tilts": tilts,
        "depth_gap_rms_mm": _rms_mm(np.linalg.norm(data.depth_delta(eyes), axis=1)),
        "edge_rms_mm": _rms_mm(errors),
        "ray_gap_rms_mm": _rms_mm(gaps),
    }


def report(groups, installed, corners, seed):
    """Compare optical geometry alone. This cannot supply or authorize a mount transform."""
    import cv2

    try:
        eyes = _fit(groups["fit"], corners, seed)
        edge = np.linalg.norm(corners[:3, 0] - corners[:3, 1])
        scores = {
            group: {"installed": _score(data, installed, edge), "candidate": _score(data, eyes, edge)}
            for group, data in groups.items()
        }
        return {"diagnostic_only": True, "second_from_first": np.linalg.inv(eyes[1]).tolist(), "scores": scores}
    except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
        return {"diagnostic_only": True, "why": [f"relative depth unavailable: {error}"]}
