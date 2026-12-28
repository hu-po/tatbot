"""Measure a stationary palette center in each wrist's color frame, independently of FK."""

from __future__ import annotations

import numpy as np
from tatbot_session import gauge

from tatbot_calib import joint_registration, wristcam

# Same native working interval as gauge._points. Avoid the printed border and
# neighboring surfaces by using the inner 65% of the observed tag width.
_NEAR, _FAR = 0.04, 0.40
_INNER = 0.65


class UnsupportedPlaneError(ValueError):
    """The burst matches this camera, but cannot measure this tag surface."""


def _target(view):
    import cv2

    uv = np.asarray(view["pixels"], float).reshape(4, 1, 2)
    q = cv2.undistortPoints(uv, np.asarray(view["k"], float), np.asarray(view["dist"], float))[:, 0]
    # Intersect diagonals after undistortion. The pixel centroid drifts under tilt.
    d = q[2] - q[0]
    t, s = np.linalg.solve(np.c_[d, q[1] - q[3]], q[1] - q[0])
    if not (0 < t < 1 and 0 < s < 1):
        raise ValueError("invalid tag diagonals")
    mid = q[0] + d * t
    return mid, mid + (q - mid) * _INNER


def _geometry(meta, raw):
    import rgbd_geometry

    ex = meta["color_from_depth"]
    w, h = meta["width"], meta["height"]
    intr = rgbd_geometry.camera_intrinsics(meta["intrinsics"], w, h)
    rgbd_geometry.validate_intrinsics(intr)
    if meta["aligned_to_color"] or ex["rotation_layout"] != "column_major" or any(intr["distortion_coefficients"]):
        raise ValueError("expected rectified native depth with column-major extrinsics")
    if raw.shape != (wristcam.FRAMES, h, w) or raw.dtype != np.uint16:
        raise ValueError("incomplete native depth burst")
    rot = np.asarray(ex["rotation"], float).reshape(3, 3, order="F")
    t = np.asarray(ex["translation_m"], float).reshape(3)
    unit = float(meta["depth_units_m"])
    if not (np.isfinite([*t, unit]).all() and unit > 0 and np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
            and np.linalg.det(rot) > 0):
        raise ValueError("invalid depth transform or units")
    return rot, t, unit, np.array([intr["fx"], intr["fy"]]), np.array([intr["ppx"], intr["ppy"]])


def _patch(raw, meta, mid, quad):
    rot, t, unit, f, c = _geometry(meta, raw)
    # Bound the native crop at both ends of the color frustum, then project
    # actual depths back into the quad. Depth and color are different grids.
    rays = np.c_[quad, np.ones(4)]
    box = (np.vstack((rays * _NEAR, rays * _FAR)) - t) @ rot
    if np.min(box[:, 2]) <= 0:
        raise ValueError("tag behind native camera")
    uv = box[:, :2] / box[:, 2:] * f + c
    x, y = np.maximum(0, np.floor(uv.min(axis=0)).astype(int))
    right, bottom = np.maximum(0, np.ceil(uv.max(axis=0)).astype(int) + 1)
    depth = gauge.pool(raw[:, y:bottom, x:right]) * unit
    j, i = np.nonzero(depth)
    xy = (np.c_[i + x, j + y] - c) / f
    points = (np.c_[xy, np.ones(len(xy))] * depth[j, i, None]) @ rot.T + t
    points = points[(points[:, 2] > _NEAR) & (points[:, 2] < _FAR)]
    xy = points[:, :2] / points[:, 2:]
    inside = np.ones(len(points), bool)
    for a, b in zip(quad, np.roll(quad, -1, axis=0), strict=True):
        normal = np.array([a[1] - b[1], b[0] - a[0]])
        inside &= ((xy - a) @ normal) * ((mid - a) @ normal) > 0
    return points[inside]


def _supported(xy, mid, error):
    # Require majority support within three depth sigmas in each quadrant. Pixel scatter within a patch
    # enters the measurement uncertainty separately.
    region = (xy[:, 0] >= mid[0]).astype(int) + 2 * (xy[:, 1] >= mid[1])
    for i in range(4):
        part = error[region == i]
        if not len(part) or np.median(abs(part)) > 3 * joint_registration.DEPTH_SIGMA_M:
            return False
    return True


def _plane(points, mid, edge_m):
    """Inverse depth is linear in normalized image coordinates on a plane."""
    import cv2

    if len(points) < gauge.PAPER_MIN_POINTS:
        raise UnsupportedPlaneError("insufficient native depth on tag")
    z = points[:, 2]
    rays = points / z[:, None]
    keep = abs(z - np.median(z)) < edge_m
    trims = 6
    for iteration in range(trims + 1):
        if keep.sum() <= len(points) / 2:
            raise UnsupportedPlaneError("no majority depth plane on tag")
        coef, _, rank, _ = np.linalg.lstsq(rays[keep], 1 / z[keep], rcond=None)
        inverse = rays @ coef
        if rank != 3 or np.min(inverse) <= 0:
            raise UnsupportedPlaneError("degenerate tag depth plane")
        error = z - 1 / inverse
        mad = np.median(abs(error))
        selected = abs(error) <= min(edge_m, max(0.00025, 4 * mad))
        if iteration == trims or np.array_equal(keep, selected):
            break
        keep = selected
    hull = cv2.convexHull(rays[keep, :2].astype(np.float32))
    if (not _supported(rays[keep, :2], mid, error[keep])
            or cv2.pointPolygonTest(hull, tuple(mid), False) <= 0):
        raise UnsupportedPlaneError("insufficient plane support around tag center")
    ray = np.r_[mid, 1.0]
    center = ray / (ray @ coef)
    if not _NEAR < center[2] < _FAR:
        raise UnsupportedPlaneError("tag center outside wrist depth range")
    return {"center_m": center.tolist(), "rms_m": float(np.sqrt(np.mean(error[keep] ** 2))),
            "points": len(points), "inliers": int(keep.sum())}


def measure(view, raw, serial, edge_m):
    meta = view["depth_metadata"]
    color = meta["color_intrinsics"]
    if (meta["serial"] != serial or not np.array_equal(view["k"], color["k"])
            or not np.array_equal(view["dist"], color["coeffs"])):
        raise ValueError("native depth camera does not match color observation")
    mid, quad = _target(view)
    return _plane(_patch(raw, meta, mid, quad), mid, edge_m)


def attach(rows, binding, folder):
    """After landing, replay only this run's bursts. Never substitute a color-only observation."""
    for row in rows:
        for view, (role, (serial, _)) in zip(row["views"], binding["eyes"].items(), strict=True):
            name = f"{role}-{row['step']}.npz"
            if view["role"] != role or view.get("depth_file") != name:
                raise ValueError(f"expected native depth for {name}")
            try:
                with np.load(folder / name, allow_pickle=False) as burst:
                    view["native"] = measure(view, burst["raw"], serial, binding["palette"]["edge_m"])
            except UnsupportedPlaneError as exc:
                view["depth_refusal"] = f"{name}: {exc}"
            except (KeyError, ValueError, OSError, np.linalg.LinAlgError) as exc:
                raise ValueError(f"{name}: {exc}") from exc
