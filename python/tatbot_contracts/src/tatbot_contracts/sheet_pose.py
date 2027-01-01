"""Where a sheet of stickers lies: the rigid move of its known corners that best explains what the cameras read.

One solve on SciPy for the programs that are not the drawing session: the kiosk's limb page and the simulator's
reports. The session has its own in C++. Needs NumPy and SciPy, and OpenCV for a wrist picture.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HUBER = 2.5              # past this many sigmas a corner pulls no harder: one misread sticker does not move the sheet
NARROW_M = 0.010         # stickers narrower than this across say nothing of the sheet's tilt about their line
SHORT_M = 0.025          # and shorter than this along it, nothing of the other tilt either
HELD_TILT_RAD = 0.002    # the seed's tilt is then kept, this closely
HELD_RANGE_M = 0.0015    # and with one camera alone, the seed's distance from that camera


@dataclass(frozen=True)
class WristView:
    """One wrist picture's sticker corners, id -> (4, 2) pixels, and the camera that took it (base <- camera)."""

    base_from_camera: np.ndarray
    k: np.ndarray
    dist: np.ndarray
    corners_px: dict
    sigma_px: float = 1.0


@dataclass(frozen=True)
class SheetPose:
    base_from_sheet: np.ndarray     # the move that takes the reference corners onto the skin now
    rms_m: float | None             # what the overhead's corners are off by, None without them
    rms_px: float | None            # what the wrist's corners are off by, None without them
    stickers: list[int] = field(default_factory=list)


def rigid_fit(src, dst) -> np.ndarray:
    """The rigid 4x4 that takes points `src` (N, 3) onto `dst` (N, 3) in the least squares."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    out = np.eye(4)
    out[:3, :3] = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    out[:3, 3] = cd - out[:3, :3] @ cs
    return out


def _held(reference: dict, seen: list[int], seed: np.ndarray, views, overhead) -> list:
    """The rows that keep the seed where the stickers in view cannot say: (rotation, shift) -> residuals."""
    centres = np.array([reference[m].mean(axis=0) for m in seen])
    middle = centres.mean(axis=0)
    axes = np.linalg.svd(np.vstack([reference[m] for m in seen]) - np.vstack([reference[m] for m in seen]).mean(axis=0),
                         full_matrices=False)[2]
    along, across = (np.ptp((centres - middle) @ a) for a in axes[:2])
    held = [axis for axis, free in ((axes[1], across < NARROW_M), (axes[0], along < SHORT_M)) if free]
    rows = [lambda r, t, a=seed[:3, :3] @ axis: (r @ axes[2] - seed[:3, :3] @ axes[2]) @ a / HELD_TILT_RAD for axis in held]
    if len(seen) <= 2 and along < SHORT_M and not overhead and len(views) == 1:
        ray, at = np.asarray(views[0].base_from_camera, float)[:3, 2], seed[:3, :3] @ middle + seed[:3, 3]
        rows.append(lambda r, t: (r @ middle + t - at) @ ray / HELD_RANGE_M)
    return rows


def solve(reference: dict, *, wrist=(), overhead: dict | None = None, overhead_sigma_m: float = 0.001,
          seed: np.ndarray | None = None) -> SheetPose | None:
    """The sheet's pose from the wrist pictures and the overhead's corners (id -> (4, 3) in the arm's base) together.
    `reference`: id -> (4, 3), the corners where the sheet was set up. `seed`: the last pose, which also holds the tilt
    and the range that one short row of stickers leaves free; the overhead's own fit without one. None when no known
    sticker is read, or when the solve does not end on finite numbers."""
    import cv2
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    ref = {int(m): np.asarray(c, float).reshape(4, 3) for m, c in reference.items()}
    above = {int(m): np.asarray(c, float).reshape(4, 3) for m, c in (overhead or {}).items() if int(m) in ref}
    above = {m: c for m, c in above.items() if np.isfinite(c).all()}
    fitted = rigid_fit(np.vstack([ref[m] for m in above]), np.vstack(list(above.values()))) if above else None
    start = np.asarray(seed, float) if seed is not None else fitted if fitted is not None else np.eye(4)
    pictures = []
    for view in wrist:
        known = {int(m): np.asarray(c, float).reshape(4, 2) for m, c in view.corners_px.items() if int(m) in ref}
        camera_from_base = np.linalg.inv(np.asarray(view.base_from_camera, float))
        for m, px in known.items():
            in_camera = (camera_from_base @ start @ np.c_[ref[m], np.ones(4)].T)[2]
            if np.isfinite(px).all() and (in_camera > 0.0).all():   # behind the camera a corner has no picture
                pictures.append((m, view, camera_from_base, px))
    seen = sorted(set(above) | {m for m, *_ in pictures})
    if not seen:
        return None

    def pose(x):
        return Rotation.from_rotvec(x[:3]).as_matrix() @ start[:3, :3], start[:3, 3] + x[3:]

    def pixels(r, t):
        out = []
        for m, view, camera, px in pictures:
            points = (ref[m] @ r.T + t) @ camera[:3, :3].T + camera[:3, 3]
            seen_at = cv2.projectPoints(points, np.zeros(3), np.zeros(3), np.asarray(view.k, float),
                                        np.asarray(view.dist, float))[0].reshape(4, 2)
            out.append(seen_at - px)
        return out

    def metres(r, t):
        return [ref[m] @ r.T + t - c for m, c in above.items()]

    rows = [] if seed is None else _held(ref, seen, start, list(wrist), above)

    def residuals(x):
        r, t = pose(x)
        parts = [d.ravel() / view.sigma_px for d, (_, view, *_) in zip(pixels(r, t), pictures, strict=True)]
        parts += [d.ravel() / overhead_sigma_m for d in metres(r, t)]
        return np.concatenate([*parts, [row(r, t) for row in rows]])

    found = least_squares(residuals, np.zeros(6), loss="huber", f_scale=HUBER, x_scale="jac")
    if not (np.isfinite(found.x).all() and np.isfinite(found.cost)):
        return None
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = pose(found.x)

    def rms(parts):
        return float(np.sqrt(np.mean(np.sum(np.vstack(parts) ** 2, axis=1)))) if parts else None

    return SheetPose(out, rms(metres(*pose(found.x))), rms(pixels(*pose(found.x))), seen)
