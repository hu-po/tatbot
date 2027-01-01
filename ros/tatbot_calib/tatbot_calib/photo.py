"""One picture of the newest drawing for the person who asked (`client inspect --photo`): the view that keeps the pen
off the design, the page moved with the skin since the set-up, and the page image cut to the design."""
from __future__ import annotations

import numpy as np
from tatbot_contracts.sheet_pose import rigid_fit

from tatbot_calib import inspect as ins

MARGIN_M = 0.008        # skin round the design the view keeps clear of the pen, and the picture shows at least
MIN_SIDE_M = 0.040      # the picture's side at least: a small design with the skin round it
TOOL_PAD_PX = 25        # the tool's edge in the image wider by this: the camera's mount is known to a few mm
AROUND_M = (0.015, 0.030)   # looked at this far aside, eight ways each, to move the pen off the design
AZIMUTH_STEP_DEG = 30.0     # a photo's first view: any round the design will do, found in half an inspection's time
MIN_STICKERS = 2
FIT_RMS_M = 0.004       # the stickers' rigid fit since the set-up: past this they are other stickers, or were peeled
READ_S = 1.5            # the overhead's sticker readings before the arm moves


class RefusedError(ValueError):
    """The stickers do not say where the skin is."""


def design_box(program: dict) -> tuple[np.ndarray, np.ndarray]:
    """The strokes' lower and upper corner on the page, metres."""
    points = [p[:2] for op in program["ops"] if op.get("op") == "stroke" for p in op["points_m"]]
    if not points:
        raise ValueError("the drawing has no strokes to photograph")
    return np.min(points, axis=0).astype(float), np.max(points, axis=0).astype(float)


def seen_by(program: dict, base_from_page, k, dist, covered: np.ndarray, surface=None):
    """`ins.aim`'s `see`: how many points of a grid over the design and MARGIN_M round it a camera pose sees, inside the
    frame and off the pixels the tool covers (`covered`, ins.tool_footprint)."""
    import cv2

    lo, hi = design_box(program)
    u, v = np.meshgrid(*(np.linspace(a - MARGIN_M, b + MARGIN_M, 9) for a, b in zip(lo, hi, strict=True)))
    grid = np.c_[u.ravel(), v.ravel()]
    pad = np.ones((2 * TOOL_PAD_PX + 1,) * 2, np.uint8)
    covered = cv2.dilate(covered.astype(np.uint8), pad).astype(bool)
    height, width = covered.shape

    def see(base_from_camera) -> int:
        uv = ins.page_to_pixel(grid, base_from_page, base_from_camera, k, dist, surface=surface)
        uv = uv[np.isfinite(uv).all(axis=1)]
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)].astype(int)
        return int(np.count_nonzero(~covered[uv[:, 1], uv[:, 0]]))

    return see


def around() -> tuple[tuple[float, float], ...]:
    return ((0.0, 0.0),) + tuple((d * float(np.cos(a)), d * float(np.sin(a)))
                                 for d in AROUND_M for a in np.radians(range(0, 360, 45)))


def page_now(page: dict, used, frames: list[dict[int, list]]) -> np.ndarray:
    """The page in use (`used`) moved as the skin has since the set-up: the rigid motion of the stickers from where
    the set-up read them (page.json's constellation reference) to the overhead's `frames` now. A page placed by no
    stickers is used as it stands. RefusedError when they cannot say where the skin is."""
    used = np.asarray(used, float)
    then = ((page.get("constellation") or {}).get("reference") or {}).get("corners_base") or {}
    if not then:
        return used
    now: dict[int, list] = {}
    for frame in frames:
        for marker, corners in frame.items():
            now.setdefault(int(marker), []).append(corners)
    both = sorted(int(m) for m in then if int(m) in now)
    if len(both) < MIN_STICKERS:
        raise RefusedError(f"the overhead camera sees {len(both)} of the drawing's {len(then)} stickers: "
                           "the arm does not go near skin it cannot place")
    src = np.concatenate([np.asarray(then[str(m)], float).reshape(4, 3) for m in both])
    dst = np.concatenate([np.median(np.asarray(now[m], float).reshape(-1, 4, 3), axis=0) for m in both])
    moved = rigid_fit(src, dst)
    rms = float(np.sqrt(np.mean(np.sum((src @ moved[:3, :3].T + moved[:3, 3] - dst) ** 2, axis=1))))
    if rms > FIT_RMS_M:
        raise RefusedError(f"the stickers no longer stand as they did for the drawing ({rms * 1000:.1f} mm rms)")
    return moved @ used


def crop(page_image: np.ndarray, program: dict, extent_m, px_per_mm: float) -> np.ndarray:
    """The page image cut to a square round the design, MARGIN_M clear of it and MIN_SIDE_M a side at least."""
    lo, hi = design_box(program)
    half = max(float(np.max(hi - lo)) / 2.0 + MARGIN_M, MIN_SIDE_M / 2.0)
    centre = (lo + hi) / 2.0
    corners = ins.to_image_px(np.array([centre - half, centre + half]), extent_m, px_per_mm)
    (u0, v0), (u1, v1) = np.min(corners, axis=0), np.max(corners, axis=0)
    height, width = page_image.shape[:2]
    return page_image[max(0, int(v0)):min(height, int(np.ceil(v1))), max(0, int(u0)):min(width, int(np.ceil(u1)))]
