"""Pure NumPy/OpenCV skin-fiducial image preprocessing, detection, and RGB-D corner lifting.

Shared by `constellation_observer.py` (runs inside `observer-venv` without scipy), `track_replay.py`,
and `holder_tile.py`.
"""

from __future__ import annotations

import numpy as np

SKIN_CONTRAST = (2.0, 8)   # skin_gray's CLAHE: clip limit, tiles a side
SMALL_MARKER_M = 0.015
SMALL = {"scale": 2.0, "min_perimeter_rate": 0.015, "threshold_constant": 4.0}
SMALL_CONTRAST = (4.0, 16)
CORNER_PX = 7
DEPTH_RANGE_M = (0.05, 3.0)


def skin_gray(image: np.ndarray, contrast=SKIN_CONTRAST) -> np.ndarray:
    """Green-channel CLAHE view for reading markers on skin."""
    import cv2

    green = image if image.ndim == 2 else image[:, :, 1]
    clip, tiles = contrast
    return cv2.createCLAHE(clip, (tiles, tiles)).apply(np.ascontiguousarray(green, np.uint8))


def violet_gray(image: np.ndarray) -> np.ndarray:
    """Inverted blue+red minus green view for reading violet transfers through dark ink."""
    import cv2

    if image.ndim == 2:
        return image
    b, g, r = (image[:, :, i].astype(np.int16) for i in range(3))
    v = cv2.GaussianBlur(np.clip((b + r) // 2 - g, 0, 255).astype(np.float32), (3, 3), 0)
    return (255 - np.clip(v * 255.0 / max(float(np.percentile(v, 99.5)), 1.0), 0, 255)).astype(np.uint8)


def _detector(family: str, ids: frozenset[int], min_side_px: float = 10.0, *, upsample: bool = False):
    from .detector import DetectorConfig, FiducialDetector

    config = DetectorConfig(
        adaptive_window_max=53,
        min_side_px=min_side_px,
        refinement="edges",
        cell_margin=0.25,
        skin=True,
        **(SMALL if upsample else {}),
    )
    return FiducialDetector(ids, config, ids_by_family={family: ids})


def _ray(rays: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Interpolate camera ray (z=1) at each subpixel point in a per-pixel ray image (rows, cols, 3)."""
    h, w = rays.shape[:2]
    x = np.clip(px[:, 0], 0, w - 1.001)
    y = np.clip(px[:, 1], 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return (
        (1 - fx) * (1 - fy) * rays[y0, x0]
        + fx * (1 - fy) * rays[y0, x0 + 1]
        + (1 - fx) * fy * rays[y0 + 1, x0]
        + fx * fy * rays[y0 + 1, x0 + 1]
    )


def _mirrored_patch_depth(
    patch: np.ndarray,
    in_bounds: np.ndarray,
    *,
    band_m: float = 0.01,
    min_samples: int = 15,
) -> float | None:
    """Return mirrored trimmed-mean depth (m) for a single integer window, or ``None``."""
    valid = (
        in_bounds
        & np.isfinite(patch)
        & (patch > DEPTH_RANGE_M[0])
        & (patch < DEPTH_RANGE_M[1])
    )
    if not valid.any():
        return None
    valid &= np.abs(patch - np.median(patch[valid])) < band_m
    valid &= valid[::-1, ::-1]
    if int(valid.sum()) < min_samples:
        return None
    kept = np.sort(patch[valid])
    quarter = len(kept) // 4
    return float(kept[quarter : len(kept) - quarter].mean())


def corner_depth(
    depth_m: np.ndarray,
    px: np.ndarray,
    half: int = CORNER_PX,
    band_m: float = 0.01,
    *,
    retry_half: int | None = None,
    retry_min_samples: int = 15,
) -> np.ndarray | None:
    """(N,) depth (metres along z) at each subpixel point px using mirrored trimmed-mean patches.

    When ``retry_half`` is given (e.g. ``3`` for a central 7x7 retry inside a 15x15 window),
    any integer window that fails the primary estimator is retried once on its central
    ``(2*retry_half+1)`` sub-window requiring at least ``retry_min_samples`` mirrored in-band
    pixels. Successful primary estimates are preserved unchanged.
    """
    if retry_half is not None and not (0 <= retry_half < half):
        raise ValueError(f"retry_half ({retry_half}) must satisfy 0 <= retry_half < half ({half})")
    h, w = depth_m.shape
    step = np.arange(-half, half + 1)
    min_samples = len(step)
    margin = (half - retry_half) if retry_half is not None else 0
    end = len(step) - margin
    out = []
    for x, y in np.clip(px, 0, [w - 1.001, h - 1.001]):
        x0, y0 = int(x), int(y)
        near = []
        for yy, xx in ((y0, x0), (y0, x0 + 1), (y0 + 1, x0), (y0 + 1, x0 + 1)):
            rows, cols = yy + step, xx + step
            patch = depth_m[np.clip(rows, 0, h - 1)[:, None], np.clip(cols, 0, w - 1)]
            in_bounds = ((rows >= 0) & (rows < h))[:, None] & ((cols >= 0) & (cols < w))
            est = _mirrored_patch_depth(patch, in_bounds, band_m=band_m, min_samples=min_samples)
            if est is None and retry_half is not None:
                est = _mirrored_patch_depth(
                    patch[margin:end, margin:end],
                    in_bounds[margin:end, margin:end],
                    band_m=band_m,
                    min_samples=retry_min_samples,
                )
            if est is None:
                return None
            near.append(est)
        fx, fy = x - x0, y - y0
        out.append((1 - fy) * ((1 - fx) * near[0] + fx * near[1]) + fy * ((1 - fx) * near[2] + fx * near[3]))
    return np.asarray(out)


def kabsch(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """4x4 rigid transform taking src (N, 3) onto dst in least squares."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - ms).T @ (dst - md))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    out = np.eye(4)
    out[:3, :3] = vt.T @ d @ u.T
    out[:3, 3] = md - out[:3, :3] @ ms
    return out
