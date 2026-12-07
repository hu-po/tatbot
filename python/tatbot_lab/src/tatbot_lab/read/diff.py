"""What drawing a cell changed: aligned before and after rasters matched in brightness and differenced.

The difference cancels the print: a cell sits over markers (2026-11-08: the dense tag tiles stay), and ink is
read as what changed on them, not as what is dark. The rasters come aligned (frames.pair); a per-channel gain and
offset fitted on the skin outside the strokes matches the light; then, per pixel:
- `dl`: L* the cell lost (darkening, positive where ink went in), in CIELAB from the 8-bit colour;
- `da`, `db`: a* and b* it gained;
- `c`: the share of light the ink takes, 1 - after / before in linear luminance, which survives blur.
Hue is only meaningful where the before raster is light: on the violet print red reads as darkening, not as red
(2026-11-05), so `light` marks where the print was not.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

KEEP_OUT_MM = 1.5    # the strokes' box grown by this is left out of alignment and brightness matching
PRINT_STEP_L = 8.0   # the print stands this far in L* under the skin about it, or the raster holds no print


@dataclass
class Diff:
    dl: np.ndarray
    da: np.ndarray
    db: np.ndarray
    c: np.ndarray
    valid: np.ndarray
    light: np.ndarray
    noise: float     # sd of dl outside the strokes: the read's own floor


def _lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def _linear_y(bgr: np.ndarray) -> np.ndarray:
    v = np.clip(bgr, 0, 255) / 255.0
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return 0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2]


def light_skin(l_before: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Where the before raster is unprinted skin: above the level that best parts its two lightnesses (Otsu's, over
    the valid pixels), when they stand PRINT_STEP_L apart; all of it where they do not, a raster with no print in
    it. Not a fixed L*: the wrist's exposure put this pale silicone's bare skin under 60 (2026-11-28), and a fixed
    level called the whole sheet print."""
    values = l_before[valid]
    if values.size < 100:
        return np.zeros(l_before.shape, bool)
    counts, edges = np.histogram(values, bins=64)
    mids = (edges[:-1] + edges[1:]) / 2
    below, total = np.cumsum(counts), values.size
    mass = np.cumsum(counts * mids)
    with np.errstate(divide="ignore", invalid="ignore"):
        low, high = mass / below, (mass[-1] - mass) / (total - below)
        between = below * (total - below) * (high - low) ** 2
    k = int(np.nanargmax(between[:-1]))
    if high[k] - low[k] < PRINT_STEP_L:
        return np.ones(l_before.shape, bool)
    return l_before > edges[k + 1]


def difference(before: np.ndarray, after: np.ndarray, valid: np.ndarray, keep_out: np.ndarray) -> Diff:
    """`before` and `after`: aligned float32 BGR rasters on one Frame (frames.pair, fuse); `valid`: where both are;
    `keep_out`: the strokes' neighbourhood, left out of the brightness match."""
    outside = valid & ~keep_out
    if outside.sum() < 100:
        raise ValueError("too little skin outside the strokes to match brightness on")
    matched = np.empty_like(after)
    for k in range(3):
        gain, offset = np.polyfit(after[..., k][outside], before[..., k][outside], 1)
        matched[..., k] = after[..., k] * gain + offset
    la, lb = _lab(before), _lab(matched)
    dl = la[..., 0] - lb[..., 0]
    ya, yb = _linear_y(before), _linear_y(matched)
    c = np.where(ya > 1e-3, 1.0 - yb / np.maximum(ya, 1e-3), 0.0)
    return Diff(dl=dl, da=lb[..., 1] - la[..., 1], db=lb[..., 2] - la[..., 2], c=c, valid=valid,
                light=light_skin(la[..., 0], valid), noise=float(dl[outside].std()))
