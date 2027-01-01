"""Where a design can go on a head: a level page at the crown and the bare skin nearest to it, from the overhead alone.

A head's stickers sit beside the drawing, in a cluster on one flank, so a page fitted to them faces away from the skin
to be drawn on. The program places its page instead (page.constellation.frame): level, its origin at the top of the
sphere fitted to the overhead's points, y from the stickers to the crown, so a design stands upright seen from their
side of the head. A design is then compiled off that origin (`--at`), and
the stack lifts it onto the skin along the page's normal, so a design `t` degrees down the dome comes out 1/cos t
longer downhill."""
from __future__ import annotations

import math

import numpy as np

PAGE_SIZE_M, PAGE_CLEAR_M = (0.20, 0.20), (0.18, 0.18)
PROFILE = "forearm_medium"     # under scalp_rigid every hover stopped on the peel gate; under this, one of 80 (2026-12-13)
CAP_M = 0.075                  # the sphere is fitted to the points this near the top of the head
RADIUS_M = (0.055, 0.130)      # a head's radius of curvature at the crown
FIT_RMS_M = 0.004
CAP_WIDTH_M = 0.012            # the cap's spread (1 sigma) across its narrow way: a head's is 25 to 35 mm, a pen's 3
MAX_TILT_DEG = 46.0            # a design's far corner: hovers reached 47 deg down the dome (2026-12-13)
ON_SKIN_M = 0.008              # a point or a sticker this near the sphere is on the head
CELL_M = 0.002
EDGE_M = 0.003                 # bare skin wanted about the design
SEEN_M = 0.080                 # nearer a sticker than this the arm hides it from the overhead while it draws: at 38 mm
                               # two or fewer of five stayed in view, at 83 mm four or five
SEEN_WEIGHT = 0.5              # metres further from the crown worth going for each metre short of that
STICKER_SCALE, STICKER_CLEAR_M = 1.25, 0.006   # the session's quiet box (x1.25 + 2 mm) and room for the wrist's reading
MARK_CHROMA = 6.0              # a cell this far from the skin's colour there (Lab a, b) carries ink
MARK_DARK = 30.0               # or this much darker than the skin there (Lab L, 0..255)


class NoPlaceError(RuntimeError):
    """Why no design can be placed on this head now, in plain words."""


def fit_sphere(points: np.ndarray, near: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(centre, radius, rms) in metres of the head's top: the sphere through the points within CAP_M of the highest
    ones near `near`, refitted once without those off it. What is highest there may be the pen of the arm at rest
    (2026-12-31): whatever is not shaped like a head is taken away, and the next highest tried."""
    head = points[np.linalg.norm(points[:, :2] - near[:2], axis=1) < 0.16]
    if len(head) < 2000:
        raise NoPlaceError("the overhead camera sees too little of the head")
    highest = None
    for _ in range(6):
        if len(head) < 2000:
            break
        top = np.median(head[np.argsort(head[:, 2])[-200:]], axis=0)
        within = np.linalg.norm(head - top, axis=1) < CAP_M
        cap, head = head[within], head[~within]
        if len(cap) < 200:
            continue
        for _ in range(3):
            sol = np.linalg.lstsq(np.c_[2 * cap, np.ones(len(cap))], (cap ** 2).sum(1), rcond=None)[0]
            centre, radius = sol[:3], math.sqrt(max(sol[3] + sol[:3] @ sol[:3], 0.0))
            off = np.linalg.norm(cap - centre, axis=1) - radius
            rms = float(np.sqrt(np.mean(off ** 2)))
            cap = cap[np.abs(off) < max(3 * rms, 0.001)]
        width = math.sqrt(max(np.linalg.eigvalsh(np.cov(cap[:, :2].T))[0], 0.0))
        if RADIUS_M[0] <= radius <= RADIUS_M[1] and rms <= FIT_RMS_M and width >= CAP_WIDTH_M:
            return centre, radius, rms
        highest = highest or (radius, rms)
    seen = f" (radius {highest[0] * 1e3:.0f} mm, {highest[1] * 1e3:.1f} mm off a sphere)" if highest else ""
    raise NoPlaceError(f"what lies under the camera is not shaped like a head{seen}")


def bare_cells(xy: np.ndarray, lab: np.ndarray, reach_m: float) -> tuple[np.ndarray, np.ndarray]:
    """(bare, inked): the page's cells whose skin was measured and carries no mark, and those that carry one; [y, x],
    cell 0 at -reach_m. The light turns the skin's own colour and shade smoothly over a head, so each cell is judged
    against a quadratic fitted to the skin's, the marks left out of the fit as they show."""
    n = int(round(2 * reach_m / CELL_M))
    cell = np.floor((xy + reach_m) / CELL_M).astype(int)
    ok = ((cell >= 0) & (cell < n)).all(1)
    index = cell[ok, 1] * n + cell[ok, 0]
    count = np.bincount(index, minlength=n * n)
    seen = count > 0
    mean = np.stack([np.bincount(index, lab[ok, k], minlength=n * n) for k in range(3)], 1)[seen] / count[seen, None]
    y, x = (np.nonzero(seen.reshape(n, n)) - np.array(n / 2)) / (n / 2)
    terms = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    skin = np.ones(len(x), bool)
    for step in range(20):
        off = mean - terms @ np.linalg.lstsq(terms[skin], mean[skin], rcond=None)[0]
        chroma = np.linalg.norm(off[:, 1:], axis=1)
        marked = (chroma > MARK_CHROMA) | (off[:, 0] < -MARK_DARK)
        # The likeliest skin first, whatever its share: a head drawn over by a third would pull a fit to all of it.
        skin = chroma <= np.quantile(chroma, 0.6) if step < 12 else ~marked
        if skin.sum() < 50:
            break
    inked = np.zeros(n * n, bool)
    inked[np.flatnonzero(seen)[marked]] = True
    return (seen & ~inked).reshape(n, n), inked.reshape(n, n)


def place(points: np.ndarray, lab: np.ndarray, stickers: dict[int, np.ndarray], size_m: tuple[float, float]) -> dict:
    """The page and the design's centre on it. `points` (N, 3) are the overhead's in the arm base and `lab` (N, 3) their
    colours, `stickers` id -> (4, 3) corners, `size_m` the design's width and height. Raises NoPlaceError."""
    if not stickers:
        raise NoPlaceError("the overhead camera reads no sticker on the head")
    corners = {m: np.asarray(c, float).reshape(4, 3) for m, c in stickers.items()}
    middle = np.median([c.mean(0) for c in corners.values()], axis=0)
    centre, radius, rms = fit_sphere(points, middle)
    on_head = {m: c for m, c in corners.items() if abs(np.linalg.norm(c.mean(0) - centre) - radius) < 2 * ON_SKIN_M}
    if len(on_head) < 2:
        raise NoPlaceError("fewer than two of the stickers in view are on the head")
    skin = (np.abs(np.linalg.norm(points - centre, axis=1) - radius) < ON_SKIN_M) & (points[:, 2] > centre[2])
    reach = radius * math.sin(math.radians(MAX_TILT_DEG))
    grid = math.ceil(reach / CELL_M) * CELL_M
    up = centre[:2] - np.mean([c.mean(0)[:2] for c in on_head.values()], axis=0)
    y = up / np.linalg.norm(up) if np.linalg.norm(up) > 0.015 else np.array([0.0, 1.0])   # stickers all round: the base's
    turn = np.array([[y[1], y[0]], [-y[0], y[1]]])   # columns: the page's x and y in the base
    flat = [(c[:, :2] - centre[:2]) @ turn for c in on_head.values()]
    boxes = [((c.max(0) + c.min(0)) / 2, STICKER_SCALE * np.ptp(c, axis=0) / 2 + STICKER_CLEAR_M) for c in flat]
    bare, inked = bare_cells((points[skin, :2] - centre[:2]) @ turn, lab[skin], grid)
    half = np.asarray(size_m, float) / 2
    at = _nearest_clear(bare, grid, reach, boxes, half + EDGE_M)
    if at is None:
        fits = next((s for s in np.arange(0.95, 0.2, -0.05)
                     if _nearest_clear(bare, grid, reach, boxes, half * s + EDGE_M) is not None), None)
        raise NoPlaceError(f"no bare patch of {size_m[0] * 1e3:.0f} by {size_m[1] * 1e3:.0f} mm is left near the top of "
                           "the head, clear of the stickers and of what is drawn there"
                           + (f"; at {max(size_m) * 1e3 * fits:.0f} mm this design would fit" if fits else ""))
    frame = np.eye(4)
    frame[:2, :2] = turn
    frame[:3, 3] = centre + [0.0, 0.0, radius]
    return {"frame": np.round(frame, 6).tolist(), "at_mm": [round(float(v) * 1e3, 1) for v in at],
            "tilt_deg": round(math.degrees(math.asin(float(np.hypot(*at)) / radius)), 1), "radius_mm": round(radius * 1e3, 1),
            "fit_rms_mm": round(rms * 1e3, 2), "stickers": sorted(on_head), "inked_cells": int(inked.sum()),
            "profile": PROFILE, "size_m": list(PAGE_SIZE_M), "clear_m": list(PAGE_CLEAR_M)}


def _nearest_clear(bare, grid: float, reach: float, boxes, half: np.ndarray) -> np.ndarray | None:
    """The centre of a design box on bare cells, within reach and clear of every sticker: the nearest to the crown,
    a spot where the arm would hide the stickers counting as further."""
    n, w = len(bare), np.ceil(half / CELL_M).astype(int)
    filled = np.pad(np.cumsum(np.cumsum(bare, 0), 1), ((1, 0), (1, 0)))
    best, best_cost = None, np.inf
    for j in range(w[1], n - w[1]):
        for i in range(w[0], n - w[0]):
            y0, y1, x0, x1 = j - w[1], j + w[1] + 1, i - w[0], i + w[0] + 1
            cells = filled[y1, x1] - filled[y0, x1] - filled[y1, x0] + filled[y0, x0]
            at = (np.array([i, j]) + 0.5) * CELL_M - grid
            far = float(np.hypot(*(np.abs(at) + half)))
            if far > reach or cells < 0.97 * (y1 - y0) * (x1 - x0):
                continue
            if any((np.abs(at - c) < half - EDGE_M + r).all() for c, r in boxes):
                continue
            hidden = max(0.0, SEEN_M - min(float(np.hypot(*(at - c))) for c, _ in boxes))
            cost = float(np.hypot(*at)) + SEEN_WEIGHT * hidden
            if cost < best_cost:
                best, best_cost = at, cost
    return best
