"""Fiducial holder-tile layout loading, calibration presets, marker reading, and rigid/cylindrical fitting."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from .skin_read import (  # noqa: F401
    CORNER_PX,
    DEPTH_RANGE_M,
    SKIN_CONTRAST,
    SMALL,
    SMALL_CONTRAST,
    SMALL_MARKER_M,
    _detector,
    _ray,
    corner_depth,
    kabsch,
    skin_gray,
    violet_gray,
)

LAYOUT_FILE = "tile.json"
CURVE_RADIUS_M = {"forearm": 0.035, "silicone": 0.10, "silicone-ring": 0.10, "wrist-band": 0.10}
AGREE_M = 0.0025
MAX_RMS_M = 0.0025
BEND_SPAN_M = 0.005
BEND_STEPS = np.array([1e-6] * 6 + [1e-3, 1e-5])


@dataclasses.dataclass(frozen=True)
class Tile:
    family: str
    size_m: tuple[float, float]
    corners: dict[int, np.ndarray]
    sides_m: dict[int, float]
    anchors: frozenset[int]
    record: dict

    @property
    def ids(self) -> frozenset[int]:
        return frozenset(self.corners)

    @property
    def curve_radius_m(self) -> float:
        return CURVE_RADIUS_M.get(self.record.get("layout"), CURVE_RADIUS_M["forearm"])


def tile(record: dict) -> Tile:
    """Build a `Tile` in the page frame from a layout record."""
    width, height = (float(v) for v in record["tile_mm"])
    corners, sides, anchors = {}, {}, set()
    for marker in record["markers"]:
        mm = np.asarray(marker["corners_mm"], float).reshape(4, 2)
        corners[int(marker["id"])] = np.c_[mm[:, 0] - width / 2, height / 2 - mm[:, 1]] / 1000.0
        sides[int(marker["id"])] = float(marker["side_mm"]) / 1000.0
        if marker.get("role") == "anchor":
            anchors.add(int(marker["id"]))
    if len(corners) != len(record["markers"]):
        raise ValueError("a tile's marker codes must be distinct")
    return Tile(record["family"], (width / 1000.0, height / 1000.0), corners, sides, frozenset(anchors), record)


def load(directory) -> Tile | None:
    """Load `tile.json` from `directory`, or return None if absent."""
    path = Path(directory) / LAYOUT_FILE
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    try:
        return tile(record)
    except TypeError as error:
        raise ValueError(f"{path}: invalid tile record ({error})") from error


def detector(t: Tile, min_side_px: float = 10.0, *, upsample: bool = False):
    """Build a detector for this tile's codes only."""
    return _detector(t.family, t.ids, min_side_px, upsample=upsample)


def small_markers(t: Tile) -> bool:
    """Whether the overhead reads this tile upsampled."""
    return min(t.sides_m.values()) < SMALL_MARKER_M


def overhead_group_reading(family: str, ids: frozenset[int], *, small: bool):
    """Detector and contrast for overhead reads of these IDs at the same marker scale."""
    return {
        "det": _detector(family, ids, min_side_px=6.0, upsample=small),
        "contrast": SMALL_CONTRAST if small else SKIN_CONTRAST,
    }


def overhead_reading(t: Tile) -> dict:
    """Detector and contrast settings for overhead reads of this tile."""
    return overhead_group_reading(t.family, t.ids, small=small_markers(t))


def find_all(image: np.ndarray, t: Tile, det=None, roi_xyxy=None, *, contrast=SKIN_CONTRAST, only=None) -> list:
    """Detect all reads of this tile's codes in `image`."""
    return (det or detector(t)).detect("tile", skin_gray(image, contrast), 0, roi_xyxy, only=only)


def _largest(reads) -> dict[int, tuple[np.ndarray, float]]:
    seen = {}
    for d in reads:
        if d.tag_id not in seen or d.side_px > seen[d.tag_id][1]:
            seen[d.tag_id] = (d.corners_px, d.side_px)
    return seen


def find(image: np.ndarray, t: Tile, det=None) -> dict[int, np.ndarray]:
    """Detect each marker id (largest instance) in violet_gray then skin_gray."""
    det = det or detector(t)
    found = _largest(det.detect("tile", violet_gray(image), 0))
    if missing := frozenset(t.ids) - found.keys():
        found.update(_largest(find_all(image, t, det, only=missing)))
    return {tag_id: corners for tag_id, (corners, _) in found.items()}


def rigid(src: np.ndarray, dst: np.ndarray, weight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """2-D rigid (R, t) taking src onto dst in weighted least squares."""
    w = np.ones(len(src)) if weight is None else np.asarray(weight, float)
    ms, md = w @ src / w.sum(), w @ dst / w.sum()
    u, _, vt = np.linalg.svd(((src - ms) * w[:, None]).T @ (dst - md))
    d = np.diag([1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    rot = vt.T @ d @ u.T
    return rot, md - rot @ ms


def near_weight(seen: dict[int, np.ndarray], ids: list[int], about, near_m: float) -> np.ndarray | None:
    if about is None or not near_m > 0.0:
        return None
    d = np.array([np.linalg.norm(seen[i].mean(axis=0) - np.asarray(about, float)) for i in ids])
    return np.repeat(1.0 / (1.0 + (d / near_m) ** 2), 4)


def lone_ok(t: Tile, tag_id: int, rot, shift) -> bool:
    centre = t.corners[tag_id].mean(axis=0)
    gap = min(float(np.linalg.norm(c.mean(axis=0) - centre)) for i, c in t.corners.items() if i != tag_id)
    believed = (centre - shift) @ rot
    return float(np.linalg.norm(centre - believed)) < gap / 2


def fit_points(
    seen: dict[int, np.ndarray],
    t: Tile,
    *,
    tol_m: float = AGREE_M,
    min_markers: int = 2,
    max_rms_m: float = MAX_RMS_M,
    about=None,
    near_m: float = 0.0,
) -> dict | None:
    """In-plane correction taking seen marker corners onto their tile layout."""
    ids = [i for i in seen if i in t.corners]
    if not ids:
        return None
    best = None
    for i in ids:
        rot, shift = rigid(seen[i], t.corners[i])
        agree = [j for j in ids if np.abs(seen[j] @ rot.T + shift - t.corners[j]).max() < tol_m]
        if best is None or len(agree) > len(best):
            best = agree
    if not best:
        return None
    q = np.concatenate([seen[i] for i in best])
    p = np.concatenate([t.corners[i] for i in best])
    weight = near_weight(seen, best, about, near_m)
    rot, shift = rigid(q, p, weight)
    res = np.linalg.norm(q @ rot.T + shift - p, axis=1)
    rms = float(np.sqrt(np.average(res ** 2, weights=weight)))
    accepted = rms <= max_rms_m and (len(best) >= min_markers or lone_ok(t, best[0], rot, shift))
    spread = float(np.sqrt(np.mean(np.sum((p - p.mean(axis=0)) ** 2, axis=1))))
    sigma_xy = max(rms, 1e-4) / np.sqrt(len(p))
    return {
        "tx_m": float(shift[0]),
        "ty_m": float(shift[1]),
        "theta_rad": float(np.arctan2(rot[1, 0], rot[0, 0])),
        "scale": [1.0, 1.0],
        "rms_m": rms,
        "sigma": [sigma_xy, sigma_xy, float(max(rms, 1e-4) / max(spread, 1e-3) / np.sqrt(len(p)))],
        "points": int(len(p)),
        "sides": ["markers"],
        "score": len(best) / len(ids),
        "margin": float(accepted),
        "tone": "markers",
        "markers": len(best),
        "seen": len(ids),
        "ids": sorted(best),
        "accepted": accepted,
    }


def fit(page_image: np.ndarray, t: Tile, extent_m, px_per_mm: float, det=None, **accept) -> dict | None:
    xmin, _, _, ymax = extent_m
    step = 1e-3 / px_per_mm
    seen = {
        i: np.c_[xmin + (c[:, 0] + 0.5) * step, ymax - (c[:, 1] + 0.5) * step]
        for i, c in find(page_image, t, det).items()
    }
    return fit_points(seen, t, **accept)


def target_corners(t: Tile, tag_id: int) -> np.ndarray:
    """Marker corners in the target frame (origin page centre, y and z flipped)."""
    c = t.corners[tag_id]
    return np.c_[c[:, 0], -c[:, 1], np.zeros(4)]


def _rotations(v: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(v, axis=1)[:, None, None]
    k = np.cross(np.eye(3)[None], (v / np.maximum(theta[:, :, 0], 1e-12))[:, None, :])
    return np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * k @ k


def bent(
    t: Tile,
    ids,
    points: np.ndarray,
    pose: np.ndarray,
    iterations: int = 40,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Fit a cylindrical-curved layout through observed 3D corners using pure NumPy LM."""
    q, points = np.concatenate([target_corners(t, i)[:, :2] for i in ids]), np.asarray(points, float)
    most, centres = 1.0 / (0.75 * t.curve_radius_m), np.array([t.corners[i].mean(axis=0) for i in ids])

    def residual(p):
        c, s, k = np.cos(p[:, 7:]), np.sin(p[:, 7:]), p[:, 6:7]
        along, across = q[:, 0] * c + q[:, 1] * s, q[:, 1] * c - q[:, 0] * s
        arc = across * np.sinc(k * across / np.pi)
        sag = 0.5 * k * across ** 2 * np.sinc(k * across / (2 * np.pi)) ** 2
        local = np.stack([along * c - arc * s, along * s + arc * c, sag], axis=-1)
        turned = pose[:3, :3] @ _rotations(p[:, :3])
        return (local @ turned.transpose(0, 2, 1) + pose[:3, 3] + p[:, None, 3:6] - points).reshape(len(p), -1)

    flat = residual(np.zeros((1, 8)))[0]
    best = (float(flat @ flat), np.zeros(8))
    if len(ids) < 3 or np.linalg.eigvalsh(np.cov(centres.T))[0] < BEND_SPAN_M ** 2:
        return pose, np.inf, float(np.sqrt(best[0] / len(q))), flat.reshape(-1, 3)
    for axis in (0.0, np.pi / 2):
        p, damp = np.r_[np.zeros(6), most / 2, axis], 1e-3
        r = residual(p[None])[0]
        for _ in range(iterations):
            jac = ((residual(p + np.diag(BEND_STEPS)) - r) / BEND_STEPS[:, None]).T
            a = jac.T @ jac
            trial = p - np.linalg.solve(a + damp * (np.diag(np.diag(a)) + 1e-9 * np.trace(a) * np.eye(8)), jac.T @ r)
            trial[6] = np.clip(trial[6], 0.0, most)
            moved = residual(trial[None])[0]
            if moved @ moved < r @ r:
                done = r @ r - moved @ moved < 1e-6 * (r @ r)
                p, r, damp = trial, moved, damp / 3
                if done:
                    break
            elif (damp := damp * 10) > 1e6:
                break
        if r @ r < best[0]:
            best = (float(r @ r), p)
    p = best[1]
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = pose[:3, :3] @ _rotations(p[None, :3])[0], pose[:3, 3] + p[3:6]
    return out, (1.0 / p[6] if p[6] > 0 else np.inf), float(np.sqrt(best[0] / len(q))), residual(p[None])[0].reshape(-1, 3)


def _printed_size(corners: np.ndarray, side_m: float, tol: float = 0.15) -> bool:
    sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    return bool(np.all(np.abs(sides / side_m - 1.0) < tol))


def _consensus(t: Tile, lifted: dict, tol_m: float, radius_m: float | None = None, stretch: float = 0.0) -> list:
    radius_m = t.curve_radius_m if radius_m is None else radius_m
    keys = sorted(lifted)
    points = np.stack([lifted[k] for k in keys])
    printed = np.stack([t.corners[k[0]] for k in keys])
    d3 = np.linalg.norm(points[:, :, None, None] - points[None, None], axis=-1)
    dp = np.linalg.norm(printed[:, :, None, None] - printed[None, None], axis=-1)
    chord = 2 * radius_m * np.sin(np.minimum(dp / (2 * radius_m), np.pi / 2))
    over = np.maximum(np.maximum(d3 - dp * (1 + stretch), chord * (1 - stretch) - d3) - tol_m, 0.0).max(axis=(1, 3))
    off = np.abs(d3 - dp).max(axis=(1, 3))
    codes = np.array([k[0] for k in keys])
    agree = (over == 0.0) & (codes[:, None] != codes[None]) | np.eye(len(keys), dtype=bool)
    best, best_off = [], np.inf
    for seed in range(len(keys)):
        group = list(np.flatnonzero(agree[seed]))
        while True:
            bad = (~agree[np.ix_(group, group)]).sum(axis=1)
            if not bad.any():
                break
            spread = off[np.ix_(group, group)].sum(axis=1)
            group.pop(max(range(len(group)), key=lambda k: (bad[k], spread[k])))
        spread = off[np.ix_(group, group)].sum()
        if (len(group), -spread) > (len(best), -best_off):
            best, best_off = group, spread
    return [keys[i] for i in sorted(best)]


def rgbd_pose(
    image: np.ndarray,
    depth_m: np.ndarray,
    rays: np.ndarray,
    t: Tile,
    det=None,
    *,
    tol_m: float = 0.004,
    min_markers: int = 2,
    radius_m: float | None = None,
    roi_xyxy=None,
    contrast=SKIN_CONTRAST,
    detections=None,
) -> dict:
    reads = find_all(image, t, det, roi_xyxy, contrast=contrast) if detections is None else detections
    seen = {(d.tag_id, n): d.corners_px for n, d in enumerate(reads)}
    if not seen:
        return {"found": False, "reason": "no marker of the print read"}
    lifted = {}
    for key, px in seen.items():
        depth = corner_depth(depth_m, px)
        if depth is not None:
            lifted[key] = _ray(rays, px) * depth[:, None]
    sized = {i: c for i, c in lifted.items() if _printed_size(c, t.sides_m[i[0]])}
    if not sized:
        why = [f"{len(lifted)} reads of its codes off the print (not its printed size on the depth)"] if lifted else []
        why += [f"{len(seen) - len(lifted)} without depth under them"] if len(seen) > len(lifted) else []
        return {"found": False, "reason": "no marker of the print read: " + ", ".join(why)}
    placed, left = [], dict(sized)
    while left:
        keep = _consensus(t, left, tol_m, radius_m)
        if len(keep) < min_markers:
            break
        ids, points = [k[0] for k in keep], np.concatenate([left[k] for k in keep])
        pose, radius, rms, _ = bent(t, ids, points, kabsch(np.concatenate([target_corners(t, i) for i in ids]), points))
        placed.append({
            "camera_from_target": pose,
            "markers": len(keep),
            "ids": ids,
            "seen": len({i[0] for i in seen}),
            "rms_m": rms,
            "radius_m": radius,
            "points_camera": points,
            "pixels": np.concatenate([seen[k] for k in keep]),
        })
        for key in keep:
            del left[key]
    if not placed:
        return {"found": False, "reason": f"{len(sized)} reads of its codes at its printed size, {len(keep)} agreeing"}
    return {"found": True, **placed[0], "copies": placed[1:]}


_FOREARM_CODES = (0, 2, 4, 7, 8, 11, 12, 14, 15, 20, 21, 22, 23, 26, 27, 28)
_FOREARM18_CODES = (1, 3, 6, 9, 16, 17)
_FAMILY_CELLS = {"apriltag_16h5": 6, "apriltag_36h11": 8}

PRESETS: dict[str, dict] = {
    "forearm": {"family": "apriltag_16h5", "tile_mm": [45.0, 63.0], "cols": 3, "rows": 4, "cell_mm": 2.0,
                "pitch_mm": 16.5, "anchor_mm": None, "codes": _FOREARM_CODES},
    "forearm18": {"family": "apriltag_16h5", "tile_mm": [40.0, 62.0], "cols": 2, "rows": 3, "cell_mm": 3.0,
                  "pitch_mm": 22.0, "anchor_mm": None, "codes": _FOREARM18_CODES},
    "forearm-36h11": {"family": "apriltag_36h11", "first_code": 300, "tile_mm": [56.0, 71.0], "cols": 4, "rows": 5,
                      "cell_mm": 1.5, "pitch_mm": 14.6, "anchor_mm": 20.0, "end_anchor_gap_mm": 3.0},
    "mini-36h11": {"family": "apriltag_36h11", "first_code": 400, "tile_mm": [42.0, 42.0], "cols": 3, "rows": 3,
                   "cell_mm": 1.5, "pitch_mm": 14.6, "anchor_mm": 20.0, "end_anchor_gap_mm": 3.0},
    "silicone": {"family": "apriltag_16h5", "tile_mm": [111.0, 157.5], "cols": 5, "rows": 7, "cell_mm": 3.0,
                 "pitch_mm": 23.25, "anchor_mm": 40.0},
    "silicone-ring": {"family": "apriltag_36h11", "first_code": 100, "tile_mm": [111.0, 157.5], "edge_mm": 20.0,
                      "edge": [5, 5], "inner_mm": 14.0, "inner": [4, 7], "clear_mm": 3.0},
    "wrist-band": {"family": "apriltag_36h11", "first_code": 200, "tile_mm": [37.0, 190.0],
                   "columns": [[14.0, 11, "marker"], [20.0, 8, "anchor"]], "column_gap_mm": 3.0},
}


def _spread(count: int, side: float, lo: float, hi: float) -> list[float]:
    step = (hi - lo - count * side) / (count - 1)
    return [lo + k * (side + step) for k in range(count)]


def _band_marks(spec: dict, th: float) -> list[tuple[str, int, int, float, float, float]]:
    marks, x = [], 0.0
    for col, (side, count, role) in enumerate(spec["columns"]):
        marks += [(role, row, col, x, y, side) for row, y in enumerate(_spread(count, side, 0.0, th))]
        x += side + spec["column_gap_mm"]
    return marks


def _ring_marks(spec: dict, tw: float, th: float) -> list[tuple[str, int, int, float, float, float]]:
    (n_top, n_side), (cols, rows) = spec["edge"], spec["inner"]
    edge, inner, clear = spec["edge_mm"], spec["inner_mm"], spec["clear_mm"]
    spots = [("anchor", x, y, edge) for y in (0.0, th - edge) for x in _spread(n_top, edge, 0.0, tw)]
    spots += [("anchor", x, y, edge) for x in (0.0, tw - edge)
              for y in _spread(n_side + 2, edge, 0.0, th)[1:-1]]
    spots += [("marker", x, y, inner) for y in _spread(rows, inner, edge + clear, th - edge - clear)
              for x in _spread(cols, inner, edge + clear, tw - edge - clear)]
    spots.sort(key=lambda s: (round(s[2] + s[3] / 2), s[1]))
    return [(role, 0, k, x, y, side) for k, (role, x, y, side) in enumerate(spots)]


def _grid_marks(spec: dict, family: str, tw: float, th: float, seed: int):
    beyond = spec.get("end_anchor_gap_mm")
    if beyond:
        th = th + 2 * (spec["anchor_mm"] + beyond)
    cols, rows, pitch, cell, anchor = spec["cols"], spec["rows"], spec["pitch_mm"], spec["cell_mm"], spec["anchor_mm"]
    side = _FAMILY_CELLS[family] * cell
    corners = {(0, 0), (0, cols - 2), (rows - 2, 0), (rows - 2, cols - 2)} if anchor and not beyond else set()
    covered = {(r + dr, c + dc) for r, c in corners for dr in (0, 1) for dc in (0, 1)}
    marks = []
    for r in range(rows):
        for c in range(cols):
            if (r, c) in corners:
                x = c * pitch + (pitch + side - anchor if c else 0.0)
                y = r * pitch + (pitch + side - anchor if r else 0.0)
                marks.append(("anchor", r, c, x, y, anchor))
            elif (r, c) not in covered:
                marks.append(("marker", r, c, c * pitch, r * pitch, side))
    grid_w, grid_h = (cols - 1) * pitch + side, (rows - 1) * pitch + side
    if beyond:
        x, edge = (grid_w - anchor) / 2, (spec["tile_mm"][1] - grid_h) / 2
        marks = [("anchor", -1, 0, x, -edge - beyond - anchor, anchor), *marks,
                 ("anchor", rows, 0, x, grid_h + edge + beyond, anchor)]
    codes = _grid_codes(spec, marks, seed)
    return th, ((tw - grid_w) / 2, (th - grid_h) / 2), marks, codes


def _grid_codes(spec: dict, marks: list, seed: int) -> list[int]:
    if "first_code" in spec:
        return [spec["first_code"] + seed * len(marks) + k for k in range(len(marks))]
    rng = np.random.default_rng(seed)
    n_anchor = sum(m[0] == "anchor" for m in marks)
    if pool := spec.get("codes"):
        chosen = [int(i) for i in rng.choice(pool, len(marks), replace=False)]
    else:
        a_ids = [int(i) for i in rng.choice(_FOREARM_CODES, n_anchor, replace=False)]
        rest = [i for i in range(30) if i not in a_ids]
        chosen = a_ids + [int(i) for i in rng.choice(rest, len(marks) - n_anchor, replace=False)]
    order = sorted(range(len(marks)), key=lambda k: marks[k][0] != "anchor")
    return [chosen[order.index(k)] for k in range(len(marks))]


def preset(name: str, seed: int = 0) -> Tile:
    """Build a standard calibration holder `Tile` without requiring generated print artifacts."""
    spec = PRESETS[name]
    family = spec["family"]
    tw, th = spec["tile_mm"]
    if "columns" in spec:
        marks = _band_marks(spec, th)
        origin, codes = (0.0, 0.0), [spec["first_code"] + seed * len(marks) + k for k in range(len(marks))]
    elif "edge" in spec:
        marks = _ring_marks(spec, tw, th)
        origin, codes = (0.0, 0.0), [spec["first_code"] + seed * len(marks) + k for k in range(len(marks))]
    else:
        th, origin, marks, codes = _grid_marks(spec, family, tw, th, seed)
    ox, oy = origin
    markers = [
        {"id": code, "role": role, "side_mm": side,
         "corners_mm": [[ox + x, oy + y], [ox + x + side, oy + y], [ox + x + side, oy + y + side], [ox + x, oy + y + side]]}
        for (role, _r, _c, x, y, side), code in zip(marks, codes, strict=True)
    ]
    return tile({"layout": name, "family": family, "tile_mm": [tw, th], "markers": markers})
