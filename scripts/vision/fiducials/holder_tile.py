"""Fiducial holder-tile layout loading, calibration presets and marker reading."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from .skin_read import (  # noqa: F401 - overhead.py calls kabsch here
    SKIN_CONTRAST,
    _detector,
    kabsch,
    skin_gray,
    violet_gray,
)

LAYOUT_FILE = "tile.json"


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


def target_corners(t: Tile, tag_id: int) -> np.ndarray:
    """Marker corners in the target frame (origin page centre, y and z flipped)."""
    c = t.corners[tag_id]
    return np.c_[c[:, 0], -c[:, 1], np.zeros(4)]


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
