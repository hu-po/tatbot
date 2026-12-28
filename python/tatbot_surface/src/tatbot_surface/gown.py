"""The hospital gown a catalog body wears in a catalog pose.

Cloth is simulated once per body and pose (``tatbot body gown``, which runs ``bake_env/bake_gowns.py``) and
saved as ``gowns/<body>/<pose>.gown.xz``. Drawing one only reads it and cuts it for the body site
(``gown.json``): none where the gown would be off (belly, back, chest), short for a thigh or knee, sleeveless for an
upper arm, full elsewhere. A cut is a level on the reference body at rest, so it holds on every body and pose.

Sim 2 checks the recorded cloth in clearance replay. It does not apply contact forces.
"""

from __future__ import annotations

import hashlib
import json
import lzma
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from tatbot_surface.repo import repo_root

MODEL = Path("config/body-models/mhr-soma-v1")
SCHEMA = "tatbot.gown/1"
STEP_M, PATTERN_STEP_M = 5e-4, 2e-3
"""One int16 step of a stored vertex and of its place on the pattern."""
ARMPIT_M = 0.28
"""Skin lower than this on the reference body at rest is trunk or leg, never arm."""
NONE = "none"
SCAN_RADIUS_M = 0.085
"""Radius of the fixed sonography access window in posed metres."""


class GownError(ValueError):
    """An unknown cut or site, or a saved gown that was made for another surface."""


@dataclass(frozen=True)
class Gown:
    vertices: np.ndarray
    """``(n, 3)`` metres in the posed body's frame."""
    faces: np.ndarray
    pattern: np.ndarray
    """``(n, 2)`` metres: the skin each vertex hangs over, on the reference body at rest. How far out from the
    midline (along the arm) and how far up from the hips."""


@lru_cache(maxsize=2)
def _rules(repo: Path) -> dict:
    return json.loads((repo / MODEL / "gown.json").read_text())


def cuts() -> tuple[str, ...]:
    return (NONE, *_rules(repo_root())["cuts"])


def cut_for(site: str) -> str:
    """The cut a body site is worked on in."""
    try:
        return _rules(repo_root())["sites"][site]
    except KeyError:
        raise GownError(f"{MODEL}/gown.json names no cut for the body site {site!r}") from None


def levels(cut: str) -> dict[str, float]:
    """``hem_m`` and ``sleeve_m``: how low and how far out along the arm the cloth reaches, at rest."""
    known = _rules(repo_root())["cuts"]
    if cut not in known:
        raise GownError(f"unknown gown {cut!r}: one of auto, {', '.join(cuts())}")
    return known[cut]


def covers(cut: str, rest_points: np.ndarray, margin_m: float = 0.0) -> np.ndarray:
    """Which points of the reference body at rest lie under the cloth of a cut, or within ``margin_m`` of it."""
    points = np.atleast_2d(rest_points)
    if cut == NONE:
        return np.zeros(len(points), bool)
    pattern = np.column_stack([np.abs(points[:, 0]), points[:, 2]])
    return np.min(_reach(pattern, **levels(cut)), axis=0) >= -margin_m


def clear_cut(site: str, rest_point: np.ndarray, margin_m: float) -> str:
    """The site's cut, or the first barer one that leaves ``margin_m`` of skin around the point uncovered."""
    wanted = cut_for(site)
    if wanted == NONE:
        return NONE
    return next(cut for cut in (wanted, *cuts()[1:], NONE) if not covers(cut, rest_point, margin_m).any())


def _reach(pattern: np.ndarray, hem_m: float, sleeve_m: float) -> tuple[np.ndarray, ...]:
    """How far inside each edge of the cloth a place on the pattern is: hem, sleeves, neckline."""
    out, up = pattern.T
    neckline = 0.515 - 0.075 * np.sqrt(np.clip(1 - (out / 0.115) ** 2, 0, None))
    sleeve = np.maximum(sleeve_m - out, 10 * (ARMPIT_M - up))   # the hips are as far out as a sleeve, but lower
    return up - hem_m, sleeve, np.where(out < 0.13, neckline - up, 1.0)


def trim(gown: Gown, cut: str) -> Gown:
    """The gown with the cloth past a cut's hem, sleeves and neckline taken off along a clean edge."""
    for edge in range(3):
        gown = clip(gown, _reach(gown.pattern, **levels(cut))[edge])
    return gown


def clip(gown: Gown, level: np.ndarray) -> Gown:
    """Keep the cloth where ``level`` is not negative, splitting the triangles its zero line crosses."""
    points, faces = np.hstack([gown.vertices, gown.pattern]), gown.faces
    if (level >= 0).all():
        return gown
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    crossed = edges[level[edges[:, 0]] * level[edges[:, 1]] < 0]
    at = level[crossed[:, 0]] / (level[crossed[:, 0]] - level[crossed[:, 1]])
    # A vertex close to the line moves onto it, so the cut leaves no slivers.
    near = np.where(at < 0.5, crossed[:, 0], crossed[:, 1])
    close = np.minimum(at, 1 - at) < 0.35
    line = points[crossed[:, 0]] + at[:, None] * (points[crossed[:, 1]] - points[crossed[:, 0]])
    points, level = points.copy(), level.copy()
    points[near[close]], level[near[close]] = line[close], 0.0
    split = {}
    extra: list[np.ndarray] = []

    def crossing(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in split:
            t = level[a] / (level[a] - level[b])
            split[key] = len(points) + len(extra)
            extra.append(points[a] + t * (points[b] - points[a]))
        return split[key]

    kept = [faces[(level[faces] >= 0).all(1) & (level[faces] > 0).any(1)]]
    mixed = faces[(level[faces] > 0).any(1) & (level[faces] < 0).any(1)]
    for face in mixed.tolist():
        ring = []
        for a, b in zip(face, face[1:] + face[:1], strict=True):
            if level[a] >= 0:
                ring.append(a)
            if level[a] * level[b] < 0:
                ring.append(crossing(a, b))
        kept.append(np.array([[ring[0], ring[i], ring[i + 1]] for i in range(1, len(ring) - 1)]))
    faces = np.concatenate(kept).astype(np.int64)
    points = np.vstack([points, *extra]) if extra else points
    used, faces = np.unique(faces, return_inverse=True)
    return Gown(points[used, :3], faces.reshape(-1, 3), points[used, 3:])


def path(body_id: str, pose_id: str) -> Path:
    return repo_root() / MODEL / "gowns" / body_id / f"{pose_id}.gown.xz"


def surface_digest(positions: np.ndarray) -> str:
    """The posed skin a gown was made for, to a tenth of a millimetre."""
    return hashlib.sha256(np.rint(np.asarray(positions, np.float64) * 1e4).astype("<i4").tobytes()).hexdigest()


def _steps(values: np.ndarray, step: float) -> bytes:
    whole = np.rint(values / step).astype("<i2")
    return np.diff(whole, axis=0, prepend=np.zeros((1, whole.shape[1]), "<i2")).astype("<i2").T.tobytes()


def pack(gown: Gown, surface: str) -> bytes:
    """A gown as the bytes of its file. Neighbours differ little, so each column is stored as differences."""
    n, m = len(gown.vertices), len(gown.faces)
    head = {"schema": SCHEMA, "surface_sha256": surface, "vertices": n, "faces": m}
    first, second, third = gown.faces.T
    corners = np.stack([np.diff(first, prepend=0), second - first, third - first]).astype("<i2")
    body = _steps(gown.vertices, STEP_M) + _steps(gown.pattern, PATTERN_STEP_M) + corners.tobytes()
    return lzma.compress(json.dumps(head, sort_keys=True).encode() + b"\n" + body, preset=9 | lzma.PRESET_EXTREME)


def unpack(data: bytes) -> tuple[Gown, str]:
    head, body = lzma.decompress(data).split(b"\n", 1)
    head = json.loads(head)
    n, m = head["vertices"], head["faces"]
    values = np.frombuffer(body, "<i2").astype(np.int64)
    points = np.cumsum(values[:5 * n].reshape(5, n), axis=1).astype("<i2").T
    first, second, third = values[5 * n:].reshape(3, m)
    first = np.cumsum(first)
    faces = np.stack([first, first + second, first + third], axis=1)
    return Gown(points[:, :3] * STEP_M, faces, points[:, 3:] * PATTERN_STEP_M), head["surface_sha256"]


@lru_cache(maxsize=4)
def _saved(file: Path) -> tuple[Gown, str]:
    return unpack(file.read_bytes())


def worn(body_id: str, pose_id: str, cut: str, positions: np.ndarray) -> Gown:
    """The saved gown of a body in a pose, cut, in the posed body's frame. ``positions`` is the posed skin it goes
    on: a gown made for another one is refused."""
    file = path(body_id, pose_id)
    if not file.is_file():
        raise GownError(f"no gown is saved for {body_id} {pose_id}")
    gown, surface = _saved(file)
    if surface != surface_digest(positions):
        raise GownError(f"the {pose_id} gown was made for another {body_id} surface: run tatbot body gown")
    return trim(gown, cut)
