"""Offline tracker replay on stored wrist D405 frames: dense/SIFT matching, scoreboard and reading rows.

Replays one or more ros-draw run copies (holding ``track/``, ``track.jsonl``, and
``events.jsonl`` or ``run.jsonl``) through the offline trackers that run on stored
wrist frames:

  stack   the session's own logged tag fit at each hold (four or more markers)
  tags1   single-frame AprilTag corners lifted with depth (scoreboard baseline)
  print   SIFT on the stencil transfer (scoreboard baseline)
  skin    learned dense matcher (LoFTR outdoor) on bare skin (``skin_dense``)
  ink     learned dense matcher (LoFTR outdoor) on black tattoo ink (``tattoo_ink_dense``)
  sift    SIFT on bare skin (``skin_sift``)

Writes validated ``tatbot.track-reading/1`` rows for the three catalogued replay
trackers (``skin_dense``, ``tattoo_ink_dense``, ``skin_sift``) and a scoreboard
JSON with pairwise per-axis sigmas and tri-variance own-error estimates.

``torch`` and ``kornia`` are an optional dependency group
(``scripts/vision/requirements-track-replay.txt``); importing this module or running
with ``--no-dense`` requires neither.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import hashlib
import importlib.util
import io
import itertools
import json
import math
import os
import re
import sys
import tempfile
import tokenize
import zlib
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from zipfile import BadZipFile

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def _ensure_repo_paths() -> None:
    for rel in ("scripts/lib", "scripts/vision"):
        text = str(REPO / rel)
        if text not in sys.path:
            sys.path.insert(0, text)


PATCH_RADIUS = 2
MIN_PATCH_SAMPLES = 5
RATIO = 0.75
RANSAC_MM = 1.0
RANSAC_ITERS = 400
PEN_LOCAL_SIGMA_M = 0.020
SKIN_MAX_STRAIN = 0.03
STRAIN_RANSAC_ITERS = 100
STRAIN_MAX_RIGID_ERR_M = 0.015
STRAIN_MIN_MATCHES = 12
MAX_PAIR_GAP = 6
MIN_MARKERS = 4
MIN_MOVE_M = 0.004
MEDIAN_CHI2_3 = 2.366

SCOREBOARD_METHODS = ("stack", "tags1", "print", "skin", "ink", "sift")
CATALOGUE_REPLAY_TRACKERS = {
    "skin": "skin_dense",
    "ink": "tattoo_ink_dense",
    "sift": "skin_sift",
}
TRIOS = (
    ("stack", "print", "skin"),
    ("stack", "print", "ink"),
    ("stack", "tags1", "skin"),
    ("stack", "print", "sift"),
    ("tags1", "print", "skin"),
)
SKIN_MATCH_BINS = ((0, 100), (100, 300), (300, 600), (600, None))
_TRACK_EVENT_RE = re.compile(r"^track (\S+?):(?! \d+ readings while it drew\b)")


@dataclasses.dataclass(frozen=True)
class LoggedFit:
    cam_from_print: np.ndarray  # 4x4 float64
    tip_page_h: np.ndarray      # (4,) [x, y, 0, 1]
    markers: int
    camera: str | None
    t: float


@dataclasses.dataclass
class Frame:
    camera: str
    name: str
    bgr: np.ndarray
    cloud: np.ndarray           # HxWx3 metres in colour frame, NaN where no depth
    tag_px: dict                # id -> (4, 2) corners
    tag_xyz: dict               # id -> (4, 3) corners, metres
    skin_mask: np.ndarray       # bool HxW bare skin, no print
    print_mask: np.ndarray      # bool HxW stencil print and ink, tags excluded
    ink: np.ndarray             # bool HxW dark non-violet ink on arm
    kp: list
    desc: np.ndarray
    on_skin: np.ndarray         # bool per keypoint: bare skin vs print
    run: str = ""
    t: float = 0.0
    seen_bgr: np.ndarray | None = None
    _tensor: object = None


@dataclasses.dataclass
class PairResult:
    camera: str
    run: str
    a: str
    b: str
    t0: float
    t1: float
    at: dict[str, np.ndarray | None]
    fits: dict[str, tuple[np.ndarray, np.ndarray] | None]
    counts: dict[str, int]
    reach_mm: dict[str, float]
    skin_contains_pen: bool
    skin_strain: float | None = None


def dense_available() -> bool:
    """Return True iff the optional torch + kornia dense matcher stack is importable."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("kornia") is not None
    )


def colour_cloud(depth: np.ndarray, meta: dict) -> np.ndarray:
    """Deproject unaligned depth into a 3-D point (metres) for every colour pixel."""
    import cv2

    h, w = depth.shape
    k = np.array(meta["color_intrinsics"]["k"], dtype=np.float64)
    k1, k2, p1, p2, k3 = meta["color_intrinsics"]["coeffs"]
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x = (u - k[0, 2]) / k[0, 0]
    y = (v - k[1, 2]) / k[1, 1]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    ux = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    uy = y * radial + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y)
    rays_c = np.stack([ux, uy, np.ones_like(ux)], axis=-1)
    cfd = meta["color_from_depth"]
    rot = np.array(cfd["rotation"], dtype=np.float64).reshape(3, 3).T
    trans = np.array(cfd["translation_m"], dtype=np.float64)
    rays_d = rays_c @ rot
    rays_d = rays_d / rays_d[..., 2:3]
    di = meta["intrinsics"]
    du = (rays_d[..., 0] * di["fx"] + di["ppx"]).astype(np.float32)
    dv = (rays_d[..., 1] * di["fy"] + di["ppy"]).astype(np.float32)
    z = cv2.remap(depth.astype(np.float32), du, dv, cv2.INTER_NEAREST, borderValue=0)
    z = z * float(meta["depth_units_m"])
    pts = (rays_d * z[..., None]) @ rot.T + trans
    pts[z <= 0] = np.nan
    return pts


def patch_point(cloud: np.ndarray, p, r: int = PATCH_RADIUS) -> np.ndarray:
    """Median 3-D point in a (2r+1)x(2r+1) window around pixel p, or NaN if sparse."""
    x, y = int(round(float(p[0]))), int(round(float(p[1])))
    win = cloud[max(y - r, 0): y + r + 1, max(x - r, 0): x + r + 1].reshape(-1, 3)
    win = win[np.isfinite(win[:, 2])]
    return np.median(win, axis=0) if len(win) >= MIN_PATCH_SAMPLES else np.full(3, np.nan)


def kabsch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Proper rigid transform (R, t) minimising ||a @ R.T + t - b||_F with det(R) = +1."""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, cb - rot @ ca


def _pen_weights(a: np.ndarray, focus: np.ndarray, sigma_m: float) -> np.ndarray:
    d2 = np.sum((a - focus) ** 2, axis=1)
    weights = np.exp(-0.5 * d2 / (sigma_m * sigma_m))
    if float(weights.sum()) < 1e-12:
        weights = np.exp(-0.5 * (d2 - d2.min()) / (sigma_m * sigma_m))
    return weights


def _weighted_triples(n: int, weights: np.ndarray, iters: int, rng: np.random.Generator) -> np.ndarray:
    probs = weights / float(weights.sum())
    if int(np.count_nonzero(probs > 0.0)) < 3:
        probs = np.full(n, 1.0 / n, dtype=np.float64)
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    draws = np.minimum(np.searchsorted(cdf, rng.random((iters * 2, 3))), n - 1)
    distinct = (draws[:, 0] != draws[:, 1]) & (draws[:, 0] != draws[:, 2]) & (draws[:, 1] != draws[:, 2])
    picks = draws[distinct][:iters]
    if len(picks) < iters:
        extra = np.array([rng.choice(n, 3, replace=False) for _ in range(iters - len(picks))], dtype=np.int64)
        picks = np.vstack([picks, extra]) if len(picks) else extra
    return picks


def ransac_rigid(
    a: np.ndarray,
    b: np.ndarray,
    thresh_m: float,
    rng: np.random.Generator,
    iters: int = RANSAC_ITERS,
    *,
    focus: np.ndarray | None = None,
    sigma_m: float | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, np.ndarray]:
    """Rigid RANSAC over 3-D correspondences; requires >= 4 agreeing inliers.

    When ``focus`` and ``sigma_m`` are given, hypotheses are sampled and scored
    with Gaussian weights around ``focus`` so non-rigid skin stretch cannot lock
    onto an off-centre rigid strip, while the final Kabsch refit stays unweighted
    across all agreeing inliers to preserve full lever arm on rigid motion.
    """
    best = np.zeros(len(a), dtype=bool)
    if len(a) < 4:
        return None, best
    if focus is not None and sigma_m is not None:
        weights = _pen_weights(a, focus, sigma_m)
        best_score = 0.0
        for pick in _weighted_triples(len(a), weights, iters, rng):
            rot, trans = kabsch(a[pick], b[pick])
            inl = np.linalg.norm(a @ rot.T + trans - b, axis=1) < thresh_m
            score = float(weights[inl].sum())
            if score > best_score and int(inl.sum()) >= 4:
                best_score = score
                best = inl
    else:
        for _ in range(iters):
            pick = rng.choice(len(a), 3, replace=False)
            rot, trans = kabsch(a[pick], b[pick])
            inl = np.linalg.norm(a @ rot.T + trans - b, axis=1) < thresh_m
            if inl.sum() > best.sum():
                best = inl
    if best.sum() < 4:
        return None, best
    rot, trans = kabsch(a[best], b[best])
    best = np.linalg.norm(a @ rot.T + trans - b, axis=1) < thresh_m
    if best.sum() < 4:
        return None, best
    return kabsch(a[best], b[best]), best


def tangent_strain(
    a: np.ndarray,
    b: np.ndarray,
    fit: tuple[np.ndarray, np.ndarray] | None,
    rng: np.random.Generator,
    *,
    thresh_m: float = RANSAC_MM / 1000.0,
    max_rigid_err_m: float = STRAIN_MAX_RIGID_ERR_M,
    iters: int = STRAIN_RANSAC_ITERS,
) -> float | None:
    """Estimate maximum principal tangent-plane strain after removing the 3-D rigid fit.

    Removes ``fit`` first so pure 3-D rigid rotation on a curved limb reports ~0 strain,
    then fits a 2-D affine deformation gradient by RANSAC so gross random outliers do
    not bias the strain gate. Returns None when the patch is too sparse or collinear.
    """
    if fit is None or len(a) < STRAIN_MIN_MATCHES:
        return None
    rot, trans = fit
    a_rot = a @ rot.T + trans
    keep = np.linalg.norm(b - a_rot, axis=1) < max_rigid_err_m
    if int(keep.sum()) < STRAIN_MIN_MATCHES:
        return None
    ar, br = a_rot[keep], b[keep]
    center = ar.mean(axis=0)
    _, s_pca, vt = np.linalg.svd(ar - center, full_matrices=False)
    if len(s_pca) < 2 or s_pca[1] < 1e-4:
        return None
    basis = vt[:2]
    p, q = (ar - center) @ basis.T, (br - center) @ basis.T
    n = len(p)
    design = np.column_stack([p, np.ones(n, dtype=np.float64)])
    draws = rng.integers(0, n, size=(iters * 2, 3))
    ok = (draws[:, 0] != draws[:, 1]) & (draws[:, 0] != draws[:, 2]) & (draws[:, 1] != draws[:, 2])
    best = np.zeros(n, dtype=bool)
    best_n = 0
    for idx in draws[ok][:iters]:
        sub = design[idx]
        if abs(float(np.linalg.det(sub))) < 1e-7:
            continue
        model = np.linalg.solve(sub, q[idx])
        inl = np.linalg.norm(q - design @ model, axis=1) < thresh_m
        cnt = int(inl.sum())
        if cnt > best_n:
            best_n, best = cnt, inl
    if best_n < STRAIN_MIN_MATCHES:
        return None
    model, _, _, _ = np.linalg.lstsq(design[best], q[best], rcond=None)
    best = np.linalg.norm(q - design @ model, axis=1) < thresh_m
    if int(best.sum()) < STRAIN_MIN_MATCHES:
        return None
    model, _, _, _ = np.linalg.lstsq(design[best], q[best], rcond=None)
    sv = np.linalg.svd(model[:2, :].T, compute_uv=False)
    return float(max(abs(sv[0] - 1.0), abs(sv[1] - 1.0)))


def rigid_matrix(fit: tuple[np.ndarray, np.ndarray]) -> list[list[float]]:
    """Convert (R, t) into a row-major homogeneous 4x4 JSON-serialisable list."""
    rot, trans = fit
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    out = [[float(v) for v in row] for row in mat[:3]]
    out.append([0.0, 0.0, 0.0, 1.0])
    return out


def read_tags(bgr: np.ndarray, detectors) -> dict[int, np.ndarray]:
    """Read AprilTag corners via violet then CLAHE green views, keeping widest per ID."""
    _ensure_repo_paths()
    from fiducials import stencil

    best: dict[int, tuple[np.ndarray, float]] = {}
    for det in detectors:
        reads = list(det.detect("wrist", stencil.violet_gray(bgr), 0))
        seen = {d.tag_id for d in reads}
        for contrast in (stencil.SKIN_CONTRAST, stencil.SMALL_CONTRAST):
            extra = [d for d in det.detect("wrist", stencil.skin_gray(bgr, contrast), 0) if d.tag_id not in seen]
            reads.extend(extra)
        for d in reads:
            if d.tag_id not in best or d.side_px > best[d.tag_id][1]:
                best[d.tag_id] = (d.corners_px, d.side_px)
    return {tag_id: corners for tag_id, (corners, _) in best.items()}


def arm_masks(
    bgr: np.ndarray,
    cloud: np.ndarray,
    tag_px: dict[int, np.ndarray],
    z_ref: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Segment the arm holding the tags into bare skin and non-tag print masks."""
    import cv2

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    z = cloud[..., 2]
    near = np.isfinite(z) & (np.abs(z - z_ref) < 0.06)
    skin = ((h < 25) | (h > 170)) & (s > 25) & (s < 200) & (v > 60) & (v < 250) & near
    skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab = cv2.connectedComponents(skin)
    around = np.zeros(skin.shape, np.uint8)
    for corners in tag_px.values():
        cv2.fillConvexPoly(around, corners.astype(np.int32), 1)
    around = cv2.dilate(around, np.ones((61, 61), np.uint8))
    votes = np.bincount(lab[around > 0], minlength=n)
    votes[0] = 0
    if votes.max() == 0:
        return None
    arm = cv2.morphologyEx((lab == votes.argmax()).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    arm = cv2.erode(arm, np.ones((15, 15), np.uint8)) & near.astype(np.uint8)
    purple = ((h > 115) & (h < 165) & (s > 35)) | (v < 70)
    purple = cv2.dilate((purple & (arm > 0)).astype(np.uint8), np.ones((13, 13), np.uint8))
    tags = np.zeros_like(arm)
    for corners in tag_px.values():
        centre = corners.mean(axis=0)
        cv2.fillConvexPoly(tags, ((corners - centre) * 1.6 + centre).astype(np.int32), 1)
    bare = (arm > 0) & (purple == 0) & (tags == 0)
    printed = (arm > 0) & (purple > 0) & (tags == 0)
    return bare, printed


def ink_mask(bgr: np.ndarray, skin_mask: np.ndarray, print_mask: np.ndarray) -> np.ndarray:
    """Black tattoo ink on the arm: >= 20% darker than local surroundings and non-violet."""
    import cv2

    b, g, r = (bgr[..., i].astype(np.int16) for i in range(3))
    violet = (b + r) // 2 - g
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark = grey / np.maximum(cv2.GaussianBlur(grey, (0, 0), 25), 1.0)
    arm = cv2.erode((skin_mask | print_mask).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ink = cv2.morphologyEx(
        ((dark < 0.80) & (violet < 6) & arm).astype(np.uint8),
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
    )
    return (cv2.dilate(ink, np.ones((15, 15), np.uint8)) > 0) & arm


def inpaint_print(
    bgr: np.ndarray,
    print_mask: np.ndarray,
    ink: np.ndarray,
    tag_px: dict[int, np.ndarray],
) -> np.ndarray:
    """Paint out print, tags and ink from the arm so a dense matcher sees bare skin only."""
    import cv2

    b, g, r = (bgr[..., i].astype(np.int16) for i in range(3))
    marks = print_mask | ink | (((b + r) // 2 - g) >= 8)
    for corners in tag_px.values():
        hull = np.zeros(marks.shape, np.uint8)
        centre = corners.mean(axis=0)
        cv2.fillConvexPoly(hull, ((corners - centre) * 1.6 + centre).astype(np.int32), 1)
        marks |= hull > 0
    marks = cv2.dilate(marks.astype(np.uint8), np.ones((13, 13), np.uint8))
    return cv2.inpaint(bgr, marks, 7, cv2.INPAINT_TELEA)


def _tag_xyz_map(cloud: np.ndarray, tag_px: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    tag_xyz = {}
    for tag_id, corners in tag_px.items():
        xyz = np.array([patch_point(cloud, pt) for pt in corners])
        if np.isfinite(xyz).all():
            tag_xyz[tag_id] = xyz
    return tag_xyz


class UnusableFrameError(ValueError):
    """A stored capture that cannot contribute to the comparison."""


class CameraError(ValueError):
    """The capture cannot be attributed to a wrist camera."""


# What reading a stored capture's depth file can raise: a truncated one is no zip file at all, a damaged member
# fails to inflate (zlib.error is no OSError), and one cut short ends early. A damaged flag or method in a
# member's header reads as an encrypted or patched member or an unknown compression (RuntimeError and its
# NotImplementedError), and a damaged .npy header fails numpy's parse of it as a Python literal.
CAPTURE_ERRORS = (OSError, EOFError, ValueError, KeyError, TypeError, IndexError, BadZipFile, zlib.error,
                  RuntimeError, SyntaxError, tokenize.TokenError)


def finite_number(value) -> float | None:
    """A JSON number as a float, None for anything else: a string, true or false, a list, and a number that is not
    finite or is too large to be a float. float() alone takes "1.5" and true, and numpy takes them in an array."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def numbers(value) -> np.ndarray:
    """Nested lists of JSON numbers as a float64 array; ValueError unless every element is a finite number."""
    def flat(item):
        return [n for part in item for n in flat(part)] if isinstance(item, list | tuple) else [item]

    if any(finite_number(item) is None for item in flat(value)):
        raise ValueError("not finite numbers")
    return np.asarray(value, dtype=np.float64)   # a ragged list is a ValueError of numpy's own


def fit_seconds(row: dict) -> float | None:
    """How long a stopped row's fit ran, in seconds: its page event is logged that long after its frame was taken.
    None unless `fit_s` is a finite number and not negative, so no capture is timed after its own event."""
    duration = finite_number(row.get("fit_s"))
    return duration if duration is not None and duration >= 0.0 else None


def capture_meta(npz) -> dict:
    """A stored capture's metadata, which is a JSON object: a list or a number there names no serial or intrinsics."""
    meta = json.loads(str(npz["meta"]))
    if not isinstance(meta, dict):
        raise ValueError("capture metadata is not a JSON object")
    return meta


def read_capture(path: Path) -> tuple[dict, np.ndarray]:
    """(a stored capture's metadata, its raw depth). CAPTURE_ERRORS are caught here and nowhere after: what the
    file itself can raise is a damaged capture, and the same exception out of the tag reader or the masks is a
    fault in this code. A serial is a string or is absent: a list or a number there names no camera to look up."""
    try:
        with np.load(path, allow_pickle=False) as npz:
            meta, depth = capture_meta(npz), npz["depth_raw"]
    except CAPTURE_ERRORS as exc:
        raise UnusableFrameError("invalid_capture_data") from exc
    if not isinstance(meta.get("serial"), str | None):
        raise UnusableFrameError("invalid_capture_data")
    return meta, depth


def capture_optics(meta: dict, depth: np.ndarray, colour_shape) -> dict:
    """What colour_cloud deprojects by, read out of a capture's metadata as numbers and handed on in its place:
    the two cameras' intrinsics, the depth camera's place in the colour one and the depth unit. Raises unless
    each is finite JSON numbers of its shape, the focal lengths and the unit above zero, and the depth image the
    colour image's size. colour_cloud is given what is returned, so nothing it computes with was left unread: a
    focal length written as a string is refused here and is no TypeError there."""
    try:
        colour, moved, lens = meta["color_intrinsics"], meta["color_from_depth"], meta["intrinsics"]
        k, coeffs = numbers(colour["k"]), numbers(colour["coeffs"])
        rotation, shift = numbers(moved["rotation"]), numbers(moved["translation_m"])
        focal, units = numbers([lens[name] for name in ("fx", "fy", "ppx", "ppy")]), numbers(meta["depth_units_m"])
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise UnusableFrameError("invalid_capture_data") from exc
    shaped = (k.shape == (3, 3) and coeffs.shape == (5,) and rotation.size == 9 and shift.shape == (3,)
              and focal.shape == (4,) and units.shape == () and min(k[0, 0], k[1, 1], focal[0], focal[1], units) > 0.0)
    if not (shaped and depth.ndim == 2 and depth.dtype.kind in "uif" and depth.shape == tuple(colour_shape[:2])):
        raise UnusableFrameError("invalid_capture_data")
    return {"color_intrinsics": {"k": k, "coeffs": coeffs},
            "color_from_depth": {"rotation": rotation, "translation_m": shift},
            "intrinsics": dict(zip(("fx", "fy", "ppx", "ppy"), map(float, focal), strict=True)),
            "depth_units_m": float(units)}


def _capture_camera(stem, serial, recorded, roles):
    from_serial = roles.get(serial)
    if from_serial is None or (recorded is not None and recorded != from_serial):
        raise CameraError(f"{stem}: unknown or conflicting wrist camera (row {recorded!r}, serial {serial!r})")
    suffix = re.search(r"-(wrist_[A-Za-z0-9_]+)$", stem)
    if suffix and suffix[1] != from_serial:
        raise CameraError(f"{stem}: camera suffix disagrees with capture camera {from_serial}")
    return from_serial


def load_frame(
    png: Path,
    detectors,
    *,
    roles,
    recorded_camera,
    run_name: str = "",
    t: float = 0.0,
    hide_print: bool = False,
) -> Frame:
    """Load one stored wrist frame (.png + .npz), decode tags, masks and SIFT features."""
    import cv2

    meta, depth = read_capture(png.with_suffix(".npz"))
    camera = _capture_camera(png.stem, meta.get("serial"), recorded_camera, roles)
    bgr = cv2.imread(str(png))
    if bgr is None:
        raise UnusableFrameError("unreadable_rgb")
    tag_px = read_tags(bgr, detectors)
    if not tag_px:
        raise UnusableFrameError("no_tags")
    cloud = colour_cloud(depth, capture_optics(meta, depth, bgr.shape))
    tag_xyz = _tag_xyz_map(cloud, tag_px)
    if not tag_xyz:
        raise UnusableFrameError("no_tag_depth")
    z_ref = float(np.mean([xyz[:, 2].mean() for xyz in tag_xyz.values()]))
    found = arm_masks(bgr, cloud, tag_px, z_ref)
    if found is None:
        raise UnusableFrameError("no_arm_mask")
    bare, printed = found
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16)).apply(grey)
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.01, edgeThreshold=12)
    kp, desc = sift.detectAndCompute(clahe, ((bare | printed) * 255).astype(np.uint8))
    if desc is None:
        raise UnusableFrameError("no_sift_features")
    on_skin = np.array([bare[int(k.pt[1]), int(k.pt[0])] for k in kp], dtype=bool)
    ink = ink_mask(bgr, bare, printed)
    seen = inpaint_print(bgr, printed, ink, tag_px) if hide_print else bgr
    return Frame(
        camera=camera,
        name=png.stem,
        bgr=bgr,
        cloud=cloud,
        tag_px=tag_px,
        tag_xyz=tag_xyz,
        skin_mask=bare,
        print_mask=printed,
        ink=ink,
        kp=list(kp),
        desc=desc,
        on_skin=on_skin,
        run=run_name,
        t=float(t),
        seen_bgr=seen,
    )


def match_sift(
    fa: Frame,
    fb: Frame,
    keep_a: np.ndarray,
    keep_b: np.ndarray,
    ratio: float = RATIO,
) -> tuple[np.ndarray, np.ndarray]:
    """Lowe-ratio SIFT matching lifted to 3-D camera points."""
    import cv2

    ia, ib = np.flatnonzero(keep_a), np.flatnonzero(keep_b)
    if len(ia) < 4 or len(ib) < 4:
        return np.empty((0, 3)), np.empty((0, 3))
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(fa.desc[ia], fb.desc[ib], k=2)
    xa, xb = [], []
    for pair in knn:
        if len(pair) < 2 or pair[0].distance > ratio * pair[1].distance:
            continue
        ka, kb = fa.kp[ia[pair[0].queryIdx]].pt, fb.kp[ib[pair[0].trainIdx]].pt
        a3, b3 = patch_point(fa.cloud, ka), patch_point(fb.cloud, kb)
        if np.isfinite(a3).all() and np.isfinite(b3).all():
            xa.append(a3)
            xb.append(b3)
    return (
        np.array(xa, dtype=np.float64).reshape(-1, 3),
        np.array(xb, dtype=np.float64).reshape(-1, 3),
    )


def _masked_pixels(points: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Round in float64, like round(float(p)), including ties to even.
    pixels = np.rint(np.asarray(points, dtype=np.float64)[..., :2].reshape(-1, 2))
    if not np.isfinite(pixels).all():
        raise ValueError("non-finite match coordinate")
    h, w = mask.shape
    inside = ((pixels >= 0) & (pixels < (w, h))).all(axis=1)
    pixels[~inside] = 0  # exclude out-of-range floats before converting to integer indices
    xy = pixels.astype(np.intp)
    x, y = xy[inside].T
    inside[inside] = mask[y, x]
    return xy, inside


def _patch_medians(cloud: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Apply patch_point's radius-two median to all selected centers."""
    h, w = cloud.shape[:2]
    offsets = np.arange(-PATCH_RADIUS, PATCH_RADIUS + 1)
    x = centers[:, 0, None] + offsets
    y = centers[:, 1, None] + offsets
    in_frame = ((y >= 0) & (y < h))[:, :, None] & ((x >= 0) & (x < w))[:, None, :]
    patches = cloud[y.clip(0, h - 1)[:, :, None], x.clip(0, w - 1)[:, None, :]]
    valid = (in_frame & np.isfinite(patches[..., 2])).reshape(len(centers), offsets.size**2)
    patches = patches.reshape(*valid.shape, 3)
    counts = valid.sum(axis=1)
    medians = np.full((len(centers), 3), np.nan)
    # Equal-length groups let np.median use the same samples and dtype as the scalar fit.
    for count in np.unique(counts[counts >= MIN_PATCH_SAMPLES]):
        rows = counts == count
        samples = patches[rows][valid[rows]].reshape(-1, count, 3)
        medians[rows] = np.median(samples, axis=1)
    return medians


def lift_matches(
    fa: Frame,
    fb: Frame,
    pa: np.ndarray,
    pb: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter 2-D matches whose endpoints both lie inside the masks and have valid depth."""
    if len(pa) != len(pb):
        raise ValueError("match endpoint counts differ")
    xy_a, keep_a = _masked_pixels(pa, mask_a)
    xy_b, keep_b = _masked_pixels(pb, mask_b)
    keep = keep_a & keep_b
    a = _patch_medians(fa.cloud, xy_a[keep])
    b = _patch_medians(fb.cloud, xy_b[keep])
    valid = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    return a[valid], b[valid]


CHECKPOINT_NAME = "loftr_outdoor.ckpt"
CHECKPOINT_URL = ("https://huggingface.co/kornia/loftr/resolve/"
                  "0fb3b456cf176746709c38fa9cf80695a1c82dac/" + CHECKPOINT_NAME)
CHECKPOINT_SHA256 = "21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec"


def _checkpoint_bytes(torch, directory: Path) -> bytes:
    path = directory / CHECKPOINT_NAME
    if not path.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(CHECKPOINT_URL, str(path), hash_prefix=CHECKPOINT_SHA256)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(f"{path}: LoFTR outdoor checkpoint SHA-256 mismatch")
    return data


class LoFTRMatcher:
    """Lazy-loaded kornia LoFTR outdoor dense matcher (weights cached on first use)."""

    def __init__(self, *, device: str | None = None, cache_dir: Path | None = None, fp16: bool = False):
        try:
            import kornia.feature as kf
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "LoFTR dense matching requires optional dependencies torch and kornia; "
                "install scripts/vision/requirements-track-replay.txt or pass --no-dense"
            ) from exc
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if fp16 and torch.device(self.device).type != "cuda":
            raise ValueError("LoFTR FP16 autocast requires a CUDA device")
        self.fp16 = fp16
        directory = cache_dir or Path(torch.hub.get_dir()) / "checkpoints"
        data = _checkpoint_bytes(torch, directory)
        state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        self._model = kf.LoFTR(pretrained=None)
        self._model.load_state_dict(state["state_dict"])
        self._model.eval().to(self.device)

    def _tensor_of(self, frame: Frame):
        if frame._tensor is None:
            import cv2

            src = frame.seen_bgr if frame.seen_bgr is not None else frame.bgr
            grey = cv2.createCLAHE(3.0, (16, 16)).apply(cv2.cvtColor(src, cv2.COLOR_BGR2GRAY))
            frame._tensor = self._torch.from_numpy(grey).float()[None, None] / 255.0
        return frame._tensor

    def __call__(self, fa: Frame, fb: Frame) -> tuple[np.ndarray, np.ndarray]:
        autocast = self._torch.autocast("cuda", dtype=self._torch.float16) if self.fp16 else nullcontext()
        with self._torch.inference_mode(), autocast:
            out = self._model({
                "image0": self._tensor_of(fa).to(self.device),
                "image1": self._tensor_of(fb).to(self.device),
            })
        return out["keypoints0"].cpu().numpy(), out["keypoints1"].cpu().numpy()


# --- timestamps & run loading ---------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _iso_epoch(stamp) -> float | None:
    """A run.jsonl event time as epoch seconds: the rig logs an ISO string, a simulator batch draw a number."""
    if not isinstance(stamp, str):
        return finite_number(stamp)
    dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def load_page_events(run_dir: Path) -> list[dict]:
    """Load page events as ``[{kind, stamp, text}, ...]`` from events.jsonl or run.jsonl."""
    events_path = run_dir / "events.jsonl"
    if events_path.is_file():
        return [e for e in _read_jsonl(events_path) if e.get("kind") == "page"]
    run_log = run_dir / "run.jsonl"
    if run_log.is_file():
        out = []
        for row in _read_jsonl(run_log):
            if row.get("kind") == "ros_event" and row.get("event") == "page" and row.get("t") is not None:
                out.append({"kind": "page", "stamp": _iso_epoch(row["t"]), "text": row.get("text", "")})
        return out
    raise FileNotFoundError(
        f"{run_dir}: neither events.jsonl nor run.jsonl is present to obtain frame observation timestamps"
    )


def stop_timestamps(track_rows: list[dict], events: list[dict]) -> dict[int, float]:
    """Pair the largest ordered set of matching stopped track rows to page events."""
    positions: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(track_rows):
        if not row.get("moving"):
            positions[row["op"]].append(idx)
    ends: list[int] = []
    chains: list[tuple[int, float, object]] = []
    for event in events:
        if event.get("kind") != "page":
            continue
        match = _TRACK_EVENT_RE.match(str(event.get("text", "")))
        stamp = finite_number(event.get("stamp"))
        if not match or stamp is None:   # an event stamped with no finite number times no stop
            continue
        for idx in reversed(positions.get(match[1], ())):
            pos = bisect_left(ends, idx)
            link = (idx, stamp, chains[pos - 1] if pos else None)
            if pos == len(ends):
                ends.append(idx)
                chains.append(link)
            elif idx < ends[pos]:
                ends[pos], chains[pos] = idx, link
    stopped_at: dict[int, float] = {}
    link = chains[-1] if chains else None
    while link is not None:
        idx, stamp, link = link
        stopped_at[idx] = stamp
    return stopped_at


def _logged_fit(row, event_time) -> LoggedFit:
    pose, xy, duration = numbers(row["cam_from_print"]), numbers(row["tcp_page_m"]), fit_seconds(row)
    if pose.shape != (4, 4) or xy.shape != (2,) or duration is None or not math.isfinite(event_time - duration):
        raise ValueError("invalid stopped fit")
    return LoggedFit(pose, np.array([*xy, 0.0, 1.0]), len(row.get("ids") or []), row.get("camera"),
                     event_time - duration)


def logged_fits(run_dir: Path, track_rows: list[dict], reasons: dict[str, str]) -> dict[str, LoggedFit]:
    """Only the final stopped row can describe the files left by retries of its op."""
    events = load_page_events(run_dir)
    stopped_at = stop_timestamps(track_rows, events)
    event_counts = Counter(m[1] for e in events if (m := _TRACK_EVENT_RE.match(str(e.get("text", "")))))
    indices = defaultdict(list)
    for idx, row in enumerate(track_rows):
        if not row.get("moving"):
            indices[row["op"]].append(idx)
    out = {}
    for op, occurrences in indices.items():
        idx = occurrences[-1]
        row = track_rows[idx]
        if not row.get("accepted"):
            reasons[op] = "rejected_final_capture"
        elif event_counts[op] != len(occurrences) or any(i not in stopped_at for i in occurrences):
            reasons[op] = "unmatched_stop_event"
        elif not (row.get("cam_from_print") and row.get("tcp_page_m") and row.get("fit_s") is not None):
            reasons[op] = "missing_fit_data"
        else:
            try:
                out[op] = _logged_fit(row, stopped_at[idx])
            except (TypeError, ValueError, OverflowError):
                reasons[op] = "invalid_fit_data"
    return out


def load_run_frames(run_dir: Path, *, min_markers: int = MIN_MARKERS, hide_print: bool = False):
    """Group usable frames by camera and count every discarded stored stem once."""
    _ensure_repo_paths()
    import wrist_cameras
    from fiducials import stencil

    track_rows = _read_jsonl(run_dir / "track.jsonl")
    reasons = {}
    fits = logged_fits(run_dir, track_rows, reasons)
    roles = {c["serial"]: c["role"] for c in wrist_cameras.registry(REPO)}
    ids = frozenset(tag for row in track_rows if isinstance(row.get("ids"), list)   # a row's ids that are ids
                    for tag in row["ids"] if isinstance(tag, int) and not isinstance(tag, bool))
    detectors = [stencil._detector("apriltag_36h11", ids, upsample=up) for up in (False, True)]
    directory = run_dir / "track"
    stems = {p.stem for p in directory.glob("*") if p.suffix in (".png", ".npz")}
    by_camera = defaultdict(list)
    dropped = Counter()
    for stem in sorted(stems):
        fit = fits.get(stem)
        png = directory / f"{stem}.png"
        if fit is None:
            dropped[reasons.get(stem, "no_stopped_capture")] += 1
        elif fit.markers < min_markers:
            dropped["below_marker_floor"] += 1
        elif not png.is_file() or not png.with_suffix(".npz").is_file():
            dropped["missing_rgb_or_depth"] += 1
        else:
            try:
                frame = load_frame(png, detectors, roles=roles, recorded_camera=fit.camera,
                                   run_name=run_dir.name, t=fit.t, hide_print=hide_print)
            except UnusableFrameError as exc:   # a capture that is no use, by its reason; anything else is a fault
                dropped[str(exc)] += 1
                continue
            by_camera[frame.camera].append(frame)
    for frames in by_camera.values():
        frames.sort(key=lambda f: (f.t, f.name))
    return by_camera, fits, dropped


# --- pairwise evaluation, reading rows & scoreboard -----------------------------------


def _moved(fit: tuple[np.ndarray, np.ndarray] | None, point: np.ndarray) -> np.ndarray | None:
    return None if fit is None else fit[0] @ point + fit[1]


def _evaluate_tags1(fa: Frame, fb: Frame, point: np.ndarray) -> np.ndarray | None:
    shared = sorted(set(fa.tag_xyz) & set(fb.tag_xyz))
    if not shared:
        return None
    ta = np.concatenate([fa.tag_xyz[k] for k in shared])
    tb = np.concatenate([fb.tag_xyz[k] for k in shared])
    return _moved(kabsch(ta, tb), point)


def _evaluate_sift(
    fa: Frame,
    fb: Frame,
    point: np.ndarray,
    rng: np.random.Generator,
    methods,
) -> tuple[dict[str, np.ndarray | None], dict[str, tuple[np.ndarray, np.ndarray] | None], dict[str, int]]:
    at: dict[str, np.ndarray | None] = {}
    fits: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
    counts: dict[str, int] = {}
    for name, ka, kb in (("print", ~fa.on_skin, ~fb.on_skin), ("sift", fa.on_skin, fb.on_skin)):
        if name not in methods:
            continue
        xa, xb = match_sift(fa, fb, ka, kb)
        fit, inl = ransac_rigid(xa, xb, RANSAC_MM / 1000.0, rng)
        at[name] = _moved(fit, point)
        fits[name] = fit
        counts[name] = int(inl.sum())
    return at, fits, counts


PEN_DEPTH_MARGIN_M = 0.015


def _contains_pen(matches: np.ndarray, point: np.ndarray) -> bool:
    """Is the pen in front of the camera, inside the first-frame ray footprint, and near the matches' plane?"""
    import cv2

    if point[2] <= 0.0 or not (matches[:, 2] > 0.0).all():
        return False
    center = matches.mean(axis=0)
    normal = np.linalg.svd(matches - center, full_matrices=False)[2][-1]
    if abs(float((point - center) @ normal)) > PEN_DEPTH_MARGIN_M:
        return False
    rays = (matches[:, :2] / matches[:, 2:]).astype(np.float32)
    pen = tuple(point[:2] / point[2])
    return cv2.pointPolygonTest(cv2.convexHull(rays), pen, False) >= 0


def _evaluate_dense(
    fa: Frame,
    fb: Frame,
    point: np.ndarray,
    rng: np.random.Generator,
    dense_matcher: Callable[[Frame, Frame], tuple[np.ndarray, np.ndarray]],
    methods,
) -> tuple[
    dict[str, np.ndarray | None],
    dict[str, tuple[np.ndarray, np.ndarray] | None],
    dict[str, int],
    dict[str, float],
    bool,
    float | None,
]:
    pa, pb = dense_matcher(fa, fb)
    at: dict[str, np.ndarray | None] = {}
    fits: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
    counts: dict[str, int] = {}
    reach_mm: dict[str, float] = {}
    skin_contains_pen = False
    skin_strain: float | None = None
    masks = (
        ("skin", fa.skin_mask & ~fa.ink, fb.skin_mask & ~fb.ink),
        ("ink", fa.ink, fb.ink),
    )
    for name, ma, mb in masks:
        if name not in methods:
            continue
        xa, xb = lift_matches(fa, fb, pa, pb, ma, mb)
        if name == "skin":
            fit, inl = ransac_rigid(xa, xb, RANSAC_MM / 1000.0, rng, focus=point, sigma_m=PEN_LOCAL_SIGMA_M)
        else:
            fit, inl = ransac_rigid(xa, xb, RANSAC_MM / 1000.0, rng)
        at[name] = _moved(fit, point)
        fits[name] = fit
        counts[name] = int(inl.sum())
        if fit is not None:
            reach_mm[name] = float(np.linalg.norm(xa[inl].mean(axis=0) - point) * 1000.0)
            if name == "skin":
                skin_contains_pen = _contains_pen(xa[inl], point)
                skin_strain = tangent_strain(xa, xb, fit, rng)
    return at, fits, counts, reach_mm, skin_contains_pen, skin_strain


def evaluate_pair(
    fa: Frame,
    fb: Frame,
    fit_a: LoggedFit,
    fit_b: LoggedFit,
    rng: np.random.Generator,
    dense_matcher: Callable[[Frame, Frame], tuple[np.ndarray, np.ndarray]] | None = None,
    *,
    min_move_m: float = MIN_MOVE_M,
    methods=SCOREBOARD_METHODS,
) -> PairResult | None:
    """Evaluate all methods on one ordered pair (fa at t0 <= fb at t1)."""
    point = (fit_a.cam_from_print @ fit_a.tip_page_h)[:3]
    stack_b = (fit_b.cam_from_print @ fit_a.tip_page_h)[:3]
    if float(np.linalg.norm(stack_b - point)) < min_move_m:
        return None
    at: dict[str, np.ndarray | None] = {"stack": stack_b}
    if "tags1" in methods:
        at["tags1"] = _evaluate_tags1(fa, fb, point)
    sift_at, fits, counts = _evaluate_sift(fa, fb, point, rng, methods)
    at.update(sift_at)
    reach_mm: dict[str, float] = {}
    skin_contains_pen = False
    skin_strain: float | None = None
    if dense_matcher is not None:
        d_at, d_fits, d_counts, reach_mm, skin_contains_pen, skin_strain = _evaluate_dense(
            fa, fb, point, rng, dense_matcher, methods
        )
        at.update(d_at)
        fits.update(d_fits)
        counts.update(d_counts)
    else:
        for name in ("skin", "ink"):
            at[name] = None
            fits[name] = None
    return PairResult(
        camera=fa.camera,
        run=fa.run,
        a=fa.name,
        b=fb.name,
        t0=float(fa.t),
        t1=float(fb.t),
        at=at,
        fits=fits,
        counts=counts,
        reach_mm=reach_mm,
        skin_contains_pen=skin_contains_pen,
        skin_strain=skin_strain,
    )


def reading_rows_for_pair(
    result: PairResult,
    context,
    trackers: dict,
    *,
    hide_print: bool = False,
) -> list[dict]:
    """Build tatbot.track-reading/1 rows for solved catalogued replay trackers only."""
    ctx_dict = dataclasses.asdict(context)
    strain_ok = result.skin_strain is not None and result.skin_strain <= SKIN_MAX_STRAIN
    stated = result.skin_contains_pen and strain_ok and not hide_print
    rows: list[dict] = []
    for method, tracker_id in CATALOGUE_REPLAY_TRACKERS.items():
        fit = result.fits.get(method)
        if fit is None:
            continue
        count = int(result.counts.get(method, 0))
        tracker = trackers[tracker_id]
        rows.append({
            "t": result.t1,
            "tracker": tracker_id,
            "mode": "shadow",
            "measures": tracker.measures,
            "reference": tracker.reference,
            "value": {
                "frame": result.camera,
                "t0": result.t0,
                "t1": result.t1,
                "matrix": rigid_matrix(fit),
            },
            "sigma_m": tracker.sigma_m(context, count=count) if stated and method == "skin" else None,
            "count": count,
            "context": ctx_dict,
            "ran": "post_run",
        })
    return rows


def scoreboard_row(result: PairResult) -> dict:
    """Serialise one pair's scoreboard row (including unsolved fits, names and reach_mm)."""
    row: dict = {
        "run": result.run,
        "camera": result.camera,
        "skin_contains_pen": result.skin_contains_pen,
        "a": result.a,
        "b": result.b,
        "t0": result.t0,
        "t1": result.t1,
    }
    if result.skin_strain is not None:
        row["skin_strain"] = result.skin_strain
    for name in ("skin", "ink", "sift", "print"):
        if name in result.counts:
            row[f"{name}_count"] = int(result.counts[name])
    for name, dist in result.reach_mm.items():
        row[f"{name}_reach_mm"] = dist
    for name in SCOREBOARD_METHODS:
        val = result.at.get(name)
        row[name] = None if val is None else [float(v) for v in val]
    return row


def pair_sigma_mm(a: list, b: list) -> tuple[float | None, int]:
    """(per-axis sigma in mm of a - b, pairs) over pairs both methods solved."""
    d2 = [
        float(np.sum((np.asarray(x, float) - np.asarray(y, float)) ** 2))
        for x, y in zip(a, b, strict=True)
        if x is not None and y is not None
    ]
    if not d2:
        return None, 0
    return float(math.sqrt(float(np.median(d2)) / MEDIAN_CHI2_3) * 1000.0), len(d2)


def _tri_variance(trio: tuple[str, str, str], at: dict[str, list]) -> dict[str, dict]:
    variances: dict[frozenset[str], float] = {}
    for x, y in itertools.combinations(trio, 2):
        sig, _ = pair_sigma_mm(at[x], at[y])
        if sig is None:
            return {m: {"sigma_mm": None, "var_mm2": None} for m in trio}
        variances[frozenset((x, y))] = sig * sig
    out: dict[str, dict] = {}
    for m in trio:
        others = [o for o in trio if o != m]
        var = (variances[frozenset((m, others[0]))] + variances[frozenset((m, others[1]))] - variances[frozenset(others)]) / 2.0
        out[m] = {"sigma_mm": float(math.sqrt(var)) if var > 0.0 else None, "var_mm2": float(var)}
    return out


def summarize_scoreboard(rows: list[dict]) -> dict:
    """Compute pairwise sigmas, tri-variance own errors, and match-count bins."""
    at = {name: [row.get(name) for row in rows] for name in SCOREBOARD_METHODS}
    pairwise: dict[str, dict[str, dict]] = {}
    for idx, a in enumerate(SCOREBOARD_METHODS[:-1]):
        pairwise[a] = {}
        for b in SCOREBOARD_METHODS[idx + 1:]:
            sig, count = pair_sigma_mm(at[a], at[b])
            pairwise[a][b] = {"sigma_mm": sig, "pairs": count}
    trios = {",".join(trio): _tri_variance(trio, at) for trio in TRIOS}
    bins = []
    for lo, hi in SKIN_MATCH_BINS:
        upper = float("inf") if hi is None else hi
        sel = [
            k for k, row in enumerate(rows)
            if at["skin"][k] is not None and lo <= int(row.get("skin_count", 0)) < upper
        ]
        sig, count = pair_sigma_mm([at["skin"][k] for k in sel], [at["print"][k] for k in sel])
        bins.append({"min": lo, "max": hi, "sigma_mm": sig, "pairs": count})
    return {
        "pairs": len(rows),
        "pairwise_sigma_mm": pairwise,
        "own_sigma_mm": trios,
        "skin_vs_print_by_matches": bins,
    }


def _format_own_entry(method: str, entry: dict) -> str:
    if entry["sigma_mm"] is not None:
        return f"{method} {entry['sigma_mm']:.2f}"
    if entry["var_mm2"] is not None:
        return f"{method} <0 ({entry['var_mm2']:+.3f} mm2)"
    return f"{method} -"


def format_scoreboard(summary: dict) -> str:
    """Format the scoreboard summary as a human-readable table."""
    lines = [f"pairs {summary['pairs']}", "", "per-axis sigma of the difference, mm (pairs)"]
    lines.append("        " + "".join(f"{name:>12s}" for name in SCOREBOARD_METHODS[1:]))
    pairwise = summary["pairwise_sigma_mm"]
    for idx, a in enumerate(SCOREBOARD_METHODS[:-1]):
        cells = []
        for b in SCOREBOARD_METHODS[1:]:
            if SCOREBOARD_METHODS.index(b) <= idx:
                cells.append(" " * 12)
            else:
                cell = pairwise[a][b]
                sig = cell["sigma_mm"]
                cells.append(f"{sig:6.2f} ({cell['pairs']:3d})" if sig is not None else "     -      ")
        lines.append(f"{a:8s}" + "".join(cells))
    lines.extend(["", "each method's own per-axis sigma from three that disagree, mm"])
    for trio_key, own in summary["own_sigma_mm"].items():
        lines.append("  " + "   ".join(_format_own_entry(m, own[m]) for m in trio_key.split(",")))
    lines.extend(["", "skin (LoFTR) against print (SIFT) by agreeing matches: per-axis sigma, mm"])
    for item in summary["skin_vs_print_by_matches"]:
        hi = "" if item["max"] is None else str(item["max"])
        sig = f"{item['sigma_mm']:.2f}" if item["sigma_mm"] is not None else "-"
        lines.append(f"  {item['min']:4d}-{hi:<5} {sig} mm over {item['pairs']} pairs")
    return "\n".join(lines)


def _optional_json(run: Path, name: str) -> dict:
    path = run / name
    return json.loads(path.read_text()) if path.is_file() else {}


def _resource_context(resource: dict) -> dict:
    import yaml

    tool = resource.get("tool") or {}
    kind = None
    tool_id = tool.get("id") or ""
    if re.fullmatch(r"[A-Za-z0-9_-]+", tool_id):
        sheet = REPO / "config/tools" / f"{tool_id}.yaml"
        if sheet.is_file():
            raw = sheet.read_bytes()
            if hashlib.sha256(raw).hexdigest() == tool.get("datasheet_sha256"):
                kind = yaml.safe_load(raw)["kind"]
    mode = resource.get("pen_mode")
    # A dry ride (no dip profile and not a cartridge supply, e.g. contour contact
    # or a fitted diagnostic) and a machine-off press do not identify ink vs probe.
    ink_supplied = resource.get("dip") is not None or tool.get("ink") == "cartridge"
    contact = "hover" if mode == "hover" else "ink" if mode == "ride" and ink_supplied else None
    return {key: value for key, value in (("tool", kind), ("contact", contact)) if value}


def run_context(run: Path, fallback: dict):
    from tracker_context import CONTEXT_FIELDS, OPTIONAL_FIELDS, Context, valid_context_value

    meta = _optional_json(run, "meta.json")
    program = _optional_json(run, "program.json")
    records = [{"surface": program.get("substrate")}, meta.get("tracking_context") or {}]
    for source in (program, meta.get("program") or {}):
        records.extend(_resource_context(r) for r in source.get("resources") or ())
    path = run / "track-readings.jsonl"
    if path.is_file():
        records.extend(r["context"] for r in _read_jsonl(path) if r.get("ran") == "session")
    values = {}
    for field in sorted(CONTEXT_FIELDS):
        stated = {rec[field] for rec in records if rec.get(field) is not None}
        if len(stated) > 1:
            raise ValueError(f"{run}: conflicting recorded {field} values {sorted(stated)}")
        if stated:
            value = stated.pop()
        elif field in fallback:
            value = fallback[field]
        elif field in OPTIONAL_FIELDS and any(field in rec for rec in records):
            value = None
        else:
            raise ValueError(f"{run}: missing context {field}; supply --{field}")
        if field in OPTIONAL_FIELDS and value == "unspecified":
            value = None
        if not valid_context_value(field, value):
            raise ValueError(f"{run}: invalid context {field} {value!r}")
        values[field] = value
    return Context(**values)


_OUTPUT_FILES = {"readings.jsonl", "scoreboard.json"}


def _check_destination(out_dir: Path) -> None:
    if out_dir.resolve().is_relative_to(REPO):
        raise ValueError("--out must be outside the checkout")
    if out_dir.is_symlink() or (out_dir.exists() and not out_dir.is_dir()):
        raise ValueError(f"{out_dir}: expected an output directory")
    if out_dir.exists():
        files = set(out_dir.iterdir())
        if files and ({f.name for f in files} != _OUTPUT_FILES or not all(f.is_file() for f in files)):
            raise ValueError(f"{out_dir}: use a dedicated replay output directory")


def _publish(staged: Path, out_dir: Path) -> None:
    _check_destination(out_dir)
    if not out_dir.exists() or not any(out_dir.iterdir()):
        staged.replace(out_dir)
        return
    # A rerun must switch both products together. Linux renameat2 exchanges
    # nonempty directories on the same filesystem in one operation.
    libc = ctypes.CDLL(None, use_errno=True)
    exchange = getattr(libc, "renameat2", None)
    if exchange is None:
        raise OSError("atomic directory exchange unavailable; choose a new --out")
    at_fdcwd, rename_exchange = -100, 2
    if exchange(at_fdcwd, os.fsencode(staged), at_fdcwd, os.fsencode(out_dir), rename_exchange) != 0:
        raise OSError(ctypes.get_errno(), f"atomic replay replacement failed for {out_dir}")


def _context_overrides(runs, assignments):
    from tracker_context import CONTEXT_FIELDS

    per_run = {r.name: {} for r in runs}
    for name, assignment in assignments:
        key, sep, value = assignment.partition("=")
        if name not in per_run or key not in CONTEXT_FIELDS or not sep or not value:
            raise ValueError(f"--run-context {name} {assignment}: expected an input basename and context FIELD=VALUE")
        if key in per_run[name]:
            raise ValueError(f"--run-context: duplicate {key} for {name}")
        per_run[name][key] = value
    return per_run


def _prepare_runs(runs, fallback, overrides, hide_print):
    if len({r.name for r in runs}) != len(runs):
        raise ValueError("run directories must have distinct basenames in the scoreboard")
    per_run = _context_overrides(runs, overrides)
    contexts, prepared, drops = {}, {}, {}
    for run in runs:
        if not run.is_dir():
            raise ValueError(f"run directory does not exist: {run}")
        by_camera, fits, drops[run.name] = load_run_frames(run, hide_print=hide_print)
        if not any(by_camera.values()):
            raise ValueError(f"{run}: no usable frame (dropped: {dict(drops[run.name])})")
        contexts[run] = run_context(run, fallback | per_run[run.name])
        prepared[run] = (by_camera, fits)
    return contexts, prepared, drops


def replay_runs(
    runs: list[Path],
    out_dir: Path,
    *,
    context=None,
    run_contexts=(),
    methods=SCOREBOARD_METHODS,
    dense_matcher: Callable[[Frame, Frame], tuple[np.ndarray, np.ndarray]] | None = None,
    use_dense: bool = True,
    hide_print: bool = False,
    cache_dir: Path | None = None,
    device: str | None = None,
    fp16: bool = False,
    seed: int = 0,
) -> dict:
    """Replay stored wrist frames across runs, writing readings.jsonl and scoreboard.json."""
    _ensure_repo_paths()
    import cv2
    import track_reading
    import tracker_catalogue

    _check_destination(out_dir)
    if seed < 0:
        raise ValueError("--seed must be nonnegative")
    trackers = tracker_catalogue.load()
    fallback = dataclasses.asdict(context) if dataclasses.is_dataclass(context) else context or {}
    contexts, prepared, drops = _prepare_runs(runs, fallback, run_contexts, hide_print)
    matcher = dense_matcher
    if matcher is None and use_dense and {"skin", "ink"}.intersection(methods):
        matcher = LoFTRMatcher(device=device, cache_dir=cache_dir, fp16=fp16)
    rows, readings = [], []
    for run in runs:
        rng = np.random.default_rng(seed)
        by_camera, fits = prepared.pop(run)
        for frames in by_camera.values():
            for i, fa in enumerate(frames):
                for fb in frames[i + 1:i + MAX_PAIR_GAP + 1]:
                    result = evaluate_pair(fa, fb, fits[fa.name], fits[fb.name], rng, matcher, methods=methods)
                    if result is not None:
                        rows.append(scoreboard_row(result))
                        readings.extend(reading_rows_for_pair(result, contexts[run], trackers, hide_print=hide_print))
    summary = summarize_scoreboard(rows)
    payload = {
        "runs": [r.name for r in runs],
        "seed": seed,
        "hide_print": hide_print,
        "opencv_version": cv2.__version__,
        "dropped_frames": drops,
        "contexts": {r.name: dataclasses.asdict(ctx) for r, ctx in contexts.items()},
        "dense_enabled": matcher is not None,
        "readings_written": len(readings),
        "summary": summary,
        "pairs": rows,
    }
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out_dir.name}-", dir=out_dir.parent) as scratch:
        staged = Path(scratch) / "replay"
        staged.mkdir()
        with (staged / "readings.jsonl").open("w", encoding="utf-8") as stream:
            for row in readings:
                track_reading.write_reading(stream, row, trackers)
        (staged / "scoreboard.json").write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        _publish(staged, out_dir)
    return payload


# --- CLI ------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("runs", nargs="+", type=Path, help="ros-draw run copy directories")
    parser.add_argument("--out", type=Path, required=True, help="output directory for readings.jsonl and scoreboard.json")
    parser.add_argument("--surface", help="context surface (config/substrates.yaml)")
    parser.add_argument("--site", help="context body site or mount")
    parser.add_argument("--contact", choices=("hover", "ink", "probe"), help="context contact")
    parser.add_argument("--stencil", default=None, help="fallback stencil layout, none, or unspecified")
    parser.add_argument("--tool", default=None, help="fallback tool kind or unspecified")
    parser.add_argument("--run-context", nargs=2, action="append", metavar=("RUN", "FIELD=VALUE"),
                        help="context fallback for one input basename (repeatable)")
    parser.add_argument("--no-dense", action="store_true", help="skip learned dense matchers (torch/kornia not needed)")
    parser.add_argument("--hide-print", action="store_true", help="inpaint print, tags and ink before dense matching")
    parser.add_argument("--cache-dir", type=Path, default=None, help="cache directory for downloaded model weights")
    parser.add_argument("--device", default=None, help="torch device for dense matching (default: cuda if available)")
    parser.add_argument("--fp16", action="store_true", help="use CUDA FP16 autocast for LoFTR")
    parser.add_argument("--methods", nargs="+", choices=SCOREBOARD_METHODS, default=SCOREBOARD_METHODS,
                        help="score these methods against the stored fit")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for RANSAC")
    return parser


def main(argv: list[str] | None = None) -> int:
    _ensure_repo_paths()
    from tracker_context import CONTEXT_FIELDS

    args = build_parser().parse_args(argv)
    context = {k: getattr(args, k) for k in CONTEXT_FIELDS if getattr(args, k) is not None}
    try:
        payload = replay_runs(
            args.runs,
            args.out,
            context=context,
            run_contexts=args.run_context or (),
            methods=args.methods,
            use_dense=not args.no_dense,
            hide_print=args.hide_print,
            cache_dir=args.cache_dir,
            device=args.device,
            fp16=args.fp16,
            seed=args.seed,
        )
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        print(f"track replay: {exc}", file=sys.stderr)
        return 1
    print(format_scoreboard(payload["summary"]))
    print(f"\nwrote {payload['readings_written']} readings to {args.out / 'readings.jsonl'}")
    print(f"wrote scoreboard to {args.out / 'scoreboard.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
