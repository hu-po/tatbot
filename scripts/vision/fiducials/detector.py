"""Reusable OpenCV AprilTag detector with an explicit inventory allowlist."""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np

from .config import DetectorProfile, load_inventory
from .geometry import normalize_corners


def tag_dictionary(family: str):
    dictionaries = {
        "apriltag_16h5": cv2.aruco.DICT_APRILTAG_16H5,
        "apriltag_36h11": cv2.aruco.DICT_APRILTAG_36H11,
    }
    if family not in dictionaries:
        raise ValueError(f"unsupported OpenCV fiducial family {family!r}")
    return cv2.aruco.getPredefinedDictionary(dictionaries[family])


def subset_dictionary(family: str, allowed_ids: set[int] | frozenset[int]):
    """(dictionary, id_lut) restricted to `allowed_ids` while preserving `maxCorrectionBits`.

    Matching candidate quads against only the allowed codes avoids scanning all 587 entries of
    DICT_APRILTAG_36H11. Each quad decodes to an allowed ID identically to the full dictionary
    (for every AprilTag family, 2 * maxCorrectionBits < min_hamming_distance, so Hamming balls of
    distinct codes are disjoint; OpenCV < 5 sets maxCorrectionBits to 0). At the detector level under
    OpenCV 5, the subset detector can read more genuine allowed markers than the full dictionary
    because OpenCV groups close/nested contours and a contour decoded as a foreign code no longer
    uses up or suppresses its group. Returns `(base_dictionary, None)` when `allowed_ids` is empty
    or covers the full dictionary.
    """
    base = tag_dictionary(family)
    total = int(base.bytesList.shape[0])
    valid_ids = sorted({int(i) for i in allowed_ids if 0 <= int(i) < total})
    if not valid_ids or len(valid_ids) >= total:
        return base, None
    sub_bytes = base.bytesList[valid_ids].copy()
    if hasattr(cv2.aruco, "ArucoDetector"):
        sub = cv2.aruco.Dictionary(sub_bytes, base.markerSize, base.maxCorrectionBits)
    else:
        # OpenCV 4.6 segfaults on cv2.aruco.Dictionary(bytesList, ...); create + assign is safe.
        sub = cv2.aruco.Dictionary_create(0, base.markerSize)
        sub.bytesList = sub_bytes
        sub.maxCorrectionBits = base.maxCorrectionBits
    return sub, np.asarray(valid_ids, dtype=np.int32)


def _detector_parameters():
    # OpenCV 4.7 made the detector an object; the distribution's 4.6 (the ROS
    # node's system Python) has only the functional API.
    if hasattr(cv2.aruco, "DetectorParameters_create"):
        return cv2.aruco.DetectorParameters_create()
    return cv2.aruco.DetectorParameters()


class _FunctionalDetector:
    """`ArucoDetector.detectMarkers` over OpenCV < 4.7's `aruco.detectMarkers`."""

    def __init__(self, dictionary, params):
        self.dictionary, self.params = dictionary, params

    def detectMarkers(self, gray):  # noqa: N802 -- OpenCV's name
        return cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)

    def setDetectorParameters(self, params):  # noqa: N802 -- OpenCV's name
        self.params = params


class _SubsetDetector:
    """Remap subset-dictionary marker indices back to their original family tag IDs."""

    def __init__(self, detector, id_lut: np.ndarray):
        self.detector, self.id_lut = detector, id_lut

    def detectMarkers(self, gray):  # noqa: N802 -- OpenCV's name
        corners, ids, rejected = self.detector.detectMarkers(gray)
        if ids is not None:
            ids = self.id_lut[ids.astype(np.intp)]
        return corners, ids, rejected

    def setDetectorParameters(self, params):  # noqa: N802 -- OpenCV's name
        self.detector.setDetectorParameters(params)


def _marker_detector(dictionary, params, id_lut: np.ndarray | None = None):
    det = (cv2.aruco.ArucoDetector(dictionary, params) if hasattr(cv2.aruco, "ArucoDetector")
           else _FunctionalDetector(dictionary, params))
    return det if id_lut is None else _SubsetDetector(det, id_lut)


_EDGE_ALONG = np.linspace(0.15, 0.85, 12, dtype=np.float64)
_EDGE_OFFSETS = np.arange(-1.5, 1.5 + 1e-9, 0.25, dtype=np.float64)


def _sample_edges(gray: np.ndarray, points: np.ndarray) -> np.ndarray:
    """OpenCV's INTER_LINEAR interpolation and border handling, across all quads in one remap."""
    mx = np.ascontiguousarray(points[..., 0].reshape(len(points), -1), dtype=np.float32)
    my = np.ascontiguousarray(points[..., 1].reshape(len(points), -1), dtype=np.float32)
    return cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(points.shape[:-1])


def _refine_pass_batch(
    gray: np.ndarray,
    quads: np.ndarray,
    along: np.ndarray,
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One vectorized edge-refinement pass across `(M, 4, 2)` quads."""
    nxt = np.roll(quads, -1, axis=1)
    edges = nxt - quads
    lengths = np.linalg.norm(edges, axis=2)
    ok = np.all(lengths >= 1e-6, axis=1)
    safe_len = np.where(lengths >= 1e-6, lengths, 1.0)
    normals = np.stack((edges[..., 1], -edges[..., 0]), axis=-1) / safe_len[..., None]
    centre = quads.mean(axis=1, keepdims=True)
    mid_out = 0.5 * (quads + nxt) - centre
    signs = np.sign(np.einsum("mij,mij->mi", normals, mid_out))
    normals *= np.where(signs == 0.0, 1.0, signs)[..., None]

    base = quads[:, :, None, :] + along[None, None, :, None] * edges[:, :, None, :]
    pts = base[:, :, :, None, :] + offsets[None, None, None, :, None] * normals[:, :, None, None, :]
    n_exp = normals[:, :, None, None, :]
    step = _sample_edges(gray, pts + n_exp) - _sample_edges(gray, pts - n_exp)
    weight = np.where(step > 0.0, step * step, 0.0)
    total = weight.sum(axis=3)
    seen = total > 0.0
    ok &= np.all(seen.sum(axis=2) >= 4, axis=1)
    shift = np.where(seen, (weight @ offsets) / np.where(seen, total, 1.0), 0.0)
    edge_pts = base + shift[..., None] * normals[:, :, None, :]

    w_seen = seen.astype(np.float64)
    cnt = np.maximum(w_seen.sum(axis=2, keepdims=True), 1.0)
    mean = (edge_pts * w_seen[..., None]).sum(axis=2) / cnt
    d = (edge_pts - mean[:, :, None, :]) * w_seen[..., None]
    dirs = np.linalg.svd(d, full_matrices=False)[2][:, :, 0, :]

    p, u = np.roll(mean, 1, axis=1), np.roll(dirs, 1, axis=1)
    r, v = mean, dirs
    sys_m = np.stack((u, -v), axis=-1)
    det = sys_m[..., 0, 0] * sys_m[..., 1, 1] - sys_m[..., 0, 1] * sys_m[..., 1, 0]
    ok &= np.all(np.abs(det) >= 1e-6, axis=1)
    safe_sys = np.where((np.abs(det) >= 1e-6)[..., None, None], sys_m, np.eye(2))
    t = np.linalg.solve(safe_sys, (r - p)[..., None])[..., 0, 0]
    return p + t[..., None] * u, ok


def refine_edges_batch(
    gray: np.ndarray,
    quads: np.ndarray,
    *,
    reach_px: float = 1.5,
    passes: int = 3,
    max_shift_px: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch vectorized `refine_edges` over `(M, 4, 2)` quads on one float32 image."""
    start = np.asarray(quads, dtype=np.float64).reshape(-1, 4, 2)
    m = len(start)
    if m == 0:
        return start.copy(), np.zeros(0, dtype=bool)
    gray = np.ascontiguousarray(gray, dtype=np.float32)
    cur = start.copy()
    valid = np.ones(m, dtype=bool)
    offsets = _EDGE_OFFSETS if reach_px == 1.5 else np.arange(-reach_px, reach_px + 1e-9, 0.25)
    for _ in range(passes):
        if not np.any(valid):
            break
        nxt, ok = _refine_pass_batch(gray, cur[valid], _EDGE_ALONG, offsets)
        idx = np.flatnonzero(valid)
        valid[idx[~ok]] = False
        cur[idx[ok]] = nxt[ok]
    if np.any(valid):
        shift = np.max(np.linalg.norm(cur[valid] - start[valid], axis=2), axis=1)
        idx = np.flatnonzero(valid)
        valid[idx[shift > max_shift_px]] = False
    return cur, valid


def refine_edges(gray: np.ndarray, corners, *, reach_px: float = 1.5, passes: int = 3,
                 max_shift_px: float = 3.0) -> np.ndarray | None:
    """A detected tag's corners fitted to its outer edge (pixel centres at integers), or None where a side shows no
    edge or the fit moves a corner more than max_shift_px. Along each side the edge between the dark border inside
    and the light margin outside is located on the side's normal: the centroid of the squared intensity step
    taken 1 px either side, over +-reach_px, sampled bilinearly (the AprilTag detector's refine_edges). A line
    through those points is the side; adjacent sides meet at the corners; repeated from the new corners."""
    refined, valid = refine_edges_batch(gray, normalize_corners(corners)[None], reach_px=reach_px, passes=passes,
                                        max_shift_px=max_shift_px)
    return refined[0] if valid[0] else None


@dataclasses.dataclass(frozen=True)
class Detection:
    camera: str
    tag_id: int
    corners_px: np.ndarray
    timestamp_ns: int
    side_px: float
    family: str | None = None


@dataclasses.dataclass(frozen=True)
class DetectorConfig:
    # The image is resized by `scale` before detection, (0, 4]: under 1 to save time on large tags, over 1 to give
    # tags of under 2 px a cell more pixels to threshold and decode.
    scale: float = 1.0
    upsample_interp: str = "cubic"
    adaptive_window_max: int = 45
    min_side_px: float = 12.0
    corner_refinement: bool = True
    # How corner_refinement refines: "subpix" (cornerSubPix) or "edges" (refine_edges on the contour pass's
    # quads). On the D555's 23 px wrist tags OpenCV 4.6's subpix leaves 89% of corner coordinates on whole
    # pixels; over synthetic tags of 20-26 px with known corners it is off by 0.82 px median, more than no
    # refinement (0.54), and the edge fit by 0.11, unbiased, finding every tag. On OpenCV 5.0.0.93 (2026-11-22),
    # recorded D555 series with roughly 23-40 px tags left up to 14.3% of subpix coordinates on whole pixels; on
    # synthetic 20-26 px tags median / p95 corner error was 0.50 / 1.23 px for subpix and 0.09 / 0.23 px for
    # edges, and at 38-42 px the medians were 0.30 and 0.02 px. OpenCV's AprilTag refinement is not offered: its corners sit +0.44 to +0.45 px off in
    # x and y on 4.6 and 5.0, and on 4.6 it misses 30% of such tags (2026-09-29, 2026-11-22).
    refinement: str = "subpix"
    # The share of each code cell's margin left out when its bit is read (OpenCV's default 0.13). On the D555's 23
    # px roof tag, about 3 px a cell, a lamp over the palette bloomed the white cells into the black ones and 0.13
    # read the tag in 0 of 10 frames, 0.30 in 10 of 10; in a dimmed room 2 and 8 of 10; in daylight both read it
    # (2026-09-30).
    cell_margin: float = 0.13
    # A faint, bled transfer on skin (a fiducial layout): each code corrected as far as its dictionary's
    # distance allows (which only a short id allowlist and a check against the printed layout make safe), its bits
    # read from 8 px a cell and its outline fitted looser; an edge fit that fails keeps the contour's corners
    # instead of dropping the tag. On the 2026-10-17 forearm frames: 174 distinct markers against 87 over 24
    # frames, every synthetic one kept (a smaller perimeter, smaller threshold windows and a looser border, tried
    # too, found 16 more on skin and lost 10 of 101 synthetic markers to texture candidates); the edge fit failed
    # on 30% of them.
    skin: bool = False
    # A contour's smallest perimeter as a share of the frame's larger side, whatever ROI is cut from it (OpenCV's
    # minMarkerPerimeterRate, set per image so a window reads as the whole frame does), and OpenCV's
    # adaptiveThreshConstant; OpenCV's 0.03 of the image detected in and 7 when None.
    min_perimeter_rate: float | None = None
    threshold_constant: float | None = None
    poly_approx_rate: float | None = None

    @classmethod
    def from_profile(cls, profile: DetectorProfile) -> "DetectorConfig":
        return cls(**dataclasses.asdict(profile))


class FiducialDetector:
    def __init__(
        self,
        allowed_ids: set[int] | frozenset[int],
        config: DetectorConfig | None = None,
        family: str | None = None,
        keep_best_per_id: bool = False,
        *,
        ids_by_family: dict[str, frozenset[int]] | None = None,
    ):
        self.allowed_ids = frozenset(int(tag_id) for tag_id in allowed_ids)
        self.config = config or DetectorConfig()
        self.keep_best_per_id = keep_best_per_id
        if ids_by_family is None:
            family = family or load_inventory().family
            ids_by_family = {family: self.allowed_ids}
        params = _detector_parameters()
        methods = {"subpix": cv2.aruco.CORNER_REFINE_SUBPIX, "edges": cv2.aruco.CORNER_REFINE_NONE}
        if self.config.refinement not in methods:
            raise ValueError(f"unknown corner refinement {self.config.refinement!r} (subpix or edges)")
        self.fit_edges = self.config.corner_refinement and self.config.refinement == "edges"
        params.cornerRefinementMethod = (
            methods[self.config.refinement]
            if self.config.corner_refinement
            else cv2.aruco.CORNER_REFINE_NONE
        )
        params.adaptiveThreshWinSizeMax = self.config.adaptive_window_max
        params.perspectiveRemoveIgnoredMarginPerCell = self.config.cell_margin
        if self.config.skin:
            params.errorCorrectionRate = 1.0
            params.perspectiveRemovePixelPerCell = 8
            params.polygonalApproxAccuracyRate = 0.06
        if self.config.poly_approx_rate is not None:
            params.polygonalApproxAccuracyRate = self.config.poly_approx_rate
        if self.config.threshold_constant is not None:
            params.adaptiveThreshConstant = self.config.threshold_constant
        self.params = params
        self.detectors = []
        for name, ids in ids_by_family.items():
            allowed = ids & self.allowed_ids
            dictionary, id_lut = subset_dictionary(name, allowed)
            self.detectors.append((name, _marker_detector(dictionary, params, id_lut), allowed))

    @classmethod
    def from_inventory(cls, inventory, config=None, target=None, *, include_spares=False):
        families = inventory.ids_by_family(target, include_spares=include_spares)
        return cls(frozenset().union(*families.values()), config, ids_by_family=families)

    def _refined(self, gray: np.ndarray, candidates: list) -> list:
        """The candidates with their corners fitted to the tag's edges under refinement "edges", dropping one
        whose edges do not fit (no corner to trust there; with `skin`, its contour's corners kept); else as
        detected."""
        if not self.fit_edges or not candidates:
            return candidates
        quads = np.stack([normalize_corners(corners) for _, corners, _ in candidates], axis=0)
        refined, ok = refine_edges_batch(gray, quads)
        if self.config.skin:
            return [(family, refined[i] if ok[i] else corners, tag_id)
                    for i, (family, corners, tag_id) in enumerate(candidates)]
        return [(family, refined[i], tag_id)
                for i, (family, _, tag_id) in enumerate(candidates) if ok[i]]

    def _image(self, frame: np.ndarray, roi_xyxy, *,
               crop_offset: tuple[int, int] | None = None,
               full_shape: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(the grey image detected in: roi_xyxy cut from the frame and resized by `scale`, the cut's offset)."""
        scale = self.config.scale
        if not 0 < scale <= 4.0:
            raise ValueError("detector scale must be in (0, 4]")
        offset = np.zeros(2, dtype=np.float64)
        work = frame
        ref_shape = frame.shape[:2] if full_shape is None else full_shape
        if crop_offset is not None:
            offset[:] = crop_offset
        elif roi_xyxy is not None:
            x0, y0, x1, y1 = roi_xyxy
            height, width = frame.shape[:2]
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError(f"invalid detector ROI {roi_xyxy} for {width}x{height}")
            work = frame[y0:y1, x0:x1]
            offset[:] = (x0, y0)
        if scale != 1.0:
            up_interp = cv2.INTER_LANCZOS4 if self.config.upsample_interp == "lanczos4" else cv2.INTER_CUBIC
            work = cv2.resize(work, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA if scale < 1.0 else up_interp)
        gray = work if work.ndim == 2 else cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        if self.config.min_perimeter_rate is not None:
            self.params.minMarkerPerimeterRate = (self.config.min_perimeter_rate * max(ref_shape) * scale
                                                  / max(gray.shape[:2]))
            for _, detector, _ in self.detectors:
                detector.setDetectorParameters(self.params)
        return gray, offset

    def detect(
        self,
        camera: str,
        frame: np.ndarray,
        timestamp_ns: int,
        roi_xyxy: tuple[int, int, int, int] | None = None,
        *,
        only: frozenset[int] | None = None,
        crop_offset: tuple[int, int] | None = None,
        full_shape: tuple[int, int] | None = None,
    ) -> list[Detection]:
        """Every allowed tag read in the frame; with `only`, those ids alone, the others never refined."""
        scale = self.config.scale
        gray, offset = self._image(frame, roi_xyxy, crop_offset=crop_offset, full_shape=full_shape)
        found: list[Detection] = []
        candidates = []
        for family, detector, allowed in self.detectors:
            corners, ids, _ = detector.detectMarkers(gray)
            if ids is not None:
                candidates.extend((family, corner, int(tag_id))
                                  for corner, tag_id in zip(corners, ids.flatten(), strict=True)
                                  if int(tag_id) in allowed and (only is None or int(tag_id) in only))
        for family, candidate, tag_id in self._refined(gray, candidates):
            pixels = normalize_corners(candidate)
            if scale != 1.0:   # cv2.resize puts a resized pixel's centre u at (u + 0.5) / scale - 0.5 in the frame
                pixels = (pixels + 0.5) / scale - 0.5
            pixels = pixels + offset
            side_px = float(
                np.mean(
                    [np.linalg.norm(pixels[index] - pixels[(index + 1) % 4]) for index in range(4)]
                )
            )
            if side_px < self.config.min_side_px:
                continue
            detection = Detection(camera, tag_id, pixels, int(timestamp_ns), side_px, family)
            found.append(detection)
        if not self.keep_best_per_id:
            return found
        best: dict[tuple[str | None, int], Detection] = {}
        for detection in found:
            key = detection.family, detection.tag_id
            if key not in best or detection.side_px > best[key].side_px:
                best[key] = detection
        return list(best.values())
