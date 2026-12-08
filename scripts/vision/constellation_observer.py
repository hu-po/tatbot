"""The overhead fiducial constellation observer: each turn, 3D world corners of
AprilTag 36h11 skin stickers in the fixed overhead RGB-D view, lifted onto aligned
depth with robot-arm occlusion masking and duplicate/rig-tag filtering.

Supervised by `constellationd` on the overhead camera's node. Uses pure NumPy/OpenCV
only (shares `observer-venv` without scipy) and holds no motion authority.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'scripts/lib'), str(REPO / 'scripts/vision')]

import view_assets  # noqa: E402
from fiducials import config as fid_config  # noqa: E402
from fiducials import detector as fid_det  # noqa: E402
from fiducials import skin_read  # noqa: E402
from live_inputs import capture as read_capture  # noqa: E402
from rgbd_geometry import rgbd_frame  # noqa: E402

SCHEMA = 'tatbot.constellation-observer-turn/1'
DEFAULT_SIGMA_M = 0.0012
ARM_RADIUS_M = 0.08
ARM_STATE_AGE_S = 1.0
DUPLICATE_DIST_PX = 12.0
COLLISION_DIST_PX = 10.0
MAX_EDGE_ASPECT = 1.75
LOCAL_CLAHE_CLIP = 4.0
LOCAL_CLAHE_TILE_PX = 24
TIGHT_ROI_AREA_FRAC = 0.36
CONFIRM_TTL_TURNS = 80
ROI_MEMORY_TURNS = 25
REDISCOVER_INTERVAL = 12
BIRTH_WINDOW_TURNS = 4
BIRTH_DIST_PX = 16.0
WORKSPACE_ROIS: tuple[tuple[float, float, float, float], ...] = (
    (0.15, 0.15, 0.85, 0.98),
    (0.00, 0.00, 1.00, 1.00),
)
_GAMMA_18_LUT = np.array(
    [min(255, int(round(((i / 255.0) ** 1.8) * 255.0))) for i in range(256)],
    dtype=np.uint8,
)


def protocol_stream():
    """Return a clean JSONL reply stream on duplicated fd 1 and redirect stdout to stderr."""
    replies = os.fdopen(os.dup(1), 'w')
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return replies


def lost(reason: str, *, capture_ns: int | None = None, on_arm_count: int = 0) -> dict:
    return {
        'source': 'lost',
        'reason': reason,
        'capture_ns': capture_ns,
        'corners_world': {},
        'marker_count': 0,
        'pixels': {},
        'on_arm_count': on_arm_count,
    }


def _read_arm_states(path: str | Path | None) -> list[dict]:
    if not path:
        return []
    try:
        states = json.loads(Path(path).read_bytes()[: 1 << 20])
    except (OSError, ValueError):
        return []
    return states if isinstance(states, list) else []


def _arm_segments(
    states: list[dict],
    camera_from_world: np.ndarray,
    capture_ns: int,
    *,
    max_age_s: float = ARM_STATE_AGE_S,
) -> list[tuple[np.ndarray, np.ndarray]]:
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    for state in states or ():
        body = state.get('payload') or {}
        age_ns = abs(int(capture_ns) - int((state.get('stamp') or {}).get('wall_ns') or 0))
        if body.get('frame') != 'world' or age_ns > max_age_s * 1e9:
            continue
        links = body.get('links') or ()
        origins = {
            link['frame']: (camera_from_world @ np.asarray(link['pose'], float))[:3, 3]
            for link in links
        }
        segments.extend((origins[link['frame']], origins[link['parent']]) for link in links if link['parent'] in origins)
    return segments


def _on_arm(points: np.ndarray, segments: list[tuple[np.ndarray, np.ndarray]], *, radius_m: float = ARM_RADIUS_M) -> np.ndarray:
    pts = np.nan_to_num(np.asarray(points, float), nan=np.inf, posinf=np.inf)
    near = np.zeros(len(pts), bool)
    for start, end in segments:
        along = end - start
        length2 = float(along @ along)
        with np.errstate(invalid='ignore'):
            t = np.clip((pts - start) @ along / length2, 0.0, 1.0) if length2 > 0 else np.zeros(len(pts))
            near |= np.linalg.norm(pts - (start + np.nan_to_num(t)[:, None] * along), axis=1) < radius_m
    return near


def _load_constellation_config(binding: dict) -> tuple[str, frozenset[int], tuple[float, float]]:
    path = Path(binding['fiducials']) if binding.get('fiducials') else fid_config.DEFAULT_INVENTORY_PATH
    data = json.loads(Path(path).expanduser().read_text())
    constellation = data.get('constellation') or {}
    family = str(constellation.get('family') or data.get('family') or 'apriltag_36h11')
    capacity = fid_config.FAMILY_CAPACITY.get(family, 587)
    allowed: set[int] = set()
    for lo, hi in constellation.get('id_ranges') or [[100, capacity - 1]]:
        allowed.update(range(max(0, int(lo)), min(capacity - 1, int(hi)) + 1))
    excluded = {int(i) for i in constellation.get('excluded_ids', (0, 1, 4, 5, 30))}
    for target in (data.get('targets') or {}).values():
        excluded.update(int(i) for i in target.get('ids', ()))
    edge_sizes = [float(v) for v in (constellation.get('edge_sizes_m') or [0.012, 0.020])]
    edge_bounds = (max(0.004, min(edge_sizes) * 0.70), max(edge_sizes) * 1.40)
    return family, frozenset(allowed - excluded), edge_bounds


def _build_detector(
    allowed_ids: frozenset[int],
    family: str,
    *,
    scale: float = 2.0,
    threshold_constant: float = 4.0,
) -> fid_det.FiducialDetector:
    config = fid_det.DetectorConfig(
        scale=scale,
        upsample_interp='lanczos4',
        adaptive_window_max=43,
        min_side_px=6.0,
        refinement='edges',
        cell_margin=0.25,
        skin=True,
        min_perimeter_rate=0.011,
        threshold_constant=threshold_constant,
        poly_approx_rate=0.04,
    )
    return fid_det.FiducialDetector(allowed_ids, config, family=family, keep_best_per_id=False)


def _crop_bounds(shape: tuple[int, int], roi_frac: tuple[float, float, float, float] | None) -> tuple[int, int, int, int]:
    h, w = shape
    if not roi_frac:
        return 0, 0, w, h
    x0 = max(0, min(w - 1, int(round(roi_frac[0] * w))))
    y0 = max(0, min(h - 1, int(round(roi_frac[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(roi_frac[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(roi_frac[3] * h))))
    return x0, y0, x1, y1


def _local_clahe(crop: np.ndarray, *, gamma: bool = False) -> np.ndarray:
    """Apply green-channel CLAHE sized to ~24 px local tiles so 9-12 px stickers gain crisp contrast."""
    green = crop if crop.ndim == 2 else crop[:, :, 1]
    src = _GAMMA_18_LUT[green] if gamma else np.ascontiguousarray(green, np.uint8)
    tx = max(2, int(round(src.shape[1] / LOCAL_CLAHE_TILE_PX)))
    ty = max(2, int(round(src.shape[0] / LOCAL_CLAHE_TILE_PX)))
    return cv2.createCLAHE(LOCAL_CLAHE_CLIP, (tx, ty)).apply(src)


def _place_crop(shape_hw: tuple[int, int], roi_xyxy: tuple[int, int, int, int], patch: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = roi_xyxy
    if x0 == 0 and y0 == 0 and x1 == shape_hw[1] and y1 == shape_hw[0]:
        return patch
    canvas = np.empty(shape_hw, dtype=np.uint8)
    canvas[y0:y1, x0:x1] = patch
    return canvas


def _is_tight_roi(roi_frac: tuple[float, float, float, float] | None) -> bool:
    if roi_frac is None:
        return False
    return (roi_frac[2] - roi_frac[0]) * (roi_frac[3] - roi_frac[1]) <= TIGHT_ROI_AREA_FRAC


def _track_roi_from_corners(corners_by_id: dict[int, np.ndarray], shape_hw: tuple[int, int]) -> tuple[float, float, float, float]:
    h, w = shape_hw
    pts = np.vstack(list(corners_by_id.values()))
    u_min, v_min = np.min(pts, axis=0)
    u_max, v_max = np.max(pts, axis=0)
    cx, cy = 0.5 * (u_min + u_max) / w, 0.5 * (v_min + v_max) / h
    half_w = max(0.12, 0.78 * (u_max - u_min) / w + 0.05)
    half_h = max(0.14, 0.78 * (v_max - v_min) / h + 0.05)
    return (max(0.0, cx - half_w), max(0.0, cy - half_h), min(1.0, cx + half_w), min(1.0, cy + half_h))


def _colliding_id(center: np.ndarray, seen: dict[int, np.ndarray], tag_id: int) -> int | None:
    for other_id, other_px in seen.items():
        if other_id != tag_id and float(np.linalg.norm(center - other_px.mean(axis=0))) <= COLLISION_DIST_PX:
            return other_id
    return None


def _merge_pass_detections(
    detections: list,
    seen: dict[int, np.ndarray],
    duplicates: set[int],
    confirmed_ids: frozenset[int] = frozenset(),
) -> None:
    counts = Counter(int(d.tag_id) for d in detections)
    for tag_id, count in counts.items():
        if count > 1:
            duplicates.add(tag_id)
            seen.pop(tag_id, None)
    for det in detections:
        tag_id = int(det.tag_id)
        if tag_id in duplicates:
            continue
        center = det.corners_px.mean(axis=0)
        if tag_id in seen:
            if float(np.linalg.norm(center - seen[tag_id].mean(axis=0))) > DUPLICATE_DIST_PX:
                duplicates.add(tag_id)
                seen.pop(tag_id, None)
            continue
        other = _colliding_id(center, seen, tag_id)
        if other is not None:
            if tag_id in confirmed_ids and other not in confirmed_ids:
                seen.pop(other, None)
                seen[tag_id] = det.corners_px
            continue
        seen[tag_id] = det.corners_px


def _lift_marker(
    corners_px: np.ndarray,
    rgbd: dict,
    root_from_camera: np.ndarray,
    arm_segs: list[tuple[np.ndarray, np.ndarray]],
    edge_bounds: tuple[float, float],
) -> tuple[np.ndarray | None, str]:
    depth = skin_read.corner_depth(rgbd['depth_m'], corners_px)
    if depth is None:
        return None, 'no_depth'
    pts_cam = skin_read._ray(rgbd['rays'], corners_px) * depth[:, None]
    if not np.isfinite(pts_cam).all():
        return None, 'nonfinite'
    if arm_segs and bool(_on_arm(pts_cam, arm_segs).any()):
        return None, 'on_arm'
    pts_world = pts_cam @ root_from_camera[:3, :3].T + root_from_camera[:3, 3]
    edges = np.linalg.norm(np.roll(pts_world, -1, axis=0) - pts_world, axis=1)
    min_e, max_e = float(edges.min()), float(edges.max())
    lo_m, hi_m = edge_bounds
    if min_e < lo_m or max_e > hi_m or (max_e / max(min_e, 1e-9)) > MAX_EDGE_ASPECT:
        return None, 'bad_edge'
    return pts_world, 'ok'


class LiveConstellation:
    """Persistent overhead constellation observer supervised by `constellationd`."""

    def __init__(self, binding: dict, detector=None):
        self.calibration, self.robot = binding['calibration'], binding['robot_world']
        self.provenance = {key: binding.get(key) for key in ('observer_epoch', 'evidence_kind')}
        self.provenance['calibration_id'] = self.calibration.get('bundle_id')
        raw_roi = binding.get('roi_frac') or binding.get('roi')
        self.roi_frac = tuple(float(v) for v in raw_roi) if raw_roi else None
        self._track_roi: tuple[float, float, float, float] | None = None
        family, self.allowed_ids, self.edge_bounds = _load_constellation_config(binding)
        self._custom_detector = detector is not None
        self.detector = detector if detector is not None else _build_detector(self.allowed_ids, family, scale=2.0)
        self._track_det = None if self._custom_detector else _build_detector(self.allowed_ids, family, scale=3.0, threshold_constant=4.0)
        self._track_gamma_det = None if self._custom_detector else _build_detector(self.allowed_ids, family, scale=3.0, threshold_constant=2.0)
        self.sequence = 0
        self._turn = 0
        self._confirmed: dict[int, tuple[np.ndarray, int]] = {}
        self._pending: dict[int, tuple[np.ndarray, int]] = {}
        self._pending_outside_roi = False
        self.arm_states: list[dict] = []
        self.capture_reader = read_capture

    def _detect_in_roi(
        self,
        bgr: np.ndarray,
        timestamp_ns: int,
        roi_frac: tuple[float, float, float, float] | None,
        *,
        single_pass: bool = False,
    ) -> dict[int, np.ndarray]:
        roi_xyxy = _crop_bounds(bgr.shape[:2], roi_frac)
        x0, y0, x1, y1 = roi_xyxy
        crop = bgr[y0:y1, x0:x1]
        clahe_full = _place_crop(bgr.shape[:2], roi_xyxy, _local_clahe(crop, gamma=False))
        tight = (not self._custom_detector) and (not single_pass) and _is_tight_roi(roi_frac)
        if tight and self._track_det is not None and self._track_gamma_det is not None:
            gamma_full = _place_crop(bgr.shape[:2], roi_xyxy, _local_clahe(crop, gamma=True))
            passes = ((self._track_det, clahe_full), (self._track_gamma_det, gamma_full))
        elif single_pass:
            passes = ((self.detector, clahe_full),)
        else:
            gray = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            passes = ((self.detector, clahe_full), (self.detector, gray))
        seen: dict[int, np.ndarray] = {}
        duplicates: set[int] = set()
        confirmed_ids = frozenset(self._confirmed)
        for det, img in passes:
            detections = [
                d for d in det.detect('overhead', img, timestamp_ns, roi_xyxy=roi_xyxy)
                if int(d.tag_id) in self.allowed_ids
            ]
            _merge_pass_detections(detections, seen, duplicates, confirmed_ids)
        return seen

    def _recent_confirmed_count(self) -> int:
        return sum(1 for _, last_t in self._confirmed.values() if self._turn - last_t <= ROI_MEMORY_TURNS)

    def _merge_wide_detections(self, found: dict[int, np.ndarray], wide: dict[int, np.ndarray]) -> bool:
        added_new = False
        confirmed_ids = frozenset(self._confirmed)
        for tid, px in wide.items():
            if tid in found:
                continue
            other = _colliding_id(px.mean(axis=0), found, tid)
            if other is None:
                found[tid] = px
                if tid not in confirmed_ids:
                    added_new = True
            elif tid in confirmed_ids and other not in confirmed_ids:
                found.pop(other, None)
                found[tid] = px
        return added_new

    def _detect_with_fallback(self, bgr: np.ndarray, timestamp_ns: int) -> dict[int, np.ndarray]:
        if self.roi_frac is not None:
            return self._detect_in_roi(bgr, timestamp_ns, self.roi_frac)
        if self._track_roi is not None:
            found = self._detect_in_roi(bgr, timestamp_ns, self._track_roi)
            if found:
                need_scan = (
                    (self._turn % REDISCOVER_INTERVAL == 0)
                    or (len(found) + 2 <= self._recent_confirmed_count())
                    or self._pending_outside_roi
                )
                if need_scan:
                    wide = self._detect_in_roi(bgr, timestamp_ns, WORKSPACE_ROIS[0], single_pass=True)
                    self._pending_outside_roi = self._merge_wide_detections(found, wide)
                return found
        self._pending_outside_roi = False
        for roi in WORKSPACE_ROIS:
            found = self._detect_in_roi(bgr, timestamp_ns, roi)
            if found:
                return found
        return {}

    def _filter_transients(
        self,
        corners_world: dict[int, np.ndarray],
        kept_pixels: dict[int, np.ndarray],
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Suppress 1-frame AprilTag bit-flip ghosts once a constellation is established."""
        self._confirmed = {
            tid: item for tid, item in self._confirmed.items()
            if self._turn - item[1] <= CONFIRM_TTL_TURNS
        }
        self._pending = {
            tid: item for tid, item in self._pending.items()
            if self._turn - item[1] <= BIRTH_WINDOW_TURNS
        }
        established = len(self._confirmed) >= 2
        out_world: dict[int, np.ndarray] = {}
        out_px: dict[int, np.ndarray] = {}
        for tid, pts_world in corners_world.items():
            px = kept_pixels[tid]
            center = px.mean(axis=0)
            if not established or tid in self._confirmed:
                self._confirmed[tid] = (center, self._turn)
                self._pending.pop(tid, None)
                out_world[tid] = pts_world
                out_px[tid] = px
                continue
            prev = self._pending.get(tid)
            if prev is not None and float(np.linalg.norm(center - prev[0])) <= BIRTH_DIST_PX:
                self._confirmed[tid] = (center, self._turn)
                self._pending.pop(tid, None)
                out_world[tid] = pts_world
                out_px[tid] = px
            else:
                self._pending[tid] = (center, self._turn)
        return out_world, out_px

    def _update_track_roi(self, kept_pixels: dict[int, np.ndarray], shape_hw: tuple[int, int]) -> None:
        if self.roi_frac is not None:
            return
        roi_pts = dict(kept_pixels)
        for tid, (center, last_t) in self._confirmed.items():
            if tid not in roi_pts and self._turn - last_t <= ROI_MEMORY_TURNS:
                roi_pts[tid] = center.reshape(1, 2)
        self._track_roi = _track_roi_from_corners(roi_pts, shape_hw)

    def observe(self, frame: dict, root_from_camera: np.ndarray) -> dict:
        """Detect constellation stickers and lift valid 3D world corners from aligned depth."""
        self._turn += 1
        capture_ns = int(frame['timestamp_ns'])
        rgbd, warnings = rgbd_frame(frame)
        if warnings:
            return lost('; '.join(warnings), capture_ns=capture_ns)
        detected = self._detect_with_fallback(frame['image'], capture_ns)
        if not detected:
            self._track_roi = None
            return lost('no markers detected', capture_ns=capture_ns)
        arm_segs = _arm_segments(self.arm_states, np.linalg.inv(root_from_camera), capture_ns)
        corners_world: dict[int, np.ndarray] = {}
        kept_pixels: dict[int, np.ndarray] = {}
        on_arm_count = 0
        for tag_id, corners_px in sorted(detected.items()):
            pts_world, status = _lift_marker(corners_px, rgbd, root_from_camera, arm_segs, self.edge_bounds)
            if status == 'on_arm':
                on_arm_count += 1
            elif pts_world is not None:
                corners_world[tag_id] = pts_world
                kept_pixels[tag_id] = corners_px
        corners_world, kept_pixels = self._filter_transients(corners_world, kept_pixels)
        if not corners_world:
            self._track_roi = None
            reason = 'all detected markers occluded by arm' if on_arm_count else 'no valid 3D marker corners'
            return lost(reason, capture_ns=capture_ns, on_arm_count=on_arm_count)
        self._update_track_roi(kept_pixels, frame['image'].shape[:2])
        return {
            'source': 'measured',
            'capture_ns': capture_ns,
            'corners_world': {str(k): np.round(v, 6).tolist() for k, v in corners_world.items()},
            'marker_count': len(corners_world),
            'sigma_m': DEFAULT_SIGMA_M,
            'pixels': {str(k): np.round(kept_pixels[k], 1).tolist() for k in corners_world},
            'on_arm_count': on_arm_count,
        }

    def request(self, req: dict) -> dict:
        started = time.perf_counter()
        errors = dict(req.get('errors') or {})
        obs, camera = lost('no overhead capture'), None
        self.arm_states = _read_arm_states(req.get('arm_state'))
        for source, path in req['captures'].items():
            try:
                views = self.capture_reader(path, self.calibration, self.robot)
                camera, (frame, matrix) = next((name, view) for name, view in views.items() if 'depth_m' in view[0])
                obs = self.observe(frame, matrix)
            except (OSError, ValueError, KeyError, TypeError, StopIteration, cv2.error) as error:
                errors[source] = str(error) or type(error).__name__
                obs = lost(errors[source])
        self.sequence += 1
        return {
            'schema': SCHEMA,
            'frame': 'root',
            'motion_authority': False,
            'camera': camera,
            'constellation': obs,
            'errors': errors,
            'observation_sequence': self.sequence,
            'timings_ms': {'request_total': (time.perf_counter() - started) * 1000.0},
            **self.provenance,
        }


def main():
    binding = Path(sys.argv[1])
    replies = protocol_stream()
    worker = LiveConstellation(json.loads(view_assets.read(binding, 8 * 1024 * 1024)))
    print(json.dumps({'ready': True}), file=replies, flush=True)
    while line := sys.stdin.buffer.readline(16 * 1024 + 1):
        if len(line) > 16 * 1024:
            raise ValueError('constellation observer request exceeds size limit')
        try:
            response = worker.request(json.loads(line))
        except (OSError, ValueError, KeyError, TypeError) as error:
            response = {'schema': SCHEMA, 'frame': 'root', 'motion_authority': False, 'constellation': lost(str(error)),
                        'error': str(error)}
        print(json.dumps(response, allow_nan=False, separators=(',', ':')), file=replies, flush=True)


if __name__ == '__main__':
    main()
