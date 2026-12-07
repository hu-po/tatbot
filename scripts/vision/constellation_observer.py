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
from fiducials import stencil as tile_stencil  # noqa: E402
from live_inputs import capture as read_capture  # noqa: E402
from rgbd_geometry import rgbd_frame  # noqa: E402

SCHEMA = 'tatbot.constellation-observer-turn/1'
DEFAULT_SIGMA_M = 0.0012
ARM_RADIUS_M = 0.08
ARM_STATE_AGE_S = 1.0
DUPLICATE_DIST_PX = 12.0
WORKSPACE_ROIS: tuple[tuple[float, float, float, float], ...] = (
    (0.15, 0.15, 0.85, 0.98),
    (0.00, 0.00, 1.00, 1.00),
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
    edge_bounds = (max(0.004, min(edge_sizes) * 0.45), max(edge_sizes) * 2.0)
    return family, frozenset(allowed - excluded), edge_bounds


def _build_detector(allowed_ids: frozenset[int], family: str) -> fid_det.FiducialDetector:
    config = fid_det.DetectorConfig(
        adaptive_window_max=53,
        min_side_px=6.0,
        refinement='edges',
        cell_margin=0.25,
        skin=True,
        **tile_stencil.SMALL,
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


def _track_roi_from_corners(corners_by_id: dict[int, np.ndarray], shape_hw: tuple[int, int]) -> tuple[float, float, float, float]:
    h, w = shape_hw
    pts = np.vstack(list(corners_by_id.values()))
    u_min, v_min = np.min(pts, axis=0)
    u_max, v_max = np.max(pts, axis=0)
    cx, cy = 0.5 * (u_min + u_max) / w, 0.5 * (v_min + v_max) / h
    half_w = max(0.15, 1.4 * (u_max - u_min) / w)
    half_h = max(0.15, 1.4 * (v_max - v_min) / h)
    return (max(0.0, cx - half_w), max(0.0, cy - half_h), min(1.0, cx + half_w), min(1.0, cy + half_h))


def _merge_pass_detections(detections: list, seen: dict[int, np.ndarray], duplicates: set[int]) -> None:
    counts = Counter(int(d.tag_id) for d in detections)
    for tag_id, count in counts.items():
        if count > 1:
            duplicates.add(tag_id)
            seen.pop(tag_id, None)
    for det in detections:
        tag_id = int(det.tag_id)
        if tag_id in duplicates:
            continue
        if tag_id in seen:
            dist = float(np.linalg.norm(det.corners_px.mean(axis=0) - seen[tag_id].mean(axis=0)))
            if dist > DUPLICATE_DIST_PX:
                duplicates.add(tag_id)
                seen.pop(tag_id, None)
            continue
        seen[tag_id] = det.corners_px


def _lift_marker(
    corners_px: np.ndarray,
    rgbd: dict,
    root_from_camera: np.ndarray,
    arm_segs: list[tuple[np.ndarray, np.ndarray]],
    edge_bounds: tuple[float, float],
) -> tuple[np.ndarray | None, str]:
    depth = tile_stencil.corner_depth(rgbd['depth_m'], corners_px)
    if depth is None:
        return None, 'no_depth'
    pts_cam = tile_stencil._ray(rgbd['rays'], corners_px) * depth[:, None]
    if not np.isfinite(pts_cam).all():
        return None, 'nonfinite'
    if arm_segs and bool(_on_arm(pts_cam, arm_segs).any()):
        return None, 'on_arm'
    pts_world = pts_cam @ root_from_camera[:3, :3].T + root_from_camera[:3, 3]
    edges = np.linalg.norm(np.roll(pts_world, -1, axis=0) - pts_world, axis=1)
    min_e, max_e = float(edges.min()), float(edges.max())
    lo_m, hi_m = edge_bounds
    if min_e < lo_m or max_e > hi_m or (max_e / max(min_e, 1e-9)) > 2.5:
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
        self.detector = detector if detector is not None else _build_detector(self.allowed_ids, family)
        self.sequence = 0
        self.arm_states: list[dict] = []
        self.capture_reader = read_capture

    def _detect_in_roi(self, bgr: np.ndarray, timestamp_ns: int, roi_frac: tuple[float, float, float, float] | None) -> dict[int, np.ndarray]:
        roi_xyxy = _crop_bounds(bgr.shape[:2], roi_frac) if roi_frac is not None else None
        clahe = tile_stencil.skin_gray(bgr, tile_stencil.SMALL_CONTRAST)
        gray = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        seen: dict[int, np.ndarray] = {}
        duplicates: set[int] = set()
        for img in (clahe, gray):
            detections = [d for d in self.detector.detect('overhead', img, timestamp_ns, roi_xyxy=roi_xyxy)
                          if int(d.tag_id) in self.allowed_ids]
            _merge_pass_detections(detections, seen, duplicates)
        return seen

    def _detect_with_fallback(self, bgr: np.ndarray, timestamp_ns: int) -> dict[int, np.ndarray]:
        if self.roi_frac is not None:
            return self._detect_in_roi(bgr, timestamp_ns, self.roi_frac)
        rois = [self._track_roi, *WORKSPACE_ROIS] if self._track_roi is not None else list(WORKSPACE_ROIS)
        for roi in rois:
            found = self._detect_in_roi(bgr, timestamp_ns, roi)
            if found:
                return found
        return {}

    def observe(self, frame: dict, root_from_camera: np.ndarray) -> dict:
        """Detect constellation stickers and lift valid 3D world corners from aligned depth."""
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
        if not corners_world:
            self._track_roi = None
            reason = 'all detected markers occluded by arm' if on_arm_count else 'no valid 3D marker corners'
            return lost(reason, capture_ns=capture_ns, on_arm_count=on_arm_count)
        if self.roi_frac is None:
            self._track_roi = _track_roi_from_corners(kept_pixels, frame['image'].shape[:2])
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
