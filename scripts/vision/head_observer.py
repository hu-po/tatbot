"""The head observer: each turn, a rigid 6-DoF head pose in the fixed overhead RGB-D view,
lifted from 2D facial landmarks onto aligned depth with robot-arm occlusion masking.

The fleet service (`headd`) supervises this on the overhead camera's node. It uses the shared
`scripts/lib/rgbd_observer.py` primitives (exact Brown-Conrady ray lifting, arm masking, Kabsch
SE(3) alignment, SE(3) smoothing, and fd-1 protocol isolation) and holds no motion authority.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'scripts/lib'), str(REPO / 'scripts')]
import rgbd_observer  # noqa: E402
from rgbd_geometry import rgbd_frame  # noqa: E402

SCHEMA = 'tatbot.head-observer-turn/1'
MODEL_SPEC = REPO / 'config/pose-models/mediapipe-face-v1.json'

# Rigid skull/face landmarks (nose bridge, eye corners, glabella/brow, upper cheeks).
RIGID_IDS = (1, 4, 6, 168, 197, 195, 5, 33, 133, 362, 263, 10, 151, 9, 8, 107, 336, 50, 280)
MIN_LANDMARKS = 8
MAX_FIT_RMS_M = 0.015
MAX_CONSECUTIVE_RMS_LOSSES = 10
DEFAULT_SIGMA_M = 0.0012
DEFAULT_SIGMA_RAD = 0.008
ROTATIONS = (None, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180)
# Overlapping workspace search tiles used when no explicit ROI is pinned: center first,
# then 2x2 quadrants, then full frame so a ~120-200 px head anywhere on the table locks fast.
SEARCH_ROIS: tuple[tuple[float, float, float, float], ...] = (
    (0.20, 0.25, 0.80, 0.95),
    (0.00, 0.00, 0.60, 0.65),
    (0.40, 0.00, 1.00, 0.65),
    (0.00, 0.35, 0.60, 1.00),
    (0.40, 0.35, 1.00, 1.00),
    (0.00, 0.00, 1.00, 1.00),
)


def _track_roi_from_uv(uv_full: np.ndarray, shape_hw: tuple[int, int]) -> tuple[float, float, float, float]:
    """Compute a padded fractional ROI around the detected face for the next frame."""
    h, w = shape_hw
    u_min, v_min = np.min(uv_full, axis=0)
    u_max, v_max = np.max(uv_full, axis=0)
    cx, cy = 0.5 * (u_min + u_max) / w, 0.5 * (v_min + v_max) / h
    half_w = max(0.15, 1.4 * (u_max - u_min) / w)
    half_h = max(0.20, 1.4 * (v_max - v_min) / h)
    return (max(0.0, cx - half_w), max(0.0, cy - half_h), min(1.0, cx + half_w), min(1.0, cy + half_h))


def lost(reason: str) -> dict:
    return {'source': 'lost', 'reason': reason}


def rotate_image(image: np.ndarray, code: int | None) -> np.ndarray:
    return image if code is None else cv2.rotate(image, code)


def unrotate_pixels(uv: np.ndarray, code: int | None, crop_shape: tuple[int, int], origin_xy: tuple[int, int]) -> np.ndarray:
    """Map `(u, v)` pixels from a rotated crop back into full-image pixel coordinates."""
    pts = np.asarray(uv, float).reshape(-1, 2)
    ch, cw = crop_shape
    ox, oy = origin_xy
    u_r, v_r = pts[:, 0], pts[:, 1]
    if code is None:
        cx, cy = u_r, v_r
    elif code == cv2.ROTATE_90_COUNTERCLOCKWISE:
        cx, cy = cw - 1.0 - v_r, u_r
    elif code == cv2.ROTATE_90_CLOCKWISE:
        cx, cy = v_r, ch - 1.0 - u_r
    elif code == cv2.ROTATE_180:
        cx, cy = cw - 1.0 - u_r, ch - 1.0 - v_r
    else:
        raise ValueError(f'unsupported rotation code: {code}')
    return np.column_stack((cx + ox, cy + oy))


def _crop_bounds(shape: tuple[int, int], roi_frac: tuple[float, float, float, float] | None) -> tuple[int, int, int, int]:
    h, w = shape
    if not roi_frac:
        return 0, 0, w, h
    x0 = max(0, min(w - 1, int(round(roi_frac[0] * w))))
    y0 = max(0, min(h - 1, int(round(roi_frac[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(roi_frac[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(roi_frac[3] * h))))
    return x0, y0, x1, y1


def anatomical_head_frame(points_by_id: dict[int, np.ndarray]) -> np.ndarray:
    """Construct a right-handed 4x4 camera-from-head pose from 3D skull/face landmarks.

    Origin: centroid of available rigid landmarks.
    +X: lateral right-eye (33/133) -> left-eye (362/263) axis (patient left).
    +Y: inferior -> superior (nose tip 1 -> forehead 10/151/9) axis, orthogonalized.
    +Z: +X x +Y (anterior face normal).
    """
    pts = np.array(list(points_by_id.values()), float)
    origin = pts.mean(axis=0)
    right_side = [points_by_id[i] for i in (33, 133, 50) if i in points_by_id]
    left_side = [points_by_id[i] for i in (263, 362, 280) if i in points_by_id]
    upper = [points_by_id[i] for i in (10, 151, 9, 8) if i in points_by_id]
    lower = [points_by_id[i] for i in (1, 4, 5, 195) if i in points_by_id]
    if not (right_side and left_side and upper and lower):
        raise ValueError('insufficient landmarks for anatomical axes')
    x_vec = np.mean(left_side, axis=0) - np.mean(right_side, axis=0)
    y_raw = np.mean(upper, axis=0) - np.mean(lower, axis=0)
    x_norm = float(np.linalg.norm(x_vec))
    if x_norm < 1e-4:
        raise ValueError('degenerate lateral eye span')
    x_axis = x_vec / x_norm
    y_orth = y_raw - float(y_raw @ x_axis) * x_axis
    y_norm = float(np.linalg.norm(y_orth))
    if y_norm < 1e-4:
        raise ValueError('degenerate vertical face span')
    y_axis = y_orth / y_norm
    z_axis = np.cross(x_axis, y_axis)
    pose = np.eye(4, dtype=float)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x_axis, y_axis, z_axis, origin
    return pose


class MediaPipeFaceDetector:
    """Thin wrapper around MediaPipe FaceLandmarker returning `(N, 2)` pixel landmarks for `RIGID_IDS`."""

    def __init__(self, model_path: Path, *, min_confidence: float = 0.25):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
        )
        self._mp = mp
        self._det = vision.FaceLandmarker.create_from_options(opts)

    def detect(self, bgr: np.ndarray) -> np.ndarray | None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self._det.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        lms = res.face_landmarks[0]
        h, w = bgr.shape[:2]
        return np.array([[lms[lid].x * w, lms[lid].y * h] for lid in RIGID_IDS], float)


class LiveHead:
    """Persistent overhead head-pose observer supervised by `headd` (or offline replay)."""

    def __init__(self, binding: dict, detector=None):
        self.calibration, self.robot = binding['calibration'], binding['robot_world']
        self.provenance = {key: binding.get(key) for key in ('observer_epoch', 'evidence_kind')}
        self.provenance['calibration_id'] = self.calibration.get('bundle_id')
        raw_roi = binding.get('roi_frac') or binding.get('roi')
        self.roi_frac = tuple(float(v) for v in raw_roi) if raw_roi else None
        self._track_roi: tuple[float, float, float, float] | None = None
        if detector is None:
            spec = json.loads(MODEL_SPEC.read_text())
            paths = rgbd_observer.checked_model(spec, binding['model_dir'])
            detector = MediaPipeFaceDetector(paths['face_landmarker'])
            self.provenance['model'] = spec['name']
        else:
            self.provenance.setdefault('model', 'mediapipe-face-v1')
        self.detector = detector
        self.smooth = rgbd_observer.PoseSmoother(alpha_t=0.4, alpha_r=0.35)
        self.sequence = 0
        self.arm_states: list[dict] = []
        self._last_rot: int | None = cv2.ROTATE_90_COUNTERCLOCKWISE
        self._ref_head_pts: dict[int, np.ndarray] | None = None
        self._rms_losses = 0
        self._idle_misses = 0
        self._search_idx = 0
        from live_inputs import capture

        self.capture_reader = capture

    def _detect_with_rotations(self, crop: np.ndarray) -> tuple[np.ndarray | None, int | None]:
        order = [self._last_rot] + [r for r in ROTATIONS if r != self._last_rot]
        for code in order:
            uv = self.detector.detect(rotate_image(crop, code))
            if uv is not None:
                self._last_rot = code
                return uv, code
        return None, None

    def _solve_camera_from_head(self, valid_by_id: dict[int, np.ndarray]) -> tuple[np.ndarray, float]:
        if self._ref_head_pts is None:
            cam_from_head = anatomical_head_frame(valid_by_id)
            head_from_cam = np.linalg.inv(cam_from_head)
            self._ref_head_pts = {
                lid: (head_from_cam[:3, :3] @ pt + head_from_cam[:3, 3])
                for lid, pt in valid_by_id.items()
            }
            return cam_from_head, 0.0
        common = [lid for lid in RIGID_IDS if lid in valid_by_id and lid in self._ref_head_pts]
        if len(common) < MIN_LANDMARKS:
            self._ref_head_pts = None
            return self._solve_camera_from_head(valid_by_id)
        src = np.array([self._ref_head_pts[lid] for lid in common], float)
        dst = np.array([valid_by_id[lid] for lid in common], float)
        rot, trans, rms = rgbd_observer.kabsch_rigid(src, dst)
        pose = np.eye(4, dtype=float)
        pose[:3, :3], pose[:3, 3] = rot, trans
        return pose, rms

    def _detect_in_image(self, image: np.ndarray) -> np.ndarray | None:
        if self.roi_frac is not None:
            rois = [self.roi_frac]
        elif self._track_roi is not None:
            rois = [self._track_roi, *SEARCH_ROIS]
        elif self._idle_misses == 0:
            rois = list(SEARCH_ROIS)
        else:
            # Scene is empty: probe one search tile per turn (~6x less idle CPU) while sweeping all tiles.
            rois = [SEARCH_ROIS[self._search_idx % len(SEARCH_ROIS)]]
            self._search_idx += 1
        for roi in rois:
            x0, y0, x1, y1 = _crop_bounds(image.shape[:2], roi)
            crop = image[y0:y1, x0:x1]
            uv_rot, code = self._detect_with_rotations(crop)
            if uv_rot is not None:
                uv_full = unrotate_pixels(uv_rot, code, crop.shape[:2], (x0, y0))
                if self.roi_frac is None:
                    self._track_roi = _track_roi_from_uv(uv_full, image.shape[:2])
                self._idle_misses = 0
                return uv_full
        self._track_roi = None
        self._idle_misses += 1
        return None

    def head(self, frame: dict, root_from_camera: np.ndarray) -> dict:
        """Estimate one view's rigid head pose in the root/world frame."""
        rgbd, warnings = rgbd_frame(frame)
        if warnings:
            return self._lost('; '.join(warnings))
        uv_full = self._detect_in_image(frame['image'])
        if uv_full is None:
            return self._lost('no face detected')
        pts_cam, centre_z = rgbd_observer.lift_pixels_to_3d(uv_full, rgbd['depth_m'], rays=rgbd.get('rays'))
        arm = rgbd_observer.arm_segments(self.arm_states, np.linalg.inv(root_from_camera), frame['timestamp_ns'])
        valid = np.isfinite(centre_z) & np.isfinite(pts_cam).all(axis=1)
        robot = valid & rgbd_observer.on_arm(pts_cam, arm)
        keep = valid & ~robot
        if int(keep.sum()) < MIN_LANDMARKS:
            return self._lost(f'only {int(keep.sum())} valid landmarks ({MIN_LANDMARKS} needed)')
        valid_by_id = {lid: pts_cam[idx] for idx, lid in enumerate(RIGID_IDS) if keep[idx]}
        try:
            cam_from_head, rms = self._solve_camera_from_head(valid_by_id)
        except ValueError as error:
            return self._lost(str(error))
        if rms > MAX_FIT_RMS_M:
            self._rms_losses += 1
            if self._rms_losses >= MAX_CONSECUTIVE_RMS_LOSSES:
                self._ref_head_pts = None
                self._rms_losses = 0
            return self._lost(f'rigid fit rms {rms * 1000:.1f} mm exceeds limit')
        self._rms_losses = 0
        world_from_head = self.smooth(root_from_camera @ cam_from_head)
        kept_pts = pts_cam[keep] @ root_from_camera[:3, :3].T + root_from_camera[:3, 3]
        return {
            'source': 'measured',
            'capture_ns': int(frame['timestamp_ns']),
            'world_from_head': np.round(world_from_head, 6).tolist(),
            'translation_sigma_m': round(max(DEFAULT_SIGMA_M, rms), 6),
            'rotation_sigma_rad': round(max(DEFAULT_SIGMA_RAD, rms / 0.05), 6),
            'fit_rms_m': round(rms, 6),
            'landmark_count': int(keep.sum()),
            'on_arm_count': int(robot.sum()),
            'landmarks_3d_m': np.round(kept_pts, 4).tolist(),
            'pixels': np.round(uv_full[keep], 1).tolist(),
        }

    def _lost(self, reason: str) -> dict:
        self.smooth.reset()
        return lost(reason)

    def request(self, req: dict) -> dict:
        started = time.perf_counter()
        errors = dict(req.get('errors') or {})
        head, camera = lost('no overhead capture'), None
        self.arm_states = rgbd_observer.read_arm_states(req.get('arm_state'))
        for source, path in req['captures'].items():
            try:
                views = self.capture_reader(path, self.calibration, self.robot)
                camera, (frame, matrix) = next((name, view) for name, view in views.items() if 'depth_m' in view[0])
                head = self.head(frame, matrix)
            except (OSError, ValueError, KeyError, TypeError, StopIteration, cv2.error) as error:
                errors[source] = str(error) or type(error).__name__
                head = self._lost(errors[source])
        if head['source'] != 'measured':
            self.smooth.reset()
        self.sequence += 1
        return {
            'schema': SCHEMA,
            'frame': 'root',
            'motion_authority': False,
            'camera': camera,
            'head': head,
            'errors': errors,
            'observation_sequence': self.sequence,
            'timings_ms': {'request_total': (time.perf_counter() - started) * 1000.0},
            **self.provenance,
        }


def main():
    from view_assets import read

    cv2.setNumThreads(int(os.environ.get('TATBOT_CV_THREADS', '1')))
    if sys.argv[1] == '--audit':
        report = rgbd_observer.audit_model(json.loads(MODEL_SPEC.read_text()), sys.argv[2])
        print(json.dumps(report, indent=1))
        raise SystemExit(0 if set(report.values()) == {'ok'} else 3)
    binding = Path(sys.argv[1])
    replies = rgbd_observer.protocol_stream()
    worker = LiveHead(json.loads(read(binding, 8 * 1024 * 1024)))
    print(json.dumps({'ready': True}), file=replies, flush=True)
    while line := sys.stdin.buffer.readline(16 * 1024 + 1):
        if len(line) > 16 * 1024:
            raise ValueError('head observer request exceeds size limit')
        try:
            response = worker.request(json.loads(line))
        except (OSError, ValueError, KeyError, TypeError) as error:
            worker.smooth.reset()
            response = {'schema': SCHEMA, 'frame': 'root', 'motion_authority': False, 'head': lost(str(error)),
                        'error': str(error)}
        print(json.dumps(response, allow_nan=False, separators=(',', ':')), file=replies, flush=True)


if __name__ == '__main__':
    main()
