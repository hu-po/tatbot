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
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(REPO / 'python/tatbot_contracts/src'),
    str(REPO / 'scripts/lib'),
    str(REPO / 'scripts/vision'),
]

import curved_overhead  # noqa: E402
import view_assets  # noqa: E402
from fiducials import config as fid_config  # noqa: E402
from fiducials import detector as fid_det  # noqa: E402
from fiducials import skin_read  # noqa: E402
from live_inputs import capture as read_capture  # noqa: E402
from rgbd_geometry import rgbd_frame  # noqa: E402
from tatbot_contracts.constellation_lift import (  # noqa: E402
    ARM_RADIUS_M,
    DEPTH_BAND_M,
    DEPTH_COMPACT_RETRY_HALF_PX,
    DEPTH_MIN_MIRRORED_PX,
    DEPTH_OWN_BAND_M,
    DEPTH_OWN_RADIUS_PX,
    DEPTH_WINDOW_HALF_PX,
    MAX_CORNER_PLANE_DISTANCE_M,
    MAX_EDGE_ASPECT,
    MIN_SIDE_PX,
    check_lifted_quad,
    edge_bounds_for_sizes,
)

SCHEMA = 'tatbot.constellation-observer-turn/1'
DEFAULT_SIGMA_M = 0.0012
ARM_STATE_AGE_S = 1.0
DUPLICATE_DIST_PX = 12.0
COLLISION_DIST_PX = 10.0
LOCAL_CLAHE_CLIP = 4.0
LOCAL_CLAHE_TILE_PX = 24
TIGHT_ROI_AREA_FRAC = 0.36
CONFIRM_TTL_TURNS = 80
ROI_MEMORY_TURNS = 25
REDISCOVER_INTERVAL = 12
BIRTH_WINDOW_TURNS = 4
BIRTH_DIST_PX = 16.0
# Where a lost constellation is looked for first (frame fractions x0, y0, x1, y1), then the whole frame. The first
# spans the frame's height: on its boom (2026-12-18) the overhead looks at the page from above its near side, which
# puts the page in the top fifth of the frame, and a scan stopping at the 15% line read 4-5 of 10 stickers in sim.
WORKSPACE_ROIS: tuple[tuple[float, float, float, float], ...] = (
    (0.15, 0.00, 0.85, 1.00),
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


def lost(reason: str, *, capture_ns: int | None = None, rejected: dict[str, int] | None = None) -> dict:
    rejected = rejected or {}
    return {
        'source': 'lost',
        'reason': reason,
        'capture_ns': capture_ns,
        'corners_world': {},
        'marker_count': 0,
        'pixels': {},
        'on_arm_count': rejected.get('on_arm', 0),
        'rejected': rejected,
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
    edge_bounds = edge_bounds_for_sizes(edge_sizes)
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
        min_side_px=MIN_SIDE_PX,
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
    max_plane_m: float = MAX_CORNER_PLANE_DISTANCE_M,
) -> tuple[np.ndarray | None, str]:
    """A sticker's corners in the world, or None and why not.

    Depth comes from windows centred on the corners. Where those give no sticker's shape, as at the edge of a limb or a
    block, it is read again from the sticker's own pixels and held to the same shape.
    """
    centred = skin_read.corner_depth(
        rgbd['depth_m'],
        corners_px,
        half=DEPTH_WINDOW_HALF_PX,
        band_m=DEPTH_BAND_M,
        retry_half=DEPTH_COMPACT_RETRY_HALF_PX,
        retry_min_samples=DEPTH_MIN_MIRRORED_PX,
    )
    points, status = _lift_at(centred, corners_px, rgbd, root_from_camera, arm_segs, edge_bounds, max_plane_m)
    if status not in ('no_depth', 'bad_edge', 'nonplanar'):
        return points, status
    own = skin_read.own_corner_depth(
        rgbd['depth_m'], corners_px, radius_px=DEPTH_OWN_RADIUS_PX, start_band_m=DEPTH_BAND_M, band_m=DEPTH_OWN_BAND_M,
    )
    again, own_status = _lift_at(own, corners_px, rgbd, root_from_camera, arm_segs, edge_bounds, max_plane_m)
    return (again, own_status) if own_status in ('ok', 'on_arm') else (None, status)


def _lift_at(
    depth: np.ndarray | None,
    corners_px: np.ndarray,
    rgbd: dict,
    root_from_camera: np.ndarray,
    arm_segs: list[tuple[np.ndarray, np.ndarray]],
    edge_bounds: tuple[float, float],
    max_plane_m: float,
) -> tuple[np.ndarray | None, str]:
    """`_lift_marker` at the corner depths given."""
    if depth is None:
        return None, 'no_depth'
    pts_cam = skin_read._ray(rgbd['rays'], corners_px) * depth[:, None]
    pts_world = pts_cam @ root_from_camera[:3, :3].T + root_from_camera[:3, 3]
    if not np.isfinite(pts_world).all():
        return None, 'nonfinite'
    if arm_segs and bool(_on_arm(pts_cam, arm_segs).any()):
        return None, 'on_arm'
    ok_quad, quad_status = check_lifted_quad(
        pts_world,
        edge_bounds,
        max_edge_aspect=MAX_EDGE_ASPECT,
        max_plane_distance_m=max_plane_m,
    )
    if not ok_quad:
        return None, quad_status
    return pts_world, 'ok'


# A sticker the detector lost is looked for in a square this many times as wide as it was last seen. On 23 lost ones
# (one scene, 2026-12-26) the model read 11 at 1.4 to 1.5, fewer either side, and none in the 36 px square used before.
LOST_REGION_SCALE = 1.45
# Half the side of the square the detector looks in again for a sticker it has just lost: three contrast tiles across. On
# 20 frames of two days (2026-12-28) and nine shifts of the square, 64 to 80 px across found 97% of the stickers in them;
# 56 px, two tiles, 84% and 96 px, four, 90%.
SECOND_LOOK_HALF_PX = 3 * LOCAL_CLAHE_TILE_PX // 2
# A still scene, against the last capture: stickers within STILL_PX (their jitter stays under 1.5 px), and at most
# STILL_SHARE of a small grey copy of the picture more than STILL_LEVELS brighter or darker.
STILL_PX = 2.5
STILL_LEVELS = 16
STILL_SHARE = 0.002


# Raw depth kept around each sticker, in pixels: the model reads bend from 28 mm around it, 30 px here from 0.8 m up.
DEPTH_PATCH_PX = 64


def _depth_patch(depth_m: np.ndarray | None, bbox: tuple[float, float, float, float]) -> tuple[np.ndarray, tuple[int, int]]:
    """The unscaled depth around a region (zero where there is none) and the picture pixel of its first corner."""
    x0, y0 = (int(round(0.5 * (bbox[k] + bbox[k + 2]))) - DEPTH_PATCH_PX // 2 for k in (0, 1))
    out = np.zeros((DEPTH_PATCH_PX, DEPTH_PATCH_PX), dtype=np.float32)
    if depth_m is not None:
        h, w = depth_m.shape[:2]
        xa, xb, ya, yb = max(x0, 0), min(x0 + DEPTH_PATCH_PX, w), max(y0, 0), min(y0 + DEPTH_PATCH_PX, h)
        if xa < xb and ya < yb:
            win = depth_m[ya:yb, xa:xb]
            out[ya - y0:yb - y0, xa - x0:xb - x0] = np.where(np.isfinite(win) & (win > 0.0), win, 0.0)
    return out, (x0, y0)


def _lost_region(corners_px: np.ndarray) -> tuple[float, float, float, float]:
    """The square to look for a lost sticker in, from its corners when last seen."""
    arr = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    (cx, cy), half = arr.mean(axis=0), 0.5 * LOST_REGION_SCALE * float(np.ptp(arr, axis=0).max())
    return (cx - half, cy - half, cx + half, cy + half)


class _ShadowCropRecorder:
    """Records what the detector saw of each sticker, for scoring the curved model offline (tatbot_fiducials.shadow).

    It runs as long as the service does: every `sample_every`-th frame while something moves, one a `still_s` while
    nothing does, and the oldest captures under `keep_root` go once they pass `max_bytes`.
    """

    def __init__(self, out_dir: Path, *, keep_root: Path | None = None, sample_every: int = 15, still_s: float = 60.0,
                 max_bytes: int = 2_000_000_000, pad_scale: float = 1.62):
        self.out_dir = Path(out_dir)
        self.sample_every = max(1, int(sample_every))
        self.still_s = float(still_s)
        self.max_bytes = int(max_bytes)
        self.pad_scale = float(pad_scale)
        self._seen = 0
        self._saved = 0
        # Oldest first: a capture's directory is named by its start time and its file by its number.
        self._kept = deque((f, f.stat().st_size) for f in sorted(Path(keep_root or out_dir).rglob('frame_*.npz')))
        self._kept_bytes = sum(size for _, size in self._kept)
        self._last_ns: int | None = None
        self._last_view: np.ndarray | None = None
        self._last_centers: dict[int, np.ndarray] = {}

    def _still(self, image: np.ndarray, centers: dict[int, np.ndarray], capture_ns: int) -> bool:
        """Whether this frame shows nothing the last capture did not; one that does is remembered as the last."""
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        view = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)
        if self._last_view is not None and abs(capture_ns - self._last_ns) < self.still_s * 1e9:
            moved = any(tid not in self._last_centers or np.linalg.norm(c - self._last_centers[tid]) > STILL_PX
                        for tid, c in centers.items())
            if not moved and np.mean(np.abs(view - self._last_view) > STILL_LEVELS) <= STILL_SHARE:
                return True
        self._last_view, self._last_ns = view, capture_ns
        self._last_centers.update(centers)
        return False

    def _keep(self, path: Path) -> None:
        """Count a new capture and delete the oldest past `max_bytes`."""
        size = path.stat().st_size
        self._kept.append((path, size))
        self._kept_bytes += size
        while self._kept_bytes > self.max_bytes and len(self._kept) > 1:
            old, size = self._kept.popleft()
            old.unlink(missing_ok=True)
            self._kept_bytes -= size

    def _extract_crop(
        self, rgb: np.ndarray, depth_m: np.ndarray | None, intr: tuple[float, float, float, float],
        bbox: tuple[float, float, float, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = rgb.shape[:2]
        fx, fy, cx, cy = intr
        span = max(bbox[2] - bbox[0], bbox[3] - bbox[1], 11.0)
        side = max(span * self.pad_scale, 24.0)
        x0 = float(np.clip(0.5 * (bbox[0] + bbox[2]) - 0.5 * side, 0.0, max(w - side, 0.0)))
        y0 = float(np.clip(0.5 * (bbox[1] + bbox[3]) - 0.5 * side, 0.0, max(h - side, 0.0)))
        # The model's own crop (tatbot_fiducials.crops._extract_square_patch): cut on whole pixels instead, a 12 px
        # sticker sits up to a pixel off where crop_intrinsic and the scorer place it.
        mat = cv2.getAffineTransform(np.float32([[x0, y0], [x0 + side, y0], [x0, y0 + side]]),
                                     np.float32([[0, 0], [128, 0], [0, 128]]))
        c_rgb = cv2.warpAffine(rgb, mat, (128, 128), flags=cv2.INTER_AREA if side > 128 else cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        if depth_m is not None:
            dep = np.where(np.isfinite(depth_m) & (depth_m > 0.0), depth_m, 0.0).astype(np.float32)
            c_dep = cv2.warpAffine(dep, mat, (128, 128), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        else:
            c_dep = np.zeros((128, 128), dtype=np.float32)
        scale = 128.0 / max(side, 1e-6)
        c_intr = np.array([fx * scale, fy * scale, (cx - x0) * scale, (cy - y0) * scale], dtype=np.float32)
        return c_rgb, c_dep, c_intr

    def observe_frame(
        self, *, image: np.ndarray, depth_m: np.ndarray | None, intrinsic: tuple[float, float, float, float],
        capture_ns: int, detected_px: dict[int, np.ndarray], kept_px: dict[int, np.ndarray],
        missed_priors: dict[int, np.ndarray] | None = None, rejected_reasons: dict[int, str] | None = None,
        allowed_ids: set[int] | None = None, is_bgr: bool = True, edge_m: float | None = None,
    ) -> None:
        del allowed_ids
        self._seen += 1
        if (self._seen - 1) % self.sample_every != 0:
            return
        items: list[tuple[int, str, tuple[float, float, float, float], np.ndarray]] = []
        rej = rejected_reasons or {}
        for tid, px in sorted(detected_px.items()):
            arr = np.asarray(px, dtype=np.float32).reshape(4, 2)
            src = 'classical_kept' if tid in kept_px else f'classical_rejected:{rej.get(tid, "unknown")}'
            items.append((int(tid), src, (float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())), arr))
        for tid, last_px in sorted((missed_priors or {}).items()):
            if tid not in detected_px:
                items.append((int(tid), 'missed_prior', _lost_region(last_px), np.full((4, 2), np.nan, dtype=np.float32)))
        if not items:
            return
        if self._still(image, {tid: np.array([b[0] + b[2], b[1] + b[3]]) / 2 for tid, _, b, _ in items}, int(capture_ns)):
            return
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if (is_bgr and image.ndim == 3) else image
        rgbs, deps, intrs, tids, srcs, bboxes, corners, patches = [], [], [], [], [], [], [], []
        for tid, src, bbox, c_px in items[:12]:
            c_rgb, c_dep, c_intr = self._extract_crop(rgb, depth_m, intrinsic, bbox)
            rgbs.append(c_rgb)
            deps.append(c_dep)
            intrs.append(c_intr)
            tids.append(tid)
            srcs.append(src)
            bboxes.append(bbox)
            corners.append(c_px)
            patches.append(_depth_patch(depth_m, bbox))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.out_dir / f'frame_{self._saved:06d}.npz'
        np.savez_compressed(
            out_path,
            capture_ns=np.int64(capture_ns),
            edge_m=np.float32(0.015 if edge_m is None else edge_m),
            intrinsic=np.asarray(intrinsic, dtype=np.float32),
            crop_rgb=np.stack(rgbs, axis=0),
            crop_depth_m=np.stack(deps, axis=0),
            crop_intrinsic=np.stack(intrs, axis=0),
            bbox_xyxy=np.asarray(bboxes, dtype=np.float32),
            cls_corners_px=np.stack(corners, axis=0),
            patch_depth_m=np.stack([p for p, _ in patches], axis=0),
            patch_xy=np.asarray([xy for _, xy in patches], dtype=np.int32),
            tag_id=np.asarray(tids, dtype=np.int32),
            source=np.asarray(srcs),
        )
        self._saved += 1
        self._keep(out_path)


def _init_fiducial_shadow(binding: dict):
    """The recorder of sticker crops the curved model is scored and trained on, on by default."""
    flag = os.environ.get('TATBOT_FIDUCIAL_SHADOW', '').strip().lower()
    if flag in ('0', 'false', 'off', 'none'):
        return None
    if os.environ.get('PYTEST_CURRENT_TEST') and flag not in ('1', 'true', 'on') and not binding.get('fiducial_shadow_dir'):
        return None
    log_root = Path(os.environ.get('TATBOT_LOG_ROOT', Path.home() / 'tatbot-logs')).expanduser()
    stamp = f'{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}-{os.getpid()}'
    every = int(os.environ.get('TATBOT_FIDUCIAL_SHADOW_EVERY', str(binding.get('fiducial_shadow_every', 15))))
    cap_dir = binding.get('fiducial_shadow_dir') or os.environ.get('TATBOT_FIDUCIAL_SHADOW_DIR')
    root = Path(cap_dir).expanduser() if cap_dir else (log_root / 'fiducial-shadow' / 'captures')
    max_gb = float(os.environ.get('TATBOT_FIDUCIAL_SHADOW_MAX_GB', str(binding.get('fiducial_shadow_max_gb', 2.0))))
    return _ShadowCropRecorder(root / stamp, keep_root=root, sample_every=every, max_bytes=int(max_gb * 1e9))


def _init_curved(binding: dict) -> curved_overhead.CurvedOverhead | None:
    """The curved-sticker reader, where the service names its model. Without it the detector goes on alone."""
    if not binding.get('model_dir'):
        return None
    try:
        return curved_overhead.CurvedOverhead(curved_overhead.load_reader(binding['model_dir']))
    except (OSError, ValueError, KeyError, ImportError, cv2.error) as error:
        print(f'curved stickers not read: {error}', file=sys.stderr, flush=True)
        return None


def _bbox(corners_px: np.ndarray) -> tuple[float, float, float, float]:
    lo, hi = corners_px.min(axis=0), corners_px.max(axis=0)
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def _intrinsic_from_rgbd(frame: dict, rgbd: dict) -> tuple[float, float, float, float] | None:
    intr = frame.get('intrinsics') or frame.get('intrinsic')
    if isinstance(intr, dict) and all(k in intr for k in ('fx', 'fy', 'cx', 'cy')):
        return (float(intr['fx']), float(intr['fy']), float(intr['cx']), float(intr['cy']))
    rays = rgbd.get('rays')
    if rays is not None and rays.ndim == 3 and rays.shape[0] >= 2 and rays.shape[1] >= 2:
        du = float(rays[0, 1, 0] - rays[0, 0, 0])
        dv = float(rays[1, 0, 1] - rays[0, 0, 1])
        if abs(du) > 1e-9 and abs(dv) > 1e-9:
            fx, fy = 1.0 / du, 1.0 / dv
            return (fx, fy, -float(rays[0, 0, 0]) * fx + 0.5, -float(rays[0, 0, 1]) * fy + 0.5)
    return None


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
        self._last_px: dict[int, np.ndarray] = {}   # each kept sticker's corners when last seen, for the shadow recorder
        self._pending_outside_roi = False
        self.arm_states: list[dict] = []
        self.capture_reader = read_capture
        self._shadow = _init_fiducial_shadow(binding)
        self._curved = _init_curved(binding)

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
        clahe_crop = _local_clahe(crop, gamma=False)
        direct = not self._custom_detector
        clahe_img = clahe_crop if direct else _place_crop(bgr.shape[:2], roi_xyxy, clahe_crop)
        tight = direct and (not single_pass) and _is_tight_roi(roi_frac)
        if tight and self._track_det is not None and self._track_gamma_det is not None:
            passes = ((self._track_det, clahe_img), (self._track_gamma_det, None))
        elif single_pass:
            passes = ((self.detector, clahe_img),)
        else:
            src = crop if direct else bgr
            gray = src if src.ndim == 2 else cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
            passes = ((self.detector, clahe_img), (self.detector, gray))
        seen: dict[int, np.ndarray] = {}
        duplicates: set[int] = set()
        confirmed_ids = frozenset(self._confirmed)
        for det, img in passes:
            if img is None:
                recent = {tid for tid, (_, last_t) in self._confirmed.items() if self._turn - last_t <= ROI_MEMORY_TURNS}
                if len(recent) >= 2 and self._turn % REDISCOVER_INTERVAL != 0 and recent <= seen.keys():
                    break
                img = _local_clahe(crop, gamma=True)
            raw = (det.detect('overhead', img, timestamp_ns, crop_offset=(x0, y0), full_shape=bgr.shape[:2])
                   if direct else det.detect('overhead', img, timestamp_ns, roi_xyxy=roi_xyxy))
            detections = [d for d in raw if int(d.tag_id) in self.allowed_ids]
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

    def _look_again(self, bgr: np.ndarray, timestamp_ns: int, found: dict[int, np.ndarray]) -> None:
        """Add to `found` each sticker kept lately and missed now that a look at only the spot it was in still reads.

        Whether the detector reads a sticker of 2 px a cell turns on where the contrast tiles fall on it, so one that
        has not moved drops out of some turns. Only the same sticker is taken, so this adds no false one.
        """
        if self._track_gamma_det is None:
            return
        h, w = bgr.shape[:2]
        for tid, last_px in self._lately_lost(found).items():
            x, y = np.round(last_px.mean(axis=0)).astype(int)
            x0, x1 = max(0, x - SECOND_LOOK_HALF_PX), min(w, x + SECOND_LOOK_HALF_PX)
            y0, y1 = max(0, y - SECOND_LOOK_HALF_PX), min(h, y + SECOND_LOOK_HALF_PX)
            if x0 >= x1 or y0 >= y1:
                continue
            spot = _local_clahe(bgr[y0:y1, x0:x1], gamma=True)
            read = self._track_gamma_det.detect('overhead', spot, timestamp_ns, crop_offset=(x0, y0), full_shape=(h, w))
            same = [d.corners_px for d in read if int(d.tag_id) == tid]
            if len(same) == 1 and _colliding_id(same[0].mean(axis=0), found, tid) is None:
                found[tid] = same[0]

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

    def _lately_lost(self, detected: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        """The corners, when last seen, of the stickers kept lately and not detected now."""
        return {
            tid: self._last_px[tid] for tid, (_, last_t) in self._confirmed.items()
            if tid not in detected and tid in self._last_px and self._turn - last_t <= ROI_MEMORY_TURNS
        }

    def _read_curved(
        self, frame: dict, rgbd: dict, capture_ns: int, detected: dict[int, np.ndarray],
        root_from_camera: np.ndarray, arm_segs: list[tuple[np.ndarray, np.ndarray]],
    ) -> dict:
        """The curved model's readings that are ready, for the reply. A fault in it costs its readings, not the turn's."""
        intrinsic = _intrinsic_from_rgbd(frame, rgbd)
        if self._curved is None or intrinsic is None:
            return {}

        def lift(corners_px: np.ndarray, plane_m: float) -> tuple[np.ndarray | None, str]:
            return _lift_marker(corners_px, rgbd, root_from_camera, arm_segs, self.edge_bounds, plane_m)

        view = curved_overhead.View(frame['image'], rgbd['depth_m'], intrinsic, capture_ns, lift)
        try:
            return curved_overhead.wire(self._curved.turn(
                view, {tid: _bbox(px) for tid, px in detected.items()},
                {tid: _lost_region(px) for tid, px in self._lately_lost(detected).items()}, _lost_region,
            ))
        except (ValueError, ArithmeticError, LookupError, cv2.error) as error:
            print(f'curved stickers skipped: {error}', file=sys.stderr, flush=True)
            return {}

    def _emit_shadow(
        self,
        frame: dict,
        rgbd: dict,
        capture_ns: int,
        detected: dict[int, np.ndarray],
        kept_pixels: dict[int, np.ndarray],
        rejected_by_id: dict[int, str],
    ) -> None:
        if self._shadow is None:
            return
        try:
            intr = _intrinsic_from_rgbd(frame, rgbd)
            if intr is None:
                return
            self._shadow.observe_frame(
                image=frame['image'],
                depth_m=rgbd.get('depth_m'),
                intrinsic=intr,
                capture_ns=capture_ns,
                detected_px=detected,
                kept_px=kept_pixels,
                missed_priors=self._lately_lost(detected),
                rejected_reasons=rejected_by_id,
                allowed_ids=set(self.allowed_ids),
                is_bgr=True,
            )
        except Exception as exc:  # advisory only; never interrupt live constellation tracking
            print(f'fiducial shadow frame skipped: {exc}', file=sys.stderr, flush=True)

    def observe(self, frame: dict, root_from_camera: np.ndarray) -> dict:
        """Detect constellation stickers and lift valid 3D world corners from aligned depth."""
        self._turn += 1
        capture_ns = int(frame['timestamp_ns'])
        rgbd, warnings = rgbd_frame(frame)
        if warnings:
            return lost('; '.join(warnings), capture_ns=capture_ns)
        detected = self._detect_with_fallback(frame['image'], capture_ns)
        if not detected:
            self._emit_shadow(frame, rgbd, capture_ns, {}, {}, {})
            self._track_roi = None
            return lost('no markers detected', capture_ns=capture_ns)
        self._look_again(frame['image'], capture_ns, detected)
        arm_segs = _arm_segments(self.arm_states, np.linalg.inv(root_from_camera), capture_ns)
        corners_world: dict[int, np.ndarray] = {}
        kept_pixels: dict[int, np.ndarray] = {}
        rejected: Counter[str] = Counter()
        rejected_by_id: dict[int, str] = {}
        for tag_id, corners_px in sorted(detected.items()):
            pts_world, status = _lift_marker(corners_px, rgbd, root_from_camera, arm_segs, self.edge_bounds)
            if pts_world is None:
                rejected[status] += 1
                rejected_by_id[tag_id] = status
            else:
                corners_world[tag_id] = pts_world
                kept_pixels[tag_id] = corners_px
        corners_world, kept_pixels = self._filter_transients(corners_world, kept_pixels)
        self._last_px.update(kept_pixels)
        self._emit_shadow(frame, rgbd, capture_ns, detected, kept_pixels, rejected_by_id)
        curved = self._read_curved(frame, rgbd, capture_ns, detected, root_from_camera, arm_segs)
        if not corners_world:
            self._track_roi = None
            reason = 'all detected markers occluded by arm' if rejected['on_arm'] else 'no valid 3D marker corners'
            return lost(reason, capture_ns=capture_ns, rejected=rejected)
        self._update_track_roi(kept_pixels, frame['image'].shape[:2])
        return {
            'source': 'measured',
            'capture_ns': capture_ns,
            'corners_world': {str(k): np.round(v, 6).tolist() for k, v in corners_world.items()},
            'marker_count': len(corners_world),
            'sigma_m': DEFAULT_SIGMA_M,
            'pixels': {str(k): np.round(kept_pixels[k], 1).tolist() for k in corners_world},
            'on_arm_count': rejected['on_arm'],
            'rejected': rejected,
            'curved': curved,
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
    cv2.setNumThreads(int(os.environ.get('TATBOT_CV_THREADS', '2')))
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
