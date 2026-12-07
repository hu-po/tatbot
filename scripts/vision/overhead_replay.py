"""Offline overhead RGB-D replay and scoring for `head_observer.py` (and future overhead observers).

Replays a directory of D555 RGB-D frames (`intrinsics.npz` + `f*.npz`) through the observer,
writes validated `tatbot.track-reading/1` rows to `<out>/readings.jsonl`, and writes a
stationary jitter / detection-rate summary to `<out>/scoreboard.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'scripts/vision'), str(REPO / 'scripts/lib')]

import head_observer  # noqa: E402
import track_reading  # noqa: E402
import tracker_catalogue  # noqa: E402
from schemas import TRACK_READING  # noqa: E402


def _make_rays(intrinsics: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    us, vs = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    return np.stack(((us - cx) / fx, (vs - cy) / fy), axis=-1)


def _summarize(poses: list[np.ndarray], total_frames: int) -> dict:
    summary: dict = {'frames': total_frames, 'measured': len(poses),
                     'detection_rate': round(len(poses) / total_frames, 4) if total_frames else 0.0}
    if len(poses) < 2:
        return summary
    trans = np.array([p[:3, 3] * 1000.0 for p in poses])
    r0 = poses[0][:3, :3]
    angs = [float(np.degrees(np.linalg.norm(Rotation.from_matrix(p[:3, :3] @ r0.T).as_rotvec()))) for p in poses]
    summary['translation_std_mm'] = [round(float(v), 3) for v in trans.std(axis=0)]
    summary['translation_ptp_mm'] = [round(float(v), 3) for v in np.ptp(trans, axis=0)]
    summary['rotation_std_deg'] = round(float(np.std(angs)), 3)
    summary['rotation_ptp_deg'] = round(float(max(angs)), 3)
    return summary


def replay_burst(
    burst_dir: Path,
    out_dir: Path,
    *,
    model_dir: Path,
    roi_frac: tuple[float, float, float, float] | None = None,
    surface: str = 'silicon_skin',
    site: str = 'scalp',
    contact: str = 'hover',
    fps: float = 5.0,
) -> dict:
    intr = np.load(burst_dir / 'intrinsics.npz')['K']
    frame_paths = sorted(burst_dir.glob('f*.npz'))
    if not frame_paths:
        raise ValueError(f'no f*.npz frames found in {burst_dir}')
    binding = {
        'calibration': {'bundle_id': 'offline-replay'},
        'robot_world': {'frame': 'world', 'world_from_base': np.eye(4).tolist()},
        'model_dir': str(model_dir),
        'roi_frac': list(roi_frac) if roi_frac else None,
        'observer_epoch': 'offline-replay',
        'evidence_kind': 'replay-rgbd',
    }
    worker = head_observer.LiveHead(binding)
    catalogue = tracker_catalogue.load()
    context = {'surface': surface, 'site': site, 'contact': contact, 'stencil': 'none', 'tool': None}

    out_dir.mkdir(parents=True, exist_ok=True)
    readings_path = out_dir / 'readings.jsonl'
    poses: list[np.ndarray] = []
    orig_rgbd = head_observer.rgbd_frame
    try:
        with readings_path.open('w', encoding='utf-8') as stream:
            for idx, fpath in enumerate(frame_paths):
                data = np.load(fpath)
                bgr, depth_m = data['image'], data['depth_m']
                rays = _make_rays(intr, bgr.shape[:2])
                head_observer.rgbd_frame = lambda _f, d=depth_m, r=rays: ({'depth_m': d, 'rays': r, 'depth_range': (0.03, 2.0)}, [])
                t_s = idx / fps
                res = worker.head({'image': bgr, 'depth_m': depth_m, 'timestamp_ns': int(t_s * 1e9)}, np.eye(4))
                if res['source'] != 'measured':
                    continue
                poses.append(np.asarray(res['world_from_head'], float))
                row = {
                    'schema': TRACK_READING,
                    't': t_s,
                    'tracker': 'head_pose',
                    'mode': 'shadow',
                    'measures': 'head_pose',
                    'reference': 'absolute',
                    'value': {'frame': 'world', 'matrix': res['world_from_head']},
                    'sigma_m': res['translation_sigma_m'],
                    'sigma_rad': res['rotation_sigma_rad'],
                    'count': res['landmark_count'],
                    'context': context,
                    'ran': 'post_run',
                }
                track_reading.write_reading(stream, row, catalogue)
    finally:
        head_observer.rgbd_frame = orig_rgbd

    scoreboard = _summarize(poses, len(frame_paths))
    (out_dir / 'scoreboard.json').write_text(json.dumps(scoreboard, indent=2) + '\n', encoding='utf-8')
    return scoreboard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Replay overhead RGB-D frames through head_observer.py')
    parser.add_argument('burst', type=Path, help='directory containing intrinsics.npz and f*.npz')
    parser.add_argument('--out', type=Path, required=True, help='output directory for readings.jsonl and scoreboard.json')
    parser.add_argument('--model-dir', type=Path, required=True, help='directory holding mediapipe-face-v1 model files')
    parser.add_argument('--roi', type=float, nargs=4, default=None, metavar=('X0', 'Y0', 'X1', 'Y1'),
                        help='fractional workspace crop [0..1]')
    parser.add_argument('--surface', default='silicon_skin')
    parser.add_argument('--site', default='scalp')
    parser.add_argument('--contact', default='hover')
    args = parser.parse_args(argv)
    board = replay_burst(
        args.burst, args.out, model_dir=args.model_dir,
        roi_frac=tuple(args.roi) if args.roi else None,
        surface=args.surface, site=args.site, contact=args.contact,
    )
    print(json.dumps(board, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
