"""Replayable wrist RGB-D evidence in the existing ROS camera owner; no motion or calibration adoption."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from rgbd_geometry import depth_points, page_height_from_depth, wrist_clearance, wrist_frame_age


def observe(rig):
    q = rig.joints()
    return {'q': q.tolist(), 'measured_monotonic_s': time.monotonic()}


def base_points(cam, depths, base_from_depth):
    """The frames' per-pixel median depth as points in the arm's base (no depth: no point), and that median."""
    stack = np.asarray(depths, float)
    stack[stack <= 0] = np.nan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nan_to_num(np.nanmedian(stack, axis=0), nan=0.)
    pts = depth_points(median, cam.k_depth, intrinsics=cam.depth_metadata['intrinsics'])
    return pts @ base_from_depth[:3, :3].T + base_from_depth[:3, 3], median


def retain(cam, images, depths, kin, q, page, out, *, frame, reference=None, overhead=None):
    """Keep all paired frames, optical calibration and the exact FK/reference used by the fit. `frame` is the colour
    camera's optical frame on its arm (tatbot_calib.inspect.camera_frame): the depth is laid onto its pixels."""
    evaluated = (reference or {}).get('captured_at_monotonic_s', time.monotonic())
    base_from_depth = kin.frame(q, frame)
    base_from_tcp = kin.fk(q)
    stack = np.asarray(depths, float)
    stack[stack <= 0] = np.nan
    base, median = base_points(cam, depths, base_from_depth)
    diagnostics = {}
    fit = page_height_from_depth(base, page, diagnostics=diagnostics)
    times = cam.capture_timestamps
    if times and all(isinstance(t.get('joints'), dict) and 'measured_monotonic_s' in t['joints']
                     and 'received_monotonic_s' in t for t in times):
        joint_age = max(abs(t['received_monotonic_s'] - t['joints']['measured_monotonic_s']) for t in times)
    else:
        joint_age = float('inf')
    age, time_reason = wrist_frame_age(times, evaluated)
    result = wrist_clearance(fit, page, base_from_depth, base_from_tcp, frame_age_s=float('inf') if age is None else age, joint_age_s=joint_age)
    if time_reason:
        result['reason'] = time_reason
    if time_reason or result['reason'] in ('stale_depth', 'stale_joints'):
        diagnostics['fit_reason'] = diagnostics['reason']
        diagnostics['reason'], fit = result['reason'], None
    diagnostics.update(depth_pixels=int(median.size), valid_depth_samples=int(np.isfinite(stack).sum()),
                       depth_samples=int(stack.size))
    if out is None:
        return fit, diagnostics, result
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {'depth_m': np.asarray(depths), 'depth_raw': np.asarray(cam.raw_depth), 'rgb_bgr': np.asarray(images),
              'q': q, 'base_from_depth': base_from_depth, 'base_from_tcp': base_from_tcp,
              'base_from_page': page, 'k_depth': cam.k_depth,
              'base_from_color': base_from_depth}
    samples = [t['joints']['q'] for t in times if t.get('joints')]
    if samples:
        arrays.update(q_frames=np.asarray(samples),
                      base_from_depth_frames=np.asarray([kin.frame(np.asarray(sample), frame) for sample in samples]),
                      base_from_tcp_frames=np.asarray([kin.fk(np.asarray(sample)) for sample in samples]))
    if overhead is not None:
        arrays['overhead_rgb_bgr'] = overhead['image']
        if overhead['depth_m'] is not None:
            arrays['overhead_depth_m'] = overhead['depth_sent_m']   # beside its metadata, which says along which axis
    np.savez_compressed(out.with_suffix('.npz'), **arrays)
    meta = {'schema': 'tatbot.wrist-page-depth/1', 'frame': frame, 'camera': cam.depth_metadata,
            'timestamps': times, 'height_fit': fit, 'observation': diagnostics, 'clearance': result, 'evaluated_monotonic_s': evaluated,
            'reference': reference, 'overhead': None if overhead is None else overhead['metadata'],
            'overhead_depth_metadata': None if overhead is None else overhead.get('depth_metadata'),
            'coordinates': 'colour optical frame, the depth laid onto its pixels; FK shares arm error with the TCP',
            'reference_lifetime': 'this capture only; no carried correction or calibration adoption'}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
    return fit, diagnostics, result


def stationary(rig, page, out_dir, args):
    """Capture where the arm stands (`rig`, tatbot_calib.program.Rig); it is not asked to move."""
    from rosidl_runtime_py.convert import message_to_ordereddict
    from tatbot_bridge import capture, config
    from tatbot_calib import inspect
    from tatbot_description import repo_root, robot_description
    from tatbot_interfaces.msg import Page
    from tatbot_motion import Kinematics

    kin = Kinematics(robot_description(None, arms=(args.arm,)), args.arm)
    camera = overhead_camera = None
    try:
        tracked_page = rig.page(timeout_s=3.)
        rig.spin(0.3)
        if rig.safety is None or not rig.safety.machine_off:
            raise RuntimeError('stationary depth capture requires fresh native machine-off evidence')
        before = time.time_ns()
        camera = inspect.open_wrist_camera(args.serial, depth=True)
        images, depths = camera.grab_both(args.frames, observe=lambda: observe(rig))
        q = rig.joints()
        reference = {'run': args.run, 'page': page,
                     'tool': config.tool_datasheet(repo_root(None), config.fitted_tool(repo_root(None), args.arm)).raw,
                     'safety': message_to_ordereddict(rig.safety),
                     'tracked_page': None if tracked_page is None else message_to_ordereddict(tracked_page)}
        reference['captured_at_monotonic_s'] = time.monotonic()
        tracked = reference['tracked_page']
        if tracked is not None:
            stamp = tracked['pose']['header']['stamp']
            reference['tracked_page_age_s'] = time.time()-stamp['sec']-stamp['nanosec']*1e-9
            if tracked['source'] != Page.SOURCE_MEASURED or reference['tracked_page_age_s'] > 5.:
                reference['tracked_page_fallback'] = 'lost/stale tracked pose; raw D555 capture is a separate comparison'
        overhead = None
        try:
            overhead_camera = capture.Camera(repo_root(None))
            overhead = overhead_camera.capture(before)
            if overhead['depth_m'] is None:
                reference['overhead_fallback'] = 'missing_overhead_depth'
        except (RuntimeError, ValueError, OSError) as error:
            reference['overhead_fallback'] = str(error)
        stem = out_dir/'depth'
        _, _, result = retain(camera, images, depths, kin, q, np.asarray(page['used']), stem,
                              frame=inspect.camera_frame(args.arm), reference=reference, overhead=overhead)
        print(json.dumps({'ok': True, 'capture': str(stem.with_suffix('.npz')), 'clearance': result}))
    finally:
        if camera is not None:
            camera.close()
        if overhead_camera is not None:
            overhead_camera.close()
