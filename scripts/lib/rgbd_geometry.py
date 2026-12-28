"""Shared optical rays and aligned-depth geometry for scans and page tracking.

RealSense alignment changes the pixel grid but retains native depth Z. A color
ray therefore needs the captured depth-to-color transform before it has metric
color-frame coordinates. This module neither estimates nor adopts calibration.
"""

import json
from functools import lru_cache

import numpy as np


def document(value):
    return json.loads(value) if isinstance(value, str) else value


# librealsense's `rs2_deproject_pixel_to_point` (rsutil.h, SDK 2.58.4) undistorts
# a normalized pixel under either Brown-Conrady model with the same ten
# fixed-point iterations; neither model is evaluated in closed form. The two
# differ only in where the tangential term is taken: at the current estimate
# (`BrownConrady`) or at the estimate with the radial scale removed
# (`BrownConradyInverse`). Ported so that deprojection needs no SDK wheel; the
# checked-in `scripts/tests/fixtures/deprojection-sdk-table.json` pins the SDK's own
# answers for both models.
DEPROJECTION_MODELS = ('None', 'BrownConrady', 'BrownConradyInverse')
DEPROJECTION_ITERATIONS = 10


def validate_intrinsics(intr):
    height, width = intr['height'], intr['width']
    coeff = intr['distortion_coefficients']
    values = [intr[key] for key in ('fx', 'fy', 'ppx', 'ppy')]
    if (intr.get('schema') != 'tatbot.camera-intrinsics/1'
            or type(height) is not int or type(width) is not int
            or not 1 <= height <= 1080 or not 1 <= width <= 1920 or len(coeff) != 5
            or not np.isfinite([*values, *coeff]).all() or min(values[:2]) <= 0):
        raise ValueError('invalid or oversized active intrinsics')
    model = intr['distortion_model']
    if model not in DEPROJECTION_MODELS or (model == 'None' and np.any(coeff)):
        raise ValueError('unsupported deprojection distortion model')
    return model


def deproject_pixels(intr, pixels):
    """Unit-depth rays for `pixels` (..., 2) under the SDK's deprojection convention."""
    model = validate_intrinsics(intr)
    pixels = np.asarray(pixels, float)
    xo = (pixels[..., 0]-intr['ppx'])/intr['fx']
    yo = (pixels[..., 1]-intr['ppy'])/intr['fy']
    x, y = xo, yo
    k1, k2, p1, p2, k3 = intr['distortion_coefficients']
    if np.any(intr['distortion_coefficients']):
        for _ in range(DEPROJECTION_ITERATIONS):
            r2 = x*x + y*y
            icdist = 1/(1 + ((k3*r2 + k2)*r2 + k1)*r2)
            xq, yq = (x/icdist, y/icdist) if model == 'BrownConradyInverse' else (x, y)
            delta_x = 2*p1*xq*yq + p2*(r2 + 2*xq*xq)
            delta_y = 2*p2*xq*yq + p1*(r2 + 2*yq*yq)
            x, y = (xo-delta_x)*icdist, (yo-delta_y)*icdist
    rays = np.stack((x, y, np.ones_like(x)), axis=-1)
    if not np.isfinite(rays).all():
        raise ValueError('nonfinite deprojection rays')
    return rays


@lru_cache(maxsize=4)
def camera_rays(intrinsics_json):
    intr = document(intrinsics_json)
    validate_intrinsics(intr)
    y, x = np.mgrid[:intr['height'], :intr['width']]
    rays = deproject_pixels(intr, np.stack((x, y), axis=-1))
    rays.setflags(write=False)
    return rays


def alignment_transform(value, intrinsics):
    model = document(value)
    if (not isinstance(model, dict) or model.get('schema') != 'tatbot.realsense-native-alignment/1'
            or model.get('transform') != 'color_from_native_depth'
            or model.get('rotation_layout') != 'column_major'
            or model.get('translation_units') != 'metres'
            or model.get('aligned_depth_value_axis') != 'native_depth_z'
            or model.get('color') != intrinsics):
        raise ValueError('aligned depth has no matching native alignment model')
    rotation = np.asarray(model['rotation'], float).reshape(3, 3, order='F')
    translation = np.asarray(model['translation'], float)
    if (translation.shape != (3,) or not np.isfinite(rotation).all() or not np.isfinite(translation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-5)):
        raise ValueError('native alignment is not a finite rigid transform')
    return rotation, translation


def paired_alignment(color_attributes, depth_attributes, intrinsics):
    color = document(color_attributes.get('alignment_calibration'))
    depth = document(depth_attributes.get('alignment_calibration'))
    if color != depth:
        raise ValueError('paired native alignment models differ')
    alignment_transform(depth, intrinsics)
    return depth


def color_depth_m(depth_m, rays, model, intrinsics):
    """Color-frame Z for each aligned pixel, preserving absent measurements.

    Let Pc = s*r and Pc = R*Pd+t. The retained Z16 measures Pd.z, so
    s = (Pd.z + R[:,2] dot t) / (R[:,2] dot r). Multiplying by Pd.z
    directly is correct only when the two optical Z axes coincide.
    """
    rotation, translation = alignment_transform(model, intrinsics)
    depth = np.asarray(depth_m, float)
    rays = np.asarray(rays)
    if rays.shape != (*depth.shape, 3) or not np.isfinite(rays).all():
        raise ValueError('aligned depth and color ray shapes differ')
    axis = rotation[:, 2]
    denominator = rays @ axis
    if np.any(denominator <= 1e-6):
        raise ValueError('native depth axis does not intersect the color rays')
    result = (depth + axis @ translation)/denominator
    return np.where(np.isfinite(depth) & (depth > 0) & np.isfinite(result) & (result > 0), result, 0.)


def require_calibrated_model(intrinsics, camera, device_serial=None):
    """Check the camera model identity; thermal focal drift is diagnostic."""
    saved, distortion = camera['intrinsics'], camera['distortion']
    coeff = distortion['coefficients'] or [0.]*5
    live_coeff = intrinsics['distortion_coefficients']
    if not np.isfinite([intrinsics[k] for k in ('fx', 'fy', 'ppx', 'ppy')]).all():
        raise ValueError('active RGB-D optics differ from bound calibration: invalid intrinsics')
    if any(intrinsics[k] != saved[k] for k in ('width', 'height')):
        raise ValueError('active RGB-D optics differ from bound calibration: image dimensions')
    if len(coeff) != 5 or len(live_coeff) != 5 or not np.allclose(live_coeff, coeff, rtol=0, atol=1e-6):
        raise ValueError('active RGB-D optics differ from bound calibration: distortion coefficients')
    models = {'none': 'None', 'brown_conrady': 'BrownConrady'}
    if distortion['model'] not in models or (np.any(coeff) and intrinsics['distortion_model'] != models[distortion['model']]):
        raise ValueError('active RGB-D distortion model differs')
    bound = camera.get('metadata', {}).get('device_serial')
    if bound and device_serial != bound:
        raise ValueError('active RGB-D device differs from bound calibration')


def verify_pair(color, depth):
    """Mirror the owner's sequence/epoch and source-time exposure contract.

    Device stream counters can have different origins; equal counter values
    neither establish a pair nor replace the source timestamp comparison.
    """
    ca, da = color.get('attributes', {}), depth.get('attributes', {})
    if any(not da.get(key) or da[key] != ca.get(key) for key in ('capture_epoch', 'device_serial')):
        raise ValueError('rgbd_capture_pair_unverified')
    sequence = color.get('sequence')
    if type(sequence) is not int or sequence < 0 or type(depth.get('sequence')) is not int or depth['sequence'] != sequence:
        raise ValueError('rgbd_capture_pair_unverified')
    ct, dt = color['timestamps'], depth['timestamps']
    if not ct.get('source_domain') or ct['source_domain'] != dt.get('source_domain'):
        raise ValueError('rgbd_source_clock_mismatch')
    stamps = [ct.get('source_ns'), dt.get('source_ns')]
    if any(type(stamp) is not int or stamp < 0 for stamp in stamps):
        raise ValueError('rgbd_source_timestamps_unavailable')
    fps = []
    for metadata in (color, depth):
        n, d = metadata['profile'].get('fps_num'), metadata['profile'].get('fps_den')
        if type(n) is not int or type(d) is not int or n <= 0 or d <= 0:
            raise ValueError('rgbd_frame_rate_unavailable')
        fps.append(n/d)
    if abs(stamps[0]-stamps[1]) >= int(1_000_000_000/(2*max(fps))):
        raise ValueError('rgbd_adjacent_exposures')


def rgbd_frame(frame):
    """An aligned RGB-D frame's depth in metres on the colour pixels and its rays, checked as one exposure:
    ({"depth_m", "rays", "depth_range"}, warnings)."""
    depth = frame.get("depth_m")
    if depth is None:
        raise ValueError("depth_unavailable")
    cm, dm = frame["color_metadata"], frame["depth_metadata"]
    if cm["timestamps"]["normalized_unix_ns"] != frame["timestamp_ns"]:
        raise ValueError("rgbd_capture_timestamp_mismatch")
    ca, da = cm.get("attributes", {}), dm.get("attributes", {})
    if da.get("aligned_to") != cm["sensor_name"]:
        raise ValueError("depth_alignment_unverified")
    verify_pair(cm, dm)
    intr = document(da["intrinsics"])
    if any(intr[key] != dm["profile"][key] for key in ("width", "height")):
        raise ValueError("depth_intrinsics_profile_mismatch")
    rays = camera_rays(json.dumps(intr, sort_keys=True))
    if depth.shape != rays.shape[:2] or depth.shape != frame["image"].shape[:2]:
        raise ValueError("aligned_depth_shape_mismatch")
    color_intr = document(ca["intrinsics"])
    warnings = ["aligned_color_depth_intrinsics_disagree"] if color_intr != intr else []
    alignment = paired_alignment(ca, da, intr)
    depth = color_depth_m(depth, rays, alignment, intr)
    return {"depth_m": depth, "rays": rays, "depth_range": (.03, 2.)}, warnings


RS_DISTORTION_MODELS = {'distortion.none': 'None', 'distortion.brown_conrady': 'BrownConrady',
                        'distortion.inverse_brown_conrady': 'BrownConradyInverse'}


def camera_intrinsics(intrinsics: dict, width: int, height: int) -> dict:
    """A pyrealsense2 stream's intrinsics ({fx, fy, ppx, ppy, coeffs, model}) as tatbot.camera-intrinsics/1."""
    return {'schema': 'tatbot.camera-intrinsics/1', 'width': width, 'height': height,
            **{key: float(intrinsics[key]) for key in ('fx', 'fy', 'ppx', 'ppy')},
            'distortion_coefficients': [float(c) for c in intrinsics['coeffs']],
            'distortion_model': RS_DISTORTION_MODELS.get(str(intrinsics['model']))}


# Wrist page-plane fitting and clearance checks (ROS session, capture replay, sim evaluation).
# A fit needs this many points on the page rectangle, and this many agreeing with one plane.
_PAGE_POINTS = 200
_PLANE_INLIERS = 100


def depth_points(depth_m: np.ndarray, k: np.ndarray, *, stride: int = 4, near_m: float = 0.07,
                 far_m: float = 0.5, intrinsics: dict | None = None) -> np.ndarray:
    """Sampled in-range pixels as native depth optical points (N, 3)."""
    d = depth_m[::stride, ::stride]
    v, u = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    ok = (d > near_m) & (d < far_m)
    z = d[ok]
    if intrinsics is not None:
        intr = camera_intrinsics(intrinsics, depth_m.shape[1], depth_m.shape[0])
        return deproject_pixels(intr, np.c_[u[ok], v[ok]]) * z[:, None]
    return np.c_[(u[ok] - k[0, 2]) * z / k[0, 0], (v[ok] - k[1, 2]) * z / k[1, 1], z]


def _page_points(points_base, base_from_page):
    """Depth points in the page frame, and the base-from-page transform that put them there."""
    page = np.asarray(base_from_page, dtype=float)
    local = (np.linalg.inv(page) @ np.c_[points_base, np.ones(len(points_base))].T)[:3].T
    return page, local


def _page_band(local, half_m, band_m):
    """Points inside the page rectangle, and the subset whose height is inside the prior band."""
    on_page = (np.isfinite(local).all(axis=1)
               & (np.abs(local[:, 0]) < half_m[0]) & (np.abs(local[:, 1]) < half_m[1]))
    return on_page, on_page & (np.abs(local[:, 2]) < band_m)


def _record_band(observation, local, on_page, in_band, band_m):
    observation.update(
        points=int(len(local)), page_xy_points=int(on_page.sum()), prior_band_points=int(in_band.sum()),
        prior_band_m=band_m, minimum_points=_PAGE_POINTS, minimum_inliers=_PLANE_INLIERS, best_inliers=0,
        page_xy_height_quantiles_m=(np.percentile(local[on_page, 2], [5, 50, 95]).tolist()
                                    if on_page.any() else None))


def _ransac_inliers(pts, *, iterations, inlier_m, seed):
    """The largest set of points within `inlier_m` of a plane near the page normal, or None."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iterations):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal /= np.linalg.norm(normal)
        if abs(normal[2]) < 0.9:   # within ~25 deg of the prior normal
            continue
        inliers = np.abs((pts - a) @ normal) < inlier_m
        if best is None or inliers.sum() > best.sum():
            best = inliers
    return best


def _least_squares_plane(pts, inliers, page):
    """Centre-normal offset, base-frame normal, RMS and the inliers' xy extent."""
    support = pts[inliers]
    centre = support.mean(axis=0)
    normal = np.linalg.svd(support - centre)[2][-1]
    normal = normal if normal[2] > 0 else -normal
    offset = float(centre @ normal / normal[2])   # z at the page centre (x = y = 0), page frame
    residual = (support - centre) @ normal
    return {"offset_m": offset, "normal": (page[:3, :3] @ normal).tolist(),
            "rms_m": float(np.sqrt(np.mean(residual ** 2))), "inliers": int(inliers.sum()),
            "support_xy_m": np.percentile(support[:, :2], [5, 95], axis=0).tolist()}


def page_height_from_depth(points_base: np.ndarray, base_from_page: np.ndarray, *, half_m=(0.050, 0.075),
                           band_m: float = 0.030, inlier_m: float = 0.001, iterations: int = 200,
                           seed: int = 0, diagnostics: dict | None = None) -> dict | None:
    """Fit the in-band page plane by RANSAC and least squares; optionally record rejection evidence.
    Return centre-normal offset, base-frame normal, RMS and inliers, or None. The band is wide because the
    page it is centred on is a camera's guess: on 2026-10-02 the wrist depth plane sat +18.6 mm over the
    overhead page (0.5 mm RMS, two views within 0.5 mm) and a 15 mm band threw it away.
    """
    page, local = _page_points(points_base, base_from_page)
    on_page, in_band = _page_band(local, half_m, band_m)
    observation = {} if diagnostics is None else diagnostics
    _record_band(observation, local, on_page, in_band, band_m)
    pts = local[in_band]
    if len(pts) < _PAGE_POINTS:
        observation["reason"] = ("insufficient_page_xy_depth" if on_page.sum() < _PAGE_POINTS
                                 else "depth_outside_prior_band")
        return None
    inliers = _ransac_inliers(pts, iterations=iterations, inlier_m=inlier_m, seed=seed)
    if inliers is None or inliers.sum() < _PLANE_INLIERS:
        observation.update(reason="no_supported_plane",
                           best_inliers=0 if inliers is None else int(inliers.sum()))
        return None
    observation.update(reason="accepted", best_inliers=int(inliers.sum()))
    return _least_squares_plane(pts, inliers, page)


def _capture_is_fresh(age_s) -> bool:
    return bool(np.isfinite(age_s) and 0 <= age_s <= 0.5)


def _clearance_refusal(systematic_sigma_m, reason):
    """A clearance that was not measured: the mount floor stays, and nothing is adopted for drawing."""
    return {'used_for_drawing': False, 'adoption_supported': False, 'reason': reason,
            'systematic_sigma_m': float(systematic_sigma_m), 'uncertainty_scope':
            'nominal camera-to-tool floor; not calibrated tip accuracy; shared arm FK is not independent'}


def _unit(vector):
    vector = np.asarray(vector, float)
    return vector / np.linalg.norm(vector)


def _plane_through_page(page, normal, offset_m):
    """Homogeneous base-frame plane through the page origin lifted `offset_m` along the page's +z."""
    point = page[:3, 3] + page[:3, 2] * offset_m
    return np.r_[normal, -normal @ point]


def _height_on_plane(offset_m, normal_page, point_xy):
    """Page-frame z of the fitted plane at `point_xy`. `offset_m` is that z at the page centre."""
    return offset_m - normal_page[:2] @ point_xy / normal_page[2]


def _tip_on_support(point_xy, support_xy_m):
    support = np.asarray(support_xy_m)
    return bool(np.all(point_xy >= support[0]) and np.all(point_xy <= support[1]))


def wrist_clearance(fit, base_from_page, base_from_depth, base_from_tcp, *, frame_age_s, joint_age_s,
                    systematic_sigma_m=0.008):
    """One-capture tip-to-plane comparison. Common rigid upstream FK error cancels in relative distance.

    This does not cancel camera/TCP mount error, tool flex or cartridge phase. The
    unmeasured mount floor is kept separate from plane residual; no inverse-variance posterior is claimed.
    The fit comes from a prior-bounded ROI, so even relative clearance still depends on ROI identity.
    """
    if not _capture_is_fresh(frame_age_s):
        return _clearance_refusal(systematic_sigma_m, 'stale_depth')
    if not _capture_is_fresh(joint_age_s):
        return _clearance_refusal(systematic_sigma_m, 'stale_joints')
    if fit is None:
        return _clearance_refusal(systematic_sigma_m, 'rejected_page_plane')
    page, depth, tcp = (np.asarray(frame, float) for frame in (base_from_page, base_from_depth, base_from_tcp))
    normal = _unit(fit['normal'])
    camera_from_tcp = np.linalg.inv(depth) @ tcp
    point_page = (np.linalg.inv(page) @ tcp)[:3, 3]
    normal_page = page[:3, :3].T @ normal
    supported = _tip_on_support(point_page[:2], fit['support_xy_m'])
    plane_depth = depth.T @ _plane_through_page(page, normal, fit['offset_m'])
    report = _clearance_refusal(systematic_sigma_m, 'camera_to_tool_unqualified')
    report.update(relative_clearance_m=float(plane_depth @ camera_from_tcp[:, 3]),
                  fk_clearance_m=float(point_page[2]),
                  local_paper_height_m=float(_height_on_plane(fit['offset_m'], normal_page, point_page[:2])),
                  tip_xy_m=point_page[:2].tolist(), local_supported=supported,
                  plane_depth=plane_depth.tolist(), camera_from_tcp=camera_from_tcp.tolist(),
                  plane_rms_m=fit['rms_m'], normal_page=normal_page.tolist())
    if not supported:
        report['reason'] = 'tip_outside_plane_support'
    return report


def wrist_frame_age(timestamps, evaluated_monotonic_s):
    """Expose host receipt and sensor exposure age; an unmapped hardware clock is unavailable evidence."""
    if not timestamps:
        return None, 'missing_depth_timestamps'
    ages = []
    for stamp in timestamps:
        if not all(key in stamp for key in ('depth_domain', 'received_at_ns', 'depth_ms', 'received_monotonic_s')):
            return None, 'missing_depth_timestamps'
        if stamp.get('depth_domain') not in ('timestamp_domain.global_time', 'timestamp_domain.system_time'):
            return None, 'unmapped_depth_clock'
        lag = stamp['received_at_ns']*1e-9 - stamp['depth_ms']*.001
        elapsed = evaluated_monotonic_s-stamp['received_monotonic_s']
        if not np.isfinite([lag, elapsed]).all() or lag < -.05 or elapsed < 0:
            return None, 'invalid_depth_timestamp'
        ages.append(max(lag, 0.)+elapsed)
    return max(ages), None
