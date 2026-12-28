"""A forearm's sticker constellation: a sticker the set-up's wrist scan saw from one view is seated on the overhead's
corners, and a forearm that twists while drawing is followed without a peel stop.

One view fixes where a sticker stands across the image, never how it tilts. A forearm's far-end sticker read once
came out tilted, its corners 5 to 14 mm off the overhead's, and a depth hold whose camera later saw it from the side
stopped the draw on two still stickers flagged as peeled."""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.spatial.transform import Rotation
from tatbot_session.constellation import (
    CameraIntrinsics,
    ConstellationTracker,
    OverheadObservation,
    WristObservation,
    calibrate_overhead_bias,
    one_view_markers,
    project_points,
    triangulate_reference_aligned,
)

INTRINSICS = CameraIntrinsics(np.array([[652.4, 0.0, 632.6], [0.0, 651.5, 356.7], [0.0, 0.0, 1.0]]),
                              np.array([-0.054, 0.059, 0.0, 0.001, -0.019]))
OVERHEAD_OFFSET = np.array([0.0022, 0.0126, -0.0004])   # where the overhead reads the rig, against the wrist
FAR = 198   # alone at the far end: one scan view sees it


def _square(centre, edge: float, tilt_deg: float = 0.0) -> np.ndarray:
    h = edge / 2
    local = np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]])
    turn = Rotation.from_euler("x", tilt_deg, degrees=True).as_matrix()
    return np.asarray(centre, float) + local @ turn.T


TRUTH = {   # a forearm's two sticker patches, 150 mm apart, as an e17a-like layout
    197: _square((0.412, 0.166, 0.010), 0.015), 199: _square((0.388, 0.165, 0.023), 0.015),
    270: _square((0.418, 0.147, 0.002), 0.009), 274: _square((0.402, 0.144, 0.019), 0.009),
    FAR: _square((0.369, -0.005, 0.000), 0.015),
    271: _square((0.396, 0.017, -0.009), 0.009), 273: _square((0.387, 0.004, -0.002), 0.009),
}
SIZES = {m: float(np.linalg.norm(c[1] - c[0])) for m, c in TRUTH.items()}


def _camera(eye, look) -> np.ndarray:
    eye, look = np.asarray(eye, float), np.asarray(look, float)
    z = (look - eye) / np.linalg.norm(look - eye)
    x = np.cross([1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, np.cross(z, x), z, eye
    return pose


def _view(pose, ids, stop: int, rng) -> WristObservation:
    return WristObservation("wrist_1", pose, INTRINSICS,
                            {m: project_points(TRUTH[m], pose, INTRINSICS) + rng.normal(0, 0.3, (4, 2)) for m in ids},
                            pose_group=stop)


def _scan(rng):
    """Three scan stops over the page, the far sticker in the second alone. Its depth seed, read once, stands 8 mm
    deep along that view's ray and tilted 45 deg: what one view cannot tell from where it truly is."""
    far_view = _camera((0.43, 0.11, 0.26), (0.40, 0.06, 0.0))
    stops = [
        (_camera((0.40, 0.08, 0.20), (0.40, 0.08, 0.0)), (197, 199, 270, 274, 271, 273)),
        (far_view, (FAR, 271, 273)),
        (_camera((0.43, 0.12, 0.17), (0.40, 0.14, 0.0)), (197, 199, 270, 274)),
    ]
    views, seeds = [], []
    for stop, (pose, ids) in enumerate(stops):
        views.append(_view(pose, ids, stop, rng))
        seeds.append({m: TRUTH[m] + rng.normal(0, 0.0003, (4, 3)) for m in ids})
    centre = TRUTH[FAR].mean(axis=0)
    ray = (centre - far_view[:3, 3]) / np.linalg.norm(centre - far_view[:3, 3])
    seeds[1][FAR] = _square(centre + 0.008 * ray, SIZES[FAR], tilt_deg=45.0)
    overhead = {m: TRUTH[m] + OVERHEAD_OFFSET + rng.normal(0, 0.0004, (4, 3)) for m in (197, 199, 270, 274, FAR)}
    return views, seeds, overhead


def _hold_flags(ref, rng) -> dict[int, float]:
    """A depth hold's camera, low and turned, sees the far sticker from the side; nothing has moved."""
    hold = _camera((0.455, -0.059, 0.08), (0.39, 0.075, 0.0))
    wrist = _view(hold, (FAR, 199, 271, 273), 9, rng)
    overhead = OverheadObservation({m: TRUTH[m] + OVERHEAD_OFFSET + rng.normal(0, 0.0003, (4, 3)) for m in (197, 199)})
    return ConstellationTracker(ref, "forearm_medium").update(wrist=[wrist], overhead=overhead).peel_flags


def _corner_error_mm(ref, m) -> float:
    return float(np.max(np.linalg.norm(ref.corners_base[m] - TRUTH[m], axis=1))) * 1e3


def test_one_view_markers_counts_each_camera_at_each_stop_once():
    rng = np.random.default_rng(0)
    views, _, _ = _scan(rng)
    assert one_view_markers(views) == [FAR]
    second_camera = WristObservation("wrist_2", views[1].base_from_cam, INTRINSICS, dict(views[1].corners_px),
                                     pose_group=1)
    assert one_view_markers([*views, second_camera]) == []


def test_a_sticker_seen_from_one_view_is_seated_on_the_overhead_and_no_later_view_reads_a_peel():
    rng = np.random.default_rng(1)
    views, seeds, overhead = _scan(rng)
    seated, _ = triangulate_reference_aligned(seeds, views, overhead_corners=overhead, marker_sizes_m=SIZES)
    unseated, _ = triangulate_reference_aligned(seeds, views, overhead_corners=None, marker_sizes_m=SIZES)
    assert _corner_error_mm(seated, FAR) < 1.5 < 4.0 < _corner_error_mm(unseated, FAR)
    for m in TRUTH.keys() - {FAR}:   # the stickers seen from two or more views stand as they did
        np.testing.assert_allclose(seated.corners_base[m], unseated.corners_base[m], atol=1e-12)
    bias = np.linalg.norm(seated.overhead_bias[FAR] - OVERHEAD_OFFSET, axis=1)
    assert float(np.max(bias)) < 0.0015   # the overhead's reading of it agrees with its reference now
    assert not _hold_flags(seated, rng)


def test_without_the_overhead_a_one_view_tilt_stands_and_a_later_side_view_reads_peels():
    """The failure this guards: the same scan with no overhead reading to seat the far sticker on."""
    rng = np.random.default_rng(1)
    views, seeds, overhead = _scan(rng)
    unseated, _ = triangulate_reference_aligned(seeds, views, overhead_corners=None, marker_sizes_m=SIZES)
    assert _corner_error_mm(unseated, FAR) > 4.0
    with_bias = dataclasses.replace(unseated, overhead_bias=calibrate_overhead_bias(unseated.corners_base, overhead))
    assert _hold_flags(with_bias, rng)


def _twisted(points: np.ndarray, deg: float) -> np.ndarray:
    """`points` on a forearm turned about its bone, 35 mm under the skin, by an angle growing from none at the far
    patch to `deg` at the near one: a forearm twisting (pronation) between its two sticker patches."""
    near = np.mean([TRUTH[m].mean(axis=0) for m in (197, 199, 270, 274)], axis=0)
    far = TRUTH[FAR].mean(axis=0)
    axis = (near - far) / np.linalg.norm(near - far)
    up = np.array([0.0, 0.0, 1.0]) - axis[2] * axis
    bone = 0.5 * (near + far) - 0.035 * up / np.linalg.norm(up)
    out = []
    for p in np.atleast_2d(points):
        share = float((p - far) @ axis) / float(np.linalg.norm(near - far))
        turn = Rotation.from_rotvec(np.radians(deg) * share * axis).as_matrix()
        out.append((p - bone) @ turn.T + bone)
    return np.array(out)


def test_a_forearm_twisting_8_deg_between_its_patches_is_followed_without_a_peel():
    rng = np.random.default_rng(2)
    views, seeds, overhead = _scan(rng)
    ref, _ = triangulate_reference_aligned(seeds, views, overhead_corners=overhead, marker_sizes_m=SIZES)
    moved = {m: _twisted(c, 8.0) for m, c in TRUTH.items()}
    above = _camera((0.40, 0.08, 0.20), (0.40, 0.08, 0.0))
    wrist = WristObservation("wrist_1", above, INTRINSICS,
                             {m: project_points(moved[m], above, INTRINSICS) + rng.normal(0, 0.3, (4, 2))
                              for m in (197, 199, 270, 274, 271, 273)})
    seen = OverheadObservation({m: moved[m] + ref.overhead_bias[m] + rng.normal(0, 0.0003, (4, 3))
                                for m in (197, 198, 199, 270, 274)})
    warp = ConstellationTracker(ref, "forearm_medium").update(wrist=[wrist], overhead=seen)
    page = np.array([0.392, 0.075, 0.008])   # the page, midway between the patches
    assert not warp.peel_flags
    assert np.linalg.norm(warp.apply_point(page) - _twisted(page, 8.0)[0]) < 0.002   # the twist moves it 2.6 mm
