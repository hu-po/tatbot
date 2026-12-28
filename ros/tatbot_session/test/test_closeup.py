"""The close-up ink inspection's pure parts (tatbot_session.closeup): the gauge-anchored camera pose, and each
stroke's ink share on a page image, at the plan and at the shift that finds the most."""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tatbot_session import closeup, gauge
from tatbot_session import inspect as ins


def test_the_anchored_pose_takes_its_tilt_from_the_paper_and_its_place_from_the_tip():
    true = np.eye(4)
    true[:3, :3] = Rotation.from_euler("xyz", [2.4, 0.3, -0.5]).as_matrix()
    true[:3, 3] = [0.30, 0.05, 0.16]
    page_up = np.array([0.0, 0.0, 1.0])
    contact = np.array([-0.018, 0.007, 0.16])            # the gauge's tip in the camera frame
    tcp = (true @ [*contact, 1.0])[:3]                   # where the arm puts that tip
    cad = true.copy()
    cad[:3, :3] = Rotation.from_rotvec([0.02, -0.015, 0.0]).as_matrix() @ true[:3, :3]
    cad[:3, 3] += [0.004, -0.003, 0.008]                 # the CAD mount: ~1.4 deg and ~9 mm off
    n_cam = true[:3, :3].T @ page_up                     # the paper's normal as the frame measures it
    frame = gauge.Frame(np.zeros((1, 3)), np.zeros(3), n_cam, 0.0)
    pose = closeup.anchored(cad, tcp, frame, {"tip_cam_m": contact.tolist(), "offset_m": 0.0}, page_up)
    assert np.allclose(pose[:3, :3] @ n_cam, page_up, atol=1e-9)        # the paper's normal is the page's
    assert np.allclose((pose @ [*contact, 1.0])[:3], tcp, atol=1e-9)    # the tip lands on the arm's tip
    # what remains is a turn about the page's normal, which the paper cannot show: a page point 20 mm from the
    # tip lands within a few tenths of a millimetre of where the true camera sees it
    point = tcp + [0.02, 0.0, -0.012]
    assert np.linalg.norm(np.linalg.inv(pose) @ [*point, 1.0] - np.linalg.inv(true) @ [*point, 1.0]) < 5e-4


@pytest.fixture
def page():
    extent, ppm = (-0.02, -0.02, 0.02, 0.02), 10.0
    gx, _ = ins.page_grid(extent, ppm)
    image = np.full((*gx.shape, 3), (225, 228, 232), np.uint8)          # paper, a soft shadow over half of it
    image[:, : gx.shape[1] // 2] = (175, 178, 182)
    return extent, ppm, image


def test_a_stroke_with_ink_on_it_counts_and_one_without_does_not(page):
    extent, ppm, image = page
    program = {"ops": [{"op": "stroke", "id": "a", "resource_id": "r", "points_m": [[-0.01, 0.005], [0.01, 0.005]]},
                       {"op": "stroke", "id": "b", "resource_id": "q", "points_m": [[-0.01, -0.008], [0.01, -0.008]]}]}
    ink = np.round(ins.to_image_px([[-0.01, 0.005], [0.01, 0.005]], extent, ppm)).astype(np.int32)
    cv2.polylines(image, [ink], False, (210, 150, 60), 5)                # a 0.5 mm sky-blue line along stroke a
    valid = np.ones(image.shape[:2], bool)
    result = closeup.coverage(program, closeup.ink_score(image, valid, ppm), valid, extent, ppm, search_m=0.002)
    shares = {s["id"]: s["ink"] for s in result["strokes"]}
    assert shares["a"] > 0.9 and shares["b"] < 0.05
    assert result["resources"]["r"]["ink"] > 0.9 and result["best_shift_m"] == [0.0, 0.0]


def test_ink_drawn_off_its_plan_reads_at_its_shift(page):
    extent, ppm, image = page
    program = {"ops": [{"op": "stroke", "id": "a", "resource_id": "r", "points_m": [[-0.01, 0.0], [0.01, 0.0]]}]}
    drawn = np.round(ins.to_image_px([[-0.01, 0.004], [0.01, 0.004]], extent, ppm)).astype(np.int32)
    cv2.polylines(image, [drawn], False, (40, 40, 40), 5)                 # drawn 4 mm off the plan
    valid = np.ones(image.shape[:2], bool)
    result = closeup.coverage(program, closeup.ink_score(image, valid, ppm), valid, extent, ppm, search_m=0.006)
    assert result["strokes"][0]["ink"] < 0.05
    assert result["best_shift_m"][1] == pytest.approx(0.004, abs=0.0011)
    assert result["at_best_shift"]["strokes"][0]["ink"] > 0.9


def test_a_printed_marker_beside_the_drawing_names_no_shift(page):
    extent, ppm, image = page
    plan = {"a": [[-0.01, 0.005], [0.0, 0.005]], "b": [[-0.01, -0.005], [0.0, -0.005]]}
    program = {"ops": [{"op": "stroke", "id": k, "resource_id": "r", "points_m": v} for k, v in plan.items()]}
    for (x0, y), (x1, _), dy in ((*plan["a"], 0.0012), (*plan["b"], -0.0012)):   # each line 1.2 mm off its plan
        drawn = np.round(ins.to_image_px([[x0, y + dy], [x1, y + dy]], extent, ppm)).astype(np.int32)
        cv2.polylines(image, [drawn], False, (40, 40, 40), 3)
    lo, hi = np.round(ins.to_image_px([[0.006, 0.004], [0.012, 0.006]], extent, ppm)).astype(int)
    cv2.rectangle(image, tuple(map(int, lo)), tuple(map(int, hi)), (120, 60, 110), -1)   # a marker's bar, 6 mm aside
    valid = np.ones(image.shape[:2], bool)
    result = closeup.coverage(program, closeup.ink_score(image, valid, ppm), valid, extent, ppm, search_m=0.012)
    assert result["resources"]["r"]["ink"] > 0.9 and result["best_shift_m"] == [0.0, 0.0]
    assert result["at_best_shift"]["resources"] == result["resources"]


def test_a_hold_rectifies_on_the_paper_its_own_depth_measures():
    page = np.eye(4)
    page[:3, 3] = [0.29, 0.0, 0.003]                     # the draw's page, 2 mm under the paper now
    cam = np.eye(4)
    cam[:3, 3] = [0.30, 0.01, 0.17]
    frame = gauge.Frame(np.zeros((1, 3)), np.array([0.01, -0.01, -0.165]), np.array([0.0, 0.0, -1.0]), 0.0)
    here = closeup.on_paper(page, cam, frame)
    assert here[2, 3] == pytest.approx(0.005) and np.allclose(here[:2, 3], page[:2, 3])
    assert np.allclose(here[:3, :3], page[:3, :3])


def test_coverage_reports_honest_seen_and_ink_of_plan_with_holes(page):
    """When half of a drawing is unseen (e.g. depth dropout), ink_of_plan reflects the whole plan, not just seen."""
    extent, ppm, image = page
    program = {"ops": [
        {"op": "stroke", "id": "s1", "resource_id": "blue", "points_m": [[-0.015, 0.005], [0.015, 0.005]]},
        {"op": "stroke", "id": "s2", "resource_id": "blue", "points_m": [[-0.015, -0.005], [0.015, -0.005]]},
    ]}
    ink = np.round(ins.to_image_px([[-0.015, 0.005], [0.015, 0.005]], extent, ppm)).astype(np.int32)
    cv2.polylines(image, [ink], False, (210, 120, 40), 5)
    valid = np.ones(image.shape[:2], bool)
    # Hide the bottom half (s2 is unseen), leave s1 seen and inked; also leave right half of s1 bare.
    valid[image.shape[0] // 2:, :] = False
    image[:, image.shape[1] // 2:] = (225, 228, 232)
    result = closeup.coverage(program, closeup.ink_score(image, valid, ppm), valid, extent, ppm, search_m=0.001)
    r = result["resources"]["blue"]
    assert r["total_points"] > r["seen_points"] > 0
    assert r["seen"] == pytest.approx(0.5, abs=0.05)
    assert r["ink"] == pytest.approx(0.5, abs=0.1)
    assert r["ink_of_plan"] == pytest.approx(0.25, abs=0.08)
    s1 = next(s for s in result["strokes"] if s["id"] == "s1")
    assert len(s1["bare_fracs"]) == 1
    assert s1["bare_fracs"][0][0] == pytest.approx(0.5, abs=0.1)


def test_curved_on_paper_keeps_depth_dropouts_and_dome_while_masking_foreground_occluder():
    h, w = 80, 120
    k = np.array([[100.0, 0.0, w / 2], [0.0, 100.0, h / 2], [0.0, 0.0, 1.0]])
    meta = {
        "depth_units_m": 0.0001,
        "intrinsics": {"fx": 100.0, "fy": 100.0, "ppx": w / 2, "ppy": h / 2},
        "color_intrinsics": {"k": k.tolist()},
        "color_from_depth": {"rotation": np.eye(3).ravel(order="F").tolist(), "translation_m": [0.0, 0.0, 0.0]},
    }
    depth = np.zeros((h, w), np.uint16)
    # Curved skin: 0.20 m at center, curving away to 0.215 m on the right; left side is depth dropout (0).
    depth[:, w // 3:2 * w // 3] = 2000
    depth[:, 2 * w // 3:] = 2150
    # Foreground pen/cartridge in a small patch at 0.17 m (30 mm closer to camera than skin).
    depth[20:40, 50:70] = 1700
    frame = gauge.Frame(np.zeros((1, 3)), np.array([0.0, 0.0, 0.20]), np.array([0.0, 0.0, -1.0]), 0.0)

    flat = gauge.on_paper(depth, meta, frame, (h, w, 3), curved=False)
    curved = gauge.on_paper(depth, meta, frame, (h, w, 3), curved=True)
    # Flat mode drops both the depth-dropout region and the curved far region.
    assert not flat[10, 10] and not flat[10, w - 10]
    # Curved mode preserves both the depth-dropout region and the curved far region, while masking the foreground pen.
    assert curved[10, 10] and curved[10, w - 10]
    assert not curved[30, 60]


def test_pnp_pose_recovers_camera_from_apriltag_stickers():
    h, w = 480, 640
    k = np.array([[500.0, 0.0, w / 2], [0.0, 500.0, h / 2], [0.0, 0.0, 1.0]])
    dist = np.zeros(5)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    # Render two AprilTag 36h11 markers onto a synthetic fronto-parallel page image at z = 0.25 m.
    canvas = np.full((h, w, 3), 240, np.uint8)
    z_m, tag_m = 0.25, 0.030
    tag_px = int(round(tag_m * k[0, 0] / z_m))
    fiducials = []
    for tag_id, (cx_m, cy_m) in ((420, (-0.04, 0.0)), (421, (0.04, 0.0))):
        marker = draw_marker(dictionary, tag_id, tag_px)
        u0 = int(round(k[0, 2] + (cx_m - tag_m / 2) * k[0, 0] / z_m))
        v0 = int(round(k[1, 2] + (cy_m - tag_m / 2) * k[1, 1] / z_m))
        canvas[v0:v0 + tag_px, u0:u0 + tag_px] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        # Page frame has +y up, camera image has +y down -> page_from_cam has diag(1, -1, -1) with z_cam = 0.25
        corners_page = np.array([
            [cx_m - tag_m / 2, -(cy_m - tag_m / 2), 0.0],
            [cx_m + tag_m / 2, -(cy_m - tag_m / 2), 0.0],
            [cx_m + tag_m / 2, -(cy_m + tag_m / 2), 0.0],
            [cx_m - tag_m / 2, -(cy_m + tag_m / 2), 0.0],
        ])
        fiducials.append({"id": tag_id, "corners_m": corners_page.tolist()})

    res = closeup.pnp_pose(canvas, k, dist, fiducials, np.eye(4))
    assert res is not None
    base_from_cam, info = res
    assert info["stickers"] == [420, 421]
    assert info["rms_px"] < 2.0
    assert base_from_cam[2, 3] == pytest.approx(z_m, abs=0.005)
    # Fewer than 2 markers returns None
    assert closeup.pnp_pose(canvas, k, dist, fiducials[:1], np.eye(4)) is None


def test_detect_36h11_supports_opencv_46_and_47_apis(monkeypatch):
    """OpenCV 4.6 lacks ArucoDetector and requires DetectorParameters_create(); 4.7+ uses ArucoDetector."""
    import sys
    from types import SimpleNamespace

    calls = []
    old = SimpleNamespace(
        DICT_APRILTAG_36h11=20,
        getPredefinedDictionary=lambda d: ("dict", d),
        DetectorParameters=lambda: pytest.fail("OpenCV 4.6's bare DetectorParameters() wraps a null pointer"),
        DetectorParameters_create=lambda: calls.append("create") or "p46",
        detectMarkers=lambda img, dictionary, parameters: calls.append(("old", dictionary, parameters)) or ((), None, ()),
    )
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(aruco=old))
    assert closeup._detect_36h11(np.zeros((8, 8), np.uint8)) == ((), None, ())

    new = SimpleNamespace(
        DICT_APRILTAG_36h11=20,
        getPredefinedDictionary=lambda d: ("dict", d),
        DetectorParameters=lambda: calls.append("ctor") or "p47",
        ArucoDetector=lambda d, p: SimpleNamespace(
            detectMarkers=lambda img: calls.append(("new", d, p)) or ((), None, ()),
        ),
    )
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(aruco=new))
    assert closeup._detect_36h11(np.zeros((8, 8), np.uint8)) == ((), None, ())
    assert calls == ["create", ("old", ("dict", 20), "p46"), "ctor", ("new", ("dict", 20), "p47")]


_D405_COEFFS = np.array([-0.05428, 0.05888, -0.000286, 0.000989, -0.01933], dtype=float)


def _project_inverse_brown_conrady(pts_cam: np.ndarray, k: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Exact librealsense `inverse_brown_conrady` forward projection (matches `tatbot_site.scorecard.camera.Camera`)."""
    pts = np.asarray(pts_cam, float).reshape(-1, 3)
    x, y = pts[:, 0] / pts[:, 2], pts[:, 1] / pts[:, 2]
    k1, k2, p1, p2, k3 = coeffs[:5]
    r2 = x * x + y * y
    f = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xs, ys = x * f, y * f
    dx = xs + 2.0 * p1 * xs * ys + p2 * (r2 + 2.0 * xs * xs)
    dy = ys + 2.0 * p2 * xs * ys + p1 * (r2 + 2.0 * ys * ys)
    return np.stack([dx * k[0, 0] + k[0, 2], dy * k[1, 1] + k[1, 2]], axis=1)


def test_undistort_norm_matches_rgbd_geometry_and_inverts_d405_inverse_brown_conrady():
    """`_undistort_norm` must invert librealsense `inverse_brown_conrady` and match `rgbd_geometry.deproject_pixels`."""
    import rgbd_geometry

    w, h = 1280, 720
    k = np.array([[645.0, 0.0, 640.0], [0.0, 645.0, 360.0], [0.0, 0.0, 1.0]], dtype=float)
    xs, ys = np.meshgrid(np.linspace(-0.75, 0.75, 7), np.linspace(-0.45, 0.45, 5))
    rays_true = np.column_stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    px_dist = _project_inverse_brown_conrady(rays_true, k, _D405_COEFFS)

    got = closeup._undistort_norm(px_dist, k, _D405_COEFFS, "distortion.inverse_brown_conrady")
    np.testing.assert_allclose(got, rays_true[:, :2], atol=1e-11)

    intr = {
        "schema": "tatbot.camera-intrinsics/1",
        "width": w,
        "height": h,
        "fx": float(k[0, 0]),
        "fy": float(k[1, 1]),
        "ppx": float(k[0, 2]),
        "ppy": float(k[1, 2]),
        "distortion_coefficients": _D405_COEFFS.tolist(),
        "distortion_model": "BrownConradyInverse",
    }
    sdk_rays = rgbd_geometry.deproject_pixels(intr, px_dist)
    np.testing.assert_allclose(got, sdk_rays[:, :2], atol=1e-13)


def test_pnp_pose_recovers_pose_with_nonzero_d405_inverse_brown_conrady(monkeypatch):
    """Under real D405 `inverse_brown_conrady` distortion, `closeup.pnp_pose` recovers camera pose to < 0.1 mm and
    < 0.05 deg (inverted forward-polynomial undistortion fails here by ~5 mm and ~2 deg)."""
    k = np.array([[645.0, 0.0, 640.0], [0.0, 645.0, 360.0], [0.0, 0.0, 1.0]], dtype=float)
    base_from_page = np.eye(4, dtype=float)
    base_from_page[:3, 3] = [0.35, 0.04, 0.05]
    # Realistic tilted close-up view (~25 deg off normal, 0.19 m out, 4 stickers near image perimeter)
    page_from_cam = np.eye(4, dtype=float)
    page_from_cam[:3, :3] = Rotation.from_euler("xyz", [np.pi - 0.35, 0.25, 0.15]).as_matrix()
    page_from_cam[:3, 3] = [0.045, -0.055, 0.185]
    true_base_from_cam = base_from_page @ page_from_cam
    cam_from_page = np.linalg.inv(page_from_cam)

    s = 0.011
    centres = [(420, -0.055, -0.040), (421, 0.055, -0.035), (422, 0.050, 0.045), (423, -0.050, 0.040)]
    fiducials = []
    det_corners, det_ids = [], []
    for tid, cx, cy in centres:
        c_page = np.array([
            [cx - s, cy + s, 0.0],
            [cx + s, cy + s, 0.0],
            [cx + s, cy - s, 0.0],
            [cx - s, cy - s, 0.0],
        ], dtype=float)
        fiducials.append({"id": tid, "corners_m": c_page.tolist()})
        c_cam = c_page @ cam_from_page[:3, :3].T + cam_from_page[:3, 3]
        uv = _project_inverse_brown_conrady(c_cam, k, _D405_COEFFS)
        det_corners.append(uv.reshape(1, 4, 2).astype(np.float32))
        det_ids.append([tid])

    monkeypatch.setattr(closeup, "_detect_36h11", lambda gray: (det_corners, np.array(det_ids, np.int32), ()))
    res = closeup.pnp_pose(
        np.zeros((720, 1280, 3), np.uint8),
        k,
        _D405_COEFFS,
        fiducials,
        base_from_page,
        dist_model="distortion.inverse_brown_conrady",
    )
    assert res is not None
    got_pose, info = res
    assert info["stickers"] == [420, 421, 422, 423]
    assert info["rms_px"] < 0.05
    pos_err_mm = float(np.linalg.norm(got_pose[:3, 3] - true_base_from_cam[:3, 3]) * 1e3)
    r_err = got_pose[:3, :3].T @ true_base_from_cam[:3, :3]
    rot_err_deg = float(np.degrees(np.arccos(np.clip((np.trace(r_err) - 1.0) * 0.5, -1.0, 1.0))))
    assert pos_err_mm < 0.1, f"camera translation error {pos_err_mm:.3f} mm >= 0.1 mm"
    assert rot_err_deg < 0.05, f"camera rotation error {rot_err_deg:.4f} deg >= 0.05 deg"


def _dome_sphere_surface(radius_m: float = 0.083, half_m: float = 0.045, base=None):
    """Synthetic spherical dome PageSurface tangent to z=0 at (0, 0)."""
    from tatbot_motion.surface import PageSurface, fit_height

    xs = np.linspace(-half_m, half_m, 25)
    grid = np.stack(np.meshgrid(xs, xs), -1).reshape(-1, 2)
    z = np.sqrt(radius_m ** 2 - grid[:, 0] ** 2 - grid[:, 1] ** 2) - radius_m
    return PageSurface(np.eye(4) if base is None else base, fit_height(np.c_[grid, z], np.ones(len(grid))))


def test_holds_uniformly_covers_83mm_multi_triskele_across_all_four_quadrants():
    """An 83 mm multi-triskele design is covered uniformly across all 4 quadrants (max_dist <= 20 mm),
    rather than truncating a row-major grid onto the leftmost column."""
    centres = [
        (0.0, 0.0),
        (0.015, 0.0), (-0.015, 0.0), (0.0, 0.015), (0.0, -0.015),
        (0.032, 0.0), (-0.038, -0.002), (0.014, 0.030), (-0.022, 0.028),
        (0.024, 0.014), (-0.030, 0.013), (0.024, -0.018), (-0.030, -0.017),
        (0.014, -0.033), (-0.022, -0.032), (-0.004, 0.029), (-0.004, -0.033),
    ]
    ops = []
    all_pts = []
    for k, (cx, cy) in enumerate(centres):
        ang = np.linspace(0.0, 2.0 * np.pi, 13)
        pts = np.column_stack([cx + 0.004 * np.cos(ang), cy + 0.004 * np.sin(ang)])
        ops.append({"op": "stroke", "id": f"s{k}", "resource_id": "ink", "points_m": pts.tolist()})
        all_pts.append(pts)
    program = {"ops": ops}
    samples = np.vstack(all_pts)

    pts = closeup.holds(program, 0.012, limit=12)
    assert 8 <= len(pts) <= 12
    arr = np.asarray(pts, float)
    dists = np.linalg.norm(samples[:, None, :] - arr[None, :, :], axis=2).min(axis=1)
    assert float(dists.max()) <= 0.020, f"max uncovered sample distance {dists.max() * 1e3:.1f} mm > 20 mm"
    # All four quadrants must be represented (old row-major [:12] dumped all non-cross holds on x = -41 mm).
    assert np.any((arr[:, 0] > 0.010) & (arr[:, 1] > 0.010))
    assert np.any((arr[:, 0] < -0.010) & (arr[:, 1] > 0.010))
    assert np.any((arr[:, 0] > 0.010) & (arr[:, 1] < -0.010))
    assert np.any((arr[:, 0] < -0.010) & (arr[:, 1] < -0.010))


def test_holds_preserves_compact_flat_design_and_stipple_behavior():
    small = {"ops": [{"op": "stroke", "id": "s0", "points_m": [[-0.005, -0.005], [0.005, 0.005]]}]}
    pts = closeup.holds(small, 0.012, limit=12)
    assert len(pts) == 5
    np.testing.assert_allclose(pts[0], [0.0, 0.0], atol=1e-9)
    assert closeup.holds({"ops": []}, 0.012) == []

    stipple = {"ops": [{"op": "stipple", "id": "d0", "points_m": [[-0.03, -0.02], [0.03, 0.02], [0.0, 0.0]]}]}
    s_pts = closeup.holds(stipple, 0.012, limit=12)
    arr = np.asarray(s_pts, float)
    raw = np.array([[-0.03, -0.02], [0.03, 0.02], [0.0, 0.0]])
    assert float(np.linalg.norm(raw[:, None, :] - arr[None, :, :], axis=2).min(axis=1).max()) <= 0.014


def test_hold_headings_flat_page_is_unchanged_noop():
    holds_xy = [np.array([0.0, 0.0]), np.array([-0.03, 0.02]), np.array([0.02, -0.02])]
    used = np.eye(4)
    base_heading = np.eye(4)
    cam_offset_tcp = np.array([0.109, 0.048, -0.106])

    res = closeup.hold_headings(holds_xy, used, base_heading, None, cam_offset_tcp)
    assert len(res) == len(holds_xy)
    for (xy, h), exp_xy in zip(res, holds_xy, strict=True):
        np.testing.assert_allclose(xy, exp_xy)
        np.testing.assert_allclose(h, base_heading)


def test_hold_headings_routes_and_groups_on_83mm_sphere_dome():
    """On an R = 83 mm sphere, crown/+X holds keep 0 deg, -X/+Y flank routes to +105 deg, -X/-Y flank routes to
    -90 deg, and holds are grouped by yaw band (0 -> +105 -> -90) so wrist swivel happens at most twice."""
    from tatbot_session import ready

    used = np.eye(4)
    base_heading = np.eye(4)
    skin = _dome_sphere_surface(radius_m=0.083, half_m=0.045, base=used)
    cam_offset_tcp = np.array([0.109, 0.048, -0.106])  # wrist_1 offset from tip in TCP frame

    holds_xy = [
        np.array([0.000, 0.000]),    # crown -> 0 deg
        np.array([-0.030, -0.017]),  # tri 8 (-X, -Y) -> -90 deg
        np.array([-0.022, 0.028]),   # tri 15 (-X, +Y) -> +105 deg
        np.array([0.030, 0.000]),    # +X flank -> 0 deg
        np.array([-0.030, 0.013]),   # tri 13 (-X, +Y) -> +105 deg
        np.array([-0.038, -0.002]),  # tri 14 (-X, ~0) -> -90 deg
    ]
    routed = closeup.hold_headings(holds_xy, used, base_heading, skin, cam_offset_tcp)
    assert len(routed) == len(holds_xy)

    base_yaw = ready.heading_yaw(used, base_heading)
    yaws = [round(float(np.degrees((ready.heading_yaw(used, h) - base_yaw + np.pi) % (2 * np.pi) - np.pi)), 1)
            for _, h in routed]
    # Grouped strictly in order 0 -> +105 -> -90 (at most 2 transitions)
    band_order = {0.0: 0, 105.0: 1, -90.0: 2}
    assert all(y in band_order for y in yaws), f"unexpected yaws: {yaws}"
    bands = [band_order[y] for y in yaws]
    assert bands == sorted(bands), f"holds not grouped by yaw band: {yaws}"
    assert set(yaws) == {0.0, 105.0, -90.0}

    by_xy = {tuple(np.round(xy, 4)): y for (xy, _), y in zip(routed, yaws, strict=True)}
    assert by_xy[(0.0, 0.0)] == 0.0
    assert by_xy[(0.03, 0.0)] == 0.0
    assert by_xy[(-0.022, 0.028)] == 105.0
    assert by_xy[(-0.03, 0.013)] == 105.0
    assert by_xy[(-0.03, -0.017)] == -90.0
    assert by_xy[(-0.038, -0.002)] == -90.0
