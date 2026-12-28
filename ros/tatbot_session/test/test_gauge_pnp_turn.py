"""Tests for sticker-anchored PnP camera turn on curved gauge holds (`tatbot_session.gauge.pnp_camera_turn`)."""
from __future__ import annotations

import cv2
import numpy as np
from tatbot_session import curved, gauge


def _render_tags(tag_ids: list[int], corners_base: dict[int, np.ndarray], base_from_color: np.ndarray,
                 k: np.ndarray, w: int = 640, h: int = 480) -> np.ndarray:
    """Render synthetic AprilTag 36h11 stickers into a BGR image at exact perspective poses."""
    img = np.full((h, w, 3), 235, dtype=np.uint8)
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    draw_marker = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    color_from_base = np.linalg.inv(base_from_color)
    rvec, _ = cv2.Rodrigues(color_from_base[:3, :3])
    tvec = color_from_base[:3, 3]
    for tid in tag_ids:
        pts3 = corners_base[tid]
        pts2, _ = cv2.projectPoints(pts3.astype(np.float64), rvec, tvec, k, None)
        dst = pts2.reshape(4, 2).astype(np.float32)
        marker = draw_marker(aruco, tid, 128)
        src = np.array([[-0.5, -0.5], [127.5, -0.5], [127.5, 127.5], [-0.5, 127.5]], dtype=np.float32)
        hom = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(marker, hom, (w, h), borderValue=255)
        mask = cv2.warpPerspective(np.full((128, 128), 255, dtype=np.uint8), hom, (w, h))
        img[mask > 128] = warped[mask > 128, None]
    return img


def _fixture_scene(turn_rad: np.ndarray):
    k = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    # Three non-collinear 20 mm tags in z=0 plane (ordered TL, TR, BR, BL as seen from z=+0.20 looking down)
    s = 0.010
    corners_base = {
        420: np.array([[-0.030 - s, s, 0.0], [-0.030 + s, s, 0.0], [-0.030 + s, -s, 0.0], [-0.030 - s, -s, 0.0]]),
        421: np.array([[0.030 - s, s, 0.0], [0.030 + s, s, 0.0], [0.030 + s, -s, 0.0], [0.030 - s, -s, 0.0]]),
        422: np.array([[-s, 0.035 + s, 0.0], [s, 0.035 + s, 0.0], [s, 0.035 - s, 0.0], [-s, 0.035 - s, 0.0]]),
    }
    # FK depth camera looking straight down from z=0.20 m
    fk_base_from_depth = np.eye(4, dtype=float)
    fk_base_from_depth[:3, :3] = np.diag([1.0, -1.0, -1.0])
    fk_base_from_depth[:3, 3] = [0.0, 0.0, 0.20]
    # True depth camera turned by `turn_rad` in its own frame
    true_base_from_depth = fk_base_from_depth.copy()
    true_base_from_depth[:3, :3] = fk_base_from_depth[:3, :3] @ curved.rotation(turn_rad)
    # Identity color_from_depth for clean test
    meta = {
        "color_intrinsics": {"k": k.tolist(), "coeffs": [0.0] * 5, "model": "inverse_brown_conrady"},
        "color_from_depth": {"rotation": np.eye(3).T.ravel().tolist(), "translation_m": [0.0, 0.0, 0.0]},
    }
    bgr = _render_tags([420, 421, 422], corners_base, true_base_from_depth, k)
    return bgr, meta, corners_base, fk_base_from_depth, true_base_from_depth


def test_pnp_camera_turn_recovers_small_mounting_tilt():
    true_turn = np.radians([1.8, -1.4, 0.5])
    bgr, meta, corners_base, fk_pose, true_pose = _fixture_scene(true_turn)
    tip_cam = np.array([0.0, 0.0, 0.15])
    tcp_base = np.eye(4)
    tcp_base[:3, 3] = true_pose[:3, :3] @ tip_cam + true_pose[:3, 3] - np.array([0.0, 0.0, 0.003])

    res = gauge.pnp_camera_turn(bgr, meta, corners_base, fk_pose, tip_cam_m=tip_cam, tcp_base=tcp_base)
    assert res is not None
    turn, info = res
    assert np.allclose(turn, true_turn, atol=np.radians(0.5))
    assert info["stickers"] == [420, 421, 422]
    assert info["rms_px"] < 1.0
    assert abs(info["tip_pnp_minus_tcp_m"][2] - 0.003) < 0.0015


def test_pnp_camera_turn_rejects_excessive_turn():
    huge_turn = np.radians([8.0, 0.0, 0.0])  # > 5 deg MAX_CAMERA_TILT_RAD
    bgr, meta, corners_base, fk_pose, _ = _fixture_scene(huge_turn)
    assert gauge.pnp_camera_turn(bgr, meta, corners_base, fk_pose) is None


def test_pnp_camera_turn_returns_none_with_blank_image():
    _, meta, corners_base, fk_pose, _ = _fixture_scene(np.zeros(3))
    blank = np.full((480, 640, 3), 200, dtype=np.uint8)
    assert gauge.pnp_camera_turn(blank, meta, corners_base, fk_pose) is None


_D405_COEFFS = np.array([-0.05428, 0.05888, -0.000286, 0.000989, -0.01933], dtype=float)


def _project_inverse_brown_conrady(pts_cam: np.ndarray, k: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts_cam, float).reshape(-1, 3)
    x, y = pts[:, 0] / pts[:, 2], pts[:, 1] / pts[:, 2]
    k1, k2, p1, p2, k3 = coeffs[:5]
    r2 = x * x + y * y
    f = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xs, ys = x * f, y * f
    dx = xs + 2.0 * p1 * xs * ys + p2 * (r2 + 2.0 * xs * xs)
    dy = ys + 2.0 * p2 * xs * ys + p1 * (r2 + 2.0 * ys * ys)
    return np.stack([dx * k[0, 0] + k[0, 2], dy * k[1, 1] + k[1, 2]], axis=1)


def test_pnp_camera_turn_recovers_true_turn_with_d405_inverse_brown_conrady(monkeypatch):
    """Nonzero D405 `inverse_brown_conrady` coefficients must recover the camera turn to < 0.1 deg."""
    from scipy.spatial.transform import Rotation
    from tatbot_session import closeup

    k = np.array([[645.0, 0.0, 640.0], [0.0, 645.0, 360.0], [0.0, 0.0, 1.0]], dtype=float)
    s = 0.011
    corners_base = {
        420: np.array([[-0.055 - s, -0.035 + s, 0.0], [-0.055 + s, -0.035 + s, 0.0],
                       [-0.055 + s, -0.035 - s, 0.0], [-0.055 - s, -0.035 - s, 0.0]]),
        421: np.array([[0.055 - s, -0.035 + s, 0.0], [0.055 + s, -0.035 + s, 0.0],
                       [0.055 + s, -0.035 - s, 0.0], [0.055 - s, -0.035 - s, 0.0]]),
        422: np.array([[0.050 - s, 0.040 + s, 0.0], [0.050 + s, 0.040 + s, 0.0],
                       [0.050 + s, 0.040 - s, 0.0], [0.050 - s, 0.040 - s, 0.0]]),
        423: np.array([[-0.050 - s, 0.040 + s, 0.0], [-0.050 + s, 0.040 + s, 0.0],
                       [-0.050 + s, 0.040 - s, 0.0], [-0.050 - s, 0.040 - s, 0.0]]),
    }
    fk_pose = np.eye(4, dtype=float)
    fk_pose[:3, :3] = Rotation.from_euler("xyz", [np.pi - 0.30, 0.22, 0.10]).as_matrix()
    fk_pose[:3, 3] = [0.04, -0.05, 0.19]
    true_turn = np.radians([1.8, -1.4, 0.5])
    true_pose = fk_pose.copy()
    true_pose[:3, :3] = fk_pose[:3, :3] @ curved.rotation(true_turn)
    cam_from_base = np.linalg.inv(true_pose)

    det_corners, det_ids = [], []
    for tid, pts3 in corners_base.items():
        pts_cam = pts3 @ cam_from_base[:3, :3].T + cam_from_base[:3, 3]
        uv = _project_inverse_brown_conrady(pts_cam, k, _D405_COEFFS)
        det_corners.append(uv.reshape(1, 4, 2).astype(np.float32))
        det_ids.append([tid])

    monkeypatch.setattr(closeup, "_detect_36h11", lambda gray: (det_corners, np.array(det_ids, np.int32), ()))
    meta = {
        "color_intrinsics": {"k": k.tolist(), "coeffs": _D405_COEFFS.tolist(),
                             "model": "distortion.inverse_brown_conrady"},
        "color_from_depth": {"rotation": np.eye(3).T.ravel().tolist(), "translation_m": [0.0, 0.0, 0.0]},
    }
    res = gauge.pnp_camera_turn(np.zeros((720, 1280, 3), np.uint8), meta, corners_base, fk_pose)
    assert res is not None
    turn, info = res
    err_deg = float(np.degrees(np.linalg.norm(turn - true_turn)))
    assert err_deg < 0.1, f"pnp_camera_turn error {err_deg:.4f} deg >= 0.1 deg"
    assert info["rms_px"] < 0.05


def test_wrist_gauge_skin_orientation_precedence_and_fallbacks(monkeypatch):
    """`WristGauge._skin` follows precedence: explicit `wrist-turn` > `cal['mount_from_camera']` (via
    `<arm>/tool_mount` FK, even when TCP rotation differs) > `pnp_camera_turn` > URDF CAD, and falls back
    safely when `mount_from_camera` is absent or invalid."""
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation
    from tatbot_session import inspect as ins

    mount_pose = np.eye(4, dtype=float)
    mount_pose[:3, :3] = Rotation.from_euler("xyz", [0.15, -0.25, 0.40]).as_matrix()
    mount_pose[:3, 3] = [0.30, 0.05, 0.25]

    # Angled TCP whose rotation intentionally differs from tool_mount by 20 deg!
    tcp = mount_pose.copy()
    tcp[:3, :3] = mount_pose[:3, :3] @ Rotation.from_euler("y", np.radians(20.0)).as_matrix()
    tcp[:3, 3] = mount_pose[:3, 3] + mount_pose[:3, :3] @ np.array([0.0, 0.0, 0.085])

    mfc = np.eye(4, dtype=float)
    mfc[:3, :3] = Rotation.from_euler("xyz", [-0.6, 0.3, 0.2]).as_matrix()
    mfc[:3, 3] = [0.08, 0.02, -0.02]

    cad_cam = mount_pose @ mfc
    # CAD camera is off from hand-eye by 2.5 deg
    cad_cam[:3, :3] = cad_cam[:3, :3] @ curved.rotation(np.radians([1.5, 2.0, -0.3]))

    def fake_frame(q, name):
        if name == "xarm/tool_mount":
            return mount_pose
        return cad_cam

    ex = SimpleNamespace(
        arm="xarm",
        kin=SimpleNamespace(frame=fake_frame, fk=lambda q: tcp),
        _constellation_corners_base=lambda: {420: np.zeros((4, 3)), 421: np.zeros((4, 3))},
    )
    monkeypatch.setattr(ins, "camera_frame", lambda arm, role="": "xarm/realsense1_color_optical_frame")
    pnp_calls = []
    pnp_turn_vec = np.radians([0.7, -0.5, 0.1])
    monkeypatch.setattr(
        gauge, "pnp_camera_turn",
        lambda *a, **kw: pnp_calls.append(1) or (pnp_turn_vec, {"stickers": [420, 421], "rms_px": 0.4, "turn_deg": 0.87}),
    )

    tip_cam = np.array([0.0, 0.0, 0.15])
    n_cam = np.array([0.0, 0.0, -1.0])
    patch_cam = np.array([[0.01, 0.0, 0.16], [-0.01, 0.01, 0.16], [0.0, -0.01, 0.16]])
    frame = gauge.Frame(patch_cam, tip_cam, n_cam, 0.0, patch=patch_cam)
    cal_he = {"tip_cam_m": tip_cam.tolist(), "tip_mount_m": [0.0, 0.0, 0.085], "mount_from_camera": mfc.tolist()}
    wg = gauge.WristGauge(ex)
    shots = ([np.zeros((10, 10, 3), np.uint8)], [np.zeros((10, 10), np.uint16)], {})

    # 1. wrist-turn absent + valid mount_from_camera -> uses mount @ mfc (NOT tcp @ mfc) and skips PnP
    monkeypatch.setattr(curved, "load_turn", lambda arm: None)
    n_he, patch_he, _, pnp_he, is_he = wg._skin(np.zeros(7), tcp, None, [frame], cal_he, shots=shots)
    assert is_he is True and pnp_he is None and pnp_calls == []
    expected_n_he = (mount_pose[:3, :3] @ mfc[:3, :3]) @ n_cam
    wrong_tcp_n = (tcp[:3, :3] @ mfc[:3, :3]) @ n_cam
    np.testing.assert_allclose(n_he, expected_n_he, atol=1e-12)
    assert np.linalg.norm(n_he - wrong_tcp_n) > 0.1
    expected_patch_he = curved.hold_patch(frame, cal_he, mount_pose @ mfc, tcp)
    np.testing.assert_allclose(patch_he, expected_patch_he, atol=1e-12)

    # 2. explicit wrist-turn present + valid mount_from_camera -> explicit wrist-turn wins
    explicit_turn = np.radians([-0.8, 1.1, 0.0])
    monkeypatch.setattr(curved, "load_turn", lambda arm: explicit_turn)
    n_wt, _, _, pnp_wt, is_he_wt = wg._skin(np.zeros(7), tcp, None, [frame], cal_he, shots=shots)
    assert is_he_wt is False and pnp_wt is None
    np.testing.assert_allclose(n_wt, curved.surface_normal_base(frame, cad_cam, explicit_turn), atol=1e-12)

    # 3. wrist-turn absent + invalid/missing mount_from_camera -> safely falls back to PnP / CAD
    monkeypatch.setattr(curved, "load_turn", lambda arm: None)
    bad_mfc = mfc.copy()
    bad_mfc[0, 0] = np.nan
    for bad_cal in (
        {"tip_cam_m": tip_cam.tolist()},
        {"tip_cam_m": tip_cam.tolist(), "tip_mount_m": [0.0, 0.0, 0.085], "mount_from_camera": bad_mfc.tolist()},
        {"tip_cam_m": tip_cam.tolist(), "tip_mount_m": [0.0, 0.0, 0.085], "mount_from_camera": np.diag([-1, 1, 1, 1]).tolist()},
    ):
        n_fb, _, _, pnp_fb, is_he_fb = wg._skin(np.zeros(7), tcp, None, [frame], bad_cal, shots=shots)
        assert is_he_fb is False and pnp_fb is not None
        np.testing.assert_allclose(n_fb, curved.surface_normal_base(frame, cad_cam, pnp_turn_vec), atol=1e-12)
        # Without shots/stickers, falls back cleanly to URDF CAD
        n_cad, _, _, pnp_cad, is_he_cad = wg._skin(np.zeros(7), tcp, None, [frame], bad_cal, shots=None)
        assert is_he_cad is False and pnp_cad is None
        np.testing.assert_allclose(n_cad, curved.surface_normal_base(frame, cad_cam, None), atol=1e-12)
