"""Unit tests for curved convex ultrasound lens station-probe calibration."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from tatbot_calib import convex_lens, halo

REPO = Path(__file__).resolve().parents[3]


def _mount_from_q(q: np.ndarray) -> np.ndarray:
    """Synthetic FK: q = [tx, ty, tz, yaw, 0, 0, 0] -> 4x4 tool_mount pose pointing down (+z toward table)."""
    pose = halo.tool_pose(q[:3], float(q[3]))
    return pose


def _exact_contact_q(true_tip: np.ndarray, true_ball: np.ndarray, true_rx: float, true_ry: float,
                     yaw_rad: float, dx_m: float, dy_m: float, rng: np.random.Generator,
                     noise_m: float = 0.0) -> np.ndarray:
    """Compute synthetic joints where point `(dx, dy)` on the curved lens meets `true_ball` vertically."""
    rot = halo.tool_pose(np.zeros(3), yaw_rad)[:3, :3]
    rx_eff = true_rx + halo.BALL_RADIUS_M
    ry_eff = true_ry + halo.BALL_RADIUS_M
    sag_x = rx_eff - math.sqrt(rx_eff * rx_eff - dx_m * dx_m)
    sag_y = ry_eff - math.sqrt(ry_eff * ry_eff - dy_m * dy_m)
    # In mount frame, ball centre sits at p_m = [tip_x + dx, tip_y + dy, tip_z + r_ball - sag_x - sag_y].
    p_m = np.array([true_tip[0] + dx_m, true_tip[1] + dy_m, true_tip[2] + halo.BALL_RADIUS_M - sag_x - sag_y])
    mount_pos = true_ball - rot @ p_m
    mount_pos[2] += float(rng.normal(0.0, noise_m))
    return np.array([mount_pos[0], mount_pos[1], mount_pos[2], yaw_rad, 0.0, 0.0, 0.0])


def test_datasheet_loads_eagleview_dual_convex():
    raw = yaml.safe_load((REPO / "config" / "tools" / "eagleview-dual-convex.yaml").read_text())
    lens = convex_lens.ConvexLens.from_datasheet(raw["calibration"], raw["profile"])
    assert math.isclose(lens.lens_radius_x_m, 0.045)
    assert math.isclose(lens.lens_chord_x_m, 0.038)
    assert math.isclose(lens.lens_width_y_m, 0.014)
    assert math.isclose(lens.side_width_x_m, 0.0573)
    assert math.isclose(lens.side_width_y_m, 0.0266)
    assert lens.sag_m(0.0, 0.0) == pytest.approx(0.0, abs=1e-12)
    assert lens.sag_m(0.012, 0.0) > lens.sag_m(0.006, 0.0) > 0.0
    assert lens.radius_at(0.0) > 0.0
    assert lens.widest_m(0.08) >= lens.radius_at(0.0)


def test_from_datasheet_rejects_wrong_kind_and_missing_fields():
    with pytest.raises(ValueError, match="not convex_lens"):
        convex_lens.ConvexLens.from_datasheet({"face_kind": "halo"})
    with pytest.raises(ValueError, match="lacks"):
        convex_lens.ConvexLens.from_datasheet({"face_kind": "convex_lens", "lens_radius_x_m": 0.045})


def test_vertical_touches_and_halo_meets_compatibility():
    raw = yaml.safe_load((REPO / "config" / "tools" / "eagleview-dual-convex.yaml").read_text())
    lens = convex_lens.ConvexLens.from_datasheet(raw["calibration"], raw["profile"])
    ball = np.array([0.25, -0.10, 0.0556])
    rot = halo.tool_pose(np.zeros(3), 0.0)[:3, :3]
    xs, ys = convex_lens.default_offsets(lens)
    offsets = [(x, 0.0) for x in xs] + [(0.0, y) for y in ys if abs(y) > 1e-6]
    plans = convex_lens.vertical_touches(ball, rot, lens, offsets)
    assert len(plans) == 7
    assert all(np.allclose(p.direction, [0.0, 0.0, -1.0]) for p in plans)
    # Off-apex starts stand slightly lower in Z by the expected arc sag.
    z_center = plans[2].start[2, 3]
    z_edge = plans[0].start[2, 3]
    assert z_center - z_edge == pytest.approx(lens.sag_m(xs[0], 0.0), abs=1e-9)
    # Keep-out compatibility: distant zone should not be met.
    zones = [("palette_camera", np.array([0.45, 0.0, 0.0556]), 0.022, False)]
    pts = halo.route(ball + np.array([0.0, 0.0, 0.08]), plans[2], 0.04)
    assert halo.meets(pts, plans[2].start[:3, 2], zones, lens) is None


def test_fit_convex_apex_recovers_3d_tip_and_radius():
    rng = np.random.default_rng(42)
    true_tip = np.array([0.0023, -0.0017, 0.0792])
    true_ball = np.array([0.2475, -0.0982, 0.0556])
    true_rx = 0.048
    true_ry = 0.025

    offsets = [(-0.012, 0.0), (-0.006, 0.0), (0.0, 0.0), (0.006, 0.0), (0.012, 0.0),
               (0.0, -0.004), (0.0, 0.004)]
    contacts = []
    for yaw_deg in (0.0, 60.0, -60.0):
        for dx, dy in offsets:
            q = _exact_contact_q(true_tip, true_ball, true_rx, true_ry, math.radians(yaw_deg),
                                 dx, dy, rng, noise_m=0.00005)
            contacts.append(convex_lens.ApexContact("apex_arc", q, f"convex {yaw_deg:+.0f}", f"x{dx*1000:+.0f}"))

    fit = convex_lens.fit_convex_apex(
        contacts, _mount_from_q,
        tip0=np.array([0.0, 0.0, 0.0747]),
        ball0=np.array([0.2500, -0.1000, 0.0556]),
        lens_radius_x0=0.045,
        lens_radius_y=true_ry,
    )
    assert np.linalg.norm(fit.tip - true_tip) < 0.00025
    assert abs(fit.tip[2] - true_tip[2]) < 0.00005
    assert np.linalg.norm(fit.ball[:2] - true_ball[:2]) < 0.00025
    assert abs(fit.lens_radius_x_m - true_rx) < 0.0015
    assert fit.rms_m["apex"] < 0.00010
    d = fit.as_dict()
    assert "tip_m" in d and "lens_radius_x_m" in d and "sigma" in d


def test_fit_convex_apex_with_opposed_side_touches_pins_xy_and_probe_widths():
    rng = np.random.default_rng(7)
    true_tip = np.array([-0.0082, 0.0215, 0.0884])
    true_ball = np.array([0.3850, -0.1940, -0.1170])
    true_rx, true_ry = 0.045, 0.025
    true_hx, true_hy = 0.0225, 0.0092   # 45.0 mm wide x 18.4 mm thick housing at side_height_m
    side_h = 0.012

    contacts = []
    for yaw_deg in (0.0, 45.0):
        yaw = math.radians(yaw_deg)
        rot = halo.tool_pose(np.zeros(3), yaw)[:3, :3]
        for dx, dy in [(-0.012, 0.0), (-0.006, 0.0), (0.0, 0.0), (0.006, 0.0), (0.012, 0.0)]:
            q = _exact_contact_q(true_tip, true_ball, true_rx, true_ry, yaw, dx, dy, rng, noise_m=0.00005)
            contacts.append(convex_lens.ApexContact("apex_arc", q, f"convex {yaw_deg:+.0f}", f"x{dx*1000:+.0f}"))
        for kind, label, delta_m in (
            ("side_x", "+x", np.array([true_hx + halo.BALL_RADIUS_M, 0.0, -side_h])),
            ("side_x", "-x", np.array([-(true_hx + halo.BALL_RADIUS_M), 0.0, -side_h])),
            ("side_y", "+y", np.array([0.0, true_hy + halo.BALL_RADIUS_M, -side_h])),
            ("side_y", "-y", np.array([0.0, -(true_hy + halo.BALL_RADIUS_M), -side_h])),
        ):
            p_m = true_tip + delta_m
            mount_pos = true_ball - rot @ p_m + rng.normal(0.0, 0.00005, size=3)
            q = np.array([mount_pos[0], mount_pos[1], mount_pos[2], yaw, 0.0, 0.0, 0.0])
            contacts.append(convex_lens.ApexContact(kind, q, f"convex {yaw_deg:+.0f}", label))

    fit = convex_lens.fit_convex_apex(
        contacts, _mount_from_q,
        tip0=np.array([-0.005, 0.018, 0.084]),
        ball0=true_ball + np.array([0.002, -0.002, 0.0]),
        lens_radius_x0=0.045, lens_radius_y=true_ry,
        half_width_x0=0.019, half_width_y0=0.007,
    )
    assert np.linalg.norm(fit.tip - true_tip) < 0.00015
    assert abs(fit.half_width_x_m - true_hx) < 0.00010
    assert abs(fit.half_width_y_m - true_hy) < 0.00010
    assert fit.rms_m["side"] < 0.00010
    d = fit.as_dict()
    assert abs(d["probe_width_x_m"] - 2.0 * true_hx) < 0.00020
    assert abs(d["probe_width_y_m"] - 2.0 * true_hy) < 0.00020


def test_center_from_opposed_recovers_ball_xy_despite_20mm_registration_error():
    rot = halo.tool_pose(np.zeros(3), math.radians(-127.5))[:3, :3]
    true_ball = np.array([0.3758, -0.1732, -0.1170])
    fix_ball = np.array([0.3850, -0.1938, -0.1170])  # ~22 mm overhead registration offset
    hx, hy = 0.021, 0.009
    hits = {
        "+x": true_ball - hx * rot[:, 0],
        "-x": true_ball + hx * rot[:, 0],
        "+y": true_ball - hy * rot[:, 1],
        "-y": true_ball + hy * rot[:, 1],
    }
    centred = convex_lens.center_from_opposed(fix_ball, rot, hits)
    assert np.allclose(centred[:2], true_ball[:2], atol=1e-9)
    assert centred[2] == pytest.approx(fix_ball[2])
    # Single-hit fallback shifts along the hit axis using nominal lens width
    lens = convex_lens.ConvexLens(0.045, 0.038, 0.014, 0.025, 0.015)
    single = convex_lens.center_from_opposed(fix_ball, rot, {"+y": true_ball - (0.007 + halo.BALL_RADIUS_M) * rot[:, 1]},
                                             lens=lens)
    assert float((single - true_ball) @ rot[:, 1]) == pytest.approx(0.0, abs=1e-9)


def test_convex_station_locates_ball_through_installed_tip():
    from types import SimpleNamespace

    from tatbot_calib import convex_tilt

    rng = np.random.default_rng(9)
    tip = np.array([0.002, -0.001, 0.088])
    ball = np.array([0.38, -0.16, -0.12])
    lens = convex_lens.ConvexLens(0.045, 0.038, 0.014, 0.025, 0.015)
    cal = SimpleNamespace(halo=lens, tip0=tip, ball=ball + [0.005, -0.003, 0.001])
    contacts = []
    for dx, dy in [(-0.012, 0), (-0.006, 0), (0.006, 0), (0.012, 0), (0, -0.004), (0, 0.004)]:
        q = _exact_contact_q(tip, ball, 0.045, 0.025, -0.26, dx, dy, rng)
        contacts.append(convex_lens.ApexContact("apex_arc", q, "convex +0", "arc"))
    fit = convex_tilt._upright_fit(cal, contacts, _mount_from_q, station_only=True)
    np.testing.assert_allclose(fit.tip, tip, atol=1e-7)
    np.testing.assert_allclose(fit.ball, ball, atol=0.0001)
