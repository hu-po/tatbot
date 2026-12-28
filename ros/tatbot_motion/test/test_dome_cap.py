"""Unit tests for analytic dome-cap detection, fitting, and B-spline conversion (`tatbot_motion.dome`)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from tatbot_motion import dome, surface


def _sphere_points(cx: float, cy: float, cz: float, r: float, xy: np.ndarray) -> np.ndarray:
    q = np.clip(r * r - (xy[:, 0] - cx) ** 2 - (xy[:, 1] - cy) ** 2, 1e-10, None)
    return np.column_stack([xy, cz + np.sqrt(q)])


def _rotated_ellipsoid_z(xy: np.ndarray, rx: float, ry: float, rz: float, yaw_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    u = c * xy[:, 0] + s * xy[:, 1]
    v = -s * xy[:, 0] + c * xy[:, 1]
    q = np.clip(1.0 - (u / rx) ** 2 - (v / ry) ** 2, 1e-10, None)
    return rz * np.sqrt(q) - rz


def test_fit_dome_cap_recovers_scalp_sphere_and_bspline_matches_analytically():
    rng = np.random.default_rng(7)
    cx, cy, cz, r = 0.0066, -0.0029, -0.0781, 0.0831
    xy = rng.uniform(-0.035, 0.035, (1200, 2))
    pts = _sphere_points(cx, cy, cz, r, xy)
    pts[:, 2] += rng.normal(0.0, 0.0003, len(pts))

    cap = dome.fit_dome_cap(pts)
    assert cap is not None
    assert cap.model == "dome_sphere"
    assert cap.radii_m[0] == pytest.approx(r, abs=0.002)
    assert np.allclose(cap.center_page_m, [cx, cy, cz], atol=0.0025)

    extent = (-0.048, -0.048, 0.048, 0.048)
    hf = cap.to_height_field(extent)
    assert isinstance(hf, surface.HeightField)
    assert hf.extent == pytest.approx(extent)

    probe = rng.uniform(-0.045, 0.045, (500, 2))
    assert float(np.max(np.abs(hf(probe) - cap.height(probe)))) < 0.00002
    # Normals from the sampled B-spline agree closely with analytic sphere normals.
    ps = surface.PageSurface(np.eye(4), hf)
    pts_b, nrms_b = ps.lift(probe, 0.0)
    n_true = pts_b - np.asarray(cap.center_page_m)
    n_true /= np.linalg.norm(n_true, axis=1, keepdims=True)
    ang_deg = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", nrms_b, n_true), -1.0, 1.0)))
    assert float(np.max(ang_deg)) < 0.25

    # Deterministic across repeated calls.
    cap2 = dome.fit_dome_cap(pts)
    assert cap2 == cap


def test_fit_dome_cap_handles_rotated_ellipsoid_and_horizon_continuation():
    rng = np.random.default_rng(11)
    rx, ry, rz, yaw_deg = 0.075, 0.095, 0.075, 32.0
    xy = rng.uniform(-0.042, 0.042, (1600, 2))
    z = _rotated_ellipsoid_z(xy, rx, ry, rz, yaw_deg) + rng.normal(0.0, 0.0002, len(xy))
    pts = np.column_stack([xy, z])

    cap = dome.fit_dome_cap(pts)
    assert cap is not None
    assert cap.model == "dome_ellipsoid"

    eval_xy = rng.uniform(-0.045, 0.045, (400, 2))
    z_true = _rotated_ellipsoid_z(eval_xy, rx, ry, rz, yaw_deg)
    assert float(np.max(np.abs(cap.height(eval_xy) - z_true))) < 0.0008

    # Past horizon (rho > 0.88): height stays finite and C1 smooth (no NaN/Inf).
    far_xy = np.array([[0.12, 0.0], [0.0, 0.14], [-0.11, -0.11]])
    far_z = cap.height(far_xy)
    assert np.isfinite(far_z).all()


@pytest.mark.parametrize("kind", [
    "flat",
    "tilted_flat",
    "cylinder_x",
    "cylinder_rot",
    "saddle",
    "concave_bowl",
    "too_few",
    "narrow_strip",
    "non_finite",
])
def test_fit_dome_cap_fails_closed_on_non_dome_and_degenerate_inputs(kind: str):
    rng = np.random.default_rng(19)
    xy = rng.uniform(-0.030, 0.030, (800, 2))
    if kind == "flat":
        pts = np.column_stack([xy, rng.normal(0.0, 0.0002, len(xy))])
    elif kind == "tilted_flat":
        pts = np.column_stack([xy, 0.18 * xy[:, 0] - 0.09 * xy[:, 1] + rng.normal(0.0, 0.0002, len(xy))])
    elif kind == "cylinder_x":
        pts = np.column_stack([xy, np.sqrt(0.045**2 - xy[:, 0] ** 2) - 0.045 + rng.normal(0.0, 0.0002, len(xy))])
    elif kind == "cylinder_rot":
        u = math.cos(0.4) * xy[:, 0] - math.sin(0.4) * xy[:, 1]
        pts = np.column_stack([xy, np.sqrt(0.035**2 - np.clip(u, -0.032, 0.032) ** 2) - 0.035])
    elif kind == "saddle":
        pts = np.column_stack([xy, 8.0 * (xy[:, 0] ** 2 - xy[:, 1] ** 2)])
    elif kind == "concave_bowl":
        pts = np.column_stack([xy, 0.083 - np.sqrt(0.083**2 - np.sum(xy**2, axis=1))])
    elif kind == "too_few":
        pts = _sphere_points(0.0, 0.0, -0.083, 0.083, xy[:20])
    elif kind == "narrow_strip":
        strip = np.column_stack([rng.uniform(-0.035, 0.035, 400), rng.uniform(-0.004, 0.004, 400)])
        pts = _sphere_points(0.0, 0.0, -0.083, 0.083, strip)
    else:
        pts = np.full((60, 3), np.nan)

    assert dome.fit_dome_cap(pts) is None


def test_fit_dome_cap_scores_installed_vertical_height_consistently():
    """B2: sphere/ellipsoid acceptance, upgrade decision, and reported rms_m all use installed vertical height."""
    # 1. Noiseless rim annulus (rho = 0.93..0.98 > 0.88 tangent horizon): rejected instead of ~0 radial RMS.
    rng = np.random.default_rng(7)
    r = 0.12
    rad = r * rng.uniform(0.93, 0.98, 600)
    ang = rng.uniform(0.0, 2.0 * np.pi, len(rad))
    xy_rim = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    assert dome.fit_dome_cap(_sphere_points(0.0, 0.0, -r, r, xy_rim)) is None

    # 1b. Well-conditioned single-sided flank past rho=0.88: passes 2D conditioning, rejected by vertical RMS.
    xf = rng.uniform(0.095, 0.118, 600)
    yf = rng.uniform(-0.020, 0.020, 600)
    keep_f = (xf * xf + yf * yf) < (0.99 * r) ** 2
    p_flank = _sphere_points(0.0, 0.0, -r, r, np.column_stack([xf[keep_f], yf[keep_f]]))
    assert dome._quadric_screen(p_flank, np.ones(len(p_flank)), 0.04, 0.25, 0.35) is not None
    assert dome.fit_dome_cap(p_flank) is None

    # 2. Noisy flank inside horizon: radial RMS beat plane, vertical RMS does not -> rejected.
    rng = np.random.default_rng(7)
    xy_nf = rng.uniform(-0.014, 0.014, (800, 2))
    z_nf = np.sqrt(0.11**2 - (xy_nf[:, 0] + 0.07) ** 2 - xy_nf[:, 1] ** 2) - 0.11 + rng.normal(0.0, 0.0015, 800)
    assert dome.fit_dome_cap(np.column_stack([xy_nf, z_nf])) is None

    # 3. Tilted ellipsoid: vertical sphere RMS triggers ellipsoid upgrade and reported rms_m matches installed height.
    rng = np.random.default_rng(7)
    xy_el = rng.uniform(-0.032, 0.032, (360, 2))
    x, y = xy_el.T
    z_el = 0.158 * (np.sqrt(1.0 - ((x + 0.110) / 0.193) ** 2 - (y / 0.117) ** 2) - 1.0) + rng.normal(0.0, 0.00067, 360)
    pts_el = np.column_stack([xy_el, z_el])
    cap = dome.fit_dome_cap(pts_el)
    assert cap is not None
    assert cap.model == "dome_ellipsoid"
    scr = dome._quadric_screen(pts_el, np.ones(len(pts_el)), 0.04, 0.25, 0.35)
    assert scr is not None
    keep = scr[0]
    expected_vrms = float(np.sqrt(np.mean((cap.height(xy_el[keep]) - z_el[keep]) ** 2)))
    assert cap.rms_m == pytest.approx(expected_vrms, abs=1e-9)
    assert cap.rms_m < 0.00075


def test_fit_dome_cap_rejects_underconstrained_footprints_and_handles_edge_inputs():
    """B3 + cleanups: reject under-constrained footprints, malformed shapes, zero-width extent, and +1.5 m offset."""
    rng = np.random.default_rng(8)
    t = np.linspace(-0.012, 0.012, 51)
    # Crossing profiles (exact rank 5 and 0.3 mm jittered near-degenerate)
    for jitter in (0.0, 0.0003):
        u = np.r_[t, t]
        v = np.r_[t, -t] + rng.normal(0.0, jitter, len(u))
        assert dome.fit_dome_cap(_sphere_points(0.0, 0.0, -0.10, 0.10, np.column_stack([u, v]))) is None

    # Two parallel lines
    u2 = np.r_[t, t]
    v2 = np.r_[np.full_like(t, -0.012), np.full_like(t, 0.012)]
    assert dome.fit_dome_cap(_sphere_points(0.0, 0.0, -0.10, 0.10, np.column_stack([u2, v2]))) is None

    # Pre-trim span passes, but IRLS trims off-strip outliers leaving a narrow strip -> rejected on final inliers.
    strip_xy = np.column_stack([rng.uniform(-0.030, 0.030, 300), rng.uniform(-0.003, 0.003, 300)])
    strip_pts = _sphere_points(0.0, 0.0, -0.10, 0.10, strip_xy)
    out_xy = np.column_stack([rng.uniform(-0.025, 0.025, 60), rng.choice([-0.020, 0.020], 60)])
    out_pts = _sphere_points(0.0, 0.0, -0.10, 0.10, out_xy)
    out_pts[:, 2] += 0.015
    assert dome.fit_dome_cap(np.vstack([strip_pts, out_pts])) is None

    # Malformed shapes return None cleanly instead of raising or silently reshaping.
    for shape in ((41, 2), (42, 2), (100,), (10, 4), (0, 3)):
        assert dome.fit_dome_cap(np.zeros(shape)) is None

    # Zero-width extent pads symmetrically like surface._blank ([-2, +2] mm).
    cap0 = dome.DomeCap("dome_sphere", (0.0, 0.0, -0.1), (0.1, 0.1, 0.1), 0.0, 0.0, 0.01, 0.0, 1.0)
    hf0 = cap0.to_height_field((0.0, 0.0, 0.0, 0.0), support_extent=(-0.01, -0.01, 0.01, 0.01))
    assert hf0.extent == surface._blank((0.0, 0.0, 0.0, 0.0)).extent
    assert hf0.measured_extent == (-0.01, -0.01, 0.01, 0.01)
    back = surface.HeightField.from_dict(hf0.as_dict())
    assert back.extent == hf0.extent and back.support_extent == hf0.support_extent
    ps = surface.PageSurface(np.eye(4), back)
    assert ps.contains([0.005, 0.0, 0.0]) is True
    assert ps.contains([0.015, 0.0, 0.0]) is False

    # Translation invariance: +1.5 m page shift fits sphere and ellipsoid identically.
    rng = np.random.default_rng(7)
    shift = np.array([1.5, -2.3, 0.8])
    xy_s = rng.uniform(-0.035, 0.035, (600, 2))
    p_s = _sphere_points(0.0, 0.0, -0.10, 0.10, xy_s)
    c_s0 = dome.fit_dome_cap(p_s)
    c_s1 = dome.fit_dome_cap(p_s + shift)
    assert c_s0 is not None and c_s1 is not None and c_s1.model == "dome_sphere"
    assert np.allclose(np.asarray(c_s1.center_page_m) - np.asarray(c_s0.center_page_m), shift, atol=1e-5)
    assert c_s1.radii_m == pytest.approx(c_s0.radii_m, abs=1e-5)

    xy_e = rng.uniform(-0.042, 0.042, (900, 2))
    p_e = np.column_stack([xy_e, _rotated_ellipsoid_z(xy_e, 0.075, 0.095, 0.075, 0.0)])
    c_e0 = dome.fit_dome_cap(p_e)
    c_e1 = dome.fit_dome_cap(p_e + shift)
    assert c_e0 is not None and c_e1 is not None and c_e1.model == "dome_ellipsoid"
    assert np.allclose(np.asarray(c_e1.center_page_m) - np.asarray(c_e0.center_page_m), shift, atol=1e-4)
    assert c_e1.radii_m == pytest.approx(c_e0.radii_m, abs=1e-4)
