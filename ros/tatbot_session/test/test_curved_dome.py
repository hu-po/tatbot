"""Offline scalp-dome replay & non-regression tests for `tatbot_session.curved.fit`."""
from __future__ import annotations

import math

import numpy as np
import pytest
from tatbot_motion import PlanError
from tatbot_motion.plan import check_depth_bound
from tatbot_motion.surface import PageSurface
from tatbot_session import curved

# True pearl-white silicone scalp sphere in the page frame (R = 83.1 mm).
SCALP_CENTER_PAGE = np.array([0.0066, -0.0029, -0.0781], dtype=float)
SCALP_RADIUS_M = 0.0831


def _scalp_z(xy: np.ndarray) -> np.ndarray:
    arr = np.atleast_2d(np.asarray(xy, float))
    r2 = np.clip(
        SCALP_RADIUS_M**2 - (arr[:, 0] - SCALP_CENTER_PAGE[0]) ** 2 - (arr[:, 1] - SCALP_CENTER_PAGE[1]) ** 2,
        1e-9,
        None,
    )
    return SCALP_CENTER_PAGE[2] + np.sqrt(r2)


def _cap_design_grid(radius_m: float = 0.042, step_m: float = 0.005) -> np.ndarray:
    """Dense stroke-point footprint matching the 19-triskele scalp cap (~42 mm radius)."""
    xs = np.arange(-radius_m, radius_m + 1e-9, step_m)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    return pts[np.hypot(pts[:, 0], pts[:, 1]) <= radius_m]


def _d405_scalp_hold(
    xy,
    rng: np.random.Generator,
    *,
    noise_m: float = 0.0005,
    camera_tilt_rad=(0.0, 0.0),
    one_sided: bool = True,
    outlier_fraction: float = 0.0,
) -> dict:
    """Realistic wrist D405 curved hold on the R=83.1 mm scalp (offset FOV, 8 mm pen shadow)."""
    hx, hy = float(xy[0]), float(xy[1])
    hz = float(_scalp_z([[hx, hy]])[0])
    pt = np.array([hx, hy, hz], dtype=float)
    tip = np.array([hx, hy, hz + 0.012], dtype=float)
    g = rng.uniform(-0.030, 0.030, (4500, 2)) + [hx, hy]
    r = np.linalg.norm(g - [hx, hy], axis=1)
    keep = (r > 0.008) & (r < 0.028)
    if one_sided:
        keep &= ((g[:, 0] - hx) < 0.020) & ((g[:, 1] - hy) > -0.020)
    g = g[keep][:1200]
    z = _scalp_z(g) + rng.normal(0.0, noise_m, len(g))
    if outlier_fraction > 0.0:
        n_bad = int(outlier_fraction * len(z))
        z[:n_bad] += rng.uniform(0.012, 0.025, n_bad)
    patch = np.column_stack([g, z])
    if np.any(camera_tilt_rad):
        patch = curved._turned(patch, tip, -np.asarray(camera_tilt_rad, float))
    return {"xy": [hx, hy], "point": pt, "patch": patch, "tip": tip}


def _eval_against_scalp(field, stroke_xy: np.ndarray) -> tuple[float, float, float, float]:
    """Return (height_spread_p10_p90_mm, height_max_abs_mm, normal_med_deg, normal_p90_deg)."""
    surf = PageSurface(np.eye(4), field)
    pts, nrms = surf.lift(stroke_xy, 0.0)
    err_mm = (np.linalg.norm(pts - SCALP_CENTER_PAGE, axis=1) - SCALP_RADIUS_M) * 1e3
    n_true = pts - SCALP_CENTER_PAGE
    n_true /= np.linalg.norm(n_true, axis=1, keepdims=True)
    ang_deg = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", nrms, n_true), -1.0, 1.0)))
    spread = float(np.percentile(err_mm, 90) - np.percentile(err_mm, 10))
    return spread, float(np.max(np.abs(err_mm))), float(np.median(ang_deg)), float(np.percentile(ang_deg, 90))


@pytest.mark.parametrize("hold_xys", [
    [(-0.0037, -0.0033)],                                  # sparse 1-hold crown (e266 fit 0)
    [(0.0200, -0.0351), (-0.0037, -0.0033)],               # sparse 2-hold front+crown (e266 fit 1)
])
def test_scalp_dome_sparse_holds_cut_height_spread_and_normal_error(hold_xys):
    """Sparse 1- and 2-hold scalp set-ups with min_stiffness=100 fit the dome cap across the full
    design footprint instead of extrapolating flatly across the far rim."""
    rng = np.random.default_rng(7)
    stroke_xy = _cap_design_grid()
    holds = [_d405_scalp_hold(xy, rng) for xy in hold_xys]
    field, report = curved.fit(
        np.eye(4), holds, bounds=(0.062, 0.084), turned=True, drawing=stroke_xy, min_stiffness=100.0
    )
    assert report["surface_model"] in ("dome_sphere", "dome_ellipsoid")
    assert report["dome"] is not None
    spread_mm, max_mm, ang_med, ang_p90 = _eval_against_scalp(field, stroke_xy)
    assert spread_mm < 1.0
    assert max_mm < 1.5
    assert ang_med < 2.5
    assert ang_p90 < 4.5


def test_scalp_dome_four_holds_with_camera_tilt_and_noisy_patch():
    """Four-hold clean scalp set-up (with mounting tilt and an extra cluttered hold) keeps sub-mm
    height spread and ~1 deg normals while preserving camera_tilt and check_miss consistency."""
    rng = np.random.default_rng(13)
    stroke_xy = _cap_design_grid()
    true_tilt = np.array([0.015, -0.020])
    hold_xys = [(-0.010, -0.024), (0.002, 0.024), (0.016, -0.003), (-0.024, -0.002)]
    holds = [_d405_scalp_hold(xy, rng, camera_tilt_rad=true_tilt) for xy in hold_xys]
    # Add a 5th heavily cluttered hold (should be dropped by NOISY_PATCH_RMS_M without poisoning dome fit).
    holds.append(_d405_scalp_hold((-0.020, -0.003), rng, camera_tilt_rad=true_tilt, outlier_fraction=0.45))

    field, report = curved.fit(
        np.eye(4), holds, bounds=(0.042, 0.045), turned=False, drawing=stroke_xy, min_stiffness=100.0
    )
    assert report["surface_model"] in ("dome_sphere", "dome_ellipsoid")
    assert 4 in report["dropped_noisy_patches"]
    spread_mm, max_mm, ang_med, ang_p90 = _eval_against_scalp(field, stroke_xy)
    assert spread_mm < 0.5
    assert max_mm < 0.9
    assert ang_med < 1.5
    assert ang_p90 < 2.5
    assert np.allclose(report["camera_tilt_rad"], true_tilt, atol=0.004)
    # Check hold consistency with the fitted dome + recovered camera tilt.
    check = _d405_scalp_hold((0.0, 0.0), rng, camera_tilt_rad=true_tilt)
    miss, pt_miss = curved.check_miss(
        np.eye(4), field, check["patch"], check["point"], check["tip"], report["camera_tilt_rad"]
    )
    assert abs(miss) < 0.0008 and abs(pt_miss) < 0.0008


def test_flat_and_forearm_surfaces_fall_back_to_spline_without_regression():
    """Flat sheets and cylindrical forearms never trigger dome fitting and stay bit-accurate."""
    rng = np.random.default_rng(7)
    grid = np.stack(np.meshgrid(np.linspace(-0.015, 0.015, 19), np.linspace(-0.015, 0.015, 19)), -1).reshape(-1, 2)

    def make_holds(h_fn):
        out = []
        for hx, hy in [(0.0, 0.0), (-0.012, -0.015), (0.012, -0.015), (0.012, 0.015), (-0.012, 0.015)]:
            g = rng.uniform(-0.025, 0.025, (800, 2)) + [hx, hy]
            g = g[(np.abs(g[:, 0]) <= 0.018) & (np.abs(g[:, 1]) <= 0.028) & (np.linalg.norm(g - [hx, hy], axis=1) > 0.008)]
            p = np.column_stack([g, h_fn(g) + rng.normal(0.0, 0.0002, len(g))])
            hz = float(h_fn(np.array([[hx, hy]]))[0])
            out.append({"xy": [hx, hy], "point": np.array([hx, hy, hz]), "patch": p, "tip": np.array([hx, hy, hz + 0.010])})
        return out

    # Flat sheet
    def flat_fn(xy):
        return np.zeros(len(xy), dtype=float)

    f_flat, r_flat = curved.fit(np.eye(4), make_holds(flat_fn), bounds=(0.018, 0.028), turned=True)
    assert r_flat["surface_model"] == "spline" and r_flat["dome"] is None
    assert float(np.max(np.abs(f_flat(grid)))) < 0.0002

    # Forearm cylinder (R = 45 mm, tapered 3%/cm, tilted 10 deg)
    t = math.tan(math.radians(10.0))
    def arm_fn(xy):
        r = 0.045 * (1.0 + 3.0 * xy[:, 1])
        return np.sqrt(np.maximum(r**2 - xy[:, 0] ** 2, 0.0)) - 0.045 + t * xy[:, 1]
    f_arm, r_arm = curved.fit(np.eye(4), make_holds(arm_fn), bounds=(0.018, 0.028), turned=True)
    assert r_arm["surface_model"] == "spline" and r_arm["dome"] is None
    assert float(np.max(np.abs(f_arm(grid) - arm_fn(grid)))) < 0.00035


def test_dome_surface_enforces_depth_bound_interlock_and_respects_toggle():
    """A dome-fitted PageSurface enforces check_depth_bound identically and supports dome_fit=False."""
    rng = np.random.default_rng(3)
    stroke_xy = _cap_design_grid()
    holds = [_d405_scalp_hold((-0.0037, -0.0033), rng)]
    f_dome, r_dome = curved.fit(
        np.eye(4), holds, bounds=(0.062, 0.084), turned=True, drawing=stroke_xy, min_stiffness=100.0
    )
    assert r_dome["surface_model"] in ("dome_sphere", "dome_ellipsoid")

    surf = PageSurface(np.eye(4), f_dome)
    plunge, _ = surf.lift(np.array([[0.025, -0.020]]), offset_m=-0.003)
    with pytest.raises(PlanError, match="below the surface"):
        check_depth_bound(plunge, base_from_page=np.eye(4), surface=surf, max_depth_m=0.002)

    f_spline, r_spline = curved.fit(
        np.eye(4), holds, bounds=(0.062, 0.084), turned=True, drawing=stroke_xy, min_stiffness=100.0, dome_fit=False
    )
    assert r_spline["surface_model"] == "spline" and r_spline["dome"] is None
    assert f_spline.extent != f_dome.extent
    assert f_dome.measured_extent == f_spline.extent


def test_site_prior_takes_precedence_over_dome_fit_and_dome_activates_when_unlabeled():
    """When `site_prior` is provided, `_fit_with_site_prior` runs unchanged and bit-identically regardless
    of `dome_fit`; when `site_prior` is None, `dome_fit=True` activates automatically on convex dome holds."""
    rng = np.random.default_rng(21)
    stroke_xy = _cap_design_grid(radius_m=0.024, step_m=0.006)
    holds = [dict(_d405_scalp_hold(xy, rng), tip=None) for xy in [(0.012, -0.014), (-0.012, 0.014)]]

    f_both, r_both = curved.fit(
        np.eye(4), holds, bounds=(0.030, 0.030), turned=True, drawing=stroke_xy,
        min_stiffness=100.0, site_prior="scalp", dome_fit=True,
    )
    f_prior_only, r_prior_only = curved.fit(
        np.eye(4), holds, bounds=(0.030, 0.030), turned=True, drawing=stroke_xy,
        min_stiffness=100.0, site_prior="scalp", dome_fit=False,
    )
    assert r_both["surface_model"] == "site_prior"
    assert r_both["dome"] is None
    assert r_both["site_prior"]["site"] == "scalp"
    assert f_both.extent == f_prior_only.extent
    assert f_both.stiffness == f_prior_only.stiffness
    assert np.array_equal(f_both.coeffs, f_prior_only.coeffs)

    f_dome_prior, r_dome_prior = curved.fit(
        np.eye(4), holds, bounds=(0.030, 0.030), turned=True, drawing=stroke_xy,
        min_stiffness=100.0, site_prior="dome", dome_fit=True,
    )
    assert r_dome_prior["surface_model"] == "site_prior"
    assert r_dome_prior["dome"] is None
    assert r_dome_prior["site_prior"]["site"] == "dome"
    assert f_dome_prior.extent == f_both.extent

    f_unlabeled, r_unlabeled = curved.fit(
        np.eye(4), holds, bounds=(0.030, 0.030), turned=True, drawing=stroke_xy,
        min_stiffness=100.0, site_prior=None, dome_fit=True,
    )
    assert r_unlabeled["surface_model"] in ("dome_sphere", "dome_ellipsoid")
    assert r_unlabeled["dome"] is not None
    assert "site_prior" not in r_unlabeled
    assert f_unlabeled.extent != f_both.extent or not np.array_equal(f_unlabeled.coeffs, f_both.coeffs)


def test_executor_surface_fit_preserves_pnp_turned_site_prior_and_dome_config(monkeypatch):
    """`ArmExecutor._surface_fit` preserves sticker-PnP `pnp_turned` turn anchoring, `site_prior` precedence,
    and `page.surface.dome` toggling."""
    from types import SimpleNamespace

    from tatbot_session.executor_page import _PageMixin

    monkeypatch.setattr(curved, "load_turn", lambda _arm: None)
    rng = np.random.default_rng(29)
    stroke_xy = _cap_design_grid(radius_m=0.024, step_m=0.006)
    base_holds = [_d405_scalp_hold(xy, rng) for xy in [(0.012, -0.012), (-0.012, 0.012)]]
    program_unlabeled = {"ops": [{"op": "stroke", "points_m": stroke_xy.tolist()}]}
    program_scalp = {"site": "scalp", "ops": [{"op": "stroke", "points_m": stroke_xy.tolist()}]}

    def make_exec(surface_cfg: dict | None = None):
        from tatbot_session import state

        ex = state.bare(_PageMixin)
        ex.arm = "xarm"
        ex.sensing = SimpleNamespace(wrist="real")
        ex.stack = {"page": {"size_m": [0.064, 0.064], "surface": {"mode": "fitted", **(surface_cfg or {})}}}
        ex._stroke_uv = lambda prog: np.vstack([
            np.asarray(op["points_m"], float) for op in prog.get("ops", ()) if op.get("op") == "stroke"
        ])
        return ex

    pnp_holds = [dict(h, pnp_turned=True) for h in base_holds]
    mixed_holds = [dict(base_holds[0], pnp_turned=True), dict(base_holds[1], pnp_turned=False)]

    # 1. All patched holds PnP-turned on an unlabeled dome -> calibrated turn + automatic dome cap.
    fit_pnp_dome = make_exec({"min_stiffness": 100.0})._surface_fit(pnp_holds, program_unlabeled, np.eye(4))
    assert fit_pnp_dome.report["turn"] == "calibrated"
    assert fit_pnp_dome.report["surface_model"] in ("dome_sphere", "dome_ellipsoid")
    assert fit_pnp_dome.report["dome"] is not None

    # 2. Partial PnP-turned -> falls back to fitted turn (preserves all-patched-holds requirement).
    fit_mixed = make_exec({"min_stiffness": 100.0})._surface_fit(mixed_holds, program_unlabeled, np.eye(4))
    assert fit_mixed.report["turn"] == "fitted"
    assert fit_mixed.report["surface_model"] in ("dome_sphere", "dome_ellipsoid")

    # 3. Labeled site="scalp" with PnP-turned holds -> site_prior precedence + calibrated turn.
    fit_pnp_prior = make_exec({"min_stiffness": 100.0})._surface_fit(pnp_holds, program_scalp, np.eye(4))
    assert fit_pnp_prior.report["turn"] == "calibrated"
    assert fit_pnp_prior.report["surface_model"] == "site_prior"
    assert fit_pnp_prior.report["dome"] is None
    assert fit_pnp_prior.report["site_prior"]["site"] == "scalp"

    # 4. Explicit page.surface.dome=False disables dome cap on unlabeled pages -> plain spline.
    fit_off = make_exec({"min_stiffness": 100.0, "dome": False})._surface_fit(pnp_holds, program_unlabeled, np.eye(4))
    assert fit_off.report["turn"] == "calibrated"
    assert fit_off.report["surface_model"] == "spline"
    assert fit_off.report["dome"] is None


@pytest.mark.parametrize("kind", ["flat", "r5_cylinder", "half_v4_developable", "half_v5_developable"])
def test_bench_null_flat_and_developable_mounts_are_bit_identical(kind: str):
    """Flat sheets and developable (zero-Gaussian-curvature) mounts like r5, half-v4, and half-v5
    never trigger dome fitting and produce bit-identical HeightFields to dome_fit=False."""
    rng = np.random.default_rng(7)

    def h_fn(xy):
        x, y = xy[:, 0], xy[:, 1]
        if kind == "flat":
            return np.zeros(len(x), dtype=float)
        if kind == "r5_cylinder":
            r = 0.055
            return np.sqrt(np.maximum(r * r - x * x, 1e-9)) - r
        if kind == "half_v4_developable":
            # Skewed 7-deg developable crest rolling to a flat shelf on +u and shallow concave trough on -u
            u = math.cos(math.radians(7.0)) * x + math.sin(math.radians(7.0)) * y
            return -0.008 * np.tanh(u / 0.025) ** 2 + 0.003 * np.sin(u / 0.015) * (u < 0.0)
        # half_v5_developable: crosswise developable crest along y with long shoulder and shallow scoop
        return -0.010 * (y / 0.040) ** 2 + 0.0035 * np.sin(y / 0.018) * (y < 0.0)

    holds = []
    for hx, hy in [(0.0, 0.0), (-0.015, -0.015), (0.015, -0.015), (0.015, 0.015), (-0.015, 0.015)]:
        g = rng.uniform(-0.022, 0.022, (700, 2)) + [hx, hy]
        g = g[(np.abs(g[:, 0]) <= 0.032) & (np.abs(g[:, 1]) <= 0.038) & (np.linalg.norm(g - [hx, hy], axis=1) > 0.008)]
        p = np.column_stack([g, h_fn(g) + rng.normal(0.0, 0.00025, len(g))])
        hz = float(h_fn(np.array([[hx, hy]]))[0])
        holds.append({"xy": [hx, hy], "point": np.array([hx, hy, hz]), "patch": p, "tip": np.array([hx, hy, hz + 0.012])})

    f_on, r_on = curved.fit(np.eye(4), holds, bounds=(0.035, 0.042), turned=True, dome_fit=True)
    f_off, r_off = curved.fit(np.eye(4), holds, bounds=(0.035, 0.042), turned=True, dome_fit=False)
    assert r_on["surface_model"] == "spline"
    assert r_on["dome"] is None
    assert f_on.extent == f_off.extent
    assert f_on.stiffness == f_off.stiffness
    assert np.array_equal(f_on.coeffs, f_off.coeffs)


def test_dome_measured_support_independent_of_drawing_extent_for_look_hover_and_warp():
    """B1: widening the dome evaluation grid to cover `drawing` never expands measured support
    for `_look_skin`, hover (`stopped_gaps`/`skin_gap`/`skin_tilt`), `contains`, or `WarpedSurface`."""
    from types import SimpleNamespace

    from tatbot_motion.surface import HeightField
    from tatbot_session.executor_ops import _OpsMixin
    from tatbot_session.executor_track import _TrackMixin

    def sphere(xy, r=0.10):
        return np.c_[xy, np.sqrt(r * r - (xy**2).sum(axis=1)) - r]

    class Reader(_OpsMixin, _TrackMixin):
        pass

    rng = np.random.default_rng(7)
    patch = sphere(rng.uniform(-0.017, 0.017, (400, 2)))
    holds = [{"xy": [0.0, 0.0], "point": [0.0, 0.0, 0.0], "patch": patch, "tip": None}]
    near = sphere(rng.uniform(-0.002, 0.002, (60, 2)) + [0.013, 0.0])
    near[:, 2] += 0.004
    far = sphere(rng.uniform(-0.002, 0.002, (90, 2)) + [0.030, 0.0])
    ring = np.vstack([near, far])

    reader = Reader()
    reader.tracker = SimpleNamespace(skin_here=lambda: ring)
    reader.clock = SimpleNamespace(now=lambda: 0.0)
    cfg = curved.config({})["rigid"]

    for enabled, draw in ((False, [[0.033, 0.0]]), (True, None), (True, [[0.033, 0.0]])):
        field, _ = curved.fit(np.eye(4), holds, turned=True, dome_fit=enabled, drawing=draw)
        surf = PageSurface(np.eye(4), field)
        reader.setup_surface = lambda s=surf: s
        # High-look stop check (_look_skin + _gap_stop)
        gap, reason = reader._look_skin(cfg)
        assert gap is not None and reason == ""
        assert gap == pytest.approx(0.003968, abs=5e-5)
        assert reader._gap_stop(gap, cfg) is True
        # Hover stopped_gaps / skin_gap consumer
        fitted, whole = curved.stopped_gaps(surf, ring)
        assert fitted == pytest.approx(0.003968, abs=5e-5)
        assert whole is not None and not reader._gap_stop(whole, cfg)
        if enabled and draw is not None:
            assert abs(whole) < 1e-4
        assert curved.skin_gap(surf, ring) == pytest.approx(fitted, abs=1e-9)
        # Support containment stays bound to measured hold data, not unmeasured drawing point
        assert surf.contains([0.013, 0.0, 0.0]) is True
        assert surf.contains([0.030, 0.0, 0.0]) is False

    # Exercise hover `_skin_watch` directly on the drawing-extended dome surface: must trigger reacquire.
    dome_field, _ = curved.fit(np.eye(4), holds, turned=True, dome_fit=True, drawing=[[0.033, 0.0]])
    dome_surf = PageSurface(np.eye(4), dome_field)
    reacquired = []
    hover_ex = Reader()
    hover_ex.tracker = SimpleNamespace(skin=ring)
    hover_ex.clock = SimpleNamespace(now=lambda: 0.0)
    hover_ex.stack = {"page": {"surface": {"mode": "fitted"}}}
    hover_ex.surface = lambda: dome_surf
    hover_ex.setup_surface = lambda: dome_surf
    hover_ex.used = lambda: np.eye(4)
    hover_ex.surface_source = None
    hover_ex._carry_unread = False
    hover_ex._fresh = True
    hover_ex._skins = []
    hover_ex._skin_level = None
    hover_ex._afresh = False
    hover_ex._cap_for = lambda _gaps: 0.0
    hover_ex._capped = lambda v: v
    hover_ex._rides_measured = lambda: False
    hover_ex._reacquire = lambda prog, ledger, msg, op_id: reacquired.append((op_id, msg))
    assert hover_ex._skin_watch({"ops": []}, {"id": "s1"}, 0, None) is True
    assert len(reacquired) == 1 and "skin_stop_m" in reacquired[0][1]

    # Round-trip through HeightField.as_dict/from_dict and WarpedSurface preserves measured support
    # while evaluating the dome height over the drawing-extended grid.
    restored = HeightField.from_dict(dome_field.as_dict())
    assert restored.support_extent == dome_field.support_extent
    assert restored.extent[2] >= 0.035
    surf_r = PageSurface(np.eye(4), restored)
    assert surf_r.contains([0.030, 0.0, 0.0]) is False
    assert abs(float(surf_r.height_over([0.030, 0.0, float(sphere(np.array([[0.030, 0.0]]))[0, 2])])[0])) < 1e-4

    identity_warp = SimpleNamespace(
        _alpha=None,
        unapply_nonrigid_over_rigid=lambda p: np.asarray(p, float),
        apply_nonrigid_over_rigid=lambda p, n: (p, n),
    )
    warped = curved.WarpedSurface(surf_r, identity_warp)
    assert warped.extent == restored.measured_extent
    assert warped.contains([0.030, 0.0, 0.0]) is False
    assert curved.skin_gap(warped, ring) == pytest.approx(0.003968, abs=5e-5)


def test_half_skin_mount_v4_crossing_profiles_fall_back_to_spline():
    """B3 fixture regression: crossing profiles on the real `half-skin-mount-v4` developable CAD
    surface (exact and 0.3 mm jittered) fail closed to TPS identically to `dome_fit=False`."""
    import importlib.util
    import json
    from pathlib import Path

    from scipy.interpolate import LinearNDInterpolator

    repo = Path(__file__).resolve().parents[3]
    design_path = repo / "cad" / "half-skin-mount-v4" / "design.json"
    dev_path = repo / "python" / "tatbot_surface" / "src" / "tatbot_surface" / "developable.py"
    spec = importlib.util.spec_from_file_location("_test_developable", dev_path)
    assert spec is not None and spec.loader is not None
    dev_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dev_mod)

    design = json.loads(design_path.read_text())
    dev = dev_mod.Developable(design, unit=1e-3)
    w, length, thickness = (1e-3 * float(v) for v in design["skin_mm"])
    gx, gy = np.meshgrid(np.linspace(-w / 2, w / 2, 41), np.linspace(-length / 2, length / 2, 61))
    pts3, _ = dev.wrap(np.stack([gx, gy], axis=-1), offset=thickness)
    pts3 = pts3.reshape(-1, 3)
    height = LinearNDInterpolator(pts3[:, :2], pts3[:, 2])
    z0 = float(height(0.0, 0.0))

    t = np.linspace(-0.012, 0.012, 51)
    probe = np.array([[0.0, 0.030]])
    for jitter in (0.0, 0.0003):
        u = np.r_[t, t]
        v = np.r_[t, -t] + np.random.default_rng(8).normal(0.0, jitter, len(t) * 2)
        p = np.column_stack([u, v, height(u, v) - z0])
        holds = [{"xy": [0.0, 0.0], "point": [0.0, 0.0, 0.0], "patch": p, "tip": None}]
        f_on, r_on = curved.fit(np.eye(4), holds, turned=True, bounds=(0.035, 0.055), drawing=probe, dome_fit=True)
        f_off, r_off = curved.fit(np.eye(4), holds, turned=True, bounds=(0.035, 0.055), drawing=probe, dome_fit=False)
        assert r_on["surface_model"] == "spline" and r_on["dome"] is None
        assert f_on.extent == f_off.extent
        assert f_on.stiffness == f_off.stiffness
        assert np.array_equal(f_on.coeffs, f_off.coeffs)
