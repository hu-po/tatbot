"""Tests for SOMA human-mesh anatomical site priors (`tatbot_motion.site_prior`)."""
from __future__ import annotations

import numpy as np
import pytest
from tatbot_motion.site_prior import (
    align_site_prior,
    load_site_prior,
    resolve_site_id,
)
from tatbot_motion.surface import fit_height


def test_resolve_and_load_known_sites():
    assert resolve_site_id("scalp") == "scalp"
    assert resolve_site_id("head") == "scalp"
    assert resolve_site_id("forearm:left") == "forearm:left"
    assert resolve_site_id("forearm.inner.left") == "forearm:left"
    assert resolve_site_id("chest") == "chest"
    assert resolve_site_id("thigh.front") == "thigh:right"
    assert resolve_site_id("flat") is None
    assert resolve_site_id("rigid") is None
    assert resolve_site_id(None) is None
    assert resolve_site_id("nonexistent_body_part_xyz") is None

    for name in ("scalp", "forearm:left", "forearm:right", "chest", "bicep:left", "thigh:right", "calf:right"):
        prior = load_site_prior(name)
        assert prior is not None, f"expected prior for {name}"
        assert prior.site_id == name


def test_site_prior_curvatures_match_anatomy():
    scalp = load_site_prior("scalp")
    forearm = load_site_prior("forearm:left")
    chest = load_site_prior("chest")
    assert scalp is not None and forearm is not None and chest is not None

    # Scalp is a dome: both principal curvatures strongly negative (~ -1/0.088 m^-1)
    sk1, sk2 = scalp.principal_curvatures_m_inv
    assert sk1 < -6.0 and sk2 < -6.0

    # Forearm is cylindrical: one strong transverse curvature, much smaller axial curvature
    fk1, fk2 = forearm.principal_curvatures_m_inv
    assert min(fk1, fk2) < -10.0
    assert abs(max(fk1, fk2)) < 0.6 * abs(min(fk1, fk2))

    # Chest is gentler than forearm transverse curvature
    ck1, ck2 = chest.principal_curvatures_m_inv
    assert abs(min(ck1, ck2)) < abs(min(fk1, fk2))


@pytest.mark.parametrize(
    ("site_name", "true_params"),
    [
        ("scalp", (0.008, -0.006, 0.004, 0.35, 0.94)),
        ("forearm:left", (-0.005, 0.007, -0.002, 0.72, 1.06)),
        ("chest", (0.006, 0.004, 0.003, -0.45, 0.98)),
    ],
)
def test_align_site_prior_beats_flat_spline_on_sparse_one_sided_holds(site_name: str, true_params: tuple):
    prior = load_site_prior(site_name)
    assert prior is not None

    # Two one-sided holds on the +x side of the page, while the drawing spans the whole cap (-45..+45 mm).
    rng = np.random.default_rng(42)
    h1_xy = np.c_[rng.uniform(0.010, 0.032, 120), rng.uniform(-0.025, -0.005, 120)]
    h2_xy = np.c_[rng.uniform(0.010, 0.032, 120), rng.uniform(0.005, 0.025, 120)]
    obs_xy = np.vstack([h1_xy, h2_xy])
    p_true = np.asarray(true_params, float)
    obs_z = prior.evaluate(obs_xy, p_true) + rng.normal(0.0, 0.00025, len(obs_xy))
    obs = np.c_[obs_xy, obs_z]
    groups = np.r_[np.zeros(len(h1_xy), int), np.ones(len(h2_xy), int)]

    # Evaluate across the full drawing area (including the unmeasured -x side)
    gx, gy = np.meshgrid(np.linspace(-0.042, 0.042, 15), np.linspace(-0.042, 0.042, 15))
    eval_xy = np.c_[gx.ravel(), gy.ravel()]
    true_z = prior.evaluate(eval_xy, p_true)

    # Baseline: flat-plane spline
    flat_field = fit_height(obs, groups=groups, min_stiffness=100.0)
    flat_rms = float(np.sqrt(np.mean((flat_field(eval_xy) - true_z) ** 2)))

    # With site prior: align + project + residual spline
    extent = (-0.046, -0.046, 0.046, 0.046)
    aligned = align_site_prior(prior, obs)
    prior_field = aligned.project(extent)
    res_obs = obs.copy()
    res_obs[:, 2] -= prior_field(obs[:, :2])
    res_field = fit_height(res_obs, extent=extent, groups=groups, min_stiffness=100.0)
    total_z = prior_field(eval_xy) + res_field(eval_xy)
    prior_rms = float(np.sqrt(np.mean((total_z - true_z) ** 2)))

    # Project accuracy check
    assert float(np.max(np.abs(prior_field(eval_xy) - aligned(eval_xy)))) < 0.0002
    assert prior_rms < flat_rms * 0.5, f"{site_name}: prior_rms={prior_rms*1e3:.2f}mm vs flat_rms={flat_rms*1e3:.2f}mm"
    assert prior_rms < 0.0012, f"{site_name}: prior_rms={prior_rms*1e3:.2f}mm too large"
