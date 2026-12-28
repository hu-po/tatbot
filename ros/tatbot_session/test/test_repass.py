"""Tests for multi-pass bare-stretch redraw generation and pre-flight surface fit checks."""
from __future__ import annotations

import numpy as np
import pytest
from tatbot_motion.surface import fit_height
from tatbot_session import repass


def _sample_program():
    return {
        "schema_version": "tatbot.ros-program/1",
        "arm": "xarm",
        "draw_speed_m_s": 0.02,
        "page": {"size_m": [0.1, 0.1]},
        "ops": [
            {"op": "tool_change", "id": "tc0", "resource_id": "blue"},
            {"op": "stroke", "id": "s0001", "resource_id": "blue", "points_m": [[0.0, 0.0], [0.020, 0.0]]},
            {"op": "stroke", "id": "s0002", "resource_id": "blue", "points_m": [[0.030, 0.0], [0.050, 0.0]]},
            {"op": "stroke", "id": "s0003", "resource_id": "blue", "points_m": [[0.060, 0.0], [0.080, 0.0]]},
        ],
    }


def test_build_repass_from_closeup_json_cuts_bare_stretches_and_orders_from_median_radius():
    prog = _sample_program()
    closeup_read = {
        "strokes": [
            # s0001: bare in middle (0.2..0.8), plus tiny 0.5 mm ink island merged in
            {"id": "s0001", "seen": 1.0, "bare_fracs": [[0.20, 0.45], [0.475, 0.80]]},
            # s0002: completely inked
            {"id": "s0002", "seen": 1.0, "bare_fracs": []},
            # s0003: unseen -> left out
            {"id": "s0003", "seen": 0.5, "bare_fracs": [[0.0, 1.0]]},
        ]
    }
    next_prog, pieces, summary = repass.build_repass_program(prog, closeup_read, validate=False)
    strokes = [op for op in next_prog["ops"] if op["op"] == "stroke"]
    assert len(strokes) == 1
    assert pieces[0]["of"] == "s0001"
    # 0.20..0.80 of 20 mm = 4..16 mm, expanded by 0.75 mm lap on each side -> 3.25..16.75 mm
    assert pieces[0]["from_mm"] == pytest.approx(3.2, abs=0.2)
    assert pieces[0]["to_mm"] == pytest.approx(16.8, abs=0.2)
    assert summary["left_out"] == [("s0003", "unseen")]


def test_build_repass_from_tile_ink_json_respects_heavy_threshold_and_orders_from_mid_radius():
    prog = _sample_program()
    tile_read = {
        "1": {
            "seen": 1.0,
            "px_per_mm": 3.0,
            "strokes": {
                # 80 samples * 0.25 mm = 20 mm; bare on samples 0..40 (10 mm)
                "s0001": {"w": [0.0] * 40 + [0.5] * 40, "heavy_share": 0.0},
                # Heavy stroke with only a 4 mm bare gap (< 6 mm heavy_min_bare_mm) -> skipped
                "s0002": {"w": [1.5] * 32 + [0.0] * 16 + [1.5] * 32, "heavy_share": 0.5},
                # Entirely bare stroke at far radius
                "s0003": {"w": [0.0] * 80, "heavy_share": 0.0},
            },
        }
    }
    next_prog, pieces, summary = repass.build_repass_program(prog, tile_read, validate=False)
    assert summary["strokes"] == 2
    assert {p["of"] for p in pieces} == {"s0001", "s0003"}
    assert "s0002" not in {p["of"] for p in pieces}


def test_preflight_surface_accepts_good_sphere_and_rejects_warped_fit():
    radius = 0.083
    centre = np.array([0.35, 0.05, -0.01])
    base_from_page = np.eye(4)
    base_from_page[:3, 3] = [0.35, 0.05, centre[2] + radius]

    xs = np.linspace(-0.03, 0.03, 9)
    xg, yg = np.meshgrid(xs, xs)
    zg = np.sqrt(radius**2 - xg**2 - yg**2) - radius
    pts = np.column_stack([xg.ravel(), yg.ravel(), zg.ravel()])
    good_hf = fit_height(pts, extent=(-0.035, -0.035, 0.035, 0.035), stiffness=1e-4)

    prog = {
        "ops": [
            {"op": "stroke", "id": "s1", "points_m": [[-0.02, 0.0], [0.02, 0.0]]},
            {"op": "stroke", "id": "s2", "points_m": [[0.0, -0.02], [0.0, 0.02]]},
        ]
    }
    good_page = {"used": base_from_page.tolist(), "surface": {"field": good_hf.as_dict()}, "gauge": []}
    verdict_ok = repass.preflight_surface(good_page, prog, centre, radius)
    assert verdict_ok["go"] is True
    assert verdict_ok["spread_mm"] < 0.5
    assert verdict_ok["normal_p90_deg"] < 3.0

    # Now warp the field with a steep 15 mm ramp so preflight rejects it.
    bad_pts = np.column_stack([xg.ravel(), yg.ravel(), zg.ravel() + 0.25 * xg.ravel()])
    bad_hf = fit_height(bad_pts, extent=(-0.035, -0.035, 0.035, 0.035), stiffness=1e-4)
    bad_page = {"used": base_from_page.tolist(), "surface": {"field": bad_hf.as_dict()}, "gauge": []}
    verdict_bad = repass.preflight_surface(bad_page, prog, centre, radius)
    assert verdict_bad["go"] is False
    assert verdict_bad["spread_mm"] > 2.0
    assert verdict_bad["flagged"]
