"""Tests for general obstacle clearance (ellipsoid/box) in collision.Guard and convex-safe travel in plan.py."""
from __future__ import annotations

import numpy as np
from tatbot_description import arm_model, repo_root, robot_description
from tatbot_motion import clik, collision, plan, surface

REPO = repo_root()


def _dome_surface(crown_z: float = 0.045, radius: float = 0.075) -> surface.PageSurface:
    """Convex spherical dome PageSurface centered at (0.39, 0.0, crown_z - radius)."""
    base_from_page = np.eye(4, dtype=float)
    base_from_page[:3, 3] = [0.39, 0.0, crown_z]
    xs = np.linspace(-0.055, 0.055, 23)
    ys = np.linspace(-0.055, 0.055, 23)
    gx, gy = np.meshgrid(xs, ys)
    pts_x, pts_y = gx.ravel(), gy.ravel()
    # Dome drops below tangent plane at crown: h(x, y) = sqrt(R^2 - x^2 - y^2) - R
    r2 = pts_x**2 + pts_y**2
    keep = r2 < (0.9 * radius) ** 2
    pts = np.column_stack([pts_x[keep], pts_y[keep], np.sqrt(radius**2 - r2[keep]) - radius])
    hf = surface.fit_height(pts, extent=(-0.06, -0.06, 0.06, 0.06))
    return surface.PageSurface(base_from_page, hf, surface.unfold(hf))


def test_guard_obstacles_refuse_encroachment_and_allow_retreat():
    model = arm_model.for_arm("xarm", REPO)
    rest = np.asarray(model.rest, float)
    scene = collision.Scene.from_repo(REPO, arms=("xarm",), registrations={"xarm": np.eye(4)})
    guard = collision.Guard(scene, {"xarm": rest}, obstacle_margin_m=0.015)

    # Clear dome far below wrist at rest
    guard.set_obstacles([("head_dome", "ellipsoid", [0.39, 0.0, -0.05], (0.075, 0.095, 0.075))])
    assert guard.refusal("xarm", np.stack([rest, rest])) is None

    # Place a box obstacle overlapping wrist/link6 at a target pose (moving into it must be refused)
    kin = clik.Kinematics(robot_description(REPO, arms=("xarm",), registrations={"xarm": np.eye(4)}), "xarm")
    q_in = rest.copy()
    q_in[1] += 0.25
    tip_in = kin.fk(q_in)[:3, 3]
    # Place obstacle 50 mm above the target tip (right on the wrist/end-effector links)
    guard.set_obstacles([("probe_box", "box", tip_in + [0.0, 0.0, 0.08], (0.12, 0.12, 0.12))])
    rows = np.linspace(rest, q_in, 15)
    reason = guard.refusal("xarm", rows)
    assert reason is not None and "probe_box" in reason

    # Retreating away from the obstacle (reversed rows) must still be allowed
    assert guard.refusal("xarm", rows[::-1]) is None


def test_convex_dome_travel_lifts_above_chord_clip():
    dome = _dome_surface(crown_z=0.045, radius=0.075)
    # Two opposite flanks at +-50 mm from crown (chord between 10 mm standoffs clips dome crown)
    p0_surf, n0 = dome.lift(np.array([[-0.050, 0.0]]))
    p1_surf, n1 = dome.lift(np.array([[0.050, 0.0]]))
    standoff = 0.010
    p0 = p0_surf[0] + standoff * n0[0]
    p1 = p1_surf[0] + standoff * n1[0]

    # Straight chord midpoint would be below standoff over the crown
    mid_h, _ = dome.height_over(0.5 * (p0 + p1))
    assert mid_h < standoff

    # Convex-safe waypoints keep every waypoint >= standoff above the dome
    waypoints = plan._surface_clear_waypoints(p0, p1, dome, standoff)
    assert len(waypoints) > 1
    for pt in waypoints:
        h, _ = dome.height_over(pt)
        assert h >= standoff - 1e-4

    # Flat surface returns single endpoint unchanged
    flat = surface.PageSurface(np.eye(4))
    assert flat.flat and len(plan._surface_clear_waypoints(p0, p1, flat, standoff)) == 1
