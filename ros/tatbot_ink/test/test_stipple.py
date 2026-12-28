"""Tests for SMP stipple follicle generation, per-dot dip scheduling, contract validation, and curved-dome planning."""
from __future__ import annotations

import numpy as np
import yaml
from tatbot_contracts import ros_program
from tatbot_description import arm_model, repo_root, robot_description
from tatbot_ink import stipple
from tatbot_motion import clik, collision, dome, plan

REPO = repo_root()


def _sample_program(ops: list[dict]) -> dict:
    return {
        "format": ros_program.FORMAT,
        "version": ros_program.VERSION,
        "arm": "xarm",
        "draw_speed_m_s": 0.02,
        "page": {"kind": "constellation", "size_m": [0.128, 0.172], "clear_m": [0.090, 0.134]},
        "preparation": {"adapter": "smp-stipple/1"},
        "resources": [{
            "id": "r_smp",
            "pen_mode": "ride",
            "tool": {"id": "lutin-3rl-bugpin", "ink": "dip", "line_width_m": 0.0004,
                     "contact_reference": "tube_end", "stroke_mm": 3.5},
            "ink_id": "black",
            "slot": "cap_0",
            "dip": {"depth_m": 0.004, "dwell_s": 0.5, "standoff_m": 0.015, "speed_m_s": 0.04, "mm_per_dip": 40.0,
                    "above_ink_m": 0.005, "hover_m": 0.025, "wall_margin_m": 0.003},
        }],
        "ops": [
            {"id": "tc-0", "op": "tool_change", "resource_id": "r_smp", "initial": True},
            *ops,
        ],
    }


def test_poisson_follicles_and_per_dot_dip_schedule_validate_and_rehearse():
    dots = stipple.poisson_disk_follicles(radius_m=0.020, spacing_m=0.004, seed=7)
    assert len(dots) >= 20
    # Verify minimum spacing holds across all generated follicles
    pts = np.asarray(dots, float)
    dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(dists, float("inf"))
    assert float(dists.min()) >= 0.004 - 1e-6

    ops = stipple.schedule_stipple(dots, resource_id="r_smp", slot="cap_0", dots_per_dip=12)
    dips = [op for op in ops if op["op"] == "dip"]
    batches = [op for op in ops if op["op"] == "stipple"]
    assert len(dips) == len(batches) == (len(dots) + 11) // 12
    assert sum(len(b["points_m"]) for b in batches) == len(dots)

    prog = _sample_program(ops)
    ros_program.validate_for_execution(prog)
    rehearsed = ros_program.rehearsal(prog, height_m=0.010)
    ros_program.validate_for_execution(rehearsed)
    assert [op["op"] for op in rehearsed["ops"] if op["op"] == "stipple"] == ["stipple"] * len(batches)


def test_plan_stipple_executes_fast_short_hops_on_curved_scalp_dome():
    motion = yaml.safe_load((REPO / "ros/tatbot_motion/config/motion.yaml").read_text())
    model = arm_model.for_arm("xarm", REPO)
    q_rest = np.asarray(model.rest, float)
    urdf = robot_description(REPO, arms=("xarm",), registrations={"xarm": np.eye(4)})
    kin = clik.Kinematics(urdf, "xarm")
    scene = collision.Scene.from_repo(REPO, arms=("xarm",), registrations={"xarm": np.eye(4)})
    prior = dome.DomePrior()
    base_from_head = np.eye(4, dtype=float)
    base_from_head[:3, 3] = [0.390, -0.014, -0.030]
    guard = collision.Guard(scene, {"xarm": q_rest}, obstacle_margin_m=0.010)
    guard.set_obstacles(prior.obstacles(base_from_head))

    crown = prior.patch_surface(base_from_head, dome.DomePatch("crown", 0.0, 0.0, 0.035))
    dots = stipple.poisson_disk_follicles(radius_m=0.015, spacing_m=0.006, seed=7)[:8]
    op = {"id": "smp-01", "op": "stipple", "points_m": dots, "dwell_s": 0.06, "hop_m": 0.003}
    hover_pen = plan.PenDown(plan.HOVER, 0.010, 0.0)

    traj = plan.plan_op(
        op,
        base_from_page=crown.base,
        q_seed=q_rest,
        kin=kin,
        motion=motion,
        speed_m_s=0.02,
        pen=hover_pen,
        surface=crown,
    )
    traj_1 = plan.plan_op(
        {**op, "points_m": dots[:1]},
        base_from_page=crown.base,
        q_seed=q_rest,
        kin=kin,
        motion=motion,
        speed_m_s=0.02,
        pen=hover_pen,
        surface=crown,
    )
    assert traj.info["stipple"] is True
    assert traj.info["dots"] == len(dots)
    assert guard.refusal("xarm", traj.q) is None
    # Batched short-hop planning is significantly faster than individual full-retract strokes,
    # even with separate zero-twist normal pull-out, in-air lateral hop, and normal plunge legs.
    marginal_s = (traj.t[-1] - traj_1.t[-1]) / (len(dots) - 1)
    assert marginal_s < 3.5, f"marginal dot time too slow: {marginal_s:.2f} s/dot"
    assert traj.t[-1] < traj_1.t[-1] * len(dots) * 0.75
    assert traj.axis is not None and traj.dq_dh is not None
    from tatbot_motion import trim

    trimmed = trim.compose(traj, trim.Trim(0.0005))
    assert abs(trimmed.info["trim"].end_m - 0.0005) < 1e-9
