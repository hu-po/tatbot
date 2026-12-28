"""Run-level pace presets (strict | balanced | fast) for ArmExecutor.

A pace preset adjusts non-interlock motion and per-stroke sensing parameters while leaving every safety interlock
(e-stop, collision guard, depth bound, sticker guard, snag guard) intact. Default (`None` or `'strict'`) leaves
stack.yaml and motion.yaml untouched. Stroke drawing speed is only lifted for non-needle (`press`) tools.
"""
from __future__ import annotations

import copy
import math

PACE_MODES = ("fast", "balanced", "strict")


def _resource_pen_mode(resource: dict) -> str | None:
    """Authoritative execution pen mode for a resource (`pen_mode` when set, else legacy nested `pen.mode`)."""
    mode = resource.get("pen_mode")
    return mode if mode is not None else (resource.get("pen") or {}).get("mode")


def _boost_press_strokes(program: dict, min_speed_m_s: float, max_speed_m_s: float) -> dict:
    """Return a copy of `program` with non-needle (`press`/`hover`) stroke speeds raised to `min_speed_m_s`."""
    resources = program.get("resources") or ()
    non_needle = {r["id"] for r in resources if _resource_pen_mode(r) in ("press", "hover")}
    if not non_needle:
        return program
    target = min(float(min_speed_m_s), float(max_speed_m_s))
    base_speed = float(program.get("draw_speed_m_s") or 0.0)
    ops = []
    changed = False
    for op in program.get("ops") or ():
        rid = op.get("resource_id") or op.get("resource")
        if op.get("op") == "stroke" and rid in non_needle:
            cur = float(op.get("speed_m_s") or base_speed)
            if cur < target:
                ops.append({**op, "speed_m_s": target})
                changed = True
                continue
        ops.append(op)
    out = {**program, "ops": ops} if changed else dict(program)
    if resources and len(non_needle) == len(resources) and base_speed < target:
        out["draw_speed_m_s"] = target
        changed = True
    return out if changed else program


def _apply_decisive_sensing(page: dict, track: dict, surface: dict, rigid: dict, *,
                            replan_m: float, all_non_needle: bool) -> None:
    """Relax non-interlock sensing/retract thresholds so natural forearm twist and brief arm-occlusion
    spikes do not cause timid false retracts, while real limb pull-outs still stop."""
    page["heading_step_deg"] = 45.0
    page["heading_lean_rad"] = 0.0
    if all_non_needle:
        page["allow_surface_extrapolation"] = True
    page.setdefault("locate", {})["cameras"] = []
    height = page.setdefault("height", {})
    height["gauge_spread_m"] = max(float(height.get("gauge_spread_m", 0.0005)),
                                   0.0018 if all_non_needle else 0.0010)
    if all_non_needle:
        height["hold_high_accept_m"] = max(float(height.get("hold_high_accept_m") or 0.0), 0.030)
    track["look_m"] = 0.0
    if track.get("lift_reading") not in (False, "never"):
        track["lift_reading"] = "adaptive"
    track["stop_m"] = max(float(track.get("stop_m", 0.006)), 0.025)
    track["hover_every_s"] = max(float(track.get("hover_every_s", 30.0)), 60.0)
    if all_non_needle:
        track["hover_stop"] = False
    track["skip_second_view_on_skin"] = True
    track["skip_gauge_seed"] = True
    track["replan_m"] = max(float(track.get("replan_m", 0.0005)), replan_m)
    watch = track.setdefault("watch", {})
    watch["off_m"] = max(float(watch.get("off_m", 0.007)), 0.025)
    watch["rise_m"] = max(float(watch.get("rise_m", 0.0025)), 0.025)
    watch["total_m"] = max(float(watch.get("total_m", 0.020)), 0.040)
    rigid["hover_frames"] = 1
    rigid["skin_stop_m"] = max(float(rigid.get("skin_stop_m", 0.0025)), 0.006)
    rigid["skin_stop_under_m"] = max(float(rigid.get("skin_stop_under_m", 0.0025)), 0.006)
    if all_non_needle:
        rigid["skin_stop_frames"] = max(int(rigid.get("skin_stop_frames", 1)), 2)
        # A pen that is no needle goes up with skin that reads over the field instead of pressing into it.
        rigid["skin_follow_m"] = float(rigid.get("skin_follow_m") or 0.001)
        away = track.get("away")
        if isinstance(away, dict) and float(away.get("retreat_s") or 0.0) > 0.0:
            away["retreat_s"] = max(float(away["retreat_s"]), 6.0)
    surface["source_replan_m"] = max(float(surface.get("source_replan_m", 0.0005)), replan_m)
    surface["warmup_holds"] = min(int(surface.get("warmup_holds", 4)), 4)
    if all_non_needle:
        # 10.0 avoids sparse-patch cliff fits without flattening ~25-40 deg forearm/curved flanks
        # (100.0 smoothed a 27 deg forearm hold by -0.58 mm residual / 0.82 mm patch RMS vs. +0.09 / 0.28 at 10.0).
        surface["min_stiffness"] = max(float(surface.get("min_stiffness") or 0.0), 10.0)
    constellation = page.setdefault("constellation", {})
    constellation["wait_for_entry_s"] = max(float(constellation.get("wait_for_entry_s", 0.0)), 300.0)
    constellation["peel_sigma_gate"] = max(float(constellation.get("peel_sigma_gate", 4.0)), 8.0)


def _apply_marker_hops(app: dict, corners: dict, joint: dict, *, all_non_needle: bool) -> None:
    """Eliminate multi-second needle touchdown/lift ramps for non-needle marker tools."""
    if not all_non_needle:
        return
    joint["pen_down_rad_s"] = max(float(joint.get("pen_down_rad_s", 0.375)), 0.55)
    corners["velocity_change_m_s2"] = max(float(corners.get("velocity_change_m_s2", 0.050)), 0.080)
    corners["touchdown_m_s2"] = max(float(corners.get("touchdown_m_s2", 0.003)), 0.100)
    corners["s_curve_s"] = min(float(corners.get("s_curve_s", 0.2)), 0.08)
    app["standoff_m"] = min(float(app.get("standoff_m", 0.010)), 0.008)
    app["final_m"] = min(float(app.get("final_m", 0.0075)), 0.002)
    app["final_m_s"] = max(float(app.get("final_m_s", 0.003)), 0.030)
    app["lift_first_m"] = min(float(app.get("lift_first_m", 0.003)), 0.001)
    app["descend_m_s"] = max(float(app.get("descend_m_s", 0.030)), 0.090)
    app["lift_m_s"] = max(float(app.get("lift_m_s", 0.030)), 0.090)
    app["omega_max_rad_s"] = max(float(app.get("omega_max_rad_s", 0.5)), 1.0)
    app["angular_accel_rad_s2"] = max(float(app.get("angular_accel_rad_s2", 0.5)), 1.0)


def apply(stack: dict, motion: dict, program: dict, pace: str | None) -> tuple[dict, dict, dict, float | None]:
    """Return `(stack_out, motion_out, program_out, hold_step_m)` for `pace` (`None` or `'strict'` is a no-op)."""
    if not pace or pace == "strict":
        return stack, motion, program, None
    if pace not in PACE_MODES:
        raise ValueError(f"draw_pace must be one of {', '.join(PACE_MODES)}; got {pace!r}")

    st = copy.deepcopy(stack)
    mo = copy.deepcopy(motion)
    tip = mo.setdefault("tip_speed", {})
    joint = mo.setdefault("joint_speed", {})
    corners = mo.setdefault("corners", {})
    app = mo.setdefault("approach", {})
    touch = mo.setdefault("touch", {})
    draw = mo.setdefault("draw", {})
    fly = draw.setdefault("fly", {})
    press = mo.setdefault("pen", {}).setdefault("press", {})
    page = st.setdefault("page", {})
    track = page.setdefault("track", {})
    surface = page.setdefault("surface", {})
    rigid = surface.setdefault("rigid", {})
    all_non_needle = bool(program.get("resources")) and all(
        _resource_pen_mode(r) in ("press", "hover") for r in program["resources"]
    )

    if pace == "balanced":
        tip["pen_down_max_m_s"] = max(float(tip.get("pen_down_max_m_s", 0.020)), 0.020)
        tip["pen_up_max_m_s"] = max(float(tip.get("pen_up_max_m_s", 0.120)), 0.160)
        corners["pen_up_m_s2"] = max(float(corners.get("pen_up_m_s2", 0.100)), 0.160)
        press["settle_s"] = min(float(press.get("settle_s", 1.0)), 0.15)
        touch["settle_s"] = min(float(touch.get("settle_s", 0.5)), 0.10)
        app["final_m_s"] = max(float(app.get("final_m_s", 0.003)), 0.010)
        app["descend_m_s"] = max(float(app.get("descend_m_s", 0.030)), 0.065)
        app["lift_m_s"] = max(float(app.get("lift_m_s", 0.030)), 0.065)
        fly["ease_s"] = min(float(fly.get("ease_s", 1.0)), 0.20)
        draw["ease_s"] = min(float(draw.get("ease_s", 0.5)), 0.20)
        _apply_marker_hops(app, corners, joint, all_non_needle=all_non_needle)
        _apply_decisive_sensing(page, track, surface, rigid, replan_m=0.004, all_non_needle=all_non_needle)
        prog = _boost_press_strokes(program, 0.0045, tip["pen_down_max_m_s"])
        return st, mo, prog, 0.025

    # pace == "fast"
    tip["pen_down_max_m_s"] = max(float(tip.get("pen_down_max_m_s", 0.020)), 0.025)
    tip["pen_up_max_m_s"] = max(float(tip.get("pen_up_max_m_s", 0.120)), 0.180)
    corners["pen_up_m_s2"] = max(float(corners.get("pen_up_m_s2", 0.100)), 0.180)
    press["settle_s"] = min(float(press.get("settle_s", 1.0)), 0.10)
    touch["settle_s"] = min(float(touch.get("settle_s", 0.5)), 0.10)
    app["final_m_s"] = max(float(app.get("final_m_s", 0.003)), 0.012)
    app["descend_m_s"] = max(float(app.get("descend_m_s", 0.030)), 0.075)
    app["lift_m_s"] = max(float(app.get("lift_m_s", 0.030)), 0.075)
    fly["ease_s"] = min(float(fly.get("ease_s", 1.0)), 0.15)
    draw["ease_s"] = min(float(draw.get("ease_s", 0.5)), 0.15)
    _apply_marker_hops(app, corners, joint, all_non_needle=all_non_needle)
    _apply_decisive_sensing(page, track, surface, rigid, replan_m=0.005, all_non_needle=all_non_needle)
    prog = _boost_press_strokes(program, 0.006, tip["pen_down_max_m_s"])
    return st, mo, prog, 0.025


def executor_overrides(pace: str | None) -> dict[str, float]:
    """Optional ArmExecutor class-attribute overrides for `pace` (empty for strict/None)."""
    if pace not in ("fast", "balanced"):
        return {}
    return {
        "SKIN_TILT_RAD": math.radians(35.0),
        "MOVED_RAD": math.radians(18.0),
        "HOLD_HEIGHT_M": 0.004,
        "MOVED_SPREAD_M": 0.0025,
        "WATCH_RISE_M": 0.020,
        "HOLD_SHARE_M": 0.035,
        "HOLD_OVERLAP_TILT_RAD": math.radians(15.0),
        "MOVED_SKIN_M": 0.012,
        "UNREAD_STOP": 8,
    }


def skin_tilt_rad(pace: str | None) -> float | None:
    """Optional SKIN_TILT_RAD override for `pace` (None keeps the executor's 20 deg tattooing default)."""
    return executor_overrides(pace).get("SKIN_TILT_RAD")
