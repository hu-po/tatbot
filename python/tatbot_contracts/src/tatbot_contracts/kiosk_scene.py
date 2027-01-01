"""Pure-data kiosk 3D telemetry payloads shared by ``ros/tatbot_rerun`` and ``tatbot_mcp``.

Schema: ``tatbot.kiosk-scene/1`` (display only; zero ROS, Rerun, or motion authority).
This module builds the JSON snapshots; the Rerun bridge publishes them on
``tatbot/display/kiosk/{plan,frame}``. The kiosk's page uses them for live
skin curvature, EE tip pose, recent and upcoming trajectory, and Z-offset trim,
without Rerun's gRPC buffer or a raw depth cloud.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from tatbot_contracts import body_sites
from tatbot_contracts import ros_scene as scene
from tatbot_contracts.ros_progress import FINISHED, last_events, op_status

SCHEMA = "tatbot.kiosk-scene/1"
PLAN_TOPIC = "tatbot/display/kiosk/plan"
FRAME_TOPIC = "tatbot/display/kiosk/frame"


def sample_page_grid(
    size_m: list[float] | tuple[float, float],
    clear_m: list[float] | tuple[float, float],
    surface: Any = None,
    *,
    nx: int = 21,
    ny: int = 21,
) -> dict[str, Any]:
    """Sample the active flat or curved ``PageSurface`` onto a regular page-local height grid."""
    w, h = float(size_m[0]), float(size_m[1])
    cw, ch = float(clear_m[0]), float(clear_m[1])
    xs = np.linspace(-w / 2.0, w / 2.0, nx)
    ys = np.linspace(-h / 2.0, h / 2.0, ny)
    gx, gy = np.meshgrid(xs, ys)
    pts_2d = np.column_stack([gx.ravel(), gy.ravel()])
    pts_3d = scene.page_local(pts_2d, surface, chart=False, within_fit=True)
    heights = [round(float(z), 6) for z in pts_3d[:, 2]]
    return {
        "width_m": round(w, 5),
        "height_m": round(h, 5),
        "clear_width_m": round(cw, 5),
        "clear_height_m": round(ch, 5),
        "radius_m": 0.0,
        "grid_nx": nx,
        "grid_ny": ny,
        "heights_m": heights,
    }


def _stroke_entries(run: Any) -> list[dict[str, Any]]:
    if run is None or not getattr(run, "planned", None):
        return []
    entries: list[dict[str, Any]] = []
    for op_id, pts in run.planned.items():
        on_page = run.on_page(pts)
        # Decimate dense polylines slightly so plan JSON stays compact (<20 KB).
        step = max(1, len(on_page) // 64)
        sampled = on_page[::step]
        if len(on_page) > 1 and not np.array_equal(sampled[-1], on_page[-1]):
            sampled = np.vstack([sampled, on_page[-1:]])
        rgb = list(run.colour(op_id)) if hasattr(run, "colour") else [210, 224, 240]
        entries.append({
            "op_id": str(op_id),
            "kind": "stroke",
            "ink_id": "pass",
            "rgb": [int(c) for c in rgb[:3]],
            "closed": False,
            "points_m": [[round(float(x), 5), round(float(y), 5)] for x, y in sampled],
        })
    return entries


def _site_hint(run: Any) -> str | None:
    """The site a run's program names, else the one its constellation profile suggests (a scalp's page has a forearm's)."""
    if run is None:
        return None
    named = body_sites.resolve_kiosk_site(getattr(run, "placement_site", None))
    if named:
        return named
    page_row = getattr(run, "page", None) or {}
    const_row = page_row.get("constellation") if isinstance(page_row, dict) else None
    const_cfg = getattr(run, "page_constellation", None) or {}
    tokens = " ".join(
        str(v or "").lower()
        for v in (
            (const_row or {}).get("profile") if isinstance(const_row, dict) else None,
            const_cfg.get("profile") if isinstance(const_cfg, dict) else None,
        )
    )
    return body_sites.resolve_kiosk_site(tokens)


def constellation_fiducials_nominal(run: Any) -> list[dict[str, Any]]:
    """Express a constellation run's reference sticker quads in page-local coordinates."""
    if run is None:
        return []
    page_row = getattr(run, "page", None) or {}
    const_row = page_row.get("constellation") if isinstance(page_row, dict) else None
    const_cfg = getattr(run, "page_constellation", None) or {}
    merged = {**(const_cfg if isinstance(const_cfg, dict) else {}), **(const_row if isinstance(const_row, dict) else {})}
    ref = merged.get("reference")
    corners_base = ref.get("corners_base") if isinstance(ref, dict) else None
    base_from_page = page_row.get("used") if isinstance(page_row, dict) else None
    if base_from_page is None:
        base_from_page = merged.get("frame")
    if not isinstance(corners_base, dict) or base_from_page is None:
        return []
    try:
        page_from_base = np.linalg.inv(np.asarray(base_from_page, float))
    except np.linalg.LinAlgError:
        return []
    sizes = merged.get("marker_sizes_m") if isinstance(merged.get("marker_sizes_m"), dict) else {}
    out: list[dict[str, Any]] = []
    for raw_id, raw_pts in sorted(corners_base.items(), key=lambda kv: (int(kv[0]) if str(kv[0]).isdigit() else 10**9, str(kv[0]))):
        try:
            tid = int(raw_id)
            pts = np.asarray(raw_pts, float)
        except (TypeError, ValueError):
            continue
        if pts.shape != (4, 3) or not np.all(np.isfinite(pts)):
            continue
        local = scene.transform(page_from_base, pts)
        center = local.mean(axis=0)
        size_m = float(sizes.get(str(tid), sizes.get(tid, 0.012)))
        out.append({
            "id": tid,
            "family": "tag36h11",
            "size_m": round(size_m, 5),
            "center_m": [round(float(v), 5) for v in center],
            "corners_m": [[round(float(v), 5) for v in pt] for pt in local],
        })
    return out


def _pose_rows(matrix) -> list[list[float]] | None:
    """A pose matrix as JSON rows, each component to 6 decimals."""
    if matrix is None:
        return None
    return [[round(float(v), 6) for v in row] for row in matrix.tolist()]


def build_plan_message(
    *,
    version: int,
    run: Any,
    drawing: bool,
    size_m: list[float] | tuple[float, float],
    clear_m: list[float] | tuple[float, float],
    surface: Any = None,
    world_from_page: np.ndarray | None = None,
    fiducials_nominal: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a ``tatbot/display/kiosk/plan`` snapshot from ``RerunBridge`` state."""
    run_id = run.run_dir.name if (run is not None and getattr(run, "run_dir", None)) else "idle"
    design = str(getattr(run, "design", "") or run_id)
    nominal = list(fiducials_nominal) if fiducials_nominal is not None else constellation_fiducials_nominal(run)
    msg: dict[str, Any] = {
        "schema": SCHEMA,
        "version": int(version),
        "source": "live",
        "run_id": run_id,
        "design": design,
        "world_from_page": _pose_rows(world_from_page),
        "page": sample_page_grid(size_m, clear_m, surface),
        "strokes": _stroke_entries(run) if drawing else [],
        "fiducials_nominal": nominal,
    }
    site_hint = _site_hint(run)
    if site_hint:
        msg["site_hint"] = site_hint
    return msg


def _tcp_in_page(
    world_from_tcp: np.ndarray | None,
    world_from_page: np.ndarray | None,
    surface: Any,
    phase: str,
    prev_pos: list[float] | None,
    dt_s: float,
) -> dict[str, Any] | None:
    if world_from_tcp is None or world_from_page is None:
        return None
    page_from_world = np.linalg.inv(np.asarray(world_from_page, float))
    page_from_tcp = page_from_world @ np.asarray(world_from_tcp, float)
    pos = page_from_tcp[:3, 3]
    # Tool approach shaft points opposite the needle's +Z tip direction (or upward +Z fallback).
    axis = -page_from_tcp[:3, 2]
    norm = float(np.linalg.norm(axis))
    normal = (axis / norm) if norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    if normal[2] < 0.0:
        normal = -normal
    surf_z = float(scene.page_local([[pos[0], pos[1]]], surface, chart=False, within_fit=True)[0, 2])
    depth_mm = (surf_z - float(pos[2])) * 1000.0
    speed_mms = 0.0
    if prev_pos is not None and dt_s > 1e-3:
        dist = math.dist((float(pos[0]), float(pos[1]), float(pos[2])), (prev_pos[0], prev_pos[1], prev_pos[2]))
        speed_mms = round(dist * 1000.0 / dt_s, 1)
    contact = phase in ("DRAW", "DEPTH_HOLD") or (phase != "IDLE" and depth_mm >= -0.15)
    return {
        "pos_m": [round(float(pos[0]), 5), round(float(pos[1]), 5), round(float(pos[2]), 5)],
        "surface_z_m": round(surf_z, 5),
        "normal": [round(float(normal[0]), 4), round(float(normal[1]), 4), round(float(normal[2]), 4)],
        "contact": bool(contact),
        "depth_mm": round(depth_mm, 2),
        "speed_mms": speed_mms,
    }


def _pending_stroke(run: Any, op_ids: list, done_ops: list[str]):
    """The stroke a non-stroke goal is between. The ledger knows a skip; a measured line does not,
    so the number of lines is not the index of the next stroke."""
    rows, arm = getattr(run, "rows", None), getattr(run, "arm", None)
    if rows is not None and arm:
        last = last_events(rows, arm)
        for op in op_ids:
            if (last.get(op) or {}).get("event") not in FINISHED:
                return op
        return op_ids[-1]
    if len(done_ops) < len(op_ids):
        return op_ids[len(done_ops)]
    return op_ids[-1]


def _stroke_index_and_done(run: Any, feedback: dict[str, Any] | None) -> tuple[int, int, str, list[str]]:
    if run is None or not getattr(run, "planned", None):
        return 0, 0, "", []
    op_ids = list(run.planned.keys())
    done_ops = [str(op) for op in getattr(run, "lines", {}) if op in run.planned]
    if feedback and feedback.get("op_id") in run.planned:
        active_op = str(feedback["op_id"])
    else:
        active_op = _pending_stroke(run, op_ids, done_ops)
    op_index = op_ids.index(active_op) if active_op in op_ids else 0
    return op_index, len(op_ids), active_op, done_ops


def _shown_phase(feedback, *, drawing: bool, hold: bool, latched: bool) -> str:
    """The phase the portrait shows. A latch wins, then a depth hold, then an arm that is not drawing. A run that has
    sent no stroke yet is on its way to the skin, not on it."""
    if latched:
        return "LATCHED"
    if hold:
        return "DEPTH_HOLD"
    if not drawing:
        return "IDLE"
    return str((feedback or {}).get("phase") or "TRAVEL")


def _sim_mode(phase: str, *, drawing: bool, hold: bool) -> str:
    """How the portrait labels the run. A depth hold keeps that label when a latch covers the phase."""
    if hold:
        return "depth_hold"
    if phase == "PAUSED":
        return "paused"
    return "drawing" if drawing else "idle"


def _pen_trim(trim) -> tuple[float, float, float, bool, list | None]:
    """(commanded metres, metres the stroke takes, limit, whether a depth hold waits, that hold's sample)."""
    commanded = float((trim or {}).get("m") or 0.0)
    taken = float((trim or {}).get("used_m") if (trim and trim.get("used_m") is not None) else commanded)
    limit = float((trim or {}).get("limit_m") or 0.004)
    sample = list(trim["sample"]) if (trim and trim.get("sample")) else None
    return commanded, taken, limit, bool((trim or {}).get("hold")), sample


def _asks_redraw(run: Any, feedback: dict[str, Any] | None) -> bool:
    """The arm waits over a stroke that was being drawn when the session ended: only `redraw` or `skip` answers that."""
    rows, op = getattr(run, "rows", None), (feedback or {}).get("op_id")
    return bool(rows) and op in getattr(run, "planned", {}) and op_status(rows, run.arm, op) == "sent"


def _frame_controls(*, phase: str, drawing: bool, hold: bool, latched: bool, trim_m: float, redraw: bool) -> dict[str, bool]:
    """Keys the portrait offers. A latch offers none; reset only while a trim is set."""
    can_adjust = not latched and (drawing or hold or phase == "PAUSED")
    return {
        "active": can_adjust,
        "can_trim": can_adjust,
        "can_dip": not latched and (drawing or hold),
        "can_continue": not latched and phase == "PAUSED" and not redraw,   # a depth hold is taken with the dip key
        "can_redraw": not latched and phase == "PAUSED" and redraw,
        "can_reset": can_adjust and abs(trim_m) > 1e-6,
    }


def build_frame_message(
    *,
    now_s: float,
    plan_version: int,
    run: Any,
    drawing: bool,
    feedback: dict[str, Any] | None,
    safety: dict[str, Any] | None,
    trim: dict[str, Any] | None,
    world_from_tcp: np.ndarray | None,
    world_from_page: np.ndarray | None,
    surface: Any,
    trail: list[list[float]],
    prev_tcp: list[float] | None = None,
    dt_s: float = 0.066,
) -> dict[str, Any]:
    """Build a ``tatbot/display/kiosk/frame`` telemetry frame in page-local coordinates."""
    trim_m, used_m, limit_m, hold, sample = _pen_trim(trim)
    latched = bool((safety or {}).get("latched"))
    phase = _shown_phase(feedback, drawing=drawing, hold=hold, latched=latched)
    op_index, op_total, active_op_id, done_ops = _stroke_index_and_done(run, feedback) if drawing else (0, 0, "", [])
    tcp = _tcp_in_page(world_from_tcp, world_from_page, surface, phase, prev_tcp, dt_s)
    return {
        "schema": SCHEMA,
        "plan_version": int(plan_version),
        "source": "live",
        "sim_mode": _sim_mode(phase, drawing=drawing, hold=hold),
        "t_s": round(float(now_s), 3),
        "phase": phase,
        "op_index": op_index,
        "op_total": op_total,
        "active_op_id": active_op_id,
        "active_ink": "pass",
        "arc_m": round(float((feedback or {}).get("arc_m") or 0.0), 5),
        "done_ops": done_ops,
        "world_from_page": _pose_rows(world_from_page),
        "tcp": tcp,
        "trail": trail[-80:],
        "trim": {
            "m": round(trim_m, 6),
            "used_m": round(used_m, 6),
            "limit_m": round(limit_m, 6),
            "held": used_m > trim_m + 5e-6,
            "hold": hold,
            "sample": sample,
            "dip_scale": 1.0,
            "note": "",
        },
        "controls": _frame_controls(phase=phase, drawing=drawing, hold=hold, latched=latched, trim_m=trim_m,
                                    redraw=_asks_redraw(run, feedback)),
        "safety": safety,
    }
