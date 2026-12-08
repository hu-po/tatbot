"""Kiosk 3D scene telemetry model, deterministic mock stream, and UDP keypad bridge.

Schema: ``tatbot.kiosk-scene/1`` (display-only telemetry + gated ``TBK1`` key forwarding).
"""

from __future__ import annotations

import math
import socket
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

DrawingKey = Literal["up", "down", "reset", "dip", "fewer_dips", "enter"]
SimMode = Literal["drawing", "depth_hold", "paused", "idle"]

DRAWING_KEYS: tuple[DrawingKey, ...] = ("up", "down", "reset", "dip", "fewer_dips", "enter")
TRIM_STEP_M = 0.00025
TRIM_LIMIT_M = 0.004
SKIN_HOLD_M = -0.0025
KEYPAD_UDP_PORT = 7644

SITE_PRESETS: dict[str, dict[str, Any]] = {
    "scalp": {
        "id": "scalp",
        "label": "Scalp (Cranial)",
        "authority": "prior_only",
        "radius_m": 0.088,
        "pose_id": "reclined-seated",
        "anchor": {"face": 2387, "barycentric": [1 / 3, 1 / 3, 1 / 3], "rotation_rad": 0.0},
        "prior": {
            "backing": "bone",
            "bone_depth_mm": 6.2,
            "dermis_mm": 1.6,
            "fat_mm": 2.4,
            "nerve_corridor": False,
            "nerve_offset_x_mm": 0.0,
            "nerve_depth_mm": None,
        },
    },
    "forearm:left": {
        "id": "forearm:left",
        "label": "Left Forearm",
        "authority": "prior_only",
        "radius_m": 0.048,
        "pose_id": "reclined-left-arm-supported",
        "anchor": {"face": 7753, "barycentric": [1 / 3, 1 / 3, 1 / 3], "rotation_rad": 0.0},
        "prior": {
            "backing": "muscle",
            "bone_depth_mm": 15.5,
            "dermis_mm": 1.8,
            "fat_mm": 4.2,
            "nerve_corridor": True,
            "nerve_offset_x_mm": 12.0,
            "nerve_depth_mm": 4.6,
        },
    },
    "forearm:right": {
        "id": "forearm:right",
        "label": "Right Forearm",
        "authority": "prior_only",
        "radius_m": 0.048,
        "pose_id": "reclined-right-arm-supported",
        "anchor": {"face": 25804, "barycentric": [1 / 3, 1 / 3, 1 / 3], "rotation_rad": 0.0},
        "prior": {
            "backing": "muscle",
            "bone_depth_mm": 15.5,
            "dermis_mm": 1.8,
            "fat_mm": 4.2,
            "nerve_corridor": True,
            "nerve_offset_x_mm": -12.0,
            "nerve_depth_mm": 4.6,
        },
    },
    "wrist:left": {
        "id": "wrist:left",
        "label": "Left Wrist (Shallow Bone / Nerve)",
        "authority": "prior_only",
        "radius_m": 0.034,
        "pose_id": "reclined-left-arm-supported",
        "anchor": {"face": 8729, "barycentric": [1 / 3, 1 / 3, 1 / 3], "rotation_rad": 0.0},
        "prior": {
            "backing": "tendon",
            "bone_depth_mm": 9.8,
            "dermis_mm": 1.4,
            "fat_mm": 2.1,
            "nerve_corridor": True,
            "nerve_offset_x_mm": -6.0,
            "nerve_depth_mm": 3.1,
        },
    },
    "bicep:left": {
        "id": "bicep:left",
        "label": "Left Outer Bicep",
        "authority": "prior_only",
        "radius_m": 0.062,
        "pose_id": "reclined-left-arm-supported",
        "anchor": {"face": 6381, "barycentric": [1 / 3, 1 / 3, 1 / 3], "rotation_rad": 0.0},
        "prior": {
            "backing": "muscle",
            "bone_depth_mm": 21.0,
            "dermis_mm": 2.0,
            "fat_mm": 5.5,
            "nerve_corridor": False,
            "nerve_offset_x_mm": 0.0,
            "nerve_depth_mm": None,
        },
    },
    "calf:right": {
        "id": "calf:right",
        "label": "Right Calf",
        "authority": "prior_only",
        "radius_m": 0.066,
        "pose_id": "standing-neutral",
        "anchor": {"face": 28209, "barycentric": [1 / 3, 1 / 3, 1 / 3], "rotation_rad": 0.0},
        "prior": {
            "backing": "muscle",
            "bone_depth_mm": 22.5,
            "dermis_mm": 2.1,
            "fat_mm": 5.2,
            "nerve_corridor": True,
            "nerve_offset_x_mm": 9.0,
            "nerve_depth_mm": 5.0,
        },
    },
}


def patch_height(x_m: float, y_m: float, radius_m: float) -> float:
    """Cylindrical skin curvature along X with slight organic taper along Y."""
    if radius_m <= 0.0:
        return 0.0
    clamped_x = max(-radius_m * 0.85, min(radius_m * 0.85, x_m))
    arch = math.sqrt(radius_m * radius_m - clamped_x * clamped_x) - radius_m
    taper = -0.00055 * (y_m / 0.04) ** 2
    return arch + taper


def _sample_surface_grid(width_m: float, height_m: float, radius_m: float, nx: int = 21, ny: int = 21) -> list[float]:
    heights: list[float] = []
    for iy in range(ny):
        y = -height_m / 2 + (height_m * iy / (ny - 1))
        for ix in range(nx):
            x = -width_m / 2 + (width_m * ix / (nx - 1))
            heights.append(round(patch_height(x, y, radius_m), 6))
    return heights


def _build_demo_strokes() -> list[dict[str, Any]]:
    """Build clean procedure-agnostic local skin-interaction passes in page metres."""
    neutral = [210, 224, 240]
    strokes: list[dict[str, Any]] = []
    # Smooth curved boustrophedon / contour scan passes across the active clear window.
    rows = [-0.022, -0.015, -0.008, -0.001, 0.006, 0.013, 0.020, 0.025]
    for idx, y0 in enumerate(rows):
        n = 28
        reverse = idx % 2 == 1
        pts: list[list[float]] = []
        for i in range(n):
            u = i / (n - 1)
            x = (0.022 - 0.044 * u) if reverse else (-0.022 + 0.044 * u)
            y = y0 + 0.0022 * math.sin(x * 95.0 + idx * 0.6)
            pts.append([round(x, 5), round(y, 5)])
        strokes.append({
            "op_id": f"p{idx + 1:04d}",
            "kind": "stroke",
            "ink_id": "pass",
            "rgb": neutral,
            "closed": False,
            "points_m": pts,
        })
    return strokes


def _build_border_fiducials(width_m: float, height_m: float, radius_m: float) -> list[dict[str, Any]]:
    """Eight AprilTag 36h11 markers framing the clear tattoo window along the patch perimeter."""
    tag_size = 0.011
    half = tag_size / 2
    ox = width_m / 2 - 0.0075
    oy = height_m / 2 - 0.0075
    centers = [
        (10, -ox, oy), (11, 0.0, oy), (12, ox, oy),
        (13, ox, 0.0), (14, ox, -oy), (15, 0.0, -oy),
        (16, -ox, -oy), (17, -ox, 0.0),
    ]
    markers: list[dict[str, Any]] = []
    for tag_id, cx, cy in centers:
        corners = [
            [round(cx - half, 5), round(cy + half, 5), round(patch_height(cx - half, cy + half, radius_m) + 0.00025, 5)],
            [round(cx + half, 5), round(cy + half, 5), round(patch_height(cx + half, cy + half, radius_m) + 0.00025, 5)],
            [round(cx + half, 5), round(cy - half, 5), round(patch_height(cx + half, cy - half, radius_m) + 0.00025, 5)],
            [round(cx - half, 5), round(cy - half, 5), round(patch_height(cx - half, cy - half, radius_m) + 0.00025, 5)],
        ]
        markers.append({
            "id": tag_id,
            "family": "tag36h11",
            "size_m": tag_size,
            "center_m": [round(cx, 5), round(cy, 5), round(patch_height(cx, cy, radius_m) + 0.00025, 5)],
            "corners_m": corners,
        })
    return markers


def _polyline_length(points: list[list[float]]) -> float:
    total = 0.0
    for a, b in zip(points[:-1], points[1:], strict=True):
        total += math.hypot(b[0] - a[0], b[1] - a[1])
    return total


def _point_at_arc(points: list[list[float]], arc_m: float) -> tuple[float, float]:
    if not points:
        return 0.0, 0.0
    rem = max(0.0, arc_m)
    for a, b in zip(points[:-1], points[1:], strict=True):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg > 1e-9 and rem <= seg:
            t = rem / seg
            return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        rem -= seg
    return points[-1][0], points[-1][1]


def _surface_normal(x_m: float, radius_m: float) -> list[float]:
    if radius_m <= 0.0:
        return [0.0, 0.0, 1.0]
    cx = max(-radius_m * 0.85, min(radius_m * 0.85, x_m))
    nz = math.sqrt(max(1e-6, radius_m * radius_m - cx * cx)) / radius_m
    nx = cx / radius_m
    return [round(nx, 4), 0.0, round(nz, 4)]


@dataclass
class MockSceneEngine:
    """Deterministic animated skin-patch telemetry generator for offline UI development and testing."""

    site_id: str = "forearm:left"
    design: str = "tatbot-emblem"
    sim_mode: SimMode = "drawing"
    width_m: float = 0.088
    height_m: float = 0.136
    clear_width_m: float = 0.062
    clear_height_m: float = 0.098
    trim_m: float = -0.00125
    dip_scale: float = 1.0
    depth_hold_idx: int = 1
    depth_hold_total: int = 5
    plan_version: int = 1
    strokes: list[dict[str, Any]] = field(default_factory=_build_demo_strokes)
    _stroke_lengths: list[float] = field(default_factory=list, init=False)
    _op_index: int = field(default=2, init=False)
    _arc_m: float = field(default=0.0, init=False)
    _phase: str = field(default="DRAW", init=False)
    _phase_t: float = field(default=0.0, init=False)
    _last_step_s: float = field(default_factory=time.monotonic, init=False)
    _started_s: float = field(default_factory=time.monotonic, init=False)
    _trail: deque[list[float]] = field(default_factory=lambda: deque(maxlen=96), init=False)
    _tip_xy: tuple[float, float] = field(default=(0.0, 0.0), init=False)
    _tip_z_off: float = field(default=-0.00125, init=False)
    _dip_requested: bool = field(default=False, init=False)
    _last_key_note: str = field(default="", init=False)
    _last_backend_draw_status: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self._stroke_lengths = [_polyline_length(s["points_m"]) for s in self.strokes]
        if self.strokes:
            self._tip_xy = tuple(self.strokes[self._op_index]["points_m"][0])  # type: ignore[assignment]

    @property
    def stream_interval_s(self) -> float:
        return 0.066 if self.sim_mode != "idle" else 0.35

    def _preset(self) -> dict[str, Any]:
        return SITE_PRESETS.get(self.site_id, SITE_PRESETS["forearm:left"])

    def plan_payload(self) -> dict[str, Any]:
        preset = self._preset()
        radius = float(preset["radius_m"])
        nx, ny = 21, 21
        return {
            "schema": "tatbot.kiosk-scene/1",
            "version": self.plan_version,
            "source": "mock",
            "run_id": f"mock-{self.design}",
            "design": self.design,
            "site": preset,
            "available_sites": [{"id": k, "label": v["label"]} for k, v in SITE_PRESETS.items()],
            "page": {
                "width_m": self.width_m,
                "height_m": self.height_m,
                "clear_width_m": self.clear_width_m,
                "clear_height_m": self.clear_height_m,
                "radius_m": radius,
                "grid_nx": nx,
                "grid_ny": ny,
                "heights_m": _sample_surface_grid(self.width_m, self.height_m, radius, nx, ny),
            },
            "strokes": self.strokes,
            "fiducials_nominal": _build_border_fiducials(self.width_m, self.height_m, radius),
        }

    def set_demo(self, *, site_id: str | None = None, sim_mode: str | None = None) -> dict[str, Any]:
        changed_plan = False
        if site_id and site_id in SITE_PRESETS and site_id != self.site_id:
            self.site_id = site_id
            self.plan_version += 1
            self._trail.clear()
            changed_plan = True
        if sim_mode in ("drawing", "depth_hold", "paused", "idle"):
            self.sim_mode = sim_mode  # type: ignore[assignment]
            self._phase_t = 0.0
            if sim_mode == "depth_hold":
                self.depth_hold_idx = 1
                self._phase = "DEPTH_HOLD"
            elif sim_mode == "paused":
                self._phase = "PAUSED"
            elif sim_mode == "idle":
                self._phase = "IDLE"
                self._trail.clear()
            else:
                self._phase = "DRAW"
        return {"ok": True, "site_id": self.site_id, "sim_mode": self.sim_mode, "plan_changed": changed_plan}

    def sync_live(self, live: dict[str, Any] | None) -> None:
        """Mirror explicit MCP draw transitions (start/cancel/complete) into the mock 3D scene."""
        if not isinstance(live, dict):
            return
        draw = live.get("active_draw")
        if not isinstance(draw, dict):
            return
        status = str(draw.get("status") or "")
        if not status or status == self._last_backend_draw_status:
            return
        self._last_backend_draw_status = status
        if draw.get("design"):
            self.design = str(draw["design"])
            self.plan_version += 1
        if status == "running":
            self.sim_mode = "drawing"
            self._phase = "DRAW"
            self._op_index = 0
            self._arc_m = 0.0
            self._trail.clear()
        elif status == "held":
            self.sim_mode = "paused"
            self._phase = "PAUSED"
        elif status in ("cancelled", "completed", "failed"):
            self.sim_mode = "idle"
            self._phase = "IDLE"

    def _effective_trim_m(self) -> float:
        return max(self.trim_m, SKIN_HOLD_M)

    def _can_accept_key(self, key: DrawingKey) -> bool:
        if self.sim_mode == "idle":
            return False
        if self.sim_mode == "paused":
            return key in ("enter", "reset", "up", "down")
        return True

    def apply_key(self, key: DrawingKey) -> dict[str, Any]:
        if not self._can_accept_key(key):
            return {"ok": False, "key": key, "message": "Controls are inactive while idle."}
        if key == "up":
            self.trim_m = round(min(TRIM_LIMIT_M, self.trim_m + TRIM_STEP_M), 5)
            self._last_key_note = f"z {self.trim_m * 1000:+.2f} mm"
        elif key == "down":
            self.trim_m = round(max(-TRIM_LIMIT_M, self.trim_m - TRIM_STEP_M), 5)
            self._last_key_note = f"z {self.trim_m * 1000:+.2f} mm"
        elif key == "reset":
            self.trim_m = 0.0
            self._last_key_note = "z offset reset"
        elif key == "dip":
            self._handle_dip_key()
        elif key == "fewer_dips":
            self.dip_scale = round(max(0.5, self.dip_scale - 0.15), 2)
            self._last_key_note = f"cadence {self.dip_scale:.2f}x"
        elif key == "enter":
            self._handle_enter_key()
        return {"ok": True, "key": key, "message": self._last_key_note, "trim_mm": round(self.trim_m * 1000, 2)}

    def _handle_dip_key(self) -> None:
        if self.sim_mode == "depth_hold":
            if self.depth_hold_idx < self.depth_hold_total:
                self.depth_hold_idx += 1
                self._last_key_note = f"sample {self.depth_hold_idx - 1}/{self.depth_hold_total} recorded"
            else:
                self.sim_mode = "drawing"
                self._phase = "DRAW"
                self._last_key_note = "calibration samples complete"
            return
        self._dip_requested = True
        self.dip_scale = round(min(2.0, self.dip_scale + 0.15), 2)
        self._last_key_note = f"cadence {self.dip_scale:.2f}x"

    def _handle_enter_key(self) -> None:
        if self.sim_mode in ("paused", "depth_hold"):
            self.sim_mode = "drawing"
            self._phase = "DRAW"
            self._last_key_note = "resumed"
        else:
            self._last_key_note = "continue acknowledged"

    def step(self, now_s: float | None = None) -> dict[str, Any]:
        now = time.monotonic() if now_s is None else now_s
        dt = max(0.0, min(0.25, now - self._last_step_s))
        self._last_step_s = now
        self._advance_motion(dt)
        return self._build_frame(now)

    def _advance_motion(self, dt: float) -> None:
        if self.sim_mode == "idle":
            self._phase = "IDLE"
            self._tip_xy = (0.0, 0.0)
            self._tip_z_off = 0.032
            return
        if self.sim_mode == "paused":
            self._phase = "PAUSED"
            self._tip_z_off = 0.018
            return
        if self.sim_mode == "depth_hold":
            self._phase = "DEPTH_HOLD"
            hold_pts = [(0.0, 0.0), (-0.018, 0.018), (0.018, 0.018), (0.018, -0.018), (-0.018, -0.018)]
            self._tip_xy = hold_pts[(self.depth_hold_idx - 1) % len(hold_pts)]
            self._tip_z_off = self._effective_trim_m()
            return
        self._advance_drawing_cycle(dt)

    def _advance_drawing_cycle(self, dt: float) -> None:
        stroke = self.strokes[self._op_index]
        length = max(1e-4, self._stroke_lengths[self._op_index])
        self._phase_t += dt
        if self._phase == "DRAW":
            speed_ms = 0.014
            self._arc_m += speed_ms * dt
            if self._arc_m >= length:
                self._arc_m = length
                self._phase = "RETRACT"
                self._phase_t = 0.0
            self._tip_xy = _point_at_arc(stroke["points_m"], self._arc_m)
            self._tip_z_off = self._effective_trim_m()
        elif self._phase == "RETRACT":
            t = min(1.0, self._phase_t / 0.55)
            self._tip_z_off = self._effective_trim_m() * (1.0 - t) + 0.016 * t
            if t >= 1.0:
                self._op_index = (self._op_index + 1) % len(self.strokes)
                self._arc_m = 0.0
                self._phase = "DIP" if self._dip_requested else "TRAVEL"
                self._dip_requested = False
                self._phase_t = 0.0
        elif self._phase == "DIP":
            t = min(1.0, self._phase_t / 1.1)
            self._tip_xy = (0.038 * math.sin(t * math.pi), 0.036 * math.sin(t * math.pi))
            self._tip_z_off = 0.022 + 0.012 * math.sin(t * math.pi)
            if t >= 1.0:
                self._phase = "TRAVEL"
                self._phase_t = 0.0
        elif self._phase == "TRAVEL":
            target = self.strokes[self._op_index]["points_m"][0]
            t = min(1.0, self._phase_t / 0.75)
            self._tip_xy = (
                self._tip_xy[0] + (target[0] - self._tip_xy[0]) * min(1.0, dt * 6.5),
                self._tip_xy[1] + (target[1] - self._tip_xy[1]) * min(1.0, dt * 6.5),
            )
            self._tip_z_off = 0.016
            if t >= 1.0:
                self._tip_xy = (target[0], target[1])
                self._phase = "APPROACH"
                self._phase_t = 0.0
        else:  # APPROACH
            t = min(1.0, self._phase_t / 0.45)
            self._tip_z_off = 0.016 * (1.0 - t) + self._effective_trim_m() * t
            if t >= 1.0:
                self._phase = "DRAW"
                self._phase_t = 0.0

    def _build_frame(self, now: float) -> dict[str, Any]:
        preset = self._preset()
        radius = float(preset["radius_m"])
        tx, ty = self._tip_xy
        surf_z = patch_height(tx, ty, radius)
        tip_z = surf_z + self._tip_z_off
        contact = self._phase in ("DRAW", "DEPTH_HOLD")
        if self.sim_mode != "idle":
            self._trail.append([round(tx, 5), round(ty, 5), round(tip_z, 5), 1 if contact else 0])
        fiducials = self._live_fiducials(now, tx, ty, radius)
        used_m = self._effective_trim_m()
        held_trim = used_m > self.trim_m + 1e-5
        active_stroke = self.strokes[self._op_index]
        can_adjust = self.sim_mode in ("drawing", "depth_hold", "paused")
        return {
            "schema": "tatbot.kiosk-scene/1",
            "plan_version": self.plan_version,
            "source": "mock",
            "sim_mode": self.sim_mode,
            "t_s": round(now - self._started_s, 3),
            "phase": self._phase,
            "op_index": self._op_index,
            "op_total": len(self.strokes),
            "active_op_id": active_stroke["op_id"],
            "active_ink": active_stroke["ink_id"],
            "arc_m": round(self._arc_m, 5),
            "done_ops": [s["op_id"] for s in self.strokes[: self._op_index]],
            "tcp": {
                "pos_m": [round(tx, 5), round(ty, 5), round(tip_z, 5)],
                "surface_z_m": round(surf_z, 5),
                "normal": _surface_normal(tx, radius),
                "contact": contact,
                "depth_mm": round(-self._tip_z_off * 1000.0, 2),
                "speed_mms": 14.0 if self._phase == "DRAW" else (24.0 if self._phase == "TRAVEL" else 0.0),
            },
            "trail": list(self._trail),
            "fiducials": fiducials,
            "trim": {
                "m": self.trim_m,
                "used_m": used_m,
                "limit_m": TRIM_LIMIT_M,
                "held": held_trim,
                "hold": self.sim_mode == "depth_hold",
                "sample": [self.depth_hold_idx, self.depth_hold_total] if self.sim_mode == "depth_hold" else None,
                "dip_scale": self.dip_scale,
                "note": self._last_key_note,
            },
            "controls": {
                "active": can_adjust,
                "can_trim": can_adjust,
                "can_dip": self.sim_mode in ("drawing", "depth_hold"),
                "can_continue": self.sim_mode in ("paused", "depth_hold"),
                "can_reset": can_adjust and abs(self.trim_m) > 1e-6,
            },
        }

    def _live_fiducials(self, now: float, tx: float, ty: float, radius: float) -> list[dict[str, Any]]:
        nominal = _build_border_fiducials(self.width_m, self.height_m, radius)
        out: list[dict[str, Any]] = []
        for idx, tag in enumerate(nominal):
            cx, cy, _ = tag["center_m"]
            dist = math.hypot(tx - cx, ty - cy)
            # Simulate realistic wrist-shadow occlusion when tip approaches a marker, or occasional single-tag reject.
            if self.sim_mode != "idle" and dist < 0.029:
                status = "occluded"
                residual_mm = None
            elif idx == 4 and math.sin(now * 0.55) > 0.86:
                status = "rejected"
                residual_mm = 0.68
            else:
                status = "used"
                residual_mm = round(0.11 + 0.04 * abs(math.sin(now * 1.3 + idx)), 2)
            out.append({"id": tag["id"], "status": status, "residual_mm": residual_mm})
        return out


def send_udp_key(repo_root: Path | None, key: DrawingKey) -> dict[str, Any]:
    """Forward one ``TBK1 <key>`` UDP datagram to the ros node's keypad port (:7644)."""
    if key not in DRAWING_KEYS:
        return {"ok": False, "key": key, "message": f"Unknown drawing key: {key}"}
    dest_host = _resolve_ros_lan(repo_root)
    if not dest_host:
        return {"ok": False, "key": key, "message": "Cannot resolve ros node rig address from config/nodes.json."}
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(f"TBK1 {key}\n".encode("ascii"), (dest_host, KEYPAD_UDP_PORT))
        return {"ok": True, "key": key, "message": f"Sent {key} to keypad"}
    except OSError as exc:
        return {"ok": False, "key": key, "message": f"Keypad UDP send failed: {exc}"}


def _resolve_ros_lan(repo_root: Path | None) -> str | None:
    if repo_root is None:
        return None
    lib_dir = str(repo_root / "scripts" / "lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    try:
        from tatbot_cli import nodes  # type: ignore[import-not-found]

        nmap = nodes.load(repo_root)
        owner = nodes.require_role(nmap, "ros")
        lan = nmap.get(owner, {}).get("lan")
        return str(lan) if lan else None
    except Exception:
        return None
