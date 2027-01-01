"""Kiosk 3D scene telemetry model, deterministic mock stream, and UDP keypad bridge.

Schema: ``tatbot.kiosk-scene/1`` (display-only telemetry + gated ``TBK1`` key forwarding).
"""

from __future__ import annotations

import json
import math
import os
import socket
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from tatbot_mcp.scan_sites import is_practice, planned_sites
from tatbot_mcp.ui.splats import MockSplatSimulator, SplatRelay
from tatbot_mcp.ui.ultrasound import UltrasoundRelay, normalize_flow_mode
from tatbot_mcp.ui.ultrasound import mock_message as mock_ultrasound
from tatbot_mcp.ui.ultrasound import mock_status as mock_ultrasound_status

DrawingKey = Literal["up", "down", "reset", "dip", "fewer_dips", "enter", "redraw", "skip"]
SimMode = Literal["drawing", "depth_hold", "paused", "idle"]

DRAWING_KEYS: tuple[DrawingKey, ...] = ("up", "down", "reset", "dip", "fewer_dips", "enter", "redraw", "skip")
TRIM_STEP_M = 0.00025
TRIM_LIMIT_M = 0.004
SKIN_HOLD_M = -0.0025
KEYPAD_UDP_PORT = 7644


def _load_site_presets() -> dict[str, dict[str, Any]]:
    candidates: list[Path] = []
    if env_repo := os.environ.get("TATBOT_REPO"):
        candidates.append(Path(env_repo) / "config" / "body-sites.json")
    candidates.extend(parent / "config" / "body-sites.json" for parent in Path(__file__).resolve().parents)
    for path in candidates:
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            kiosk = raw.get("kiosk_sites") or {}
            return {
                site_id: {
                    "id": entry["id"],
                    "label": entry["label"],
                    "authority": entry["authority"],
                    "radius_m": float(entry["radius_m"]),
                    "poses": list(entry["poses"]),
                    "anchor": entry["anchor"],
                    "prior": entry["prior"],
                    "scan_only": bool(entry.get("scan_only")),
                }
                for site_id, entry in kiosk.items()
            }
    raise FileNotFoundError("cannot locate config/body-sites.json")


SITE_PRESETS: dict[str, dict[str, Any]] = _load_site_presets()
SITE_STATE_SCHEMA = "tatbot.kiosk-site/1"
SITE_STATE_FILE = "kiosk-site.json"
SITE_MANUAL_TTL_S = 4 * 3600.0


def _read_site_state(path: Path | None, now_unix_s: float | None) -> tuple[str, bool, str] | None:
    """The saved `(site_id, site_auto, place)`, or None if absent/invalid.

    A choice made by hand older than `SITE_MANUAL_TTL_S` goes back to `site_auto=True`, so a previous day's limb never
    overrides the live body tracker in the next session. A practice part stays: over one there is nobody to track.
    """
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        mtime = path.stat().st_mtime
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    site_id, place = data.get("site_id"), data.get("place")
    if not isinstance(site_id, str) or site_id not in SITE_PRESETS:
        return None
    if place not in planned_sites():
        place = site_id
    if is_practice(place):
        return site_id, False, place
    site_auto = bool(data.get("site_auto", True))
    if not site_auto:
        now_s = time.time() if now_unix_s is None else float(now_unix_s)
        updated = data.get("updated_unix_s")
        stamp = float(updated) if isinstance(updated, (int, float)) and math.isfinite(updated) else mtime
        if now_s - stamp > SITE_MANUAL_TTL_S:
            site_auto = True
    return site_id, site_auto, site_id if site_auto else place


def load_site_state(path: Path | None, *, now_unix_s: float | None = None) -> tuple[str, bool] | None:
    """The body site a drawing is laid out for, and whether the camera chooses it."""
    kept = _read_site_state(path, now_unix_s)
    return None if kept is None else kept[:2]


def load_place(path: Path | None, *, now_unix_s: float | None = None) -> str | None:
    """The place the screen shows: that site, a silicone copy of it, or one with no body here ("block", "belly")."""
    kept = _read_site_state(path, now_unix_s)
    return None if kept is None else kept[2]


def save_site_state(
    path: Path | None, site_id: str, site_auto: bool, *, place: str | None = None, now_unix_s: float | None = None,
) -> None:
    """Atomically persist the choice so station restarts keep it."""
    if path is None or site_id not in SITE_PRESETS:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        now_s = time.time() if now_unix_s is None else float(now_unix_s)
        payload = {
            "schema": SITE_STATE_SCHEMA,
            "site_id": site_id,
            "site_auto": bool(site_auto),
            "place": place or site_id,
            "updated_unix_s": round(now_s, 3),
        }
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        return


VISITOR_STATE_SCHEMA = "tatbot.kiosk-visitor/1"
VISITOR_STATE_FILE = "kiosk-visitor.json"


def save_visitor_reset(path: Path | None, *, now_unix_s: float | None = None) -> None:
    """Mark the kiosk's chat cleared: a new visitor, or a fresh start. A task that ended before it is the last
    visitor's: the robot state leaves it out and a resume does not reach back to it."""
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        stamp = time.time() if now_unix_s is None else float(now_unix_s)
        tmp.write_text(json.dumps({"schema": VISITOR_STATE_SCHEMA, "reset_unix_s": stamp}) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        return


def load_visitor_reset(path: Path | None) -> float | None:
    """When the kiosk's chat was last cleared (unix s), or None."""
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return float(data["reset_unix_s"]) if data.get("schema") == VISITOR_STATE_SCHEMA else None
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        return None


CONSTELLATION_STATE_SCHEMA = "tatbot.kiosk-constellation/1"
CONSTELLATION_STATE_FILE = "kiosk-constellation.json"


def save_constellation_state(path: Path | None, site: str | None, patches: list[list[int]] | None,
                             ends: list[int] | None, *, fresh: bool = True) -> None:
    """Keep the stickers the kiosk's constellation tool last reported enrolled for `site` (the 3D view shows the
    others faint), or drop the file when nothing is enrolled. Its `updated` stamp makes the view flash them: a
    `fresh` enroll or measure always writes one, a status only when what it reports differs from what is kept."""
    if path is None:
        return
    try:
        if not site or not patches:
            path.unlink(missing_ok=True)
            return
        ids, end_ids = sorted({int(m) for p in patches for m in p}), sorted(int(m) for m in ends or ())
        kept = load_constellation_state(path, site)
        if not fresh and kept is not None and kept["ids"] == ids and kept["ends"] == end_ids:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        payload = {"schema": CONSTELLATION_STATE_SCHEMA, "site": site, "ids": ids, "ends": end_ids,
                   "updated": round(time.time(), 3)}
        tmp.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError):
        return


def load_constellation_state(path: Path | None, site: str | None) -> dict[str, Any] | None:
    """`{"ids": [...], "ends": [...], "updated": unix s}` enrolled for `site`, or None when the file names none or
    another site."""
    if path is None or not site:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema") != CONSTELLATION_STATE_SCHEMA or data.get("site") != site:
            return None
        return {"ids": [int(m) for m in data.get("ids") or ()], "ends": [int(m) for m in data.get("ends") or ()],
                "updated": float(data.get("updated") or 0.0)}
    except (OSError, TypeError, ValueError):
        return None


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
    place: str | None = None      # the place chosen, where it is not the body site itself
    ultrasound_on: bool = False   # a loaded ultrasound surface task turns the mock probe picture on
    ultrasound_mode: str = "b"    # mock imaging mode: b, colour, or power
    ultrasound: UltrasoundRelay = field(default_factory=UltrasoundRelay, init=False)
    splats: SplatRelay = field(default_factory=SplatRelay, init=False)
    _mock_splats: MockSplatSimulator = field(default_factory=MockSplatSimulator, init=False)

    def __post_init__(self) -> None:
        self._stroke_lengths = [_polyline_length(s["points_m"]) for s in self.strokes]
        if self.strokes:
            self._tip_xy = tuple(self.strokes[self._op_index]["points_m"][0])  # type: ignore[assignment]

    @property
    def stream_interval_s(self) -> float:
        return 0.066 if self.sim_mode != "idle" else 0.35

    @property
    def place_id(self) -> str:
        return self.place or self.site_id

    def _preset(self) -> dict[str, Any]:
        return SITE_PRESETS.get(self.site_id, SITE_PRESETS["forearm:left"])

    def plan_payload(self) -> dict[str, Any]:
        from tatbot_mcp.ui import places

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
            "site_auto": False,
            **places.for_plan(self.place_id),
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

    def page_from_limb(self) -> list[list[float]]:
        """The practice limb's frame in the page: its x runs down the page, from the wrist's stickers to the elbow's."""
        return [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    def limb_status(self) -> dict[str, Any] | None:
        """The practice arm as the limb watch would report it, measured: the stickers at the page's two ends."""
        if not self.site_id.startswith("forearm"):
            return None
        tags = {int(t["id"]): t["corners_m"] for t in _build_border_fiducials(
            self.width_m, self.height_m, float(self._preset()["radius_m"]))}
        patches = [[10, 11, 12], [14, 15, 16]]
        layout = {str(m): [[-c[1], c[0], c[2]] for c in tags[m]] for patch in patches for m in patch}
        return {"site": self.site_id, "state": "ready", "note": "", "stickers": sorted(tags), "patches": patches,
                "ends": [11, 15], "layout": layout, "lies_deg": -90.0, "changed": 1.0}

    def clear_splats(self) -> dict[str, Any]:
        self._mock_splats.reset()
        self.splats.clear()
        return {"ok": True}

    def set_ultrasound_mode(self, mode: str) -> str:
        """Switch the mock picture among B-mode, colour flow and power. Emits at once while the probe is on."""
        mode = normalize_flow_mode(mode)
        self.ultrasound_mode = mode
        if self.ultrasound_on:
            tx, ty = self._tip_xy
            radius = float(self._preset()["radius_m"])
            surf_z = patch_height(tx, ty, radius)
            now = time.time()
            self.ultrasound.put_picture(mock_ultrasound([tx, ty], surf_z, now, mode=mode))
            self.ultrasound.put_status(mock_ultrasound_status(now, mode=mode))
        return mode

    def set_demo(self, *, site_id: str | None = None, sim_mode: str | None = None) -> dict[str, Any]:
        from tatbot_mcp.ui import places

        changed_plan = False
        if site_id and places.is_place(site_id) and site_id != self.place_id:
            self.site_id, self.place = places.body_site(site_id, self.site_id) or self.site_id, site_id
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
        if self.sim_mode == "idle" or key in ("redraw", "skip"):   # the mock never asks that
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
        if self.ultrasound_on:
            mode = self.ultrasound_mode
            self.ultrasound.put_picture(mock_ultrasound([tx, ty], surf_z, time.time(), mode=mode))
            if time.time() - (self.ultrasound.status or {}).get("stamp_s", 0.0) >= 1.0:   # once a second, as live
                self.ultrasound.put_status(mock_ultrasound_status(time.time(), mode=mode))
        if splat_blob := self._mock_splats.step((tx, ty), radius, time.time()):
            self.splats.put_raw(splat_blob)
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
            "limb": self.limb_status(),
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
