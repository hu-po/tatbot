"""Live Zenoh fleet-bus telemetry bridge for the operator kiosk 3D viewport.

Subscribes ONLY to lightweight JSON topics on ``tatbot-zenohd`` (never raw camera/depth
frames so the rig arm-controller LAN stays clear):
- ``tatbot/display/kiosk/plan`` & ``tatbot/display/kiosk/frame`` (from ``ros/tatbot_rerun``)
- ``tatbot/tracking/constellation/overhead`` (3D AprilTag corners from D555)
- ``tatbot/vision/d405/*/markers`` (wrist camera decoded marker fit flags)
- ``tatbot/tracking/ee/xarm`` (fallback overhead EE pose)
- ``tatbot/tracking/body/overhead`` & ``tatbot/tracking/head/overhead`` (body/head presence)

Strictly display-only: zero motion authority; any bus error degrades gracefully to
reconnecting status without ever gating or blocking MCP controls.
"""

from __future__ import annotations

import contextlib
import json
import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tatbot_mcp.ui.scene import SITE_PRESETS, TRIM_LIMIT_M, patch_height

PLAN_TOPIC = "tatbot/display/kiosk/plan"
FRAME_TOPIC = "tatbot/display/kiosk/frame"
CONSTELLATION_TOPIC = "tatbot/tracking/constellation/overhead"
WRIST_MARKERS_TOPIC = "tatbot/vision/d405/*/markers"
EE_TOPIC = "tatbot/tracking/ee/xarm"
BODY_TOPIC = "tatbot/tracking/body/overhead"
HEAD_TOPIC = "tatbot/tracking/head/overhead"

DEFAULT_WIDTH_M = 0.092
DEFAULT_HEIGHT_M = 0.132
DEFAULT_CLEAR_W_M = 0.064
DEFAULT_CLEAR_H_M = 0.096
TAG_OCCLUDED_AFTER_S = 1.5
TAG_OCCLUDED_HOLD_S = 6.0
TAG_MEMORY_HOLD_IDLE_S = 10.0
TAG_MEMORY_HOLD_ACTIVE_S = 90.0
TAG_MEMORY_MAX_Z_M = 0.06
TAG_MEMORY_MAX_XY_M = 0.25
TAG_EDGE_MIN_M = 0.0085
TAG_EDGE_MAX_M = 0.028
TAG_EDGE_MAX_ASPECT = 1.65
ARM_MOVE_RESET_M = 0.018
TAG_RESTICK_RESET_M = 0.008
STALE_PLAN_DIVERGE_M = 0.015
STABILITY_WINDOW_S = 5.0
ROS_FRESH_S = 3.0
OBS_FRESH_S = 4.0


def _dist3(a: list[float], b: list[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) * 0.5


def _samples_rms_mm(samples: list[tuple[float, list[float]]]) -> float | None:
    if len(samples) < 2:
        return None
    n = float(len(samples))
    mx = sum(p[0] for _, p in samples) / n
    my = sum(p[1] for _, p in samples) / n
    mz = sum(p[2] for _, p in samples) / n
    sq = sum((p[0] - mx) ** 2 + (p[1] - my) ** 2 + (p[2] - mz) ** 2 for _, p in samples)
    return round(math.sqrt(sq / n) * 1000.0, 2)


def _ros_nominal_matches(ros_nominal: list[dict[str, Any]], local_centers: dict[int, list[float]]) -> bool:
    """Return False when live tags contradict an idle ROS plan's frozen fiducials_nominal."""
    if not ros_nominal:
        return False
    if not local_centers:
        return True
    nom_by_id = {
        int(t["id"]): [float(v) for v in t["center_m"]]
        for t in ros_nominal
        if isinstance(t, dict) and "id" in t and isinstance(t.get("center_m"), list) and len(t["center_m"]) == 3
    }
    disps = [_dist3(c, nom_by_id[tid]) for tid, c in local_centers.items() if tid in nom_by_id]
    if not disps:
        return False
    return _median(disps) <= STALE_PLAN_DIVERGE_M


def _quad_edge_valid(quad: Any) -> bool:
    """Reject physically impossible or heavily distorted false-positive AprilTag quads."""
    if not isinstance(quad, list) or len(quad) != 4:
        return False
    edges: list[float] = []
    for idx in range(4):
        a = quad[idx]
        b = quad[(idx + 1) % 4]
        if not (isinstance(a, list) and len(a) == 3 and isinstance(b, list) and len(b) == 3):
            return False
        d = math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2)
        if not math.isfinite(d):
            return False
        edges.append(d)
    mean_edge = sum(edges) * 0.25
    min_edge = min(edges)
    if mean_edge < TAG_EDGE_MIN_M or mean_edge > TAG_EDGE_MAX_M or min_edge <= 1e-6:
        return False
    return (max(edges) / min_edge) <= TAG_EDGE_MAX_ASPECT


def _vec_sub(a: list[float], b: list[float]) -> list[float]:
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _vec_cross(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _vec_dot(a: list[float], b: list[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_norm(v: list[float]) -> list[float] | None:
    length = math.sqrt(_vec_dot(v, v))
    if length < 1e-8:
        return None
    return [v[0] / length, v[1] / length, v[2] / length]


def invert_rigid_4x4(mat: list[list[float]]) -> list[list[float]]:
    """Invert a rigid 4x4 SE(3) matrix [R t; 0 1] as [R^T -R^T t; 0 1]."""
    r00, r01, r02, tx = mat[0]
    r10, r11, r12, ty = mat[1]
    r20, r21, r22, tz = mat[2]
    itx = -(r00 * tx + r10 * ty + r20 * tz)
    ity = -(r01 * tx + r11 * ty + r21 * tz)
    itz = -(r02 * tx + r12 * ty + r22 * tz)
    return [
        [r00, r10, r20, itx],
        [r01, r11, r21, ity],
        [r02, r12, r22, itz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def transform_point(mat: list[list[float]], pt: list[float]) -> list[float]:
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    return [
        mat[0][0] * x + mat[0][1] * y + mat[0][2] * z + mat[0][3],
        mat[1][0] * x + mat[1][1] * y + mat[1][2] * z + mat[1][3],
        mat[2][0] * x + mat[2][1] * y + mat[2][2] * z + mat[2][3],
    ]


def pose_to_4x4(pose: Any) -> list[list[float]] | None:
    """Convert a bus pose (raw 4x4 JSON list, or dict with matrix / translation + quaternion) to 4x4."""
    if isinstance(pose, list) and len(pose) == 4 and all(isinstance(row, list) and len(row) == 4 for row in pose):
        return [[float(v) for v in row] for row in pose]
    if not isinstance(pose, dict):
        return None
    mat = pose.get("matrix")
    if isinstance(mat, list) and len(mat) == 4 and all(isinstance(row, list) and len(row) == 4 for row in mat):
        return [[float(v) for v in row] for row in mat]
    t = pose.get("translation_m") or pose.get("translation") or pose.get("position_m")
    q = pose.get("quaternion_xyzw") or pose.get("rotation_xyzw") or pose.get("orientation_xyzw")
    if not (isinstance(t, list) and len(t) == 3 and isinstance(q, list) and len(q) == 4):
        return None
    qx, qy, qz, qw = (float(v) for v in q)
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-8:
        return None
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw), float(t[0])],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw), float(t[1])],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy), float(t[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]


def derive_anchor_from_corners(corners_world: dict[str, list[list[float]]]) -> list[list[float]] | None:
    """Derive a stable right-handed world_from_page frame directly from observed 3D AprilTag corners."""
    valid_items = {k: q for k, q in corners_world.items() if _quad_edge_valid(q)}
    if not valid_items:
        return None
    all_pts = [pt for corners in valid_items.values() for pt in corners if len(pt) == 3]
    if len(all_pts) < 4:
        return None
    first_key = sorted(valid_items.keys())[0]
    quad = valid_items[first_key]
    if len(quad) != 4:
        return None
    u = _vec_norm(_vec_sub(quad[1], quad[0]))
    v_raw = _vec_norm(_vec_sub(quad[0], quad[3]))
    if u is None or v_raw is None:
        return None
    n = _vec_norm(_vec_cross(u, v_raw))
    if n is None:
        return None
    # Overhead D555 optical frame looks along +Z; flip surface normal so +Z points back toward camera.
    if n[2] > 0.0:
        n = [-n[0], -n[1], -n[2]]
    v = _vec_norm(_vec_cross(n, u))
    if v is None:
        return None
    cx = sum(p[0] for p in all_pts) / len(all_pts)
    cy = sum(p[1] for p in all_pts) / len(all_pts)
    cz = sum(p[2] for p in all_pts) / len(all_pts)
    return [
        [u[0], v[0], n[0], cx],
        [u[1], v[1], n[1], cy],
        [u[2], v[2], n[2], cz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _default_page_grid(
    radius_m: float,
    width_m: float = DEFAULT_WIDTH_M,
    height_m: float | None = None,
) -> dict[str, Any]:
    h_m = (DEFAULT_HEIGHT_M if radius_m > 0.0 else DEFAULT_WIDTH_M) if height_m is None else height_m
    ch_m = DEFAULT_CLEAR_H_M if radius_m > 0.0 else DEFAULT_CLEAR_W_M
    nx, ny = 21, 21
    heights: list[float] = []
    for iy in range(ny):
        y = -h_m / 2 + (h_m * iy / (ny - 1))
        for ix in range(nx):
            x = -width_m / 2 + (width_m * ix / (nx - 1))
            heights.append(round(patch_height(x, y, radius_m), 6))
    return {
        "width_m": width_m,
        "height_m": h_m,
        "clear_width_m": DEFAULT_CLEAR_W_M,
        "clear_height_m": ch_m,
        "radius_m": radius_m,
        "grid_nx": nx,
        "grid_ny": ny,
        "heights_m": heights,
    }


def _resolve_bus_config(repo_root: Path | None) -> tuple[str | None, tuple[str, str] | None]:
    if repo_root is None:
        return None, None
    lib_dir = str(repo_root / "scripts" / "lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    try:
        from tatbot_cli import nodes  # type: ignore[import-not-found]

        nmap = nodes.load(repo_root)
        endpoint = nodes.bus_endpoint(nmap, address="lan")
        creds = nodes.bus_credentials()
        return endpoint, creds
    except Exception:
        return None, None


@dataclass
class _SeenTag:
    tag_id: int
    corners_local: list[list[float]]
    center_local: list[float]
    last_seen_s: float
    residual_mm: float | None
    status: str = "used"


@dataclass
class LiveSceneBridge:
    """Real-hardware Zenoh telemetry bridge feeding ``tatbot.kiosk-scene/1`` SSE events."""

    repo_root: Path | None = None
    site_id: str = "forearm:left"
    auto_connect: bool = True
    plan_version: int = 1
    sim_mode: str = "idle"
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _stop: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    _started_s: float = field(default_factory=time.monotonic, init=False)
    _site_user_selected: bool = field(default=False, init=False)
    _bus_connected: bool = field(default=False, init=False)
    _bus_endpoint: str = field(default="", init=False)
    _bus_error: str | None = field(default=None, init=False)
    _ros_plan: dict[str, Any] | None = field(default=None, init=False)
    _ros_plan_at: float = field(default=0.0, init=False)
    _ros_plan_stale: bool = field(default=False, init=False)
    _ros_frame: dict[str, Any] | None = field(default=None, init=False)
    _ros_frame_at: float = field(default=0.0, init=False)
    _constellation_anchor: list[list[float]] | None = field(default=None, init=False)
    _constellation_anchor_count: int = field(default=0, init=False)
    _constellation_at: float = field(default=0.0, init=False)
    _constellation_epoch: int = field(default=1, init=False)
    _constellation_stamps: deque[float] = field(default_factory=deque, init=False)
    _tag_samples: dict[int, deque[tuple[float, list[float]]]] = field(default_factory=dict, init=False)
    _tags: dict[int, _SeenTag] = field(default_factory=dict, init=False)
    _constellation_memory: dict[int, _SeenTag] = field(default_factory=dict, init=False)
    _wrist_fit: dict[int, tuple[str, float]] = field(default_factory=dict, init=False)
    _ee_world: list[list[float]] | None = field(default=None, init=False)
    _ee_world_at: float = field(default=0.0, init=False)
    _body_joints: int = field(default=0, init=False)
    _body_at: float = field(default=0.0, init=False)
    _head_tracked: bool = field(default=False, init=False)
    _head_at: float = field(default=0.0, init=False)
    _mcp_draw_active: bool = field(default=False, init=False)
    _mcp_draw_design: str | None = field(default=None, init=False)

    def start(self) -> None:
        if not self.auto_connect or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_bus_loop, name="kiosk-zenoh-bridge", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def set_site(self, site_id: str) -> dict[str, Any]:
        if site_id not in SITE_PRESETS:
            return {"ok": False, "error": f"unknown site {site_id!r}"}
        with self._lock:
            self._site_user_selected = True
            if site_id != self.site_id:
                self.site_id = site_id
                self.plan_version += 1
        return {"ok": True, "site_id": self.site_id}

    def reacquire(self) -> dict[str, Any]:
        """Clear stale constellation memory/anchor and bump epoch so moved stickers re-acquire cleanly."""
        with self._lock:
            self._tags.clear()
            self._constellation_memory.clear()
            self._constellation_anchor = None
            self._constellation_anchor_count = 0
            self._constellation_stamps.clear()
            self._tag_samples.clear()
            if self._ros_plan is not None and not self._is_draw_active(time.monotonic()):
                self._ros_plan_stale = True
            self._constellation_epoch += 1
            self.plan_version += 1
            return {"ok": True, "epoch": self._constellation_epoch}

    def sync_live(self, live: dict[str, Any] | None) -> None:
        if not isinstance(live, dict):
            return
        draw = live.get("active_draw")
        with self._lock:
            if isinstance(draw, dict):
                self._mcp_draw_active = draw.get("status") in ("running", "held")
                if draw.get("design"):
                    self._mcp_draw_design = str(draw["design"])
            else:
                self._mcp_draw_active = False

    def _run_bus_loop(self) -> None:
        while not self._stop.is_set():
            endpoint, creds = _resolve_bus_config(self.repo_root)
            if not endpoint:
                with self._lock:
                    self._bus_connected = False
                    self._bus_error = "no bus-router endpoint in config/nodes.json"
                self._stop.wait(5.0)
                continue
            self._connect_once(endpoint, creds)
            self._stop.wait(4.0)

    def _connect_once(self, endpoint: str, creds: tuple[str, str] | None) -> None:
        bus = None
        subs: list[Any] = []
        try:
            import zenoh

            cfg = zenoh.Config()
            settings: list[tuple[str, Any]] = [
                ("mode", "client"),
                ("connect/endpoints", [endpoint]),
                ("scouting/multicast/enabled", False),
                ("connect/timeout_ms", 3000),
                ("connect/exit_on_failure", False),
            ]
            if creds:
                settings += [
                    ("transport/auth/usrpwd/user", creds[0]),
                    ("transport/auth/usrpwd/password", creds[1]),
                ]
            for k, v in settings:
                cfg.insert_json5(k, json.dumps(v))
            bus = zenoh.open(cfg)
            topics = (
                (PLAN_TOPIC, self._on_ros_plan),
                (FRAME_TOPIC, self._on_ros_frame),
                (CONSTELLATION_TOPIC, self._on_constellation),
                (WRIST_MARKERS_TOPIC, self._on_wrist_markers),
                (EE_TOPIC, self._on_ee),
                (BODY_TOPIC, self._on_body),
                (HEAD_TOPIC, self._on_head),
            )
            subs = [bus.declare_subscriber(key, handler) for key, handler in topics]
            with self._lock:
                self._bus_connected = True
                self._bus_endpoint = endpoint
                self._bus_error = None
            while not self._stop.is_set():
                self._stop.wait(1.0)
        except Exception as exc:
            with self._lock:
                self._bus_connected = False
                self._bus_error = str(exc)
        finally:
            for sub in subs:
                with contextlib.suppress(Exception):
                    sub.undeclare()
            if bus is not None:
                with contextlib.suppress(Exception):
                    bus.close()
            with self._lock:
                self._bus_connected = False

    def _decode_json(self, sample: Any) -> dict[str, Any] | None:
        try:
            raw = sample.payload.to_bytes() if hasattr(sample.payload, "to_bytes") else bytes(sample.payload)
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def _is_draw_active(self, now: float) -> bool:
        if self._mcp_draw_active or self.sim_mode != "idle":
            return True
        if self._ros_frame is not None and (now - self._ros_frame_at) < ROS_FRESH_S:
            return str(self._ros_frame.get("phase") or "IDLE") != "IDLE"
        return False

    def _use_ros_nominal(self) -> bool:
        return bool(self._ros_plan and not self._ros_plan_stale and self._ros_plan.get("fiducials_nominal"))

    def ingest_ros_plan(self, msg: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        with self._lock:
            prev_ver = (self._ros_plan or {}).get("version")
            prev_run = (self._ros_plan or {}).get("run_id")
            self._ros_plan = msg
            self._ros_plan_at = now
            changed = msg.get("version") != prev_ver or msg.get("run_id") != prev_run
            if changed:
                self._ros_plan_stale = False
            if msg.get("run_id") != prev_run:
                self._constellation_memory.clear()
                self._tag_samples.clear()
            hint = msg.get("site_hint")
            if not self._site_user_selected and isinstance(hint, str) and hint in SITE_PRESETS and hint != self.site_id:
                self.site_id = hint
                changed = True
            if changed:
                self.plan_version += 1

    def ingest_ros_frame(self, msg: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        with self._lock:
            self._ros_frame = msg
            self._ros_frame_at = now
            self.sim_mode = str(msg.get("sim_mode") or "idle")
            active = self.sim_mode != "idle" or str(msg.get("phase") or "IDLE") != "IDLE"
            if active and self._ros_plan_stale:
                self._ros_plan_stale = False
                self.plan_version += 1

    def _remember_tag(self, tag: _SeenTag) -> bool:
        cx, cy, cz = tag.center_local
        if abs(cz) > TAG_MEMORY_MAX_Z_M or math.hypot(cx, cy) > TAG_MEMORY_MAX_XY_M:
            return False
        prev = self._constellation_memory.get(tag.tag_id)
        changed = prev is None or _dist3(tag.center_local, prev.center_local) > TAG_RESTICK_RESET_M
        if prev is not None and _dist3(tag.center_local, prev.center_local) > TAG_RESTICK_RESET_M:
            self._tag_samples.pop(tag.tag_id, None)
        self._constellation_memory[tag.tag_id] = tag
        return changed

    def _record_stability(self, seen_centers: dict[int, list[float]], now: float) -> None:
        cutoff = now - STABILITY_WINDOW_S
        self._constellation_stamps.append(now)
        while self._constellation_stamps and self._constellation_stamps[0] < cutoff:
            self._constellation_stamps.popleft()
        for tid, center in seen_centers.items():
            buf = self._tag_samples.setdefault(tid, deque())
            buf.append((now, center))
        for tid, buf in list(self._tag_samples.items()):
            while buf and buf[0][0] < cutoff:
                buf.popleft()
            if not buf:
                del self._tag_samples[tid]

    def _tag_stability(self, tid: int, now: float) -> tuple[int, float | None]:
        cutoff = now - STABILITY_WINDOW_S
        while self._constellation_stamps and self._constellation_stamps[0] < cutoff:
            self._constellation_stamps.popleft()
        buf = self._tag_samples.get(tid)
        samples = [item for item in (buf or ()) if item[0] >= cutoff]
        total = max(1, len(self._constellation_stamps))
        seen_pct = min(100, round(100.0 * len(samples) / total))
        return seen_pct, _samples_rms_mm(samples)

    def _nominal_from_memory(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for tid, tag in sorted(self._constellation_memory.items()):
            c0, c1 = tag.corners_local[0], tag.corners_local[1]
            edge = math.sqrt((c1[0] - c0[0]) ** 2 + (c1[1] - c0[1]) ** 2 + (c1[2] - c0[2]) ** 2)
            out.append({
                "id": tid,
                "family": "tag36h11",
                "size_m": round(edge if edge > 0.004 else 0.012, 5),
                "center_m": tag.center_local,
                "corners_m": tag.corners_local,
            })
        return out

    def _memory_hold_s(self, now: float) -> float:
        return TAG_MEMORY_HOLD_ACTIVE_S if self._is_draw_active(now) else TAG_MEMORY_HOLD_IDLE_S

    def _prune_memory_in_step(self, now: float) -> bool:
        hold_s = self._memory_hold_s(now)
        changed = False
        for tid, tag in list(self._constellation_memory.items()):
            if now - tag.last_seen_s > hold_s:
                del self._constellation_memory[tid]
                self._tag_samples.pop(tid, None)
                changed = True
        return changed

    def _prune_constellation_tags(self, seen_now: set[int], now: float) -> bool:
        memory_changed = False
        for tid, tag in list(self._tags.items()):
            if tid in seen_now:
                continue
            if now - tag.last_seen_s > TAG_OCCLUDED_HOLD_S:
                del self._tags[tid]
            else:
                tag.status = "occluded"
                tag.residual_mm = None
        hold_s = self._memory_hold_s(now)
        for tid, tag in list(self._constellation_memory.items()):
            if now - tag.last_seen_s > hold_s:
                del self._constellation_memory[tid]
                self._tag_samples.pop(tid, None)
                memory_changed = True
        if not self._tags:
            self._constellation_anchor = None
            self._constellation_anchor_count = 0
            if self._constellation_memory:
                self._constellation_memory.clear()
                self._tag_samples.clear()
                memory_changed = True
        return memory_changed

    def _detect_coherent_arm_move(self, local_centers: dict[int, list[float]]) -> bool:
        moved = [
            _dist3(center, self._constellation_memory[tid].center_local)
            for tid, center in local_centers.items()
            if tid in self._constellation_memory
        ]
        if len(moved) >= 2:
            return _median(moved) > ARM_MOVE_RESET_M
        if len(moved) == 1 and len(local_centers) == 1:
            return moved[0] > 0.025
        return False

    def _project_corners(
        self,
        valid_corners: dict[str, Any],
        pfw: list[list[float]],
    ) -> dict[int, tuple[list[list[float]], list[float]]]:
        projected: dict[int, tuple[list[list[float]], list[float]]] = {}
        for id_str, world_quad in valid_corners.items():
            try:
                tid = int(id_str)
            except ValueError:
                continue
            local_quad = [[round(v, 5) for v in transform_point(pfw, pt)] for pt in world_quad]
            center = [round(sum(p[axis] for p in local_quad) / 4.0, 5) for axis in range(3)]
            projected[tid] = (local_quad, center)
        return projected

    def _check_stale_ros_plan(self, valid_corners: dict[str, Any], now: float) -> bool:
        """Bypass a stale IDLE ros_plan when live tags contradict its frozen nominal positions."""
        if not valid_corners or self._is_draw_active(now) or not self._use_ros_nominal():
            return False
        ros_wfp = self._authoritative_world_from_page(now)
        if ros_wfp is None or self._ros_plan is None:
            return False
        proj = self._project_corners(valid_corners, invert_rigid_4x4(ros_wfp))
        centers = {tid: pair[1] for tid, pair in proj.items()}
        if _ros_nominal_matches(list(self._ros_plan.get("fiducials_nominal") or []), centers):
            return False
        self._ros_plan_stale = True
        self._tags.clear()
        self._constellation_memory.clear()
        self._tag_samples.clear()
        self._constellation_anchor = None
        self._constellation_anchor_count = 0
        self._constellation_epoch += 1
        self.plan_version += 1
        return True

    def _update_constellation_tags(
        self,
        valid_corners: dict[str, Any],
        wfp: list[list[float]],
        is_authoritative: bool,
        sigma_mm: float,
        now: float,
    ) -> None:
        projected = self._project_corners(valid_corners, invert_rigid_4x4(wfp))
        local_centers = {tid: pair[1] for tid, pair in projected.items()}
        memory_changed = False

        if not self._is_draw_active(now) and self._detect_coherent_arm_move(local_centers):
            self._constellation_epoch += 1
            self._tags = {tid: t for tid, t in self._tags.items() if tid in projected}
            self._constellation_memory.clear()
            self._tag_samples.clear()
            memory_changed = True
            if not is_authoritative and valid_corners:
                new_anchor = derive_anchor_from_corners(valid_corners)
                if new_anchor is not None:
                    self._constellation_anchor = new_anchor
                    self._constellation_anchor_count = len(valid_corners)
                    projected = self._project_corners(valid_corners, invert_rigid_4x4(new_anchor))
                    local_centers = {tid: pair[1] for tid, pair in projected.items()}

        seen_now: set[int] = set()
        for tid, (local_quad, center) in projected.items():
            wrist = self._wrist_fit.get(tid)
            status = wrist[0] if (wrist and now - wrist[1] < OBS_FRESH_S) else "used"
            seen = _SeenTag(tid, local_quad, center, now, sigma_mm, status)
            self._tags[tid] = seen
            if self._remember_tag(seen):
                memory_changed = True
            seen_now.add(tid)

        self._record_stability(local_centers, now)
        if self._prune_constellation_tags(seen_now, now):
            memory_changed = True
        if memory_changed and not self._use_ros_nominal():
            self.plan_version += 1

    def ingest_constellation(self, envelope: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        payload = envelope.get("payload") if isinstance(envelope.get("payload"), dict) else envelope
        if not isinstance(payload, dict):
            return
        raw_corners = payload.get("corners_world")
        corners_world = {} if (raw_corners is None and payload.get("source") == "lost") else raw_corners
        if not isinstance(corners_world, dict):
            return
        valid_corners = {k: q for k, q in corners_world.items() if _quad_edge_valid(q)}
        raw_sigma = payload.get("sigma_m") if payload.get("sigma_m") is not None else payload.get("translation_sigma_m")
        sigma_mm = round(float(raw_sigma if raw_sigma is not None else 0.0012) * 1000.0, 2)
        with self._lock:
            self._constellation_at = now
            self._check_stale_ros_plan(valid_corners, now)
            authoritative = self._authoritative_world_from_page(now)
            if authoritative is None and valid_corners and (
                self._constellation_anchor is None or len(valid_corners) > self._constellation_anchor_count
            ):
                self._constellation_anchor = derive_anchor_from_corners(valid_corners)
                self._constellation_anchor_count = len(valid_corners)
                self._constellation_memory.clear()
                self._tag_samples.clear()
            wfp = authoritative or self._constellation_anchor
            if wfp is None:
                return
            self._update_constellation_tags(valid_corners, wfp, authoritative is not None, sigma_mm, now)

    def ingest_wrist_markers(self, envelope: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        payload = envelope.get("payload") if isinstance(envelope.get("payload"), dict) else envelope
        if not isinstance(payload, dict):
            return
        accepted = bool(payload.get("accepted", True))
        with self._lock:
            for item in payload.get("markers") or ():
                if not isinstance(item, dict) or "id" not in item:
                    continue
                tid = int(item["id"])
                status = "used" if (accepted and item.get("fit")) else "rejected"
                self._wrist_fit[tid] = (status, now)
                if tid in self._tags:
                    self._tags[tid].status = status

    def ingest_ee(self, envelope: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        payload = envelope.get("payload") if isinstance(envelope.get("payload"), dict) else envelope
        if not isinstance(payload, dict):
            return
        est = payload.get("estimate") if isinstance(payload.get("estimate"), dict) else None
        status = payload.get("source") or (est.get("status") if est else None)
        if status != "measured":
            return
        mat = pose_to_4x4(payload.get("pose")) or (pose_to_4x4(est.get("world_from_ee")) if est else None)
        if mat is not None:
            with self._lock:
                self._ee_world = mat
                self._ee_world_at = now

    def ingest_body(self, envelope: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        payload = envelope.get("payload") if isinstance(envelope.get("payload"), dict) else envelope
        if isinstance(payload, dict):
            with self._lock:
                self._body_joints = int(payload.get("visible_count") or 0)
                self._body_at = now

    def ingest_head(self, envelope: dict[str, Any], now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        payload = envelope.get("payload") if isinstance(envelope.get("payload"), dict) else envelope
        if isinstance(payload, dict):
            with self._lock:
                self._head_tracked = payload.get("source") == "measured" and payload.get("world_from_head") is not None
                self._head_at = now

    def _on_ros_plan(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_ros_plan(msg)

    def _on_ros_frame(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_ros_frame(msg)

    def _on_constellation(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_constellation(msg)

    def _on_wrist_markers(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_wrist_markers(msg)

    def _on_ee(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_ee(msg)

    def _on_body(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_body(msg)

    def _on_head(self, sample: Any) -> None:
        if msg := self._decode_json(sample):
            self.ingest_head(msg)

    def _authoritative_world_from_page(self, now: float) -> list[list[float]] | None:
        if self._ros_plan_stale and not self._is_draw_active(now):
            return None
        if self._ros_frame and (now - self._ros_frame_at) < ROS_FRESH_S and self._ros_frame.get("world_from_page"):
            return self._ros_frame["world_from_page"]
        if self._ros_plan and self._ros_plan.get("world_from_page"):
            return self._ros_plan["world_from_page"]
        return None

    def _active_world_from_page(self, now: float) -> list[list[float]] | None:
        return self._authoritative_world_from_page(now) or self._constellation_anchor

    @property
    def stream_interval_s(self) -> float:
        with self._lock:
            if self.sim_mode != "idle" or self._mcp_draw_active:
                return 0.066
            if self._tags or self._ee_world is not None:
                return 0.1
            return 0.35

    def _fallback_tcp(self, now: float) -> dict[str, Any] | None:
        if self._ee_world is None or (now - self._ee_world_at) > OBS_FRESH_S:
            return None
        wfp = self._active_world_from_page(now)
        if wfp is None:
            return None
        pfw = invert_rigid_4x4(wfp)
        pos = transform_point(pfw, [self._ee_world[0][3], self._ee_world[1][3], self._ee_world[2][3]])
        return {
            "pos_m": [round(v, 5) for v in pos],
            "surface_z_m": 0.0,
            "normal": [0.0, 0.0, 1.0],
            "contact": False,
            "depth_mm": round(-pos[2] * 1000.0, 2),
            "speed_mms": 0.0,
        }

    def plan_payload(self) -> dict[str, Any]:
        with self._lock:
            preset = SITE_PRESETS.get(self.site_id, SITE_PRESETS["forearm:left"])
            ros_plan = self._ros_plan
            page = ros_plan["page"] if (ros_plan and ros_plan.get("page")) else _default_page_grid(float(preset["radius_m"]))
            strokes = list(ros_plan.get("strokes") or []) if ros_plan else []
            ros_nominal = list(ros_plan.get("fiducials_nominal") or []) if self._use_ros_nominal() and ros_plan else []
            nominal = ros_nominal if ros_nominal else self._nominal_from_memory()
            run_id = str(ros_plan.get("run_id") or "live-idle") if ros_plan else "live-idle"
            design = str(ros_plan.get("design") or self._mcp_draw_design or "live") if ros_plan else (self._mcp_draw_design or "live")
            return {
                "schema": "tatbot.kiosk-scene/1",
                "version": self.plan_version,
                "source": "live",
                "run_id": run_id,
                "design": design,
                "site": preset,
                "available_sites": [{"id": k, "label": v["label"]} for k, v in SITE_PRESETS.items()],
                "page": page,
                "strokes": strokes,
                "fiducials_nominal": nominal,
            }

    def step(self, now_s: float | None = None) -> dict[str, Any]:
        now = time.monotonic() if now_s is None else now_s
        with self._lock:
            ros_live = self._ros_frame is not None and (now - self._ros_frame_at) < ROS_FRESH_S
            rf = self._ros_frame if ros_live else None
            # Prune expired tags and idle nominal memory so moved/removed stickers disappear promptly.
            fiducials: list[dict[str, Any]] = []
            for tid, tag in sorted(self._tags.items()):
                age = now - tag.last_seen_s
                if age > TAG_OCCLUDED_HOLD_S:
                    del self._tags[tid]
                    continue
                status = "occluded" if age > TAG_OCCLUDED_AFTER_S else tag.status
                seen_pct, rms_mm = self._tag_stability(tid, now)
                fiducials.append({
                    "id": tid,
                    "status": status,
                    "residual_mm": None if status == "occluded" else tag.residual_mm,
                    "seen_pct": seen_pct,
                    "rms_mm": rms_mm,
                    "age_s": round(max(0.0, age), 2),
                    "center_m": tag.center_local,
                    "corners_m": tag.corners_local,
                })
            mem_changed = self._prune_memory_in_step(now)
            if not self._tags:
                self._constellation_anchor = None
                self._constellation_anchor_count = 0
                if self._constellation_memory:
                    self._constellation_memory.clear()
                    self._tag_samples.clear()
                    mem_changed = True
            if mem_changed and not self._use_ros_nominal():
                self.plan_version += 1
            telemetry = {
                "bus_connected": self._bus_connected,
                "bus_error": self._bus_error,
                "ros_stream_live": ros_live,
                "constellation_live": (now - self._constellation_at) < OBS_FRESH_S if self._constellation_at else False,
                "constellation_epoch": self._constellation_epoch,
                "body_joints": self._body_joints if (now - self._body_at) < OBS_FRESH_S else 0,
                "head_tracked": self._head_tracked if (now - self._head_at) < OBS_FRESH_S else False,
            }
            if rf is not None:
                return {
                    **rf,
                    "plan_version": self.plan_version,
                    "source": "live",
                    "fiducials": fiducials,
                    "telemetry": telemetry,
                }
            active = self._mcp_draw_active
            return {
                "schema": "tatbot.kiosk-scene/1",
                "plan_version": self.plan_version,
                "source": "live",
                "sim_mode": "drawing" if active else "idle",
                "t_s": round(now - self._started_s, 3),
                "phase": "DRAW" if active else "IDLE",
                "op_index": 0,
                "op_total": 0,
                "active_op_id": "",
                "active_ink": "pass",
                "arc_m": 0.0,
                "done_ops": [],
                "tcp": self._fallback_tcp(now),
                "trail": [],
                "fiducials": fiducials,
                "trim": {
                    "m": 0.0,
                    "used_m": 0.0,
                    "limit_m": TRIM_LIMIT_M,
                    "held": False,
                    "hold": False,
                    "sample": None,
                    "dip_scale": 1.0,
                    "note": "",
                },
                "controls": {
                    "active": active,
                    "can_trim": active,
                    "can_dip": active,
                    "can_continue": active,
                    "can_reset": active,
                },
                "telemetry": telemetry,
            }
