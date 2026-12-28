"""Multi-sensor transient splat accumulator for the kiosk 3D viewport (display only).

Feeds three live sensor streams on the ROS node into one page-frame ``TransientSplatField``:
  1. Subsurface ultrasound echoes, the lens's ringing removed (``UltrasoundView.on_image``), gated on skin coupling.
  2. Wrist D405 RGB-D clouds (``RerunBridge._on_wrist``).
  3. Overhead D555 RGB-D clouds (local Zenoh ``tatbot/vision/overhead-depth/*``, 2 Hz).

Publishes compact zlib-compressed ``tatbot.kiosk-splats/1`` binary blobs on
``tatbot/display/kiosk/splats`` (``DROP`` / ``DATA_LOW``) at up to 2.5 Hz so raw depth
frames never leave the ROS node.
"""

from __future__ import annotations

import json
import threading
import time
import zlib

import numpy as np
from tatbot_contracts import kiosk_splats as ks
from tatbot_contracts import ros_scene as scene

OVERHEAD_COLOR_TOPIC = "tatbot/vision/overhead-depth/overhead_depth_color"
OVERHEAD_DEPTH_TOPIC = "tatbot/vision/overhead-depth/overhead_depth_depth"
CONSTELLATION_TOPIC = "tatbot/tracking/constellation/overhead"
OVERHEAD_RANGE_M = (0.25, 1.85)
OVERHEAD_CLOUD_STYLE = {
    "tint": (40, 150, 255),
    "tint_share": 0.14,
    "radius_share": 0.6,
    "band": 3600,
    "max_points": 9600,
}

# Minimum reported probe coupling share to paint B-mode pixels into the persistent volume.
MIN_COUPLED_SHARE = 0.15


def _head_field_mask(xs_mm: np.ndarray, zs_mm: np.ndarray, head: dict | None, min_depth_mm: float) -> np.ndarray:
    """Keep only pixels inside the active head's scanned field and past lens ring-down."""
    if not head:
        return zs_mm >= min_depth_mm
    kind = head.get("kind")
    depth_mm = float(head.get("depth_mm") or 0.0)
    if kind == "linear":
        half_w = 0.5 * float(head.get("width_mm") or 0.0)
        ok = (zs_mm >= min_depth_mm) & (zs_mm <= depth_mm)
        return ok & (np.abs(xs_mm) <= half_w) if half_w > 0 else ok
    if kind in ("convex", "phased"):
        apex = float(head.get("radius_mm") or 0.0) if kind == "convex" else 0.0
        half_fov = 0.5 * np.radians(float(head.get("fov_deg") or 0.0))
        theta = np.arctan2(xs_mm, zs_mm + apex)
        rng = np.hypot(xs_mm, zs_mm + apex) - apex
        ok = (rng >= min_depth_mm) & (rng <= depth_mm)
        return ok & (np.abs(theta) <= half_fov) if half_fov > 0 else ok
    return zs_mm >= min_depth_mm


def _adaptive_floor(values: np.ndarray, min_value: int) -> int:
    """Raise the speckle cutoff slightly when high probe gain lifts diffuse background noise."""
    if len(values) < 32:
        return min_value
    p35, p95 = np.percentile(values, (35.0, 95.0))
    if (p95 - p35) < 40.0:
        return min_value
    return max(min_value, min(68, int(round(p35 + 6.0))))


def _beam_depth_mm(xs_mm: np.ndarray, zs_mm: np.ndarray, head: dict | None) -> np.ndarray:
    """True acoustic range (mm) from the transducer face into tissue along each ray."""
    if head and head.get("kind") in ("convex", "phased"):
        apex = float(head.get("radius_mm") or 0.0) if head.get("kind") == "convex" else 0.0
        return np.hypot(xs_mm, zs_mm + apex) - apex
    return zs_mm


def bmode_points_world(
    pixels: np.ndarray,
    picture: dict,
    world_from_image: np.ndarray,
    *,
    head: dict | None = None,
    stride: int | None = None,
    min_value: int = 26,
    min_depth_mm: float = 1.2,
    adaptive_floor: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project above-threshold in-field B-mode pixels into world 3D coords (m), intensities, and beam depth (m)."""
    arr = np.asarray(pixels, dtype=np.uint8)
    pixel_mm = float(picture["pixel_mm"])
    step = stride if stride is not None else max(1, int(round(0.6 / max(pixel_mm, 0.05))))
    sub = arr[::step, ::step]
    rows, cols = np.nonzero(sub >= min_value)
    if len(rows) == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.float32),
        )
    vals = sub[rows, cols]
    x0_mm = float(picture["x0_mm"])
    z0_mm = float(picture["z0_mm"])
    xs_mm = x0_mm + (cols * step) * pixel_mm
    zs_mm = z0_mm + (rows * step) * pixel_mm
    keep = _head_field_mask(xs_mm, zs_mm, head, min_depth_mm)
    if not keep.any():
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.float32),
        )
    if adaptive_floor:
        floor = _adaptive_floor(vals[keep], min_value)
        if floor > min_value:
            keep = keep & (vals >= floor)
            if not keep.any():
                return (
                    np.empty((0, 3), dtype=np.float32),
                    np.empty(0, dtype=np.uint8),
                    np.empty(0, dtype=np.float32),
                )
    xs_m = xs_mm[keep] * 1e-3
    zs_m = zs_mm[keep] * 1e-3
    depth_m = (_beam_depth_mm(xs_mm[keep], zs_mm[keep], head) * 1e-3).astype(np.float32)
    local = np.column_stack((xs_m, np.zeros(len(xs_m), dtype=np.float64), zs_m))
    pose = np.asarray(world_from_image, dtype=np.float64)
    world = (local @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)
    return world, vals[keep], depth_m


def _anchor_from_constellation(corners_world: dict) -> np.ndarray | None:
    """Derive a rigid page-like world_from_page 4x4 from overhead AprilTag 3D corners."""
    centers = []
    edge_x = None
    for _mid, quad in sorted(corners_world.items()):
        if not isinstance(quad, list) or len(quad) != 4:
            continue
        arr = np.asarray(quad, dtype=np.float64)
        if arr.shape != (4, 3) or not np.isfinite(arr).all():
            continue
        centers.append(arr.mean(axis=0))
        if edge_x is None:
            v = arr[1] - arr[0]
            if np.linalg.norm(v) > 1e-4:
                edge_x = v
    if not centers:
        return None
    origin = np.mean(centers, axis=0)
    z_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)  # out of skin toward overhead camera
    x_raw = edge_x if edge_x is not None else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_proj = x_raw - np.dot(x_raw, z_axis) * z_axis
    x_norm = float(np.linalg.norm(x_proj))
    x_axis = x_proj / x_norm if x_norm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(float(np.linalg.norm(y_axis)), 1e-9)
    x_axis = np.cross(y_axis, z_axis)
    out = np.eye(4, dtype=np.float64)
    out[:3, 0], out[:3, 1], out[:3, 2], out[:3, 3] = x_axis, y_axis, z_axis, origin
    return out


def _anchor_from_probe(world_from_image: np.ndarray) -> np.ndarray:
    """Derive a page-like frame from the first coupled ultrasound pose (+z out of skin, against beam)."""
    pose = np.asarray(world_from_image, dtype=np.float64)
    out = np.eye(4, dtype=np.float64)
    out[:3, 0] = pose[:3, 0]
    out[:3, 1] = -pose[:3, 1]
    out[:3, 2] = -pose[:3, 2]
    out[:3, 3] = pose[:3, 3]
    return out


class SplatBridge:
    """Owns the ROS bridge's ``TransientSplatField`` and publishes compressed updates on Zenoh."""

    def __init__(self, node, publish_hz: float = 2.5) -> None:
        self.node = node
        self.field = ks.TransientSplatField()
        self._min_period_s = 1.0 / max(publish_hz, 0.2)
        self._last_pub_s = 0.0
        self._pub_lock = threading.Lock()
        self._pub = None
        self._overhead_color_frame = None
        self._overhead_lock = threading.Lock()
        self._overhead_limit = node.tr.RateLimiter(2.0) if getattr(node, "tr", None) is not None else None
        self._overhead_subs = []
        self._contact_share: float | None = None
        self._dirty = False
        self._anchor_lock = threading.Lock()
        self._constellation_pose: np.ndarray | None = None
        self._constellation_at: float = 0.0
        self._constellation_markers: int = 0
        self._last_explicit_page: np.ndarray | None = None
        self._probe_anchor: np.ndarray | None = None

    def attach_bus(self, bus, decode_jpeg) -> None:
        """Declare the splat publisher and optional local overhead D555 depth/color subscribers."""
        import zenoh

        opts = {"congestion_control": zenoh.CongestionControl.DROP, "priority": zenoh.Priority.DATA_LOW}
        self._pub = bus.declare_publisher(ks.TOPIC, **opts)
        self._decode_jpeg = decode_jpeg
        self._overhead_subs = [
            bus.declare_subscriber(OVERHEAD_COLOR_TOPIC, self._on_overhead_color),
            bus.declare_subscriber(OVERHEAD_DEPTH_TOPIC, self._on_overhead_depth),
            bus.declare_subscriber(CONSTELLATION_TOPIC, self._on_constellation),
            bus.declare_subscriber(ks.CLEAR_TOPIC, self._on_clear_request),
        ]

    def _on_constellation(self, sample) -> None:
        try:
            raw = json.loads(sample.payload.to_bytes().decode("utf-8"))
            payload = raw.get("payload") if isinstance(raw.get("payload"), dict) else raw
            if payload.get("source") != "measured":
                return
            corners = payload.get("corners_world")
            if isinstance(corners, dict):
                anchor = _anchor_from_constellation(corners)
                if anchor is not None:
                    count = len(corners)
                    with self._anchor_lock:
                        # Avoid jumping origin/yaw when the arm temporarily occludes part of the constellation.
                        if self._constellation_pose is None or count >= self._constellation_markers:
                            self._constellation_pose = anchor
                            self._constellation_markers = count
                        self._constellation_at = time.time()
                        self._probe_anchor = None
        except Exception:
            return

    def effective_page_pose(
        self,
        explicit_page: np.ndarray | None,
        *,
        probe_pose: np.ndarray | None = None,
        now_s: float | None = None,
    ) -> np.ndarray | None:
        """Resolve active page frame: ROS /tatbot/page -> held page -> constellation -> coupled probe fallback."""
        if explicit_page is not None:
            page = np.asarray(explicit_page, dtype=np.float64)
            with self._anchor_lock:
                self._last_explicit_page = page
                self._probe_anchor = None
            return page
        with self._anchor_lock:
            if self._last_explicit_page is not None:
                return self._last_explicit_page
            if self._constellation_pose is not None:
                return self._constellation_pose
            coupled = self._contact_share is not None and self._contact_share >= 0.05
            if self._probe_anchor is None and probe_pose is not None and coupled:
                self._probe_anchor = _anchor_from_probe(probe_pose)
            return self._probe_anchor

    def _on_clear_request(self, _sample) -> None:
        self.reset()

    def set_contact_share(self, share: float | None) -> None:
        self._contact_share = share

    def reset(self) -> None:
        with self._anchor_lock:
            self._probe_anchor = None
            self._last_explicit_page = None
            self._constellation_markers = 0
        self.field.reset()
        self._dirty = True
        self.maybe_publish(time.time(), force=True)

    def ingest_ultrasound_frame(
        self,
        pixels: np.ndarray,
        picture: dict,
        world_from_image: np.ndarray | None,
        world_from_page: np.ndarray | None,
        stamp_s: float,
        *,
        head: dict | None = None,
    ) -> int:
        if world_from_image is None:
            return 0
        if self._contact_share is not None and self._contact_share < MIN_COUPLED_SHARE:
            return 0
        page = self.effective_page_pose(world_from_page, probe_pose=world_from_image, now_s=stamp_s)
        if page is None:
            return 0
        pts_world, vals, depth_m = bmode_points_world(pixels, picture, world_from_image, head=head)
        if len(pts_world) == 0:
            return 0
        added = self.field.add_ultrasound_world(pts_world, vals, page, stamp_s, depth_m=depth_m)
        if added:
            self._dirty = True
            self.maybe_publish(stamp_s)
        return added

    def ingest_wrist_cloud(
        self,
        points_cam_m: np.ndarray,
        colors_rgb: np.ndarray,
        world_from_cam: np.ndarray | None,
        world_from_page: np.ndarray | None,
        stamp_s: float,
    ) -> int:
        page = self.effective_page_pose(world_from_page, now_s=stamp_s)
        if world_from_cam is None or page is None or len(points_cam_m) == 0:
            return 0
        pose = np.asarray(world_from_cam, dtype=np.float64)
        pts_world = (np.asarray(points_cam_m, dtype=np.float64) @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)
        added = self.field.add_depth_world(
            ks.SOURCE_WRIST_D405, pts_world, colors_rgb, page, stamp_s
        )
        if added:
            self._dirty = True
            self.maybe_publish(stamp_s)
        return added

    def ingest_overhead_cloud(
        self,
        points_world_m: np.ndarray,
        colors_rgb: np.ndarray,
        world_from_page: np.ndarray | None,
        stamp_s: float,
    ) -> int:
        page = self.effective_page_pose(world_from_page, now_s=stamp_s)
        if page is None or len(points_world_m) == 0:
            return 0
        added = self.field.add_depth_world(
            ks.SOURCE_OVERHEAD_D555, points_world_m, colors_rgb, page, stamp_s
        )
        if added:
            self._dirty = True
            self.maybe_publish(stamp_s)
        return added

    def _on_overhead_color(self, sample) -> None:
        try:
            from frame_set_wire import unpack

            frames = unpack(sample.payload.to_bytes())[1]
            entry = next(((k, v) for k, v in frames.items() if k.endswith("_color")), None)
            if entry is not None:
                with self._overhead_lock:
                    self._overhead_color_frame = entry
        except Exception:
            return

    def _on_overhead_depth(self, sample) -> None:
        if self._overhead_limit is not None and not self._overhead_limit.ready():
            return
        try:
            from frame_set_wire import unpack

            page = self.effective_page_pose(self.node._page_pose())
            if page is None:
                return
            frames = dict(unpack(sample.payload.to_bytes())[1])
            with self._overhead_lock:
                color = self._overhead_color_frame
            if color is not None and color[0] not in frames:
                frames[color[0]] = color[1]
            cloud = scene.wrist_cloud(
                frames,
                decode=getattr(self, "_decode_jpeg", None),
                max_width=240,
                range_m=OVERHEAD_RANGE_M,
                style=OVERHEAD_CLOUD_STYLE,
            )
            if cloud is None:
                return
            self.ingest_overhead_cloud(cloud["points"], cloud["colors"], page, cloud["stamp_ns"] / 1e9)
        except Exception as error:
            if "splats.overhead" not in getattr(self.node, "failed", set()):
                self.node.failed.add("splats.overhead")
                self.node.get_logger().warning(f"splats.overhead: {error!r} (logged once; display only)")

    def maybe_publish(self, now_s: float | None = None, *, force: bool = False) -> bool:
        pub = self._pub
        if pub is None:
            return False
        t = time.time() if now_s is None else float(now_s)
        with self._pub_lock:
            if not force and (not self._dirty or (t - self._last_pub_s) < self._min_period_s):
                return False
            self._last_pub_s = t
            self._dirty = False
        blob = self.field.pack(t)
        pub.put(zlib.compress(blob, level=1))
        return True
