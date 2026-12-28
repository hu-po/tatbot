"""Unified transient Gaussian-splat field for the kiosk 3D viewport (display only).

All live spatial sensors on the ROS node — subsurface B-mode ultrasound, wrist D405 depth+RGB,
and overhead D555 depth+RGB — feed into one page-frame voxel/surfel accumulator with per-source
exponential decay and ROI clipping.

Wire format (``tatbot.kiosk-splats/1`` on Zenoh topic ``tatbot/display/kiosk/splats``):
  - 32-byte little-endian header: ``<4sBBHIdIHHHH``
      magic=b"TBSP", version=1, flags, stride=12, count, stamp_s, epoch,
      ultrasound_count, wrist_count, overhead_count, reserved=0
  - ``count`` x 12-byte records: ``<hhhBBBBBB``
      x_0p1mm, y_0p1mm, z_0p1mm (page-local int16 in 0.1 mm units, ±3.27 m)
      r, g, b (uint8)
      alpha (uint8, base opacity / acoustic strength before client age fade)
      radius_0p1mm (uint8, Gaussian sigma in 0.1 mm units, 0.1..25.5 mm)
      meta (uint8: bits 0..1 = source id, bits 2..7 = age bucket 0..63 over 3.5*tau)
"""

from __future__ import annotations

import math
import struct
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

SCHEMA = "tatbot.kiosk-splats/1"
TOPIC = "tatbot/display/kiosk/splats"
CLEAR_TOPIC = "tatbot/display/kiosk/splats/clear"
MAGIC = b"TBSP"
VERSION = 1
HEADER_STRUCT = struct.Struct("<4sBBHIdIHHHH")
HEADER_BYTES = HEADER_STRUCT.size  # 32
SPLAT_DTYPE = np.dtype(
    [
        ("x", "<i2"),
        ("y", "<i2"),
        ("z", "<i2"),
        ("r", "u1"),
        ("g", "u1"),
        ("b", "u1"),
        ("a", "u1"),
        ("rad", "u1"),
        ("meta", "u1"),
    ]
)
SPLAT_BYTES = SPLAT_DTYPE.itemsize  # 12

SOURCE_ULTRASOUND = 0
SOURCE_WRIST_D405 = 1
SOURCE_OVERHEAD_D555 = 2

FLAG_PAGE_FRAME = 1 << 0
FLAG_HAS_ULTRASOUND = 1 << 1
FLAG_HAS_WRIST = 1 << 2
FLAG_HAS_OVERHEAD = 1 << 3

# Voxel key bit-packing: 21 bits signed per axis (offset by 1<<20 -> ±1,048,575 voxels/axis).
_KEY_BIAS = 1 << 20
_KEY_MASK = (1 << 21) - 1


@dataclass(frozen=True)
class LayerConfig:
    source: int
    voxel_m: float
    radius_m: float
    tau_s: float
    max_splats: int
    ema_alpha: float
    roi_xy_m: float
    roi_z_min_m: float
    roi_z_max_m: float


DEFAULT_LAYERS: dict[int, LayerConfig] = {
    SOURCE_ULTRASOUND: LayerConfig(
        source=SOURCE_ULTRASOUND,
        voxel_m=0.0008,
        radius_m=0.0012,
        tau_s=90.0,
        max_splats=14_000,
        ema_alpha=0.28,
        roi_xy_m=0.15,
        roi_z_min_m=-0.160,
        roi_z_max_m=0.012,
    ),
    SOURCE_WRIST_D405: LayerConfig(
        source=SOURCE_WRIST_D405,
        voxel_m=0.0018,
        radius_m=0.0026,
        tau_s=24.0,
        max_splats=6_000,
        ema_alpha=0.40,
        roi_xy_m=0.14,
        roi_z_min_m=-0.060,
        roi_z_max_m=0.024,
    ),
    SOURCE_OVERHEAD_D555: LayerConfig(
        source=SOURCE_OVERHEAD_D555,
        voxel_m=0.0035,
        radius_m=0.0052,
        tau_s=6.0,
        max_splats=4_000,
        ema_alpha=0.50,
        roi_xy_m=0.18,
        roi_z_min_m=-0.090,
        roi_z_max_m=0.024,
    ),
}


def acoustic_transfer(intensity: np.ndarray, depth_m: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Map B-mode greyscale (0..255) and optional subsurface depth (m, positive down) to (rgb, alpha).

    Low speckle stays transparent; shallow dermis reads warm, mid-depth fascia/vessels glow in
    tatbot's purple, and deep cortical bone brightens to luminous warm white.
    """
    v = np.clip(np.asarray(intensity, dtype=np.float32), 0.0, 255.0)
    t = np.clip((v - 26.0) / 229.0, 0.0, 1.0)
    # Base intensity palette: deep purple -> tatbot's #c7b4fb -> the palette's ink white.
    r = np.where(t < 0.55, 78.0 + 121.0 * (t / 0.55), 199.0 + 45.0 * ((t - 0.55) / 0.45))
    g = np.where(t < 0.55, 60.0 + 120.0 * (t / 0.55), 180.0 + 62.0 * ((t - 0.55) / 0.45))
    b = np.where(t < 0.55, 140.0 + 111.0 * (t / 0.55), 251.0 - 15.0 * ((t - 0.55) / 0.45))
    if depth_m is not None:
        d_mm = np.clip(np.asarray(depth_m, dtype=np.float32) * 1000.0, 0.0, 40.0)
        # Warm shallow dermis (0..3.5 mm), cool mid-tissue (3.5..12 mm), crisp pale-gold deep bone (>12 mm).
        shallow = np.clip(1.0 - d_mm / 3.8, 0.0, 1.0)
        deep = np.clip((d_mm - 11.0) / 8.0, 0.0, 1.0)
        r = r * (1.0 - 0.45 * shallow) + 238.0 * (0.45 * shallow) + 22.0 * deep * t
        g = g * (1.0 - 0.20 * shallow) + 178.0 * (0.20 * shallow) + 10.0 * deep * t
        b = b * (1.0 - 0.35 * shallow) + 140.0 * (0.35 * shallow) - 18.0 * deep * t
    rgb = np.column_stack((r, g, b)).clip(0, 255).astype(np.uint8)
    alpha = np.where(v < 26.0, 0.0, 35.0 + 215.0 * (t ** 1.35)).clip(0, 255).astype(np.uint8)
    return rgb, alpha


def _pack_keys(ijk: np.ndarray) -> np.ndarray:
    ix = (ijk[:, 0].astype(np.int64) + _KEY_BIAS) & _KEY_MASK
    iy = (ijk[:, 1].astype(np.int64) + _KEY_BIAS) & _KEY_MASK
    iz = (ijk[:, 2].astype(np.int64) + _KEY_BIAS) & _KEY_MASK
    return (ix << 42) | (iy << 21) | iz


class _VoxelLayer:
    """Sparse, decaying page-frame voxel table for one sensor source."""

    def __init__(self, cfg: LayerConfig) -> None:
        self.cfg = cfg
        self.keys = np.empty(0, dtype=np.int64)
        self.pos = np.empty((0, 3), dtype=np.float32)
        self.rgb = np.empty((0, 3), dtype=np.float32)
        self.alpha = np.empty(0, dtype=np.float32)
        self.seen_s = np.empty(0, dtype=np.float64)

    def clear(self) -> None:
        self.keys = np.empty(0, dtype=np.int64)
        self.pos = np.empty((0, 3), dtype=np.float32)
        self.rgb = np.empty((0, 3), dtype=np.float32)
        self.alpha = np.empty(0, dtype=np.float32)
        self.seen_s = np.empty(0, dtype=np.float64)

    def add(
        self,
        points_page_m: np.ndarray,
        rgb: np.ndarray,
        alpha: np.ndarray,
        stamp_s: float,
    ) -> int:
        pts = np.asarray(points_page_m, dtype=np.float32).reshape(-1, 3)
        if len(pts) == 0:
            return 0
        cols = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
        al = np.asarray(alpha, dtype=np.float32).reshape(-1)
        cfg = self.cfg
        mask = (
            np.isfinite(pts).all(axis=1)
            & (np.abs(pts[:, 0]) <= cfg.roi_xy_m)
            & (np.abs(pts[:, 1]) <= cfg.roi_xy_m)
            & (pts[:, 2] >= cfg.roi_z_min_m)
            & (pts[:, 2] <= cfg.roi_z_max_m)
            & (al > 1.0)
        )
        if not mask.any():
            return 0
        pts, cols, al = pts[mask], cols[mask], al[mask]
        ijk = np.floor(pts / cfg.voxel_m).astype(np.int64)
        raw_keys = _pack_keys(ijk)
        uniq_keys, inv, counts = np.unique(raw_keys, return_inverse=True, return_counts=True)
        n_new = len(uniq_keys)
        inv_counts = (1.0 / counts).astype(np.float32)
        new_pos = np.column_stack(
            [np.bincount(inv, weights=pts[:, ax], minlength=n_new) * inv_counts for ax in range(3)]
        ).astype(np.float32)
        new_rgb = np.column_stack(
            [np.bincount(inv, weights=cols[:, c], minlength=n_new) * inv_counts for c in range(3)]
        ).astype(np.float32)
        new_al = (np.bincount(inv, weights=al, minlength=n_new) * inv_counts).astype(np.float32)

        if len(self.keys) == 0:
            self.keys = uniq_keys
            self.pos = new_pos
            self.rgb = new_rgb
            self.alpha = new_al
            self.seen_s = np.full(n_new, stamp_s, dtype=np.float64)
        else:
            idx = np.searchsorted(self.keys, uniq_keys)
            matched = (idx < len(self.keys)) & (self.keys[np.minimum(idx, len(self.keys) - 1)] == uniq_keys)
            if matched.any():
                hit = idx[matched]
                w = cfg.ema_alpha
                self.pos[hit] = (1.0 - w) * self.pos[hit] + w * new_pos[matched]
                self.rgb[hit] = (1.0 - w) * self.rgb[hit] + w * new_rgb[matched]
                self.alpha[hit] = (1.0 - w) * self.alpha[hit] + w * new_al[matched]
                self.seen_s[hit] = np.maximum(self.seen_s[hit], stamp_s)
            fresh = ~matched
            if fresh.any():
                merged_keys = np.concatenate((self.keys, uniq_keys[fresh]))
                order = np.argsort(merged_keys, kind="mergesort")
                self.keys = merged_keys[order]
                self.pos = np.concatenate((self.pos, new_pos[fresh]))[order]
                self.rgb = np.concatenate((self.rgb, new_rgb[fresh]))[order]
                self.alpha = np.concatenate((self.alpha, new_al[fresh]))[order]
                self.seen_s = np.concatenate(
                    (self.seen_s, np.full(int(fresh.sum()), stamp_s, dtype=np.float64))
                )[order]

        self.prune(stamp_s)
        return n_new

    def prune(self, now_s: float) -> None:
        if len(self.keys) == 0:
            return
        max_age = self.cfg.tau_s * 3.5
        age = np.maximum(0.0, now_s - self.seen_s)
        keep = age < max_age
        if not keep.all():
            self.keys = self.keys[keep]
            self.pos = self.pos[keep]
            self.rgb = self.rgb[keep]
            self.alpha = self.alpha[keep]
            self.seen_s = self.seen_s[keep]
        if len(self.keys) > self.cfg.max_splats:
            # Retain highest score = alpha * exp(-age / tau), preserving sort order by key.
            age = np.maximum(0.0, now_s - self.seen_s)
            score = self.alpha * np.exp(-age / self.cfg.tau_s)
            top = np.argpartition(score, -self.cfg.max_splats)[-self.cfg.max_splats :]
            top.sort()
            self.keys = self.keys[top]
            self.pos = self.pos[top]
            self.rgb = self.rgb[top]
            self.alpha = self.alpha[top]
            self.seen_s = self.seen_s[top]

    def pack_records(self, now_s: float) -> np.ndarray:
        self.prune(now_s)
        n = len(self.keys)
        if n == 0:
            return np.empty(0, dtype=SPLAT_DTYPE)
        out = np.empty(n, dtype=SPLAT_DTYPE)
        out["x"] = np.clip(np.rint(self.pos[:, 0] * 10_000.0), -32767, 32767).astype("<i2")
        out["y"] = np.clip(np.rint(self.pos[:, 1] * 10_000.0), -32767, 32767).astype("<i2")
        out["z"] = np.clip(np.rint(self.pos[:, 2] * 10_000.0), -32767, 32767).astype("<i2")
        out["r"] = np.clip(np.rint(self.rgb[:, 0]), 0, 255).astype("u1")
        out["g"] = np.clip(np.rint(self.rgb[:, 1]), 0, 255).astype("u1")
        out["b"] = np.clip(np.rint(self.rgb[:, 2]), 0, 255).astype("u1")
        out["a"] = np.clip(np.rint(self.alpha), 0, 255).astype("u1")
        rad_u8 = max(1, min(255, int(round(self.cfg.radius_m * 10_000.0))))
        out["rad"] = rad_u8
        age = np.maximum(0.0, now_s - self.seen_s)
        age_bucket = np.clip(np.rint((age / (self.cfg.tau_s * 3.5)) * 63.0), 0, 63).astype("u1")
        out["meta"] = (np.uint8(self.cfg.source & 0x03) | (age_bucket << np.uint8(2))).astype("u1")
        return out


def _transform_points(matrix_4x4: np.ndarray, points: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix_4x4, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return (pts @ m[:3, :3].T + m[:3, 3]).astype(np.float32)


class TransientSplatField:
    """Thread-safe multi-sensor page-frame splat accumulator."""

    def __init__(self, layers: dict[int, LayerConfig] | None = None) -> None:
        cfg_map = layers or DEFAULT_LAYERS
        self._lock = threading.Lock()
        self._layers = {src: _VoxelLayer(cfg) for src, cfg in cfg_map.items()}
        self._epoch = 1

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def reset(self) -> int:
        with self._lock:
            for layer in self._layers.values():
                layer.clear()
            self._epoch += 1
            return self._epoch

    def add_ultrasound_world(
        self,
        points_world_m: np.ndarray,
        intensity: np.ndarray,
        world_from_page: np.ndarray | None,
        stamp_s: float,
        *,
        depth_m: np.ndarray | None = None,
    ) -> int:
        """Transform world-frame ultrasound pixels into page frame and accumulate."""
        if world_from_page is None or len(points_world_m) == 0:
            return 0
        page_from_world = np.linalg.inv(np.asarray(world_from_page, dtype=np.float64))
        pts_page = _transform_points(page_from_world, points_world_m)
        return self.add_ultrasound_page(pts_page, intensity, stamp_s, depth_m=depth_m)

    def add_ultrasound_page(
        self,
        points_page_m: np.ndarray,
        intensity: np.ndarray,
        stamp_s: float,
        *,
        depth_m: np.ndarray | None = None,
    ) -> int:
        pts = np.asarray(points_page_m, dtype=np.float32).reshape(-1, 3)
        if depth_m is None:
            depth_m = np.maximum(0.0, -pts[:, 2]) if len(pts) else None
        rgb, alpha = acoustic_transfer(intensity, depth_m=depth_m)
        with self._lock:
            return self._layers[SOURCE_ULTRASOUND].add(pts, rgb, alpha, stamp_s)

    def add_depth_world(
        self,
        source: int,
        points_world_m: np.ndarray,
        rgb: np.ndarray,
        world_from_page: np.ndarray | None,
        stamp_s: float,
        base_alpha: float | None = None,
    ) -> int:
        """Transform world-frame depth cloud into page frame and accumulate."""
        if world_from_page is None or len(points_world_m) == 0:
            return 0
        page_from_world = np.linalg.inv(np.asarray(world_from_page, dtype=np.float64))
        pts_page = _transform_points(page_from_world, points_world_m)
        return self.add_depth_page(source, pts_page, rgb, stamp_s, base_alpha=base_alpha)

    def add_depth_page(
        self,
        source: int,
        points_page_m: np.ndarray,
        rgb: np.ndarray,
        stamp_s: float,
        base_alpha: float | None = None,
    ) -> int:
        if source not in self._layers or len(points_page_m) == 0:
            return 0
        alpha_val = base_alpha if base_alpha is not None else (175.0 if source == SOURCE_WRIST_D405 else 110.0)
        alpha = np.full(len(points_page_m), alpha_val, dtype=np.float32)
        with self._lock:
            return self._layers[source].add(points_page_m, rgb, alpha, stamp_s)

    def pack(self, now_s: float) -> bytes:
        """Serialize all live splats into the compact ``tatbot.kiosk-splats/1`` binary blob."""
        with self._lock:
            rec_us = self._layers[SOURCE_ULTRASOUND].pack_records(now_s)
            rec_wr = self._layers[SOURCE_WRIST_D405].pack_records(now_s)
            rec_ov = self._layers[SOURCE_OVERHEAD_D555].pack_records(now_s)
            epoch = self._epoch
        total = len(rec_us) + len(rec_wr) + len(rec_ov)
        flags = FLAG_PAGE_FRAME
        if len(rec_us):
            flags |= FLAG_HAS_ULTRASOUND
        if len(rec_wr):
            flags |= FLAG_HAS_WRIST
        if len(rec_ov):
            flags |= FLAG_HAS_OVERHEAD
        header = HEADER_STRUCT.pack(
            MAGIC,
            VERSION,
            flags,
            SPLAT_BYTES,
            total,
            float(now_s),
            int(epoch),
            min(65535, len(rec_us)),
            min(65535, len(rec_wr)),
            min(65535, len(rec_ov)),
            0,
        )
        if total == 0:
            return header
        return header + rec_us.tobytes() + rec_wr.tobytes() + rec_ov.tobytes()


def unpack(blob: bytes) -> dict[str, Any]:
    """Decode a ``tatbot.kiosk-splats/1`` binary blob into header metadata and NumPy arrays."""
    if len(blob) < HEADER_BYTES:
        raise ValueError(f"splat blob too short ({len(blob)} < {HEADER_BYTES})")
    magic, version, flags, stride, count, stamp_s, epoch, c_us, c_wr, c_ov, _ = HEADER_STRUCT.unpack_from(blob, 0)
    if magic != MAGIC or version != VERSION or stride != SPLAT_BYTES:
        raise ValueError(f"invalid splat header: magic={magic!r} version={version} stride={stride}")
    expected = HEADER_BYTES + count * SPLAT_BYTES
    if len(blob) != expected:
        raise ValueError(f"splat payload length {len(blob)} != expected {expected}")
    rec = np.frombuffer(blob, dtype=SPLAT_DTYPE, offset=HEADER_BYTES, count=count)
    xyz_m = np.column_stack((rec["x"], rec["y"], rec["z"])).astype(np.float32) * 1e-4
    rgb = np.column_stack((rec["r"], rec["g"], rec["b"])).astype(np.uint8)
    source = (rec["meta"] & 0x03).astype(np.uint8)
    age_norm = ((rec["meta"] >> 2) & 0x3F).astype(np.float32) / 63.0
    return {
        "schema": SCHEMA,
        "flags": int(flags),
        "count": int(count),
        "stamp_s": float(stamp_s),
        "epoch": int(epoch),
        "counts": {
            "ultrasound": int(c_us),
            "wrist": int(c_wr),
            "overhead": int(c_ov),
        },
        "xyz_m": xyz_m,
        "rgb": rgb,
        "alpha": rec["a"].copy(),
        "radius_m": rec["rad"].astype(np.float32) * 1e-4,
        "source": source,
        "age_norm": age_norm,
    }


def is_valid_blob(blob: bytes) -> bool:
    if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) < HEADER_BYTES:
        return False
    magic, version, _, stride, count, stamp_s, *_ = HEADER_STRUCT.unpack_from(blob, 0)
    return (
        magic == MAGIC
        and version == VERSION
        and stride == SPLAT_BYTES
        and math.isfinite(stamp_s)
        and len(blob) == HEADER_BYTES + count * SPLAT_BYTES
    )
