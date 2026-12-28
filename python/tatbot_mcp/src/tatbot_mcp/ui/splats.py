"""Binary transient splat relay and deterministic mock simulator for the kiosk UI.

Relays ``tatbot.kiosk-splats/1`` (``TBSP``) binary blobs from ``tatbot/display/kiosk/splats``
(raw or zlib-compressed on Zenoh) to the kiosk's ``GET /api/scene/splats`` endpoint, with a
monotonically increasing version counter notified over SSE so the browser fetches an
``ArrayBuffer`` directly without JSON/base64 parsing.

Pure stdlib so ``tatbot-mcp`` keeps zero numpy/contract dependencies.
"""

from __future__ import annotations

import math
import struct
import threading
import zlib

TOPIC = "tatbot/display/kiosk/splats"
CLEAR_TOPIC = "tatbot/display/kiosk/splats/clear"
MAGIC = b"TBSP"
VERSION = 1
HEADER_STRUCT = struct.Struct("<4sBBHIdIHHHH")
HEADER_BYTES = HEADER_STRUCT.size  # 32
SPLAT_STRUCT = struct.Struct("<hhhBBBBBB")
SPLAT_BYTES = SPLAT_STRUCT.size  # 12

SOURCE_ULTRASOUND = 0
SOURCE_WRIST_D405 = 1
SOURCE_OVERHEAD_D555 = 2

FLAG_PAGE_FRAME = 1 << 0
FLAG_HAS_ULTRASOUND = 1 << 1
FLAG_HAS_WRIST = 1 << 2
FLAG_HAS_OVERHEAD = 1 << 3


def _is_valid_tbsp(blob: bytes) -> bool:
    if len(blob) < HEADER_BYTES:
        return False
    magic, version, _, stride, count, stamp_s, *_ = HEADER_STRUCT.unpack_from(blob, 0)
    return (
        magic == MAGIC
        and version == VERSION
        and stride == SPLAT_BYTES
        and math.isfinite(stamp_s)
        and len(blob) == HEADER_BYTES + count * SPLAT_BYTES
    )


def decode_wire_blob(payload: bytes) -> bytes | None:
    """Accept raw ``TBSP`` or zlib-compressed ``TBSP`` from Zenoh and return validated raw bytes."""
    raw = bytes(payload)
    if not raw:
        return None
    if not raw.startswith(MAGIC):
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            return None
    return raw if _is_valid_tbsp(raw) else None


class SplatRelay:
    """Thread-safe holder for the newest validated ``TBSP`` splat blob and its version."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._blob: bytes | None = None
        self._version = 0

    def put_wire(self, payload: bytes) -> bool:
        raw = decode_wire_blob(payload)
        if raw is None:
            return False
        with self._lock:
            self._blob = raw
            self._version += 1
        return True

    def put_raw(self, raw: bytes) -> bool:
        if not _is_valid_tbsp(raw):
            return False
        with self._lock:
            self._blob = raw
            self._version += 1
        return True

    def clear(self) -> None:
        with self._lock:
            self._blob = None
            self._version += 1

    def version(self) -> int:
        with self._lock:
            return self._version

    def snapshot(self) -> tuple[int, bytes | None]:
        with self._lock:
            return self._version, self._blob


def _acoustic_rgba(val: float, depth_m: float = 0.008) -> tuple[int, int, int, int]:
    v = max(0.0, min(255.0, val))
    if v < 26.0:
        return 0, 0, 0, 0
    t = (v - 26.0) / 229.0
    if t < 0.55:
        u = t / 0.55
        r, g, b = 78.0 + 121.0 * u, 60.0 + 120.0 * u, 140.0 + 111.0 * u
    else:
        u = (t - 0.55) / 0.45
        r, g, b = 199.0 + 45.0 * u, 180.0 + 62.0 * u, 251.0 - 15.0 * u
    d_mm = max(0.0, min(40.0, depth_m * 1000.0))
    shallow = max(0.0, min(1.0, 1.0 - d_mm / 3.8))
    deep = max(0.0, min(1.0, (d_mm - 11.0) / 8.0))
    r = r * (1.0 - 0.45 * shallow) + 238.0 * (0.45 * shallow) + 22.0 * deep * t
    g = g * (1.0 - 0.20 * shallow) + 178.0 * (0.20 * shallow) + 10.0 * deep * t
    b = b * (1.0 - 0.35 * shallow) + 140.0 * (0.35 * shallow) - 18.0 * deep * t
    alpha = 35.0 + 215.0 * (t ** 1.35)
    return (
        max(0, min(255, int(r))),
        max(0, min(255, int(g))),
        max(0, min(255, int(b))),
        min(255, int(alpha)),
    )


class MockSplatSimulator:
    """Deterministic multi-sensor mock generator for offline kiosk iteration and testing.

    Accumulates simulated overhead D555 limb envelope, wrist D405 fine skin patch around
    the moving tip, and subsurface B-mode ultrasound echoes (dermis, fat, vessel, fascia,
    and curved cortical bone) with realistic per-source exponential decay.
    """

    def __init__(self) -> None:
        self._us: dict[tuple[int, int, int], tuple[float, float, float, int, int, int, int, float]] = {}
        self._wrist: dict[tuple[int, int, int], tuple[float, float, float, int, int, int, int, float]] = {}
        self._overhead: dict[tuple[int, int, int], tuple[float, float, float, int, int, int, int, float]] = {}
        self._last_emit_s = -1e9
        self._epoch = 1

    def reset(self) -> None:
        self._us.clear()
        self._wrist.clear()
        self._overhead.clear()
        self._epoch += 1

    def _skin_z(self, x: float, y: float, r_cyl: float) -> float:
        cx = max(-r_cyl * 0.85, min(r_cyl * 0.85, x))
        return math.sqrt(r_cyl * r_cyl - cx * cx) - r_cyl - 0.00055 * (y / 0.04) ** 2

    def _step_overhead(self, r_cyl: float, now_s: float) -> None:
        for iy in range(-18, 19):
            y = iy * 0.0045
            for ix in range(-11, 12):
                x = ix * 0.0045
                if abs(x) > r_cyl * 0.86:
                    continue
                jitter = 0.0005 * math.sin(ix * 1.7 + iy * 2.3 + now_s * 1.1)
                z = self._skin_z(x, y, r_cyl) + jitter
                shade = 0.84 + 0.16 * max(0.0, 1.0 - abs(x) / r_cyl)
                self._overhead[(ix, iy, 0)] = (
                    x, y, z, int(165 * shade), int(152 * shade), int(162 * shade), 108, now_s,
                )

    def _step_wrist(self, tx: float, ty: float, r_cyl: float, now_s: float) -> None:
        for dy_i in range(-10, 11):
            y = ty + dy_i * 0.0022
            if abs(y) > 0.072:
                continue
            for dx_i in range(-10, 11):
                x = tx + dx_i * 0.0022
                if math.hypot(x - tx, y - ty) > 0.024 or abs(x) > r_cyl * 0.84:
                    continue
                z = self._skin_z(x, y, r_cyl) + 0.00015 * math.cos(x * 190.0 + y * 130.0)
                kx, ky = round(x / 0.0018), round(y / 0.0018)
                self._wrist[(kx, ky, 0)] = (x, y, z, 220, 174, 146, 178, now_s)

    def _mock_echo(self, x: float, ty: float, depth: float, bone_depth: float, ix: int, iz: int) -> float:
        speckle = 0.72 + 0.56 * (((ix * 73 + iz * 151 + round(ty * 1000) * 37) & 255) / 255.0)
        if depth < 0.0022:
            base = 175.0
        elif abs(depth - 0.0085) < 0.0010:
            base = 148.0
        elif abs(depth - bone_depth) < 0.0014:
            base = 242.0
        elif depth > bone_depth + 0.0014:
            base = 12.0
        else:
            base = 52.0 if depth < 0.008 else 86.0
        vessel = math.hypot(x - 0.008 - 0.002 * math.sin(ty * 30.0), depth - 0.0052)
        if vessel < 0.0020:
            base = 8.0
        elif vessel < 0.0028:
            base = 195.0
        return base * speckle

    def _step_ultrasound(self, tx: float, ty: float, r_cyl: float, now_s: float) -> None:
        for ix in range(-14, 15):
            x = tx + ix * 0.0013
            if abs(x) > r_cyl * 0.82:
                continue
            surf = self._skin_z(x, ty, r_cyl)
            bone_depth = 0.0145 + 0.0045 * ((x / 0.025) ** 2) + 0.0012 * math.sin(ty * 45.0)
            for iz in range(1, 24):
                depth = iz * 0.0011
                z = surf - depth
                r, g, b, a = _acoustic_rgba(self._mock_echo(x, ty, depth, bone_depth, ix, iz), depth)
                if a > 1:
                    self._us[(round(x / 0.001), round(ty / 0.001), round(z / 0.001))] = (
                        x, ty, z, r, g, b, a, now_s,
                    )

    def step(self, tip_xy: tuple[float, float], radius_m: float, now_s: float, *, force: bool = False) -> bytes | None:
        """Advance the mock sensors at ~2.5 Hz and return a fresh ``TBSP`` binary blob."""
        if not force and (now_s - self._last_emit_s) < 0.4:
            return None
        self._last_emit_s = now_s
        tx, ty = float(tip_xy[0]), float(tip_xy[1])
        r_cyl = max(radius_m, 0.032)
        self._step_overhead(r_cyl, now_s)
        self._step_wrist(tx, ty, r_cyl, now_s)
        self._step_ultrasound(tx, ty, r_cyl, now_s)
        return self._pack(now_s)

    def _pack(self, now_s: float) -> bytes:
        def pack_layer(
            store: dict[tuple[int, int, int], tuple[float, float, float, int, int, int, int, float]],
            source: int,
            tau_s: float,
            rad_0p1mm: int,
            max_n: int,
        ) -> tuple[int, bytearray]:
            max_age = tau_s * 3.5
            expired = [k for k, v in store.items() if (now_s - v[7]) >= max_age]
            for k in expired:
                del store[k]
            items = list(store.values())
            if len(items) > max_n:
                items.sort(key=lambda v: v[6] * math.exp(-max(0.0, now_s - v[7]) / tau_s), reverse=True)
                items = items[:max_n]
            buf = bytearray(len(items) * SPLAT_BYTES)
            offset = 0
            for x, y, z, r, g, b, a, seen in items:
                age = max(0.0, now_s - seen)
                age_bucket = min(63, max(0, int(round((age / max_age) * 63.0))))
                meta = (source & 0x03) | (age_bucket << 2)
                SPLAT_STRUCT.pack_into(
                    buf,
                    offset,
                    max(-32767, min(32767, int(round(x * 10_000.0)))),
                    max(-32767, min(32767, int(round(y * 10_000.0)))),
                    max(-32767, min(32767, int(round(z * 10_000.0)))),
                    r,
                    g,
                    b,
                    a,
                    rad_0p1mm,
                    meta,
                )
                offset += SPLAT_BYTES
            return len(items), buf

        c_us, b_us = pack_layer(self._us, SOURCE_ULTRASOUND, 90.0, 12, 8000)
        c_wr, b_wr = pack_layer(self._wrist, SOURCE_WRIST_D405, 24.0, 26, 3500)
        c_ov, b_ov = pack_layer(self._overhead, SOURCE_OVERHEAD_D555, 6.0, 52, 2000)
        total = c_us + c_wr + c_ov
        flags = FLAG_PAGE_FRAME
        if c_us:
            flags |= FLAG_HAS_ULTRASOUND
        if c_wr:
            flags |= FLAG_HAS_WRIST
        if c_ov:
            flags |= FLAG_HAS_OVERHEAD
        header = HEADER_STRUCT.pack(
            MAGIC, VERSION, flags, SPLAT_BYTES, total, float(now_s), self._epoch, c_us, c_wr, c_ov, 0
        )
        return header + bytes(b_us) + bytes(b_wr) + bytes(b_ov)
