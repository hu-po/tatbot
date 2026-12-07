"""Pure-stdlib minimal RGB PNG generator for mock/sim synthetic camera observations."""

from __future__ import annotations

import struct
import zlib


def _chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def make_synthetic_png(
    *,
    width: int = 96,
    height: int = 64,
    bg_rgb: tuple[int, int, int] = (24, 34, 48),
    accent_rgb: tuple[int, int, int] = (34, 197, 94),
) -> bytes:
    """Render a tiny valid RGB PNG with a top status bar and center registration cross."""
    rows = bytearray()
    cx, cy = width // 2, height // 2
    for y in range(height):
        rows.append(0)  # PNG filter type 0 (None)
        for x in range(width):
            is_accent = y < 8 or abs(x - cx) <= 1 or abs(y - cy) <= 1
            r, g, b = accent_rgb if is_accent else bg_rgb
            rows.extend((r, g, b))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")
