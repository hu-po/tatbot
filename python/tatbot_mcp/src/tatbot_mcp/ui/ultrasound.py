"""The kiosk's ultrasound feed: the newest probe picture, compounded sweep and probe state, relayed as SSE events.

The live scene bridge reads ``tatbot.kiosk-ultrasound/1`` from the tatbot bus (``ros/tatbot_rerun`` builds
the messages from the stack's ultrasound topics); the mock scene draws a fixed synthetic picture under its
mock tip once an ultrasound surface task is loaded, with a probe that streams on the skin. The status relay keeps
the node's advisory exposure clocks and guidance for the kiosk. Display only.
"""

from __future__ import annotations

import base64
import functools
import math
import struct
import threading
import zlib
from typing import Any

TOPIC = "tatbot/display/kiosk/ultrasound"
VOLUME_TOPIC = "tatbot/display/kiosk/ultrasound_volume"
STATUS_TOPIC = "tatbot/display/kiosk/ultrasound_status"
SCHEMA = "tatbot.kiosk-ultrasound/1"
EXPOSURE_LEVELS = ("ok", "check_face_temp", "long_session")


def exposure_status(message: dict[str, Any]) -> dict[str, Any] | None:
    """The node's advisory exposure clocks in the kiosk status, with no control meaning."""
    value = message.get("exposure")
    if not isinstance(value, dict):
        return None
    continuous_value, session_value = value.get("continuous_s", 0.0), value.get("session_s", 0.0)
    if isinstance(continuous_value, bool) or isinstance(session_value, bool):
        return None
    try:
        continuous, session = float(continuous_value), float(session_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(continuous) or not math.isfinite(session):
        return None
    continuous, session = max(0.0, continuous), max(0.0, session)
    level = str(value.get("level", "ok"))
    if level not in EXPOSURE_LEVELS:
        return None
    guidance = value.get("guidance", "")
    return {"continuous_s": round(continuous, 1), "session_s": round(session, 1), "level": level,
            "guidance": guidance if isinstance(guidance, str) else "", "advisory": True}


class UltrasoundRelay:
    """The newest picture, sweep and probe state with a version each, so the SSE stream sends only what changed."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.picture: dict[str, Any] | None = None
        self.volume: dict[str, Any] | None = None
        self.status: dict[str, Any] | None = None
        self.picture_version = 0
        self.volume_version = 0
        self.status_version = 0

    def put_picture(self, message: dict[str, Any]) -> None:
        if message.get("schema") != SCHEMA or not str(message.get("png", "")).startswith("data:image/png;base64,"):
            return
        with self._lock:
            self.picture, self.picture_version = message, self.picture_version + 1

    def put_volume(self, message: dict[str, Any]) -> None:
        if message.get("schema") != SCHEMA or message.get("kind") != "volume":
            return
        with self._lock:
            self.volume, self.volume_version = message, self.volume_version + 1

    def drop_volume(self) -> None:
        with self._lock:
            self.volume = None

    def put_status(self, message: dict[str, Any]) -> None:
        if message.get("schema") != SCHEMA or message.get("kind") != "status":
            return
        message = dict(message)
        exposure = exposure_status(message)
        if exposure is not None:
            message["exposure"] = exposure
        else:
            message.pop("exposure", None)
        with self._lock:
            self.status, self.status_version = message, self.status_version + 1

    def snapshot(self) -> tuple[int, dict[str, Any] | None, int, dict[str, Any] | None]:
        with self._lock:
            return self.picture_version, self.picture, self.volume_version, self.volume

    def status_snapshot(self) -> tuple[int, dict[str, Any] | None]:
        with self._lock:
            return self.status_version, self.status


FLOW_MODES = ("b", "colour", "power")
_YELLOW = (220, 220, 40)
_TOWARD = (220, 40, 40)
_AWAY = (40, 70, 220)
_POWER = (230, 150, 30)


def normalize_flow_mode(mode: str) -> str:
    """Accept b / colour / color / power. Raise ValueError otherwise."""
    word = str(mode or "").strip().lower()
    if word == "color":
        word = "colour"
    if word not in FLOW_MODES:
        raise ValueError("mode must be b, colour, or power")
    return word


def _png(rows: list[bytes], width: int, height: int) -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    colour_type = 2 if rows and len(rows[0]) == 3 * width else 0
    raw = b"".join(b"\x00" + row for row in rows)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, colour_type, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _bmode_level(c: int, r: int, width: int, height: int) -> int:
    """One greyscale B-mode sample of the phantom forearm: skin, fat, vessel, muscle, bone."""
    depth = 40.0 * r / (height - 1)
    x = 38.4 * (c / (width - 1) - 0.5)
    speckle = ((c * 73 + r * 151) * 2654435761 % 4294967296) / 4294967296
    level = 30 if depth < 0.4 else (120 if depth < 2.0 else (45 if depth < 8.0 else (85 if depth < 22 else 20)))
    if abs(depth - 0.2) < 0.4 or abs(depth - 22.0) < 0.5:
        level = 235
    vessel = math.hypot(x - 4.0, depth - 5.0)
    if vessel < 2.2:
        level = 8
    elif vessel < 2.6:
        level = 200
    return max(0, min(255, int(level * (0.55 + 0.9 * speckle))))


def _in_colour_box(x: float, depth: float) -> bool:
    return -3.0 <= x <= 11.0 and 1.5 <= depth <= 11.0


def _on_colour_box(x: float, depth: float, pixel_mm: float = 0.4) -> bool:
    """A 1 px yellow outline of the colour box around the vessel."""
    if not _in_colour_box(x, depth):
        return False
    return (x < -3.0 + pixel_mm or x > 11.0 - pixel_mm
            or depth < 1.5 + pixel_mm or depth > 11.0 - pixel_mm)


def _flow_rgb(x: float, depth: float, grey: int, mode: str) -> tuple[int, int, int]:
    """B-mode grey with a yellow box and directional (or power) flow in the vessel lumen."""
    if _on_colour_box(x, depth):
        return _YELLOW
    if math.hypot(x - 4.0, depth - 5.0) < 2.2:
        if mode == "power":
            return _POWER
        return _TOWARD if x < 4.0 else _AWAY
    return (grey, grey, grey)


@functools.lru_cache(maxsize=3)
def _mock_picture(width: int = 96, height: int = 100, mode: str = "b") -> str:
    """Skin line, dermis, fat with a vessel, muscle and a bone line, with a fixed speckle: 38.4 x 40 mm."""
    mode = normalize_flow_mode(mode)
    rows = []
    for r in range(height):
        depth = 40.0 * r / (height - 1)
        if mode == "b":
            row = bytearray(width)
            for c in range(width):
                row[c] = _bmode_level(c, r, width, height)
            rows.append(bytes(row))
            continue
        row = bytearray(3 * width)
        for c in range(width):
            x = 38.4 * (c / (width - 1) - 0.5)
            rgb = _flow_rgb(x, depth, _bmode_level(c, r, width, height), mode)
            row[3 * c:3 * c + 3] = bytes(rgb)
        rows.append(bytes(row))
    return _png(rows, width, height)


def _mock_uv(x_mm: float, z_mm: float, pixel_mm: float = 0.4, x0_mm: float = -19.2, z0_mm: float = 0.0,
             width: int = 96, height: int = 100) -> list[float]:
    """Texture coordinates matching tatbot_contracts.kiosk_ultrasound.mesh_uv for the mock picture."""
    return [round(((x_mm - x0_mm) / pixel_mm + 0.5) / width, 4),
            round(((z_mm - z0_mm) / pixel_mm + 0.5) / height, 4)]


def _mock_labels() -> list[dict[str, Any]]:
    """Display-only Bone, Vessel and Muscle marks for the phantom-style mock picture. No medical claim."""
    return [
        {"kind": "bone", "text": "Bone", "uv": _mock_uv(0.0, 22.0), "depth_mm": 22.0, "display_only": True},
        {"kind": "vessel", "text": "Vessel", "uv": _mock_uv(4.0, 5.0), "depth_mm": 5.0, "display_only": True,
         "r_mm": 2.2},
        {"kind": "muscle", "text": "Muscle", "uv": _mock_uv(-6.0, 14.0), "depth_mm": 14.0, "display_only": True},
    ]


def mock_message(tip_m: list[float], surface_z_m: float, t_s: float, mode: str = "b") -> dict[str, Any]:
    """A picture under the mock tip: the image plane is the page's x-z plane through the tip, beam down."""
    x, y = float(tip_m[0]), float(tip_m[1])
    half, depth = 0.0192, 0.040
    mode = normalize_flow_mode(mode)
    return {
        "schema": SCHEMA,
        "stamp_s": round(t_s, 4),
        "source": "mock",
        "png": _mock_picture(mode=mode),
        "width_px": 96,
        "height_px": 100,
        "pixel_mm": 0.4,
        "frame": "page",
        # page_from_image: image x along page x, the beam (image z) into the skin (page -z), y = z x x
        "pose_m": [[1, 0, 0, round(x, 5)], [0, -1, 0, round(y, 5)], [0, 0, -1, round(surface_z_m, 5)], [0, 0, 0, 1]],
        "mesh": {"xyz_m": [[-half, 0, 0], [half, 0, 0], [half, 0, depth], [-half, 0, depth]],
                 "uv": [[0, 0], [1, 0], [1, 1], [0, 1]], "triangles": [[0, 1, 2], [0, 2, 3]]},
        "status": {"head": "linear", "depth_mm": 40.0, "gain_db": 60.0, "mode": mode},
        # the bone line drawn into the mock picture at 22 mm, as the stack would trace it
        "bone": [{"xyz_m": [[-half, 0, 0.022], [half, 0, 0.022]], "uv": [[0, 0.555], [1, 0.555]]}],
        "labels": _mock_labels(),
    }


def mock_status(t_s: float, mode: str = "b") -> dict[str, Any]:
    """The mock probe's state: streaming, its face on the skin."""
    mode = normalize_flow_mode(mode)
    return {"schema": SCHEMA, "kind": "status", "stamp_s": round(t_s, 4), "source": "mock", "link": "streaming",
            "contact": 1.0, "air": "auto", "fps": 12.5, "head_mismatch": False, "mode": mode,
            "exposure": {"continuous_s": 0.0, "session_s": 0.0, "level": "ok", "guidance": "", "advisory": True}}
