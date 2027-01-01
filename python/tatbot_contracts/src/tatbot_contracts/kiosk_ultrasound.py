"""The live ultrasound plane for the kiosk: one small JSON message per shown frame (display only).

``ros/tatbot_rerun`` builds it from the stack's image topic (B-mode ``mono8``, or colour-flow / power-Doppler
``rgb8``) and the frame's pose in TF, and puts it on ``tatbot/display/kiosk/ultrasound``; the kiosk server
relays it as an SSE ``ultrasound`` event. The picture travels as a PNG data URL — greyscale-and-alpha for
B-mode, RGB or RGBA for colour-flow (alpha 0 outside the scanned field) — shrunk by whole-pixel strides to
at most ``max_side`` pixels a side, with its four corners in page-local metres so the viewport places it
without a pose of its own. The bone surface the stack traced in that frame rides along as `bone`: one entry per
surface, its points in the mesh's frame (metres) and as texture coordinates for the flat picture. The probe's state (its link, the share of its face on the skin, and the imaging ``mode`` when the node reports one) rides
``tatbot/display/kiosk/ultrasound_status`` once a second, so the kiosk can say why no picture comes. Optional
display-only ``labels`` (bone, muscle, vessel) ride on the picture message with normalized ``uv``; they name
what the picture shows and make no medical claim. Schema ``tatbot.kiosk-ultrasound/1``.
"""

from __future__ import annotations

import base64
import math
import struct
import zlib
from typing import Any

import numpy as np

SCHEMA = "tatbot.kiosk-ultrasound/1"
TOPIC = "tatbot/display/kiosk/ultrasound"
VOLUME_TOPIC = "tatbot/display/kiosk/ultrasound_volume"
STATUS_TOPIC = "tatbot/display/kiosk/ultrasound_status"
LINK_STATES = ("not joined", "connecting", "streaming", "connected", "no model")
EXPOSURE_LEVELS = ("ok", "check_face_temp", "long_session")


def _exposure_status(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    continuous_value, session_value = value.get("continuous_s", 0.0), value.get("session_s", 0.0)
    if isinstance(continuous_value, bool) or isinstance(session_value, bool):
        return None
    try:
        continuous = float(continuous_value)
        session = float(session_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(continuous) or not math.isfinite(session):
        return None
    level = str(value.get("level", "ok"))
    if level not in EXPOSURE_LEVELS:
        return None
    guidance = value.get("guidance", "")
    return {
        "continuous_s": round(max(0.0, continuous), 1),
        "session_s": round(max(0.0, session), 1),
        "level": level,
        "guidance": guidance if isinstance(guidance, str) else "",
        "advisory": True,
    }


def _packed_png(pixels: np.ndarray, alpha: np.ndarray | None) -> tuple[np.ndarray, int, int, int]:
    """Row-major samples, PNG colour type, rows and cols for a grey or RGB picture."""
    if pixels.ndim == 2:
        rows, cols = pixels.shape
        if alpha is None:
            return pixels, 0, rows, cols
        packed = np.stack((pixels, np.asarray(alpha, dtype=np.uint8)), axis=-1).reshape(rows, cols * 2)
        return packed, 4, rows, cols
    if pixels.ndim == 3 and pixels.shape[2] == 3:
        rows, cols = pixels.shape[:2]
        if alpha is None:
            return pixels.reshape(rows, cols * 3), 2, rows, cols
        rgba = np.concatenate((pixels, np.asarray(alpha, dtype=np.uint8)[..., None]), axis=-1)
        return rgba.reshape(rows, cols * 4), 6, rows, cols
    raise ValueError("png_bytes takes one 2-D grey image or one (H, W, 3) RGB image")


def png_bytes(pixels: np.ndarray, alpha: np.ndarray | None = None) -> bytes:
    """An 8-bit greyscale, greyscale-and-alpha, RGB or RGBA PNG, stdlib zlib only."""
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    packed, colour_type, rows, cols = _packed_png(pixels, alpha)
    raw = np.concatenate((np.zeros((rows, 1), np.uint8), packed), axis=1).tobytes()   # filter 0 on every row

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", cols, rows, 8, colour_type, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def png_data_url(pixels: np.ndarray, alpha: np.ndarray | None = None) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes(pixels, alpha)).decode("ascii")


def _rounded(points: np.ndarray, digits: int = 5) -> list[list[float]]:
    return [[round(float(v), digits) for v in row] for row in np.asarray(points, float)]


def image_corners(pixel_mm: float, x0_mm: float, z0_mm: float, shape: tuple[int, int]) -> np.ndarray:
    """The picture's corners in its own frame, metres, `[4, 3]`: top-left, top-right, bottom-right,
    bottom-left as the picture is drawn (row 0 nearest the face), half a pixel outside the pixel centres."""
    rows, cols = shape
    h = 0.5 * pixel_mm
    x_lo, x_hi = x0_mm - h, x0_mm + (cols - 1) * pixel_mm + h
    z_lo, z_hi = z0_mm - h, z0_mm + (rows - 1) * pixel_mm + h
    return np.array([[x_lo, 0, z_lo], [x_hi, 0, z_lo], [x_hi, 0, z_hi], [x_lo, 0, z_hi]]) * 1e-3


def mesh_uv(xz_mm: np.ndarray, pixel_mm: float, x0_mm: float, z0_mm: float, shape: tuple[int, int]) -> np.ndarray:
    """Texture coordinates of image-frame points: u across the columns, v down the rows, 0..1 at the edges."""
    rows, cols = shape
    xz = np.asarray(xz_mm, float).reshape(-1, 2)
    return np.column_stack((((xz[:, 0] - x0_mm) / pixel_mm + 0.5) / cols, ((xz[:, 1] - z0_mm) / pixel_mm + 0.5) / rows))


def packed_labels(labels: list[dict[str, Any]] | None, pixel_mm: float, x0_mm: float, z0_mm: float,
                  shape: tuple[int, int], coupled: bool = True) -> list[dict[str, Any]]:
    """Display-only labels for the kiosk picture: kind, text, uv, depth_mm. Empty when uncoupled or omitted."""
    if not coupled or not labels:
        return []
    rows, cols = shape
    out: list[dict[str, Any]] = []
    for item in labels:
        packed = _one_label(item, pixel_mm, x0_mm, z0_mm, rows, cols)
        if packed is not None:
            out.append(packed)
    return out


def _one_label(item: dict[str, Any], pixel_mm: float, x0_mm: float, z0_mm: float, rows: int, cols: int
               ) -> dict[str, Any] | None:
    uv = item.get("uv")
    if uv is None and "x_mm" in item and "z_mm" in item:
        uv = mesh_uv([[item["x_mm"], item["z_mm"]]], pixel_mm, x0_mm, z0_mm, (rows, cols))[0]
    if uv is None:
        return None
    depth = item.get("depth_mm", item.get("z_mm", 0.0))
    packed = {"kind": str(item.get("kind", "")), "text": str(item.get("text") or item.get("kind", "")),
              "uv": [round(float(uv[0]), 4), round(float(uv[1]), 4)],
              "depth_mm": round(float(depth), 2), "display_only": True}
    if item.get("r_mm") is not None:
        packed["r_mm"] = round(float(item["r_mm"]), 2)
    return packed


def build_ultrasound_message(*, stamp_s: float, pixels: np.ndarray, pixel_mm: float, x0_mm: float, z0_mm: float,
                             world_from_image: np.ndarray | None, world_from_page: np.ndarray | None,
                             mesh_xz_mm: np.ndarray | None = None, triangles: np.ndarray | None = None,
                             mask: np.ndarray | None = None, source: str = "", status: dict | None = None,
                             max_side: int = 256, bone_xz_mm: list[np.ndarray] | None = None,
                             labels: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The kiosk message for one B-mode or colour-flow picture placed at `world_from_image` (4x4, metres).

    `pixels` is `(H, W)` greyscale or `(H, W, 3)` RGB. `mesh_xz_mm` and `triangles` outline the scanned field in
    the image frame (a fan for a convex head); without them the picture's rectangle is used. `pose_m` places the
    mesh: page_from_image when the page is known, world_from_image otherwise, None while the frame has no pose.
    `bone_xz_mm` is the bone surfaces traced in the frame, each `[n, 2]` image-frame millimetres. `labels` are
    optional display-only bone, muscle and vessel marks with image-frame millimetres or uv; omitted or empty,
    the message carries `labels: []`.
    """
    pixels = np.asarray(pixels, dtype=np.uint8)
    rows, cols = pixels.shape[:2]
    stride = max(1, -(-max(rows, cols) // max_side))
    small = pixels[::stride, ::stride]
    alpha = None if mask is None else np.where(np.asarray(mask)[::stride, ::stride], 255, 0).astype(np.uint8)
    if mesh_xz_mm is None or triangles is None:
        corners = image_corners(pixel_mm, x0_mm, z0_mm, (rows, cols)) * 1e3
        mesh_xz_mm, triangles = corners[:, [0, 2]], np.array([[0, 1, 2], [0, 2, 3]])
    xz = np.asarray(mesh_xz_mm, float).reshape(-1, 2)
    uv = mesh_uv(xz, pixel_mm, x0_mm, z0_mm, (rows, cols))
    pose = None
    if world_from_image is not None:
        pose = np.asarray(world_from_image, float)
        if world_from_page is not None:
            pose = np.linalg.inv(np.asarray(world_from_page, float)) @ pose
    return {
        "schema": SCHEMA,
        "stamp_s": round(float(stamp_s), 4),
        "source": source,
        "png": png_data_url(small, alpha),
        "width_px": int(small.shape[1]),
        "height_px": int(small.shape[0]),
        "pixel_mm": round(float(pixel_mm * stride), 4),
        "frame": None if pose is None else ("page" if world_from_page is not None else "world"),
        "pose_m": None if pose is None else _rounded(pose, 6),
        "mesh": {"xyz_m": _rounded(np.column_stack((xz[:, 0], np.zeros(len(xz)), xz[:, 1])) * 1e-3, 6),
                 "uv": _rounded(uv, 4), "triangles": np.asarray(triangles, int).tolist()},
        "status": dict(status or {}),
        "bone": [{"xyz_m": _rounded(np.column_stack((p[:, 0], np.zeros(len(p)), p[:, 1])) * 1e-3, 5),
                  "uv": _rounded(mesh_uv(p, pixel_mm, x0_mm, z0_mm, (rows, cols)), 4)}
                 for p in (np.asarray(points, float).reshape(-1, 2) for points in bone_xz_mm or []) if len(p) > 1],
        "labels": packed_labels(labels, pixel_mm, x0_mm, z0_mm, (rows, cols)),
    }


def build_volume_message(*, stamp_s: float, points_world_m: np.ndarray, values: np.ndarray, voxel_m: float,
                         world_from_page: np.ndarray | None, max_points: int = 6000) -> dict[str, Any]:
    """The compounded sweep as up to `max_points` voxel centres (page-local when the page is known) with their
    grey values: a decimated preview, not the volume."""
    points = np.asarray(points_world_m, float).reshape(-1, 3)
    grey = np.asarray(values, float).reshape(-1)
    if len(points) > max_points:
        keep = np.argsort(grey)[-max_points:]          # the brightest voxels carry the anatomy
        points, grey = points[keep], grey[keep]
    if world_from_page is not None and len(points):
        page_from_world = np.linalg.inv(np.asarray(world_from_page, float))
        points = points @ page_from_world[:3, :3].T + page_from_world[:3, 3]
    return {
        "schema": SCHEMA,
        "kind": "volume",
        "stamp_s": round(float(stamp_s), 4),
        "frame": "page" if world_from_page is not None else "world",
        "voxel_m": round(float(voxel_m), 6),
        "points_m": _rounded(points),
        "grey": [int(round(v)) for v in np.clip(grey, 0, 255)],
    }


def build_status_message(*, stamp_s: float, status: dict) -> dict[str, Any]:
    """The probe's state from the ultrasound node's status (``tatbot.ultrasound-status/1``): the link's state
    (None for a source without one, as the phantom), the share of the face on the skin (None until an air
    reference is taken) and of its lines that hear anything ``deep`` (gel on the lens reads as skin in the air
    too, but hears nothing there; None where nobody can tell), where that reference came from, the frame rate, whether the probe images with the
    head the fitted tool faces away from the skin, the imaging ``mode`` (`b` / `colour` / `power`) when
    the node reports one, and the display-only advisory exposure clocks and guidance. Optional fields are None
    when absent or invalid, so older callers stay unbroken."""
    link = status.get("link") or {}
    contact = status.get("contact") or {}
    state, fraction, fps = link.get("state"), contact.get("fraction"), status.get("fps")
    deep = contact.get("deep")
    mode = status.get("mode")
    return {
        "schema": SCHEMA,
        "kind": "status",
        "stamp_s": round(float(stamp_s), 4),
        "source": str(status.get("source", "")),
        "link": state if state in LINK_STATES else None,
        "contact": None if fraction is None else round(min(max(float(fraction), 0.0), 1.0), 3),
        "deep": None if deep is None else round(float(deep), 3),
        "air": (contact.get("reference") or {}).get("origin"),
        "fps": None if fps is None else round(float(fps), 1),
        "head_mismatch": status.get("head_mismatch"),
        "mode": None if mode is None else str(mode),
        "exposure": _exposure_status(status.get("exposure")),
    }
