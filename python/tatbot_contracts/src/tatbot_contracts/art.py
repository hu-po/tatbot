"""Source art (`tatbot.inkmap-art/1`, config/inkmap/art.schema.json): a design as an image, what Inkmap places.

Stdlib only, the Python half of web/inkmap/src/core/art.ts and render-record.ts. The art pipeline reads it from a
tattoo brief (`tatbot.inkmap-brief/1`) to separate the image at the width chosen in Inkmap, using DrawingBot V3 or
the offset fill (`tatbot-art-offset/1`) to make the strokes. `art_px` is the art's rectangle by the pipeline's own
rule (python/tatbot_art image.art_box).
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import re
import struct
from typing import Any

from tatbot_contracts.canonical import canonical_digest

SCHEMA = "tatbot.inkmap-art/1"
BRIEF_SCHEMA = "tatbot.inkmap-brief/1"
RENDER_SCHEMA = "tatbot.inkmap-render/1"
MAX_ART_BYTES = 8_000_000
_SHA = re.compile(r"[0-9a-f]{64}")
_INK = re.compile(r"[a-z0-9_]+")
_FIELDS = {"schema", "content_sha256", "name", "image", "art_px", "source", "palette"}


def _keys(value: Any, expected: set[str], where: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{where}: expected fields {sorted(expected)}")
    return value


def _text(value: Any, where: str, *, nullable: bool = False) -> None:
    if nullable and value is None:
        return
    if not isinstance(value, str) or not value.strip() or len(value) > 10_000:
        raise ValueError(f"{where}: expected a bounded nonempty string")


_JPEG_FRAMES = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
_JPEG_STANDALONE = {0xD8, 0x01, *range(0xD0, 0xD8)}


def _jpeg_size(data: bytes) -> tuple[int, int]:
    if data[:2] != b"\xff\xd8":
        raise ValueError("art image: not a JPEG")
    i = 2
    while i + 9 <= len(data):
        if data[i] != 0xFF or data[i + 1] == 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in _JPEG_STANDALONE:
            i += 2
            continue
        if marker in (0xD9, 0xDA):
            break
        length = struct.unpack(">H", data[i + 2:i + 4])[0]
        if length < 2:
            raise ValueError("art image: invalid JPEG segment length")
        if marker in _JPEG_FRAMES:
            if length < 7:
                raise ValueError("art image: truncated JPEG frame header")
            height, width = struct.unpack(">HH", data[i + 5:i + 9])
            return width, height
        i += 2 + length
    raise ValueError("art image: JPEG has no frame header")


def image_size(data: bytes, media_type: str) -> tuple[int, int]:
    """(width, height) from a PNG's IHDR or a JPEG's frame header, without decoding the image."""
    if media_type == "image/png":
        if data[:8] != b"\x89PNG\r\n\x1a\n" or len(data) < 29 or data[12:16] != b"IHDR":
            raise ValueError("art image: not a PNG")
        if struct.unpack(">I", data[8:12])[0] != 13:
            raise ValueError("art image: PNG IHDR is not 13 bytes")
        return struct.unpack(">II", data[16:24])
    return _jpeg_size(data)


def image_bytes(record: dict) -> bytes:
    raw = record["image"]["data_base64"]
    if not isinstance(raw, str):
        raise ValueError("art image: data_base64 is not base64")
    try:
        return base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("art image: data_base64 is not base64") from exc


def _image(record: dict, *, min_pixels: int, media_types: tuple[str, ...] = ("image/png", "image/jpeg")) -> None:
    image = _keys(record["image"], {"media_type", "sha256", "width_px", "height_px", "data_base64"}, "art.image")
    if image["media_type"] not in media_types:
        kind = "PNG only" if media_types == ("image/png",) else "PNG or JPEG only"
        raise ValueError(f"art.image.media_type: {kind}")
    for field in ("width_px", "height_px"):
        side = image[field]
        if type(side) is not int or not min_pixels <= side <= 16_384:
            raise ValueError(f"image.{field}: expected {min_pixels}..16384 whole pixels")
    data = image_bytes(record)
    if len(data) > MAX_ART_BYTES:
        raise ValueError("art image exceeds 8 MB")
    if hashlib.sha256(data).hexdigest() != image["sha256"]:
        raise ValueError("art image bytes differ from their digest")
    if image_size(data, image["media_type"]) != (image["width_px"], image["height_px"]):
        raise ValueError("art image size differs from the record")


def _art_box(record: dict) -> None:
    box, image = record["art_px"], record["image"]
    if not (isinstance(box, list) and len(box) == 4 and all(type(v) is int and v >= 0 for v in box)):
        raise ValueError("art.art_px: expected four whole pixel values")
    x, y, w, h = box
    if w < 1 or h < 1 or x + w > image["width_px"] or y + h > image["height_px"]:
        raise ValueError("art.art_px: the art lies outside its image")


def _source(value: Any) -> None:
    source = _keys(value, {"kind", "identifier", "license", "attribution", "generation"}, "art.source")
    if source["kind"] not in ("stock", "imported", "generated"):
        raise ValueError("art.source.kind: unknown")
    for field in ("identifier", "license", "attribution"):
        _text(source[field], f"art.source.{field}", nullable=True)
    if source["generation"] is not None:
        generation = _keys(source["generation"], {"prompt", "model", "generator"}, "art.source.generation")
        _text(generation["prompt"], "art.source.generation.prompt")
        _text(generation["model"], "art.source.generation.model", nullable=True)
        _text(generation["generator"], "art.source.generation.generator", nullable=True)


def _palette(palette: Any) -> None:
    if palette is None:
        return
    _keys(palette, {"inks", "style"}, "art.palette")
    inks = palette["inks"]
    if not (isinstance(inks, list) and 1 <= len(inks) <= 5 and all(isinstance(i, str) and _INK.fullmatch(i) for i in inks)):
        raise ValueError("art.palette.inks: expected one to five ink ids")
    _text(palette["style"], "art.palette.style", nullable=True)


def validate_art_record(record: Any) -> dict:
    """A source-art record whose digest, image bytes, image size and art rectangle hold together."""
    _keys(record, _FIELDS, "art")
    if record["schema"] != SCHEMA:
        raise ValueError(f"art: expected {SCHEMA}; Inkmap places source art, not stroke artwork")
    _text(record["name"], "art.name")
    if not isinstance(record["content_sha256"], str) or not _SHA.fullmatch(record["content_sha256"]):
        raise ValueError("art.content_sha256: expected SHA-256")
    if canonical_digest(record) != record["content_sha256"]:
        raise ValueError("art: content digest differs")
    _image(record, min_pixels=8)
    _art_box(record)
    _source(record["source"])
    _palette(record["palette"])
    return record


def _placement_geometry(place: dict) -> None:
    width = place.get("width_mm")
    if not (type(width) in (int, float) and width > 0 and abs(width * 10 - round(width * 10)) < 1e-9):
        raise ValueError(f"brief placement {place['id']}: width_mm must be positive, to 0.1 mm")
    height = place.get("height_mm")
    if type(height) not in (int, float) or height <= 0:
        raise ValueError(f"brief placement {place['id']}: height_mm must be positive")
    if type(place["rotation_rad"]) not in (int, float):
        raise ValueError(f"brief placement {place['id']}: rotation_rad must be a number")
    if not isinstance(place.get("mirror"), bool):
        raise ValueError(f"brief placement {place['id']}: mirror must be a boolean")


def _placement_ids(placements: list[Any]) -> tuple[list[str], set[str]]:
    ids, used = [], set()
    for place in placements:
        _keys(place, {"id", "art_id", "width_mm", "height_mm", "rotation_rad", "mirror", "anchor", "site", "sentence"},
              "brief placement")
        _text(place.get("id"), "brief placement.id")
        _text(place.get("art_id"), "brief placement.art_id")
        ids.append(place["id"])
        used.add(place["art_id"])
    return ids, used


def validate_brief(brief: Any) -> dict:
    """A tattoo brief whose digest holds, whose art is valid, and whose placements each name placed art."""
    _keys(brief, {"schema", "content_sha256", "name", "body", "art", "placements"}, "brief")
    if brief["schema"] != BRIEF_SCHEMA:
        raise ValueError(f"brief: expected {BRIEF_SCHEMA}")
    _text(brief["name"], "brief.name")
    if canonical_digest(brief) != brief["content_sha256"]:
        raise ValueError("brief: content digest differs")
    if not isinstance(brief["art"], dict):
        raise ValueError("brief.art: expected an object")
    if not isinstance(brief["placements"], list) or not brief["placements"]:
        raise ValueError("brief: needs at least one placement")
    if len(brief["placements"]) > 100:
        raise ValueError("brief: allows at most 100 placements")
    for record in brief["art"].values():
        validate_art_record(record)
    ids, used = _placement_ids(brief["placements"])
    if used != set(brief["art"]):
        raise ValueError("brief: the art registry must hold exactly the placed art")
    if len(set(ids)) != len(ids):
        raise ValueError("brief: duplicate placement id")
    for place in brief["placements"]:
        _placement_geometry(place)
    return brief


def make_render(*, art_sha256: str, width_mm: float, height_mm: float, mirror: bool, png: bytes, minutes: float,
                dips: int, rinses: int, lost_inks: list[str], weakest_source: str) -> dict:
    """What a separation gives back to Inkmap (`tatbot.inkmap-render/1`, config/inkmap/render.schema.json): a picture
    of the predicted ink on white, bound to the art, width and mirror it was made for. Pixels only, never strokes."""
    width_px, height_px = image_size(png, "image/png")
    record = {"schema": RENDER_SCHEMA, "content_sha256": "", "art_sha256": art_sha256, "width_mm": width_mm,
              "height_mm": height_mm, "mirror": mirror,
              "image": {"media_type": "image/png", "sha256": hashlib.sha256(png).hexdigest(), "width_px": width_px,
                        "height_px": height_px, "data_base64": base64.b64encode(png).decode()},
              "minutes": minutes, "dips": dips, "rinses": rinses, "lost_inks": lost_inks,
              "weakest_source": weakest_source}
    record["content_sha256"] = canonical_digest(record)
    return validate_render(record)


def _render_fields(record: dict) -> None:
    for field in ("width_mm", "height_mm"):
        value = record[field]
        if type(value) not in (int, float) or value <= 0:
            raise ValueError(f"render.{field}: must be positive")
    if not isinstance(record["mirror"], bool):
        raise ValueError("render.mirror: must be a boolean")
    if type(record["minutes"]) not in (int, float) or record["minutes"] < 0:
        raise ValueError("render.minutes: must be nonnegative")
    for field in ("dips", "rinses"):
        value = record[field]
        if type(value) is not int or value < 0:
            raise ValueError(f"render.{field}: must be a nonnegative integer")
    lost = record["lost_inks"]
    if not isinstance(lost, list) or not all(isinstance(i, str) and _INK.fullmatch(i) for i in lost):
        raise ValueError("render.lost_inks: expected ink ids")
    _text(record["weakest_source"], "render.weakest_source")


def validate_render(record: Any) -> dict:
    _keys(record, {"schema", "content_sha256", "art_sha256", "width_mm", "height_mm", "mirror", "image", "minutes",
                   "dips", "rinses", "lost_inks", "weakest_source"}, "render")
    if record["schema"] != RENDER_SCHEMA:
        raise ValueError(f"render: expected {RENDER_SCHEMA}")
    if canonical_digest(record) != record["content_sha256"]:
        raise ValueError("render: content digest differs")
    if not isinstance(record["art_sha256"], str) or not _SHA.fullmatch(record["art_sha256"]):
        raise ValueError("render.art_sha256: expected SHA-256")
    _render_fields(record)
    _image(record, min_pixels=1, media_types=("image/png",))
    return record
