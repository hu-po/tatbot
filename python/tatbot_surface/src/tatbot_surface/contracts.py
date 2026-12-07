"""Strict reader for v7 body placements bound to the reference SOMA surface.

A placement addresses the body by canonical face and barycentric point.
``validate_placement`` checks the body binding, anchors, embedded source art
and optional site/language provenance.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, NoReturn

from tatbot_contracts.art import validate_art_record

from tatbot_surface.gltf_surface import (
    MODEL_ID,
    MODEL_SPEC_SHA256,
    REST_SURFACE_SHA256,
    TOPOLOGY_SHA256,
)

PLACEMENT_CURRENT = 7
IDENTITY_SHA256 = "ed4b000260e5e5598ea00848b6f664a828a241e1791afa292e12b8db54d1a993"
REST_ASSET_PATH = "bodies/mhr-soma-v1.glb"
REST_ASSET_SHA256 = "e0431426524852e6e9822b9fef8401537da8887796aed5521f1abfccb4a9a716"
FACE_COUNT = 36_108
_HEX = frozenset("0123456789abcdef")
_LATERALITIES = (None, "left", "right", "center")
_LEVELS = (None, "upper", "lower", "mid")
_REFERENCE_BODY = {
    "model_spec_id": MODEL_ID,
    "model_spec_sha256": MODEL_SPEC_SHA256,
    "identity_sha256": IDENTITY_SHA256,
    "topology_sha256": TOPOLOGY_SHA256,
    "rest_surface_sha256": REST_SURFACE_SHA256,
    "asset_sha256": REST_ASSET_SHA256,
}


class ContractError(ValueError):
    """A body-relative record is structurally unsafe or unsupported."""


def _fail(message: str) -> NoReturn:
    raise ContractError(f"placement file: {message}")


def _keys(
    value: dict, required: set[str], where: str, *, optional: set[str] | frozenset[str] = frozenset(),
) -> None:
    missing = sorted(required - value.keys())
    unknown = sorted(value.keys() - required - optional)
    if missing:
        _fail(f"{where} missing {', '.join(missing)}")
    if unknown:
        _fail(f"{where} has unknown fields: {', '.join(unknown)}")


def _digest(value: object, where: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or not set(value) <= _HEX:
        _fail(f"{where} must be a lowercase sha256 hex digest")


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite(value: object) -> bool:
    if not _is_number(value):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _anchor(value: object, where: str) -> None:
    if not isinstance(value, dict):
        _fail(f"{where} must be an object")
    _keys(value, {"face", "barycentric"}, where)
    face = value["face"]
    bary = value["barycentric"]
    if not isinstance(face, int) or isinstance(face, bool) or not 0 <= face < FACE_COUNT:
        _fail(f"{where}.face must be in [0,{FACE_COUNT})")
    if not isinstance(bary, list) or len(bary) != 3 or not all(_is_number(v) and -1e-6 <= v <= 1 + 1e-6 for v in bary):
        _fail(f"{where}.barycentric must be three finite normalized weights")
    if abs(sum(bary) - 1.0) > 1e-6:
        _fail(f"{where}.barycentric must sum to 1")


def _body_binding(body: object) -> None:
    if not isinstance(body, dict):
        _fail("body binding is required")
    expected = {**_REFERENCE_BODY, "asset_path": REST_ASSET_PATH}
    _keys(body, set(expected), "body")
    if body != expected:
        _fail("unsupported schema/model")


def _placement_record(value: object, where: str) -> None:
    if not isinstance(value, dict):
        _fail(f"{where} must be an object")
    _keys(
        value,
        {"id", "design_id", "anchor", "rotation_rad", "size_mm", "mirror"},
        where,
        optional={"source_sha256", "site", "language"},
    )
    if not isinstance(value["id"], str) or not value["id"] or not isinstance(value["design_id"], str) or not value["design_id"]:
        _fail(f"{where} needs non-empty string id and design_id")
    _anchor(value["anchor"], f"{where}.anchor")
    if not _finite(value["rotation_rad"]):
        _fail(f"{where}.rotation_rad must be finite")
    size = value["size_mm"]
    if not isinstance(size, list) or len(size) != 2 or not all(_finite(v) and v > 0 for v in size):
        _fail(f"{where}.size_mm must be positive [width,height]")
    if not isinstance(value["mirror"], bool):
        _fail(f"{where}.mirror must be boolean")
    if "source_sha256" in value:
        _digest(value["source_sha256"], f"{where}.source_sha256")
    if "site" in value:
        _placement_site(value["site"], f"{where}.site")


def _placement_site(value: object, where: str) -> None:
    if not isinstance(value, dict):
        _fail(f"{where} must be an object")
    _keys(value, {"id", "lexicon"}, where, optional={"laterality", "aspect", "level", "uv"})
    if not isinstance(value["id"], str) or not value["id"] or not isinstance(value["lexicon"], str) or not value["lexicon"]:
        _fail(f"{where} needs non-empty string id and lexicon")
    if "laterality" in value and value["laterality"] not in _LATERALITIES:
        _fail(f"{where}.laterality must be left/right/center/null")
    if "aspect" in value and value["aspect"] is not None and not isinstance(value["aspect"], str):
        _fail(f"{where}.aspect must be a string or null")
    if "level" in value and value["level"] not in _LEVELS:
        _fail(f"{where}.level must be upper/lower/mid/null")
    if "uv" in value:
        uv = value["uv"]
        if not isinstance(uv, list) or len(uv) != 2 or not all(_is_number(v) and 0 <= v <= 1 for v in uv):
            _fail(f"{where}.uv must be two numbers in [0,1]")


def _placement_resolution(value: object, placement: dict[str, Any], where: str) -> None:
    if not isinstance(value, dict) or value.get("status") != "resolved":
        _fail("placement language resolution is inconsistent")
    anchor = value.get("anchor")
    if anchor != placement["anchor"]:
        _fail("placement language resolution is inconsistent")
    # Equality with the validated anchor checks its shape and coordinates, but True == 1.
    if not _is_number(anchor["face"]) or not all(_is_number(v) for v in anchor["barycentric"]):
        _fail(f"{where}.anchor coordinates must be numbers")
    if value.get("body") != _REFERENCE_BODY:
        _fail("placement language resolution body differs from placement body")


def _placement_language(value: object, placement: dict[str, Any], where: str) -> None:
    if not isinstance(value, dict):
        _fail("placement language needs sentence and program")
    _keys(value, {"sentence", "program"}, where, optional={"intent", "resolution", "consumer_policy"})
    if not isinstance(value["sentence"], str) or not value["sentence"] or not isinstance(value["program"], dict):
        _fail("placement language needs sentence and program")
    if "intent" in value and not isinstance(value["intent"], dict):
        _fail(f"{where}.intent must be an object")
    if "consumer_policy" in value and (not isinstance(value["consumer_policy"], str) or not value["consumer_policy"]):
        _fail(f"{where}.consumer_policy must be a non-empty string")
    if "resolution" in value:
        _placement_resolution(value["resolution"], placement, f"{where}.resolution")


def _designs(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail("designs must be an object keyed by design id")
    for design_id, artwork in value.items():
        if not isinstance(design_id, str) or not design_id:
            _fail("design entries need nonempty IDs")
        try:
            validate_art_record(artwork)
        except (ValueError, TypeError) as exc:
            raise ContractError(f"placement file: designs[{design_id}]: {exc}") from exc
    return value


def _placement_records(placements: object) -> None:
    if not isinstance(placements, list):
        _fail("placements must be an array")
    if len(placements) > 100:
        _fail("allows at most 100 placements")
    ids: set[str] = set()
    for index, placement in enumerate(placements):
        where = f"placements[{index}]"
        _placement_record(placement, where)
        if placement["id"] in ids:
            _fail(f"{where}: duplicate placement id {placement['id']!r}")
        ids.add(placement["id"])


def validate_placement(document: object) -> dict[str, Any]:
    if not isinstance(document, dict):
        _fail("not an object")
    if document.get("schema_version") != PLACEMENT_CURRENT:
        _fail("unsupported schema/model")
    _keys(document, {"schema_version", "units", "body", "placements"}, "$", optional={"designs"})
    if document["units"] != {"length": "m", "tattoo_size": "mm", "up": "+z"}:
        _fail("units must be {length:m, tattoo_size:mm, up:+z}")
    _body_binding(document["body"])
    placements = document["placements"]
    _placement_records(placements)
    designs = _designs(document["designs"]) if "designs" in document else {}
    for index, placement in enumerate(placements):
        if placement["design_id"].startswith("gen-") and placement["design_id"] not in designs:
            _fail(f"generated design {placement['design_id']} is not embedded")
        if "language" in placement:
            _placement_language(placement["language"], placement, f"placements[{index}].language")
    return document


def load_placement(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        return validate_placement(json.load(stream))
