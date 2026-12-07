"""Typed reader and packed binary codec for per-face body anatomy priors.

Reads the committed hash-bound anatomy manifest and binary payload (10 bytes per
canonical SOMA face, little-endian ``<HHHBBH``) without Three.js, torch, or mesh
libraries. Every distance is exposed in SI metres with ``nan`` for unmapped or
invalid entries.

This field is a prior: it selects starting settings and where to measure, and
is never a motion limit.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tatbot_surface.contracts import (
    FACE_COUNT,
    IDENTITY_SHA256,
    REST_ASSET_SHA256,
)
from tatbot_surface.gltf_surface import (
    MODEL_ID,
    MODEL_SPEC_SHA256,
    REST_SURFACE_SHA256,
    TOPOLOGY_SHA256,
)
from tatbot_surface.repo import repo_root

ANATOMY_SCHEMA = "tatbot.body-anatomy/1"
ANATOMY_AUTHORITY = "prior_only"
RECORD_LAYOUT = "<HHHBBH"
RECORD_BYTES = 10
SENTINEL_01MM = 65_535
UNIT_M = 1e-4  # 0.1 mm per integer step
NERVE_DIST_MASK = 0x7FFF
NERVE_LOW_CONFIDENCE_FLAG = 0x8000

BACKING_CLASSES: tuple[str, ...] = ("unmapped", "bone", "tendon", "muscle", "fat")
BACKING_CODE: dict[str, int] = {name: code for code, name in enumerate(BACKING_CLASSES)}

FLAG_MAPPED = 1 << 0
FLAG_DEPTH_TO_BONE_VALID = 1 << 1
FLAG_BACKING_CLASS_VALID = 1 << 2
FLAG_SUPERFICIAL_VEIN_VALID = 1 << 3
FLAG_LOW_CONFIDENCE = 1 << 4
FLAG_BONE_PROTRUSION_CLAMPED = 1 << 5
FLAG_INTEROSSEOUS_GAP = 1 << 6
FLAG_CUTANEOUS_NERVE_VALID = 1 << 7

FLAG_BITS: dict[str, int] = {
    "mapped": 0,
    "depth_to_bone_valid": 1,
    "backing_class_valid": 2,
    "superficial_vein_valid": 3,
    "low_confidence": 4,
    "bone_protrusion_clamped": 5,
    "interosseous_gap": 6,
    "cutaneous_nerve_valid": 7,
}

# A guarded forearm/hand hit carries the ray sentinel and a finite nearest
# distance in dist_to_bone_3d_01mm. It is mapped and low-confidence, with
# both depth_to_bone_valid and interosseous_gap clear. A miss sets the gap bit.
RECORD_DTYPE = np.dtype(
    [
        ("depth_to_bone_ray_01mm", "<u2"),
        ("dist_to_bone_3d_01mm", "<u2"),
        ("dist_to_superficial_vein_01mm", "<u2"),
        ("backing_class", "u1"),
        ("flags", "u1"),
        ("dist_to_cutaneous_nerve_01mm", "<u2"),
    ]
)

RECORD_FIELDS = [
    {"name": "depth_to_bone_ray_01mm", "type": "uint16", "unit": "0.1 mm", "sentinel": SENTINEL_01MM},
    {"name": "dist_to_bone_3d_01mm", "type": "uint16", "unit": "0.1 mm", "sentinel": SENTINEL_01MM},
    {"name": "dist_to_superficial_vein_01mm", "type": "uint16", "unit": "0.1 mm", "sentinel": SENTINEL_01MM},
    {"name": "backing_class", "type": "uint8", "enum": list(BACKING_CLASSES)},
    {"name": "flags", "type": "uint8", "bits": FLAG_BITS},
    {
        "name": "dist_to_cutaneous_nerve_01mm",
        "type": "uint16",
        "unit": "0.1 mm",
        "sentinel": SENTINEL_01MM,
        "distance_mask": NERVE_DIST_MASK,
        "low_confidence_bit": 15,
    },
]

DEFAULT_MANIFEST_REL = Path("web/inkmap/public/bodies/anatomy/mhr-soma-v1.anatomy.json")

EXPECTED_BODY: dict[str, str] = {
    "model_spec_id": MODEL_ID,
    "model_spec_sha256": MODEL_SPEC_SHA256,
    "identity_sha256": IDENTITY_SHA256,
    "topology_sha256": TOPOLOGY_SHA256,
    "rest_surface_sha256": REST_SURFACE_SHA256,
    "asset_sha256": REST_ASSET_SHA256,
}

_REQUIRED_SOURCE_KEYS = (
    "id",
    "name",
    "version",
    "url",
    "archive_sha256",
    "spdx_license",
    "credit",
)


class AnatomyError(ValueError):
    """A body anatomy asset or record failed validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class FaceAnatomy:
    """Typed anatomy prior for one canonical face, SI metres (``None`` when invalid)."""

    face_index: int
    mapped: bool
    depth_to_bone_m: float | None
    dist_to_bone_3d_m: float | None
    dist_to_superficial_vein_m: float | None
    dist_to_cutaneous_nerve_m: float | None
    backing_class: str
    depth_to_bone_valid: bool
    backing_class_valid: bool
    superficial_vein_valid: bool
    cutaneous_nerve_valid: bool
    low_confidence: bool
    bone_protrusion_clamped: bool
    interosseous_gap: bool
    cutaneous_nerve_low_confidence: bool = False

    @property
    def nearest_bone_fallback(self) -> bool:
        """A guarded hit supplies only the separate nearest-bone distance."""
        return (self.mapped and self.low_confidence and not self.depth_to_bone_valid
                and not self.interosseous_gap and self.dist_to_bone_3d_m is not None)

    @property
    def site_backing_class(self) -> str | None:
        """Project to the site-instance prior, which groups tendon and bone as hard backing."""
        if not self.backing_class_valid or self.backing_class == "unmapped":
            return None
        return "bone" if self.backing_class == "tendon" else self.backing_class


@dataclass(frozen=True)
class BodyAnatomyField:
    """Hash-bound per-face tissue field over one body surface, SI metres."""

    schema: str
    authority: str
    body: Mapping[str, str]
    manifest_sha256: str
    payload_sha256: str
    sources: tuple[Mapping[str, Any], ...]
    validation: Mapping[str, Any]
    coverage: Mapping[str, Any]
    builder: Mapping[str, Any]
    face_count: int
    depth_to_bone_m: np.ndarray
    dist_to_bone_3d_m: np.ndarray
    dist_to_superficial_vein_m: np.ndarray
    dist_to_cutaneous_nerve_m: np.ndarray
    backing_class_code: np.ndarray
    flags: np.ndarray
    cutaneous_nerve_low_confidence: np.ndarray
    cutaneous_nerves: Mapping[str, Any] = field(default_factory=dict)

    @property
    def mapped(self) -> np.ndarray:
        return (self.flags & FLAG_MAPPED) != 0

    @property
    def depth_to_bone_valid(self) -> np.ndarray:
        return (self.flags & FLAG_DEPTH_TO_BONE_VALID) != 0

    @property
    def nearest_bone_fallback(self) -> np.ndarray:
        """Faces with a guarded hit and a nearest-bone distance in dist_to_bone_3d_m."""
        return self.mapped & self.low_confidence & ~self.depth_to_bone_valid & ~self.interosseous_gap & np.isfinite(self.dist_to_bone_3d_m)

    @property
    def backing_class_valid(self) -> np.ndarray:
        return (self.flags & FLAG_BACKING_CLASS_VALID) != 0

    @property
    def superficial_vein_valid(self) -> np.ndarray:
        return (self.flags & FLAG_SUPERFICIAL_VEIN_VALID) != 0

    @property
    def low_confidence(self) -> np.ndarray:
        return (self.flags & FLAG_LOW_CONFIDENCE) != 0

    @property
    def bone_protrusion_clamped(self) -> np.ndarray:
        return (self.flags & FLAG_BONE_PROTRUSION_CLAMPED) != 0

    @property
    def interosseous_gap(self) -> np.ndarray:
        return (self.flags & FLAG_INTEROSSEOUS_GAP) != 0

    @property
    def cutaneous_nerve_valid(self) -> np.ndarray:
        return (self.flags & FLAG_CUTANEOUS_NERVE_VALID) != 0

    def backing_classes(self) -> np.ndarray:
        """Per-face backing class names as a ``(F,)`` string array."""
        return np.asarray(BACKING_CLASSES, dtype=object)[self.backing_class_code].astype(str)

    def face(self, index: int) -> FaceAnatomy:
        """Return the typed anatomy record for one canonical face index."""
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise AnatomyError("anatomy_range", f"face index must be an int, got {index!r}")
        idx = int(index)
        if not 0 <= idx < self.face_count:
            raise AnatomyError("anatomy_range", f"face index {idx} outside [0, {self.face_count})")
        f = int(self.flags[idx])
        return FaceAnatomy(
            face_index=idx,
            mapped=bool(f & FLAG_MAPPED),
            depth_to_bone_m=_opt_float(self.depth_to_bone_m[idx]),
            dist_to_bone_3d_m=_opt_float(self.dist_to_bone_3d_m[idx]),
            dist_to_superficial_vein_m=_opt_float(self.dist_to_superficial_vein_m[idx]),
            dist_to_cutaneous_nerve_m=_opt_float(self.dist_to_cutaneous_nerve_m[idx]),
            backing_class=BACKING_CLASSES[int(self.backing_class_code[idx])],
            depth_to_bone_valid=bool(f & FLAG_DEPTH_TO_BONE_VALID),
            backing_class_valid=bool(f & FLAG_BACKING_CLASS_VALID),
            superficial_vein_valid=bool(f & FLAG_SUPERFICIAL_VEIN_VALID),
            cutaneous_nerve_valid=bool(f & FLAG_CUTANEOUS_NERVE_VALID),
            low_confidence=bool(f & FLAG_LOW_CONFIDENCE),
            bone_protrusion_clamped=bool(f & FLAG_BONE_PROTRUSION_CLAMPED),
            interosseous_gap=bool(f & FLAG_INTEROSSEOUS_GAP),
            cutaneous_nerve_low_confidence=bool(self.cutaneous_nerve_low_confidence[idx]),
        )


def _opt_float(value: Any) -> float | None:
    out = float(value)
    return None if np.isnan(out) else out


def default_anatomy_manifest(repo: Path | str | None = None) -> Path:
    return Path(repo or repo_root()) / DEFAULT_MANIFEST_REL


def _quantize_m(values_m: np.ndarray, label: str, *, max_steps: int = SENTINEL_01MM) -> np.ndarray:
    arr = np.asarray(values_m)
    if arr.ndim != 1:
        raise AnatomyError("anatomy_range", f"{label} must be 1D, got shape {arr.shape}")
    if arr.size and arr.dtype.kind not in "iuf":
        raise AnatomyError("anatomy_range", f"{label} must contain numeric distances, got dtype {arr.dtype}")
    arr = arr.astype(np.float64, copy=False)
    if np.isinf(arr).any():
        raise AnatomyError("anatomy_range", f"{label} contains infinite distance")
    valid = ~np.isnan(arr)
    if valid.any() and float(arr[valid].min()) < 0.0:
        raise AnatomyError("anatomy_range", f"{label} contains negative distance")
    out = np.full(len(arr), SENTINEL_01MM, dtype="<u2")
    if valid.any():
        scaled = np.rint(arr[valid] / UNIT_M)
        if float(scaled.max()) >= max_steps:
            raise AnatomyError("anatomy_range", f"{label} exceeds uint16 0.1 mm capacity")
        out[valid] = scaled.astype("<u2")
    return out


def _validate_u8(values: np.ndarray, label: str, *, upper: int = 256) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise AnatomyError("anatomy_range", f"{label} must be 1D, got shape {arr.shape}")
    if arr.size and arr.dtype.kind not in "iu":
        raise AnatomyError("anatomy_range", f"{label} must contain integers, got dtype {arr.dtype}")
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= upper):
        raise AnatomyError("anatomy_range", f"{label} out of range [0, {upper})")
    return arr.astype(np.uint8, copy=False)


def _quantize_nerve_m(
    values_m: np.ndarray,
    low_confidence: np.ndarray | None,
) -> np.ndarray:
    out = _quantize_m(values_m, "dist_to_cutaneous_nerve_m", max_steps=NERVE_DIST_MASK)
    if low_confidence is None:
        return out
    lc = np.asarray(low_confidence)
    if lc.ndim != 1 or len(lc) != len(out):
        raise AnatomyError("anatomy_range", "cutaneous_nerve_low_confidence must be a 1D mask matching face count")
    if lc.dtype != np.bool_:
        raise AnatomyError("anatomy_range", f"cutaneous_nerve_low_confidence must be bool, got dtype {lc.dtype}")
    if (lc & (out == SENTINEL_01MM)).any():
        raise AnatomyError("anatomy_range", "cutaneous_nerve_low_confidence set on invalid nerve face")
    out[lc] |= np.uint16(NERVE_LOW_CONFIDENCE_FLAG)
    return out


def pack_anatomy_records(
    depth_to_bone_m: np.ndarray,
    dist_to_bone_3d_m: np.ndarray,
    dist_to_superficial_vein_m: np.ndarray,
    backing_class_code: np.ndarray,
    flags: np.ndarray,
    dist_to_cutaneous_nerve_m: np.ndarray | None = None,
    cutaneous_nerve_low_confidence: np.ndarray | None = None,
) -> bytes:
    """Encode per-face arrays into the canonical little-endian ``<HHHBBH`` buffer."""
    depth_q = _quantize_m(depth_to_bone_m, "depth_to_bone_m")
    n = len(depth_q)
    nerve = np.full(n, np.nan, dtype=np.float64) if dist_to_cutaneous_nerve_m is None else dist_to_cutaneous_nerve_m
    d3_q = _quantize_m(dist_to_bone_3d_m, "dist_to_bone_3d_m")
    vein_q = _quantize_m(dist_to_superficial_vein_m, "dist_to_superficial_vein_m")
    nerve_q = _quantize_nerve_m(nerve, cutaneous_nerve_low_confidence)
    backing = _validate_u8(backing_class_code, "backing_class", upper=len(BACKING_CLASSES))
    flag_arr = _validate_u8(flags, "flags")
    if any(len(a) != n for a in (d3_q, vein_q, backing, flag_arr, nerve_q)):
        raise AnatomyError("anatomy_range", "all per-face arrays must share the same length")
    table = np.empty(n, dtype=RECORD_DTYPE)
    table["depth_to_bone_ray_01mm"] = depth_q
    table["dist_to_bone_3d_01mm"] = d3_q
    table["dist_to_superficial_vein_01mm"] = vein_q
    table["backing_class"] = backing
    table["flags"] = flag_arr
    table["dist_to_cutaneous_nerve_01mm"] = nerve_q
    _check_packed_consistency(table)
    return table.tobytes()


def _decode_01mm(raw: np.ndarray) -> np.ndarray:
    out = raw.astype(np.float64) * UNIT_M
    out[raw == SENTINEL_01MM] = np.nan
    return out


def _decode_nerve_word(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = raw != SENTINEL_01MM
    dist = np.full(len(raw), np.nan, dtype=np.float64)
    dist[valid] = (raw[valid] & NERVE_DIST_MASK).astype(np.float64) * UNIT_M
    low_conf = valid & ((raw & NERVE_LOW_CONFIDENCE_FLAG) != 0)
    return dist, low_conf


def _check_packed_consistency(table: np.ndarray) -> None:
    backing = table["backing_class"]
    flags = table["flags"]
    if backing.size and int(backing.max()) >= len(BACKING_CLASSES):
        raise AnatomyError("anatomy_range", "backing_class contains unknown enum code")
    mapped = (flags & FLAG_MAPPED) != 0
    bone_valid = (flags & FLAG_DEPTH_TO_BONE_VALID) != 0
    back_valid = (flags & FLAG_BACKING_CLASS_VALID) != 0
    vein_valid = (flags & FLAG_SUPERFICIAL_VEIN_VALID) != 0
    nerve_valid = (flags & FLAG_CUTANEOUS_NERVE_VALID) != 0
    raw_nerve = table["dist_to_cutaneous_nerve_01mm"]
    if not np.array_equal(bone_valid, table["depth_to_bone_ray_01mm"] != SENTINEL_01MM):
        raise AnatomyError("anatomy_range", "depth_to_bone_valid flag disagrees with sentinel")
    if not np.array_equal(back_valid, backing != 0):
        raise AnatomyError("anatomy_range", "backing_class_valid flag disagrees with backing_class")
    if not np.array_equal(vein_valid, table["dist_to_superficial_vein_01mm"] != SENTINEL_01MM):
        raise AnatomyError("anatomy_range", "superficial_vein_valid flag disagrees with sentinel")
    if not np.array_equal(nerve_valid, raw_nerve != SENTINEL_01MM):
        raise AnatomyError("anatomy_range", "cutaneous_nerve_valid flag disagrees with sentinel")
    if (nerve_valid & ((raw_nerve & NERVE_DIST_MASK) >= NERVE_DIST_MASK)).any():
        raise AnatomyError("anatomy_range", "dist_to_cutaneous_nerve_01mm uses reserved sentinel distance")
    if ((~mapped) & (bone_valid | back_valid | vein_valid | nerve_valid)).any():
        raise AnatomyError("anatomy_range", "unmapped face carries a valid tissue flag")
    if ((~mapped) & (table["dist_to_bone_3d_01mm"] != SENTINEL_01MM)).any():
        raise AnatomyError("anatomy_range", "unmapped face carries a 3D bone distance")


def _validate_manifest(manifest: object, expected_body: Mapping[str, str]) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise AnatomyError("anatomy_schema", "manifest must be a JSON object")
    if manifest.get("schema") != ANATOMY_SCHEMA:
        raise AnatomyError("anatomy_schema", f"expected schema {ANATOMY_SCHEMA!r}, got {manifest.get('schema')!r}")
    if manifest.get("authority") != ANATOMY_AUTHORITY:
        raise AnatomyError("anatomy_authority", f"authority must be {ANATOMY_AUTHORITY!r}")
    body = manifest.get("body")
    if not isinstance(body, dict) or body.keys() != EXPECTED_BODY.keys() or body != expected_body:
        raise AnatomyError("anatomy_body_mismatch", "manifest body hashes do not match expected body")
    if not isinstance(body["model_spec_id"], str) or not body["model_spec_id"].strip():
        raise AnatomyError("anatomy_body_mismatch", "body must identify its model spec")
    if not all(_is_digest(body[key]) for key in EXPECTED_BODY if key.endswith("_sha256")):
        raise AnatomyError("anatomy_body_mismatch", "body requires five SHA-256 digests")
    _validate_sources(manifest.get("sources"))
    _validate_validation_block(manifest.get("validation"))
    if "cutaneous_nerves" in manifest:
        _validate_cutaneous_nerves(manifest.get("cutaneous_nerves"))
    return manifest


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _validate_sources(sources: object) -> None:
    if not isinstance(sources, list) or not sources:
        raise AnatomyError("anatomy_provenance", "manifest must list at least one source")
    for idx, src in enumerate(sources):
        if not isinstance(src, dict):
            raise AnatomyError("anatomy_provenance", f"sources[{idx}] must be an object")
        missing = [k for k in _REQUIRED_SOURCE_KEYS if not isinstance(src.get(k), str) or not src[k].strip()]
        if missing:
            raise AnatomyError("anatomy_provenance", f"sources[{idx}] missing {', '.join(missing)}")
        if not _is_digest(src["archive_sha256"]):
            raise AnatomyError("anatomy_provenance", f"sources[{idx}] requires an archive SHA-256")


def _validate_validation_block(validation: object) -> None:
    if not isinstance(validation, dict) or not isinstance(validation.get("segments"), dict) or not validation["segments"]:
        raise AnatomyError("anatomy_provenance", "validation.segments must record per-segment held-out error")


def _validate_cutaneous_nerves(nerves: object) -> None:
    if not isinstance(nerves, dict):
        raise AnatomyError("anatomy_provenance", "cutaneous_nerves must be an object")
    if not isinstance(nerves.get("origin"), str) or not nerves["origin"].strip():
        raise AnatomyError("anatomy_provenance", "cutaneous_nerves.origin must be a non-empty string")
    if not isinstance(nerves.get("is_measurement"), bool):
        raise AnatomyError("anatomy_provenance", "cutaneous_nerves.is_measurement must be a boolean")
    if not isinstance(nerves.get("corridors"), list) or not nerves["corridors"]:
        raise AnatomyError("anatomy_provenance", "cutaneous_nerves.corridors must be a non-empty list")


def _validate_payload_header(payload: object, expected_face_count: int | None) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise AnatomyError("anatomy_payload_mismatch", "payload metadata must be an object")
    face_count = payload.get("face_count")
    if isinstance(face_count, bool) or not isinstance(face_count, int) or face_count <= 0:
        raise AnatomyError("anatomy_payload_mismatch", "payload.face_count must be a positive int")
    if expected_face_count is not None and face_count != expected_face_count:
        raise AnatomyError("anatomy_payload_mismatch", f"face_count {face_count} != expected {expected_face_count}")
    checks = (
        (payload.get("record_bytes") == RECORD_BYTES, "record_bytes"),
        (payload.get("endian") == "little", "endian"),
        (payload.get("layout") == RECORD_LAYOUT, "layout"),
        (payload.get("byte_length") == face_count * RECORD_BYTES, "byte_length"),
        (payload.get("unit_m") == UNIT_M, "unit_m"),
        (payload.get("unit_mm") == UNIT_M * 1000, "unit_mm"),
        (payload.get("fields") == RECORD_FIELDS, "fields"),
        (payload.get("sentinel") == SENTINEL_01MM, "sentinel"),
    )
    bad = [name for ok, name in checks if not ok]
    if bad:
        raise AnatomyError("anatomy_payload_mismatch", f"unsupported payload fields: {', '.join(bad)}")
    return payload


def _resolve_payload_path(manifest_path: Path, payload_rel: object) -> Path:
    if not isinstance(payload_rel, str) or not payload_rel.strip():
        raise AnatomyError("anatomy_payload_mismatch", "payload.path must be a non-empty string")
    candidate = (manifest_path.parent / payload_rel).resolve()
    if manifest_path.parent.resolve() not in candidate.parents:
        raise AnatomyError("anatomy_payload_mismatch", f"payload.path escapes manifest directory: {payload_rel!r}")
    return candidate


def load_anatomy_field(
    manifest_path: str | Path | None = None,
    *,
    expected_body: Mapping[str, str] | None = None,
    expected_face_count: int | None = None,
) -> BodyAnatomyField:
    """Load and validate a hash-bound per-face body anatomy field (SI metres)."""
    path = default_anatomy_manifest() if manifest_path is None else Path(manifest_path)
    body_want = EXPECTED_BODY if expected_body is None else expected_body
    face_want = FACE_COUNT if body_want == EXPECTED_BODY and expected_face_count is None else expected_face_count
    raw_manifest = path.read_bytes()
    manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()
    try:
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AnatomyError("anatomy_schema", f"{path}: invalid JSON") from exc
    manifest = _validate_manifest(manifest, body_want)
    payload = _validate_payload_header(manifest.get("payload"), face_want)
    bin_path = _resolve_payload_path(path, payload.get("path"))
    if not bin_path.is_file():
        raise AnatomyError("anatomy_payload_mismatch", f"payload file missing: {bin_path}")
    raw_bin = bin_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bin).hexdigest()
    if actual_sha != payload.get("sha256"):
        raise AnatomyError("anatomy_payload_mismatch", "payload sha256 mismatch")
    if len(raw_bin) != payload["byte_length"]:
        raise AnatomyError("anatomy_payload_mismatch", f"payload size {len(raw_bin)} != {payload['byte_length']}")
    table = np.frombuffer(raw_bin, dtype=RECORD_DTYPE)
    _check_packed_consistency(table)
    nerve_dist_m, nerve_low_conf = _decode_nerve_word(table["dist_to_cutaneous_nerve_01mm"])
    return BodyAnatomyField(
        schema=ANATOMY_SCHEMA,
        authority=ANATOMY_AUTHORITY,
        body=dict(manifest["body"]),
        manifest_sha256=manifest_sha256,
        payload_sha256=actual_sha,
        sources=tuple(manifest["sources"]),
        validation=manifest["validation"],
        coverage=manifest.get("coverage") or {},
        builder=manifest.get("builder") or {},
        face_count=int(payload["face_count"]),
        depth_to_bone_m=_decode_01mm(table["depth_to_bone_ray_01mm"]),
        dist_to_bone_3d_m=_decode_01mm(table["dist_to_bone_3d_01mm"]),
        dist_to_superficial_vein_m=_decode_01mm(table["dist_to_superficial_vein_01mm"]),
        dist_to_cutaneous_nerve_m=nerve_dist_m,
        backing_class_code=table["backing_class"].copy(),
        flags=table["flags"].copy(),
        cutaneous_nerve_low_confidence=nerve_low_conf,
        cutaneous_nerves=manifest.get("cutaneous_nerves") or {},
    )
