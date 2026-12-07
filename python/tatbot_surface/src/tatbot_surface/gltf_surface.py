"""Read the one checked-in SOMA mid browser surface without Three.js.

The GLB is a rendering view: vertices are expanded at UV seams, but every
corner carries ``_SOMA_VERTEX``. Reconstructing that attribute proves both
the upstream triangle order and the canonical 18,056-vertex rest surface used
by Python contracts and browser placements.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_ID = "mhr-soma-v1"
MODEL_SPEC_SHA256 = "234a951c4e534b5ec7826907eaf2ee86d1d287f62e26e530b85e1dff5d44bd1d"
TOPOLOGY_SHA256 = "e0ca7ee25dc0b4c8d841bb2626e364bb88b7af7fae037e30854728842e320a18"
REST_SURFACE_SHA256 = "caa66dff9b3625771c8f4c35bfe59556d30acdc3800880106f98f0ce75c49a95"

_VERTEX_COUNT = 18_056
_FACE_COUNT = 36_108
_CORNER_COUNT = _FACE_COUNT * 3
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942
_GLTF_TRIANGLES = 4
_REQUIRED_ATTRIBUTES = frozenset({"POSITION", "NORMAL", "TEXCOORD_0", "_SOMA_VERTEX"})
_EXPECTED_EXTRAS = {
    "schema": "tatbot.soma-browser-surface/1",
    "model_spec_id": MODEL_ID,
    "model_spec_sha256": MODEL_SPEC_SHA256,
    "surface_sha256": REST_SURFACE_SHA256,
    "topology_sha256": TOPOLOGY_SHA256,
    "coordinate_frame": "tatbot-z-up-front-minus-y-metres",
    "face_order": "SOMA-mid-upstream",
    "uv_set": "st-face-varying",
}

_COMPONENTS = {
    5120: np.dtype("i1"),
    5121: np.dtype("u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class GlbSurfaceError(ValueError):
    """The derived browser asset does not implement its locked surface contract."""


def _topology_digest(faces: np.ndarray) -> str:
    array = np.ascontiguousarray(faces, dtype="<i4")
    dimensions = ",".join(str(item) for item in array.shape)
    header = f"dtype={array.dtype.str};shape={dimensions};order=C\n".encode()
    return hashlib.sha256(header + array.tobytes(order="C")).hexdigest()


def _reconstruct_indexed_vertices(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    indexed = np.empty((_VERTEX_COUNT, 3), dtype="<f4")
    seen = np.zeros(_VERTEX_COUNT, dtype=bool)
    expanded = np.asarray(vertices, dtype="<f4").reshape(-1, 3)
    corners = np.asarray(faces).reshape(-1).astype(np.intp)
    indexed[corners] = expanded
    seen[corners] = True
    differs = np.flatnonzero(~np.all(indexed[corners] == expanded, axis=1))
    if differs.size:
        raise GlbSurfaceError(f"vertex {int(corners[differs[0]])} differs across faces")
    if not seen.all():
        raise GlbSurfaceError("omits canonical vertices")
    return indexed


def _surface_digest(vertices: np.ndarray) -> str:
    # Match the browser contract even when callers promote the GLB positions to float64.
    quantized = np.rint(np.asarray(vertices, dtype=np.float32) / np.float32(0.00001)).astype("<i8")
    header = b"dtype=<i8;shape=18056,3;order=C;quantization_m=0.00001;axes=x,-z,y\n"
    return hashlib.sha256(header + quantized.tobytes(order="C")).hexdigest()


@dataclass(frozen=True)
class CanonicalSurface:
    vertices: np.ndarray
    """Face-expanded float32 vertices, shape ``(36108, 3, 3)``."""

    indexed_vertices: np.ndarray
    """Canonical SOMA mid vertices, shape ``(18056, 3)``."""

    faces: np.ndarray
    """Canonical SOMA mid triangle indices, shape ``(36108, 3)``."""

    @property
    def sha256(self) -> str:
        return _surface_digest(self.indexed_vertices)

    @property
    def topology_sha256(self) -> str:
        return _topology_digest(self.faces)


def _load_glb(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise GlbSurfaceError(f"{path}: not a binary glTF file")
    _, version, total = struct.unpack_from("<4sII", raw, 0)
    if version != 2 or total != len(raw):
        raise GlbSurfaceError(f"{path}: unsupported glTF header")
    offset = 12
    chunks: dict[int, bytes] = {}
    while offset < len(raw):
        if offset + 8 > len(raw):
            raise GlbSurfaceError(f"{path}: truncated GLB chunk header")
        length, kind = struct.unpack_from("<II", raw, offset)
        offset += 8
        if offset + length > len(raw):
            raise GlbSurfaceError(f"{path}: truncated GLB chunk")
        chunks[kind] = raw[offset : offset + length]
        offset += length
    try:
        document = json.loads(chunks[_CHUNK_JSON].decode("utf-8"))
        binary = chunks[_CHUNK_BIN]
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GlbSurfaceError(f"{path}: missing or invalid JSON/BIN chunk") from exc
    if not isinstance(document, dict):
        raise GlbSurfaceError(f"{path}: GLB JSON chunk must be an object")
    return document, binary


def _nonneg_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise GlbSurfaceError(f"{label} must be a non-negative integer")
    return value


def _accessor_layout(accessor: dict, view: object, packed: int, count: int, bin_len: int) -> tuple[int, int]:
    if not isinstance(view, dict):
        raise GlbSurfaceError("bufferView must be an object")
    if _nonneg_int(view.get("buffer"), "bufferView buffer") != 0:
        raise GlbSurfaceError("bufferView must reference the embedded BIN buffer")
    view_offset = _nonneg_int(view.get("byteOffset", 0), "bufferView byteOffset")
    view_length = _nonneg_int(view.get("byteLength"), "bufferView byteLength")
    acc_offset = _nonneg_int(accessor.get("byteOffset", 0), "accessor byteOffset")
    stride = _nonneg_int(view.get("byteStride", packed), "bufferView byteStride")
    span = (count - 1) * stride + packed
    if view_offset + view_length > bin_len:
        raise GlbSurfaceError("bufferView extends beyond BIN chunk")
    if stride < packed or acc_offset + span > view_length:
        raise GlbSurfaceError("accessor extends beyond bufferView")
    return view_offset + acc_offset, stride


def _accessor(document: dict, binary: bytes, index: int) -> np.ndarray:
    _nonneg_int(index, "accessor index")
    try:
        accessor = document["accessors"][index]
        view_index = _nonneg_int(accessor["bufferView"], "bufferView index")
        view = document["bufferViews"][view_index]
    except (KeyError, IndexError, TypeError) as exc:
        raise GlbSurfaceError(f"invalid accessor {index}") from exc
    if "sparse" in accessor:
        raise GlbSurfaceError("sparse glTF accessors are not supported")
    if accessor.get("normalized"):
        raise GlbSurfaceError("normalized glTF accessors are not supported")
    dtype = _COMPONENTS.get(accessor.get("componentType"))
    width = _WIDTHS.get(accessor.get("type"))
    if dtype is None or width is None:
        raise GlbSurfaceError(
            f"unsupported accessor {accessor.get('componentType')}/{accessor.get('type')}"
        )
    count = accessor.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise GlbSurfaceError("accessor count must be a positive integer")
    packed = dtype.itemsize * width
    offset, stride = _accessor_layout(accessor, view, packed, count, len(binary))
    return np.ndarray(
        (count, width),
        dtype=dtype,
        buffer=binary,
        offset=offset,
        strides=(stride, dtype.itemsize),
    ).copy()


def _quat_matrix(value) -> np.ndarray:
    x, y, z, w = np.asarray(value, dtype=np.float64)
    norm = x * x + y * y + z * z + w * w
    if not math.isfinite(norm) or norm < 1e-20:
        raise GlbSurfaceError("node quaternion is invalid")
    scale = 2.0 / norm
    return np.asarray(
        [
            [1 - scale * (y * y + z * z), scale * (x * y - w * z), scale * (x * z + w * y)],
            [scale * (x * y + w * z), 1 - scale * (x * x + z * z), scale * (y * z - w * x)],
            [scale * (x * z - w * y), scale * (y * z + w * x), 1 - scale * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4, order="F")
    translation = np.eye(4)
    translation[:3, 3] = node.get("translation", [0, 0, 0])
    rotation = np.eye(4)
    rotation[:3, :3] = _quat_matrix(node.get("rotation", [0, 0, 0, 1]))
    scale = np.eye(4)
    scale[np.arange(3), np.arange(3)] = node.get("scale", [1, 1, 1])
    return translation @ rotation @ scale


def _world_matrices(document: dict) -> list[np.ndarray]:
    nodes = document.get("nodes", [])
    parents: dict[int, int] = {}
    for parent, node in enumerate(nodes):
        for child in node.get("children", []):
            if child in parents:
                raise GlbSurfaceError(f"node {child} has multiple parents")
            parents[child] = parent
    cache: dict[int, np.ndarray] = {}

    def world(index: int, active: frozenset[int] = frozenset()) -> np.ndarray:
        if index in active:
            raise GlbSurfaceError("node hierarchy contains a cycle")
        if index not in cache:
            local = _node_matrix(nodes[index])
            cache[index] = world(parents[index], active | {index}) @ local if index in parents else local
        return cache[index]

    return [world(index) for index in range(len(nodes))]


def _validate_extras(document: dict, path: Path) -> None:
    extras = document.get("extras")
    if not isinstance(extras, dict) or any(
        extras.get(key) != value for key, value in _EXPECTED_EXTRAS.items()
    ):
        raise GlbSurfaceError(f"{path}: model, frame, or digest metadata is not reviewed")


def _soma_primitive(document: dict, path: Path) -> tuple[int, dict]:
    nodes = document.get("nodes", [])
    matching = [index for index, node in enumerate(nodes) if node.get("name") == "SOMA"]
    if len(matching) != 1:
        raise GlbSurfaceError(f"{path}: expected exactly one SOMA node")
    node_index = matching[0]
    try:
        primitives = document["meshes"][nodes[node_index]["mesh"]]["primitives"]
    except (KeyError, IndexError, TypeError) as exc:
        raise GlbSurfaceError(f"{path}: SOMA node has no valid mesh") from exc
    if len(primitives) != 1 or primitives[0].get("mode", _GLTF_TRIANGLES) != _GLTF_TRIANGLES:
        raise GlbSurfaceError(f"{path}: SOMA must contain one triangle primitive")
    primitive = primitives[0]
    attributes = primitive.get("attributes", {})
    if set(attributes) != _REQUIRED_ATTRIBUTES or "indices" not in primitive:
        raise GlbSurfaceError(f"{path}: SOMA primitive attributes differ from the reviewed set")
    return node_index, primitive


def _read_soma_corners(
    document: dict, binary: bytes, primitive: dict, path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    attributes = primitive["attributes"]
    positions = _accessor(document, binary, attributes["POSITION"]).astype(np.float64)
    normals = _accessor(document, binary, attributes["NORMAL"])
    uvs = _accessor(document, binary, attributes["TEXCOORD_0"])
    source = _accessor(document, binary, attributes["_SOMA_VERTEX"])
    indices = _accessor(document, binary, primitive["indices"])
    if not (
        positions.shape == (_CORNER_COUNT, 3)
        and normals.shape == (_CORNER_COUNT, 3)
        and uvs.shape == (_CORNER_COUNT, 2)
        and source.shape == (_CORNER_COUNT, 1)
        and indices.shape == (_CORNER_COUNT, 1)
        and np.array_equal(indices[:, 0], np.arange(_CORNER_COUNT))
    ):
        raise GlbSurfaceError(f"{path}: accessor shapes or invariant corner indices changed")
    return positions, source[:, 0]


def _soma_faces(source: np.ndarray, path: Path) -> np.ndarray:
    if not np.isfinite(source).all() or (source.dtype.kind == "f" and not np.array_equal(source, np.trunc(source))):
        raise GlbSurfaceError(f"{path}: surface contains invalid values or source indices")
    if int(source.min()) != 0 or int(source.max()) != _VERTEX_COUNT - 1:
        raise GlbSurfaceError(f"{path}: surface contains invalid values or source indices")
    return np.asarray(source, dtype="<i4").reshape(_FACE_COUNT, 3)


def load_canonical_surface(path: str | Path) -> CanonicalSurface:
    path = Path(path)
    document, binary = _load_glb(path)
    _validate_extras(document, path)
    node_index, primitive = _soma_primitive(document, path)
    positions, source = _read_soma_corners(document, binary, primitive, path)
    worlds = _world_matrices(document)
    points = np.concatenate([positions, np.ones((len(positions), 1))], axis=1)
    expanded = (worlds[node_index] @ points.T).T[:, :3].astype("<f4")
    if not np.isfinite(expanded).all():
        raise GlbSurfaceError(f"{path}: surface contains invalid values or source indices")
    faces = _soma_faces(source, path)
    try:
        indexed = _reconstruct_indexed_vertices(expanded, faces)
    except GlbSurfaceError as exc:
        raise GlbSurfaceError(f"{path}: {exc}") from exc
    result = CanonicalSurface(
        vertices=expanded.reshape(_FACE_COUNT, 3, 3),
        indexed_vertices=indexed,
        faces=faces,
    )
    if result.sha256 != REST_SURFACE_SHA256 or result.topology_sha256 != TOPOLOGY_SHA256:
        raise GlbSurfaceError(f"{path}: reconstructed canonical digest mismatch")
    return result
