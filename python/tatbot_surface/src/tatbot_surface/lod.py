"""Derived surface LoD refinement with exact parent-face and barycentric correspondence.

Builds a conforming fine triangle mesh over all or part of a canonical surface
by Rivara longest-edge bisection without changing the canonical ``topology_sha256``.
Every fine face lies inside exactly one parent face with explicit ``(3, 3)``
parent barycentric coordinates, and every added vertex is recorded as an ordered
midpoint split ``(u, v)`` so any posed mid mesh poses the fine mesh directly with
no extra pose-cache bytes.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import sys
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from tatbot_surface.anatomy import (
    ANATOMY_AUTHORITY,
    ANATOMY_SCHEMA,
    DEFAULT_MANIFEST_REL,
    EXPECTED_BODY,
    RECORD_BYTES,
    RECORD_FIELDS,
    RECORD_LAYOUT,
    SENTINEL_01MM,
    UNIT_M,
    AnatomyError,
    BodyAnatomyField,
    default_anatomy_manifest,
    load_anatomy_field,
)
from tatbot_surface.gltf_surface import CanonicalSurface, load_canonical_surface
from tatbot_surface.repo import repo_root

LOD_SCHEMA = "tatbot.surface-lod-anatomy/1"
DEFAULT_LOD_MANIFEST_REL = Path("python/tatbot_surface/data/anatomy/fine/mhr-soma-v1.lod-8mm.lod.json")
_MAX_REFINEMENT_PASSES = 32
_BARY_TOL = 1e-6


class SurfaceLodError(ValueError):
    """A refined surface LoD or bundle failed validation."""


@dataclass(frozen=True)
class RefinedSurfaceLod:
    """Conforming refined triangle mesh bound to a canonical base topology."""

    region: str
    max_edge_m: float
    base_vertex_indices: np.ndarray
    """``(V_base,)`` int32 canonical base vertex indices used by this region."""
    split_edges: np.ndarray
    """``(V_new, 2)`` int32 ordered midpoint splits creating vertices ``V_base..V_lod-1``."""
    vertices: np.ndarray
    """``(V_lod, 3)`` float64 rest vertices in metres."""
    faces: np.ndarray
    """``(F_lod, 3)`` int32 triangle indices into ``vertices``."""
    parent_face: np.ndarray
    """``(F_lod,)`` int32 canonical face index owning each refined face."""
    parent_bary: np.ndarray
    """``(F_lod, 3, 3)`` float64 parent barycentric weights for each fine triangle's 3 corners."""

    @property
    def base_vertex_count(self) -> int:
        return int(len(self.base_vertex_indices))

    @property
    def face_count(self) -> int:
        return int(len(self.faces))

    def pose_vertices(self, posed_base_vertices: np.ndarray) -> np.ndarray:
        """Evaluate fine vertices from coordinates indexed by canonical vertex ID."""
        base = np.asarray(posed_base_vertices, dtype=np.float64)
        if base.ndim != 2 or base.shape[1] != 3 or not np.isfinite(base).all():
            raise SurfaceLodError("posed_base_vertices must be a finite (V, 3) array")
        if self.base_vertex_indices.size and int(self.base_vertex_indices.max()) >= len(base):
            raise SurfaceLodError("posed_base_vertices has fewer vertices than base_vertex_indices")
        n_base = self.base_vertex_count
        out = np.empty((n_base + len(self.split_edges), 3), dtype=np.float64)
        out[:n_base] = base[self.base_vertex_indices]
        for level_ids, parents in _split_levels(n_base, self.split_edges):
            out[level_ids] = 0.5 * (out[parents[:, 0]] + out[parents[:, 1]])
        return out

    def flat_normals(self, vertices: np.ndarray | None = None) -> np.ndarray:
        """Unit outward flat triangle normals ``(F_lod, 3)``."""
        verts = self.vertices if vertices is None else np.asarray(vertices, dtype=np.float64)
        tri = verts[self.faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        norms = np.linalg.norm(cross, axis=1, keepdims=True)
        return cross / np.maximum(norms, 1e-30)

    def smooth_centroid_normals(
        self,
        base_vertex_normals: np.ndarray,
        base_faces: np.ndarray,
    ) -> np.ndarray:
        """Unit outward normals at fine centroids interpolated from canonical vertex normals."""
        v_nrm = np.asarray(base_vertex_normals, dtype=np.float64)
        b_faces = np.asarray(base_faces, dtype=np.intp)
        centroid_bary = self.parent_bary.mean(axis=1)
        nrm = np.einsum("fj,fjk->fk", centroid_bary, v_nrm[b_faces[self.parent_face]])
        return nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)

    def fine_to_coarse(self, fine_face: int, fine_bary: np.ndarray | tuple[float, float, float]) -> tuple[int, np.ndarray]:
        """Map one fine ``(face, bary)`` address back to its canonical parent ``(face, bary)``."""
        idx = _check_index(fine_face, self.face_count, "fine_face")
        bary = _check_bary(fine_bary)
        coarse_bary = bary @ self.parent_bary[idx]
        coarse_bary = np.clip(coarse_bary, 0.0, 1.0)
        coarse_bary /= coarse_bary.sum()
        return int(self.parent_face[idx]), coarse_bary

    def coarse_to_fine(self, coarse_face: int, coarse_bary: np.ndarray | tuple[float, float, float]) -> tuple[int, np.ndarray]:
        """Map a canonical point to one covering child. Shared edges and vertices have multiple addresses."""
        if isinstance(coarse_face, bool) or not isinstance(coarse_face, (int, np.integer)):
            raise SurfaceLodError("coarse_face must be an int")
        bary = _check_bary(coarse_bary)
        children = np.flatnonzero(self.parent_face == int(coarse_face))
        if not children.size:
            raise SurfaceLodError(f"coarse face {int(coarse_face)} is not covered by this LoD")
        best_child = -1
        best_bary = np.zeros(3, dtype=np.float64)
        best_min = -math.inf
        for cid in children:
            solved = _solve_child_bary(self.parent_bary[cid], bary)
            if solved is None:
                continue
            margin = float(solved.min())
            if margin > best_min:
                best_min = margin
                best_child = int(cid)
                best_bary = solved
        if best_child < 0 or best_min < -_BARY_TOL:
            raise SurfaceLodError(f"point {bary.tolist()} did not land in any child of coarse face {int(coarse_face)}")
        clipped = np.clip(best_bary, 0.0, 1.0)
        clipped /= clipped.sum()
        return best_child, clipped


def _check_index(value: object, upper: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise SurfaceLodError(f"{label} must be an int")
    idx = int(value)
    if not 0 <= idx < upper:
        raise SurfaceLodError(f"{label} {idx} outside [0, {upper})")
    return idx


def _check_bary(value: object) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise SurfaceLodError("barycentric weights must be three finite numbers")
    if float(arr.min()) < -_BARY_TOL or abs(float(arr.sum()) - 1.0) > _BARY_TOL:
        raise SurfaceLodError("barycentric weights must be non-negative and sum to 1")
    clipped = np.clip(arr, 0.0, 1.0)
    return clipped / clipped.sum()


def _solve_child_bary(parent_bary: np.ndarray, target_bary: np.ndarray) -> np.ndarray | None:
    """Solve ``w @ parent_bary == target_bary`` with ``sum(w) == 1`` using the first two coords."""
    a, b, c = parent_bary[0, :2], parent_bary[1, :2], parent_bary[2, :2]
    mat = np.column_stack([b - a, c - a])
    det = float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])
    if abs(det) < 1e-14:
        return None
    rhs = target_bary[:2] - a
    w1 = (rhs[0] * mat[1, 1] - rhs[1] * mat[0, 1]) / det
    w2 = (mat[0, 0] * rhs[1] - mat[1, 0] * rhs[0]) / det
    return np.array([1.0 - w1 - w2, w1, w2], dtype=np.float64)


def _validate_split_edges(n_base: int, split_edges: np.ndarray) -> None:
    if split_edges.ndim != 2 or split_edges.shape[1] != 2 or split_edges.dtype.kind not in "iu":
        raise SurfaceLodError("split_edges must be an integer (N, 2) array")
    child_ids = np.arange(n_base, n_base + len(split_edges))
    if np.any(split_edges < 0) or np.any(split_edges >= child_ids[:, None]):
        raise SurfaceLodError("split_edges must reference vertices created before the child")


def _split_levels(n_base: int, split_edges: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group ordered edge splits by dependency depth for vectorized pose evaluation."""
    _validate_split_edges(n_base, split_edges)
    if len(split_edges) == 0:
        return []
    depth = np.zeros(n_base + len(split_edges), dtype=np.int32)
    for idx, (u, v) in enumerate(split_edges):
        depth[n_base + idx] = max(int(depth[u]), int(depth[v])) + 1
    levels: list[tuple[np.ndarray, np.ndarray]] = []
    max_d = int(depth[n_base:].max())
    for lvl in range(1, max_d + 1):
        local = np.flatnonzero(depth[n_base:] == lvl)
        levels.append((local + n_base, split_edges[local]))
    return levels


def _edge_key(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def _longest_edge_index(v_list: list[np.ndarray], tri: tuple[int, int, int]) -> tuple[int, float]:
    a, b, c = v_list[tri[0]], v_list[tri[1]], v_list[tri[2]]
    lens = (
        float(np.linalg.norm(b - a)),
        float(np.linalg.norm(c - b)),
        float(np.linalg.norm(a - c)),
    )
    le = 0 if lens[0] >= lens[1] and lens[0] >= lens[2] else (1 if lens[1] >= lens[2] else 2)
    return le, lens[le]


def _bisect_triangle(
    tri: tuple[int, int, int],
    pf: int,
    pb: np.ndarray,
    edge: int,
    v_list: list[np.ndarray],
    edge_mid: dict[tuple[int, int], int],
    split_edges: list[tuple[int, int]],
) -> tuple[tuple[tuple[int, int, int], int, np.ndarray], tuple[tuple[int, int, int], int, np.ndarray]]:
    i0, i1, i2 = edge, (edge + 1) % 3, (edge + 2) % 3
    u, v = tri[i0], tri[i1]
    key = _edge_key(u, v)
    mid = edge_mid.get(key)
    if mid is None:
        mid = len(v_list)
        midpoint = 0.5 * (v_list[u] + v_list[v])
        if np.array_equal(midpoint, v_list[u]) or np.array_equal(midpoint, v_list[v]):
            raise SurfaceLodError("edge midpoint rounded to an endpoint during refinement")
        v_list.append(midpoint)
        edge_mid[key] = mid
        split_edges.append(key)
    bm = 0.5 * (pb[i0] + pb[i1])
    c0 = ((tri[i0], mid, tri[i2]), pf, np.stack([pb[i0], bm, pb[i2]]))
    c1 = ((mid, tri[i1], tri[i2]), pf, np.stack([bm, pb[i1], pb[i2]]))
    return c0, c1


def _has_split_edge(tri: tuple[int, int, int], edge_mid: Mapping[tuple[int, int], int]) -> bool:
    return any(_edge_key(tri[e], tri[(e + 1) % 3]) in edge_mid for e in range(3))


def _close_hanging_edges(
    tris: list[tuple[int, int, int]],
    p_face: list[int],
    p_bary: list[np.ndarray],
    v_list: list[np.ndarray],
    edge_mid: dict[tuple[int, int], int],
    split_edges: list[tuple[int, int]],
) -> tuple[list[tuple[int, int, int]], list[int], list[np.ndarray]]:
    """Rivara conforming closure: bisect any triangle touching a split edge along its longest edge."""
    while True:
        closed = True
        next_t: list[tuple[int, int, int]] = []
        next_f: list[int] = []
        next_b: list[np.ndarray] = []
        for tri, pf, pb in zip(tris, p_face, p_bary, strict=True):
            if not _has_split_edge(tri, edge_mid):
                next_t.append(tri)
                next_f.append(pf)
                next_b.append(pb)
                continue
            closed = False
            le, _ = _longest_edge_index(v_list, tri)
            for ct, cf, cb in _bisect_triangle(tri, pf, pb, le, v_list, edge_mid, split_edges):
                next_t.append(ct)
                next_f.append(cf)
                next_b.append(cb)
        tris, p_face, p_bary = next_t, next_f, next_b
        if closed:
            return tris, p_face, p_bary


def _validate_refinement_inputs(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_faces: np.ndarray,
    max_edge_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = np.asarray(vertices, dtype=np.float64)
    f_arr = np.asarray(faces)
    t_arr = np.asarray(target_faces)
    if verts.ndim != 2 or verts.shape[1] != 3 or not np.isfinite(verts).all():
        raise SurfaceLodError("vertices must be a finite (V, 3) array")
    if f_arr.ndim != 2 or f_arr.shape[1] != 3 or not len(f_arr):
        raise SurfaceLodError("faces must be a non-empty (F, 3) array")
    if f_arr.dtype.kind not in "iu" or f_arr.min() < 0 or f_arr.max() >= len(verts):
        raise SurfaceLodError("faces require integer indices into vertices")
    if t_arr.ndim != 1 or t_arr.dtype.kind not in "iu":
        raise SurfaceLodError("target_faces must be a vector of integer indices")
    if t_arr.size == 0 or int(t_arr.min()) < 0 or int(t_arr.max()) >= len(f_arr):
        raise SurfaceLodError("target_faces must be non-empty indices within faces")
    if len(np.unique(t_arr)) != len(t_arr):
        raise SurfaceLodError("target_faces must not contain duplicates")
    if not math.isfinite(max_edge_m) or max_edge_m <= 0.0:
        raise SurfaceLodError("max_edge_m must be finite and positive")
    return verts, f_arr, t_arr


def refine_surface_longest_edge(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_faces: np.ndarray,
    max_edge_m: float,
    *,
    region: str = "body",
) -> RefinedSurfaceLod:
    """Conforming Rivara longest-edge bisection of ``target_faces`` until all edges <= ``max_edge_m``."""
    verts, f_arr, t_arr = _validate_refinement_inputs(vertices, faces, target_faces, max_edge_m)
    sub_faces = f_arr[t_arr]
    base_v, inv = np.unique(sub_faces, return_inverse=True)
    local_faces = inv.reshape(-1, 3).astype(np.int32)
    v_list = [verts[int(i)].copy() for i in base_v]
    tris = [(int(a), int(b), int(c)) for a, b, c in local_faces]
    p_face = [int(f) for f in t_arr]
    p_bary = [np.eye(3, dtype=np.float64) for _ in t_arr]
    edge_mid: dict[tuple[int, int], int] = {}
    split_edges: list[tuple[int, int]] = []

    for _ in range(_MAX_REFINEMENT_PASSES):
        changed = False
        next_t: list[tuple[int, int, int]] = []
        next_f: list[int] = []
        next_b: list[np.ndarray] = []
        for tri, pf, pb in zip(tris, p_face, p_bary, strict=True):
            le, length = _longest_edge_index(v_list, tri)
            if length > max_edge_m:
                changed = True
                for ct, cf, cb in _bisect_triangle(tri, pf, pb, le, v_list, edge_mid, split_edges):
                    next_t.append(ct)
                    next_f.append(cf)
                    next_b.append(cb)
            else:
                next_t.append(tri)
                next_f.append(pf)
                next_b.append(pb)
        tris, p_face, p_bary = _close_hanging_edges(next_t, next_f, next_b, v_list, edge_mid, split_edges)
        if not changed:
            break
    else:
        raise SurfaceLodError(f"refinement did not converge within {_MAX_REFINEMENT_PASSES} passes")

    splits = np.asarray(split_edges, dtype=np.int32).reshape(-1, 2)
    return RefinedSurfaceLod(
        region=region,
        max_edge_m=float(max_edge_m),
        base_vertex_indices=base_v.astype(np.int32),
        split_edges=splits,
        vertices=np.asarray(v_list, dtype=np.float64),
        faces=np.asarray(tris, dtype=np.int32),
        parent_face=np.asarray(p_face, dtype=np.int32),
        parent_bary=np.asarray(p_bary, dtype=np.float64),
    )


def _coordinate_digest(vertices: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(vertices, dtype="<f8")).hexdigest()


def save_lod_bundle(
    out_dir: Path,
    stem: str,
    lod: RefinedSurfaceLod,
    anatomy_bytes: bytes,
    *,
    body: Mapping[str, str] = EXPECTED_BODY,
    sources: list[Mapping[str, Any]],
    validation: Mapping[str, Any],
    builder: Mapping[str, Any],
    normals_mode: str = "smooth",
    cutaneous_nerves: Mapping[str, Any] | None = None,
) -> tuple[Path, Path, Path]:
    """Write hash-bound ``<stem>.lod.json``, ``<stem>.lod.npz``, and ``<stem>.anatomy.bin``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_name = f"{stem}.lod.npz"
    bin_name = f"{stem}.anatomy.bin"
    json_name = f"{stem}.lod.json"
    npz_path = out_dir / npz_name
    bin_path = out_dir / bin_name
    json_path = out_dir / json_name

    np.savez_compressed(
        npz_path,
        base_vertex_indices=lod.base_vertex_indices.astype("<i4"),
        split_edges=lod.split_edges.astype("<i4"),
        faces=lod.faces.astype("<i4"),
        parent_face=lod.parent_face.astype("<i4"),
    )
    bin_path.write_bytes(anatomy_bytes)
    npz_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    bin_sha = hashlib.sha256(anatomy_bytes).hexdigest()
    manifest = {
        "schema": ANATOMY_SCHEMA,
        "authority": ANATOMY_AUTHORITY,
        "body": dict(body),
        "lod": {
            "schema": LOD_SCHEMA,
            "method": "rivara_longest_edge_bisection",
            "region": lod.region,
            "max_edge_m": lod.max_edge_m,
            "normals_mode": normals_mode,
            "base_vertex_count": lod.base_vertex_count,
            "base_vertices_sha256": _coordinate_digest(lod.vertices[:lod.base_vertex_count]),
            "vertex_count": int(len(lod.vertices)),
            "face_count": lod.face_count,
            "mesh_path": npz_name,
            "mesh_sha256": npz_sha,
            "mesh_byte_length": npz_path.stat().st_size,
        },
        "payload": {
            "path": bin_name,
            "sha256": bin_sha,
            "face_count": lod.face_count,
            "record_bytes": RECORD_BYTES,
            "byte_length": len(anatomy_bytes),
            "endian": "little",
            "layout": RECORD_LAYOUT,
            "unit_m": UNIT_M,
            "unit_mm": 0.1,
            "sentinel": SENTINEL_01MM,
            "fields": RECORD_FIELDS,
        },
        "sources": [dict(s) for s in sources],
        "builder": dict(builder),
        "validation": dict(validation),
    }
    if cutaneous_nerves is not None:
        manifest["cutaneous_nerves"] = dict(cutaneous_nerves)
    json_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return json_path, npz_path, bin_path


def _resolve_child_path(manifest_path: Path, rel: object, label: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise SurfaceLodError(f"{label} must be a non-empty string")
    candidate = (manifest_path.parent / rel).resolve()
    if manifest_path.parent.resolve() not in candidate.parents:
        raise SurfaceLodError(f"{label} escapes manifest directory: {rel!r}")
    if not candidate.is_file():
        raise SurfaceLodError(f"{label} missing: {candidate}")
    return candidate


def default_lod_manifest(repo: Path | str | None = None) -> Path:
    return Path(repo or repo_root()) / DEFAULT_LOD_MANIFEST_REL


def _array(data, key, shape, dtype):
    arr = data[key]
    if not isinstance(arr, np.ndarray):
        raise SurfaceLodError(f"{key}: expected an NPY array")
    if arr.dtype != dtype or arr.shape != shape:
        raise SurfaceLodError(f"{key}: expected {dtype} {shape}, got {arr.dtype} {arr.shape}")
    return arr


def _parse_lod_meta(meta: object) -> tuple[str, float, int, int, int]:
    if not isinstance(meta, dict):
        raise SurfaceLodError("manifest.lod must be an object")
    if meta.get("method") != "rivara_longest_edge_bisection" or meta.get("normals_mode") not in ("smooth", "flat"):
        raise SurfaceLodError("unknown LoD refinement or normal convention")
    region = meta.get("region")
    if not isinstance(region, str) or not region.strip():
        raise SurfaceLodError("lod.region must be a non-empty string")
    base, vertex, face = (meta.get(key) for key in ("base_vertex_count", "vertex_count", "face_count"))
    if not all(type(n) is int and n > 0 for n in (base, vertex, face)) or vertex < base:
        raise SurfaceLodError("invalid LoD mesh counts")
    edge = meta.get("max_edge_m")
    if type(edge) not in (int, float) or not 0 < edge <= sys.float_info.max:
        raise SurfaceLodError("invalid LoD maximum edge")
    return region, float(edge), base, vertex, face


def _combine_vertex_supports(
    w_idx: np.ndarray,
    w_val: np.ndarray,
    parents: np.ndarray,
    n_canon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine two parent vertices' canonical supports (each <= 3 entries) at their midpoint."""
    all_i = np.concatenate([w_idx[parents[:, 0]], w_idx[parents[:, 1]]], axis=1)
    all_w = np.concatenate([0.5 * w_val[parents[:, 0]], 0.5 * w_val[parents[:, 1]]], axis=1)
    order = np.argsort(np.where(all_i < 0, n_canon, all_i), axis=1)
    si = np.take_along_axis(all_i, order, axis=1)
    sw = np.take_along_axis(all_w, order, axis=1)
    n_rows = len(parents)
    out_i = np.full((n_rows, 3), -1, dtype=np.int32)
    out_w = np.zeros((n_rows, 3), dtype=np.float64)
    pos = np.zeros(n_rows, dtype=np.int32)
    rows = np.arange(n_rows)
    for col in range(6):
        ci, cw = si[:, col], sw[:, col]
        valid = ci >= 0
        if not valid.any():
            continue
        prev = np.maximum(pos - 1, 0)
        same = valid & (pos > 0) & (out_i[rows, prev] == ci)
        new = valid & ~same
        if same.any():
            out_w[rows[same], prev[same]] += cw[same]
        if new.any():
            if (pos[new] >= 3).any():
                raise SurfaceLodError("split vertex spans more than one canonical triangle")
            out_i[rows[new], pos[new]] = ci[new]
            out_w[rows[new], pos[new]] = cw[new]
            pos[new] += 1
    return out_i, out_w


def _derive_parent_bary(
    canonical: CanonicalSurface,
    base_idx: np.ndarray,
    split_edges: np.ndarray,
    faces: np.ndarray,
    parent_face: np.ndarray,
) -> np.ndarray:
    """Derive exact float64 parent barycentrics from split_edges and prove corner consistency."""
    n_base = len(base_idx)
    n_verts = n_base + len(split_edges)
    n_canon = len(canonical.indexed_vertices)
    w_idx = np.full((n_verts, 3), -1, dtype=np.int32)
    w_val = np.zeros((n_verts, 3), dtype=np.float64)
    w_idx[:n_base, 0] = base_idx
    w_val[:n_base, 0] = 1.0
    for level_ids, parents in _split_levels(n_base, split_edges):
        w_idx[level_ids], w_val[level_ids] = _combine_vertex_supports(w_idx, w_val, parents, n_canon)
    pf_verts = canonical.faces[parent_face]
    c_idx = w_idx[faces]
    c_val = w_val[faces]
    bary = np.zeros((len(faces), 3, 3), dtype=np.float64)
    matched = np.zeros(c_idx.shape, dtype=bool)
    for k in range(3):
        pk = pf_verts[:, None, k]
        m0 = c_idx[:, :, 0] == pk
        m1 = c_idx[:, :, 1] == pk
        m2 = c_idx[:, :, 2] == pk
        matched[:, :, 0] |= m0
        matched[:, :, 1] |= m1
        matched[:, :, 2] |= m2
        bary[:, :, k] = (
            np.where(m0, c_val[:, :, 0], 0.0)
            + np.where(m1, c_val[:, :, 1], 0.0)
            + np.where(m2, c_val[:, :, 2], 0.0)
        )
    if ((c_idx >= 0) & ~matched).any():
        raise SurfaceLodError("fine corner lies outside its declared canonical parent face")
    return bary


def _mesh_edge_keys(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = faces.ravel()
    b = np.roll(faces, -1, axis=1).ravel()
    return (np.minimum(a, b).astype(np.int64) << 32) | np.maximum(a, b), a < b


def _patch_boundary(base_faces: np.ndarray, splits: np.ndarray, n_base: int) -> set[int]:
    """Follow the original patch perimeter through the same ordered midpoint splits."""
    keys, _ = _mesh_edge_keys(base_faces)
    edges, counts = np.unique(keys, return_counts=True)
    boundary = set(edges[counts == 1].tolist())
    for child, (u, v) in enumerate(splits.tolist(), n_base):
        key = (u << 32) | v
        if key in boundary:
            boundary.remove(key)
            boundary.update(((u << 32) | child, (v << 32) | child))
    return boundary


def _check_edges_and_closure(lod: RefinedSurfaceLod, canonical: CanonicalSurface, covered: np.ndarray) -> None:
    keys, forward = _mesh_edge_keys(lod.faces)
    directed = np.sort((keys << 1) | forward)
    if np.any(directed[1:] == directed[:-1]):
        raise SurfaceLodError("fine faces repeat a directed edge")
    edges, counts = np.unique(directed >> 1, return_counts=True)
    boundary = edges[counts == 1]
    if lod.region == "body":
        if len(covered) != len(canonical.faces) or boundary.size:
            raise SurfaceLodError("whole-body mesh requires every parent and two incident faces per edge")
    else:
        local = np.searchsorted(lod.base_vertex_indices, canonical.faces[covered])
        if _patch_boundary(local, lod.split_edges, lod.base_vertex_count) != set(boundary.tolist()):
            raise SurfaceLodError("fine boundary differs from its canonical patch")
    diff = lod.vertices[edges >> 32] - lod.vertices[edges & 0xFFFFFFFF]
    if np.any(np.linalg.norm(diff, axis=1) > lod.max_edge_m + 1e-12):
        raise SurfaceLodError("fine edge exceeds maximum length")


def _build_and_validate_mesh(data, meta: object, canonical: CanonicalSurface) -> RefinedSurfaceLod:
    region, max_edge_m, base, vertex, face = _parse_lod_meta(meta)
    base_idx = _array(data, "base_vertex_indices", (base,), "<i4")
    split_edges = _array(data, "split_edges", (vertex - base, 2), "<i4")
    faces = _array(data, "faces", (face, 3), "<i4")
    parent_face = _array(data, "parent_face", (face,), "<i4")
    if parent_face.min() < 0 or parent_face.max() >= len(canonical.faces) or faces.min() < 0 or faces.max() >= vertex:
        raise SurfaceLodError("face or parent index outside its mesh")
    if not np.array_equal(base_idx, np.unique(canonical.faces[parent_face])):
        raise SurfaceLodError("base vertices disagree with canonical parents")
    if _coordinate_digest(canonical.indexed_vertices[base_idx]) != meta.get("base_vertices_sha256"):
        raise SurfaceLodError("canonical base vertex coordinates differ from the LoD bake")
    _validate_split_edges(base, split_edges)
    if np.any(split_edges[:, 0] >= split_edges[:, 1]):
        raise SurfaceLodError("split_edges require distinct ordered endpoints")
    if len(split_edges):
        s_keys = (split_edges[:, 0].astype(np.int64) << 32) | split_edges[:, 1].astype(np.int64)
        s_keys.sort()
        if np.any(s_keys[1:] == s_keys[:-1]):
            raise SurfaceLodError("split_edges contains duplicate midpoint keys")
    if not np.array_equal(np.unique(faces), np.arange(vertex)):
        raise SurfaceLodError("unused or missing fine vertex")
    parent_bary = _derive_parent_bary(canonical, base_idx, split_edges, faces, parent_face)
    a, b = (parent_bary[:, i, :2] - parent_bary[:, 0, :2] for i in (1, 2))
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    covered = np.unique(parent_face)
    if np.any(area <= 0) or np.any(np.bincount(parent_face, weights=area)[covered] != 1):
        raise SurfaceLodError("children must cover their parents in the original winding")
    placeholder = RefinedSurfaceLod(
        region=region, max_edge_m=max_edge_m, base_vertex_indices=base_idx, split_edges=split_edges,
        vertices=np.empty((0, 3), dtype=np.float64), faces=faces, parent_face=parent_face, parent_bary=parent_bary,
    )
    lod = replace(placeholder, vertices=placeholder.pose_vertices(canonical.indexed_vertices))
    _check_edges_and_closure(lod, canonical, covered)
    return lod


def _read_lod_manifest(
    raw: bytes,
    path: Path,
    *,
    is_default: bool,
    expected_body: Mapping[str, str],
    canonical: CanonicalSurface,
) -> dict[str, Any]:
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SurfaceLodError(f"{path}: invalid JSON") from exc
    if not isinstance(manifest, dict):
        raise SurfaceLodError("LoD manifest must be a JSON object")
    meta = manifest.get("lod")
    if not isinstance(meta, dict) or meta.get("schema") != LOD_SCHEMA or manifest.get("body") != dict(expected_body):
        raise SurfaceLodError("unexpected LoD schema or canonical body")
    if is_default and (meta.get("region"), meta.get("max_edge_m"), meta.get("normals_mode")) != ("body", .008, "smooth"):
        raise SurfaceLodError("the default LoD asset must cover the whole body at 8 mm with smooth rays")
    if (canonical.topology_sha256 != expected_body["topology_sha256"]
            or canonical.sha256 != expected_body["rest_surface_sha256"]):
        raise SurfaceLodError("LoD canonical topology or rest surface mismatch")
    return meta


def _read_verified_mesh_bytes(path: Path, meta: Mapping[str, Any]) -> bytes:
    mesh = _resolve_child_path(path, meta.get("mesh_path"), "lod.mesh_path").read_bytes()
    if hashlib.sha256(mesh).hexdigest() != meta.get("mesh_sha256"):
        raise SurfaceLodError("LoD mesh sha256 mismatch")
    if len(mesh) != meta.get("mesh_byte_length"):
        raise SurfaceLodError("LoD mesh byte length mismatch")
    return mesh


def _check_canonical_manifest(field: BodyAnatomyField, *, required: bool) -> None:
    references = [src["element_sha256s_in"] for src in field.sources if "element_sha256s_in" in src]
    if "corridors_geometry_in" in field.cutaneous_nerves:
        references.append(field.cutaneous_nerves["corridors_geometry_in"])
    if not isinstance(field.builder, Mapping):
        raise SurfaceLodError("LoD builder metadata must be an object")
    digest = field.builder.get("canonical_manifest_sha256")
    if not required and not references and digest is None:
        return
    if any(ref != DEFAULT_MANIFEST_REL.as_posix() for ref in references):
        raise SurfaceLodError("unexpected canonical anatomy manifest reference")
    path = default_anatomy_manifest()
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise SurfaceLodError("LoD canonical anatomy manifest missing or sha256 mismatch")


def load_lod_bundle(
    manifest_path: str | Path | None = None, *, canonical: CanonicalSurface | None = None,
    expected_body: Mapping[str, str] = EXPECTED_BODY,
) -> tuple[RefinedSurfaceLod, BodyAnatomyField]:
    """Read geometry and packed records against the same manifest and canonical rest body."""
    path = default_lod_manifest() if manifest_path is None else Path(manifest_path)
    if canonical is None:
        canonical = load_canonical_surface(default_anatomy_manifest().parents[1] / "mhr-soma-v1.glb")
    raw = path.read_bytes()
    meta = _read_lod_manifest(
        raw, path, is_default=manifest_path is None, expected_body=expected_body, canonical=canonical,
    )
    mesh = _read_verified_mesh_bytes(path, meta)
    try:
        with np.lib.npyio.NpzFile(io.BytesIO(mesh), allow_pickle=False) as data:
            if sorted(data.files) != ["base_vertex_indices", "faces", "parent_face", "split_edges"]:
                raise SurfaceLodError("LoD archive must contain exactly the four mesh arrays")
            lod = _build_and_validate_mesh(data, meta, canonical)
    except SurfaceLodError:
        raise
    except (KeyError, ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
        raise SurfaceLodError(f"invalid LoD mesh archive: {exc}") from exc
    try:
        field = load_anatomy_field(path, expected_body=expected_body, expected_face_count=lod.face_count)
    except AnatomyError as exc:
        raise SurfaceLodError(str(exc)) from exc
    if field.manifest_sha256 != hashlib.sha256(raw).hexdigest():
        raise SurfaceLodError("manifest changed while loading LoD anatomy")
    _check_canonical_manifest(field, required=manifest_path is None)
    return lod, field
