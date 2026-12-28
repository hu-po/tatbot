"""Pure NumPy/SciPy triangle-mesh helpers for the offline body-anatomy builder.

Provides deterministic Wavefront OBJ parsing, exact X-plane cross-section loop
extraction, area-weighted surface sampling, and a median-split AABB BVH with
vectorized Möller-Trumbore ray-triangle intersection. No trimesh or rtree
dependency is required.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class TriMesh:
    """Indexed triangle mesh in 3D Cartesian coordinates (mm in builder space)."""

    vertices: np.ndarray
    """``(V, 3)`` float64 vertex coordinates."""

    faces: np.ndarray
    """``(F, 3)`` int32 triangle vertex indices."""

    def copy_with_vertices(self, vertices: np.ndarray) -> TriMesh:
        return TriMesh(np.asarray(vertices, dtype=np.float64).copy(), self.faces.copy())

    @property
    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]

    @property
    def centroids(self) -> np.ndarray:
        return self.triangles.mean(axis=1)


def _parse_obj_face_index(token: str, vertex_count: int) -> int:
    raw = int(token.split("/", 1)[0])
    return raw - 1 if raw > 0 else vertex_count + raw


def parse_obj_text(text: str) -> TriMesh:
    """Parse vertices and triangulated faces from Wavefront OBJ text."""
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for line in text.splitlines():
        if line.startswith("v "):
            parts = line.split()
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.startswith("f "):
            parts = line.split()[1:]
            idx = [_parse_obj_face_index(tok, len(verts)) for tok in parts]
            for i in range(1, len(idx) - 1):
                faces.append((idx[0], idx[i], idx[i + 1]))
    v_arr = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    f_arr = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    return TriMesh(v_arr, f_arr)


def concat_meshes(meshes: Sequence[TriMesh]) -> TriMesh:
    """Concatenate one or more triangle meshes without modifying vertex order."""
    non_empty = [m for m in meshes if len(m.faces) > 0]
    if not non_empty:
        return TriMesh(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32))
    verts: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    offset = 0
    for mesh in non_empty:
        verts.append(mesh.vertices)
        faces.append(mesh.faces + offset)
        offset += len(mesh.vertices)
    return TriMesh(np.vstack(verts), np.vstack(faces).astype(np.int32))


def submesh_by_faces(mesh: TriMesh, face_indices: np.ndarray) -> TriMesh:
    """Extract a triangle subset while compacting vertices."""
    sel = np.asarray(face_indices, dtype=np.intp)
    if sel.size == 0:
        return TriMesh(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32))
    sub_f = mesh.faces[sel]
    uniq, inv = np.unique(sub_f, return_inverse=True)
    return TriMesh(mesh.vertices[uniq].copy(), inv.reshape(-1, 3).astype(np.int32))


def face_geometry(mesh: TriMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(centroids, unit_normals, areas)`` for every face."""
    tri = mesh.triangles
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    unit = cross / np.maximum(norm, 1e-30)[:, None]
    return tri.mean(axis=1), unit, 0.5 * norm


def vertex_normals(mesh: TriMesh) -> np.ndarray:
    """Area-weighted unit vertex normals."""
    tri = mesh.triangles
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    accum = np.zeros_like(mesh.vertices, dtype=np.float64)
    for corner in range(3):
        np.add.at(accum, mesh.faces[:, corner], cross)
    lengths = np.linalg.norm(accum, axis=1, keepdims=True)
    return accum / np.maximum(lengths, 1e-30)


def sample_surface_points(mesh: TriMesh, count: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic area-weighted uniform sampling over mesh triangles."""
    if count <= 0 or len(mesh.faces) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int32)
    _, _, areas = face_geometry(mesh)
    total = float(areas.sum())
    if total <= 0.0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int32)
    cdf = np.cumsum(areas) / total
    cdf[-1] = 1.0
    rng = np.random.default_rng(seed)
    fids = np.searchsorted(cdf, rng.random(count), side="right")
    fids = np.minimum(fids, len(mesh.faces) - 1)
    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    tri = mesh.vertices[mesh.faces[fids]]
    pts = w0[:, None] * tri[:, 0] + w1[:, None] * tri[:, 1] + w2[:, None] * tri[:, 2]
    return pts, fids.astype(np.int32)


def _triangle_plane_edges(
    verts: np.ndarray,
    faces: np.ndarray,
    x0: float,
) -> tuple[dict[tuple[int, int], np.ndarray], list[tuple[tuple[int, int], tuple[int, int]]]]:
    vx = verts[:, 0]
    fx = vx[faces]
    straddle = (fx.min(axis=1) <= x0) & (fx.max(axis=1) > x0)
    cand = faces[straddle]
    edge_pts: dict[tuple[int, int], np.ndarray] = {}
    segments: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for tri in cand:
        keys: list[tuple[int, int]] = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = int(tri[i]), int(tri[j])
            xa, xb = float(vx[a]), float(vx[b])
            if (xa <= x0 < xb) or (xb <= x0 < xa):
                key = (a, b) if a < b else (b, a)
                if key not in edge_pts:
                    t = (x0 - xa) / (xb - xa)
                    edge_pts[key] = verts[a] + t * (verts[b] - verts[a])
                keys.append(key)
        if len(keys) == 2:
            segments.append((keys[0], keys[1]))
    return edge_pts, segments


def _chain_edge_loops(
    edge_pts: dict[tuple[int, int], np.ndarray],
    segments: list[tuple[tuple[int, int], tuple[int, int]]],
) -> list[np.ndarray]:
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for u, v in segments:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    visited: set[tuple[int, int]] = set()
    polylines: list[np.ndarray] = []
    for start in adj:
        if start in visited:
            continue
        chain = _walk_edge_chain(start, adj, visited)
        if len(chain) >= 3:
            pts = np.asarray([edge_pts[k] for k in chain], dtype=np.float64)
            polylines.append(pts)
    return polylines


def _walk_edge_chain(
    start: tuple[int, int],
    adj: dict[tuple[int, int], list[tuple[int, int]]],
    visited: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    chain = [start]
    visited.add(start)
    cur = start
    while True:
        nxt = next((nb for nb in adj.get(cur, ()) if nb not in visited), None)
        if nxt is None:
            break
        visited.add(nxt)
        chain.append(nxt)
        cur = nxt
    if start in adj.get(cur, ()) and len(chain) >= 3:
        chain.append(start)
    return chain


def slice_x_loops(
    mesh: TriMesh,
    ax: float,
    sign: float,
    z_min_thresh: float = 200.0,
) -> list[dict]:
    """Exact cross-section loops of ``mesh`` at ``x = sign * ax``, filtered to arm height."""
    x0 = float(sign * ax)
    edge_pts, segments = _triangle_plane_edges(mesh.vertices, mesh.faces, x0)
    loops: list[dict] = []
    for pts in _chain_edge_loops(edge_pts, segments):
        if pts[:, 2].mean() > 260.0 and pts[:, 2].min() > z_min_thresh:
            loops.append(
                {
                    "pts": pts,
                    "cy": float(pts[:, 1].mean()),
                    "cz": float(pts[:, 2].mean()),
                    "zmin": float(pts[:, 2].min()),
                    "zmax": float(pts[:, 2].max()),
                    "dy": float(np.ptp(pts[:, 1])),
                    "dz": float(np.ptp(pts[:, 2])),
                }
            )
    loops.sort(key=lambda d: d["cy"])
    return loops


def slice_z_loops(mesh: TriMesh, z0: float) -> list[dict]:
    """Exact closed cross-section loops of ``mesh`` at horizontal plane ``z = z0``."""
    v = mesh.vertices[:, [2, 0, 1]]
    edge_pts, segments = _triangle_plane_edges(v, mesh.faces, float(z0))
    loops: list[dict] = []
    for pts_zxy in _chain_edge_loops(edge_pts, segments):
        pts = pts_zxy[:, [1, 2, 0]]
        perim = float(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).sum())
        loops.append(
            {
                "pts": pts,
                "cx": float(pts[:, 0].mean()),
                "cy": float(pts[:, 1].mean()),
                "dx": float(np.ptp(pts[:, 0])),
                "dy": float(np.ptp(pts[:, 1])),
                "perim": perim,
            }
        )
    return loops


def slice_z_all_pts(mesh: TriMesh, z0: float) -> np.ndarray:
    """All exact triangle-plane edge intersections at ``z = z0`` without loop chaining."""
    v = mesh.vertices[:, [2, 0, 1]]
    edge_pts, _ = _triangle_plane_edges(v, mesh.faces, float(z0))
    if not edge_pts:
        return np.zeros((0, 3), dtype=np.float64)
    pts_zxy = np.asarray(list(edge_pts.values()), dtype=np.float64)
    return pts_zxy[:, [1, 2, 0]]


def slice_y_loops(mesh: TriMesh, y0: float, sign: float, z_max: float) -> list[dict]:
    """Exact cross-section loops at ``y = y0`` on one foot side, sorted medially to laterally."""
    v = mesh.vertices[:, [1, 0, 2]]
    edge_pts, segments = _triangle_plane_edges(v, mesh.faces, float(y0))
    loops: list[dict] = []
    for pts_yxz in _chain_edge_loops(edge_pts, segments):
        pts = pts_yxz[:, [1, 0, 2]]
        if pts[:, 0].mean() * sign < 20.0 or pts[:, 2].mean() > z_max:
            continue
        loops.append(
            {
                "pts": pts,
                "cx": float(pts[:, 0].mean()),
                "cz": float(pts[:, 2].mean()),
                "dx": float(np.ptp(pts[:, 0])),
                "dz": float(np.ptp(pts[:, 2])),
                "zmin": float(pts[:, 2].min()),
                "zmax": float(pts[:, 2].max()),
            }
        )
    loops.sort(key=lambda d: d["cx"] * sign)
    return loops


def slice_plane_pts(mesh: TriMesh, normal: np.ndarray, offset: float) -> np.ndarray:
    """All exact triangle-plane intersection points for ``normal · x = offset``."""
    n_raw = np.asarray(normal, dtype=np.float64)
    if n_raw.shape != (3,) or not np.all(np.isfinite(n_raw)) or not np.isfinite(offset):
        raise ValueError("plane normal must be a finite 3-vector and offset must be finite")
    scale = float(np.max(np.abs(n_raw)))
    if scale == 0.0:
        raise ValueError("plane normal must be non-zero")
    # Rescale both coefficients before the norm squares any components.
    n = n_raw / scale
    norm = float(np.linalg.norm(n))
    n /= norm
    scaled_offset = (float(offset) / scale) / norm
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, n)
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    basis = np.column_stack([n, u, w])
    edge_pts, _ = _triangle_plane_edges(mesh.vertices @ basis, mesh.faces, scaled_offset)
    if not edge_pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(list(edge_pts.values()), dtype=np.float64) @ basis.T


# --- Vectorized median-split AABB BVH for exact first-hit ray casting -------------------------


def _build_leaf_buckets(
    tri_min: np.ndarray,
    tri_max: np.ndarray,
    tri_mid: np.ndarray,
    max_leaf: int,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    indices = [np.arange(len(tri_mid), dtype=np.int32)]
    leaves: list[np.ndarray] = []
    while indices:
        idx = indices.pop()
        if len(idx) <= max_leaf:
            leaves.append(idx)
            continue
        mids = tri_mid[idx]
        axis = int(np.argmax(np.ptp(mids, axis=0)))
        order = np.argsort(mids[:, axis], kind="mergesort")
        half = len(order) // 2
        indices.append(idx[order[half:]])
        indices.append(idx[order[:half]])
    leaf_min = np.asarray([tri_min[idx].min(axis=0) for idx in leaves], dtype=np.float64)
    leaf_max = np.asarray([tri_max[idx].max(axis=0) for idx in leaves], dtype=np.float64)
    return leaf_min, leaf_max, leaves


def _ray_aabb_hits(
    origins: np.ndarray,
    inv_dirs: np.ndarray,
    max_dist: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> np.ndarray:
    """Return ``(N_rays, N_boxes)`` boolean intersection mask within ``[0, max_dist]``."""
    t1 = (box_min[None, :, :] - origins[:, None, :]) * inv_dirs[:, None, :]
    t2 = (box_max[None, :, :] - origins[:, None, :]) * inv_dirs[:, None, :]
    tmin = np.minimum(t1, t2).max(axis=2)
    tmax = np.maximum(t1, t2).min(axis=2)
    return (tmax >= np.maximum(tmin, 0.0)) & (tmin <= max_dist[:, None])


def _moller_trumbore_batch(
    origins: np.ndarray,
    dirs: np.ndarray,
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    max_dist: np.ndarray,
) -> np.ndarray:
    """Nearest intersection distance for ``R`` rays against ``T`` triangles (``inf`` on miss)."""
    eps = 1e-9
    pvec = np.cross(dirs[:, None, :], e2[None, :, :])
    det = np.einsum("ij,rij->ri", e1, pvec)
    parallel = np.abs(det) < eps
    inv_det = np.where(parallel, 0.0, 1.0 / np.where(parallel, 1.0, det))
    tvec = origins[:, None, :] - v0[None, :, :]
    u = np.einsum("rij,rij->ri", tvec, pvec) * inv_det
    qvec = np.cross(tvec, e1[None, :, :])
    v = np.einsum("rj,rij->ri", dirs, qvec) * inv_det
    t = np.einsum("ij,rij->ri", e2, qvec) * inv_det
    hit = (~parallel) & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0 + 1e-7) & (t >= 0.0) & (t <= max_dist[:, None])
    t_masked = np.where(hit, t, np.inf)
    return t_masked.min(axis=1)


class RayBVH:
    """Flat-leaf median-split AABB BVH for deterministic vectorized ray-mesh queries."""

    def __init__(self, mesh: TriMesh, max_leaf: int = 96) -> None:
        self._empty = len(mesh.faces) == 0
        if self._empty:
            self._v0 = np.zeros((0, 3), dtype=np.float64)
            self._e1 = np.zeros((0, 3), dtype=np.float64)
            self._e2 = np.zeros((0, 3), dtype=np.float64)
            self._leaf_min = np.zeros((0, 3), dtype=np.float64)
            self._leaf_max = np.zeros((0, 3), dtype=np.float64)
            self._leaves: list[np.ndarray] = []
            return
        tri = mesh.triangles
        self._v0 = tri[:, 0].copy()
        self._e1 = (tri[:, 1] - tri[:, 0]).copy()
        self._e2 = (tri[:, 2] - tri[:, 0]).copy()
        tri_min = tri.min(axis=1)
        tri_max = tri.max(axis=1)
        tri_mid = tri.mean(axis=1)
        self._leaf_min, self._leaf_max, self._leaves = _build_leaf_buckets(tri_min, tri_max, tri_mid, max_leaf)

    def first_hit(
        self,
        origins: np.ndarray,
        dirs: np.ndarray,
        max_dist: np.ndarray,
        ray_chunk: int = 1024,
    ) -> np.ndarray:
        """Return nearest hit distance along ``dirs`` within ``max_dist`` (``inf`` on miss)."""
        n = len(origins)
        best = np.full(n, np.inf, dtype=np.float64)
        if self._empty or n == 0:
            return best
        origins = np.asarray(origins, dtype=np.float64)
        dirs = np.asarray(dirs, dtype=np.float64)
        max_dist = np.asarray(max_dist, dtype=np.float64)
        safe_dirs = np.where(np.abs(dirs) < 1e-30, np.where(dirs < 0, -1e-30, 1e-30), dirs)
        inv_dirs = 1.0 / safe_dirs
        for start in range(0, n, ray_chunk):
            end = min(start + ray_chunk, n)
            self._trace_chunk(origins[start:end], dirs[start:end], inv_dirs[start:end], max_dist[start:end], best[start:end])
        return best

    def _trace_chunk(
        self,
        origins: np.ndarray,
        dirs: np.ndarray,
        inv_dirs: np.ndarray,
        max_dist: np.ndarray,
        best_slice: np.ndarray,
    ) -> None:
        mask = _ray_aabb_hits(origins, inv_dirs, max_dist, self._leaf_min, self._leaf_max)
        for leaf_i, tri_idx in enumerate(self._leaves):
            ray_ids = np.flatnonzero(mask[:, leaf_i])
            if ray_ids.size == 0:
                continue
            lim = np.minimum(max_dist[ray_ids], best_slice[ray_ids])
            hits = _moller_trumbore_batch(
                origins[ray_ids],
                dirs[ray_ids],
                self._v0[tri_idx],
                self._e1[tri_idx],
                self._e2[tri_idx],
                lim,
            )
            best_slice[ray_ids] = np.minimum(best_slice[ray_ids], hits)


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(1e-15, np.linalg.norm(vectors, axis=-1, keepdims=True))


def _row_dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a, b)


class SkinDistance:
    """Nearest triangle distance and outward direction on an oriented skin.

    Use the angle-weighted pseudonormal sign rule of Bærentzen and Aanæs
    (2005). Interior is positive here. Requires nondegenerate, consistently
    oriented triangles with a closed, nonintersecting surface in the query
    region. A point query alone cannot certify containment of whole facets.
    """

    def __init__(self, mesh: TriMesh):
        self.faces = faces = mesh.faces
        self.tri = tri = mesh.triangles
        centers, self.normals, areas = face_geometry(mesh)
        if not len(faces) or np.any(areas <= 0):
            raise ValueError("skin requires nondegenerate faces")
        self.tree = cKDTree(mesh.vertices[np.unique(faces)])
        self.edge = np.roll(tri, -1, axis=1) - tri
        directions = _unit_rows(self.edge)
        cosine = -(directions * np.roll(directions, 1, axis=1)).sum(axis=2)
        angles = np.arccos(np.clip(cosine, -1, 1))
        vertex_n = np.zeros_like(mesh.vertices, dtype=np.float64)
        np.add.at(vertex_n, faces, angles[:, :, None] * self.normals[:, None])
        self.vertex_n = _unit_rows(vertex_n)
        edges = np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape(-1, 2)
        _, labels = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
        labels = labels.reshape(faces.shape)
        edge_n = np.zeros((labels.max() + 1, 3))
        np.add.at(edge_n, labels, np.broadcast_to(self.normals[:, None], tri.shape))
        self.edge_n = _unit_rows(edge_n)[labels]

        self.low, self.high = tri.min(axis=1), tri.max(axis=1)
        radii = np.linalg.norm(tri - centers[:, None], axis=2).max(axis=1)
        sizes = np.ceil(np.log2(radii.clip(.5)))
        self.groups = []
        for size in np.unique(sizes):
            ids = np.flatnonzero(sizes == size)
            self.groups.append((cKDTree(centers[ids]), ids, radii[ids].max()))

    def _project(self, points: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Closest point and sign normal for each (point, candidate face) pair."""
        normals = self.normals[ids]
        tri = self.tri[ids]
        projected = points - _row_dot(points - tri[:, 0], normals)[:, None] * normals
        edges = self.edge[ids]
        side = np.einsum("ijk,ik->ij", np.cross(edges, projected[:, None] - tri), normals)
        # Outside or on an edge, project onto all three closed segments.
        rows = np.flatnonzero(side.min(axis=1) <= 1e-10)
        segments = edges[rows]
        off = points[rows, None] - tri[rows]
        t = np.clip((off * segments).sum(axis=2) / (segments**2).sum(axis=2), 0., 1.)
        vectors = off - t[:, :, None] * segments
        edge_id = np.argmin((vectors**2).sum(axis=2), axis=1)
        local = np.arange(len(rows))
        projected[rows] = points[rows] - vectors[local, edge_id]
        normals[rows] = self.edge_n[ids[rows], edge_id]
        param = t[local, edge_id]
        endpoint = (param <= 1e-10) | (param >= 1. - 1e-10)
        corners = (edge_id + (param > .5)) % 3
        vertices = self.faces[ids[rows[endpoint]], corners[endpoint]]
        normals[rows[endpoint]] = self.vertex_n[vertices]
        return projected, normals

    def _candidates(self, points: np.ndarray) -> np.ndarray:
        # Any indexed skin vertex bounds the nearest surface distance from above.
        # Add each size group's maximum radius to admit every possible closest face.
        bound = self.tree.query(points)[0] + 1e-9
        near = []
        for tree, ids, radius in self.groups:
            lists = tree.query_ball_point(points, bound + radius, return_sorted=False)
            sizes = np.fromiter(map(len, lists), dtype=np.intp)
            if not sizes.any():
                continue
            row = np.repeat(np.arange(len(points)), sizes)
            face = ids[np.fromiter((j for group in lists for j in group), dtype=np.intp)]
            gap = np.maximum(np.maximum(self.low[face] - points[row], points[row] - self.high[face]), 0.)
            keep = _row_dot(gap, gap) <= bound[row]**2
            near.append(np.stack((row[keep], face[keep])))
        return np.hstack(near)

    def _query(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        row, face = self._candidates(points)
        projected, normal = self._project(points[row], face)
        delta = points[row] - projected
        squared = _row_dot(delta, delta)
        order = np.lexsort((face, squared, row))
        best = order[np.r_[True, np.diff(row[order]) != 0]]
        if len(best) != len(points):
            raise ValueError("missing skin projection")
        distance = np.sqrt(squared[best])
        signed = np.where(_row_dot(delta[best], normal[best]) > 0, -distance, distance)
        outward = normal[best]
        clear = distance > 1e-10
        outward[clear] = -delta[best[clear]] / signed[clear, None]
        return signed, outward

    def query(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Signed distances in mm and outward unit vectors, in input order."""
        depth, outward = np.empty(len(points)), np.empty_like(points, dtype=np.float64)
        for start in range(0, len(points), 512):
            chunk = slice(start, start + 512)
            depth[chunk], outward[chunk] = self._query(points[chunk])
        return depth, outward
