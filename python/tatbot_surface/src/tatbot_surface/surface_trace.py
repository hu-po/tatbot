"""Unfold a local body mesh patch and compile metric strokes to stable anchors."""

from __future__ import annotations

import math
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass
from numbers import Real

import numpy as np

from tatbot_surface.rig import BodyRig

TRACE_CHART_STEP_M = 4.5e-4
CHART_CLOSURE_LIMIT = 0.5
CHART_AREA_BUDGET = 0.2


class SurfaceTraceError(ValueError):
    pass


@dataclass(frozen=True)
class SurfaceAnchor:
    face: int
    barycentric: tuple[float, float, float]


@dataclass(frozen=True)
class SurfaceTrace:
    strokes: tuple[tuple[SurfaceAnchor, ...], ...]


@dataclass(frozen=True)
class ChartSeam:
    face: int
    neighbor: int
    mismatch_m: float


_QUANTIZE_SCALE = 1e6
# For finite float64 |x| < 1e9, ulp(x * 1e6) <= 0.25, so two coordinates with the same
# floor(x * 1e6 + 0.5) differ by < 1.5e-6 (< 2e-6), and out-of-range/non-finite casts
# produce int64 extremes outside [-1e15 - 1, 1e15 + 1].
_NEIGHBOR_BOX_LIMIT = 1e9
_NEIGHBOR_BOX_MARGIN = 2e-6


def _quantize_points(points: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(points, dtype=np.float64) * _QUANTIZE_SCALE + 0.5).astype(np.int64)


def _mesh_keys(vertices: np.ndarray) -> list[list[tuple[int, int, int]]]:
    quantized = _quantize_points(vertices).reshape(-1, 3)
    points = list(zip(quantized[:, 0].tolist(), quantized[:, 1].tolist(), quantized[:, 2].tolist(), strict=True))
    return [points[i : i + 3] for i in range(0, len(points), 3)]


def _barycentric_2d(point: np.ndarray, triangle: np.ndarray) -> np.ndarray:
    a, b, c = triangle
    v0, v1, v2 = b - a, c - a, point - a
    d00, d01, d11 = np.dot(v0, v0), np.dot(v0, v1), np.dot(v1, v1)
    d20, d21 = np.dot(v2, v0), np.dot(v2, v1)
    denominator = d00 * d11 - d01 * d01
    if abs(denominator) > 1e-16:
        w1 = (d11 * d20 - d01 * d21) / denominator
        w2 = (d00 * d21 - d01 * d20) / denominator
        return np.array([1.0 - w1 - w2, w1, w2], dtype=np.float64)
    return np.full(3, np.nan)


def _normalize_barycentric(weights: np.ndarray) -> np.ndarray:
    clipped = np.clip(weights, 0.0, 1.0)
    return clipped / clipped.sum()


def _resample(points: np.ndarray, max_step_m: float) -> np.ndarray:
    pieces = [points[0]]
    for start, end in zip(points[:-1], points[1:], strict=True):
        count = max(1, int(np.ceil(np.linalg.norm(end - start) / max_step_m)))
        pieces.extend(start + (end - start) * (i / count) for i in range(1, count + 1))
    return np.asarray(pieces)


def _positive_finite(value: object) -> bool:
    # Both bool and NumPy durations satisfy numbers.Real.
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, Real):
        return False
    try:
        numeric = float(value)
    except OverflowError:
        return False
    return math.isfinite(numeric) and numeric > 0


def _chart_array(array: np.ndarray) -> np.ndarray:
    if array.dtype.type is np.float16:
        return array.astype(np.float32)
    if array.dtype.kind != "f":
        return array.astype(np.float64)
    return array


def _validate_face(face: object, count: int) -> int:
    if isinstance(face, bool) or not isinstance(face, (int, np.integer)) or not 0 <= int(face) < count:
        raise SurfaceTraceError("surface_coordinate_invalid: face is outside the SOMA surface")
    return int(face)


def _validate_barycentric(barycentric: object) -> np.ndarray:
    # NumPy promotes a boolean in a mixed sequence to the other weights' dtype.
    if isinstance(barycentric, (tuple, list)) and any(isinstance(w, (bool, np.bool_)) for w in barycentric):
        raise SurfaceTraceError("surface_coordinate_invalid: barycentric weights must be three finite numbers")
    try:
        bary = np.asarray(barycentric)
    except (TypeError, ValueError) as exc:
        raise SurfaceTraceError("surface_coordinate_invalid: barycentric weights must be three finite numbers") from exc
    if bary.shape != (3,) or bary.dtype.kind not in "iuf" or not np.isfinite(bary).all():
        raise SurfaceTraceError("surface_coordinate_invalid: barycentric weights must be three finite numbers")
    weights = bary.astype(np.float64)
    if np.any(weights < -1e-6) or np.any(weights > 1.0 + 1e-6) or abs(float(weights.sum()) - 1.0) > 1e-6:
        raise SurfaceTraceError("surface_coordinate_invalid: barycentric weights must be normalized to the triangle")
    return weights


def _validate_rotation(rotation_rad: object) -> float:
    if isinstance(rotation_rad, bool) or not isinstance(rotation_rad, (int, float, np.integer, np.floating)):
        raise SurfaceTraceError("surface_coordinate_invalid: rotation_rad must be finite")
    try:
        value = float(rotation_rad)
    except OverflowError as exc:
        raise SurfaceTraceError("surface_coordinate_invalid: rotation_rad must be finite") from exc
    if not math.isfinite(value):
        raise SurfaceTraceError("surface_coordinate_invalid: rotation_rad must be finite")
    return value


def _third_vertex_offsets(
    base_length: float, a: np.ndarray, b: np.ndarray, c: np.ndarray,
) -> tuple[float, float]:
    """Return C's projection along the chart edge AB from A and its unsigned height."""
    ac = np.linalg.norm(c - a)
    bc = np.linalg.norm(c - b)
    along = (ac * ac - bc * bc + base_length * base_length) / (2 * base_length)
    height = np.sqrt(max(0.0, ac * ac - along * along))
    return along, height


def _unfold_across(keys: list[list[tuple[int, int, int]]], vertices: np.ndarray,
                   face: int, face_uv: np.ndarray, neighbor: int) -> np.ndarray:
    """The chart triangle of ``neighbor``, hinged flat across the edge it shares with ``face``."""
    known = {keys[face][i]: face_uv[i] for i in range(3)}
    shared = [key for key in keys[neighbor] if key in known]
    if len(shared) != 2:
        raise SurfaceTraceError("adjacent faces do not share exactly two vertices")
    ka, kb = shared
    qa, qb = known[ka], known[kb]
    kc = next(key for key in keys[neighbor] if key not in (ka, kb))
    source = {keys[neighbor][i]: vertices[neighbor][i] for i in range(3)}
    edge = qb - qa
    edge_length = np.linalg.norm(edge)
    if not math.isfinite(edge_length) or edge_length <= 1e-14:
        raise SurfaceTraceError("surface_coordinate_invalid: collapsed rest edge")
    unit = edge / edge_length
    along, height = _third_vertex_offsets(edge_length, source[ka], source[kb], source[kc])
    perp = np.array([-unit[1], unit[0]])
    known_third = next(key for key in keys[face] if key not in (ka, kb))
    offset = known[known_third] - qa
    side = np.sign(edge[0] * offset[1] - edge[1] * offset[0]) or 1.0
    lookup = {ka: qa, kb: qb, kc: qa + along * unit - side * height * perp}
    return np.stack([lookup[key] for key in keys[neighbor]])


@dataclass
class UnfoldedPatch:
    seed_face: int
    seed_triangle_uv: np.ndarray
    mesh_vertices: np.ndarray
    mesh_keys: list[list[tuple[int, int, int]]]
    face_indices: np.ndarray
    triangles_uv: np.ndarray
    adjacent: dict[int, set[int]]
    seams: tuple[ChartSeam, ...] = ()
    boundary_faces: tuple[int, ...] = ()

    def _neighbor_across(self, face: int, opposite: int) -> int:
        edge_keys = {self.mesh_keys[face][index] for index in range(3) if index != opposite}
        for neighbor in sorted(self.adjacent.get(face, ())):
            if edge_keys.issubset(self.mesh_keys[neighbor]):
                return neighbor
        raise SurfaceTraceError(f"surface trace reached open mesh edge on face {face}")

    def _walk(self, target: np.ndarray, face: int, triangle_uv: np.ndarray,
              point: np.ndarray, barycentric: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
        for _ in range(1 + 512):  # the start face, then each of up to 512 crossed faces
            target_bary = _barycentric_2d(target, triangle_uv)
            if np.all(target_bary >= -2e-7):
                return face, triangle_uv, _normalize_barycentric(target_bary)
            crossings = []
            for opposite in np.flatnonzero(target_bary < -2e-7):
                denominator = barycentric[opposite] - target_bary[opposite]
                if denominator > 1e-14:
                    crossings.append((float(barycentric[opposite] / denominator), int(opposite)))
            if not crossings:
                raise SurfaceTraceError("could not identify the next mesh edge in surface walk")
            t, opposite = min(crossings)
            neighbor = self._neighbor_across(face, opposite)
            intersection = point + t * (target - point)
            triangle_uv = _unfold_across(
                self.mesh_keys, self.mesh_vertices,
                face, triangle_uv, neighbor,
            )
            face = neighbor
            barycentric = _normalize_barycentric(_barycentric_2d(intersection, triangle_uv))
            point = intersection
        raise SurfaceTraceError("surface walk exceeded 512 crossed faces")

    def anchors(self, points_m: np.ndarray) -> tuple[SurfaceAnchor, ...]:
        mapped = []
        face = self.seed_face
        triangle_uv = self.seed_triangle_uv.copy()
        point = np.zeros(2)
        barycentric = _barycentric_2d(point, triangle_uv)
        if np.any(barycentric < 0):
            barycentric = _normalize_barycentric(barycentric)
            point = barycentric @ triangle_uv
        for target in points_m:
            target_uv = np.asarray(target)
            if target_uv.shape != (2,) or target_uv.dtype.kind not in "iuf" or not np.isfinite(target_uv).all():
                raise SurfaceTraceError("surface_coordinate_invalid: chart point is not finite")
            target_uv = _chart_array(target_uv)
            face, triangle_uv, barycentric = self._walk(
                target_uv, face, triangle_uv, point, barycentric,
            )
            point = target_uv
            b0, b1, b2 = barycentric
            mapped.append(SurfaceAnchor(face, (float(b0), float(b1), float(b2))))
        return tuple(mapped)


def _face_neighbor_candidates(
    vertices: np.ndarray,
    face: int,
    face_quantized: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted face indices and quantized keys that can share a corner with ``face``."""
    face_v = np.asarray(vertices[face], dtype=np.float64)
    if (
        vertices.ndim == 3
        and vertices.shape[1:] == (3, 3)
        and vertices.dtype in (np.float32, np.float64)
        and np.isfinite(face_v).all()
        and float(np.abs(face_v).max()) < _NEIGHBOR_BOX_LIMIT
    ):
        lo = face_v.min(axis=0) - _NEIGHBOR_BOX_MARGIN
        hi = face_v.max(axis=0) + _NEIGHBOR_BOX_MARGIN
        x = vertices[:, :, 0]
        in_x = (x >= lo[0]) & (x <= hi[0])
        cand_x = np.flatnonzero(in_x.any(axis=1))
        sub = np.asarray(vertices[cand_x], dtype=np.float64)
        in_box = (
            in_x[cand_x]
            & (sub[:, :, 1] >= lo[1]) & (sub[:, :, 1] <= hi[1])
            & (sub[:, :, 2] >= lo[2]) & (sub[:, :, 2] <= hi[2])
        ).any(axis=1)
        return cand_x[in_box], _quantize_points(sub[in_box])
    quantized = _quantize_points(vertices)
    qx = quantized[:, :, 0]
    fx = face_quantized[:, 0]
    cand = np.flatnonzero(((qx == fx[0]) | (qx == fx[1]) | (qx == fx[2])).any(axis=1))
    return cand, quantized[cand]


def _face_smooth_normals(
    vertices: np.ndarray,
    face: int,
) -> tuple[list[tuple[int, int, int]], dict[tuple[int, int, int], np.ndarray]]:
    verts = np.asarray(vertices)
    face_quantized = _quantize_points(verts[face])
    face_keys = [tuple(point) for point in face_quantized.tolist()]
    normals = {key: np.zeros(3) for key in face_keys}
    cand_faces, cand_quantized = _face_neighbor_candidates(verts, face, face_quantized)
    for face_index, tri_quantized in zip(cand_faces.tolist(), cand_quantized.tolist(), strict=True):
        matched = [key for key in (tuple(point) for point in tri_quantized) if key in normals]
        if not matched:
            continue
        triangle = verts[face_index]
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        for key in matched:
            normals[key] += normal
    # Three.js stores each normalized smooth vertex normal in a float32
    # BufferAttribute before barycentric interpolation. Mirror that declared
    # browser representation here so the two exact walkers share bit-level
    # frame inputs rather than merely visually equivalent normals.
    smooth = {
        key: (value / max(np.linalg.norm(value), 1e-20)).astype(np.float32).astype(np.float64)
        for key, value in normals.items()
    }
    return face_keys, smooth


def _unit_anchor_normal(verts: np.ndarray, face: int, bary: np.ndarray) -> np.ndarray:
    """Smooth normal at the barycentric point, or the face normal when that sum cancels."""
    face_keys, vertex_normals = _face_smooth_normals(verts, face)
    normal = sum(bary[i] * vertex_normals[face_keys[i]] for i in range(3))
    if np.dot(normal, normal) < 1e-12:
        triangle = verts[face]
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    normal_length = np.linalg.norm(normal)
    if not math.isfinite(normal_length) or normal_length <= 1e-20:
        raise SurfaceTraceError("surface_coordinate_invalid: degenerate face normal")
    normal /= normal_length
    return normal


def _chart_axes(normal: np.ndarray, rotation_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit chart axes. World +z, then +x, then +y, rotated about the normal."""
    up = np.array([0.0, 0.0, 1.0])
    v = up - np.dot(up, normal) * normal
    if np.dot(v, v) < 1e-8:
        v = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
        if np.dot(v, v) < 1e-8:
            v = np.array([0.0, 1.0, 0.0]) - normal[1] * normal
    v /= np.linalg.norm(v)
    v = (v * np.cos(rotation_rad) + np.cross(normal, v) * np.sin(rotation_rad)
         + normal * np.dot(normal, v) * (1 - np.cos(rotation_rad)))
    u = np.cross(v, normal)
    u /= np.linalg.norm(u)
    return u, v


def anchor_frame(vertices: np.ndarray, face: int, barycentric, rotation_rad: float = 0.0):
    face = _validate_face(face, len(vertices))
    bary = _validate_barycentric(barycentric)
    rotation_rad = _validate_rotation(rotation_rad)
    verts = np.asarray(vertices)
    point = bary @ verts[face]
    normal = _unit_anchor_normal(verts, face, bary)
    u, v = _chart_axes(normal, rotation_rad)
    return point, normal, u, v


def _mesh_topology(
    vertices: np.ndarray,
) -> tuple[list[list[tuple[int, int, int]]], dict[int, set[int]]]:
    """Quantized vertex keys and manifold face adjacency for a face-expanded mesh."""
    keys = _mesh_keys(vertices)
    edge_faces: dict[tuple[tuple[int, int, int], tuple[int, int, int]], list[int]] = defaultdict(list)
    for face, triangle_keys in enumerate(keys):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edge_faces[tuple(sorted((triangle_keys[i], triangle_keys[j])))].append(face)
    adjacent: dict[int, set[int]] = defaultdict(set)
    for edge, faces in edge_faces.items():
        if len(faces) > 2:
            raise SurfaceTraceError(f"non-manifold canonical body edge {edge}")
        if len(faces) == 2:
            adjacent[faces[0]].add(faces[1])
            adjacent[faces[1]].add(faces[0])
    return keys, adjacent


def _seed_triangle_uv(
    vertices: np.ndarray,
    seed_face: int,
    barycentric: tuple[float, float, float],
    rotation_rad: float,
) -> np.ndarray:
    """Develop the seed triangle in the 2D chart with the anchor at the origin."""
    _, normal, u, v = anchor_frame(vertices, seed_face, barycentric, rotation_rad)
    triangle = vertices[seed_face]
    e01 = triangle[1] - triangle[0]
    length = np.linalg.norm(e01)
    face_normal = np.cross(e01, triangle[2] - triangle[0])
    if length <= 1e-14 or not np.any(face_normal):
        raise SurfaceTraceError("surface_coordinate_invalid: degenerate seed triangle")
    direction = np.array([np.dot(e01, u), np.dot(e01, v)])
    proj_length = np.linalg.norm(direction)
    if not math.isfinite(proj_length) or proj_length <= 1e-14:
        raise SurfaceTraceError("surface_coordinate_invalid: seed edge has no tangent projection")
    direction /= proj_length
    q0 = np.zeros(2)
    q1 = length * direction
    along, height = _third_vertex_offsets(length, *triangle)
    perpendicular = np.array([-direction[1], direction[0]])
    orientation = np.sign(np.dot(face_normal, normal)) or 1.0
    q2 = along * direction + orientation * height * perpendicular
    seed_uv = np.stack([q0, q1, q2])
    seed_uv -= np.asarray(barycentric) @ seed_uv
    return seed_uv


def _unfold_disk(
    keys: list[list[tuple[int, int, int]]],
    vertices: np.ndarray,
    adjacent: dict[int, set[int]],
    seed_face: int,
    seed_uv: np.ndarray,
    radius_m: float,
) -> tuple[dict[int, np.ndarray], tuple[ChartSeam, ...]]:
    """Breadth-first unfold connected triangles reachable within ``radius_m``."""
    unfolded: dict[int, np.ndarray] = {seed_face: seed_uv}
    seams_by_pair: dict[tuple[int, int], ChartSeam] = {}
    queue = deque([seed_face])
    while queue:
        face = queue.popleft()
        face_uv = unfolded[face]
        for neighbor in sorted(adjacent[face]):
            candidate = _unfold_across(keys, vertices, face, face_uv, neighbor)
            if neighbor in unfolded:
                mismatch = float(np.linalg.norm(candidate - unfolded[neighbor], axis=1).max())
                pair = tuple(sorted((face, neighbor)))
                known_seam = seams_by_pair.get(pair)
                if known_seam is None or mismatch > known_seam.mismatch_m:
                    seams_by_pair[pair] = ChartSeam(
                        face=face,
                        neighbor=neighbor,
                        mismatch_m=mismatch,
                    )
                continue
            # A triangle can reach into the disk only from within its own longest
            # edge of it. The mesh-wide longest edge (62 mm on the SOMA torso)
            # would walk a 16 mm patch on a finger around the whole hand and pile
            # those faces onto the chart. Mirrors web/inkmap/src/core/unfold.ts.
            longest_edge = float(max(
                np.linalg.norm(candidate[1] - candidate[0]),
                np.linalg.norm(candidate[2] - candidate[1]),
                np.linalg.norm(candidate[0] - candidate[2]),
            ))
            if np.linalg.norm(candidate, axis=1).min() <= radius_m + longest_edge:
                unfolded[neighbor] = candidate
                queue.append(neighbor)
    seams = tuple(sorted(seams_by_pair.values(), key=lambda item: item.mismatch_m, reverse=True))
    return unfolded, seams


_TOPOLOGY_CACHE: OrderedDict[str, tuple[list[list[tuple[int, int, int]]], dict[int, set[int]]]] = OrderedDict()
_PATCH_CACHE: OrderedDict[tuple, UnfoldedPatch] = OrderedDict()
_FOOTPRINT_VALID: OrderedDict[tuple, bool] = OrderedDict()


def _rig_cache_key(rig: BodyRig) -> str | None:
    sha = getattr(rig, "surface_sha256", None)
    return sha if isinstance(sha, str) and len(sha) == 64 else None


def _cached_topology(vertices: np.ndarray, rig_key: str | None) -> tuple[list[list[tuple[int, int, int]]], dict[int, set[int]]]:
    if rig_key is None:
        return _mesh_topology(vertices)
    hit = _TOPOLOGY_CACHE.get(rig_key)
    if hit is not None:
        _TOPOLOGY_CACHE.move_to_end(rig_key)
        return hit
    result = _mesh_topology(vertices)
    _TOPOLOGY_CACHE[rig_key] = result
    if len(_TOPOLOGY_CACHE) > 4:
        _TOPOLOGY_CACHE.popitem(last=False)
    return result


def unfold_body_patch(
    rig: BodyRig,
    anchor: SurfaceAnchor,
    rotation_rad: float,
    radius_m: float,
) -> UnfoldedPatch:
    """Unfold connected SOMA faces around an anchor into an isometric chart."""
    if not _positive_finite(radius_m):
        raise SurfaceTraceError("patch radius must be positive")
    face = _validate_face(anchor.face, len(rig.rest_vertices))
    bary = _validate_barycentric(anchor.barycentric)
    rotation = _validate_rotation(rotation_rad)
    radius = float(radius_m)
    rig_key = _rig_cache_key(rig)
    bary_key = (float(bary[0]), float(bary[1]), float(bary[2]))
    patch_key = (rig_key, face, bary_key, rotation, radius) if rig_key is not None else None
    if patch_key is not None and patch_key in _PATCH_CACHE:
        _PATCH_CACHE.move_to_end(patch_key)
        return _PATCH_CACHE[patch_key]
    vertices = np.asarray(rig.rest_vertices, dtype=np.float64)
    keys, adjacent = _cached_topology(vertices, rig_key)
    seed_uv = _seed_triangle_uv(vertices, face, bary_key, rotation)
    unfolded, seams = _unfold_disk(
        keys, vertices, adjacent, face, seed_uv, radius,
    )

    ordered_faces = sorted(unfolded)
    patch = UnfoldedPatch(
        seed_face=face,
        seed_triangle_uv=seed_uv,
        mesh_vertices=vertices,
        mesh_keys=keys,
        face_indices=np.asarray(ordered_faces, dtype=np.int32),
        triangles_uv=np.stack([unfolded[f] for f in ordered_faces]),
        adjacent={
            f: {neighbor for neighbor in adjacent[f] if neighbor in unfolded}
            for f in unfolded
        },
        seams=seams,
        boundary_faces=tuple(f for f in ordered_faces if len(adjacent[f]) < 3),
    )
    if patch_key is not None:
        _PATCH_CACHE[patch_key] = patch
        if len(_PATCH_CACHE) > 16:
            _PATCH_CACHE.popitem(last=False)
    return patch


def clip_to_box(polygon: list[np.ndarray], bounds) -> list[np.ndarray]:
    """Clip a convex 2D polygon to ``bounds = ((u0, u1), (v0, v1))`` (Sutherland-Hodgman)."""
    for axis, limit, sign in ((0, bounds[0][0], 1), (0, bounds[0][1], -1),
                              (1, bounds[1][0], 1), (1, bounds[1][1], -1)):
        result = []
        for end in range(len(polygon)):
            a, b = polygon[end - 1], polygon[end]
            da, db = sign * (a[axis] - limit), sign * (b[axis] - limit)
            if da < 0 < db or db < 0 < da:
                result.append(a + (da / (da - db)) * (b - a))
            if db >= 0:
                result.append(b)
        polygon = result
    return polygon


def triangle_area_in_box(triangle, bounds) -> float:
    """Unsigned area of one 2D triangle's part inside an axis-aligned box."""
    clipped = clip_to_box(list(np.asarray(triangle, dtype=np.float64)), bounds)
    if len(clipped) < 3:
        return 0.0
    u, v = np.asarray(clipped).T
    return 0.5 * abs(float(np.dot(u, np.roll(v, -1)) - np.dot(v, np.roll(u, -1))))


def _clipped_areas(patch: UnfoldedPatch, width_m: float, height_m: float) -> dict[int, float]:
    """Area of each chart triangle inside the centred design rectangle, by face."""
    bounds = ((-width_m / 2, width_m / 2), (-height_m / 2, height_m / 2))
    areas = {int(face): triangle_area_in_box(triangle, bounds)
             for face, triangle in zip(patch.face_indices, patch.triangles_uv, strict=True)}
    return {face: area for face, area in areas.items() if area > 1e-14}


def validate_patch_footprint(patch: UnfoldedPatch, width_m: float, height_m: float) -> None:
    """Apply the browser's flattenability/open-edge refusal to one rectangle."""

    if not (_positive_finite(width_m) and _positive_finite(height_m)):
        raise SurfaceTraceError("anchor_outside_domain: design size must be positive")
    clipped_areas = _clipped_areas(patch, width_m, height_m)
    if not clipped_areas:
        raise SurfaceTraceError("anchor_outside_domain: design rectangle contains no connected surface triangles")
    for face in patch.boundary_faces:
        if face in clipped_areas:
            raise SurfaceTraceError(f"surface_chart_overlap: design runs off open surface edge at face {face}")
    requested_area = width_m * height_m
    covered_area = sum(clipped_areas.values())
    if abs(covered_area / requested_area - 1) > CHART_AREA_BUDGET:
        raise SurfaceTraceError(
            "surface_chart_overlap: intrinsic chart covers "
            f"{100 * covered_area / requested_area:.1f}% of design area; surface is too curved to flatten"
        )
    max_mismatch_m = CHART_CLOSURE_LIMIT * float(np.hypot(width_m, height_m))
    for seam in patch.seams:
        if (
            seam.face in clipped_areas
            and seam.neighbor in clipped_areas
            and seam.mismatch_m > max_mismatch_m
        ):
            raise SurfaceTraceError(
                "surface_chart_overlap: chart meets itself inside design: "
                f"faces {seam.face} and {seam.neighbor} develop {1000 * seam.mismatch_m:.1f} mm apart"
            )


def _validate_strokes(
    metric_strokes: tuple[np.ndarray, ...] | list[np.ndarray],
) -> tuple[tuple[np.ndarray, ...], float]:
    if not metric_strokes:
        raise SurfaceTraceError("surface_coordinate_invalid: metric_strokes must not be empty")
    try:
        arrays = tuple(np.asarray(stroke) for stroke in metric_strokes)
    except (TypeError, ValueError) as exc:
        raise SurfaceTraceError("surface_coordinate_invalid: expected rectangular stroke coordinates") from exc
    for stroke in arrays:
        if stroke.ndim != 2 or not len(stroke) or stroke.shape[1] != 2:
            raise SurfaceTraceError("surface_coordinate_invalid: stroke points must be non-empty 2D coordinates")
        if stroke.dtype.kind not in "iuf" or not np.isfinite(stroke).all():
            raise SurfaceTraceError("surface_coordinate_invalid: stroke points must be non-empty finite 2D coordinates")
    # Promote half-precision (submillimetre lengths underflow) and integer
    # strokes (unsigned differences wrap; narrow signed ones overflow).
    arrays = tuple(_chart_array(stroke) for stroke in arrays)
    radius = max(float(np.linalg.norm(point)) for stroke in arrays for point in stroke)
    return arrays, radius


def _validate_size_mm(size_mm: object) -> tuple[float, float]:
    items = size_mm if isinstance(size_mm, np.ndarray) else np.asarray(size_mm, dtype=object)
    if items.shape != (2,) or not all(_positive_finite(item) for item in items):
        raise SurfaceTraceError("anchor_outside_domain: design size must be positive")
    return float(items[0]), float(items[1])


def compile_surface_trace(
    rig: BodyRig,
    placement: dict,
    metric_strokes: tuple[np.ndarray, ...] | list[np.ndarray],
    *,
    max_step_m: float = 5e-4,
) -> SurfaceTrace:
    if not _positive_finite(max_step_m):
        raise SurfaceTraceError("max trace step must be positive")
    max_step = float(max_step_m)
    strokes_m, max_radius = _validate_strokes(metric_strokes)
    source = placement["anchor"]
    bary = _validate_barycentric(source["barycentric"])
    anchor = SurfaceAnchor(source["face"], (float(bary[0]), float(bary[1]), float(bary[2])))
    radius = max_radius + max_step * 2
    size_mm = placement.get("size_mm")
    validated_size: tuple[float, float] | None = None
    if size_mm is not None:
        validated_size = _validate_size_mm(size_mm)
        radius = max(radius, float(math.hypot(*validated_size)) / 2000 + 0.002)
    patch = unfold_body_patch(rig, anchor, placement["rotation_rad"], radius)
    if validated_size is not None:
        rig_key = _rig_cache_key(rig)
        fp_key = (rig_key, int(anchor.face), anchor.barycentric, float(placement["rotation_rad"]),
                  float(radius), validated_size) if rig_key is not None else None
        if fp_key is None or fp_key not in _FOOTPRINT_VALID:
            validate_patch_footprint(patch, validated_size[0] / 1000, validated_size[1] / 1000)
            if fp_key is not None:
                _FOOTPRINT_VALID[fp_key] = True
                if len(_FOOTPRINT_VALID) > 32:
                    _FOOTPRINT_VALID.popitem(last=False)
    # Leave a 10% margin for skinning stretch. A pose can stretch the
    # distance between adjacent anchors beyond max_step_m.
    chart_step_m = min(max_step * 0.9, TRACE_CHART_STEP_M)
    strokes = tuple(
        patch.anchors(_resample(stroke, chart_step_m))
        for stroke in strokes_m
    )
    return SurfaceTrace(strokes=strokes)
