"""Offline landmark-driven pose of the nominal SOMA limbs, in observer world metres."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tatbot_surface._rest_joints import REST_JOINTS_M
from tatbot_surface.anatomy import EXPECTED_BODY, BodyAnatomyField, FaceAnatomy
from tatbot_surface.contracts import REST_ASSET_PATH
from tatbot_surface.gltf_surface import load_canonical_surface
from tatbot_surface.repo import repo_root


@dataclass(frozen=True)
class _Segment:
    start: str
    end: str
    # Ordered landmark pairs defining the roll reference transverse to the bone.
    references: tuple[tuple[str, str], ...]
    sites: tuple[str, ...]


def _segments(side):
    palm = (("HandIndex2", "HandPinky2"), ("HandIndex1", "HandPinky1"))
    foot = (("Foot", "ToeBase"),)
    segments = [
        ("Arm", "ForeArm", (*palm, ("Hips", "Chest")), ("shoulder_cap", "bicep", "tricep", "elbow", "elbow_ditch")),
        ("ForeArm", "Hand", palm, ("elbow", "elbow_ditch", "forearm", "wrist")),
        ("Hand", "HandMiddle2", palm, ("wrist", "palm", "hand", "knuckles")),
        ("Leg", "Shin", (*foot, ("LeftLeg", "RightLeg")), ("thigh", "knee", "knee_ditch")),
        ("Shin", "Foot", foot, ("knee", "knee_ditch", "shin", "calf", "achilles", "ankle")),
        ("Foot", "ToeBase", (("Shin", "Foot"),), ("heel", "ankle", "instep", "foot_top", "sole", "toes")),
        ("ToeBase", "ToeEnd", (("Shin", "Foot"),), ("toes",)),
    ]
    for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        chain = ("1", "2", "3", "End") if digit == "Thumb" else ("2", "3", "4", "End")
        sites = ("thumb",) if digit == "Thumb" else ("fingers", "knuckles")
        for a, b in zip(chain[:-1], chain[1:], strict=True):
            segments.append((f"Hand{digit}{a}", f"Hand{digit}{b}", palm, sites))

    def name(part):
        return part if part in ("Chest", "Hips", "LeftLeg", "RightLeg") else side + part

    return [_Segment(name(a), name(b), tuple((name(c), name(d)) for c, d in refs), sites)
            for a, b, refs, sites in segments]


_SEGMENTS = tuple(_segments("Left") + _segments("Right"))
_REST = {k: np.array(v) for k, v in REST_JOINTS_M.items()}


@lru_cache(maxsize=1)
def _binding(root: Path):
    rig = load_canonical_surface(root / "web/inkmap/public" / REST_ASSET_PATH)
    atlas = json.loads((root / "web/inkmap/public/bodies/mhr-soma-v1.regions.json").read_bytes())
    codes = np.asarray(atlas["faces"])
    if atlas["body"] != EXPECTED_BODY or codes.shape != (len(rig.faces),):
        raise ValueError("region atlas does not address the reference body")
    centroids = rig.vertices.mean(axis=1)
    distance = np.full(len(codes), np.inf)
    owners = np.full(len(codes), -1)
    for i, segment in enumerate(_SEGMENTS):
        side = 1 if segment.start.startswith("Left") else 2
        eligible = np.isin(codes, [4 * atlas["sites"].index(site) + side for site in segment.sites])
        start, end = _REST[segment.start], _REST[segment.end]
        axis = end - start
        t = np.clip((centroids - start) @ axis / (axis @ axis), 0, 1)
        gap = np.linalg.norm(centroids - start - t[:, None] * axis, axis=1)
        nearer = eligible & (gap < distance)
        owners[nearer] = i
        distance[nearer] = gap[nearer]
    # Each incident limb face votes once at its vertices. Shared corners then
    # move together, and a seam requiring an absent segment stays unposed.
    groups = [np.unique(rig.faces[owners == i], return_counts=True) for i in range(len(_SEGMENTS))]
    return rig.indexed_vertices.astype(np.float64), rig.faces, owners, groups


def _basis(axis, reference):
    length = np.linalg.norm(axis)
    if length < 1e-6:
        return None
    along = axis / length
    across = reference - (reference @ along) * along
    # A nearly parallel witness amplifies noise into arbitrary roll.
    width = np.linalg.norm(across)
    if width < max(1e-4, 0.1 * np.linalg.norm(reference)):
        return None
    across /= width
    return np.stack((along, across, np.cross(along, across))), length


def _landmark_transform(segment, joints):
    if segment.start not in joints or segment.end not in joints:
        return None
    for a, b in segment.references:
        if a not in joints or b not in joints:
            continue
        rest = _basis(_REST[segment.end] - _REST[segment.start], _REST[b] - _REST[a])
        world = _basis(joints[segment.end] - joints[segment.start], joints[b] - joints[a])
        if rest is not None and world is not None:
            # Endpoints set the axial length. Radius stays nominal. Observer
            # scale has already been applied to the published positions.
            matrix = rest[0].T @ np.diag([world[1] / rest[1], 1, 1]) @ world[0]
            return matrix, joints[segment.start] - _REST[segment.start] @ matrix, f"landmarks:{a},{b}"
    return None


def _model_transform(segment, joints, rotations):
    if segment.start not in rotations or segment.start not in joints or segment.end not in joints:
        return None
    rest = _REST[segment.end] - _REST[segment.start]
    along = rest / np.linalg.norm(rest)
    rotation = rotations[segment.start]
    predicted = rotation @ along
    observed = joints[segment.end] - joints[segment.start]
    length = np.linalg.norm(observed)
    if length < 1e-6:
        return None
    observed /= length
    cosine = predicted @ observed
    # At a right angle the model no longer predicts even the shaft's forward hemisphere.
    if cosine <= 1e-12:
        return None
    swing = Rotation.from_quat([*np.cross(predicted, observed), 1 + cosine]).as_matrix()
    stretch = np.eye(3) + (length / np.linalg.norm(rest) - 1) * np.outer(along, along)
    matrix = stretch @ (swing @ rotation).T
    return matrix, joints[segment.start] - _REST[segment.start] @ matrix, "model-start"


def _unit_quaternions(rows):
    q = np.asarray(rows)
    if (q.ndim != 2 or q.shape[1] != 4 or q.dtype.kind not in "fiu" or not np.isfinite(q).all()
            or not np.all(np.abs(np.sum(q.astype(float)**2, axis=1) - 1) <= 1e-5)):
        raise ValueError("expected finite unit xyzw quaternions")
    return Rotation.from_quat(q)


def _world_rotations(body):
    names = body["joint_names"]
    rows = body.get("joint_rotations_camera_xyzw")
    if not isinstance(rows, list) or len(rows) != len(names):
        raise ValueError("expected a camera rotation or null for each joint")
    camera = _unit_quaternions([body.get("world_from_camera_xyzw")])[0]
    known = [(name, row) for name, row in zip(names, rows, strict=True) if row is not None]
    if not known:
        return {}
    names, rows = zip(*known, strict=True)
    return dict(zip(names, (camera * _unit_quaternions(rows)).as_matrix(), strict=True))


def _visible_joints(message):
    if message.get("schema") not in ("tatbot.body-pose/1", "tatbot.body-pose/2"):
        raise ValueError("expected a v1 or v2 body-pose envelope")
    body = message["payload"]
    if body["skeleton"] != "soma77" or body["frame"] != "world" or body["motion_authority"] is not False:
        raise ValueError("expected observer world SOMA77 data")
    if body["source"] == "lost":
        return {}
    names = body["joint_names"]
    if body["source"] != "measured" or len(names) != 77 or set(names) != _REST.keys():
        raise ValueError("expected a measured SOMA77 joint list")
    visible = np.asarray(body["visible"])
    points = np.asarray(body["joints_m"])
    if (visible.shape != (77,) or visible.dtype != bool or points.shape != (77, 3)
            or points.dtype.kind not in "ifu" or not np.isfinite(points).all()):
        raise ValueError("invalid body visibility or joint coordinates")
    points = points.astype(np.float64, copy=False)
    return {name: point for name, point, seen in zip(names, points, visible, strict=True) if seen}


def _triangle_distances(point, triangles):
    """Exact unsigned point-to-triangle distances, including collapsed edges."""
    edges = np.roll(triangles, -1, axis=1) - triangles
    delta = point - triangles
    length_sq = np.sum(edges * edges, axis=2)
    t = np.clip(np.sum(delta * edges, axis=2) / np.where(length_sq > 0, length_sq, 1), 0, 1)
    edge_gap = np.linalg.norm(delta - t[:, :, None] * edges, axis=2).min(axis=1)
    normal = np.cross(edges[:, 0], edges[:, 1])
    length = np.linalg.norm(normal, axis=1)
    nondegenerate = length > 1e-10 * np.sqrt(length_sq[:, 0]) * np.sqrt(length_sq[:, 1])
    unit = normal / np.where(nondegenerate, length, 1)[:, None]
    side = np.einsum("fci,fi->fc", np.cross(edges, delta), unit)
    inside = (side >= 0).all(axis=1) & nondegenerate
    return np.where(inside, np.abs(np.sum(delta[:, 0] * unit, axis=1)), edge_gap)


@dataclass(frozen=True)
class SkinHit:
    """Landmark-posed skin distance and the canonical face's rest-pose priors."""

    distance_m: float
    anatomy: FaceAnatomy


@dataclass(frozen=True)
class TrackedSurface:
    """Partial triangle mesh. Row i addresses canonical face face_ids[i]."""

    face_ids: np.ndarray
    triangles_m: np.ndarray
    unposed_segments: tuple[str, ...]
    roll_sources: dict[str, str] = field(default_factory=dict)

    def lookup(self, point_m, field: BodyAnatomyField, *, max_distance_m: float) -> SkinHit | None:
        """Closest visible skin within the inclusive bound, or None (not on the body)."""
        point = np.asarray(point_m)
        if point.shape != (3,) or point.dtype.kind not in "ifu" or not np.isfinite(point).all():
            raise ValueError("expected a finite xyz point in observer world metres")
        point = point.astype(np.float64, copy=False)
        bound = np.asarray(max_distance_m)
        if bound.ndim or bound.dtype.kind not in "ifu" or not np.isfinite(bound) or bound < 0:
            raise ValueError("max_distance_m must be finite and nonnegative")
        if field.body != EXPECTED_BODY:
            raise ValueError("anatomy field does not address the reference body")
        if not self.face_ids.size:
            return None
        gaps = _triangle_distances(point, self.triangles_m)
        i = int(np.argmin(gaps))
        if gaps[i] > max_distance_m:
            return None
        return SkinHit(float(gaps[i]), field.face(self.face_ids[i]))


def pose_inputs(message: dict):
    """Validate one envelope and read its supported joint positions and rotations."""
    joints = _visible_joints(message)
    body = message["payload"]
    rotations = None
    if message["schema"] == "tatbot.body-pose/2" and body["source"] == "measured":
        rotations = _world_rotations(body)
    return joints, rotations


def read_body_pose(message: dict) -> TrackedSurface:
    """Pose visible endpoints with v2 start-joint twist or a v1 transverse reference."""
    joints, rotations = pose_inputs(message)
    if not joints:
        return TrackedSurface(np.empty(0, dtype=int), np.empty((0, 3, 3)), tuple(s.start for s in _SEGMENTS))
    rest, faces, owners, groups = _binding(repo_root())
    sums = np.zeros_like(rest)
    votes = np.zeros(len(rest))
    supported = np.ones(len(rest), dtype=bool)
    missing = []
    sources = {}
    for segment, (indices, counts) in zip(_SEGMENTS, groups, strict=True):
        transform = (_landmark_transform(segment, joints) if rotations is None
                     else _model_transform(segment, joints, rotations))
        if transform is None:
            supported[indices] = False
            missing.append(segment.start)
            continue
        matrix, offset, sources[segment.start] = transform
        sums[indices] += counts[:, None] * (rest[indices] @ matrix + offset)
        votes[indices] += counts
    ids = np.flatnonzero((owners >= 0) & supported[faces].all(axis=1))
    vertices = sums / np.maximum(votes, 1)[:, None]
    return TrackedSurface(ids, vertices[faces[ids]], tuple(missing), sources)
