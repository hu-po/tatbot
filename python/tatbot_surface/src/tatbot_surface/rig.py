"""Numerical access to the reference SOMA rig: rest surface plus baked pose bytes.

Generating a rig for another identity needs the body model itself (torch and
SOMA), so that path is not here.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from tatbot_contracts.digest import sha256_file

from tatbot_surface.contracts import FACE_COUNT, IDENTITY_SHA256, REST_ASSET_PATH, REST_ASSET_SHA256
from tatbot_surface.gltf_surface import (
    MODEL_ID,
    MODEL_SPEC_SHA256,
    REST_SURFACE_SHA256,
    TOPOLOGY_SHA256,
    GlbSurfaceError,
    _reconstruct_indexed_vertices,
    load_canonical_surface,
)
from tatbot_surface.gltf_surface import _quat_matrix as _glb_quat_matrix
from tatbot_surface.gltf_surface import _surface_digest as _indexed_surface_digest
from tatbot_surface.repo import repo_root


class BodyRigError(ValueError):
    """The sole body or its derived pose cache failed closed."""


def _quat_matrix(xyzw) -> np.ndarray:
    try:
        return _glb_quat_matrix(xyzw)
    except GlbSurfaceError as exc:
        raise BodyRigError("pose_unsupported: invalid body quaternion") from exc


def _surface_digest(vertices: np.ndarray, faces: np.ndarray) -> str:
    try:
        indexed = _reconstruct_indexed_vertices(vertices, faces)
    except GlbSurfaceError as exc:
        raise BodyRigError(f"body_topology_mismatch: {exc}") from exc
    return _indexed_surface_digest(indexed)


@dataclass(frozen=True)
class View:
    """One clinical view: the skin it looks through, its spot there, and the poses that present it, best first."""

    target: str
    spot_m: np.ndarray
    """The spot on the reference body at rest."""
    poses: tuple[str, ...]
    approach: str = "overhead"
    """``lateral`` where the handpiece comes from the side, as at a standing leg or a seated shoulder."""


@lru_cache(maxsize=1)
def _load_views_at(root: Path) -> dict[str, View]:
    views = {}
    for name, row in json.loads((root / "config" / "inkmap" / "body-poses.views.json").read_text()).items():
        spot, approach = np.array(row["spot_mm"]) / 1e3, row.get("approach", "overhead")
        if isinstance(row["poses"], list):
            views[name] = View(row["target"], spot, tuple(row["poses"]), approach)
            continue
        for side, mirror in (("left", 1), ("right", -1)):
            views[f"{name}.{side}"] = View(f"{row['target']}.{side}", spot * [mirror, 1, 1],
                                           tuple(row["poses"][side]), approach)
    return views


def load_views() -> dict[str, View]:
    """Every view by name. The sheet gives a paired view's left spot; the right one is its mirror image."""
    return _load_views_at(repo_root())


def long_axis(point_m) -> np.ndarray:
    """The body's own long axis at a point of the reference body at rest, a unit vector: shoulder to hand on an arm,
    hip to foot on a leg, head to feet anywhere else. A scan plan's directions are measured from it."""
    x, _, z = np.asarray(point_m, float)
    if abs(x) <= 0.175 or z <= 0.28:    # not an arm: the legs of the body at rest hang straight down too
        return np.array([0.0, 0.0, -1.0])
    middle = load_body_rig().rest_vertices.mean(axis=1)
    arm = middle[(middle[:, 0] * np.sign(x) > 0.175) & (middle[:, 2] > 0.28)]
    near, far = (arm[np.abs(np.abs(arm[:, 0]) - reach) < 0.03].mean(axis=0) for reach in (0.25, 0.62))
    return (far - near) / np.linalg.norm(far - near)


def posed_joints(vertices, faces) -> dict[str, np.ndarray]:
    """Where the skeleton's joints are inside a body of any pose and size whose skin is `vertices` (the rig's
    topology, `faces`): each joint carried from the body at rest by the least-squares affine map of the skin round it."""
    from tatbot_surface._rest_joints import REST_JOINTS_M

    rest = load_body_rig().rest_vertices.reshape(-1, 3)
    posed = np.asarray(vertices, float)[np.asarray(faces)].reshape(-1, 3)
    out = {}
    for name, joint in REST_JOINTS_M.items():
        near = np.argpartition(np.linalg.norm(rest - joint, axis=1), 600)[:600]
        fit, *_ = np.linalg.lstsq(np.c_[rest[near] - joint, np.ones(len(near))], posed[near], rcond=None)
        out[name] = fit[3]
    return out


def axis_deg(point_m, normal, u, v) -> float:
    """Which way the long axis at a rest point lies in a skin frame there (`u`, `v`, outward `normal`), in degrees
    from `u` toward `v`."""
    along = long_axis(point_m)
    along = along - (along @ np.asarray(normal)) * np.asarray(normal)
    return float(np.degrees(np.arctan2(along @ np.asarray(v), along @ np.asarray(u))))


@dataclass(frozen=True)
class PosedBody:
    vertices: np.ndarray
    """Canonical faces, shape ``(36108, 3, 3)``, in world Z-up metres."""

    body_from_rest: np.ndarray


@dataclass(frozen=True)
class BodyRig:
    """One immutable identity-bound SOMA surface plus deterministic pose bytes."""

    surface_sha256: str
    topology_sha256: str
    identity_sha256: str
    catalog_record: dict
    rest_vertices: np.ndarray
    faces: np.ndarray
    pose_ids: tuple[str, ...]
    pose_vertices: np.ndarray

    def indexed_vertices(self, pose_id: str | None = None) -> np.ndarray:
        """Preserve upstream vertex IDs for a rest or unrotated articulated pose."""
        if pose_id is not None and pose_id not in self.pose_ids:
            raise BodyRigError(f"pose_unsupported: {pose_id!r}")
        expanded = (self.rest_vertices if pose_id is None else self.pose_vertices[self.pose_ids.index(pose_id)])
        vertices = np.empty((int(self.faces.max()) + 1, 3), dtype=np.float64)
        vertices[self.faces.reshape(-1)] = expanded.reshape(-1, 3)
        return vertices

    def posed(self, pose_id: str, world_from_body: np.ndarray | None = None) -> PosedBody:
        try:
            pose_index = self.pose_ids.index(pose_id)
            pose = self.catalog_record["poses"][pose_id]
        except (ValueError, KeyError) as exc:
            raise BodyRigError(f"pose_unsupported: {pose_id!r}") from exc
        vertices = np.asarray(self.pose_vertices[pose_index], dtype=np.float64)
        body_from_rest = np.eye(4)
        body_from_rest[:3, :3] = _quat_matrix(pose["body_rotation_xyzw"])
        if world_from_body is not None:
            body_from_rest = np.array(world_from_body, dtype=np.float64, copy=True)
            if (
                body_from_rest.shape != (4, 4)
                or not np.isfinite(body_from_rest).all()
                or not np.allclose(body_from_rest[3], [0, 0, 0, 1])
            ):
                raise BodyRigError("body_units_or_axes_invalid: world_from_body must be a finite 4x4 transform")
        world = np.einsum("ij,...j->...i", body_from_rest[:3, :3], vertices)
        world += body_from_rest[:3, 3]
        return PosedBody(
            vertices=world.astype(np.float32),
            body_from_rest=body_from_rest,
        )


def _read_pose_catalog(root: Path) -> dict:
    catalog_path = root / "config" / "inkmap" / "body-poses.json"
    digest_path = catalog_path.with_name("body-poses.digest.json")
    catalog_bytes = catalog_path.read_bytes()
    catalog = json.loads(catalog_bytes)
    catalog_sha256 = hashlib.sha256(catalog_bytes).hexdigest()
    # The browser reads POSE_CATALOG_SHA256 from the digest published beside
    # the catalog (it cannot hash a JSON import); refuse a digest file that no
    # longer matches the bytes so both sides always agree on one value.
    digest = json.loads(digest_path.read_bytes())
    if (
        digest.get("schema") != "tatbot.body-pose-catalog-digest/1"
        or digest.get("sha256") != catalog_sha256
    ):
        raise BodyRigError("body_model_unpinned: pose catalog digest file is stale")
    expected = {
        "schema": "tatbot.body-pose-catalog/2",
        "model_spec_id": MODEL_ID,
        "model_spec_sha256": MODEL_SPEC_SHA256,
        "identity_sha256": IDENTITY_SHA256,
        "topology_sha256": TOPOLOGY_SHA256,
        "rest_surface_sha256": REST_SURFACE_SHA256,
    }
    if any(catalog.get(key) != value for key, value in expected.items()):
        raise BodyRigError("body_model_unpinned: pose catalog contract mismatch")
    rest = catalog.get("rest_asset")
    if not isinstance(rest, dict) or (rest.get("path"), rest.get("sha256")) != (REST_ASSET_PATH, REST_ASSET_SHA256):
        raise BodyRigError("body_model_unpinned: rest asset differs from the placement binding")
    pose_asset = catalog.get("pose_asset")
    if not isinstance(pose_asset, dict) or pose_asset.get("face_count") != FACE_COUNT:
        raise BodyRigError("body_model_unpinned: pose asset face count differs from the reference surface")
    return catalog


def _load_pose_cache(pose_path: Path, pose_ids: tuple[str, ...], catalog: dict, faces: np.ndarray) -> np.ndarray:
    expected_shape = (len(pose_ids), FACE_COUNT, 3, 3)
    expected_bytes = math.prod(expected_shape) * 4
    raw = np.fromfile(pose_path, dtype=np.uint8, count=expected_bytes + 1)
    if raw.size != expected_bytes:
        raise BodyRigError("body_asset_hash_mismatch: pose cache size")
    if hashlib.sha256(raw).hexdigest() != catalog["pose_asset"].get("sha256"):
        raise BodyRigError("body_asset_hash_mismatch: pose cache")
    poses = raw.view("<f4").reshape(expected_shape)
    if not np.isfinite(poses).all():
        raise BodyRigError("body_units_or_axes_invalid: non-finite pose cache")
    for index, pose_id in enumerate(pose_ids):
        record = catalog["poses"][pose_id]
        offset = index * poses[index].nbytes
        if record.get("byte_offset") != offset or record.get("byte_length") != poses[index].nbytes:
            raise BodyRigError(f"body_asset_hash_mismatch: {pose_id} byte range")
        if hashlib.sha256(poses[index]).hexdigest() != record.get("chunk_sha256"):
            raise BodyRigError(f"body_asset_hash_mismatch: {pose_id} chunk")
        if _surface_digest(poses[index], faces) != record.get("surface_sha256"):
            raise BodyRigError(f"body_rest_surface_mismatch: {pose_id} surface")
    return poses


@lru_cache(maxsize=1)
def _load_body_rig_at(root: Path) -> BodyRig:
    catalog = _read_pose_catalog(root)
    asset_root = root / "web" / "inkmap" / "public"
    rest_path = asset_root / REST_ASSET_PATH
    if sha256_file(rest_path) != REST_ASSET_SHA256:
        raise BodyRigError("body_asset_hash_mismatch: rest browser asset")
    surface = load_canonical_surface(rest_path)
    pose_ids = tuple(catalog.get("pose_ids", ()))
    if not pose_ids or set(pose_ids) != set(catalog.get("poses", {})):
        raise BodyRigError("pose_unsupported: pose catalog order/records differ")
    pose_path = asset_root / str(catalog["pose_asset"].get("path", ""))
    poses = _load_pose_cache(pose_path, pose_ids, catalog, surface.faces)
    return BodyRig(
        surface_sha256=REST_SURFACE_SHA256,
        topology_sha256=TOPOLOGY_SHA256,
        identity_sha256=catalog["identity_sha256"],
        catalog_record=catalog,
        rest_vertices=surface.vertices,
        faces=surface.faces,
        pose_ids=pose_ids,
        pose_vertices=poses,
    )


def load_body_rig() -> BodyRig:
    """Load the canonical browser/simulator reference rig with no fallback."""
    return _load_body_rig_at(repo_root())


def _axis_quaternion(axis: int, degrees: float) -> np.ndarray:
    half = math.radians(degrees) / 2
    result = np.zeros(4, dtype=np.float64)
    result[axis] = math.sin(half)
    result[3] = math.cos(half)
    return result


def _multiply_quaternion(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return np.asarray([
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ])


def provider_pose_rotations(joint_names: tuple[str, ...], values: dict) -> np.ndarray:
    names = joint_names[1:]
    unknown = sorted(set(values) - set(names))
    if unknown:
        raise BodyRigError(f"pose_unsupported: unknown joints {', '.join(unknown)}")
    result = np.zeros((77, 4), dtype=np.float64)
    result[:, 3] = 1
    lookup = {name: index for index, name in enumerate(names)}
    for name, xyz in sorted(values.items()):
        if len(xyz) != 3 or not np.isfinite(xyz).all():
            raise BodyRigError("pose_unsupported: joint rotations require three finite degrees")
        qx, qy, qz = (_axis_quaternion(axis, float(value)) for axis, value in enumerate(xyz))
        quaternion = _multiply_quaternion(_multiply_quaternion(qz, qy), qx)
        result[lookup[name]] = quaternion / np.linalg.norm(quaternion)
    return result

