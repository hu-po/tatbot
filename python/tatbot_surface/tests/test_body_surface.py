"""The checked-in SOMA mid surface and its baked pose rig read without Three.js or torch."""

from __future__ import annotations

import json
import struct
from dataclasses import replace

import numpy as np
import pytest
from tatbot_contracts.digest import sha256_file
from tatbot_surface.gltf_surface import (
    MODEL_ID,
    REST_SURFACE_SHA256,
    TOPOLOGY_SHA256,
    GlbSurfaceError,
    _accessor,
    _load_glb,
    load_canonical_surface,
)
from tatbot_surface.gltf_surface import _quat_matrix as _glb_quat_matrix
from tatbot_surface.repo import repo_root
from tatbot_surface.rig import BodyRigError, _load_pose_cache, load_body_rig, provider_pose_rotations
from tatbot_surface.rig import _quat_matrix as _rig_quat_matrix

BODIES = repo_root() / "web" / "inkmap" / "public" / "bodies"
CATALOG = repo_root() / "config" / "inkmap" / "body-poses.json"


def test_soma_mid_surface_matches_the_browser_contract():
    path = BODIES / f"{MODEL_ID}.glb"
    surface = load_canonical_surface(path)
    assert surface.vertices.shape == (36_108, 3, 3)
    assert surface.indexed_vertices.shape == (18_056, 3)
    assert surface.faces.shape == (36_108, 3)
    assert surface.sha256 == REST_SURFACE_SHA256
    promoted = replace(surface, indexed_vertices=surface.indexed_vertices.astype(np.float64))
    assert promoted.sha256 == REST_SURFACE_SHA256
    assert surface.topology_sha256 == TOPOLOGY_SHA256
    assert np.isfinite(surface.vertices).all()
    assert 1.4 <= np.ptp(surface.indexed_vertices, axis=0).max() <= 2.2


def test_browser_and_python_mid_points_share_one_address_space():
    surface = load_canonical_surface(BODIES / f"{MODEL_ID}.glb")
    rng = np.random.default_rng(9042026)
    face_ids = rng.integers(0, len(surface.faces), size=10_000)
    barycentric = rng.dirichlet(np.ones(3), size=10_000)
    browser_points = np.einsum("ni,nij->nj", barycentric, surface.vertices[face_ids])
    python_points = np.einsum(
        "ni,nij->nj", barycentric, surface.indexed_vertices[surface.faces[face_ids]],
    )
    errors = np.linalg.norm(browser_points - python_points, axis=1)
    assert errors.max() <= 0.00001


def test_pose_and_exclusion_assets_are_exact_and_pickle_free():
    catalog = json.loads(CATALOG.read_text())
    assert catalog["model_spec_id"] == MODEL_ID
    assert catalog["topology_sha256"] == TOPOLOGY_SHA256
    assert catalog["rest_surface_sha256"] == REST_SURFACE_SHA256
    assert catalog["pose_ids"] == [
        "standing-neutral",
        "supine",
        "prone",
        "reclined-seated",
        "reclined-left-arm-supported",
        "reclined-right-arm-supported",
        "left-fist-reference",
        "seated-forward",
        "side-lying-left",
        "side-lying-right",
        "seated-upright-arm-table",
        "supine-knee-bent",
        "prone-arm-abducted",
        "side-lying-left-shoulder",
        "reclined-head-neutral",
        "seated-arm-table-pronated",
        "prone-hand-abducted",
        "side-lying-right-shoulder",
        "supine-knee-bolster",
        "supine-knee-35",
        "seated-forearm-present",
        "prone-head-turned",
        "seated-upright-arm-table-left",
        "seated-arm-table-pronated-left",
        "seated-forearm-present-left",
        "supine-leg-externally-rotated-right",
        "supine-leg-externally-rotated-left",
        "supine-neck-extended-center",
        "supine-neck-extended-left",
        "supine-neck-extended-right",
        "supine-arm-overhead-right",
        "supine-arm-overhead-right-oblique",
        "side-lying-arm-overhead-right",
        "supine-arm-overhead-left",
        "supine-arm-overhead-left-oblique",
        "side-lying-arm-overhead-left",
        "prone-feet-over-edge",
        "seated-shoulder-rotation-external-right",
        "seated-shoulder-rotation-external-left",
        "seated-shoulder-rotation-pocket-right",
        "seated-shoulder-rotation-pocket-left",
        "supine-arm-abducted-elbow-flexed-right",
        "supine-arm-abducted-elbow-flexed-left",
        "left-lateral-cardiac",
        "standing-supported-leg-unloaded-right",
        "standing-supported-leg-unloaded-left",
        "left-lateral-cardiac-relaxed",
        "supine-knee-bent-relaxed",
        "supine-neck-extended-left-relaxed",
        "supine-relaxed",
        "supine-arm-overhead-right-relaxed",
        "side-lying-arm-overhead-right-relaxed",
        "supine-arm-overhead-left-oblique-relaxed",
        "supine-leg-externally-rotated-right-relaxed",
        "supine-knee-bolster-relaxed",
        "supine-neck-extended-right-relaxed",
        "supine-arm-overhead-left-relaxed",
        "side-lying-arm-overhead-left-relaxed",
        "supine-arm-overhead-right-oblique-relaxed",
        "supine-leg-externally-rotated-left-relaxed",
        "supine-neck-extended-center-relaxed",
        "supine-arm-abducted-elbow-flexed-right-relaxed",
        "supine-arm-abducted-elbow-flexed-left-relaxed",
        "seated-forearm-present-relaxed",
        "seated-forearm-present-left-relaxed",
        "seated-arm-table-pronated-relaxed",
        "seated-arm-table-pronated-left-relaxed",
        "seated-upright-arm-table-relaxed",
        "seated-upright-arm-table-left-relaxed",
        "reclined-right-arm-supported-relaxed",
        "reclined-left-arm-supported-relaxed",
        "prone-relaxed",
        "prone-feet-over-edge-relaxed",
    ]
    for key in ("rest_asset", "pose_asset", "exclusion_asset"):
        record = catalog[key]
        path = repo_root() / "web" / "inkmap" / "public" / record["path"]
        assert path.stat().st_size == record["size"]
        assert sha256_file(path) == record["sha256"]

    exclusion = np.fromfile(BODIES / f"{MODEL_ID}.exclusions.bin", dtype="u1")
    assert exclusion.shape == (36_108,)
    assert set(np.unique(exclusion)) == {0, 1}
    assert int(exclusion.sum()) == catalog["exclusion_asset"]["excluded_faces"] == 1_502

    rig = load_body_rig()
    assert rig.pose_vertices.shape == (len(rig.pose_ids), 36_108, 3, 3)
    assert rig.pose_ids == tuple(catalog["pose_ids"])
    for pose_id in rig.pose_ids:
        posed = rig.posed(pose_id)
        assert posed.vertices.shape == (36_108, 3, 3)
        assert np.isfinite(posed.vertices).all()
        assert catalog["poses"][pose_id]["quality"]["max_joint_rotation_deg"] <= 120


def test_an_unknown_pose_is_refused():
    with pytest.raises(BodyRigError, match="pose_unsupported"):
        load_body_rig().posed("cartwheel")


def test_provider_pose_rotations_compose_xyz_degrees_as_unit_quaternions():
    names = ("root", "Hips", "RightArm")
    rotations = provider_pose_rotations(names, {"RightArm": [90.0, 0.0, 0.0]})
    assert rotations.shape == (77, 4)
    np.testing.assert_allclose(rotations[0], [0, 0, 0, 1])
    half = np.sqrt(0.5)
    np.testing.assert_allclose(rotations[1], [half, 0, 0, half], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(rotations, axis=1), 1.0)
    with pytest.raises(BodyRigError, match="unknown joints"):
        provider_pose_rotations(names, {"Tail": [0.0, 0.0, 0.0]})


def test_glb_reader_rejects_non_object_json_bad_accessors_and_non_finite_quaternions(tmp_path):
    bad_glb = tmp_path / "non-object.glb"
    bad_glb.write_bytes(_pack_glb([], b"\x00\x00\x00\x00"))
    with pytest.raises(GlbSurfaceError):
        load_canonical_surface(bad_glb)

    buf = bytes(32)
    bad_docs = [
        # Accessor extends past bufferView.byteLength (4 bytes) even though BIN is 32 bytes.
        {"accessors": [{"bufferView": 0, "componentType": 5126, "type": "SCALAR", "count": 4}],
         "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 4}]},
        # Negative accessor byteOffset reading before the bufferView.
        {"accessors": [{"bufferView": 0, "componentType": 5126, "type": "SCALAR", "count": 1, "byteOffset": -4}],
         "bufferViews": [{"buffer": 0, "byteOffset": 8, "byteLength": 8}]},
        # Negative total byteOffset.
        {"accessors": [{"bufferView": 0, "componentType": 5126, "type": "SCALAR", "count": 1, "byteOffset": -4}],
         "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 8}]},
        # Negative bufferView index wraps around in Python list indexing.
        {"accessors": [{"bufferView": -1, "componentType": 5126, "type": "SCALAR", "count": 1}],
         "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 8}]},
        # Boolean count passes isinstance(True, int).
        {"accessors": [{"bufferView": 0, "componentType": 5126, "type": "SCALAR", "count": True}],
         "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 8}]},
    ]
    for doc in bad_docs:
        with pytest.raises(GlbSurfaceError):
            _accessor(doc, buf, 0)
    with pytest.raises(GlbSurfaceError):
        _accessor(
            {"accessors": [{"bufferView": 0, "componentType": 5126, "type": "SCALAR", "count": 1}],
             "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 8}]},
            buf,
            -1,
        )

    for bad_quat in ([float("nan"), 0.0, 0.0, 1.0], [float("inf"), 0.0, 0.0, 1.0]):
        with pytest.raises(GlbSurfaceError):
            _glb_quat_matrix(bad_quat)


def test_body_rig_rejects_non_finite_transform_and_quaternion():
    rig = load_body_rig()
    for bad in (float("nan"), float("inf")):
        transform = np.eye(4)
        transform[0, 3] = bad
        with pytest.raises(BodyRigError, match="world_from_body"):
            rig.posed("supine", world_from_body=transform)
        with pytest.raises(BodyRigError, match="quaternion"):
            _rig_quat_matrix([bad, 0.0, 0.0, 1.0])


def test_load_body_rig_honors_tatbot_repo_after_import(monkeypatch, tmp_path):
    monkeypatch.setenv("TATBOT_REPO", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        load_body_rig()


def _write_pose_catalog(root, catalog):
    catalog_path = root / "config" / "inkmap" / CATALOG.name
    catalog_path.parent.mkdir(parents=True)
    catalog_path.write_text(json.dumps(catalog))
    digest_path = CATALOG.with_name("body-poses.digest.json")
    digest = json.loads(digest_path.read_bytes())
    digest["sha256"] = sha256_file(catalog_path)
    catalog_path.with_name(digest_path.name).write_text(json.dumps(digest))


@pytest.mark.parametrize("field", ["identity_sha256", "face_count"])
def test_rig_rejects_checksummed_catalog_for_a_different_body(monkeypatch, tmp_path, field):
    catalog = json.loads(CATALOG.read_bytes())
    if field == "identity_sha256":
        catalog[field] = "0" * 64
    else:
        catalog["pose_asset"][field] -= 1
    _write_pose_catalog(tmp_path, catalog)
    (tmp_path / "web").symlink_to(repo_root() / "web", target_is_directory=True)
    monkeypatch.setenv("TATBOT_REPO", str(tmp_path))

    with pytest.raises(BodyRigError, match="body_model_unpinned"):
        load_body_rig()


@pytest.mark.parametrize("view", [{"buffer": 0}, {"buffer": 1, "byteLength": 8}])
def test_accessor_needs_a_bounded_view_of_the_embedded_buffer(view):
    accessor = {"bufferView": 0, "componentType": 5126, "type": "SCALAR", "count": 1}
    with pytest.raises(GlbSurfaceError):
        _accessor({"accessors": [accessor], "bufferViews": [view]}, bytes(8), 0)


def test_posed_body_owns_its_transform():
    transform = np.eye(4)
    posed = load_body_rig().posed("supine", world_from_body=transform)
    transform[0, 3] = 1.0
    np.testing.assert_array_equal(posed.body_from_rest, np.eye(4))


def test_accessor_refuses_non_object_buffer_view():
    doc = {
        "accessors": [{"bufferView": 0, "componentType": 5126, "type": "SCALAR", "count": 1}],
        "bufferViews": [None],
    }
    with pytest.raises(GlbSurfaceError, match="bufferView"):
        _accessor(doc, bytes(8), 0)


def test_accessor_refuses_normalized_gltf_accessors():
    doc = {
        "accessors": [{"bufferView": 0, "componentType": 5121, "type": "SCALAR", "count": 2, "normalized": True}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 2}],
    }
    with pytest.raises(GlbSurfaceError, match="normalized"):
        _accessor(doc, b"\x00\xff", 0)


def _pack_glb(document: object, binary: bytes) -> bytes:
    json_bytes = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    bin_bytes = binary + b"\x00" * (-len(binary) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    return (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
        + struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes
    )


@pytest.mark.parametrize("changed", ["path", "bytes"])
def test_rig_refuses_a_catalog_rebinding_the_placement_rest_asset(tmp_path, monkeypatch, changed):
    catalog = json.loads(CATALOG.read_bytes())
    public = tmp_path / "web" / "inkmap" / "public"
    (public / "bodies").mkdir(parents=True)
    pose = catalog["pose_asset"]["path"]
    (public / pose).symlink_to(BODIES.parent / pose)
    rest = catalog["rest_asset"]
    original = BODIES / f"{MODEL_ID}.glb"
    if changed == "path":
        rest["path"] = "bodies/renamed.glb"
        (public / rest["path"]).symlink_to(original)
    else:
        document, binary = _load_glb(original)
        document["asset"]["generator"] = "alternate export"
        (public / rest["path"]).write_bytes(_pack_glb(document, binary))
    rest_path = public / rest["path"]
    rest.update(sha256=sha256_file(rest_path), size=rest_path.stat().st_size)

    _write_pose_catalog(tmp_path, catalog)
    monkeypatch.setenv("TATBOT_REPO", str(tmp_path))
    with pytest.raises(BodyRigError, match="body_model_unpinned"):
        load_body_rig()


@pytest.mark.parametrize("field", ["_SOMA_VERTEX", "indices"])
def test_glb_reader_refuses_corner_indices_grouped_as_vectors(tmp_path, field):
    document, binary = _load_glb(BODIES / f"{MODEL_ID}.glb")
    primitive = document["meshes"][0]["primitives"][0]
    index = primitive["indices"] if field == "indices" else primitive["attributes"][field]
    accessor = document["accessors"][index]
    accessor["type"] = "VEC3"
    accessor["count"] //= 3
    path = tmp_path / "vector-indices.glb"
    path.write_bytes(_pack_glb(document, binary))

    with pytest.raises(GlbSurfaceError, match="accessor shapes"):
        load_canonical_surface(path)


@pytest.mark.parametrize("corrupt", [0.5, float("nan")], ids=["fractional", "nan"])
def test_glb_reader_refuses_non_integral_or_non_finite_soma_vertex_indices(tmp_path, corrupt):
    document, binary = _load_glb(BODIES / f"{MODEL_ID}.glb")
    soma_acc_idx = document["meshes"][0]["primitives"][0]["attributes"]["_SOMA_VERTEX"]
    source = _accessor(document, binary, soma_acc_idx).reshape(-1).astype("<f4")
    source[0] = source[0] + corrupt if np.isfinite(corrupt) else corrupt
    raw_source = source.tobytes()
    padded_bin = binary + b"\x00" * (-len(binary) % 4)
    view_offset = len(padded_bin)
    new_binary = padded_bin + raw_source
    document["bufferViews"].append({"buffer": 0, "byteOffset": view_offset, "byteLength": len(raw_source)})
    document["accessors"][soma_acc_idx] = {
        "bufferView": len(document["bufferViews"]) - 1,
        "componentType": 5126,
        "count": len(source),
        "type": "SCALAR",
    }
    bad_glb = tmp_path / "bad-source.glb"
    bad_glb.write_bytes(_pack_glb(document, new_binary))
    with pytest.raises(GlbSurfaceError):
        load_canonical_surface(bad_glb)


def test_pose_cache_refuses_unaligned_truncated_file_as_body_rig_error(tmp_path):
    truncated = tmp_path / "truncated.poses.bin"
    truncated.write_bytes(b"\x00" * 5)
    with pytest.raises(BodyRigError, match="pose cache size"):
        _load_pose_cache(truncated, ("standing-neutral",), {"poses": {"standing-neutral": {}}}, np.zeros((36_108, 3), dtype="<i4"))
