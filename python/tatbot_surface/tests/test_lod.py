"""Tests for derived surface LoD refinement, parent-face mapping, posing, and bundle I/O."""

from __future__ import annotations

import hashlib
import json
import struct
import zipfile
from dataclasses import replace

import numpy as np
import pytest
from tatbot_surface.anatomy import (
    BACKING_CODE,
    EXPECTED_BODY,
    FLAG_BACKING_CLASS_VALID,
    FLAG_DEPTH_TO_BONE_VALID,
    FLAG_INTEROSSEOUS_GAP,
    FLAG_MAPPED,
    RECORD_DTYPE,
    default_anatomy_manifest,
    load_anatomy_field,
    pack_anatomy_records,
)
from tatbot_surface.gltf_surface import CanonicalSurface, load_canonical_surface
from tatbot_surface.lod import (
    SurfaceLodError,
    default_lod_manifest,
    load_lod_bundle,
    refine_surface_longest_edge,
    save_lod_bundle,
)
from tatbot_surface.repo import repo_root
from tatbot_surface.rig import load_body_rig


def _sliver_quad_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Two-triangle 24 mm x 8 mm strip mimicking a forearm sliver quad (metres)."""
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.024, 0.0, 0.0],
            [0.024, 0.008, 0.0],
            [0.0, 0.008, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return verts, faces


def test_rivara_refinement_is_conforming_and_shrinks_sliver_aspect_ratio():
    verts, faces = _sliver_quad_mesh()
    lod = refine_surface_longest_edge(verts, faces, np.array([0, 1]), max_edge_m=0.006, region="strip")
    tri = lod.vertices[lod.faces]
    edges = np.sort(
        np.stack(
            [
                np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
                np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
                np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1),
            ],
            axis=1,
        ),
        axis=1,
    )
    assert edges[:, 2].max() <= 0.006 + 1e-12
    # Sliver aspect ratio drops from 3.16 (25.3/8.0) toward near-equilateral.
    assert float(np.median(edges[:, 2] / edges[:, 0])) < 2.0
    # Total area is preserved exactly.
    area_before = 0.024 * 0.008
    area_after = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    assert area_after == pytest.approx(area_before, rel=1e-12)
    # Conforming check: every edge belongs to 1 (boundary) or 2 (interior) faces.
    pairs = np.sort(np.concatenate([lod.faces[:, [0, 1]], lod.faces[:, [1, 2]], lod.faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(pairs, axis=0, return_counts=True)
    assert set(counts.tolist()) == {1, 2}


def test_refinement_rejects_midpoint_rounded_to_endpoint():
    spacing = np.spacing(1.0)
    offsets = np.array([[1, 1, 1], [2, 2, 1], [1, 2, 1], [2, 2, 2]])
    verts = 1.0 + spacing * offsets
    faces = np.array([[0, 1, 2], [0, 3, 1]])
    with pytest.raises(SurfaceLodError, match="midpoint"):
        refine_surface_longest_edge(verts, faces, np.arange(2), max_edge_m=1.2 * spacing)


def test_bidirectional_barycentric_roundtrip_and_pose_transfer():
    verts, faces = _sliver_quad_mesh()
    lod = refine_surface_longest_edge(verts, faces, np.array([0, 1]), max_edge_m=0.006, region="strip")

    rng = np.random.default_rng(7)
    for fine_f in range(lod.face_count):
        raw = rng.random(3)
        b_fine = raw / raw.sum()
        p_fine = b_fine @ lod.vertices[lod.faces[fine_f]]
        c_face, c_bary = lod.fine_to_coarse(fine_f, b_fine)
        p_coarse = c_bary @ verts[faces[c_face]]
        np.testing.assert_allclose(p_fine, p_coarse, atol=1e-12)
        f_back, b_back = lod.coarse_to_fine(c_face, c_bary)
        p_back = b_back @ lod.vertices[lod.faces[f_back]]
        np.testing.assert_allclose(p_back, p_coarse, atol=1e-12)

    # Affine deformation of base vertices transfers linearly through split_edges.
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    shift = np.array([0.1, -0.2, 0.3])
    posed_base = verts @ rot.T + shift
    posed_fine = lod.pose_vertices(posed_base)
    np.testing.assert_allclose(posed_fine, lod.vertices @ rot.T + shift, atol=1e-12)


def _strip_binding(verts, faces):
    canonical = CanonicalSurface(verts[faces], verts, faces)
    body = dict(EXPECTED_BODY, topology_sha256=canonical.topology_sha256, rest_surface_sha256=canonical.sha256)
    return {"canonical": canonical, "expected_body": body}


def test_lod_bundle_roundtrip_and_tamper_refusal(tmp_path):
    verts, faces = _sliver_quad_mesh()
    lod = refine_surface_longest_edge(verts, faces, np.array([0, 1]), max_edge_m=0.008, region="strip")
    binding = _strip_binding(verts, faces)
    n = lod.face_count
    depth = np.full(n, 0.012, dtype=np.float64)
    depth[0] = np.nan
    d3 = np.full(n, 0.011, dtype=np.float64)
    vein = np.full(n, np.nan, dtype=np.float64)
    backing = np.full(n, BACKING_CODE["muscle"], dtype=np.uint8)
    flags = np.full(n, FLAG_MAPPED | FLAG_DEPTH_TO_BONE_VALID | FLAG_BACKING_CLASS_VALID, dtype=np.uint8)
    flags[0] = FLAG_MAPPED | FLAG_BACKING_CLASS_VALID | FLAG_INTEROSSEOUS_GAP
    raw = pack_anatomy_records(depth, d3, vein, backing, flags)

    manifest_path, npz_path, _ = save_lod_bundle(
        tmp_path,
        "strip-lod",
        lod,
        raw,
        body=binding["expected_body"],
        sources=[dict(load_anatomy_field().sources[0])],
        validation={"segments": {"strip": {"holes": 1}}},
        builder={"name": "test"},
    )
    loaded_lod, loaded_field = load_lod_bundle(manifest_path, **binding)
    np.testing.assert_array_equal(loaded_lod.vertices, lod.vertices)
    np.testing.assert_array_equal(loaded_lod.parent_bary, lod.parent_bary)
    assert loaded_lod.face_count == n
    assert loaded_field.face_count == n
    assert not loaded_field.face(0).depth_to_bone_valid
    assert loaded_field.face(1).depth_to_bone_m == pytest.approx(0.012, abs=1e-6)

    # The body digest rounds to 10 µm. Reconstruction uses the exact rest positions.
    moved = verts.copy()
    moved[1, 0] += 1e-7
    wrong = CanonicalSurface(moved[faces], moved, faces)
    assert wrong.sha256 == binding["canonical"].sha256
    with pytest.raises(SurfaceLodError, match="base vertex coordinates"):
        load_lod_bundle(manifest_path, canonical=wrong, expected_body=binding["expected_body"])

    # Tampering with mesh bytes fails closed.
    npz_path.write_bytes(npz_path.read_bytes() + b"\x00")
    with pytest.raises(SurfaceLodError, match="sha256 mismatch"):
        load_lod_bundle(manifest_path, **binding)


@pytest.mark.parametrize("bad_offset", [None, 0, 1], ids=["negative", "self", "forward"])
def test_pose_and_bundle_reject_unavailable_split_parent(tmp_path, bad_offset):
    verts, faces = _sliver_quad_mesh()
    lod = refine_surface_longest_edge(verts, faces, np.arange(2), max_edge_m=0.008)
    splits = lod.split_edges.copy()
    splits[0, 0] = -1 if bad_offset is None else lod.base_vertex_count + bad_offset
    malformed = replace(lod, split_edges=splits)
    missing = np.full(lod.face_count, np.nan)
    zeros = np.zeros(lod.face_count, dtype=np.uint8)
    raw = pack_anatomy_records(missing, missing, missing, zeros, zeros)
    binding = _strip_binding(verts, faces)
    manifest, _, _ = save_lod_bundle(tmp_path, "strip", malformed, raw, body=binding["expected_body"],
                                     sources=[], validation={}, builder={})
    with pytest.raises(SurfaceLodError, match="before the child"):
        load_lod_bundle(manifest, **binding)
    with pytest.raises(SurfaceLodError, match="before the child"):
        malformed.pose_vertices(verts)


def test_right_forearm_soma_refinement_preserves_canonical_surface_and_poses():
    root = repo_root()
    surf = load_canonical_surface(root / "web/inkmap/public/bodies/mhr-soma-v1.glb")
    regions = json.loads((root / "web/inkmap/public/bodies/mhr-soma-v1.regions.json").read_bytes())
    codes = np.asarray(regions["faces"], dtype=np.int64)
    rf_code = regions["sites"].index("forearm") * 4 + 2
    rf_fids = np.flatnonzero(codes == rf_code)

    lod = refine_surface_longest_edge(surf.indexed_vertices, surf.faces, rf_fids, max_edge_m=0.008, region="forearm:right")
    tri = lod.vertices[lod.faces]
    lmax = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=-1).max(axis=1)
    assert float(lmax.max()) <= 0.008 + 1e-12
    assert set(lod.parent_face.tolist()) == set(rf_fids.tolist())

    # Posed golden anchor face 25409 maps consistently through coarse_to_fine and pose_vertices.
    rig = load_body_rig()
    posed_mid = rig.indexed_vertices("reclined-right-arm-supported")
    posed_fine = lod.pose_vertices(posed_mid)
    bary = np.array([0.25, 0.35, 0.40])
    child_f, child_b = lod.coarse_to_fine(25409, bary)
    np.testing.assert_allclose(
        child_b @ posed_fine[lod.faces[child_f]],
        bary @ posed_mid[surf.faces[25409]],
        atol=1e-6,
    )


def test_boundary_addresses_and_parent_input_tolerance_at_one_mm():
    verts, faces = _sliver_quad_mesh()
    lod = refine_surface_longest_edge(verts, faces, np.arange(2), .001)
    for weights in ([.5, .5, 0], [0, 1, 0], [-9e-7, .5, .5000009]):
        child, bary = lod.coarse_to_fine(0, weights)
        parent, back = lod.fine_to_coarse(child, bary)
        expected = np.maximum(weights, 0.)
        assert parent == 0
        np.testing.assert_allclose(back, expected / expected.sum(), atol=1e-14)


def _set_first(key: str, value: int):
    def mutate(arrays, _header, _lod):
        arrays[key].flat[0] = value

    return mutate


def _mutate_duplicate_split(arrays, header, lod):
    arrays["split_edges"] = np.vstack([arrays["split_edges"], arrays["split_edges"][:1]])
    header["lod"]["vertex_count"] += 1
    arrays["faces"][0, 0] = len(lod.vertices)


def _mutate_unused_vertex(arrays, header, _lod):
    arrays["split_edges"] = np.vstack([arrays["split_edges"], [[1, 3]]]).astype("<i4")
    header["lod"]["vertex_count"] += 1


def _mutate_extra_face(arrays, header, _lod):
    arrays["faces"] = np.vstack([arrays["faces"], arrays["faces"][:1]])
    arrays["parent_face"] = np.concatenate([arrays["parent_face"], arrays["parent_face"][:1]])
    header["lod"]["face_count"] += 1


_MALFORMED_MUTATORS = {
    "face-width": ("faces: expected", lambda a, _h, _l: a.__setitem__("faces", a["faces"][:, :2])),
    "fractional": ("faces: expected", lambda a, _h, _l: a.__setitem__("faces", a["faces"].astype(float) + .25)),
    "negative-face": ("index outside", _set_first("faces", -1)),
    "faces-range": ("index outside", lambda a, _h, lod: a["faces"].__setitem__((0, 0), len(lod.vertices))),
    "negative-base": ("base vertices disagree", _set_first("base_vertex_indices", -1)),
    "negative-parent": ("index outside", _set_first("parent_face", -1)),
    "parent-oob": ("index outside", _set_first("parent_face", 2)),
    "missing-parent": ("parent_face: expected", lambda a, _h, _l: a.__setitem__("parent_face", a["parent_face"][:-1])),
    "mesh-length": ("byte length mismatch", lambda _a, _h, _l: None),
    "base-count": ("base_vertex_indices: expected", lambda _a, _h, _l: None),
    "wrong-parent": ("outside its declared", lambda a, _h, _l: a.__setitem__("parent_face", 1 - a["parent_face"])),
    "wrong-midpoint": ("outside its declared", lambda a, _h, _l: a["split_edges"].__setitem__(0, [1, 3])),
    "duplicate-split": ("duplicate midpoint", _mutate_duplicate_split),
    "split-swapped": ("distinct ordered", lambda a, _h, _l: a["split_edges"].__setitem__(0, a["split_edges"][0, ::-1])),
    "non-string-region": ("region must be", lambda _a, h, _l: h["lod"].__setitem__("region", 123)),
    "non-dict-lod": ("unexpected LoD schema", lambda _a, h, _l: h.__setitem__("lod", "not-a-dict")),
    "pickled-npz": ("invalid LoD mesh archive", lambda a, _h, _l: a.__setitem__("faces", np.array([object()], dtype=object))),
    "extra-array": ("exactly the four", lambda a, _h, _l: a.update(extra=np.array([1]))),
    "missing-key": ("exactly the four", lambda a, _h, _l: a.pop("faces")),
    "unused-vertex": ("unused or missing", _mutate_unused_vertex),
    "overlap-and-hole": ("repeat a directed edge", lambda a, _h, _l: a["faces"].__setitem__(0, a["faces"][1])),
    "reversed-winding": ("original winding", lambda a, _h, _l: a["faces"].__setitem__(0, a["faces"][0, ::-1])),
    "extra-face": ("cover their parents", _mutate_extra_face),
    "oversized-edge": ("invalid LoD maximum edge", lambda _a, h, _l: h["lod"].update(max_edge_m=10**350)),
    "max-edge-shrunk": ("exceeds maximum", lambda _a, h, _l: h["lod"].__setitem__("max_edge_m", 0.001)),
}


@pytest.mark.parametrize("fault", [*_MALFORMED_MUTATORS, "bad-json", "corrupt-npz", "plain-npy", "raw-member", "corrupt-deflate"])
def test_hash_matching_malformed_mesh_is_rejected(tmp_path, fault):
    verts, faces = _sliver_quad_mesh()
    binding = _strip_binding(verts, faces)
    lod = refine_surface_longest_edge(verts, faces, np.arange(2), .008, region="strip")
    field = load_anatomy_field()
    missing = np.full(lod.face_count, np.nan)
    zero = np.zeros(lod.face_count, dtype=np.uint8)
    manifest, mesh, _ = save_lod_bundle(
        tmp_path, "strip", lod, pack_anatomy_records(missing, missing, missing, zero, zero),
        body=binding["expected_body"], sources=list(field.sources), validation=field.validation, builder={},
    )
    if fault == "bad-json":
        manifest.write_bytes(b"{not json")
        with pytest.raises(SurfaceLodError, match="invalid JSON"):
            load_lod_bundle(manifest, **binding)
        return
    with np.load(mesh) as saved:
        arrays = dict(saved)
    header = json.loads(manifest.read_bytes())
    reason = "invalid LoD mesh archive"
    if fault == "plain-npy":
        with mesh.open("wb") as stream:
            np.save(stream, arrays["faces"])
    elif fault == "raw-member":
        del arrays["faces"]
        np.savez_compressed(mesh, **arrays)
        with zipfile.ZipFile(mesh, "a") as archive:
            archive.writestr("faces.npy", b"bad header")
        reason = "faces: expected"
    elif fault == "corrupt-deflate":
        raw = bytearray(mesh.read_bytes())
        # The first ZIP local header ends with its filename and extra data.
        filename, extra = struct.unpack_from("<HH", raw, 26)
        offset = 30 + filename + extra
        raw[offset] |= 0b110  # Reserved DEFLATE block type.
        mesh.write_bytes(raw)
    elif fault == "corrupt-npz":
        mesh.write_bytes(b"not a zip archive")
    else:
        reason, mutate = _MALFORMED_MUTATORS[fault]
        mutate(arrays, header, lod)
        np.savez_compressed(mesh, **arrays)
    if isinstance(header["lod"], dict):
        header["lod"]["mesh_sha256"] = hashlib.sha256(mesh.read_bytes()).hexdigest()
        header["lod"]["mesh_byte_length"] = mesh.stat().st_size + (fault == "mesh-length")
        header["lod"]["base_vertex_count"] += fault == "base-count"
    manifest.write_text(json.dumps(header))
    with pytest.raises(SurfaceLodError, match=reason):
        load_lod_bundle(manifest, **binding)


def test_default_lod_asset_is_trimmed_and_outside_inkmap_public():
    root = repo_root()
    manifest_path = default_lod_manifest()
    assert not manifest_path.resolve().is_relative_to((root / "web/inkmap/public").resolve())
    assert not (root / "web/inkmap/public/bodies/anatomy/fine").exists()

    text = manifest_path.read_text(encoding="utf-8")
    assert len(text.splitlines()) < 700
    header = json.loads(text)
    assert "file_sha256s" not in header["sources"][0]
    assert "structures_used" not in header["sources"][0]
    canonical = json.loads(default_anatomy_manifest().read_bytes())
    assert header["validation"]["distal_arm_soft_tissue"] == canonical["validation"]["distal_arm_soft_tissue"]
    assert all("branches" not in c for c in header["cutaneous_nerves"]["corridors"])
    assert {"source_sha256", "canonical_manifest_sha256", "canonical_builder_source_sha256"} <= header["builder"].keys()
    for key in ("source_sha256", "canonical_manifest_sha256", "canonical_builder_source_sha256"):
        digest = header["builder"][key]
        assert isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)

    npz_path = manifest_path.parent / header["lod"]["mesh_path"]
    with np.load(npz_path, allow_pickle=False) as saved:
        assert set(saved.files) == {"base_vertex_indices", "split_edges", "faces", "parent_face"}

    notice = (manifest_path.parent / "NOTICE").read_text(encoding="utf-8")
    for token in (
        header["payload"]["path"],
        header["lod"]["mesh_path"],
        manifest_path.name,
        header["lod"]["mesh_sha256"],
        "BodyParts3D",
        "CC-BY-4.0",
        "SOMA-X",
        "NVIDIA",
        "Meta Platforms",
        "Apache-2.0",
    ):
        assert token in notice

    lod, field = load_lod_bundle()
    assert lod.vertices.dtype == np.float64
    assert lod.parent_bary.dtype == np.float64
    assert lod.face_count == field.face_count == 194_584

def test_compact_bundle_checks_the_referenced_canonical_manifest(tmp_path, monkeypatch):
    fine = default_lod_manifest()
    canonical = default_anatomy_manifest()
    # Changing only a dropped provenance field must invalidate the link in a copied bundle.
    other = tmp_path / canonical.relative_to(repo_root())
    other.parent.mkdir(parents=True)
    altered = json.loads(canonical.read_bytes())
    altered["sources"][0]["file_sha256s"].clear()
    other.write_text(json.dumps(altered))
    surface = load_canonical_surface(canonical.parents[1] / "mhr-soma-v1.glb")
    monkeypatch.setenv("TATBOT_REPO", str(tmp_path))
    with pytest.raises(SurfaceLodError, match="canonical anatomy manifest"):
        load_lod_bundle(fine, canonical=surface)



def test_fine_distal_arm_containment_preserves_pre_correction_bone_and_nerve_channels():
    manifest = default_lod_manifest()
    header = json.loads(manifest.read_bytes())
    regions = json.loads((default_anatomy_manifest().parents[1] / "mhr-soma-v1.regions.json").read_bytes())
    sites = header["validation"]["distal_arm_soft_tissue"]["sites"]
    mask = np.array([code >= 0 and regions["sites"][code // 4] in sites for code in regions["faces"]])
    with np.load(manifest.parent / header["lod"]["mesh_path"], allow_pickle=False) as mesh:
        distal = mask[mesh["parent_face"]]
    stable = np.frombuffer((manifest.parent / header["payload"]["path"]).read_bytes(), dtype=RECORD_DTYPE).copy()
    stable["backing_class"][distal] = 0
    stable["dist_to_superficial_vein_01mm"][distal] = 0
    stable["flags"][distal] &= 255 ^ FLAG_BACKING_CLASS_VALID
    assert hashlib.sha256(stable.tobytes()).hexdigest() == "fadd2a68ffdcf01990215dbe977a8533555e4bbd8cb329896c1bfb1752bf3457"
