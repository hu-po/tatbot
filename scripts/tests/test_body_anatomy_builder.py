"""Offline tests for the body-anatomy builder (synthetic fixtures + committed asset checks)."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "lib"))
sys.path.insert(0, str(REPO / "python" / "tatbot_contracts" / "src"))
sys.path.insert(0, str(REPO / "python" / "tatbot_surface" / "src"))

import body_anatomy_builder as builder  # noqa: E402
from body_anatomy_builder import (  # noqa: E402
    ARM_SITES,
    BP3D_ARCHIVE_PREFIX,
    BP3D_CREDIT,
    DISTAL_LEG_GUARD_SITES,
    LEG_SITES,
    SITE_TO_SEGMENT,
    TORSO_SITES,
    assign_face_flags,
    bake_arm_surface_fields,
    classify_backing_faces,
    compute_leg_segment_errors,
    compute_segment_errors,
    compute_torso_segment_errors,
    ensure_bp3d_archive,
    render_notice_text,
    write_anatomy_bundle,
)
from body_anatomy_leg import (  # noqa: E402
    LEG_FIT_ALL,
    LEG_FIT_FOOT,
    LEG_FIT_SHANK,
    LEG_FIT_THIGH,
    LEG_SKIN_HELDOUT_ALL,
    _articulate_one_toe,
    _foot_blend_weight,
    fit_leg_warp,
    stage1_leg_warp_pts,
)
from body_anatomy_mesh import (  # noqa: E402
    RayBVH,
    SkinDistance,
    TriMesh,
    face_geometry,
    parse_obj_text,
    sample_surface_points,
    slice_plane_pts,
    slice_x_loops,
    slice_z_all_pts,
    slice_z_loops,
    vertex_normals,
)
from body_anatomy_nerves import (  # noqa: E402
    DISTAL_ARM_NERVE_SITES,
    LOWER_LEG_NERVE_SITES,
    CorridorBranch,
    CorridorWaypoint,
    NerveCorridor,
    _build_corridor,
    evaluate_corridors_on_points,
)
from body_anatomy_reg import (  # noqa: E402
    _contain_distal_soft_tissue,
    _map_arm_1a,
    contain_bone_inside_skin,
    contain_soft_tissue_inside_skin,
    rot_from_to,
)
from body_anatomy_torso import (  # noqa: E402
    TORSO_FIT_LANDMARKS,
    TORSO_FIT_TAGS,
    TORSO_HELDOUT_ALL,
    fit_torso_warp,
    stage1_torso_warp,
)
from scipy.spatial import cKDTree  # noqa: E402
from tatbot_surface.anatomy import (  # noqa: E402
    ANATOMY_AUTHORITY,
    BACKING_CODE,
    EXPECTED_BODY,
    FLAG_BACKING_CLASS_VALID,
    FLAG_BONE_PROTRUSION_CLAMPED,
    FLAG_CUTANEOUS_NERVE_VALID,
    FLAG_DEPTH_TO_BONE_VALID,
    FLAG_INTEROSSEOUS_GAP,
    FLAG_LOW_CONFIDENCE,
    FLAG_SUPERFICIAL_VEIN_VALID,
    RECORD_DTYPE,
    default_anatomy_manifest,
    load_anatomy_field,
)
from tatbot_surface.gltf_surface import load_canonical_surface  # noqa: E402


def _cylinder_mesh(
    x0: float,
    x1: float,
    radius: float,
    *,
    center_y: float = 0.0,
    center_z: float = 400.0,
    n_theta: int = 24,
    n_x: int = 8,
) -> TriMesh:
    """Closed outward-wound cylinder aligned along +X (mm)."""
    xs = np.linspace(x0, x1, n_x + 1)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    verts = []
    for x in xs:
        for th in thetas:
            verts.append((x, center_y + radius * np.cos(th), center_z + radius * np.sin(th)))
    cap0_idx = len(verts)
    verts.append((x0, center_y, center_z))
    cap1_idx = len(verts)
    verts.append((x1, center_y, center_z))
    faces = []
    for ix in range(n_x):
        r0, r1 = ix * n_theta, (ix + 1) * n_theta
        for it in range(n_theta):
            jn = (it + 1) % n_theta
            faces.append((r0 + it, r1 + jn, r1 + it))
            faces.append((r0 + it, r0 + jn, r1 + jn))
    for it in range(n_theta):
        jn = (it + 1) % n_theta
        faces.append((cap0_idx, it, jn))
        faces.append((cap1_idx, n_x * n_theta + jn, n_x * n_theta + it))
    return TriMesh(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32))


def test_antiparallel_digit_alignment_preserves_handedness():
    direction = np.array([1.0, 2.0, 0.0])
    rotation = rot_from_to(direction, -direction)
    np.testing.assert_allclose(rotation @ direction, -direction, atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_obj_parser_slicing_and_ray_bvh_on_synthetic_cylinder():
    obj = (
        "v 0 0 0\nv 10 0 0\nv 10 10 0\nv 0 10 0\n"
        "f 1/1/1 2/2/2 3/3/3 4/4/4\n"
    )
    quad = parse_obj_text(obj)
    assert quad.vertices.shape == (4, 3)
    assert quad.faces.shape == (2, 3)

    cyl = _cylinder_mesh(500.0, 620.0, radius=30.0)
    loops = slice_x_loops(cyl, 560.0, sign=1.0)
    assert len(loops) == 1
    assert loops[0]["dy"] == pytest.approx(60.0, abs=1.0)
    assert loops[0]["dz"] == pytest.approx(60.0, abs=1.0)

    bvh = RayBVH(cyl, max_leaf=16)
    origins = np.array([[560.0, 0.0, 460.0], [560.0, 0.0, 460.0]])
    dirs = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    hits = bvh.first_hit(origins, dirs, np.array([100.0, 100.0]))
    assert hits[0] == pytest.approx(30.0, abs=0.5)
    assert np.isinf(hits[1])


def test_synthetic_concentric_arm_bake_and_bundle_roundtrip(tmp_path):
    """Full bake pipeline on synthetic concentric skin/bone/tendon/muscle/vein meshes."""
    skin = _cylinder_mesh(500.0, 660.0, radius=30.0, n_theta=32, n_x=10)
    bone = _cylinder_mesh(510.0, 650.0, radius=10.0, n_theta=20, n_x=6)
    # Muscle sleeve at radius 22 mm on proximal half (8 mm under skin) -> muscle backing
    muscle = _cylinder_mesh(510.0, 580.0, radius=22.0, n_theta=20, n_x=4)
    # Tendon cord at radius 6 mm on distal dorsal side (~4 mm under skin) -> tendon backing
    tendon = _cylinder_mesh(582.0, 650.0, radius=6.0, center_y=0.0, center_z=420.0, n_theta=16, n_x=4)
    # Superficial vein running along +Z at radius 28 mm (2 mm under dorsal skin)
    vein = _cylinder_mesh(510.0, 650.0, radius=1.5, center_y=0.0, center_z=427.0, n_theta=12, n_x=6)

    cent, nrm, _ = face_geometry(skin)
    barrel = np.flatnonzero((cent[:, 0] > 520.0) & (cent[:, 0] < 640.0) & (np.abs(nrm[:, 0]) < 0.2))
    sites = np.where(cent[barrel, 0] < 580.0, "forearm", "hand")
    seg_errors = compute_segment_errors(
        {
            "ua50_front": 10.0, "ua50_back": 10.0, "ua50_outer": 10.0, "ua50_inner": 10.0,
            "fa50_dorsal": 4.0, "fa50_volar": 4.0, "fa50_radial": 4.0, "fa50_ulnar": 12.0,
            "ulnar_styloid": 11.0,
            "midhand_radial": 8.0,
            "middle_mcp_dorsal": 3.0, "ring_mcp_dorsal": 3.0,
            "thumb_ip_center": 3.0, "index_pip_center": 3.0, "index_dip_center": 3.0,
            "middle_pip_center": 3.0, "ring_dip_center": 3.0, "little_pip_center": 3.0,
        }
    )

    d_bone, d_bone_3d, d_vein, backing, flags, prot = bake_arm_surface_fields(
        skin, barrel, sites, bone, tendon, muscle, vein, seg_errors, bone_samples=2000, vein_samples=1000,
    )
    assert seg_errors["forearm"]["mean_mm"] == 6.0
    assert seg_errors["elbow"]["low_confidence_threshold_mm"] == 10.0
    assert not prot.any()
    # Concentric bone radius 10 inside skin radius 30 -> depth ~20 mm everywhere on barrel.
    assert np.isfinite(d_bone).all()
    assert float(np.median(d_bone)) == pytest.approx(20.0, abs=1.0)
    assert float(np.median(d_bone_3d)) == pytest.approx(20.0, abs=1.0)
    # The proximal sleeve and distal dorsal cord cover bone. Distal volar rays reach bone directly.
    prox_mask = sites == "forearm"
    assert float((backing[prox_mask] == BACKING_CODE["muscle"]).mean()) > 0.9
    dist_dorsal = (sites == "hand") & (cent[barrel, 0] > 588.0) & (nrm[barrel, 2] > 0.985)
    assert dist_dorsal.any() and (backing[dist_dorsal] == BACKING_CODE["tendon"]).all()
    dist_volar = (sites == "hand") & (nrm[barrel, 2] < -0.7)
    assert (backing[dist_volar] == BACKING_CODE["bone"]).all()
    # Dorsal skin sits ~1.5 mm from the dorsal superficial vein.
    assert float(d_vein[dist_dorsal].min()) < 3.0
    # Forearm ulnar border (+Y normal > 0.55) is marked low_confidence by policy.
    ulnar = prox_mask & (nrm[barrel, 1] > 0.55)
    assert ((flags[ulnar] & FLAG_LOW_CONFIDENCE) != 0).all()

    # Round-trip through write_anatomy_bundle + load_anatomy_field and verify determinism.
    n_total = len(skin.faces)
    depth_m = np.full(n_total, np.nan)
    d3_m = np.full(n_total, np.nan)
    vein_m = np.full(n_total, np.nan)
    back_all = np.zeros(n_total, dtype=np.uint8)
    flags_all = np.zeros(n_total, dtype=np.uint8)
    depth_m[barrel] = d_bone * 1e-3
    d3_m[barrel] = d_bone_3d * 1e-3
    vein_m[barrel] = d_vein * 1e-3
    back_all[barrel] = backing
    flags_all[barrel] = flags

    synth_body = {k: ("synth-v1" if k == "model_spec_id" else "c" * 64) for k in EXPECTED_BODY}
    sources = [
        {
            "id": "synth",
            "name": "SyntheticAtlas",
            "version": "1.0",
            "url": "https://example.org/atlas.zip",
            "archive_sha256": "d" * 64,
            "spdx_license": "CC-BY-4.0",
            "license_url": "https://example.org/lic",
            "license_checked_date": "2026-11-22",
            "credit": "Synthetic credit",
            "file_sha256s": {"a.obj": "e" * 64},
        }
    ]
    j1, b1 = write_anatomy_bundle(
        tmp_path / "run1", "synth", depth_m, d3_m, vein_m, back_all, flags_all,
        body=synth_body, sources=sources, validation={"segments": seg_errors},
        coverage={"mapped_faces": int(len(barrel)), "total_faces": n_total},
        builder={"name": "test", "version": 1},
    )
    j2, b2 = write_anatomy_bundle(
        tmp_path / "run2", "synth", depth_m, d3_m, vein_m, back_all, flags_all,
        body=synth_body, sources=sources, validation={"segments": seg_errors},
        coverage={"mapped_faces": int(len(barrel)), "total_faces": n_total},
        builder={"name": "test", "version": 1},
    )
    assert b1.read_bytes() == b2.read_bytes()
    assert j1.read_bytes() == j2.read_bytes()

    loaded = load_anatomy_field(j1, expected_body=synth_body, expected_face_count=n_total)
    assert int(loaded.mapped.sum()) == len(barrel)
    assert "Synthetic credit" in (tmp_path / "run1" / "NOTICE").read_text(encoding="utf-8")
    assert render_notice_text(json.loads(j1.read_text())).startswith("NOTICE")


@pytest.mark.parametrize("skin_exit", [4.0, 0.2, None], ids=["bone-beyond-skin", "thin-skin", "no-skin-exit"])
def test_backing_requires_a_hit_inside_the_skin(skin_exit):
    top = parse_obj_text("v 0 0 0\nv 10 0 0\nv 0 10 0\nf 1 2 3")
    skin = top
    if skin_exit is not None:
        vertices = np.vstack([top.vertices, top.vertices - [0, 0, skin_exit]])
        skin = TriMesh(vertices, np.array([[0, 1, 2], [5, 4, 3]]))
    deep = top.copy_with_vertices(top.vertices - [0, 0, (skin_exit or 0) + 0.5])
    _, _, _, backing, flags, _ = bake_arm_surface_fields(
        skin, np.array([0]), np.array(["forearm"]), deep, deep, deep, deep, {},
        bone_samples=10, vein_samples=10,
    )
    assert backing[0] == BACKING_CODE["unmapped"]
    assert not (flags[0] & FLAG_BACKING_CLASS_VALID)


def test_backing_accepts_hit_when_opposing_skin_exceeds_180mm():
    top = parse_obj_text("v 0 0 0\nv 10 0 0\nv 0 10 0\nf 1 2 3")
    skin = TriMesh(np.vstack([top.vertices, top.vertices - [0, 0, 250.0]]), np.array([[0, 1, 2], [5, 4, 3]]))
    muscle = top.copy_with_vertices(top.vertices - [0, 0, 6.0])
    bone = top.copy_with_vertices(top.vertices - [0, 0, 15.0])
    far = top.copy_with_vertices(top.vertices - [0, 0, 200.0])
    d_bone, _, _, backing, flags, _ = bake_arm_surface_fields(
        skin, np.array([0]), np.array(["shoulder_cap"]), bone, far, muscle, far, {},
        bone_samples=10, vein_samples=10,
    )
    assert d_bone[0] == pytest.approx(15.0, abs=1e-6)
    assert backing[0] == BACKING_CODE["muscle"]
    assert bool(flags[0] & FLAG_BACKING_CLASS_VALID)


def test_olecranon_backing_rule_applies_only_to_unoccluded_posterior_elbow():
    # Skin face with outward normal +Y and opposing wall at y = -20 mm.
    post = parse_obj_text("v 0 0 0\nv 0 0 10\nv 10 0 0\nf 1 2 3")
    skin_post = TriMesh(np.vstack([post.vertices, post.vertices - [0, 20.0, 0]]), np.array([[0, 1, 2], [5, 4, 3]]))
    muscle = post.copy_with_vertices(post.vertices - [0, 2.0, 0])
    olec = post.copy_with_vertices(post.vertices - [0, 8.0, 0])
    front_bone = post.copy_with_vertices(post.vertices - [0, 5.0, 0])
    occluded_bone = TriMesh(np.vstack([front_bone.vertices, olec.vertices]), np.array([[0, 1, 2], [3, 4, 5]]))
    far = post.copy_with_vertices(post.vertices - [0, 30.0, 0])

    _, _, _, backing_hit, _, _ = bake_arm_surface_fields(
        skin_post, np.array([0]), np.array(["elbow"]), olec, far, muscle, far, {},
        olecranon_patch=olec, bone_samples=10, vein_samples=10,
    )
    assert backing_hit[0] == BACKING_CODE["bone"]

    _, _, _, backing_occluded, _, _ = bake_arm_surface_fields(
        skin_post, np.array([0]), np.array(["elbow"]), occluded_bone, far, muscle, far, {},
        olecranon_patch=olec, bone_samples=10, vein_samples=10,
    )
    assert backing_occluded[0] == BACKING_CODE["muscle"]

    _, _, _, backing_wrong_site, _, _ = bake_arm_surface_fields(
        skin_post, np.array([0]), np.array(["forearm"]), olec, far, muscle, far, {},
        olecranon_patch=olec, bone_samples=10, vein_samples=10,
    )
    assert backing_wrong_site[0] == BACKING_CODE["muscle"]

    # Non-posterior elbow face (outward normal +Z, out_n[:, 1] == 0 <= 0.35) stays muscle.
    top = parse_obj_text("v 0 0 0\nv 10 0 0\nv 0 10 0\nf 1 2 3")
    skin_top = TriMesh(np.vstack([top.vertices, top.vertices - [0, 0, 20.0]]), np.array([[0, 1, 2], [5, 4, 3]]))
    top_muscle = top.copy_with_vertices(top.vertices - [0, 0, 2.0])
    top_olec = top.copy_with_vertices(top.vertices - [0, 0, 8.0])
    top_far = top.copy_with_vertices(top.vertices - [0, 0, 30.0])
    _, _, _, backing_non_post, _, _ = bake_arm_surface_fields(
        skin_top, np.array([0]), np.array(["elbow"]), top_olec, top_far, top_muscle, top_far, {},
        olecranon_patch=top_olec, bone_samples=10, vein_samples=10,
    )
    assert backing_non_post[0] == BACKING_CODE["muscle"]

    # Olecranon patch beyond the opposing skin exit is not promoted.
    skin_shallow = TriMesh(np.vstack([post.vertices, post.vertices - [0, 6.0, 0]]), np.array([[0, 1, 2], [5, 4, 3]]))
    _, _, _, backing_beyond, _, _ = bake_arm_surface_fields(
        skin_shallow, np.array([0]), np.array(["elbow"]), olec, far, muscle, far, {},
        olecranon_patch=olec, bone_samples=10, vein_samples=10,
    )
    assert backing_beyond[0] == BACKING_CODE["muscle"]


def test_bone_containment_pushes_protruding_vertices_inside_skin():
    skin = _cylinder_mesh(500.0, 560.0, radius=20.0, n_theta=24, n_x=6)
    # Bone intentionally pokes 4 mm outside skin along +Z.
    bone = _cylinder_mesh(510.0, 550.0, radius=6.0, center_z=418.0, n_theta=16, n_x=4)
    _, fnrm, _ = face_geometry(skin)
    s_pts, s_fids = sample_surface_points(skin, 4000, seed=42)
    skin_pts = np.vstack([skin.vertices, s_pts])
    skin_nrm = np.vstack([vertex_normals(skin), fnrm[s_fids]])
    contained, stats = contain_bone_inside_skin(bone, cKDTree(skin_pts), skin_pts, skin_nrm, min_clearance_mm=1.5)
    assert stats["outside_before"] > 0
    assert stats["outside_after"] == 0
    assert stats["min_depth_after_mm"] >= 1.4
    assert contained.vertices.shape == bone.vertices.shape


def test_low_confidence_marks_depths_below_segment_error_and_backing_order():
    backing = classify_backing_faces(
        np.array([2.0, 8.0, 10.0, 20.0, np.inf]),
        np.array([5.0, 3.0, 15.0, 18.0, np.inf]),
        np.array([9.0, 9.0, 6.0, 15.0, np.inf]),
    )
    assert list(backing) == [
        BACKING_CODE["bone"],
        BACKING_CODE["tendon"],
        BACKING_CODE["muscle"],
        BACKING_CODE["muscle"],
        BACKING_CODE["unmapped"],
    ]
    bounded = classify_backing_faces(
        np.array([5.0, 10.0, 5.0, 4.0]),
        np.array([5.0, 5.0, 8.0, 4.0]),
        np.array([5.0, 5.0, 2.0, 4.0]),
        max_depth_mm=np.array([5.0, 5.0, 1.5, np.nan]),
    )
    assert list(bounded) == [
        BACKING_CODE["bone"],
        BACKING_CODE["tendon"],
        BACKING_CODE["unmapped"],
        BACKING_CODE["unmapped"],
    ]

    seg_err = {"digits": {"low_confidence_threshold_mm": 3.54}}
    sites = np.array(["fingers", "fingers", "fingers"])
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    flags = assign_face_flags(
        sites, normals,
        np.array([3.545, 6.0, np.inf]),
        np.array([2.4, 5.8, 2.0]),
        np.array([10.0, 10.0, 10.0]),
        np.array([1, 1, 4], dtype=np.uint8),
        np.array([False, False, False]),
        seg_err,
    )
    assert bool(flags[0] & FLAG_LOW_CONFIDENCE)       # published 3.5 < 3.54, although raw 3.545 > 3.54
    assert not bool(flags[1] & FLAG_LOW_CONFIDENCE)   # 6.0 >= 3.54
    assert bool(flags[2] & FLAG_INTEROSSEOUS_GAP) and bool(flags[2] & FLAG_LOW_CONFIDENCE)  # ray miss, 3D 2.0 < 3.5


def test_fine_bake_checks_corridor_geometry_before_referencing_the_canonical_manifest(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    from build_body_lod import _trim_nerves

    canonical = load_anatomy_field().cutaneous_nerves
    fine = copy.deepcopy(canonical)
    fine["corridors"].reverse()
    assert _trim_nerves(fine, canonical)["corridors"][0]["id"] == fine["corridors"][0]["id"]
    fine["corridors"][0]["branches"][0]["waypoints"][0]["point_mm"][0] += 1
    with pytest.raises(ValueError, match="canonical nerve corridors"):
        _trim_nerves(fine, canonical)


def test_archive_sha256_verification_refuses_tampered_zip(tmp_path):
    zip_path = tmp_path / "bp3d.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(f"{BP3D_ARCHIVE_PREFIX}/FJ0001.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    good_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    assert ensure_bp3d_archive(zip_path, expected_sha256=good_sha) == zip_path
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ensure_bp3d_archive(zip_path, expected_sha256="0" * 64)
    cached = tmp_path / "cache" / "bp3d.zip"
    with pytest.raises(FileNotFoundError):
        ensure_bp3d_archive(cached, fetch=False)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ensure_bp3d_archive(cached, fetch=True, url=zip_path.as_uri(), expected_sha256="0" * 64)
    assert not cached.exists()
    assert ensure_bp3d_archive(cached, fetch=True, url=zip_path.as_uri(), expected_sha256=good_sha) == cached


def test_committed_arm_asset_honest_error_and_notices():
    """Verify the committed asset enforces depth < segment_error => low_confidence and carries notices."""
    manifest_path = default_anatomy_manifest(REPO)
    field = load_anatomy_field(manifest_path)
    assert field.authority == ANATOMY_AUTHORITY

    # Notices carried by the public export.
    notice_text = manifest_path.with_name("NOTICE").read_text(encoding="utf-8")
    third_party_text = (REPO / "THIRD_PARTY.md").read_text(encoding="utf-8")
    assert BP3D_CREDIT in notice_text
    assert BP3D_CREDIT in third_party_text
    assert field.payload_sha256 in notice_text

    # Every mapped face with effective depth < its segment held-out threshold MUST be flagged low_confidence.
    bodies = manifest_path.parent.parent
    regions_bytes = (bodies / "mhr-soma-v1.regions.json").read_bytes()
    assert field.builder["regions_sha256"] == hashlib.sha256(regions_bytes).hexdigest()
    regions = json.loads(regions_bytes)
    codes = np.asarray(regions["faces"], dtype=np.int64)
    names = np.asarray([*regions["sites"], ""], dtype=object)
    site = names[np.where(codes >= 0, codes // 4, len(names) - 1)].astype(str)
    lat = np.asarray(["none", "left", "right", "none"], dtype=object)[np.where(codes >= 0, codes % 4, 0)].astype(str)

    skin = load_canonical_surface(bodies / "mhr-soma-v1.glb")
    triangles = skin.indexed_vertices[skin.faces].astype(np.float64)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    for zone in (
        (site == "wrist") & (normals[:, 2] > 0.35),
        (site == "elbow") & (normals[:, 1] > 0.35),
        (site == "forearm") & (normals[:, 1] > 0.55),
        (site == "shoulder_cap") & ~field.depth_to_bone_valid,
    ):
        assert zone.any() and field.low_confidence[zone].all()

    segments = field.validation["segments"]
    for side in ("left", "right"):
        for lim_site in ARM_SITES + LEG_SITES:
            seg = SITE_TO_SEGMENT[lim_site]
            thresh_m = float(segments[seg][side]["low_confidence_threshold_mm"]) * 1e-3
            mask = (site == lim_site) & (lat == side)
            assert mask.any() and field.mapped[mask].all(), f"unmapped face in {lim_site}:{side}"
            eff_m = np.where(field.depth_to_bone_valid[mask], field.depth_to_bone_m[mask], field.dist_to_bone_3d_m[mask])
            strictly_below = np.rint(eff_m * 100_000) < round(thresh_m * 100_000)
            assert field.low_confidence[mask][strictly_below].all(), (
                f"{lim_site}:{side} has face with depth < {thresh_m * 1e3:.2f} mm not flagged low_confidence"
            )
    for torso_site in TORSO_SITES:
        seg = SITE_TO_SEGMENT[torso_site]
        thresh_m = float(segments[seg]["low_confidence_threshold_mm"]) * 1e-3
        mask = site == torso_site
        assert mask.any() and field.mapped[mask].all(), f"unmapped face in torso site {torso_site}"
        assert not field.superficial_vein_valid[mask].any(), f"torso site {torso_site} should leave superficial_vein invalid"
        eff_m = np.where(field.depth_to_bone_valid[mask], field.depth_to_bone_m[mask], field.dist_to_bone_3d_m[mask])
        strictly_below = np.rint(eff_m * 100_000) < round(thresh_m * 100_000)
        assert field.low_confidence[mask][strictly_below].all(), (
            f"{torso_site} has face with depth < {thresh_m * 1e3:.2f} mm not flagged low_confidence"
        )
    # Intentionally omitted sites remain unmapped.
    for omitted in ("stomach", "navel", "obliques", "groin", "buttock", "hip", "scalp", "neck"):
        assert not field.mapped[site == omitted].any(), f"omitted site {omitted} should stay unmapped"

    # Pair decoded bilateral fields (arms and legs separately) using mirrored SOMA face centroids.
    centers_mm = (triangles * 1000).mean(axis=1)
    for region_sites, bilat_key in ((ARM_SITES, "bilateral_agreement"), (LEG_SITES, "leg_bilateral_agreement")):
        in_region = np.isin(site, region_sites)
        left = np.flatnonzero(field.mapped & in_region & (lat == "left"))
        right = np.flatnonzero(field.mapped & in_region & (lat == "right"))
        distance, nearest = cKDTree(centers_mm[right] * [-1, 1, 1]).query(centers_mm[left])
        paired = distance < 6.0
        left_mm = field.dist_to_bone_3d_m[left[paired]] * 1000
        right_mm = field.dist_to_bone_3d_m[right[nearest[paired]]] * 1000
        bilat = field.validation[bilat_key]
        assert len(left_mm) == bilat["n_paired_faces_lt6mm"]
        assert np.median(np.abs(left_mm - right_mm)) == pytest.approx(bilat["dist3d_abs_diff_median_mm"], abs=0.1)
        assert np.corrcoef(left_mm, right_mm)[0, 1] == pytest.approx(bilat["dist3d_corr"], abs=1e-4)
        assert bilat["dist3d_abs_diff_median_mm"] <= 1.0
        assert bilat["dist3d_corr"] >= 0.98
    for side in ("left", "right"):
        assert field.validation["sides"][side]["bone_containment"]["verts_outside_skin_after"] == 0
        soft_c = field.validation["sides"][side]["soft_tissue_containment"]
        assert soft_c["anconeus"]["outside_after"] == 0
        assert soft_c["distal_soft_tissue_outside_after"] == 0
        assert field.validation["leg_sides"][side]["bone_containment"]["verts_outside_skin_after"] == 0
        assert field.validation["leg_sides"][side]["missing_heldout_slices"] == []
        assert segments["toes"][side]["evaluation_kind"] == "skin_derived_proxy"
        assert segments["toes"][side]["missing_slices"] == []
        assert set(segments["ankle"][side]["landmarks_mm"]).isdisjoint({"ankle_medial", "mal_medial"})
        assert "instep_medial" not in segments["foot"][side]["landmarks_mm"]
        assert field.validation["sides"][side]["spot_checks"]["wrist_dorsal"]["low_confidence_pct"] == 100.0
        assert field.validation["sides"][side]["spot_checks"]["elbow_olecranon"]["low_confidence_pct"] == 100.0
        assert field.validation["sides"][side]["spot_checks"]["ulnar_border_forearm"]["low_confidence_pct"] == 100.0
    assert field.validation["torso"]["bone_containment"]["verts_outside_skin_after"] == 0

    # The reference arm records are checked byte-for-byte in the isolation tests.
    distal_arm_sites = ("forearm", "wrist", "hand", "palm", "knuckles", "fingers", "thumb")
    arm_mask = field.mapped & np.isin(site, distal_arm_sites)
    distal_leg_mask = field.mapped & np.isin(site, DISTAL_LEG_GUARD_SITES)
    torso_mask = field.mapped & np.isin(site, TORSO_SITES)
    guarded_scope = arm_mask | distal_leg_mask | torso_mask
    scoped_valid = guarded_scope & field.depth_to_bone_valid
    assert (field.depth_to_bone_m[scoped_valid] > 0.0).all(), "clamped 0.0 mm guarded faces must fall back to d3d > 0"
    limb_acc = (arm_mask | distal_leg_mask) & field.depth_to_bone_valid & ~field.low_confidence
    assert (field.depth_to_bone_m[limb_acc] <= 2.0 * field.dist_to_bone_3d_m[limb_acc] + 1e-4).all()
    guarded = field.nearest_bone_fallback
    assert guarded.any() and guarded_scope[guarded].all()
    for region_mask in (arm_mask, distal_leg_mask, torso_mask):
        assert (guarded & region_mask).any()
    assert np.isnan(field.depth_to_bone_m[guarded]).all()
    assert np.isfinite(field.dist_to_bone_3d_m[guarded]).all()
    for face_id in np.flatnonzero(guarded):
        face = field.face(face_id)
        assert face.nearest_bone_fallback and face.depth_to_bone_m is None
    thumb_acc = (site == "thumb") & arm_mask & field.depth_to_bone_valid & ~field.low_confidence
    assert thumb_acc.any()
    assert float(np.percentile(field.depth_to_bone_m[thumb_acc] * 1000.0, 90)) < 16.0


@pytest.mark.parametrize("scale", [1e-16, 1e200])
def test_plane_section_is_invariant_to_coefficient_scale(scale):
    cyl = _cylinder_mesh(0.0, 100.0, radius=20.0, center_z=0.0)
    normal = np.array([4.0, 0.0, 3.0])
    expected = slice_plane_pts(cyl, normal, 200.0)
    assert len(expected) >= 24
    actual = slice_plane_pts(cyl, scale * normal, scale * 200.0)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_z_and_plane_slicers_and_leg_torso_segment_errors():
    cyl = _cylinder_mesh(0.0, 100.0, radius=20.0, center_y=0.0, center_z=0.0)
    # Rotate cylinder to stand vertically along Z (swap X and Z).
    vert_cyl = TriMesh(cyl.vertices[:, [2, 1, 0]], cyl.faces)
    loops = slice_z_loops(vert_cyl, 50.0)
    assert len(loops) == 1
    assert loops[0]["dx"] == pytest.approx(40.0, abs=1.0)
    assert loops[0]["dy"] == pytest.approx(40.0, abs=1.0)
    all_pts = slice_z_all_pts(vert_cyl, 50.0)
    assert len(all_pts) >= 24
    assert np.allclose(all_pts[:, 2], 50.0, atol=1e-9)
    assert np.allclose(np.hypot(all_pts[:, 0], all_pts[:, 1]), 20.0, atol=0.5)

    plane_pts = slice_plane_pts(vert_cyl, np.array([0.0, 0.0, 1.0]), 50.0)
    assert len(plane_pts) >= 24
    assert np.allclose(plane_pts[:, 2], 50.0, atol=1e-9)

    # Scaled normal satisfies normal · x = offset: (0, 0, 2) · x = 50 => z = 25.
    scaled_z = slice_plane_pts(vert_cyl, np.array([0.0, 0.0, 2.0]), 50.0)
    assert len(scaled_z) >= 24
    assert np.allclose(scaled_z[:, 2], 25.0, atol=1e-9)

    # Nonempty oblique section with a scaled normal (3, 0, 4) · x = 200 matches unit normal.
    oblique_n = np.array([3.0, 0.0, 4.0])
    oblique_pts = slice_plane_pts(vert_cyl, oblique_n, 200.0)
    oblique_unit = slice_plane_pts(vert_cyl, oblique_n / 5.0, 40.0)
    assert len(oblique_pts) >= 24
    assert np.allclose(oblique_pts @ oblique_n, 200.0, atol=1e-9)
    assert np.ptp(oblique_pts[:, 0]) == pytest.approx(40.0, abs=1.0)
    assert np.ptp(oblique_pts[:, 2]) == pytest.approx(30.0, abs=1.0)
    assert np.allclose(oblique_pts, oblique_unit, atol=1e-9)
    with pytest.raises(ValueError, match="non-zero"):
        slice_plane_pts(vert_cyl, np.array([0.0, 0.0, 0.0]), 10.0)

    leg_segs = compute_leg_segment_errors({
        "th50_anterior": 3.0, "th50_posterior": 3.0, "th50_lateral": 3.0, "th50_medial": 3.0,
        "ll50_anterior": 4.0, "ll50_posterior": 6.0, "ll50_lateral": 4.0, "ll50_medial": 6.0,
        "ank25_anterior": 6.0, "ank25_posterior": 2.0, "ank25_lateral": 2.0, "ank25_medial": 2.0,
        "ank50_anterior": 4.0, "ank50_posterior": 2.0, "ank50_lateral": 2.0, "ank50_medial": 4.0,
        "midfoot_dorsal": 5.0, "midfoot_sole": 3.0, "midfoot_lateral": 4.0, "midfoot_medial": 4.0,
        "ball_dorsal": 6.0, "ball_sole": 2.0, "ball_lateral": 4.0, "ball_medial": 4.0,
        "toe1_joint": 4.0, "toe2_joint": 2.0, "toe3_joint": 6.0, "toe4_joint": 4.0, "toe5_joint": 4.0,
    })
    assert leg_segs["thigh"]["mean_mm"] == 3.0
    assert leg_segs["lower_leg"]["mean_mm"] == 5.0
    assert leg_segs["knee"]["low_confidence_threshold_mm"] == 5.0
    assert leg_segs["ankle"]["mean_mm"] == 3.0
    assert leg_segs["foot"]["mean_mm"] == 4.0
    assert leg_segs["toes"]["mean_mm"] == 4.0
    assert leg_segs["toes"]["evaluation_kind"] == "skin_derived_proxy"
    assert leg_segs["toes"]["missing_slices"] == []

    torso_segs = compute_torso_segment_errors({
        "chest_mid_ant_mid": 6.0, "chest_mid_ant_l": 9.0, "chest_mid_ant_r": 9.0,
        "ribs_mid_lat_l": 7.0, "ribs_mid_lat_r": 7.0, "ribs_mid_ant_l": 11.0, "ribs_mid_ant_r": 11.0,
        "chest_mid_post_mid": 2.0, "chest_mid_post_l": 3.0, "chest_mid_post_r": 4.0,
        "ribs_mid_post_mid": 5.0, "ribs_mid_post_l": 2.0, "ribs_mid_post_r": 2.0,
        "ab50_post_mid": 3.0, "ab50_post_l": 3.0, "ab50_post_r": 3.0,
    })
    assert torso_segs["chest"]["max_threshold_mm"] == 8.0
    assert torso_segs["ribs"]["max_threshold_mm"] == 9.0
    assert torso_segs["upper_back"]["max_threshold_mm"] == 3.0
    assert torso_segs["lower_back"]["max_threshold_mm"] == 3.0

    # Empty vein mesh cleanly clears FLAG_SUPERFICIAL_VEIN_VALID instead of failing.
    top = parse_obj_text("v 0 0 0\nv 10 0 0\nv 0 10 0\nf 1 2 3")
    skin = TriMesh(np.vstack([top.vertices, top.vertices - [0, 0, 50.0]]), np.array([[0, 1, 2], [5, 4, 3]]))
    bone = top.copy_with_vertices(top.vertices - [0, 0, 12.0])
    empty = TriMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
    _, _, d_vein, backing, flags, _ = bake_arm_surface_fields(
        skin, np.array([0]), np.array(["sternum"]), bone, empty, empty, empty, torso_segs,
        bone_samples=10, vein_samples=10,
    )
    assert np.isnan(d_vein[0])
    assert backing[0] == BACKING_CODE["bone"]
    assert not bool(flags[0] & FLAG_SUPERFICIAL_VEIN_VALID)


def _synthetic_leg_landmarks():
    rng = np.random.default_rng(7)
    keys = set(LEG_FIT_ALL) | set(LEG_SKIN_HELDOUT_ALL)
    for tag in ("th00", "knee", "ankle", "mal", "ank25", "ank50"):
        for dn in ("center", "anterior", "posterior", "lateral", "medial"):
            keys.add(f"{tag}_{dn}")
    bp_meta = {"sign": 1.0, "z_sole": -80.0, "z_malleoli": -20.0, "z_ankle": 60.0, "z_knee": 350.0, "foot_yaw": 0.2}
    soma_meta = {"sign": 1.0, "z_sole": -1020.0, "z_malleoli": -950.0, "z_ankle": -880.0, "z_knee": -540.0, "foot_yaw": -0.1}
    z_map = {
        "hip": 780.0, "th00": 680.0, "th25": 600.0, "th50": 515.0, "th75": 430.0, "knee": 350.0,
        "ll25": 275.0, "ll50": 205.0, "ll75": 130.0, "ankle": 60.0, "ank50": 20.0, "ank25": 0.0, "mal": -20.0,
        "heel": -55.0, "instep": -45.0, "midfoot": -50.0, "ball": -60.0, "forefoot": -65.0, "toe": -70.0,
    }
    y_map = {"heel": 20.0, "instep": -40.0, "midfoot": -70.0, "ball": -105.0, "forefoot": -130.0, "toe": -175.0}
    off_map = {
        "center": (0, 0, 0), "anterior": (0, -45, 0), "posterior": (0, 45, 0), "lateral": (45, 0, 0),
        "medial": (-45, 0, 0), "dorsal": (0, 0, 28), "sole": (0, 0, -18),
        "tip": (0, -15, 0), "medial_tip": (-25, 0, 0), "lateral_tip": (25, 0, 0),
    }
    bp_lm, soma_lm = {}, {}
    for k in sorted(keys):
        prefix, suffix = k.split("_", 1)
        p_bp = np.array([100.0, y_map.get(prefix, 0.0), z_map[prefix]], dtype=np.float64) + off_map[suffix]
        p_bp = p_bp + rng.normal(0.0, 1.5, 3)
        p_so = p_bp * np.array([0.95, 0.92, 1.05]) + np.array([5.0, -10.0, -940.0]) + rng.normal(0.0, 1.0, 3)
        bp_lm[k], soma_lm[k] = p_bp, p_so
    probe = np.array([
        [135.0, -25.0, 515.0],
        [130.0, -20.0, 205.0],
        [130.0, -20.0, 20.0],
        [125.0, -70.0, -50.0],
    ])
    return bp_lm, soma_lm, bp_meta, soma_meta, probe


def _synthetic_torso_landmarks():
    rng = np.random.default_rng(11)
    bp_lv = {"z_pelvis": 850.0, "z_waist": 1000.0, "z_chest": 1200.0, "z_neck": 1400.0}
    soma_lv = {"z_pelvis": -100.0, "z_waist": 60.0, "z_chest": 265.0, "z_neck": 470.0}
    z_tags = {
        "pelvis": 850.0, "ab50": 925.0, "waist": 1000.0, "ribs_lo": 1060.0, "ribs_mid": 1124.0,
        "chest_lo": 1200.0, "chest_mid": 1268.0, "chest_hi": 1332.0, "collar": 1372.0,
    }
    offsets = {
        "center": (0, 0, 0), "ant_mid": (0, -110, 0), "post_mid": (0, 110, 0),
        "ant_l": (70, -100, 0), "ant_r": (-70, -100, 0), "post_l": (70, 100, 0),
        "post_r": (-70, 100, 0), "lat_l": (150, 0, 0), "lat_r": (-150, 0, 0),
    }
    bp_lm, soma_lm = {}, {}
    for tag, z0 in z_tags.items():
        for suffix, off in offsets.items():
            p_bp = np.array([off[0], off[1], z0], dtype=np.float64) + rng.normal(0.0, 1.5, 3)
            p_so = p_bp * np.array([0.96, 0.94, 1.03]) + np.array([0.0, -5.0, -975.0]) + rng.normal(0.0, 1.0, 3)
            bp_lm[f"{tag}_{suffix}"] = p_bp
            soma_lm[f"{tag}_{suffix}"] = p_so
    probe = np.array([[60.0, -90.0, 1268.0], [120.0, -20.0, 1124.0], [-50.0, 95.0, 925.0]])
    return bp_lm, soma_lm, bp_lv, soma_lv, probe


def _leg_fit_outputs(bp_lm, soma_lm, bp_meta, soma_meta, probe, **fit_kwargs):
    fr, tps_eval, _ = fit_leg_warp(bp_lm, soma_lm, bp_meta, soma_meta, **fit_kwargs)
    s1 = stage1_leg_warp_pts(probe, fr)
    s2 = tps_eval(s1)
    return s1, s2


def _torso_fit_outputs(bp_lm, soma_lm, bp_lv, soma_lv, probe, **fit_kwargs):
    tps, _ = fit_torso_warp(bp_lm, soma_lm, bp_lv, soma_lv, **fit_kwargs)
    s1 = stage1_torso_warp(probe, bp_lm, soma_lm, bp_lv, soma_lv)
    s2 = tps(s1)
    return s1, s2


def test_leg_and_torso_holdouts_are_independent_of_both_fit_stages():
    """Perturbing any held-out target by 10 mm must leave Stage 1 and Stage 2 bit-identical."""
    bp_lm, soma_lm, bp_meta, soma_meta, probe = _synthetic_leg_landmarks()
    leg_fit_sections = {k.split("_", 1)[0] for k in LEG_FIT_ALL} | {"th00", "knee", "ankle", "mal"}
    leg_ho_sections = {k.split("_", 1)[0] for k in LEG_SKIN_HELDOUT_ALL}
    assert leg_fit_sections.isdisjoint(leg_ho_sections)

    s1_base, s2_base = _leg_fit_outputs(bp_lm, soma_lm, bp_meta, soma_meta, probe)
    for k in LEG_SKIN_HELDOUT_ALL:
        pert = dict(soma_lm)
        pert[k] = soma_lm[k] + np.array([10.0, -6.0, 4.0])
        s1_p, s2_p = _leg_fit_outputs(bp_lm, pert, bp_meta, soma_meta, probe)
        np.testing.assert_array_equal(s1_p, s1_base, err_msg=f"leg Stage 1 changed for holdout {k}")
        np.testing.assert_array_equal(s2_p, s2_base, err_msg=f"leg Stage 2 changed for holdout {k}")

    bp_t, soma_t, bp_lv, soma_lv, probe_t = _synthetic_torso_landmarks()
    torso_ho_sections = {
        k.rsplit("_", 2)[0] if k.endswith(("_mid", "_l", "_r")) else k.split("_", 1)[0]
        for k in TORSO_HELDOUT_ALL
    }
    assert set(TORSO_FIT_TAGS).isdisjoint(torso_ho_sections)

    t1_base, t2_base = _torso_fit_outputs(bp_t, soma_t, bp_lv, soma_lv, probe_t)
    for k in TORSO_HELDOUT_ALL:
        pert = dict(soma_t)
        pert[k] = soma_t[k] + np.array([10.0, -6.0, 4.0])
        t1_p, t2_p = _torso_fit_outputs(bp_t, pert, bp_lv, soma_lv, probe_t)
        np.testing.assert_array_equal(t1_p, t1_base, err_msg=f"torso Stage 1 changed for holdout {k}")
        np.testing.assert_array_equal(t2_p, t2_base, err_msg=f"torso Stage 2 changed for holdout {k}")


def test_inserting_heldout_point_into_stage2_fit_fails():
    """Inserting a held-out point into Stage 2 is rejected by the guard and caught by perturbation."""
    bp_lm, soma_lm, bp_meta, soma_meta, probe = _synthetic_leg_landmarks()
    leaked_thigh = (*LEG_FIT_THIGH, "th50_anterior")
    with pytest.raises(ValueError, match="th50_anterior"):
        fit_leg_warp(bp_lm, soma_lm, bp_meta, soma_meta, fit_thigh=leaked_thigh)
    s1_base, s2_base = _leg_fit_outputs(
        bp_lm, soma_lm, bp_meta, soma_meta, probe, fit_thigh=leaked_thigh, check_disjoint=False
    )
    pert = dict(soma_lm)
    pert["th50_anterior"] = soma_lm["th50_anterior"] + np.array([10.0, 0.0, 0.0])
    s1_p, s2_p = _leg_fit_outputs(
        bp_lm, pert, bp_meta, soma_meta, probe, fit_thigh=leaked_thigh, check_disjoint=False
    )
    np.testing.assert_array_equal(s1_p, s1_base)
    assert not np.allclose(s2_p, s2_base, atol=1e-6)

    bp_t, soma_t, bp_lv, soma_lv, probe_t = _synthetic_torso_landmarks()
    leaked_torso = (*TORSO_FIT_LANDMARKS, "chest_mid_ant_mid")
    with pytest.raises(ValueError, match="chest_mid_ant_mid"):
        fit_torso_warp(bp_t, soma_t, bp_lv, soma_lv, fit_keys=leaked_torso)
    t1_base, t2_base = _torso_fit_outputs(
        bp_t, soma_t, bp_lv, soma_lv, probe_t, fit_keys=leaked_torso, check_disjoint=False
    )
    pert_t = dict(soma_t)
    pert_t["chest_mid_ant_mid"] = soma_t["chest_mid_ant_mid"] + np.array([10.0, 0.0, 0.0])
    t1_p, t2_p = _torso_fit_outputs(
        bp_t, pert_t, bp_lv, soma_lv, probe_t, fit_keys=leaked_torso, check_disjoint=False
    )
    np.testing.assert_array_equal(t1_p, t1_base)
    assert not np.allclose(t2_p, t2_base, atol=1e-6)


def test_toe_missing_slice_is_reported_explicitly_never_interpolated():
    """Missing interior toe Y-slices return None and surface in missing_slices instead of interpolating."""
    mt = _cylinder_mesh(0.0, 40.0, radius=4.0, center_y=0.0, center_z=0.0)
    pp = _cylinder_mesh(40.0, 65.0, radius=3.5, center_y=0.0, center_z=0.0)
    dp = _cylinder_mesh(65.0, 80.0, radius=3.0, center_y=0.0, center_z=0.0)
    # Orient bones along -Y (foot forward direction).
    bones = {
        "mt1": TriMesh(mt.vertices[:, [1, 0, 2]] * np.array([1.0, -1.0, 1.0]), mt.faces),
        "pp1": TriMesh(pp.vertices[:, [1, 0, 2]] * np.array([1.0, -1.0, 1.0]), pp.faces),
        "dp1": TriMesh(dp.vertices[:, [1, 0, 2]] * np.array([1.0, -1.0, 1.0]), dp.faces),
    }
    # Expected yj for toe1 (frac=0.50 between web_y+12=-38 and tip_y=-80) is -59.
    toe_with_slice = {
        "web": np.array([0.0, -50.0, 0.0]),
        "tip": np.array([0.0, -80.0, 0.0]),
        "trk": {-59: {"cx": 0.0, "cz": 0.0}},
    }
    _, err_present, _, _ = _articulate_one_toe("toe1", ("mt1", "pp1", "dp1"), bones, toe_with_slice)
    assert err_present is not None

    toe_missing_slice = {"web": toe_with_slice["web"], "tip": toe_with_slice["tip"], "trk": {}}
    _, err_missing, _, _ = _articulate_one_toe("toe1", ("mt1", "pp1", "dp1"), bones, toe_missing_slice)
    assert err_missing is None

    segs = compute_leg_segment_errors(
        {"toe1_joint": 3.0, "toe2_joint": 5.0},
        missing_slices=("toe3_joint", "toe4_joint", "toe5_joint"),
    )
    assert segs["toes"]["evaluation_kind"] == "skin_derived_proxy"
    assert segs["toes"]["n_heldout"] == 2
    assert segs["toes"]["mean_mm"] == 4.0
    assert segs["toes"]["missing_slices"] == ["toe3_joint", "toe4_joint", "toe5_joint"]


@pytest.mark.parametrize(("face_id", "expected"), [
    (24433, "muscle"),  # Right ua50_front: muscle at 27.2 mm, humerus at 41.3 mm.
    (25652, "bone"),    # Right olecranon: first bone hit is the dorsal proximal ulna.
    (7924, "bone"),     # Corresponding left olecranon face.
    (25653, "muscle"),  # Adjacent posterior elbow face outside the olecranon footprint.
    (5793, "muscle"),   # Left shoulder_cap: deltoid at 3.5 mm with opposing torso skin at 206 mm.
    (16248, "bone"),    # Left fingertip: distal phalanx at 4.9 mm with opposing skin down the arm.
    (11559, "bone"),    # Left shin: tibia at 8.2 mm.
    (10152, "muscle"),  # Left calf: gastrocnemius/soleus over deep tibia.
    (11909, "tendon"),  # Left achilles: calcaneal tendon.
    (26688, "muscle"),  # Right thigh: quadriceps/hamstring muscle over deep femur.
    (6161, "muscle"),   # Left pec: pectoralis major.
    (6111, "muscle"),   # Upper back: trapezius/scapular musculature.
    (22839, "bone"),    # Sternum: bone at 6.1 mm (low_confidence).
])
def test_committed_backing_at_registered_landmarks(face_id, expected):
    face = load_anatomy_field(default_anatomy_manifest(REPO)).face(face_id)
    assert face.backing_class_valid and face.backing_class == expected


def test_grazing_ray_and_clamped_zero_fall_back_to_d3d_and_flag_low_confidence():
    """Grazing rays (ray > 2 * d3d) and clamped 0.0 mm protrusions use d3d and set low_confidence."""
    # Four skin patches facing +Z (inward ray along -Z) with opposing skin at z = -80 mm:
    #   face 0 at x=0:  clean direct bone at z = -10 mm (ray = 10, d3d = 10 -> untouched)
    #   face 1 at x=40: grazing ray misses adjacent bone 5 mm laterally and hits far bone at z = -40 mm
    #   face 2 at x=80: protruding bone crosses skin (clamped 0.0 mm), nearest bone surface ~1 mm away
    #   face 3 at x=120: ray miss (no bone along ray -> stays NaN/inf with interosseous_gap)
    def _patch(x0: float, z: float) -> np.ndarray:
        return np.array([[x0, 0.0, z], [x0 + 4.0, 0.0, z], [x0, 4.0, z]], dtype=np.float64)

    skin_v = np.vstack([
        _patch(0.0, 0.0), _patch(40.0, 0.0), _patch(80.0, 0.0), _patch(120.0, 0.0),
        _patch(0.0, -80.0), _patch(40.0, -80.0), _patch(80.0, -80.0), _patch(120.0, -80.0),
    ])
    skin_f = np.array([
        [0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11],
        [14, 13, 12], [17, 16, 15], [20, 19, 18], [23, 22, 21],
    ], dtype=np.int32)
    skin = TriMesh(skin_v, skin_f)

    # Bones:
    # - direct plate under face 0 at z = -10
    # - lateral plate near face 1 at x in [45, 49], z = -2 (d3d ~ 4.2 mm from face 1 centroid (41.33, 1.33, 0))
    # - far plate under face 1 at z = -40 (ray = 40 > 2 * 4.2)
    # - protruding plate slightly outside face 2 at z = +0.8 (protruding -> clamped 0.0, d3d ~ 0.8 mm)
    bone_v = np.vstack([
        _patch(0.0, -10.0),
        _patch(45.0, -2.0),
        _patch(40.0, -40.0),
        _patch(80.0, 0.8),
    ])
    bone_f = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], dtype=np.int32)
    bone = TriMesh(bone_v, bone_f)
    empty = TriMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
    seg_err = {"digits": {"low_confidence_threshold_mm": 0.5}}

    fids = np.array([0, 1, 2, 3])
    sites = np.array(["thumb", "thumb", "thumb", "thumb"])
    d_bone, d_3d, _, backing, flags, prot = bake_arm_surface_fields(
        skin, fids, sites, bone, empty, empty, empty, seg_err,
        bone_samples=4000, vein_samples=10,
    )
    # Face 0: clean hit, not flagged low_confidence.
    assert d_bone[0] == pytest.approx(10.0, abs=0.1)
    assert bool(flags[0] & FLAG_DEPTH_TO_BONE_VALID)
    assert not bool(flags[0] & FLAG_LOW_CONFIDENCE)

    # Face 1: grazing ray (40 mm > 2 * d3d ~ 4.2 mm) has only a 3D prior and is flagged low_confidence.
    assert d_3d[1] < 8.0
    assert not np.isfinite(d_bone[1])
    assert not bool(flags[1] & FLAG_DEPTH_TO_BONE_VALID)
    assert bool(flags[1] & FLAG_LOW_CONFIDENCE)
    assert not bool(flags[1] & FLAG_INTEROSSEOUS_GAP)

    # Face 2: protruding/clamped-zero falls back to d3d (> 0), keeps protrusion flag, sets low_confidence.
    assert prot[2]
    assert not np.isfinite(d_bone[2])
    assert d_3d[2] > 0.5
    assert not bool(flags[2] & FLAG_INTEROSSEOUS_GAP)
    assert bool(flags[2] & FLAG_BONE_PROTRUSION_CLAMPED)
    assert not bool(flags[2] & FLAG_DEPTH_TO_BONE_VALID)
    assert bool(flags[2] & FLAG_LOW_CONFIDENCE)
    assert backing[2] == BACKING_CODE["bone"]

    # Face 3: ray miss stays inf with interosseous_gap.
    assert not np.isfinite(d_bone[3])
    assert bool(flags[3] & FLAG_INTEROSSEOUS_GAP)
    assert not bool(flags[3] & FLAG_DEPTH_TO_BONE_VALID)

    # Opt-out (used for legs/torso isolation) preserves raw ray and 0.0 clamp.
    d_raw, _, _, _, flags_raw, _ = bake_arm_surface_fields(
        skin, fids, sites, bone, empty, empty, empty, seg_err,
        bone_samples=4000, vein_samples=10, grazing_ray_guard=False,
    )
    assert d_raw[1] == pytest.approx(40.0, abs=0.1)
    assert not bool(flags_raw[1] & FLAG_LOW_CONFIDENCE)
    assert d_raw[2] == 0.0


def test_map_arm_1a_pronates_radius_about_stationary_ulna():
    """Stage 1a pronates the radius 90 deg about the stationary ulna without twisting the ulna."""
    eye = np.eye(3, dtype=np.float64)
    fr = {
        "sign": 1.0,
        "s_bp_env": np.array([0.0, 0.0, 0.0]),
        "e_bp_env": np.array([250.0, 0.0, 0.0]),
        "b_ua_bp": eye,
        "l_ua_bp": 250.0,
        "b_fa_bp": eye,
        "l_fa_bp": 200.0,
        "s_s": np.array([200.0, 0.0, 400.0]),
        "e_s": np.array([450.0, 0.0, 400.0]),
        "b_ua_s": eye,
        "b_fa_s": eye,
        "l_fa_s": 200.0,
        "scale_ua": 1.0,
        "scale_fa": 1.0,
        "s_sh_d": 1.0,
        "s_sh_r": 1.0,
        "s_el_d": 1.0,
        "s_el_r": 1.0,
        "s_wr_d": 1.0,
        "s_wr_r": 1.0,
        "s_wr_d_pron": 1.0,
        "s_wr_r_pron": 1.0,
        "uln_p_dr": np.array([0.0, -15.0]),
        "uln_d_dr": np.array([0.0, -15.0]),
        "wr_mid_dr": np.array([-15.0, -15.0]),
        "phi_wr": 0.0,
    }
    # At the wrist (s = 1.0, x = 450 in raw BP3D):
    # - ulna center is at (d=0, r=-15), ulna posterior border is at (d=+5, r=-15)
    # - radius center is at (d=0, r=+15), i.e., +30 mm radial from the ulna
    ulna_pts = np.array([[450.0, 0.0, -15.0], [450.0, 5.0, -15.0]])
    rad_pts = np.array([[450.0, 0.0, 15.0]])
    ulna_out = _map_arm_1a(ulna_pts, fr, stationary_ulna=True)
    rad_out = _map_arm_1a(rad_pts, fr, stationary_ulna=False)

    # Ulna's posterior border vector stays purely along +d (+Y): zero pronation twist!
    ulna_post_vec = ulna_out[1] - ulna_out[0]
    np.testing.assert_allclose(ulna_post_vec, [0.0, 5.0, 0.0], atol=1e-9)

    # Radius orbits +90 deg around the stationary ulna: (0, +30) -> (-30, 0),
    # landing on the radial (-Y) side opposite the ulnar (+Y) ulna after recentering.
    np.testing.assert_allclose(ulna_out[0], [650.0, 15.0, 400.0], atol=1e-9)
    np.testing.assert_allclose(rad_out[0], [650.0, -15.0, 400.0], atol=1e-9)


def test_contain_soft_tissue_pushes_anconeus_and_posterior_muscles_inside_skin():
    """Soft-tissue containment keeps anconeus and posterior forearm muscles inside SOMA skin."""
    skin = _cylinder_mesh(400.0, 560.0, radius=25.0, center_y=0.0, center_z=400.0, n_theta=28, n_x=10)
    _, fnrm, _ = face_geometry(skin)
    s_pts, s_fids = sample_surface_points(skin, 6000, seed=42)
    skin_pts = np.vstack([skin.vertices, s_pts])
    skin_nrm = np.vstack([vertex_normals(skin), fnrm[s_fids]])
    skin_tree = cKDTree(skin_pts)

    # Anconeus-like muscle protruding +8 mm posteriorly (+Y) near elbow/proximal forearm.
    anc = _cylinder_mesh(440.0, 490.0, radius=6.0, center_y=27.0, center_z=400.0, n_theta=16, n_x=4)
    anc_c, anc_st = contain_soft_tissue_inside_skin(
        anc, skin_tree, skin_pts, skin_nrm, min_clearance_mm=1.0, full_mesh=True,
    )
    assert anc_st["outside_before"] > 0
    assert anc_st["outside_after"] == 0
    assert anc_st["min_depth_after_mm"] >= 0.9

    # Posterior forearm muscle spanning x=[410, 540] with protrusion both proximally and distally;
    # restricting to x >= 445 leaves proximal (upper-arm) vertices strictly untouched.
    post_m = _cylinder_mesh(410.0, 540.0, radius=5.0, center_y=26.0, center_z=400.0, n_theta=16, n_x=10)
    post_c, post_st = contain_soft_tissue_inside_skin(
        post_m, skin_tree, skin_pts, skin_nrm,
        min_clearance_mm=1.0, full_mesh=False, x_min_abs=445.0, sign=1.0, ny_thresh=0.25,
    )
    assert post_st["outside_before"] > 0
    assert post_st["outside_after"] == 0
    prox = post_m.vertices[:, 0] <= 434.0
    np.testing.assert_array_equal(post_c.vertices[prox], post_m.vertices[prox])


def test_proximal_arm_records_match_pre_pronation_bake():
    manifest = default_anatomy_manifest(REPO)
    regions = json.loads((manifest.parent.parent / "mhr-soma-v1.regions.json").read_bytes())
    records = np.frombuffer(manifest.with_suffix(".bin").read_bytes(), dtype="V10")
    proximal = {"shoulder_cap", "bicep", "tricep", "elbow", "elbow_ditch"}
    mask = [code >= 0 and regions["sites"][code // 4] in proximal for code in regions["faces"]]
    # Project the pre-pronation field onto the retained arm domain. The 61
    # axillary faces previously labelled shoulder or tricep are now ungraded.
    assert sum(mask) == 1_648
    assert hashlib.sha256(records[mask].tobytes()).hexdigest() == "7881a9ed9f76f15845d77bbab94baa112454de7dcf910d523d6fcb6c8d5e2512"


def test_original_protruding_cohort_stays_in_correction_across_zone_boundary():
    # On an oblique skin plane, smoothing moves the protruding vertex past
    # the x cutoff before it reaches the interior. Its two neighbors start inside.
    normal = np.array([0.8, 0.6, 0.0])
    points = np.array([[0.0, 0.0, 0.0]])
    verts = np.array([[0.1, 4.0, 0.0], [-0.1, -1.0, 1.0], [-0.1, -1.0, -1.0]])
    mesh = TriMesh(verts, np.array([[0, 1, 2]]))
    cohort = (verts[:, 0] >= 0) & (verts @ normal > 0)
    assert cohort.tolist() == [True, False, False]
    corrected, stats = contain_soft_tissue_inside_skin(
        mesh, cKDTree(points), points, normal[None, :], x_min_abs=0,
    )
    assert (corrected.vertices[cohort] @ normal < 0).all()
    assert stats["outside_before"] == 1 and stats["outside_after"] == 0


def test_authored_nerve_corridor_width_grows_from_landmarks_and_flags_low_confidence():
    """Corridor half-width grows with arc distance from bone landmarks and flags faces inside width."""
    skin = _cylinder_mesh(500.0, 680.0, radius=30.0, center_y=0.0, center_z=400.0, n_theta=32, n_x=12)
    _, fnrm, _ = face_geometry(skin)
    s_pts, s_fids = sample_surface_points(skin, 6000, seed=42)
    skin_pts = np.vstack([skin.vertices, s_pts])
    skin_nrm = np.vstack([vertex_normals(skin), fnrm[s_fids]])
    skin_tree = cKDTree(skin_pts)

    # Waypoint 0 is a shaft emergence (non-anchor) 100 mm proximal to landmark anchor waypoint 1.
    wp_emerge = CorridorWaypoint(
        name="shaft_emergence",
        point_mm=np.array([540.0, 0.0, 428.0]),
        is_landmark_anchor=False,
        bone="radius",
        element_id="FJ3277",
        segment="forearm",
        bone_point_mm=np.array([540.0, 0.0, 410.0]),
        anatomical_basis="Synthetic proximal fascial emergence",
    )
    wp_anchor = CorridorWaypoint(
        name="styloid_anchor",
        point_mm=np.array([640.0, 0.0, 428.0]),
        is_landmark_anchor=True,
        bone="radius",
        element_id="FJ3277",
        segment="wrist",
        bone_point_mm=np.array([640.0, 0.0, 410.0]),
        anatomical_basis="Synthetic bony styloid landmark",
    )
    seg_errors = {
        "forearm": {"low_confidence_threshold_mm": 5.0},
        "wrist": {"low_confidence_threshold_mm": 5.0},
    }
    corridor = _build_corridor(
        corridor_id="left_synth_nerve",
        nerve="synthetic cutaneous nerve",
        latin_name="Nervus syntheticus",
        side="left",
        region="arm",
        covered_sites=DISTAL_ARM_NERVE_SITES,
        citation_keys=("grays_42_upper",),
        anatomical_landmark_half_width_mm=6.0,
        width_growth_per_mm=0.10,
        branch_defs=(("main", (wp_emerge, wp_anchor)),),
        seg_errors=seg_errors,
        side_skin_tree=skin_tree,
        side_skin_pts=skin_pts,
        side_skin_normals=skin_nrm,
    )
    br = corridor.branches[0]
    # At the landmark anchor: d_lm = 0 -> half_width = 6.0 + 5.0 = 11.0 mm.
    assert br.sampled_landmark_dist_mm[-1] == pytest.approx(0.0, abs=1e-9)
    assert br.sampled_half_width_mm[-1] == pytest.approx(11.0, abs=1e-6)
    # 100 mm away at shaft emergence: half_width = 11.0 + 0.10 * 100 = 21.0 mm.
    assert br.sampled_landmark_dist_mm[0] == pytest.approx(100.0, abs=1.0)
    assert br.sampled_half_width_mm[0] == pytest.approx(21.0, abs=0.2)
    assert corridor.max_half_width_mm > corridor.min_half_width_mm

    # Probe points:
    #   0: 15 mm from anchor (outside 11 mm width -> NOT within_width)
    #   1: 15 mm from emergence (inside 21 mm width -> within_width!)
    #   2: 8 mm from anchor (inside 11 mm width -> within_width!)
    #   3: 30 mm from emergence (outside 21 mm width -> NOT within_width)
    probes = np.array([
        [640.0, 15.0, 428.0],
        [540.0, 15.0, 428.0],
        [640.0, 8.0, 428.0],
        [540.0, 30.0, 428.0],
    ])
    res = evaluate_corridors_on_points(probes, (corridor,))
    assert res.within_width.tolist() == [False, True, True, False]

    flags = assign_face_flags(
        np.array(["wrist", "forearm", "wrist", "forearm"]),
        np.array([[0.0, 0.0, -1.0]] * 4),
        np.array([20.0, 20.0, 20.0, 20.0]),
        np.array([20.0, 20.0, 20.0, 20.0]),
        np.array([20.0, 20.0, 20.0, 20.0]),
        np.array([BACKING_CODE["muscle"]] * 4, dtype=np.uint8),
        np.zeros(4, dtype=bool),
        seg_errors,
        d_nerve_mm=res.dist_mm,
    )
    assert ((flags & FLAG_CUTANEOUS_NERVE_VALID) != 0).all()
    # Bone/registration low_confidence remains independent of cutaneous nerve corridor width.
    assert ((flags & FLAG_LOW_CONFIDENCE) != 0).tolist() == [False, False, False, False]


@pytest.fixture
def tapered_corridor():
    # Segment along x in [0, 10] with half-width tapering linearly from 10.0 mm to 14.0 mm (slope k = 0.4).
    # Probe at (x=0, y=10.5, z=0): closest point is t=0 (d=10.5 > w(0)=10.0),
    # while at t=0.45 (x=4.5): d = hypot(4.5, 10.5) = 11.4237 < w(0.45) = 11.8 mm!
    wp0 = CorridorWaypoint(
        name="narrow_end", point_mm=np.array([0.0, 0.0, 0.0]), is_landmark_anchor=True,
        bone="fibula", element_id="FJ1", segment="ankle",
        bone_point_mm=np.array([0.0, 0.0, 0.0]), anatomical_basis="synthetic narrow end",
    )
    wp1 = CorridorWaypoint(
        name="wide_end", point_mm=np.array([10.0, 0.0, 0.0]), is_landmark_anchor=False,
        bone="fibula", element_id="FJ1", segment="ankle",
        bone_point_mm=np.array([10.0, 0.0, 0.0]), anatomical_basis="synthetic wide end",
    )
    br = CorridorBranch(
        name="taper",
        waypoints=(wp0, wp1),
        waypoint_sample_indices=(0, 1),
        sampled_points_mm=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        sampled_arc_mm=np.array([0.0, 10.0]),
        sampled_landmark_dist_mm=np.array([0.0, 10.0]),
        sampled_reg_error_mm=np.array([0.0, 0.0]),
        sampled_half_width_mm=np.array([10.0, 14.0]),
    )
    return NerveCorridor(
        id="left_synth_taper", nerve="synthetic", latin_name="Nervus synth", side="left", region="leg",
        covered_sites=LOWER_LEG_NERVE_SITES, citations=(), anatomical_landmark_half_width_mm=10.0,
        width_growth_per_mm=0.4, branches=(br,),
    )


def test_tapered_corridor_width_contains_wider_non_closest_point(tapered_corridor):
    # Probe 0 is inside the tapered cone even though d_closest (10.5) > w_closest (10.0).
    # Probe 1 at y=11.0 lies outside for all t in [0, 1] (min(d - w) > 0: h*sqrt(1-k^2) = 10.08 > 10.0).
    probes = np.array([[0.0, 10.5, 0.0], [0.0, 11.0, 0.0]])
    res = evaluate_corridors_on_points(probes, (tapered_corridor,))
    assert res.within_width.tolist() == [True, False]

    # Left Achilles face 11510 misses at the closest point of every segment,
    # even after rounding, but falls inside the widening sural corridor.
    field = load_anatomy_field(default_anatomy_manifest(REPO))
    witness = field.face(11510)
    assert witness.cutaneous_nerve_valid
    assert witness.cutaneous_nerve_low_confidence
    assert not witness.low_confidence


def test_interior_rounding_witness(tapered_corridor):
    # At t=0.476 only the rounded distance fits. The closest point (t=0)
    # and the continuous clearance minimum (t=0.47833...) both round too high.
    distance = np.hypot(4.76, 10.96)
    assert np.rint(distance * 10) / 10 < 11.904 < distance
    result = evaluate_corridors_on_points([[0, 10.96, 0]], (tapered_corridor,))
    assert result.within_width.item()


@pytest.mark.parametrize("near_width,far_width,distance,expected", [
    (1.01, 1.01, 1.05, True),  # tie rounds down to even 1.0
    (1.11, 1.11, 1.15, False),  # tie rounds up to even 1.2
    (1.0, 1.1, 1.05, False),  # endpoint rounds to its exact width, interior is too far
])
def test_rounded_width_boundary(tapered_corridor, near_width, far_width, distance, expected):
    branch = replace(tapered_corridor.branches[0], sampled_half_width_mm=np.array([near_width, far_width]))
    # Offset along the line so distance strictly increases away from the near end.
    result = evaluate_corridors_on_points([[-distance, 0, 0]], (replace(tapered_corridor, branches=(branch,)),))
    assert result.within_width.item() == expected


@pytest.mark.parametrize("reverse", [False, True])
def test_just_subunit_slope_has_an_interior_minimum(tapered_corridor, reverse):
    # The raw distance fits only in the interior. Every distance rounds up to
    # 0.1 mm, beyond even the wide end, so rounding cannot mask an early switch.
    slope = 1 - 5e-10
    height = 0.07 * np.sqrt(1 - slope**2) / slope
    width = np.hypot(0.07, height) - 0.01 * slope + 1e-13
    points = np.array([[0, 0, 0], [0.02, 0, 0]])
    widths = np.array([width, width + 0.02 * slope])
    if reverse:
        points, widths = points[::-1], widths[::-1]
    branch = replace(tapered_corridor.branches[0], sampled_points_mm=points, sampled_half_width_mm=widths)
    result = evaluate_corridors_on_points([[-0.06, height, 0]], (replace(tapered_corridor, branches=(branch,)),))
    assert result.within_width.item()


def _reference_segment_mask(points, a, b, wa, wb):
    """Test the raw taper by a quadratic, then intersect rounding balls with the line."""
    axis = b - a
    delta = points - a
    length2 = axis @ axis
    dw = wb - wa
    proj = delta @ axis
    dist2 = np.einsum("ij,ij->i", delta, delta)

    def inside_taper(radius):
        # |delta - t*axis|² - (radius + t*dw)² is quadratic on [0,1].
        curvature = length2 - dw**2
        linear = proj + radius * dw
        constant = dist2 - radius**2
        if curvature <= 0:
            return np.minimum(constant, constant - 2 * linear + curvature) < 0
        t = np.clip(linear / curvature, 0, 1)
        return (curvature * t - 2 * linear) * t + constant < 0

    inside = inside_taper(wa)
    # Rounding saves at most 0.05 mm. A full grid step gives a loose exclusion.
    for i in np.flatnonzero(~inside & inside_taper(wa + 0.1)):
        if length2 == 0:
            inside[i] = np.rint(np.sqrt(dist2[i]) * 10) / 10 < max(wa, wb)
            continue
        line_t = proj[i] / length2
        normal = delta[i] - line_t * axis
        height2 = normal @ normal
        closest_t = np.clip(line_t, 0, 1)
        closest_distance = np.linalg.norm(delta[i] - closest_t * axis)
        for n in range(int(np.floor(min(wa, wb) * 10)) - 1, int(np.ceil(max(wa, wb) * 10)) + 1):
            radius = (n + 0.5) / 10
            if closest_distance > radius or (closest_distance == radius and n % 2):
                continue
            span = np.sqrt(max(0.0, radius**2 - height2) / length2)
            widest_t = min(1, line_t + span) if dw >= 0 else max(0, line_t - span)
            if n / 10 < wa + widest_t * dw:
                inside[i] = True
                break
    return inside


def _assert_sural_witness_misses_closest_points(point, corridors):
    # The taper witness must distinguish the full envelope from checking
    # just the closest point on each segment, including after quantization.
    for corridor in corridors:
        for branch in corridor.branches:
            start = branch.sampled_points_mm[:-1]
            axis = np.diff(branch.sampled_points_mm, axis=0)
            width = branch.sampled_half_width_mm
            length2 = (axis * axis).sum(axis=1)
            # A zero-length segment can still contain the point at its wider end.
            t = (width[1:] > width[:-1]).astype(float)
            np.divide(((point - start) * axis).sum(axis=1), length2, out=t, where=length2 > 0)
            t = np.clip(t, 0, 1)
            distance = np.linalg.norm(point - (start + t[:, None] * axis), axis=1)
            closest_width = width[:-1] + t * np.diff(width)
            assert (np.minimum(distance, np.rint(distance * 10) / 10) >= closest_width).all(), branch.name


@pytest.mark.slow
def test_all_face_nerve_bits_against_corridor_geometry(monkeypatch, tmp_path):
    cache = Path.home() / ".cache/tatbot/bodyparts3d" / builder.BP3D_ARCHIVE_FILENAME
    archive = Path(os.environ.get("TATBOT_BP3D_ARCHIVE", cache))
    if not archive.is_file() and "TATBOT_BP3D_ARCHIVE" not in os.environ:
        pytest.skip("set TATBOT_BP3D_ARCHIVE to the BodyParts3D 4.0 archive for the all-face comparison")
    field = load_anatomy_field(default_anatomy_manifest(REPO))
    expected = np.zeros_like(field.cutaneous_nerve_low_confidence)
    assemble = builder._assemble_nerve_manifest

    def inspect_geometry(arms, legs, flags, centroids):
        _assert_sural_witness_misses_closest_points(centroids[11510], legs["left"].nerve_bake.corridors)
        for bake in (*arms.values(), *legs.values()):
            faces = bake.nerve_face_ids
            points = centroids[faces]
            mask = np.zeros(len(points), dtype=bool)
            for corridor in bake.nerve_bake.corridors:
                for branch in corridor.branches:
                    p, w = branch.sampled_points_mm, branch.sampled_half_width_mm
                    for a, b, wa, wb in zip(p[:-1], p[1:], w[:-1], w[1:], strict=True):
                        mask |= _reference_segment_mask(points, a, b, wa, wb)
            expected[faces] = mask
        return assemble(arms, legs, flags, centroids)

    monkeypatch.setattr(builder, "_assemble_nerve_manifest", inspect_geometry)
    builder.build_soma_body_anatomy(REPO, archive, tmp_path)
    mismatches = np.flatnonzero(field.cutaneous_nerve_low_confidence != expected)
    assert not mismatches.size, f"nerve bit differs on faces {mismatches.tolist()}"


def test_shared_corridor_trunk_defined_once_with_unique_anchor_distance():
    """A branching corridor defines its shared trunk once with a single graph-shortest anchor distance."""
    skin = _cylinder_mesh(0.0, 220.0, radius=40.0, center_y=0.0, center_z=0.0, n_theta=24, n_x=10)
    _, fnrm, _ = face_geometry(skin)
    s_pts, s_fids = sample_surface_points(skin, 4000, seed=42)
    skin_pts = np.vstack([skin.vertices, s_pts])
    skin_nrm = np.vstack([vertex_normals(skin), fnrm[s_fids]])
    skin_tree = cKDTree(skin_pts)

    def _wp(name: str, x: float, y: float, anchor: bool) -> CorridorWaypoint:
        return CorridorWaypoint(
            name=name, point_mm=np.array([x, y, 38.0]), is_landmark_anchor=anchor,
            bone="fibula", element_id="FJ1", segment="ankle",
            bone_point_mm=np.array([x, y, 20.0]), anatomical_basis=name,
        )

    w_orig = _wp("origin", 20.0, 0.0, False)
    w_bif = _wp("bifurcation", 80.0, 0.0, False)
    w_near = _wp("near_anchor", 120.0, 5.0, True)
    w_far = _wp("far_anchor", 150.0, -5.0, True)
    seg_err = {"ankle": {"low_confidence_threshold_mm": 4.0}}
    corridor = _build_corridor(
        corridor_id="right_synth_sfn", nerve="synth fibular", latin_name="N. synth", side="right", region="leg",
        covered_sites=LOWER_LEG_NERVE_SITES, citation_keys=("grays_42_lower",),
        anatomical_landmark_half_width_mm=7.5, width_growth_per_mm=0.12,
        branch_defs=(
            ("trunk", (w_orig, w_bif)),
            ("near_branch", (w_bif, w_near)),
            ("far_branch", (w_bif, w_far)),
        ),
        seg_errors=seg_err, side_skin_tree=skin_tree, side_skin_pts=skin_pts, side_skin_normals=skin_nrm,
    )
    trunk, b_near, b_far = corridor.branches
    assert corridor.total_length_mm == pytest.approx(
        trunk.sampled_arc_mm[-1] + b_near.sampled_arc_mm[-1] + b_far.sampled_arc_mm[-1], abs=1e-9
    )
    # Junction has one identical anchor distance and half-width across all three incident branches.
    assert trunk.sampled_landmark_dist_mm[-1] == pytest.approx(b_near.sampled_arc_mm[-1], abs=1e-9)
    assert b_near.sampled_landmark_dist_mm[0] == pytest.approx(trunk.sampled_landmark_dist_mm[-1], abs=1e-9)
    assert b_far.sampled_landmark_dist_mm[0] == pytest.approx(trunk.sampled_landmark_dist_mm[-1], abs=1e-9)
    assert trunk.sampled_half_width_mm[-1] == pytest.approx(b_near.sampled_half_width_mm[0], abs=1e-9)
    assert trunk.sampled_half_width_mm[-1] == pytest.approx(b_far.sampled_half_width_mm[0], abs=1e-9)
    assert trunk.sampled_landmark_dist_mm[0] == pytest.approx(
        trunk.sampled_arc_mm[-1] + b_near.sampled_arc_mm[-1], abs=1e-9
    )

    # Duplicate trunk span is rejected explicitly.
    with pytest.raises(ValueError, match="duplicate waypoint span"):
        _build_corridor(
            corridor_id="right_dup", nerve="synth", latin_name="N. synth", side="right", region="leg",
            covered_sites=LOWER_LEG_NERVE_SITES, citation_keys=("grays_42_lower",),
            anatomical_landmark_half_width_mm=7.5, width_growth_per_mm=0.12,
            branch_defs=(("a", (w_orig, w_bif, w_near)), ("b", (w_orig, w_bif, w_far))),
            seg_errors=seg_err, side_skin_tree=skin_tree, side_skin_pts=skin_pts, side_skin_normals=skin_nrm,
        )


def test_all_retained_arm_records_remain_byte_identical_across_leg_torso_rebakes():
    """Pin all arm records and isolate pre-correction bone and nerve bytes."""
    manifest = default_anatomy_manifest(REPO)
    regions = json.loads((manifest.parent.parent / "mhr-soma-v1.regions.json").read_bytes())
    records = np.frombuffer(manifest.with_suffix(".bin").read_bytes(), dtype="V10")
    arm_set = set(ARM_SITES)
    mask = np.array([code >= 0 and regions["sites"][code // 4] in arm_set for code in regions["faces"]], dtype=bool)
    assert int(mask.sum()) == 14_275
    assert hashlib.sha256(records[mask].tobytes()).hexdigest() == "eac44072900843c27ac8203cd044f75004f01a1e85accf41274c6949f5db79e8"
    # Before distal containment, mask only the two revisable estimates
    # and backing validity. Everything else across the whole field must match.
    distal = np.array([code >= 0 and regions["sites"][code // 4] in DISTAL_ARM_NERVE_SITES for code in regions["faces"]])
    stable = records.view(RECORD_DTYPE).copy()
    stable["backing_class"][distal] = 0
    stable["dist_to_superficial_vein_01mm"][distal] = 0
    stable["flags"][distal] &= 255 ^ FLAG_BACKING_CLASS_VALID
    assert hashlib.sha256(stable.tobytes()).hexdigest() == "c482e284f31c3464017dd74c45964091b5e5b3ad0b2b0e00794ee9756229b8f2"
    axilla = np.array([code >= 0 and regions["sites"][code // 4] == "armpit" for code in regions["faces"]])
    assert int(axilla.sum()) == 61
    assert not load_anatomy_field(manifest).mapped[axilla].any()
    ids = np.flatnonzero(mask | axilla).astype("<i4")
    assert hashlib.sha256(ids.tobytes()).hexdigest() == "6ec34eeb64efbb57942b484f5f803eeabdb6a262ebb9b8179db8d3bc1c58f03b"


def test_committed_cutaneous_nerves_authored_prior_corridors_and_confidence():
    """Verify the committed asset carries 6 bilateral authored corridors with honest width confidence."""
    manifest_path = default_anatomy_manifest(REPO)
    field = load_anatomy_field(manifest_path)
    nerves = field.cutaneous_nerves
    assert nerves["origin"] == "authored_surface_anatomy_prior"
    assert nerves["is_authored_prior"] is True
    assert nerves["is_measurement"] is False
    assert nerves["third_party_nerve_meshes"] is False

    corridors = nerves["corridors"]
    assert len(corridors) == 12
    expected_nerves = {
        "superficial branch of radial nerve",
        "dorsal cutaneous branch of ulnar nerve",
        "palmar cutaneous branch of median nerve",
        "sural nerve",
        "saphenous nerve",
        "superficial fibular nerve",
    }
    assert {c["nerve"] for c in corridors} == expected_nerves
    for c in corridors:
        assert c["citations"] and all("section" in cit for cit in c["citations"])
        assert c["bone_landmarks"] and all(lm["bp3d_element_id"].startswith("FJ") for lm in c["bone_landmarks"])
        wm = c["width_model"]
        assert wm["max_half_width_mm"] > wm["min_half_width_mm"] >= wm["anatomical_landmark_half_width_mm"]
        # No corridor may duplicate a waypoint span across branches.
        spans = set()
        for br in c["branches"]:
            wps = br["waypoints"]
            for a, b in zip(wps[:-1], wps[1:], strict=True):
                edge = tuple(sorted((a["name"], b["name"])))
                assert edge not in spans, (c["id"], edge)
                spans.add(edge)
        if c["nerve"] == "superficial fibular nerve":
            assert [b["name"] for b in c["branches"]] == [
                "superficial_fibular_trunk",
                "medial_dorsal_cutaneous",
                "intermediate_dorsal_cutaneous",
            ]
            bif_widths = {
                wp["half_width_mm"]
                for br in c["branches"]
                for wp in br["waypoints"]
                if wp["name"] == "ankle_anterolateral_bifurcation"
            }
            assert len(bif_widths) == 1, (c["id"], bif_widths)
            origins = [
                wp["half_width_mm"]
                for br in c["branches"]
                for wp in br["waypoints"]
                if wp["name"] == "fibula_distal_third_emergence"
            ]
            assert len(origins) == 1, (c["id"], origins)

    # Validation confirms every face within a corridor's stated half-width is flagged low_confidence.
    nval = nerves["validation"]
    for group_key in ("arm_sides", "leg_sides"):
        for side in ("left", "right"):
            for cid, stats in nval[group_key][side]["corridors"].items():
                assert stats["n_faces_nearest"] > 0, cid
                assert stats["all_within_width_flagged_low_confidence"] is True, cid
    assert nval["arm_bilateral_agreement"]["abs_diff_median_mm"] <= 2.0
    assert nval["arm_bilateral_agreement"]["corr"] >= 0.99
    assert nval["leg_bilateral_agreement"]["abs_diff_median_mm"] <= 2.0
    assert nval["leg_bilateral_agreement"]["corr"] >= 0.99

    # Coverage matches distal arm + knee-to-foot exactly; proximal arm, thigh, and torso stay invalid.
    regions = json.loads((manifest_path.parent.parent / "mhr-soma-v1.regions.json").read_bytes())
    codes = np.asarray(regions["faces"], dtype=np.int64)
    names = np.asarray([*regions["sites"], ""], dtype=object)
    site = names[np.where(codes >= 0, codes // 4, len(names) - 1)].astype(str)
    covered = np.isin(site, DISTAL_ARM_NERVE_SITES + LOWER_LEG_NERVE_SITES)
    assert np.array_equal(field.cutaneous_nerve_valid, covered)
    uncovered = np.isin(site, ("shoulder_cap", "bicep", "tricep", "elbow", "elbow_ditch", "thigh") + TORSO_SITES)
    assert not field.cutaneous_nerve_valid[uncovered].any()

    notice_text = manifest_path.with_name("NOTICE").read_text(encoding="utf-8")
    assert "Authored Prior" in notice_text
    assert "NOT a measurement" in notice_text


def test_ankle_foot_collar_and_blend_weight():
    """Shank and foot TPS share an ankle collar, keep ank25 in shank, and keep instep_dorsal in foot."""
    shared = set(LEG_FIT_SHANK) & set(LEG_FIT_FOOT)
    assert shared, "LEG_FIT_SHANK and LEG_FIT_FOOT must share overlap ankle collar controls"
    assert shared.isdisjoint(LEG_SKIN_HELDOUT_ALL)

    z_mal, z_ank = -952.8, -883.8
    mal_ctr = np.array([120.0, -37.0, z_mal], dtype=np.float64)
    uf = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    pts = np.array([
        [114.0, -37.0 - 41.3, z_mal + 17.3],  # SOMA ank25_anterior (old w=0.11)
        [114.0, -37.0 - 48.5, z_mal + 19.5],  # BP3D ank25_anterior (old w=0.43)
        [129.0, -37.0 - 56.6, z_mal + 2.9],   # SOMA instep_dorsal
        [131.0, -37.0 - 72.8, z_mal - 5.6],   # SOMA midfoot_dorsal
    ], dtype=np.float64)
    w = _foot_blend_weight(pts, z_mal, z_ank, mal_ctr, uf)
    assert w[0] < 0.05, f"SOMA ank25_anterior should stay in tps_sh, got w={w[0]:.3f}"
    assert w[1] < 0.05, f"BP3D ank25_anterior should stay in tps_sh, got w={w[1]:.3f}"
    assert w[2] > 0.75, f"instep_dorsal should stay in tps_ft, got w={w[2]:.3f}"
    assert w[3] > 0.90, f"midfoot_dorsal should stay in tps_ft, got w={w[3]:.3f}"

    field = load_anatomy_field(default_anatomy_manifest(REPO))
    for side in ("left", "right"):
        ank = field.validation["segments"]["ankle"][side]
        assert ank["landmarks_mm"]["ank25_anterior"] <= 8.0, (side, ank)
        assert ank["max_mm"] <= 8.0, (side, ank)


def test_torso_passthrough_and_skin_thickness_fraction_guard():
    """Torso hit-to-nearest-bone displacement guard keeps local hits while blocking cross-cavity pass-throughs."""
    def _patch(x0: float, z: float) -> np.ndarray:
        return np.array([[x0, 0.0, z], [x0 + 4.0, 0.0, z], [x0, 4.0, z]], dtype=np.float64)

    # Four well-separated skin patches facing +Z with opposing back skin at z = -250 mm (torso AP thickness).
    skin = TriMesh(
        np.vstack([
            _patch(0.0, 0.0), _patch(200.0, 0.0), _patch(400.0, 0.0), _patch(600.0, 0.0),
            _patch(0.0, -250.0), _patch(200.0, -250.0), _patch(400.0, -250.0), _patch(600.0, -250.0),
        ]),
        np.array([
            [0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11],
            [14, 13, 12], [17, 16, 15], [20, 19, 18], [23, 22, 21],
        ], dtype=np.int32),
    )
    # Face 0 (x=0): local sternum at z = -20 mm (h2n = 0, frac = 0.08 -> valid).
    # Face 1 (x=200): substernal gap (nearest costal margin ~70 mm laterally at x=270, z=-10),
    #   ray hits posterior vertebra at z = -125 mm (ratio = 1.80 < 2.0, h2n = 134 mm -> 0.54 > 0.25 -> guarded).
    # Face 2 (x=400): infraclavicular skin with shallow clavicle at x=406, z=-6 (d3d ~ 8 mm)
    #   and local first rib straight ahead at z = -19 mm (ratio > 2.0, h2n ~ 14 mm -> 0.06 <= 0.25 -> valid).
    # Face 3 (x=600): no local bone at all; nearest bone IS the posterior vertebra at z = -140 mm
    #   (h2n = 0, but frac = 0.56 > 0.50 midpoint backstop -> guarded).
    bone = TriMesh(
        np.vstack([
            _patch(0.0, -20.0),
            _patch(270.0, -10.0), _patch(200.0, -125.0),
            _patch(406.0, -6.0), _patch(400.0, -19.0),
            _patch(600.0, -140.0),
        ]),
        np.array([
            [0, 1, 2],
            [3, 4, 5], [6, 7, 8],
            [9, 10, 11], [12, 13, 14],
            [15, 16, 17],
        ], dtype=np.int32),
    )
    empty = TriMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
    seg_err = {"chest": {"low_confidence_threshold_mm": 9.0}}

    def bake(skin_mesh: TriMesh):
        return bake_arm_surface_fields(
            skin_mesh, np.arange(4), np.array(["sternum", "sternum", "collarbone", "sternum"]),
            bone, empty, empty, empty, seg_err,
            bone_samples=4000, vein_samples=10, max_ray_cap_mm=360.0, fallback_ray_bound_mm=300.0,
            grazing_ray_guard=False, max_hit_to_nearest_bone_frac=0.25, max_skin_thickness_frac=0.50,
        )

    d_bone, d_3d, _, _, flags, _ = bake(skin)
    assert d_bone[0] == pytest.approx(20.0, abs=0.2)
    assert bool(flags[0] & FLAG_DEPTH_TO_BONE_VALID) and not bool(flags[0] & FLAG_LOW_CONFIDENCE)
    assert np.isnan(d_bone[1]) and 60.0 < d_3d[1] < 80.0
    assert not bool(flags[1] & FLAG_DEPTH_TO_BONE_VALID)
    assert not bool(flags[1] & FLAG_INTEROSSEOUS_GAP)
    assert bool(flags[1] & FLAG_LOW_CONFIDENCE)
    assert d_bone[2] == pytest.approx(19.0, abs=0.2) and d_bone[2] > 2.0 * d_3d[2]
    assert bool(flags[2] & FLAG_DEPTH_TO_BONE_VALID) and not bool(flags[2] & FLAG_LOW_CONFIDENCE)
    assert np.isnan(d_bone[3]) and d_3d[3] == pytest.approx(140.0, abs=0.5)
    assert not bool(flags[3] & FLAG_DEPTH_TO_BONE_VALID)
    assert not bool(flags[3] & FLAG_INTEROSSEOUS_GAP)
    assert bool(flags[3] & FLAG_LOW_CONFIDENCE)

    # Remove the opposing skin. The 19 mm ray now exceeds twice the nearest
    # distance; the 140 mm ray to the only nearby bone passes the ratio test.
    open_skin = TriMesh(skin.vertices[:12], skin.faces[:4])
    depth, _, _, _, open_flags, _ = bake(open_skin)
    np.testing.assert_allclose(depth, [20.0, 125.0, np.nan, 140.0], atol=0.2)
    assert bool(open_flags[2] & FLAG_LOW_CONFIDENCE)
    assert not open_flags[2] & (FLAG_DEPTH_TO_BONE_VALID | FLAG_INTEROSSEOUS_GAP)
    assert bool(open_flags[3] & FLAG_DEPTH_TO_BONE_VALID)


def test_committed_torso_ray_guard_witnesses():
    manifest_path = default_anatomy_manifest(REPO)
    field = load_anatomy_field(manifest_path)
    regions = json.loads((manifest_path.parent.parent / "mhr-soma-v1.regions.json").read_bytes())
    codes = np.asarray(regions["faces"], dtype=np.int64)
    names = np.asarray([*regions["sites"], ""], dtype=object)
    site = names[np.where(codes >= 0, codes // 4, len(names) - 1)].astype(str)
    for torso_site in ("chest", "sternum", "ribs", "underboob", "collarbone"):
        acc = (site == torso_site) & field.depth_to_bone_valid & ~field.low_confidence
        assert acc.any(), f"{torso_site} has no accepted bone rays"
        p90_mm = float(np.percentile(field.depth_to_bone_m[acc] * 1000.0, 90))
        assert p90_mm < 50.0, f"{torso_site} accepted ray p90={p90_mm:.1f} mm still hits vertebral pass-through band"

    # Local torso hits recovered by hit-to-nearest-bone displacement guard:
    # face 4329 (collarbone -> left first rib, ~18.8 mm) and face 24008 (upper_back -> right scapula, ~42.0 mm).
    rib1 = field.face(4329)
    assert rib1.depth_to_bone_valid and not rib1.low_confidence and not rib1.nearest_bone_fallback
    assert rib1.depth_to_bone_m == pytest.approx(0.0188, abs=0.0003)
    scap = field.face(24008)
    assert scap.depth_to_bone_valid and not scap.low_confidence and not scap.nearest_bone_fallback
    assert scap.depth_to_bone_m == pytest.approx(0.0420, abs=0.0003)

    # Deep pass-throughs across thoracic inlet, substernal gap, and lateral back remain guarded.
    for deep_fid in (2940, 24345, 24516):
        deep_face = field.face(deep_fid)
        assert deep_face.nearest_bone_fallback and deep_face.low_confidence
        assert deep_face.depth_to_bone_m is None and deep_face.dist_to_bone_3d_m is not None

    # This lateral rib was accepted by the old ratio guard. Its displacement
    # is 25.79% of the skin thickness, just beyond the torso cutoff.
    assert field.face(5935).nearest_bone_fallback


def _skin_box(extent=(60.0, 10.0, 10.0)):
    vertices = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ]
    ) * np.array(extent, dtype=float)
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ]
    )
    return TriMesh(vertices, faces)


def test_signed_skin_distance_handles_face_edge_corner_and_large_triangles():
    index = SkinDistance(_skin_box())
    points = np.array(
        [
            [0.0, 9.0, 1.0],
            [0.0, 10.0, 0.0],
            [0.0, -12.0, 1.0],
            [0.0, 13.0, -14.0],
            [62.0, 13.0, 16.0],
        ]
    )
    depth, normal = index.query(points)
    np.testing.assert_allclose(depth, [1.0, 0.0, -2.0, -5.0, -7.0], atol=1e-10)
    np.testing.assert_allclose(
        normal,
        [
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.6, -0.8],
            [2.0 / 7, 3.0 / 7, 6.0 / 7],
        ],
        atol=1e-10,
    )
    assert index.query(points[:0])[1].shape == (0, 3)
    with pytest.raises(ValueError, match="nondegenerate"):
        SkinDistance(TriMesh(points, np.array([[0, 1, 1]])))


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_distal_tissues_share_one_correction_on_all_sides(sign):
    # The anterior thenar and lateral retinaculum used to miss the posterior mask.
    skin = _skin_box()
    bone = _skin_box((50.0, 1.0, 1.0))
    bone_before = bone.vertices.copy()
    vertices = np.array(
        [
            [20.0, -13.0, 0.0],
            [21.0, -12.0, 0.0],
            [20.0, -12.0, 1.0],
            [-55.0, -13.0, 0.0],
            [-54.0, -13.0, 0.0],
            [-54.0, -13.0, 1.0],
        ]
    )
    vertices[:, 0] *= sign
    anterior = TriMesh(vertices, np.array([[0, 1, 2], [3, 4, 5]]))
    lateral = anterior.copy_with_vertices(vertices[:, [0, 2, 1]])
    tissues, vein, stats = _contain_distal_soft_tissue(
        {"thenar": anterior, "retinaculum": lateral},
        anterior,
        skin,
        {"ulna": bone},
        x_elbow=15.0,
        sign=sign,
    )
    np.testing.assert_array_equal(bone.vertices, bone_before)
    np.testing.assert_allclose(tissues["thenar"].vertices, vein.vertices, atol=1e-10)
    for name, original in [("thenar", anterior), ("retinaculum", lateral)]:
        mesh = tissues[name]
        np.testing.assert_array_equal(mesh.faces, original.faces)
        np.testing.assert_array_equal(mesh.vertices[3:], original.vertices[3:])
        assert (SkinDistance(skin).query(mesh.vertices[:3])[0] > 0.0).all()
        assert stats[name]["outside_before"] == 3
        assert stats[name]["outside_after"] == 0
    assert stats["veins"]["outside_before"] == 3
    assert stats["distal_soft_tissue_outside_after"] == 0


def test_committed_distal_arm_prior_reports_full_scope_and_remaining_distortion():
    field = load_anatomy_field(default_anatomy_manifest(REPO))
    prior = field.validation["distal_arm_soft_tissue"]
    assert prior["confidence"] == "low" and prior["is_measurement"] is False
    assert set(prior["sites"]) == set(DISTAL_ARM_NERVE_SITES)
    assert set(prior["fields"]) == {"backing_class", "dist_to_superficial_vein_01mm"}
    for side in ("right", "left"):
        report = field.validation["sides"][side]["soft_tissue_containment"]
        assert report["distal_vertices"] > 75_000
        assert report["distal_soft_tissue_outside_before"] > 9_000
        assert report["distal_soft_tissue_outside_after"] == 0
        assert report["below_target_after"] > 0
        for group in ("thenar", "retinaculum", "forearm_extrinsic", "veins"):
            assert report[group]["outside_before"] > 0 and report[group]["outside_after"] == 0
            assert report[group]["max_shift_mm"] > 0
        geometry = report["facet_distortion_vs_tps"]
        assert geometry["triangles"] > 100_000
        assert geometry["normal_turn_over_90_deg"] < 150
        assert geometry["area_ratio_p05_median_p95"][0] > .45
