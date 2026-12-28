"""Tests for the typed body-anatomy field reader and the committed SOMA anatomy asset."""

from __future__ import annotations

import copy
import hashlib
import json
import struct

import numpy as np
import pytest
from tatbot_surface.anatomy import (
    ANATOMY_AUTHORITY,
    ANATOMY_SCHEMA,
    BACKING_CODE,
    EXPECTED_BODY,
    FLAG_BACKING_CLASS_VALID,
    FLAG_BONE_PROTRUSION_CLAMPED,
    FLAG_CUTANEOUS_NERVE_VALID,
    FLAG_DEPTH_TO_BONE_VALID,
    FLAG_INTEROSSEOUS_GAP,
    FLAG_LOW_CONFIDENCE,
    FLAG_MAPPED,
    FLAG_SUPERFICIAL_VEIN_VALID,
    NERVE_LOW_CONFIDENCE_FLAG,
    RECORD_BYTES,
    RECORD_FIELDS,
    RECORD_LAYOUT,
    SENTINEL_01MM,
    UNIT_M,
    AnatomyError,
    default_anatomy_manifest,
    load_anatomy_field,
    pack_anatomy_records,
)
from tatbot_surface.contracts import FACE_COUNT
from tatbot_surface.repo import repo_root

BP3D_CREDIT = "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International"


def _write_synthetic_bundle(tmp_path, *, face_count: int = 4, first_backing: str = "bone"):
    body = {k: (f"{k}-test" if k == "model_spec_id" else "a" * 64) for k in EXPECTED_BODY}
    depth = np.array([0.0052, np.nan, 0.0241, np.nan], dtype=np.float64)[:face_count]
    d3 = np.array([0.0050, 0.0113, 0.0235, np.nan], dtype=np.float64)[:face_count]
    vein = np.array([0.0031, 0.0180, 0.0425, np.nan], dtype=np.float64)[:face_count]
    backing = np.array([BACKING_CODE[first_backing], BACKING_CODE["tendon"], BACKING_CODE["muscle"], 0], dtype=np.uint8)[:face_count]
    flags = np.array(
        [
            FLAG_MAPPED | FLAG_DEPTH_TO_BONE_VALID | FLAG_BACKING_CLASS_VALID | FLAG_SUPERFICIAL_VEIN_VALID | FLAG_LOW_CONFIDENCE,
            FLAG_MAPPED | FLAG_BACKING_CLASS_VALID | FLAG_SUPERFICIAL_VEIN_VALID | FLAG_INTEROSSEOUS_GAP,
            FLAG_MAPPED | FLAG_DEPTH_TO_BONE_VALID | FLAG_BACKING_CLASS_VALID | FLAG_SUPERFICIAL_VEIN_VALID,
            0,
        ],
        dtype=np.uint8,
    )[:face_count]
    raw = pack_anatomy_records(depth, d3, vein, backing, flags)
    bin_path = tmp_path / "synth.anatomy.bin"
    bin_path.write_bytes(raw)
    manifest = {
        "schema": ANATOMY_SCHEMA,
        "authority": ANATOMY_AUTHORITY,
        "body": body,
        "payload": {
            "path": bin_path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "face_count": face_count,
            "record_bytes": RECORD_BYTES,
            "byte_length": len(raw),
            "endian": "little",
            "layout": RECORD_LAYOUT,
            "unit_m": UNIT_M,
            "unit_mm": 0.1,
            "fields": RECORD_FIELDS,
            "sentinel": SENTINEL_01MM,
        },
        "sources": [
            {
                "id": "synthetic-1",
                "name": "Synthetic",
                "version": "1.0",
                "url": "https://example.org/synthetic.zip",
                "archive_sha256": "b" * 64,
                "spdx_license": "CC-BY-4.0",
                "credit": "Synthetic test fixture",
            }
        ],
        "validation": {"segments": {"forearm": {"mean_mm": 6.0}}},
    }
    manifest_path = tmp_path / "synth.anatomy.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, bin_path, manifest, body


def test_pack_and_load_roundtrip_on_synthetic_fixture(tmp_path):
    manifest_path, _, _, body = _write_synthetic_bundle(tmp_path)
    field = load_anatomy_field(manifest_path, expected_body=body, expected_face_count=4)
    assert field.face_count == 4
    assert field.authority == "prior_only"
    assert list(field.mapped) == [True, True, True, False]
    assert list(field.depth_to_bone_valid) == [True, False, True, False]
    assert list(field.backing_class_valid) == [True, True, True, False]
    assert list(field.superficial_vein_valid) == [True, True, True, False]
    assert list(field.low_confidence) == [True, False, False, False]
    assert list(field.interosseous_gap) == [False, True, False, False]
    assert list(field.backing_classes()) == ["bone", "tendon", "muscle", "unmapped"]

    # A literal wire record checks encoder and decoder against the public format.
    assert manifest_path.with_suffix(".bin").read_bytes()[:10] == struct.pack("<HHHBBH", 52, 50, 31, 1, 31, 65535)
    f0 = field.face(0)
    assert f0.mapped and f0.depth_to_bone_valid and f0.low_confidence
    assert f0.site_backing_class == f0.backing_class == "bone"
    assert f0.depth_to_bone_m == pytest.approx(0.0052, abs=1e-6)
    assert f0.dist_to_superficial_vein_m == pytest.approx(0.0031, abs=1e-6)
    assert f0.dist_to_cutaneous_nerve_m is None

    f1 = field.face(1)
    assert f1.mapped and not f1.depth_to_bone_valid and f1.interosseous_gap
    assert f1.backing_class == "tendon" and f1.site_backing_class == "bone"
    assert field.face(2).site_backing_class == "muscle"
    assert f1.depth_to_bone_m is None
    assert f1.dist_to_bone_3d_m == pytest.approx(0.0113, abs=1e-6)

    f3 = field.face(3)
    assert not f3.mapped and not f3.backing_class_valid
    assert f3.backing_class == "unmapped" and f3.site_backing_class is None
    assert f3.depth_to_bone_m is None and f3.dist_to_bone_3d_m is None and f3.dist_to_superficial_vein_m is None

    with pytest.raises(AnatomyError, match="anatomy_range"):
        field.face(4)
    with pytest.raises(AnatomyError, match="anatomy_range"):
        field.face(True)


def test_reader_preserves_fat_in_existing_v1_records(tmp_path):
    path, _, _, body = _write_synthetic_bundle(tmp_path, first_backing="fat")
    face = load_anatomy_field(path, expected_body=body).face(0)
    assert face.backing_class == face.site_backing_class == "fat"


def test_site_backing_class_is_none_for_mapped_invalid_face(tmp_path):
    path, _, _, body = _write_synthetic_bundle(tmp_path, first_backing="bone")
    # Overwrite face 0 to be mapped with valid 3D bone/vein distances but missing backing.
    raw = pack_anatomy_records(
        np.array([np.nan]),
        np.array([0.005]),
        np.array([0.003]),
        np.array([0], dtype=np.uint8),
        np.array([FLAG_MAPPED | FLAG_SUPERFICIAL_VEIN_VALID | FLAG_INTEROSSEOUS_GAP], dtype=np.uint8),
    )
    bin_path = path.with_suffix(".bin")
    bin_path.write_bytes(raw)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["payload"].update({"sha256": hashlib.sha256(raw).hexdigest(), "face_count": 1, "byte_length": len(raw)})
    path.write_text(json.dumps(manifest), encoding="utf-8")
    face = load_anatomy_field(path, expected_body=body, expected_face_count=1).face(0)
    assert face.mapped and not face.backing_class_valid
    assert face.backing_class == "unmapped" and face.site_backing_class is None


def test_reader_fails_closed_on_tampered_manifest_or_payload(tmp_path):
    manifest_path, bin_path, manifest, body = _write_synthetic_bundle(tmp_path)

    bad_schema = copy.deepcopy(manifest)
    bad_schema["schema"] = "tatbot.body-anatomy/99"
    p = tmp_path / "bad-schema.json"
    p.write_text(json.dumps(bad_schema))
    with pytest.raises(AnatomyError) as exc:
        load_anatomy_field(p, expected_body=body, expected_face_count=4)
    assert exc.value.code == "anatomy_schema"

    bad_auth = copy.deepcopy(manifest)
    bad_auth["authority"] = "motion_limit"
    p.write_text(json.dumps(bad_auth))
    with pytest.raises(AnatomyError) as exc:
        load_anatomy_field(p, expected_body=body, expected_face_count=4)
    assert exc.value.code == "anatomy_authority"

    bad_body = copy.deepcopy(manifest)
    bad_body["body"]["topology_sha256"] = "0" * 64
    p.write_text(json.dumps(bad_body))
    with pytest.raises(AnatomyError) as exc:
        load_anatomy_field(p, expected_body=body, expected_face_count=4)
    assert exc.value.code == "anatomy_body_mismatch"

    # A custom binding still needs the full v1 identity and five digests.
    for incomplete in ({}, {**body, "identity_sha256": ""}):
        p.write_text(json.dumps({**manifest, "body": incomplete}))
        with pytest.raises(AnatomyError, match="anatomy_body_mismatch"):
            load_anatomy_field(p, expected_body=incomplete)

    # Exercise confinement even when a valid payload exists outside the bundle.
    escape = copy.deepcopy(manifest)
    nested = tmp_path / "nested"
    nested.mkdir()
    escape["payload"]["path"] = "../" + bin_path.name
    nested_manifest = nested / "manifest.json"
    nested_manifest.write_text(json.dumps(escape))
    with pytest.raises(AnatomyError, match="escapes manifest directory"):
        load_anatomy_field(nested_manifest, expected_body=body, expected_face_count=4)

    tampered = bytearray(bin_path.read_bytes())
    tampered[0] ^= 0xFF
    bin_path.write_bytes(bytes(tampered))
    with pytest.raises(AnatomyError) as exc:
        load_anatomy_field(manifest_path, expected_body=body, expected_face_count=4)
    assert exc.value.code == "anatomy_payload_mismatch"


@pytest.mark.parametrize("change", ["unit_m", "unit_mm", "fields", "enum", "bits", "nerve_bit"])
def test_reader_refuses_conflicting_wire_metadata(tmp_path, change):
    original = default_anatomy_manifest()
    manifest = json.loads(original.read_bytes())
    payload = manifest["payload"]
    (tmp_path / payload["path"]).write_bytes(original.with_name(payload["path"]).read_bytes())
    if change == "fields":
        payload["fields"].reverse()
    elif change == "enum":
        payload["fields"][3]["enum"].reverse()
    elif change == "bits":
        payload["fields"][4]["bits"]["low_confidence"] = 0
    elif change == "nerve_bit":
        payload["fields"][5]["low_confidence_bit"] = 14
    else:
        payload[change] *= 10
    path = tmp_path / original.name
    path.write_text(json.dumps(manifest))
    with pytest.raises(AnatomyError, match="anatomy_payload_mismatch"):
        load_anatomy_field(path)


def test_pack_rejects_inconsistent_validity_flags_or_negative_values():
    with pytest.raises(AnatomyError, match="anatomy_range"):
        pack_anatomy_records(
            np.array([-0.001]),
            np.array([0.001]),
            np.array([0.01]),
            np.array([1], dtype=np.uint8),
            np.array([FLAG_MAPPED | FLAG_DEPTH_TO_BONE_VALID | FLAG_BACKING_CLASS_VALID | FLAG_SUPERFICIAL_VEIN_VALID], dtype=np.uint8),
        )
    # Depth is finite but FLAG_DEPTH_TO_BONE_VALID is unset -> refused.
    with pytest.raises(AnatomyError, match="anatomy_range"):
        pack_anatomy_records(
            np.array([0.01]),
            np.array([0.01]),
            np.array([0.01]),
            np.array([1], dtype=np.uint8),
            np.array([FLAG_MAPPED | FLAG_BACKING_CLASS_VALID | FLAG_SUPERFICIAL_VEIN_VALID], dtype=np.uint8),
        )


@pytest.mark.parametrize("bad_distance", [float("inf"), -float("inf")])
def test_pack_rejects_infinite_distances_instead_of_writing_sentinels(bad_distance):
    with pytest.raises(AnatomyError, match="anatomy_range"):
        pack_anatomy_records(
            np.array([np.nan]),
            np.array([bad_distance]),
            np.array([np.nan]),
            np.array([0], dtype=np.uint8),
            np.array([FLAG_MAPPED], dtype=np.uint8),
        )


@pytest.mark.parametrize(
    ("backing", "flags"),
    [
        pytest.param(np.array([257]), np.array([FLAG_MAPPED | FLAG_DEPTH_TO_BONE_VALID | FLAG_BACKING_CLASS_VALID]), id="backing-wrap"),
        pytest.param(np.array([-255]), np.array([FLAG_MAPPED | FLAG_DEPTH_TO_BONE_VALID | FLAG_BACKING_CLASS_VALID]), id="backing-negative-wrap"),
        pytest.param(np.array([1.5]), np.array([FLAG_MAPPED | FLAG_DEPTH_TO_BONE_VALID | FLAG_BACKING_CLASS_VALID]), id="backing-float"),
        pytest.param(np.array([1]), np.array([256 | FLAG_MAPPED | FLAG_DEPTH_TO_BONE_VALID | FLAG_BACKING_CLASS_VALID]), id="flags-overflow"),
        pytest.param(np.array([1]), np.array([-249]), id="flags-negative-wrap"),
        pytest.param(np.array([[1, 0]], dtype=np.uint8), np.array([FLAG_MAPPED], dtype=np.uint8), id="backing-2d"),
    ],
)
def test_pack_rejects_wrapping_or_non_integer_u8_codes(backing, flags):
    with pytest.raises(AnatomyError, match="anatomy_range"):
        pack_anatomy_records(
            np.array([0.01]),
            np.array([0.01]),
            np.array([np.nan]),
            backing,
            flags,
        )


def test_committed_soma_arm_anatomy_asset_bindings_ranges_and_credit():
    manifest_path = default_anatomy_manifest()
    assert manifest_path.is_file()
    notice_path = manifest_path.with_name("NOTICE")
    assert notice_path.is_file()
    assert BP3D_CREDIT in notice_path.read_text(encoding="utf-8")

    regions = json.loads((repo_root() / "web/inkmap/public/bodies/mhr-soma-v1.regions.json").read_text(encoding="utf-8"))
    field = load_anatomy_field(manifest_path)
    assert field.face_count == FACE_COUNT == len(regions["faces"])
    assert field.body == regions["body"] == EXPECTED_BODY
    assert field.authority == "prior_only"

    src = field.sources[0]
    assert src["spdx_license"] == "CC-BY-4.0"
    assert src["credit"] == BP3D_CREDIT
    assert len(src["archive_sha256"]) == 64
    assert len(src["file_sha256s"]) >= 450

    # Arms (14,275) + legs/feet (8,352) + thoracic/back torso (2,122) = 24,749 mapped faces.
    assert int(field.mapped.sum()) == 24_749
    # The distal arm correction gains eleven backing hits and loses eight.
    assert int(field.backing_class_valid.sum()) == 22_061
    assert not (field.depth_to_bone_valid & ~field.backing_class_valid).any()
    # Named superficial veins cover arms (14,275) + legs/feet (8,352) = 22,627; torso veins stay invalid.
    assert int(field.superficial_vein_valid.sum()) == 22_627
    assert 0.65 <= float(field.depth_to_bone_valid[field.mapped].mean()) <= 0.85
    assert int(field.bone_protrusion_clamped.sum()) <= 70
    assert field.low_confidence[field.bone_protrusion_clamped].all()

    # Physical SI metre ranges on mapped faces (arms + legs + torso).
    valid_depths = field.depth_to_bone_m[field.depth_to_bone_valid]
    assert 0.0 <= float(valid_depths.min()) <= 0.005
    assert 0.004 <= float(np.median(valid_depths)) <= 0.025
    assert float(valid_depths.max()) <= 0.36

    valid_veins = field.dist_to_superficial_vein_m[field.superficial_vein_valid]
    assert 0.0 <= float(valid_veins.min()) <= 0.005
    assert float(valid_veins.max()) <= 0.25

    # Complete misses retain mapped distances but supply no site backing prior.
    present_classes = set(field.backing_classes()[field.mapped])
    assert present_classes == {"bone", "tendon", "muscle", "unmapped"}
    missing = field.mapped & ~field.backing_class_valid
    assert np.isfinite(field.dist_to_bone_3d_m[missing]).all()
    assert field.face(int(np.flatnonzero(missing)[0])).site_backing_class is None

    # Authored cutaneous nerve corridors cover distal arms (12,627) + knee-to-foot legs (6,904) = 19,531 faces.
    assert int(field.cutaneous_nerve_valid.sum()) == 19_531
    assert not field.cutaneous_nerve_low_confidence[~field.cutaneous_nerve_valid].any()
    assert field.cutaneous_nerve_low_confidence[11510] and not field.low_confidence[11510]
    valid_nerves = field.dist_to_cutaneous_nerve_m[field.cutaneous_nerve_valid]
    assert 0.0 <= float(valid_nerves.min()) <= 0.005
    assert float(valid_nerves.max()) <= 0.30
    nerves_meta = field.cutaneous_nerves
    assert nerves_meta["origin"] == "authored_surface_anatomy_prior"
    assert nerves_meta["is_authored_prior"] is True
    assert nerves_meta["is_measurement"] is False
    assert nerves_meta["third_party_nerve_meshes"] is False
    assert len(nerves_meta["corridors"]) == 12
    assert not (field.flags[~field.mapped] & FLAG_BONE_PROTRUSION_CLAMPED).any()


def test_cutaneous_nerve_roundtrip_and_provenance_validation(tmp_path):
    manifest_path, bin_path, manifest, body = _write_synthetic_bundle(tmp_path, face_count=2)
    raw = pack_anatomy_records(
        np.array([0.008, 0.020]),
        np.array([0.008, 0.019]),
        np.array([0.004, 0.015]),
        np.array([BACKING_CODE["bone"], BACKING_CODE["muscle"]], dtype=np.uint8),
        np.array(
            [
                FLAG_MAPPED | FLAG_DEPTH_TO_BONE_VALID | FLAG_BACKING_CLASS_VALID | FLAG_SUPERFICIAL_VEIN_VALID | FLAG_CUTANEOUS_NERVE_VALID,
                FLAG_MAPPED | FLAG_DEPTH_TO_BONE_VALID | FLAG_BACKING_CLASS_VALID | FLAG_SUPERFICIAL_VEIN_VALID | FLAG_CUTANEOUS_NERVE_VALID | FLAG_LOW_CONFIDENCE,
            ],
            dtype=np.uint8,
        ),
        dist_to_cutaneous_nerve_m=np.array([0.0045, 0.0320]),
        cutaneous_nerve_low_confidence=np.array([True, False], dtype=bool),
    )
    assert raw[:10] == struct.pack("<HHHBBH", 80, 80, 40, 1, 0x8F, 45 | NERVE_LOW_CONFIDENCE_FLAG)
    assert raw[10:20] == struct.pack("<HHHBBH", 200, 190, 150, 3, 0x9F, 320)
    bin_path.write_bytes(raw)
    manifest["payload"].update({"sha256": hashlib.sha256(raw).hexdigest(), "face_count": 2, "byte_length": len(raw)})
    manifest["cutaneous_nerves"] = {
        "origin": "authored_surface_anatomy_prior",
        "is_authored_prior": True,
        "is_measurement": False,
        "third_party_nerve_meshes": False,
        "corridors": [{"id": "left_radial_superficial"}],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = load_anatomy_field(manifest_path, expected_body=body, expected_face_count=2)
    assert list(loaded.cutaneous_nerve_valid) == [True, True]
    assert list(loaded.low_confidence) == [False, True]
    assert list(loaded.cutaneous_nerve_low_confidence) == [True, False]
    f0, f1 = loaded.face(0), loaded.face(1)
    assert f0.cutaneous_nerve_valid and f0.cutaneous_nerve_low_confidence and not f0.low_confidence
    assert f0.dist_to_cutaneous_nerve_m == pytest.approx(0.0045, abs=1e-6)
    assert f1.cutaneous_nerve_valid and not f1.cutaneous_nerve_low_confidence and f1.low_confidence
    assert f1.dist_to_cutaneous_nerve_m == pytest.approx(0.0320, abs=1e-6)
    assert loaded.cutaneous_nerves["is_measurement"] is False

    # Nerve low_confidence on an invalid nerve face or >= 15-bit range is refused.
    with pytest.raises(AnatomyError, match="anatomy_range"):
        pack_anatomy_records(
            np.array([0.01]),
            np.array([0.01]),
            np.array([np.nan]),
            np.array([1], dtype=np.uint8),
            np.array([FLAG_MAPPED | FLAG_DEPTH_TO_BONE_VALID | FLAG_BACKING_CLASS_VALID], dtype=np.uint8),
            dist_to_cutaneous_nerve_m=np.array([np.nan]),
            cutaneous_nerve_low_confidence=np.array([True], dtype=bool),
        )
    with pytest.raises(AnatomyError, match="anatomy_range"):
        pack_anatomy_records(
            np.array([0.01]),
            np.array([0.01]),
            np.array([np.nan]),
            np.array([1], dtype=np.uint8),
            np.array([FLAG_MAPPED | FLAG_DEPTH_TO_BONE_VALID | FLAG_BACKING_CLASS_VALID | FLAG_CUTANEOUS_NERVE_VALID], dtype=np.uint8),
            dist_to_cutaneous_nerve_m=np.array([3.2767]),
            cutaneous_nerve_low_confidence=np.array([False], dtype=bool),
        )

    bad = copy.deepcopy(manifest)
    bad["cutaneous_nerves"]["is_measurement"] = "no"
    bad_path = tmp_path / "bad-nerves.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(AnatomyError, match="anatomy_provenance"):
        load_anatomy_field(bad_path, expected_body=body, expected_face_count=2)
