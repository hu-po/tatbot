"""The committed SOMA anatomy asset: its bindings, its ranges and its source credits."""

from __future__ import annotations

import json

import numpy as np
from tatbot_surface.anatomy import (
    EXPECTED_BODY,
    FLAG_BONE_PROTRUSION_CLAMPED,
    default_anatomy_manifest,
    load_anatomy_field,
)
from tatbot_surface.contracts import FACE_COUNT
from tatbot_surface.repo import repo_root

BP3D_CREDIT = "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International"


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
