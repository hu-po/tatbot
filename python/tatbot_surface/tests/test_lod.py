"""The committed fine anatomy bundle: its licence notice, and that it stays out of the public web folder."""

from __future__ import annotations

import json

import numpy as np
from tatbot_surface.anatomy import default_anatomy_manifest
from tatbot_surface.lod import default_lod_manifest, load_lod_bundle
from tatbot_surface.repo import repo_root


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
