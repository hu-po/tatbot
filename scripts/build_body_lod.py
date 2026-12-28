#!/usr/bin/env python3
"""Bake the 8 mm SeeThrough field from the pinned BodyParts3D archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from operator import itemgetter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
for source in ("scripts/lib", "python/tatbot_surface/src", "python/tatbot_contracts/src"):
    sys.path.insert(0, str(REPO / source))

import body_anatomy_builder as atlas  # noqa: E402
from body_anatomy_mesh import (  # noqa: E402
    RayBVH,
    TriMesh,
    concat_meshes,
    face_geometry,
    sample_surface_points,
    vertex_normals,
)
from tatbot_surface.anatomy import RECORD_BYTES, load_anatomy_field, pack_anatomy_records  # noqa: E402
from tatbot_surface.gltf_surface import load_canonical_surface  # noqa: E402
from tatbot_surface.lod import load_lod_bundle, refine_surface_longest_edge, save_lod_bundle  # noqa: E402

BODIES = REPO / "web/inkmap/public/bodies"
STEM = "mhr-soma-v1.lod-8mm"
OUTPUT = REPO / "python/tatbot_surface/data/anatomy/fine"

_SOURCE_KEEP_KEYS = (
    "id", "name", "version", "url", "archive_filename", "archive_sha256",
    "spdx_license", "license_url", "license_checked_date", "attribution_required", "credit",
)
_CORRIDOR_KEEP_KEYS = ("id", "nerve", "latin_name", "side", "region", "citations")


def _lod_builder_source_sha256(repo: Path) -> str:
    h = hashlib.sha256()
    for rel in ("scripts/build_body_lod.py", "python/tatbot_surface/src/tatbot_surface/lod.py"):
        h.update(rel.encode() + b"\0" + (repo / rel).read_bytes())
    return h.hexdigest()


def _trim_sources(canonical_sources) -> list[dict]:
    trimmed = []
    for src in canonical_sources:
        entry = {k: src[k] for k in _SOURCE_KEEP_KEYS if k in src}
        if "file_sha256s" in src:
            entry["element_count"] = len(src["file_sha256s"])
            entry["element_sha256s_in"] = "web/inkmap/public/bodies/anatomy/mhr-soma-v1.anatomy.json"
        trimmed.append(entry)
    return trimmed


def _trim_segments(segments: dict) -> dict:
    out = {}
    for seg, sides in segments.items():
        if isinstance(sides, dict) and "low_confidence_threshold_mm" in sides:
            out[seg] = {
                k: sides[k]
                for k in ("median_mm", "max_mm", "low_confidence_threshold_mm")
                if k in sides
            }
        elif isinstance(sides, dict):
            out[seg] = {
                side: {
                    k: info[k]
                    for k in ("median_mm", "max_mm", "low_confidence_threshold_mm")
                    if k in info
                }
                for side, info in sides.items()
                if isinstance(info, dict)
            }
    return out


def _trim_nerves(full_nerves: dict, canonical_nerves) -> dict:
    # Arm and leg registration can enumerate the same named corridors in different orders.
    by_id = itemgetter("id")
    if (sorted(full_nerves["corridors"], key=by_id) != sorted(canonical_nerves["corridors"], key=by_id)
            or full_nerves["width_model"] != canonical_nerves["width_model"]):
        raise ValueError("fine bake differs from the canonical nerve corridors or their width model")
    return {
        "origin": full_nerves["origin"],
        "is_authored_prior": full_nerves["is_authored_prior"],
        "is_measurement": full_nerves["is_measurement"],
        "third_party_nerve_meshes": full_nerves["third_party_nerve_meshes"],
        "statement": full_nerves["statement"],
        "covered_sites": full_nerves["covered_sites"],
        "corridors_geometry_in": "web/inkmap/public/bodies/anatomy/mhr-soma-v1.anatomy.json",
        "corridors": [
            {k: c[k] for k in _CORRIDOR_KEEP_KEYS if k in c}
            for c in full_nerves["corridors"]
        ],
    }


def _render_lod_notice(manifest: dict, element_count: int) -> str:
    manifest_for_notice = dict(manifest)
    src = dict(manifest["sources"][0])
    src["file_sha256s"] = {str(i): "" for i in range(element_count)}
    manifest_for_notice["sources"] = [src]
    lod = manifest["lod"]
    payload = manifest["payload"]
    note = atlas.render_notice_text(manifest_for_notice)
    note = note.replace(
        f"Asset files: {payload['path']}, {STEM}.anatomy.json",
        f"Asset files: {payload['path']}, {lod['mesh_path']}, {STEM}.lod.json\n"
        f"Mesh SHA-256: {lod['mesh_sha256']}",
    )
    note = note.replace(
        "(individual SHA-256 digests recorded in manifest)",
        "(individual SHA-256 digests recorded in canonical manifest mhr-soma-v1.anatomy.json)",
    )
    return (
        note
        + "\nMesh\n"
        + "----\n"
        + "8 mm longest-edge midpoint subdivision derived from the canonical SOMA rest surface:\n"
        + "SOMA-X v0.3.0, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES; "
        + "MHR v1.0.1, Copyright (c) Meta Platforms, Inc. and affiliates; licensed under Apache-2.0.\n"
    )


def _nearest_samples(mesh, points, count):
    samples, _ = sample_surface_points(mesh, count, seed=atlas.RNG_SEED)
    cloud = np.vstack([mesh.vertices, samples])
    dist, ids = cKDTree(cloud).query(points)
    return dist, cloud[ids]


class FineBake:
    """Register on the original SOMA skin, query at fine centroids, pack by child face ID."""

    def __init__(self, surface, lod, site, laterality):
        self.skin = TriMesh(surface.indexed_vertices.astype(float) * 1000, surface.faces)
        skin_normals = vertex_normals(self.skin)
        samples, ids = sample_surface_points(self.skin, 180_000, seed=atlas.RNG_SEED)
        points = np.vstack([self.skin.vertices, samples])
        normals = np.vstack([skin_normals, face_geometry(self.skin)[1][ids]])
        self.cloud = (cKDTree(points), points, normals)
        self.bvh = RayBVH(self.skin)
        self.points = lod.vertices[lod.faces].mean(axis=1) * 1000
        self.normals = lod.smooth_centroid_normals(skin_normals, surface.faces)
        self.site, self.side = site[lod.parent_face], laterality[lod.parent_face]
        missing = np.full(lod.face_count, np.nan)
        zeros = np.zeros(lod.face_count, dtype=np.uint8)
        raw = pack_anatomy_records(missing, missing, missing, zeros, zeros)
        self.records = np.frombuffer(raw, dtype=f"V{RECORD_BYTES}").copy()
        self.corridors = []

    def query(self, ids, bones, tendon, muscle, veins, errors, *, cap, fallback, grazing,
              olecranon=None, torso=False, nerve=None, within=None):
        points, outward, sites = self.points[ids], self.normals[ids], self.site[ids]
        inward = -outward
        offset = atlas.RAY_ORIGIN_OFFSET_MM
        origins = points + offset * inward
        thickness = self.bvh.first_hit(origins, inward, np.full(len(ids), np.inf)) + offset
        skin_exit = np.where(np.isfinite(thickness), thickness, np.nan)
        bound = np.maximum(np.where(thickness <= cap + offset, thickness, fallback) - 0.1, 1.0)
        bone_bvh = RayBVH(bones)
        protruding = np.isfinite(bone_bvh.first_hit(points - 3 * inward, inward, np.full(len(ids), 3.0)))
        depth = np.where(protruding, 0.0, bone_bvh.first_hit(origins, inward, bound) + offset)
        backing = atlas.classify_backing_faces(
            depth, RayBVH(tendon).first_hit(origins, inward, bound) + offset,
            RayBVH(muscle).first_hit(origins, inward, bound) + offset, skin_exit,
        )
        if olecranon is not None:
            elbow = np.flatnonzero((sites == "elbow") & (outward[:, 1] > .35)
                                   & (backing == atlas.BACKING_CODE["muscle"]) & (depth <= skin_exit))
            on_patch = atlas._olecranon_backing(olecranon, origins[elbow], inward[elbow], depth[elbow])
            backing[elbow[on_patch]] = atlas.BACKING_CODE["bone"]
        d3, nearest = _nearest_samples(bones, points, 180_000 if torso else 140_000)
        vein = np.full(len(ids), np.nan) if torso else _nearest_samples(veins, points, 80_000)[0]
        guarded = atlas._compute_guarded_bone_rays(
            points, inward, depth, d3, nearest, skin_exit, grazing_ray_guard=grazing,
            max_skin_thickness_frac=atlas.TORSO_MAX_SKIN_THICKNESS_FRAC if torso else None,
            max_hit_to_nearest_bone_frac=atlas.TORSO_MAX_HIT_TO_NEAREST_BONE_FRAC if torso else None,
        )
        flags = atlas.assign_face_flags(sites, outward, depth, d3, vein, backing, protruding, errors,
                                        grazing_or_clamped=guarded, d_nerve_mm=nerve)
        if guarded is not None:
            depth[guarded] = np.nan
        raw = pack_anatomy_records(np.where(np.isfinite(depth), depth * .001, np.nan), d3 * .001, vein * .001,
                                   backing, flags, dist_to_cutaneous_nerve_m=None if nerve is None else nerve * .001,
                                   cutaneous_nerve_low_confidence=within)
        self.records[ids] = np.frombuffer(raw, dtype=self.records.dtype)

    def nerves(self, ids, mask, corridors):
        self.corridors.extend(corridors)
        result = atlas.evaluate_corridors_on_points(self.points[ids[mask]], corridors)
        dist, within = np.full(len(ids), np.nan), np.zeros(len(ids), dtype=bool)
        dist[mask], within[mask] = result.dist_mm, result.within_width
        return dist, within

    def arm(self, reader, side):
        raw = atlas.load_bp3d_arm(reader, side)
        proximal = np.isin(self.site, ("shoulder_cap", "bicep", "tricep", "elbow", "elbow_ditch"))
        arm = (self.side == side) & np.isin(self.site, atlas.ARM_SITES)
        for distal in (False, True):
            reg = atlas.register_arm_side(side, self.skin, *raw, *self.cloud, distal_registration=distal)
            ids = np.flatnonzero(arm & (proximal != distal))
            errors = atlas.compute_segment_errors(reg.heldout_errors_mm)
            bones = concat_meshes([m for k, m in reg.bones_reg.items() if k not in ("scapula", "clavicle")])
            tendons, muscles = atlas.split_tendon_and_muscle(reg.muscles_reg, reg.soma_meta["x_wrist"], reg.soma_meta["sign"])
            nerve = within = None
            if distal:
                corridors = atlas.build_arm_nerve_corridors(side, reg.bones_reg, atlas.BONE_IDS[side], errors,
                                                            self.bvh, *atlas._side_skin_cloud(*self.cloud[1:], side))
                nerve, within = self.nerves(ids, np.ones(len(ids), dtype=bool), corridors)
            self.query(ids, bones, tendons, muscles, reg.veins_reg, errors, cap=180, fallback=150, grazing=distal,
                       olecranon=reg.olecranon_patch, nerve=nerve, within=within)

    def leg(self, reader, bp_skin, side):
        reg = atlas.register_leg_side(side, self.skin, bp_skin, *atlas.load_bp3d_leg(reader, side), *self.cloud)
        errors = atlas.compute_leg_segment_errors(reg.heldout_errors_mm, missing_slices=reg.missing_heldout_slices)
        ids = np.flatnonzero((self.side == side) & np.isin(self.site, atlas.LEG_SITES))
        corridors = atlas.build_leg_nerve_corridors(side, reg.bones_reg, atlas.LEG_BONE_IDS[side], errors,
                                                    self.bvh, *atlas._side_skin_cloud(*self.cloud[1:], side))
        nerve, within = self.nerves(ids, np.isin(self.site[ids], atlas.LOWER_LEG_NERVE_SITES), corridors)
        tendon, muscle = atlas.split_leg_tendon_and_muscle(reg.muscles_reg, reg.soma_meta["z_ankle"])
        self.query(ids, concat_meshes(list(reg.bones_reg.values())), tendon, muscle, reg.veins_reg, errors,
                   cap=260, fallback=220, grazing=np.isin(self.site[ids], atlas.DISTAL_LEG_GUARD_SITES),
                   nerve=nerve, within=within)

    def torso(self, reader, bp_skin):
        reg = atlas.register_torso(self.skin, bp_skin, *atlas.load_bp3d_torso(reader), *self.cloud)
        empty = TriMesh(np.empty((0, 3)), np.empty((0, 3), dtype=int))
        self.query(np.flatnonzero(np.isin(self.site, atlas.TORSO_SITES)), concat_meshes(list(reg.bones_reg.values())),
                   empty, reg.muscles_reg, empty, atlas.compute_torso_segment_errors(reg.heldout_errors_mm),
                   cap=360, fallback=300, torso=True, grazing=False)


def build(archive, output):
    canonical = load_anatomy_field(BODIES / "anatomy/mhr-soma-v1.anatomy.json")
    if atlas._builder_source_sha256(REPO) != canonical.builder["source_sha256"]:
        raise ValueError("registration source differs from the canonical bake")
    regions = (BODIES / "mhr-soma-v1.regions.json").read_bytes()
    if hashlib.sha256(regions).hexdigest() != canonical.builder["regions_sha256"]:
        raise ValueError("region atlas differs from the canonical bake")
    surface = load_canonical_surface(BODIES / "mhr-soma-v1.glb")
    lod = refine_surface_longest_edge(surface.indexed_vertices, surface.faces, np.arange(len(surface.faces)), .008)
    bake = FineBake(surface, lod, *atlas._decode_regions(json.loads(regions)))
    with atlas.Bp3dArchiveReader(archive) as reader:
        bp_skin = reader.load_obj(atlas.BP3D_SKIN_ELEMENT_ID)
        for side in ("left", "right"):
            bake.arm(reader, side)
            bake.leg(reader, bp_skin, side)
        bake.torso(reader, bp_skin)
        if reader.element_sha256s != canonical.sources[0]["file_sha256s"]:
            raise ValueError("fine bake used different atlas elements than the canonical bake")
    full_nerves = atlas.build_cutaneous_nerve_manifest(bake.corridors, validation={})
    manifest, _, _ = save_lod_bundle(
        output, STEM, lod, bake.records.tobytes(), sources=_trim_sources(canonical.sources),
        validation={
            "segments": _trim_segments(canonical.validation["segments"]),
            "distal_arm_soft_tissue": canonical.validation["distal_arm_soft_tissue"],
        },
        builder={
            "name": "scripts/build_body_lod.py",
            "seed": atlas.RNG_SEED,
            "source_sha256": _lod_builder_source_sha256(REPO),
            "canonical_manifest_sha256": canonical.manifest_sha256,
            "canonical_builder_source_sha256": canonical.builder["source_sha256"],
        },
        cutaneous_nerves=_trim_nerves(full_nerves, canonical.cutaneous_nerves),
    )
    load_lod_bundle(manifest, canonical=surface)
    parsed = json.loads(manifest.read_bytes())
    (output / "NOTICE").write_text(
        _render_lod_notice(parsed, len(canonical.sources[0]["file_sha256s"])),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home() / ".cache/tatbot/bodyparts3d" / atlas.BP3D_ARCHIVE_FILENAME)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true", help="Rebuild and compare every output byte")
    args = parser.parse_args()
    archive = atlas.ensure_bp3d_archive(args.archive, fetch=args.fetch)
    with tempfile.TemporaryDirectory(prefix="tatbot-body-lod-") as tmp:
        output = Path(tmp) if args.check else args.out_dir
        build(archive, output)
        if args.check:
            made_names = {p.name for p in output.iterdir()}
            have_names = {p.name for p in args.out_dir.iterdir()} if args.out_dir.is_dir() else set()
            if made_names != have_names:
                raise SystemExit(f"fine anatomy file set differs: expected {sorted(made_names)}, got {sorted(have_names)}")
            for name in sorted(made_names):
                if (output / name).read_bytes() != (args.out_dir / name).read_bytes():
                    raise SystemExit(f"fine anatomy differs: {name}")
            print("Fine anatomy matches the fresh build.")


if __name__ == "__main__":
    main()
