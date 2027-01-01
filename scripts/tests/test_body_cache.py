from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from tatbot_contracts.body import (
    REVIEWED_LOW_VERTEX_MAP_SHA256,
    REVIEWED_MIRROR_MAP_SHA256,
    REVIEWED_REST_SURFACE_SHA256,
    REVIEWED_TOPOLOGY_SHA256,
    REVIEWED_UV_SHA256,
    BodyCacheError,
)
from tatbot_contracts.body import (
    bootstrap as _bootstrap,
)
from tatbot_contracts.canonical import canonical_bytes as _canonical


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_spec(path: Path, asset: Path, *, revision: str = "1" * 40) -> None:
    spec = {
        "schema": "tatbot.body-model-spec/1",
        "content_sha256": "0" * 64,
        "name": "test",
        "sources": {
            "soma_x": {
                "repository": "https://example.invalid/soma",
                "tag": "v0.3.0",
                "commit": "3" * 40,
                "archive_size": 1,
                "archive_sha256": "4" * 64,
            },
            "mhr": {
                "repository": "https://example.invalid/mhr",
                "tag": "v1.0.1",
                "commit": "5" * 40,
                "archive_size": 1,
                "archive_sha256": "6" * 64,
            },
        },
        "python_package": {
            "name": "py-soma-x",
            "version": "0.3.0",
            "python": ">=3.11,<3.13",
            "wheel": {"filename": "soma.whl", "size": 1, "sha256": "7" * 64},
            "sdist": {"filename": "soma.tar.gz", "size": 1, "sha256": "8" * 64},
        },
        "asset_source": {
            "repository": "https://example.invalid/assets",
            "revision": revision,
            "manifest": {
                "path": "manifest.json",
                "size": 1,
                "sha256": "2" * 64,
            },
        },
        "assets": [
            {
                "path": "model/data.bin",
                "size": asset.stat().st_size,
                "sha256": _digest(asset),
                "license": "Apache-2.0",
                "reason": "test byte",
            }
        ],
        "denied_prefixes": ["SMPL/", "SMPLX/", "MANO/", "Anny/", "GarmentMeasurements/"],
        "model": {
            "identity_model_type": "mhr",
            "lod": "mid",
            "mode": "dense",
            "output_unit": "m",
            "enable_procedural_transforms": True,
            "apply_correctives": True,
            "shape_components": 45,
            "scale_parameters": 68,
            "public_joints": 78,
            "control_joints": 77,
        },
        "geometry": {
            "vertices": 18056,
            "triangles": 36108,
            "topology_sha256": REVIEWED_TOPOLOGY_SHA256,
            "low_vertex_map_sha256": REVIEWED_LOW_VERTEX_MAP_SHA256,
            "mirror_map_sha256": REVIEWED_MIRROR_MAP_SHA256,
            "uv_sets": {
                name: {
                    "interpolation": "faceVarying",
                    "values_sha256": REVIEWED_UV_SHA256[name][0],
                    "indices_sha256": REVIEWED_UV_SHA256[name][1],
                }
                for name in ("st", "st1", "st2")
            },
        },
        "coordinates": {
            "upstream": {"unit": "cm", "handedness": "right", "up": "+Y", "forward": "+Z"},
            "output": {"unit": "m", "handedness": "right", "up": "+Z", "front": "-Y"},
            "tatbot_from_soma": [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            "quantization_m": 0.00001,
            "reference_rest_surface_sha256": REVIEWED_REST_SURFACE_SHA256,
        },
        "software_lock": {
            "path": "config/body-models/test.txt",
            "environment": "cp312-x86_64-manylinux_2_28",
            "torch": "2.13.0",
        },
        "security": {
            "torchscript": "review-required",
            "npz_allow_pickle": False,
            "usd_parse_stage": "post-audit",
            "automatic_download": False,
            "native_binary_audit": "test inventory",
        },
    }
    material = {key: value for key, value in spec.items() if key != "content_sha256"}
    spec["content_sha256"] = hashlib.sha256(_canonical(material)).hexdigest()
    path.write_text(json.dumps(spec), encoding="utf-8")


def _source(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source"
    asset = source / "model" / "data.bin"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"reviewed model bytes")
    return source, asset


def _mark_git_repository(path: Path) -> None:
    marker = path / ".git"
    marker.mkdir(parents=True)
    (marker / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (marker / "objects").mkdir()


def _mutate_spec(path: Path, mutate) -> None:
    spec = json.loads(path.read_text(encoding="utf-8"))
    mutate(spec)
    material = {key: value for key, value in spec.items() if key != "content_sha256"}
    spec["content_sha256"] = hashlib.sha256(_canonical(material)).hexdigest()
    path.write_text(json.dumps(spec), encoding="utf-8")


def test_bootstrap_refuses_cache_inside_repository_before_mutation(tmp_path):
    source, asset = _source(tmp_path)
    spec = tmp_path / "spec.json"
    _write_spec(spec, asset)
    repository = tmp_path / "repository"
    _mark_git_repository(repository)
    cache = repository / "body-cache"

    with pytest.raises(BodyCacheError) as caught:
        _bootstrap(spec, source, cache)
    assert caught.value.code == "cache_inside_repository"
    assert not cache.exists()


def test_bootstrap_refuses_denied_asset_before_copying(tmp_path):
    source = tmp_path / "source"
    asset = source / "SMPL" / "data.bin"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"excluded model family")
    spec = tmp_path / "spec.json"
    _write_spec(spec, asset)
    _mutate_spec(spec, lambda value: value["assets"][0].update(path="SMPL/data.bin"))
    cache = tmp_path / "cache"

    with pytest.raises(BodyCacheError) as caught:
        _bootstrap(spec, source, cache)
    assert caught.value.code == "denied_path"
    assert not cache.exists()
