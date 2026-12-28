"""Shared body boundary regressions; synthetic bytes, no model runtime required."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
import tatbot_cli  # noqa: E402, F401
from tatbot_contracts import body  # noqa: E402
from tatbot_contracts.canonical import (  # noqa: E402
    ContractError,
    canonical_bytes,
    canonical_digest,
    indented_bytes,
    parse_json,
)


@pytest.fixture
def cache_fixture(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "data.bin").write_bytes(b"synthetic model bytes")
    spec = json.loads((REPO / "config/body-models/mhr-soma-v1.json").read_bytes())
    spec["assets"] = [{
        "path": "data.bin", "size": 21,
        "sha256": hashlib.sha256(b"synthetic model bytes").hexdigest(),
        "license": "MIT", "reason": "test fixture",
    }]
    spec["content_sha256"] = canonical_digest(spec)
    path = tmp_path / "spec.json"
    path.write_bytes(canonical_bytes(spec))
    cache = tmp_path / "cache"
    body.bootstrap(path, source, cache)
    return spec, path, cache


def _rewrite_readonly(path: Path, payload: bytes) -> None:
    path.chmod(0o644)
    path.write_bytes(payload)
    path.chmod(0o444)


def _corrupt_cache(cache: Path, tmp_path: Path, monkeypatch, case: str) -> Path:
    asset = cache / "data.bin"
    if case == "ancestor_symlink":
        (tmp_path / "link").symlink_to(tmp_path, target_is_directory=True)
        return tmp_path / "link/cache"
    if case == "permissions":
        original = Path.open
        monkeypatch.setattr(
            Path, "open",
            lambda file, *a, **kw: (_ for _ in ()).throw(PermissionError("synthetic read refusal"))
            if file == asset else original(file, *a, **kw),
        )
        return cache
    actions = {
        "missing": asset.unlink,
        "extra": (cache / "extra").touch,
        "symlink": lambda: (asset.unlink(), asset.symlink_to(tmp_path / "source/data.bin")),
        "fifo": lambda: (asset.unlink(), os.mkfifo(asset)),
        "writable": lambda: asset.chmod(0o644),
        "writable_metadata": lambda: (cache / body.METADATA).chmod(0o644),
        "size": lambda: _rewrite_readonly(asset, b"X"),
        "digest": lambda: _rewrite_readonly(asset, b"X" * 21),
        "metadata": lambda: _rewrite_readonly(cache / body.METADATA, b'{"schema":1,"schema":2}'),
    }
    actions[case]()
    return cache


@pytest.mark.parametrize("case,code", [
    ("missing", "body_asset_missing"),
    ("extra", "body_asset_path_denied"),
    ("symlink", "body_asset_path_denied"),
    ("ancestor_symlink", "body_asset_path_denied"),
    ("fifo", "body_asset_path_denied"),
    ("writable", "body_asset_path_denied"),
    ("writable_metadata", "body_asset_path_denied"),
    ("size", "body_asset_hash_mismatch"),
    ("digest", "body_asset_hash_mismatch"),
    ("metadata", "body_asset_hash_mismatch"),
    ("permissions", "body_asset_path_denied"),
])
def test_bootstrap_and_audit_refuse_bad_cache_bytes(cache_fixture, tmp_path, monkeypatch, case, code):
    _, path, cache = cache_fixture
    cache = _corrupt_cache(cache, tmp_path, monkeypatch, case)
    with pytest.raises((body.BodyCacheError, OSError)):
        body.audit(path, cache)


def test_audit_rejects_cache_inside_repository(cache_fixture, tmp_path):
    _, path, cache = cache_fixture
    repository = tmp_path / "repository"
    marker = repository / ".git"
    marker.mkdir(parents=True)
    (marker / "HEAD").write_text("ref: refs/heads/main\n")
    (marker / "objects").mkdir()
    inside = repository / "cache"
    cache.rename(inside)
    with pytest.raises(body.BodyCacheError, match="repository"):
        body.audit(path, inside)


def test_strict_distribution_paths(cache_fixture):
    spec, path, _ = cache_fixture
    spec["python_package"]["wheel"]["filename"] = "../wheel"
    spec["content_sha256"] = canonical_digest(spec)
    path.write_bytes(canonical_bytes(spec))
    with pytest.raises(body.BodyCacheError) as caught:
        body.load_spec(path)
    assert caught.value.code == "path_escape"


@pytest.mark.parametrize("data,code", [
    (b'{"key":1,"key":2}', "duplicate_key"),
    (b'{"n":-0.0}', "negative_zero"),
    (b'{"n":-0}', "negative_zero"),   # json.loads read it as the int 0, a browser as -0 (schema.ts refuses it)
    (b'{"n":9007199254740992}', "unsafe_integer"),
    (b'{"n":NaN}', "non_finite"),
    (b'{"s":"\\ud800"}', "invalid_json"),
])
def test_strict_json(data, code):
    with pytest.raises(ContractError) as caught:
        parse_json(data)
    assert caught.value.code == code


@pytest.mark.parametrize("reading,code", [(float("nan"), "non_finite"), ("\ud800", "invalid_json")])
def test_indented_json_checks_tuple_items_at_their_array_index(reading, code):
    with pytest.raises(ContractError) as caught:
        indented_bytes({"samples": [(1, reading)]})
    assert (caught.value.code, caught.value.path) == (code, "$.samples[0][1]")


def test_a_contract_error_survives_pickling():
    """A worker process's refusal reaches the parent as itself, not as a broken process pool."""
    import pickle

    error = pickle.loads(pickle.dumps(ContractError("out_of_range", "$.depth_m", "past the backing")))
    assert (type(error), error.code, error.path, error.detail) == (ContractError, "out_of_range", "$.depth_m",
                                                                   "past the backing")
    assert str(error) == "out_of_range at $.depth_m: past the backing"


def test_canonical_bytes_remain_browser_compatible():
    value = {"\ue000": 1, "\U00010000": [1.0, 1e-7, 1e-6, 1e20, 1e21]}
    assert canonical_bytes(value) == '{"𐀀":[1,1e-7,0.000001,100000000000000000000,1e+21],"":1}'.encode()


def test_bare_clone_shared_imports_are_stdlib_and_read_only(tmp_path):
    program = '''
import sys
sys.path.insert(0, sys.argv[1])
import tatbot_cli
from tatbot_contracts.body import load_spec
from tatbot_contracts.canonical import canonical_digest
spec, digest = load_spec(__import__('pathlib').Path(sys.argv[2]))
assert canonical_digest(spec) == digest
assert not {'numpy', 'torch', 'soma'} & set(sys.modules)
'''
    result = subprocess.run([
        sys.executable, "-S", "-c", program, str(REPO / "scripts/lib"),
        str(REPO / "config/body-models/mhr-soma-v1.json"),
    ], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())


def test_spec_reader_refuses_utf16_and_special_file_without_blocking(tmp_path):
    spec = (REPO / "config/body-models/mhr-soma-v1.json").read_text()
    path = tmp_path / "spec.json"
    path.write_bytes(spec.encode("utf-16"))
    with pytest.raises(body.BodyCacheError) as caught:
        body.load_spec(path)
    assert caught.value.code == "invalid_spec"
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(body.BodyCacheError) as caught:
        body.load_spec(path)
    assert caught.value.code == "invalid_spec"
