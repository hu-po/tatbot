"""Fleet map selection when building tatbot-bus."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

BUILD_SCRIPT = Path(__file__).resolve().parents[2] / "rust/tatbot-bus/build.rs"


@pytest.mark.skipif(not shutil.which("rustc"), reason="requires rustc")
def test_broken_deployment_map_does_not_select_the_example(tmp_path):
    manifest = tmp_path / "rust/tatbot-bus"
    manifest.mkdir(parents=True)
    config = tmp_path / "config"
    (config / "examples").mkdir(parents=True)
    (config / "examples/nodes.json").write_text("{}")
    (config / "nodes.json").symlink_to("missing-map.json")

    build = tmp_path / "build-script"
    subprocess.run(["rustc", BUILD_SCRIPT, "-o", build], check=True)
    result = subprocess.run([build], env={**os.environ, "CARGO_MANIFEST_DIR": str(manifest)},
                            capture_output=True, text=True)
    assert result.returncode != 0, result.stdout
    assert "config/nodes.json" in result.stderr


@pytest.mark.skipif(not shutil.which("cargo"), reason="requires cargo")
@pytest.mark.parametrize("initial_symlink", [False, True], ids=["regular", "symlink"])
def test_incremental_build_follows_replaced_fleet_map(tmp_path, initial_symlink):
    crate = tmp_path / "rust/tatbot-bus"
    (crate / "src").mkdir(parents=True)
    shutil.copyfile(BUILD_SCRIPT, crate / "build.rs")
    (crate / "Cargo.toml").write_text('[package]\nname = "probe"\nversion = "0.1.0"\nedition = "2021"\n')
    (crate / "src/main.rs").write_text('fn main() { print!("{}", include_str!(env!("TATBOT_NODES_JSON"))); }')
    config = tmp_path / "config"
    config.mkdir()
    selected = config / "nodes.json"
    first = tmp_path / "first.json" if initial_symlink else selected
    second = tmp_path / "second.json"
    first.write_text('{"first":{"roles":["operator"]}}')
    second.write_text('{"second":{"roles":["operator"]}}')
    if initial_symlink:
        selected.symlink_to(first)

    def embedded_map():
        return subprocess.check_output(
            ["cargo", "run", "--offline", "--quiet", "--target-dir", tmp_path / "target"], cwd=crate, text=True
        )

    assert embedded_map() == first.read_text()
    replacement = config / "next"
    replacement.symlink_to(second)
    replacement.replace(selected)
    assert embedded_map() == second.read_text()
