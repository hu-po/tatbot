"""Git provenance in visiond's Rerun session metadata."""

import shutil
import subprocess
from pathlib import Path

import pytest

BUILD_SCRIPT = Path(__file__).resolve().parents[2] / "rust/visiond/build.rs"


@pytest.mark.skipif(not shutil.which("rustc"), reason="requires rustc")
def test_commit_in_linked_worktree_invalidates_visiond_build_stamp(tmp_path, monkeypatch):
    monkeypatch.delenv("TATBOT_SOURCE_COMMIT", raising=False)
    build = tmp_path / "build-script"
    subprocess.run(["rustc", BUILD_SCRIPT, "-o", build], check=True)

    def git(directory, *args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
             "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
             "-C", directory, *args], text=True
        ).strip()

    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "commit", "-q", "--allow-empty", "-m", "base")
    checkout = tmp_path / "capture"
    git(tmp_path, "worktree", "add", "-q", "-b", "capture", checkout)
    directives = subprocess.check_output([build], cwd=checkout, text=True).splitlines()
    assert f"cargo:rustc-env=TATBOT_BUILD_GIT_SHA={git(checkout, 'rev-parse', 'HEAD')}" in directives
    prefix = "cargo:rerun-if-changed="
    watched = [checkout / line.removeprefix(prefix) for line in directives if line.startswith(prefix)]
    before = [path.read_bytes() for path in watched]

    git(checkout, "commit", "-q", "--allow-empty", "-m", "capture revision")
    assert before != [path.read_bytes() for path in watched], watched
