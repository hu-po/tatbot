"""The ros check's build cache keeps its most recently used builds and nothing another check holds."""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCE = (REPO / "scripts/check").read_text()


def function(name):
    return re.search(rf"^{name}\(\).*?^}}\n(?=\n|$)", SOURCE, re.M | re.S).group()


def constant(name):
    return re.search(rf"^{name}=.*$", SOURCE, re.M).group()


HELPERS = "\n".join([
    "set -uo pipefail",
    'have() { command -v "$1" >/dev/null 2>&1; }',
    constant("ROS_CACHE_KEEP_DEFAULT"), constant("ROS_CACHE_LOW_MIB"),
    function("ros_cache_prune"), function("ros_cache_space"), function("ros_cache_open"),
])


def build(root, name, age_s):
    """A build dir last used <age_s> ago, with a package tree inside it."""
    path = root / name
    (path / "build/pkg").mkdir(parents=True)
    (path / "build/pkg/out.o").write_bytes(b"x")
    stamp = path / ".last_used"
    stamp.touch()
    when = 1_700_000_000 - age_s
    for entry in (path / "build/pkg/out.o", path / "build/pkg", path / "build", stamp, path):
        os.utime(entry, (when, when))
    return path


def bash(code, tmp_path, **env):
    tools = tmp_path / "bin"
    full = {k: v for k, v in os.environ.items() if not k.startswith("TATBOT_ROS_CHECK_")}
    full.update(PATH=f"{tools}:{os.environ['PATH']}", **env)
    return subprocess.run(["bash", "-c", HELPERS + "\n" + code], cwd=tmp_path, env=full,
                          capture_output=True, text=True, timeout=10)


def fake_df(tmp_path, free_mib):
    tools = tmp_path / "bin"
    tools.mkdir(exist_ok=True)
    df = tools / "df"
    df.write_text("#!/bin/bash\necho 'Filesystem 1048576-blocks Used Available Capacity Mounted on'\n"
                  f"echo \"fake 936000 1 {free_mib} 99% /\"\n")
    df.chmod(0o755)


def hexes(n):
    return [hashlib.sha256(str(i).encode()).hexdigest()[:12] for i in range(n)]


def test_prune_keeps_newest_hash_dirs_and_every_other_entry(tmp_path):
    root = tmp_path / "cache"
    names = hexes(6)
    dirs = [build(root, name, age_s=3600 * i) for i, name in enumerate(names)]  # dirs[0] newest
    others = [root / "opencv-4.11.0.86", root / "not-a-build", root / "ABCDEF012345",
              root / (names[0] + "0"), root / "0123456789ab.lock"]
    for path in others[:4]:
        build(root, path.name, age_s=10 ** 6)
    others[4].touch()
    (root / "fedcba987654").write_text("a file, not a build")  # hex name, not a dir
    result = bash(f'ros_cache_prune "{root}" "{dirs[0]}" 3', tmp_path)
    assert result.returncode == 0, result.stderr
    assert [d.exists() for d in dirs] == [True, True, True, False, False, False]
    assert all(path.exists() for path in others)
    assert (root / "fedcba987654").is_file()
    assert "pruned 3 least recently used" in result.stdout


def test_prune_never_deletes_base_even_when_oldest(tmp_path):
    root = tmp_path / "cache"
    dirs = [build(root, name, age_s=3600 * i) for i, name in enumerate(hexes(3))]
    result = bash(f'ros_cache_prune "{root}" "{dirs[-1]}" 1', tmp_path)
    assert result.returncode == 0, result.stderr
    assert [d.exists() for d in dirs] == [True, False, True]


def test_prune_skips_a_build_another_check_holds(tmp_path):
    root = tmp_path / "cache"
    dirs = [build(root, name, age_s=3600 * i) for i, name in enumerate(hexes(4))]
    with open(f"{dirs[3]}.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_SH)
        result = bash(f'ros_cache_prune "{root}" "{dirs[0]}" 1', tmp_path)
    assert result.returncode == 0, result.stderr
    assert [d.exists() for d in dirs] == [True, False, False, True]
    assert Path(f"{dirs[1]}.lock").exists()  # lock files stay: a waiting check never locks a stale inode


def test_keep_zero_disables_and_invalid_keep_prunes_nothing(tmp_path):
    root = tmp_path / "cache"
    dirs = [build(root, name, age_s=3600 * i) for i, name in enumerate(hexes(5))]
    result = bash(f'ros_cache_prune "{root}" "{dirs[0]}" 0', tmp_path)
    assert result.returncode == 0 and result.stdout == ""
    for keep in ("-1", "two", "", "3x"):
        result = bash(f'ros_cache_prune "{root}" "{dirs[0]}" "{keep}"', tmp_path)
        assert result.returncode == 0, result.stderr
        assert "is not a whole number; nothing pruned" in result.stdout
    assert all(d.exists() for d in dirs)


def test_open_stamps_its_own_build_and_honors_keep(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    cache = tmp_path / "xdg/tatbot-check-ros"
    dirs = [build(cache, name, age_s=3600 * i) for i, name in enumerate(hexes(5))]
    fake_df(tmp_path, 10 ** 6)
    result = bash(f'cd "{checkout}" && ros_cache_open && echo "base=$ROS_BASE lock=$ROS_LOCK"', tmp_path,
                  XDG_CACHE_HOME=str(tmp_path / "xdg"), TATBOT_ROS_CHECK_KEEP="3")
    assert result.returncode == 0, result.stderr
    own = cache / hashlib.sha256(str(checkout).encode()).hexdigest()[:12]
    assert f"base={own} lock=" in result.stdout and not result.stdout.rstrip().endswith("lock=")
    assert (own / ".last_used").exists() and Path(f"{own}.lock").exists()
    assert [d.exists() for d in dirs] == [True, True, False, False, False]  # own build is the third kept
    assert "WARNING" not in result.stdout


def test_open_with_explicit_dir_touches_neither_cache(tmp_path):
    cache = tmp_path / "xdg/tatbot-check-ros"
    dirs = [build(cache, name, age_s=3600 * i) for i, name in enumerate(hexes(6))]
    custom = tmp_path / "shm/ros-check"
    fake_df(tmp_path, 10 ** 6)
    result = bash('ros_cache_open && echo "base=$ROS_BASE lock=[$ROS_LOCK]"', tmp_path,
                  XDG_CACHE_HOME=str(tmp_path / "xdg"), TATBOT_ROS_CHECK_DIR=str(custom),
                  TATBOT_ROS_CHECK_KEEP="1")
    assert result.returncode == 0, result.stderr
    assert f"base={custom} lock=[]" in result.stdout
    assert all(d.exists() for d in dirs)
    assert not custom.exists() and not list(cache.glob("*.lock"))


def test_low_disk_warning_names_the_remedies(tmp_path):
    fake_df(tmp_path, 1200)
    result = bash(f'ros_cache_space "{tmp_path}/missing/build"', tmp_path, TATBOT_ROS_CHECK_KEEP="2")
    assert result.returncode == 0, result.stderr
    assert "only 1200 MiB free" in result.stdout
    assert "TATBOT_ROS_CHECK_DIR=/dev/shm/" in result.stdout and "TATBOT_ROS_CHECK_KEEP (now 2)" in result.stdout
    fake_df(tmp_path, 6000)
    assert bash(f'ros_cache_space "{tmp_path}"', tmp_path).stdout == ""
