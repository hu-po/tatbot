"""Exercise both sides of track shadow with synthetic logs and a local stand-in for SSH."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import track_reading
import track_replay as replay
import track_shadow as shadow
import track_shadow_store as store
import tracker_catalogue
from test_track_replay import _projected_dense_matcher, _write_synthetic_run

RUN = "20000101T000000Z-arm-abcd"
MAP = {"arm": {"roles": ["ros"], "ssh": "arm", "checkout": str(shadow.REPO)},
       "compute": {"roles": ["ci-general"], "ssh": "compute"}}


def executable(path, script):
    path.write_text("#!/bin/sh\nset -eu\n" + script)
    path.chmod(0o755)


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    # No ssh socket, hardware, recorded person's frames or GPU is needed.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable(bin_dir / "ssh", """
while test "$1" = -o; do shift 2; done
test "$1" = arm
shift
exec /bin/sh -c "$*"
""")
    activity = tmp_path / "processes"
    activity.touch()
    executable(bin_dir / "ps", 'cat "$SHADOW_TEST_PS"\n')
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("SHADOW_TEST_PS", str(activity))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TATBOT_NODE", "compute")
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path / "logs"))
    monkeypatch.setattr(shadow.nodes, "load", lambda _: MAP)
    monkeypatch.setattr(shadow.gpu_lease, "acquire", lambda *a, **kw: shadow.gpu_lease.Lease())
    run = tmp_path / "logs" / "ros-draw" / RUN
    run.mkdir(parents=True)
    meta = {"workflow": "ros-draw", "run_id": RUN, "status": "ok", "ended_at": "2000-01-01T00:00:10Z"}
    (run / "meta.json").write_text(json.dumps(meta))
    return run, activity


@pytest.mark.parametrize("local_output", [False, True], ids=["owner", "read-only-source"])
def test_shadow_selective_capped_round_trip_and_cached_retry(fleet, monkeypatch, capsys, tmp_path, local_output):
    cv2 = pytest.importorskip("cv2")
    run, _ = fleet
    meta = store.finished(run)
    motion, *_ = _write_synthetic_run(cv2, run)
    meta.update(json.loads((run / "meta.json").read_text()))
    (run / "meta.json").write_text(json.dumps(meta))
    sheet = shadow.REPO / "config/tools/lutin-3rl-bugpin.yaml"
    (run / "program.json").write_text(json.dumps({"resources": [{"tool": {
        "id": sheet.stem, "datasheet_sha256": hashlib.sha256(sheet.read_bytes()).hexdigest()}}]}))
    (run / "bag").mkdir()
    (run / "bag" / "bag.mcap").touch()
    (run / "track" / "unrelated.bin").touch()
    (run / "other.json").touch()
    (run / "page.json").symlink_to(run / "other.json")
    original = shadow.checked_process
    transfers = []
    scratch = []

    def execute(argv, watchers, **kw):
        if argv[0] == "rsync":
            assert argv[:3] == ["rsync", "-a", "--bwlimit=5000"]
            transfers.append(argv)
            return original(argv, watchers, **kw)
        assert argv[1] == str(shadow.REPLAY) and argv[-1] == "cuda"
        copied = kw["cwd"] / argv[2]
        assert {p.name for p in copied.iterdir()} == {"track", "track.jsonl", "events.jsonl", "meta.json", "program.json"}
        assert {p.suffix for p in (copied / "track").iterdir()} == {".png", ".npz"}
        scratch.append(copied.parent)
        with monkeypatch.context() as local:
            local.chdir(kw["cwd"])
            assert replay.main(argv[2:]) == 0

    monkeypatch.setattr(shadow, "checked_process", execute)
    monkeypatch.setattr(replay, "LoFTRMatcher", lambda **_: _projected_dense_matcher(motion))
    out = tmp_path / "shadow-products" if local_output else None
    products = out / RUN if local_output else run
    expected_transfers = 1 if local_output else 2
    parent_mtime = run.parent.stat().st_mtime_ns
    run_mtime = run.stat().st_mtime_ns
    shadow.shadow(RUN, sys.executable, 0, {}, out)
    printed = capsys.readouterr().out
    product, = products.glob("track-shadow-*")
    assert {p.name for p in product.iterdir()} == {"readings.jsonl", "summary.json"}
    summary = json.loads((product / "summary.json").read_text())
    assert summary["scoreboard_line"] in printed
    assert summary["summary"]["pairwise_sigma_mm"]["print"]["skin"]["pairs"] == 1
    pair, = summary["pairs"]
    assert pair["skin_strain"] < replay.SKIN_MAX_STRAIN and pair["skin_contains_pen"]
    assert summary["methods"] == ["print", "skin", "ink"]
    rows = list(track_reading.read_readings((product / "readings.jsonl").read_text().splitlines(), tracker_catalogue.load()))
    assert sorted(r["tracker"] for r in rows) == ["skin_dense", "tattoo_ink_dense"]
    assert all(r["mode"] == "shadow" and r["ran"] == "post_run" for r in rows)
    assert summary["reading_counts"] == {"skin_dense": 1, "tattoo_ink_dense": 1}
    assert summary["null_sigma_counts"] == {"skin_dense": 1, "tattoo_ink_dense": 1}
    skin, = (r for r in rows if r["tracker"] == "skin_dense")
    assert skin["count"] >= 300 and skin["context"]["tool"] == "rotary_pen" and skin["sigma_m"] is None
    assert not any(p.exists() for p in scratch)
    assert not list(run.parent.glob(".track-shadow-*"))

    with monkeypatch.context() as no_gpu:
        no_gpu.setattr(shadow.gpu_lease, "acquire", lambda *a, **kw: pytest.fail("cache hit acquired GPU"))
        shadow.shadow(RUN, sys.executable, 0, {}, out)
    assert "already replayed (no-op)" in capsys.readouterr().out
    assert len(transfers) == expected_transfers

    meta["tracking_modes"] = {"skin_dense": "off", "tattoo_ink_dense": "shadow", "skin_sift": "fused"}
    (run / "meta.json").write_text(json.dumps(meta))
    shadow.shadow(RUN, sys.executable, 0, {}, out)
    other, = set(products.glob("track-shadow-*")) - {product}
    assert json.loads((other / "summary.json").read_text())["reading_counts"] == {"tattoo_ink_dense": 1}
    assert json.loads((product / "summary.json").read_text()) == summary
    assert len(transfers) == 2 * expected_transfers and not any(p.exists() for p in scratch)
    if local_output:
        assert (run.parent.stat().st_mtime_ns, run.stat().st_mtime_ns) == (parent_mtime, run_mtime)


@pytest.mark.parametrize(("changes", "reason"), [
    ({"status": "running"}, "unfinished"), ({"status": "invented"}, "unfinished"),
    ({"workflow": "ros-touch"}, "requested ros-draw"), ({"run_id": RUN + "x"}, "requested ros-draw"),
])
def test_refuse_before_transfer(fleet, changes, reason, capfd):
    run, _ = fleet
    (run / "meta.json").write_text(json.dumps(store.finished(run) | changes))
    with pytest.raises(subprocess.CalledProcessError):
        shadow.shadow(RUN, sys.executable, 0, {})
    assert reason in capfd.readouterr().err
    assert not list(run.parent.glob(".track-shadow-*"))


def test_draw_guard_exclusive_and_cancels_work_already_in_progress(fleet, tmp_path, capfd):
    _, activity = fleet
    with shadow.owner_session(MAP, "arm", "", True) as first:
        with pytest.raises(subprocess.CalledProcessError) as busy, shadow.owner_session(MAP, "arm", "", True):
            pytest.fail("second copy admitted")
        assert busy.value.returncode == 6
        activity.write_text("ros2 run tatbot_session client draw program\n")
        with pytest.raises(subprocess.CalledProcessError) as stopped:
            shadow.checked_process([sys.executable, "-c", "import time; time.sleep(10)"], [first])
        assert stopped.value.returncode == 6
    with pytest.raises(subprocess.CalledProcessError) as before:
        shadow.shadow(RUN, sys.executable, 0, {})
    assert before.value.returncode == 6
    assert "draw in flight" in capfd.readouterr().err
    activity.write_text("/usr/bin/rsync --server --sender -logDtpre . /data/\n")
    with pytest.raises(subprocess.CalledProcessError) as copying:
        shadow.shadow(RUN, sys.executable, 0, {})
    assert copying.value.returncode == 6


def test_idle_covers_ros_motion_and_ignores_unrelated_argv(fleet):
    _, activity = fleet
    activity.write_text(
        'grep "client draw" notes.txt\n'
        'python3 -c \'print("ros2 run tatbot_session client draw")\'\n'
        "ros2 run tatbot_session client status --json\n"
    )
    store.idle()
    for line in (
        "ros2 run tatbot_session client draw /opt/tatbot-ros/inbox/p.json",
        "/usr/bin/python3 /opt/tatbot-ros/install/tatbot_session/lib/tatbot_session/client touch --probe",
        "ros2 run tatbot_session client views --out /tmp/v",
        "ros2 run tatbot_session client jog --joint 0 --delta=0.02",
        "timeout 150 ros2 run tatbot_session client land",
        "ros2 run tatbot_calib sweep --station /tmp/s.json",
        "/usr/bin/python3 /opt/tatbot-ros/install/tatbot_calib/lib/tatbot_calib/register --adopt",
        "ros2 bag record -s mcap --include-hidden-topics -o /tmp/bag",
    ):
        activity.write_text(line + "\n")
        with pytest.raises(BlockingIOError, match="draw in flight"):
            store.idle()
    sender = "tatbot-shadow-sender --server --sender -slogDtpre\n"
    activity.write_text(sender)
    with pytest.raises(BlockingIOError, match="shadow copy"):
        store.idle()
    store.idle(allow_own_sender=True)
    activity.write_text(sender + sender)
    with pytest.raises(BlockingIOError, match="shadow copy"):
        store.idle(allow_own_sender=True)


def test_snapshot_changed_or_partial_upload_never_publishes(fleet):
    run, _ = fleet
    for resume in (False, True):
        with shadow.owner_session(MAP, "arm", RUN, True) as proc:
            state = shadow.inspect_run(proc, {})
            staged = Path(state["staging"])
            (staged / "summary.json").write_text(json.dumps({"identity": state["identity"]}))
            if resume:
                (staged / "readings.jsonl").touch()
                (run / "meta.json").write_text(json.dumps(store.finished(run) | {"status": "running"}))
            proc.stdin.write("publish\n")
            proc.stdin.flush()
            with pytest.raises(subprocess.CalledProcessError):
                shadow.reply(proc)
        assert not Path(state["product"]).exists() and not staged.exists()


def test_failure_removes_fetched_frames_and_owner_stage(fleet, monkeypatch):
    run, _ = fleet
    scratch = []

    def fail_transfer(argv, watchers, **kw):
        dest = Path(argv[-1])
        scratch.append(dest)
        (dest / "private.png").touch()
        raise subprocess.CalledProcessError(23, "rsync")

    monkeypatch.setattr(shadow, "checked_process", fail_transfer)
    with pytest.raises(subprocess.CalledProcessError):
        shadow.shadow(RUN, sys.executable, 0, {})
    assert scratch and not scratch[0].parent.exists()
    assert not list(run.glob("track-shadow-*")) and not list(run.parent.glob(".track-shadow-*"))


def test_run_owner_paths_and_identity(fleet, monkeypatch, tmp_path):
    run, _ = fleet
    (run.parent / (RUN[:-4] + "1234")).symlink_to(run)
    with pytest.raises(subprocess.CalledProcessError):
        shadow.shadow(RUN[:-4] + "1234", sys.executable, 0, {})
    with pytest.raises(ValueError, match="exact run ID"):
        shadow.shadow("../" + RUN, sys.executable, 0, {})
    with pytest.raises(ValueError, match="missing SSH target"):
        shadow.shadow(RUN.replace("arm", "absent"), sys.executable, 0, {})
    monkeypatch.setenv("TATBOT_NODE", "arm")
    with pytest.raises(ValueError, match="non-ROS"):
        shadow.shadow(RUN, sys.executable, 0, {})
    base = shadow.settings(0, {}, sys.executable)
    assert base["catalogue_sha256"] == hashlib.sha256((shadow.REPO / "config/trackers.yaml").read_bytes()).hexdigest()
    for settings in (base, {**base, "seed": 1}, {**base, "catalogue_sha256": "changed"}):
        with shadow.owner_session(MAP, "arm", RUN, True) as proc:
            state = shadow.inspect_run(proc, settings)
            if settings == base:
                first = state["product"]
            else:
                assert state["product"] != first
    assert not list(run.parent.glob(".track-shadow-*"))


def test_recorded_modes_select_only_shadow_trackers():
    assert shadow.shadow_methods({"skin_dense": "off", "tattoo_ink_dense": "shadow", "skin_sift": "fused"}) == ["print", "ink"]
    with pytest.raises(ValueError, match="tracking_modes"):
        shadow.shadow_methods({})


def test_abrupt_client_exit_erases_frame_scratch(tmp_path):
    program = """from track_shadow import frame_scratch
import time
with frame_scratch() as scratch:
    (scratch / "private.png").touch()
    print(scratch, flush=True)
    time.sleep(30)
"""
    env = {**os.environ, "PYTHONPATH": str(shadow.REPLAY.parent), "TMPDIR": str(tmp_path)}
    with subprocess.Popen([sys.executable, "-c", program], env=env, stdout=subprocess.PIPE, text=True) as client:
        try:
            scratch = Path(client.stdout.readline().strip())
            assert scratch.parent == tmp_path and (scratch / "private.png").is_file()
        finally:
            client.kill()
            client.wait()
    deadline = time.monotonic() + 5
    while scratch.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not scratch.exists()


def test_frame_scratch_cleans_up_when_cleaner_is_killed(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    real_popen = subprocess.Popen
    cleaners = []

    def track_popen(*args, **kw):
        proc = real_popen(*args, **kw)
        cleaners.append(proc)
        return proc

    monkeypatch.setattr(shadow.subprocess, "Popen", track_popen)
    with shadow.frame_scratch() as scratch:
        (scratch / "private.png").touch()
        cleaners[0].kill()
        cleaners[0].wait()
    assert not scratch.exists()


def test_shadow_cli_gpu_effect_exit_codes_and_stable_cache_key(fleet, monkeypatch, tmp_path):
    run, activity = fleet
    explained = json.loads(subprocess.check_output(
        [sys.executable, str(shadow.REPO / "scripts/lib/tatbot_cli"), "--explain", "--json", "track", "shadow"],
        text=True,
    ))
    assert explained["requirements"]["gpu"] is True and "gpu" in explained["effects"]

    monkeypatch.setattr(sys, "argv", ["track_shadow.py", RUN, "--python", sys.executable])
    monkeypatch.setenv("TATBOT_NODE", "arm")
    assert shadow.main() == 4
    monkeypatch.setenv("TATBOT_NODE", "compute")

    # SSH unreachable (exit 255) maps to CLI exit 5.
    monkeypatch.setattr(shadow, "owner_session", lambda *a, **kw: (_ for _ in ()).throw(
        subprocess.CalledProcessError(255, "log owner")))
    assert shadow.main() == 5

    # Unrelated git commit does not change the cache identity key.
    monkeypatch.setattr(shadow.runlog, "_run", lambda *a, **kw: "1" * 40)
    first = shadow.settings(0, {}, sys.executable)
    monkeypatch.setattr(shadow.runlog, "_run", lambda *a, **kw: "2" * 40)
    assert shadow.settings(0, {}, sys.executable) == first
    assert "revision" not in first


def test_shadow_cli_exits_5_on_host_gpu_unavailable_and_preserves_busy_and_usage(fleet, monkeypatch, capsys):
    run, _ = fleet
    monkeypatch.setattr(sys, "argv", ["track_shadow.py", RUN, "--python", sys.executable])

    # Host GPU unreadable -> exit 5, clean message without traceback, no staging leftovers.
    def fail_unreadable(*_a, **_kw):
        raise shadow.gpu_lease.MemoryUnreadableError(
            "nvidia-smi exit 18: Failed to initialize NVML: Driver/library version mismatch "
            "(driver/library mismatch: reboot the node)"
        )

    monkeypatch.setattr(shadow.gpu_lease, "acquire", fail_unreadable)
    assert shadow.main() == 5
    err = capsys.readouterr().err
    assert "host GPU unavailable:" in err
    assert "nvidia-smi exit 18" in err
    assert "(driver/library mismatch: reboot the node)" in err
    assert "Traceback" not in err
    assert not list(run.parent.glob(".track-shadow-*"))

    # Busy GPU lease -> exit 6 preserved.
    def fail_busy(*_a, **_kw):
        raise BlockingIOError("GPU lease busy: 1/1 slots held")

    monkeypatch.setattr(shadow.gpu_lease, "acquire", fail_busy)
    assert shadow.main() == 6
    busy_err = capsys.readouterr().err
    assert "GPU lease busy" in busy_err and "host GPU unavailable:" not in busy_err

    # Non-host-fault ValueError (request > budget) -> exit 1 preserved.
    def fail_over_budget(*_a, **_kw):
        raise ValueError("4096 MiB can never be granted here: the lease hands out at most 2048 MiB")

    monkeypatch.setattr(shadow.gpu_lease, "acquire", fail_over_budget)
    assert shadow.main() == 1
    budget_err = capsys.readouterr().err
    assert "4096 MiB can never be granted here" in budget_err and "host GPU unavailable:" not in budget_err


def test_send_frames_busy_surfaces_exit_6_and_watcher_guards(fleet, monkeypatch, tmp_path):
    run, activity = fleet
    # 1. checked_process kills its child process group promptly when the watcher exits.
    with shadow.owner_session(MAP, "arm", "", True) as watcher:
        activity.write_text("ros2 run tatbot_session client draw program\n")
        started = time.monotonic()
        with pytest.raises(subprocess.CalledProcessError) as stopped:
            shadow.checked_process([sys.executable, "-c", "import time; time.sleep(10)"], [watcher])
        assert stopped.value.returncode == 6 and time.monotonic() - started < 2.0
    activity.write_text("")

    # 2. A draw detected by send_frames (rsync exits 12) still surfaces exit 6 via the watcher.
    with shadow.owner_session(MAP, "arm", RUN, True) as watcher:
        state = shadow.inspect_run(watcher, {})
        activity.write_text("ros2 run tatbot_session client draw program\n")
        dest = tmp_path / "dest"
        dest.mkdir()
        with pytest.raises(subprocess.CalledProcessError) as busy:
            shadow.checked_process(shadow.transfer(MAP, "arm", dest, state["source"], fetch=True), [watcher])
        assert busy.value.returncode == 6
    activity.write_text("")

    # 3. Pre-publish idle check refuses a draw started right before publish, and staging rejects extra files.
    with shadow.owner_session(MAP, "arm", RUN, True) as proc:
        state = shadow.inspect_run(proc, {})
        staged = Path(state["staging"])
        (staged / "readings.jsonl").touch()
        (staged / "summary.json").write_text(json.dumps({"identity": state["identity"]}))
        (staged / "private.png").touch()
        with pytest.raises(ValueError, match="incomplete shadow product"):
            store.product_summary(staged, state["identity"])
        (staged / "private.png").unlink()
        with pytest.raises(ValueError, match="wrong identity"):
            store.product_summary(staged, {**state["identity"], "seed": 999})
        activity.write_text("ros2 run tatbot_session client jog --joint 0 --delta=0.01\n")
        proc.stdin.write("publish\n")
        proc.stdin.flush()
        with pytest.raises(subprocess.CalledProcessError) as pub_busy:
            shadow.reply(proc)
        assert pub_busy.value.returncode == 6
    activity.write_text("")

    # 4. Inode replacement of run directory before publish is refused.
    with shadow.owner_session(MAP, "arm", RUN, True) as proc:
        state = shadow.inspect_run(proc, {})
        staged = Path(state["staging"])
        (staged / "readings.jsonl").touch()
        (staged / "summary.json").write_text(json.dumps({"identity": state["identity"]}))
        backup = run.with_name(RUN + ".old")
        run.rename(backup)
        run.mkdir()
        (run / "meta.json").write_text((backup / "meta.json").read_text())
        proc.stdin.write("publish\n")
        proc.stdin.flush()
        with pytest.raises(subprocess.CalledProcessError):
            shadow.reply(proc)
        assert not Path(state["product"]).exists()
