#!/usr/bin/env python3
"""Pin the run-log layout and banner format to what the docs promise.

    uvx --with pytest pytest -q scripts/tests/test_runlog.py

AGENTS.md tells agents to `grep tatbot-run` and describes the run directory,
and the LAYOUT block in tatbot_runlog.py names every file a run writes. Those
are claims made TO agents, so they are the ones worth a test — if the writer drifts from them, an
agent follows an instruction that no longer works and falls back to asking a
human for terminal output, which is the whole failure this system exists to
end.

Runs from scripts/githooks/pre-commit when the log system is touched.
"""

import json
import logging
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import tatbot_runlog as rl  # noqa: E402

SRC = Path(rl.__file__).read_text()


def test_git_metadata_keeps_the_first_unstaged_filename(tmp_path):
    git = ["git", "-C", str(tmp_path), "-c", "core.hooksPath=/dev/null"]
    subprocess.run([*git, "init", "-q"], check=True)
    source = tmp_path / "settings.json"
    source.write_text("{}\n")
    subprocess.run([*git, "add", source.name], check=True)
    subprocess.run([*git, "-c", "user.name=test", "-c", "user.email=test@example.org",
                    "commit", "-qm", "initial"], check=True)
    source.write_text('{"enabled": true}\n')
    assert rl._git_meta(tmp_path)["dirty_files"] == [source.name]


def test_archive_release_uses_its_checked_in_log_policy(tmp_path, monkeypatch):
    release = tmp_path / "release" / "source"
    lib = release / "scripts" / "lib" / "tatbot_runlog.py"
    lib.parent.mkdir(parents=True)
    lib.write_text("# archived logger\n")
    (release / "scripts" / "tatbot").write_text("# archived CLI\n")
    (release / "AGENTS.md").write_text("# Repository Guidelines\n")
    (release / "config").mkdir()
    policy = {"log_root": str(tmp_path / "fleet-logs"),
              "workflows": {"fleet-service": {"keep_runs": 17}}}
    (release / "config" / "runlog.json").write_text(json.dumps(policy))
    monkeypatch.setattr(rl, "__file__", str(lib))
    monkeypatch.setenv("HOME", str(tmp_path / "account"))
    assert rl._repo_root() == release
    cfg = rl.load_config()
    assert cfg["log_root"] == policy["log_root"]
    assert cfg["workflows"]["fleet-service"]["keep_runs"] == 17
    # A directory with a coincidental AGENTS/config pair is not a source tree.
    (release / "scripts" / "tatbot").unlink()
    assert rl._repo_root() is None


def test_ci_archive_uses_pinned_policy_and_preserves_per_node_overrides(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    trusted = runtime / "trusted"
    lib = trusted / "scripts/lib/tatbot_runlog.py"
    lib.parent.mkdir(parents=True)
    lib.write_text("# installed trusted logger\n")
    (trusted / "config").mkdir()
    (trusted / "config/runlog.json").write_text(json.dumps({"default": {"keep_runs": 17}}))
    marker = runtime / "installed-policy.json"
    marker.write_text("{}")
    account = tmp_path / "account"
    override = account / ".config/tatbot/runlog.json"
    override.parent.mkdir(parents=True)
    override.write_text(json.dumps({"default": {"keep_days": 2}}))
    monkeypatch.setattr(rl, "__file__", str(lib))
    monkeypatch.setenv("HOME", str(account))
    assert rl._repo_root() == trusted
    assert rl.load_config()["default"] == {"class": "text", "keep_days": 2, "keep_runs": 17}
    marker.unlink()
    assert rl._repo_root() is None


def _layout_block() -> str:
    start = SRC.index("# BEGIN LAYOUT")
    end = SRC.index("# END LAYOUT")
    return SRC[start:end]


def test_run_dir_matches_documented_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    run = rl.init("selftest", prune_first=False, emit_banner=False)
    (run.dir / "flight-test.csv").write_text("t_mono\n0.0\n")
    run.artifact(run.path("flight-test.csv"))
    run.finalize(0)

    produced = {p.name for p in run.dir.iterdir()}
    documented = set(re.findall(r"^#   (\S+?)\s{2,}", _layout_block(), re.M))
    # Everything the run actually wrote must be named in the doc block (the
    # block also names optional files, which is fine).
    undocumented = {n for n in produced if not n.startswith("flight-")} - documented
    assert not undocumented, f"run dir has undocumented entries: {undocumented}"

    meta = json.loads((run.dir / "meta.json").read_text())
    assert meta["status"] == "ok"
    assert meta["exit_code"] == 0
    assert meta["schema_version"] == rl.SCHEMA_VERSION
    assert meta["run_id"] == run.run_id


def test_run_id_is_self_locating():
    """AGENTS.md promises the node can be read out of a run id."""
    run_id = rl._mint_run_id("nodea")
    assert rl.RUN_ID_RE.match(run_id), run_id
    assert rl._node_of(run_id) == "nodea"
    # Sorting run ids must sort them by time; that is why they are UTC.
    ids = sorted([rl._mint_run_id("nodea"), "20200101T000000Z-nodea-0000"])
    assert ids[0] == "20200101T000000Z-nodea-0000"


def test_prune_refuses_everything_it_does_not_recognise(tmp_path):
    """The gate in front of ~300 GB of camera evidence. Refuse by default."""
    cfg = rl.load_config()
    cfg["log_root"] = str(tmp_path)
    wf = tmp_path / "vision"
    wf.mkdir(parents=True)

    def mk(name, meta=None, keep=False, write_meta=True):
        d = wf / name
        d.mkdir(parents=True, exist_ok=True)
        if write_meta:
            (d / "meta.json").write_text(json.dumps(
                meta or {"status": "ok", "ended_at": "2020-01-01T00:00:00.000Z"}))
        if keep:
            (d / "KEEP").touch()
        return d

    assert rl.why_not_deletable(mk("20200101T000000Z-nodeb-0001"), tmp_path, "vision", cfg) is None
    assert rl.why_not_deletable(mk("20200101T000000Z-nodeb-0002", keep=True), tmp_path, "vision", cfg) == "KEEP marker"
    assert rl.why_not_deletable(mk("20200101T000000Z-nodeb-0003", write_meta=False), tmp_path, "vision", cfg) == "meta.json unreadable"
    # Pre-runlog evidence is named like this.
    assert rl.why_not_deletable(mk("session-20260818_151612-poe"), tmp_path, "vision", cfg) == "name is not a run id"
    alive = mk("20200101T000000Z-nodeb-0004", {"status": "running", "started_at": "2020-01-01T00:00:00.000Z",
                                             "node": {"hostname": rl._node(), "pid": os.getpid()}})
    assert rl.why_not_deletable(alive, tmp_path, "vision", cfg) == "still running here"
    outside = tmp_path / "elsewhere" / "20200101T000000Z-nodeb-0005"
    outside.mkdir(parents=True)
    (outside / "meta.json").write_text("{}")
    assert rl.why_not_deletable(outside, tmp_path, "vision", cfg) == "outside the workflow directory"


def _aged_run(wf, name, days, *media):
    run = wf / name
    run.mkdir(parents=True)
    ended = (rl._utcnow() - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    (run / "meta.json").write_text(json.dumps({"status": "ok", "ended_at": ended}))
    (run / "console.log").write_text("what a citation reads")
    for path in media:
        (run / path).parent.mkdir(parents=True, exist_ok=True)
        (run / path).write_bytes(b"x" * 10)
    return run


@pytest.mark.parametrize("blocked", ["metadata", "index"])
def test_prune_keeps_run_when_its_retention_record_cannot_be_written(tmp_path, monkeypatch, blocked):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    cfg = rl.load_config()
    cfg["workflows"]["capture"] = {"keep_days": 1, "keep_runs": 0}
    run = _aged_run(tmp_path / "capture", "20200101T000000Z-nodeb-0001", 30)
    metadata = (run / "meta.json").read_bytes()
    archive = run.parent / ".pruned" / f"{run.name}.meta.json"
    obstacle = archive if blocked == "metadata" else tmp_path / "index.jsonl"
    obstacle.mkdir(parents=True)

    assert rl.prune("capture", cfg=cfg, dry_run=False) == []
    assert (run / "meta.json").read_bytes() == metadata
    assert (run / "console.log").read_text() == "what a citation reads"

    obstacle.rmdir()
    removed = rl.prune("capture", cfg=cfg, dry_run=False)
    assert [entry["run_id"] for entry in removed] == [run.name]
    assert not run.exists()
    assert json.loads(archive.read_text()) == json.loads(metadata)
    assert [(row["run_id"], row["status"]) for row in rl.index_runs()] == [(run.name, "pruned")]


def test_prune_strips_media_past_the_window_and_keeps_the_text(tmp_path, monkeypatch):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    cfg = rl.load_config()
    cfg["workflows"]["ros-draw"] = {"keep_days": 365, "keep_runs": 1, "media_days": 14, "media_keep_runs": 1,
                                    "media": ["bag*", "touches"]}
    wf = tmp_path / "ros-draw"
    heavy = ("bag/a.mcap", "bag-2/a.mcap", "touches/t.npz", "touches.txt")
    expired = _aged_run(wf, "20200101T000000Z-nodeb-0001", 400, *heavy)
    pinned = _aged_run(wf, "20200101T000000Z-nodeb-0002", 30, *heavy)
    (pinned / "KEEP").touch()
    aged = _aged_run(wf, "20200101T000000Z-nodeb-0003", 30, *heavy)
    recent = _aged_run(wf, "20200101T000000Z-nodeb-0004", 5, *heavy)
    newest = _aged_run(wf, "20200101T000000Z-nodeb-0005", 30, *heavy)  # media_keep_runs holds it whatever its age

    planned = rl.prune("ros-draw", cfg=cfg, dry_run=True, verbose=False)
    assert {e["run_id"]: e["bytes"] > 0 for e in planned} == {expired.name: True, aged.name: True}
    assert (aged / "bag").is_dir() and expired.is_dir()

    assert len(rl.prune("ros-draw", cfg=cfg, dry_run=False, verbose=False)) == 2
    assert not expired.exists()
    assert sorted(p.name for p in aged.iterdir()) == ["console.log", "meta.json", "touches.txt"]
    meta = json.loads((aged / "meta.json").read_text())
    assert meta["status"] == "ok" and meta["media_bytes_freed"] == 30 and meta["media_pruned_at"]
    for whole in (pinned, recent, newest):
        assert (whole / "bag-2/a.mcap").is_file() and (whole / "touches/t.npz").is_file()

    assert rl.prune("ros-draw", cfg=cfg, dry_run=False, verbose=False) == []


@pytest.mark.parametrize("patterns", [["bag*", "bag", "bag/*.mcap"], ["bag/*.mcap", "bag", "bag*"]])
def test_prune_strips_overlapping_media_globs_and_does_not_measure_symlink_targets(tmp_path, monkeypatch, patterns):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    cfg = rl.load_config()
    cfg["workflows"]["ros-draw"] = {"keep_days": 365, "keep_runs": 1, "media_days": 14, "media_keep_runs": 0,
                                    "media": patterns}
    external = tmp_path / "external"
    external.mkdir()
    secret = external / "keep.bin"
    secret.write_bytes(b"z" * 1000)

    run = _aged_run(tmp_path / "ros-draw", "20200101T000000Z-nodeb-0001", 30, "bag/a.mcap")
    link = run / "bag-link"
    link.symlink_to(external)
    link_size = link.lstat().st_size

    planned = rl.prune("ros-draw", cfg=cfg, dry_run=True, verbose=False)
    assert planned[0]["bytes"] == 10 + link_size
    stripped = rl.prune("ros-draw", cfg=cfg, dry_run=False, verbose=False)
    assert len(stripped) == 1
    assert stripped[0]["bytes"] == 10 + link_size
    assert not (run / "bag").exists() and not link.is_symlink()
    assert secret.read_bytes() == b"z" * 1000
    meta = json.loads((run / "meta.json").read_text())
    assert meta["media_bytes_freed"] == 10 + link_size and meta["media_pruned_at"]


def test_prune_counts_links_inside_a_media_directory_at_their_own_size(tmp_path, monkeypatch):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path / "logs"))
    cfg = rl.load_config()
    cfg["workflows"]["capture"] = {"keep_days": 365, "media_days": 1, "media": ["bag"]}
    run = _aged_run(rl.log_root() / "capture", "20200101T000000Z-nodeb-0001", 30, "bag/data")
    target = tmp_path / "recording"
    target.write_bytes(b"x" * 4096)
    bag = run / "bag"
    (bag / "file-link").symlink_to(target)
    (bag / "dir-link").symlink_to(tmp_path)
    (bag / "broken-link").symlink_to("gone")
    expected = sum(path.lstat().st_size for path in bag.iterdir())

    for dry_run in (True, False):
        entry, = rl.prune("capture", cfg=cfg, dry_run=dry_run)
        assert entry["bytes"] == expected
    assert not bag.exists() and target.stat().st_size == 4096
    assert json.loads((run / "meta.json").read_text())["media_bytes_freed"] == expected


def test_prune_leaves_adopted_runs_their_own_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    cfg = rl.load_config()
    cfg["workflows"]["ros-draw"] = {"keep_days": 365, "media_days": 14, "media": ["bag*"]}
    cfg["workflows"]["adopted"] = {"keep_days": 365}
    run = _aged_run(tmp_path / "ros-draw", "20200101T000000Z-nodeb-0001", 30, "bag/a.mcap")
    (run / rl.ADOPTED).write_text("{}")
    assert rl.prune("ros-draw", cfg=cfg, dry_run=False, verbose=False) == []
    assert (run / "bag/a.mcap").is_file()


def test_disabled_retention_keeps_expired_media(tmp_path, monkeypatch):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    cfg = rl.load_config()
    cfg["workflows"]["capture"] = {"enabled": False, "media_days": 1, "media": ["bag*"]}
    run = _aged_run(tmp_path / "capture", "20200101T000000Z-nodeb-0001", 30, "bag/a.mcap")

    rl.prune("capture", cfg=cfg, dry_run=False)
    assert (run / "bag/a.mcap").read_bytes() == b"x" * 10


def test_a_session_older_than_the_config_finds_nothing_new_to_delete():
    """`tatbot ros deploy` lands the config under a running session, whose older prune reads only keep_days and
    keep_runs: were those the media window, its next touch would delete whole runs, text and all."""
    configs = list((Path(__file__).resolve().parents[2] / "config").glob("**/runlog.json"))
    assert configs
    for config in configs:
        rows = json.loads(config.read_text())["workflows"]
        for workflow in ("ros-draw", "ros-touch", "ros-stack"):
            row = rows[workflow]
            assert row["media"] and row["keep_days"] >= 90 and row["keep_runs"] >= 500, config
            assert row["media_days"] < row["keep_days"] and row["media_keep_runs"] < row["keep_runs"], config


def test_attach_returns_none_without_a_run(monkeypatch):
    """Absence of a run dir is normal — bench runs must keep working."""
    monkeypatch.delenv("TATBOT_RUN_DIR", raising=False)
    rl._CURRENT = None
    assert rl.attach() is None


def test_logging_reconfiguration_keeps_records_in_their_own_run(tmp_path, monkeypatch):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.delenv("TATBOT_RUN_CONSOLE", raising=False)
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", logging.INFO)
    with rl.init("first-workflow", prune_first=False, emit_banner=False) as first:
        root.warning("first capture")
    with rl.init("second-workflow", prune_first=False, emit_banner=False) as second:
        logging.basicConfig(force=True, handlers=[logging.NullHandler()])
        root.warning("second capture")
    logging.basicConfig(force=True, handlers=[logging.NullHandler()])
    root.warning("after both captures")

    first_text = first.path("console.log").read_text()
    second_text = second.path("console.log").read_text()
    assert "second capture" in second_text
    assert "first capture" in first_text and "second capture" not in first_text
    assert "after both captures" not in first_text + second_text


def test_native_estop_lines_populate_run_counter(tmp_path, monkeypatch):
    """C++ cannot emit structured Python events, so preserve its evidence."""
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    run = rl.init("ros-stack", prune_first=False, emit_banner=False)
    (run.dir / "console.log").write_text(
        "starting\nE-STOP: pressed -- holding arm\n"
        "E-STOP: heartbeat fault -- holding arm\n"
    )
    run.finalize(0)

    meta = json.loads((run.dir / "meta.json").read_text())
    assert meta["counters"]["estop"] == 2


def test_finalize_is_idempotent_across_process_instances(tmp_path, monkeypatch):
    """A disconnect watchdog must not overwrite normal shell finalization."""
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    run = rl.init("vision", prune_first=False, emit_banner=False)
    run.finalize(130)

    second = rl.RunLog(run.dir, "vision", run.run_id)
    second.finalize(0)

    meta = json.loads((run.dir / "meta.json").read_text())
    events = [json.loads(line) for line in (run.dir / "run.jsonl").read_text().splitlines()]
    assert meta["status"] == "interrupted"
    assert meta["exit_code"] == 130
    assert sum(event["kind"] == "run.end" for event in events) == 1


def test_overlapping_finalizers_write_one_terminal_event_and_index_row(tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    run = rl.init("selftest", attach_logging=False, prune_first=False, emit_banner=False)
    watchdog = rl.RunLog(run.dir, run.workflow, run.run_id)
    worker = threading.Thread(target=watchdog.finalize, args=(130,))
    record = run._record_console_counters

    def overlap(meta):
        worker.start()
        worker.join(0.25)
        record(meta)

    monkeypatch.setattr(run, "_record_console_counters", overlap)
    run.finalize(0)
    worker.join(5)
    assert not worker.is_alive()
    events = [json.loads(line) for line in run.path("run.jsonl").read_text().splitlines()]
    assert [row["exit_code"] for row in events if row["kind"] == "run.end"] == [0]
    assert [row["exit_code"] for row in rl.index_rows() if "exit_code" in row] == [0]
    assert run.read_meta()["exit_code"] == 0


def test_concurrent_attached_writers_keep_each_artifact_counter_and_field(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    run = rl.init("selftest", attach_logging=False, prune_first=False, emit_banner=False)
    names = [f"part-{i}" for i in range(16)]

    def contribute(name):
        writer = rl.RunLog(run.dir, run.workflow, run.run_id)
        path = writer.path(name)
        path.touch()
        writer.artifact(path)
        writer.event("warn", source=name)
        writer.update(key={name: True})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(contribute, names))
    run.finalize(0)
    meta = run.read_meta()
    assert sorted(entry["name"] for entry in meta["artifacts"]) == sorted(names)
    assert meta["counters"]["warn"] == len(names)
    assert all(meta["key"][name] for name in names)


def test_locally_finishing_an_already_ended_run_releases_its_capture(tmp_path, monkeypatch):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.delenv("TATBOT_RUN_CONSOLE", raising=False)
    owner = rl.init("selftest", prune_first=False, emit_banner=False)
    rl.RunLog(owner.dir, owner.workflow, owner.run_id).finalize(0)
    owner.finalize(0)
    logging.getLogger().warning("after the other writer finished")

    assert rl.current() is None
    assert "after the other writer finished" not in owner.path("console.log").read_text()


def test_locked_meta_unlocks_for_forked_children_and_tolerates_unsupported_flock(tmp_path, monkeypatch):
    import errno
    import fcntl

    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    run = rl.init("selftest", attach_logging=False, prune_first=False, emit_banner=False)
    r_fd, w_fd = os.pipe()
    child = None
    try:
        with run._locked_meta():
            child = os.fork()
            if child == 0:
                os.close(w_fd)
                os.read(r_fd, 1)
                os._exit(0)
            os.close(r_fd)
        probe = os.open(run.dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(probe, fcntl.LOCK_UN)
        finally:
            os.close(probe)
    finally:
        os.close(w_fd)
        if child:
            os.waitpid(child, 0)

    def no_flock(_fd, _op):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(rl.fcntl, "flock", no_flock)
    part = run.path("part.txt")
    part.write_text("ok")
    run.artifact(part)
    run.event("warn", source="test")
    run.update(summary="unlocked fallback")
    run.finalize(0)

    meta = run.read_meta()
    assert meta["status"] == "ok" and meta["summary"] == "unlocked fallback"
    assert [entry["name"] for entry in meta["artifacts"]] == ["part.txt"]
    assert meta["counters"]["warn"] == 1
    events = [json.loads(line) for line in run.path("run.jsonl").read_text().splitlines()]
    assert any(row["kind"] == "run.end" for row in events)
    assert any(row.get("run_id") == run.run_id and row.get("status") == "ok" for row in rl.index_rows())


def test_concurrent_runs_and_path_loaded_copies_keep_debug_and_console_levels(tmp_path, monkeypatch):
    import importlib.util
    import io

    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.delenv("TATBOT_RUN_CONSOLE", raising=False)
    spec = importlib.util.spec_from_file_location("tatbot_runlog_second_copy", Path(rl.__file__))
    rl_copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rl_copy)

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", logging.WARNING)
    buf = io.StringIO()
    with (rl.init("first-workflow", prune_first=False, emit_banner=False) as first,
          rl_copy.init("second-workflow", prune_first=False, emit_banner=False) as second):
        logging.basicConfig(force=True, stream=buf)
        first.event("phase", name="keep-debug")
        root.debug("debug line")
        root.info("info line")

    assert "debug line" not in buf.getvalue() and "info line" in buf.getvalue()
    assert "debug line" in first.path("console.log").read_text()
    assert "debug line" in second.path("console.log").read_text()
    assert first._handler not in root.handlers and second._handler not in root.handlers


def test_node_maps_a_hostname_alias_to_its_node(monkeypatch):
    """A node whose hostname is an alias: a run made there outside the CLI is still that node's."""
    import socket
    monkeypatch.delenv("TATBOT_NODE", raising=False)
    monkeypatch.setattr(socket, "gethostname", lambda: "Lab-Trainer.lan")
    monkeypatch.setattr(rl, "_fleet_map", lambda: {"trainer": {"hostname": "lab-trainer"}, "camera": {}})
    monkeypatch.setattr(rl, "_HOST_NODE", None)
    assert rl._node() == "trainer"
    monkeypatch.setenv("TATBOT_NODE", "arm")
    assert rl._node() == "arm"


def test_shell_begin_records_the_launcher_pid(tmp_path, monkeypatch, capsys):
    """runlog.sh's begin process exits at once; the run lives as long as the launcher shell."""
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    launcher = os.getppid()
    assert rl.main(["begin", "--workflow", "ros-draw", "--parent-pid", str(launcher)]) == 0
    run_dir = Path(capsys.readouterr().out.strip())
    assert json.loads((run_dir / "meta.json").read_text())["node"]["pid"] == launcher
    row = [r for r in rl.index_runs() if r["run_id"] == run_dir.name][-1]
    assert row["pid"] == launcher and rl.resolve_status(row) == "running"


def test_shell_end_measures_duration_from_the_full_start_timestamp(tmp_path, monkeypatch, capsys):
    now = datetime(2026, 1, 1, 0, 0, 0, 875000, tzinfo=timezone.utc)
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.setattr(rl, "_utcnow", lambda: now)
    monkeypatch.setattr(rl.time, "time", lambda: now.timestamp())
    assert rl.main(["begin", "--workflow", "selftest"]) == 0
    run_dir = Path(capsys.readouterr().out.strip())

    now += timedelta(milliseconds=250)
    assert rl.main(["end", "--dir", str(run_dir)]) == 0
    assert json.loads((run_dir / "meta.json").read_text())["duration_s"] == 0.250


def test_shell_artifact_and_attached_writer_measure_time_from_run_start(tmp_path, monkeypatch, capsys):
    now = datetime(2026, 1, 1, 0, 0, 0, 875000, tzinfo=timezone.utc)
    monkeypatch.setattr(rl, "_utcnow", lambda: now)
    monkeypatch.setattr(rl.time, "time", lambda: now.timestamp())
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    assert rl.main(["begin", "--workflow", "selftest"]) == 0
    run_dir = Path(capsys.readouterr().out.strip())

    now += timedelta(seconds=8)
    assert rl.main(["artifact", "--dir", str(run_dir), "--path", str(run_dir / "meta.json")]) == 0
    monkeypatch.setattr(rl, "_CURRENT", None)
    monkeypatch.setenv("TATBOT_RUNLOG", "1")
    monkeypatch.setenv("TATBOT_RUN_DIR", str(run_dir))
    monkeypatch.setenv("TATBOT_RUN_WORKFLOW", run_dir.parent.name)
    monkeypatch.setenv("TATBOT_RUN_ID", run_dir.name)
    writer = rl.attach(attach_logging=False)
    now += timedelta(milliseconds=250)
    writer.finalize()

    events = [json.loads(line) for line in (run_dir / "run.jsonl").read_text().splitlines()]
    assert [(row["kind"], row["mono"]) for row in events] == [
        ("run.start", 0.0), ("artifact", 8.0), ("run.end", 8.25),
    ]
    assert writer.read_meta()["duration_s"] == rl.index_runs()[0]["duration_s"] == 8.25


@pytest.mark.parametrize("finalizer", ["owner", "attach", "shell"])
def test_finalize_keeps_the_exit_in_the_index_that_started_the_run(tmp_path, monkeypatch, finalizer):
    original, elsewhere = tmp_path / "original", tmp_path / "elsewhere"
    storage = tmp_path / "workflow-storage"
    storage.mkdir()
    original.mkdir()
    (original / "selftest").symlink_to(storage, target_is_directory=True)
    monkeypatch.setattr(rl, "_CURRENT", None)
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(original))
    owner = rl.init("selftest", attach_logging=False, prune_first=False, emit_banner=False)
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(elsewhere))
    if finalizer == "shell":
        assert rl.main(["end", "--dir", str(owner.dir), "--exit-code", "7"]) == 0
    elif finalizer == "attach":
        monkeypatch.setattr(rl, "_CURRENT", None)
        monkeypatch.setenv("TATBOT_RUNLOG", "1")
        monkeypatch.setenv("TATBOT_RUN_DIR", str(owner.dir))
        monkeypatch.setenv("TATBOT_RUN_ID", owner.run_id)
        monkeypatch.setenv("TATBOT_RUN_WORKFLOW", owner.workflow)
        rl.attach(attach_logging=False).finalize(7)
    else:
        owner.finalize(7)

    assert owner.read_meta()["exit_code"] == 7
    rows = [json.loads(line) for line in (original / "index.jsonl").read_text().splitlines()]
    assert [row["status"] for row in rows] == ["running", "fail"]
    assert rows[-1]["exit_code"] == 7
    assert not (elsewhere / "index.jsonl").exists()


def test_logs_last_uses_launch_time_when_two_runs_share_a_second(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    early = "20260101T000000Z-test-ffff"
    late = "20260101T000000Z-test-0000"
    rows = [
        {"run_id": early, "started_at": "2026-01-01T00:00:00.010Z"},
        {"run_id": late, "started_at": "2026-01-01T00:00:00.900Z"},
        {"run_id": early, "ended_at": "2026-01-01T00:00:42.000Z"},
    ]
    (tmp_path / "index.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    assert rl.main(["last", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == late
    assert rl.main(["compact"]) == 0
    capsys.readouterr()
    assert rl.main(["list", "-n", "1", "--json"]) == 0
    assert [r["run_id"] for r in json.loads(capsys.readouterr().out)] == [late]


def test_logs_list_orders_legacy_files_and_runs_missing_their_start_row(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    legacy = {"run_id": "capture.bin", "schema": "legacy", "ended_at": "2025-12-31T23:59:59Z"}
    finished = {"run_id": "20260101T000000Z-test-abcd", "ended_at": "2026-01-02T00:00:00Z"}
    later = {"run_id": "20260101T010000Z-test-1234", "started_at": "2026-01-01T01:00:00.123Z"}
    (tmp_path / "index.jsonl").write_text("".join(json.dumps(row) + "\n" for row in (later, finished, legacy)))

    assert rl.main(["list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [legacy, finished, later]


def test_logs_count_reconciles_launches_against_the_index(tmp_path, monkeypatch, capsys):
    """The 2026-08-24 lesson: count launches from the index, never from timing."""
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    assert rl.count_launches("rollout_async") == 0
    before = rl.count_launches("rollout_async")
    for _ in range(2):
        run = rl.init("rollout_async", prune_first=False, emit_banner=False)
        run.finalize(0)
    other = rl.init("rollout", prune_first=False, emit_banner=False)  # a different launcher
    other.finalize(0)
    assert rl.count_launches("rollout_async") == 2  # finalized rows do not double-count
    assert rl.count_launches("rollout") == 1
    assert rl.main(["count", "rollout_async"]) == 0
    assert capsys.readouterr().out.strip() == "2"
    assert rl.main(["count", "rollout_async", "--expect", "2", "--before", str(before)]) == 0
    assert "OK" in capsys.readouterr().out
    assert rl.main(["count", "rollout_async", "--expect", "1", "--before", str(before)]) == 1
    assert "MISMATCH" in capsys.readouterr().out
    assert rl.main(["compact"]) == 0
    assert rl.count_launches("rollout_async") == 2  # one merged row per run keeps its start


@pytest.mark.parametrize("bad_row", [b'{"run_id":"unfinished"', b'{"run_id":"run-b","summary":"\xff"}',
                                     b'{"run_id":["run-b"]}'], ids=["partial-json", "invalid-utf8", "invalid-id"])
def test_compact_preserves_an_index_it_cannot_decode(tmp_path, monkeypatch, bad_row):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    index = tmp_path / "index.jsonl"
    original = b'{"run_id":"run-a","status":"ok"}\n' + bad_row + b"\n"
    index.write_bytes(original)

    code = rl.main(["compact"])
    assert index.read_bytes() == original
    assert code != 0


def test_logs_list_can_read_past_a_row_without_a_usable_id(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    (tmp_path / "index.jsonl").write_text(
        '{"run_id":"first"}\nnull\n{"run_id":["bad"]}\n{"run_id":"last"}\n')
    assert rl.main(["list", "--json"]) == 0
    assert [row["run_id"] for row in json.loads(capsys.readouterr().out)] == ["first", "last"]


def test_compact_preserves_line_separators_inside_a_json_string(tmp_path, monkeypatch):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    index = tmp_path / "index.jsonl"
    row = {"run_id": "run-a", "summary": "first line\u2028second line"}
    index.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    assert rl.main(["compact"]) == 0
    assert json.loads(index.read_bytes()) == row


def test_logs_compact_keeps_a_row_appended_while_it_rewrites(tmp_path, monkeypatch):
    """A row appended between compact's read and its replace used to be lost."""
    import threading

    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    run = rl.init("rollout", prune_first=False, emit_banner=False)
    run.finalize(0)
    read = rl.index_runs
    late: list[threading.Thread] = []

    def read_then_race(*args, **kwargs):
        rows = read(*args, **kwargs)
        # Another workflow appends after the read: it opens the old file and
        # must wait for the lock, then reopen the file compact put in its place.
        late.append(threading.Thread(target=rl._append_line, args=(
            rl.index_path(), {"run_id": "late-run", "workflow": "ros-draw", "status": "running"})))
        late[0].start()
        late[0].join(0.5)
        return rows

    monkeypatch.setattr(rl, "index_runs", read_then_race)
    assert rl.main(["compact"]) == 0
    late[0].join(5)
    monkeypatch.setattr(rl, "index_runs", read)
    assert {r["run_id"] for r in rl.index_runs()} == {run.run_id, "late-run"}


def test_logs_list_reports_a_node_that_did_not_answer(tmp_path, monkeypatch, capsys):
    """An unreachable node must not read as 'that run does not exist'.

    `logs list --all-nodes` is what AGENTS.md tells an agent to run when it does
    not know where a run happened, so a node that fails to answer has to reach
    the exit code. It used to be discarded by `rc = rc or (0 if code == 0 else 0)`.
    """
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.setattr(rl, "_node", lambda: "here")
    monkeypatch.setattr(rl, "_remote", lambda node, args: (255, f"{node}: unreachable"))

    assert rl.main(["list", "--node", "elsewhere"]) == 255
    captured = capsys.readouterr()
    assert "elsewhere: listing failed (exit 255)" in captured.err
    assert "--- elsewhere ---" in captured.out

    # A node that answers normally still exits 0, listing or not.
    monkeypatch.setattr(rl, "_remote", lambda node, args: (0, ""))
    assert rl.main(["list", "--node", "elsewhere"]) == 0


def test_logs_list_json_across_nodes_is_one_json_array(tmp_path, monkeypatch, capsys):
    """--json with --node used to print text headers and the remote's text listing
    before the local array; --status never reached the remote node."""
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.setattr(rl, "_node", lambda: "here")
    calls = []

    def remote(node, args):
        calls.append(args)
        return 0, json.dumps([{"run_id": "20260821T164233Z-elsewhere-a3f1", "node": node}])

    monkeypatch.setattr(rl, "_remote", remote)
    assert rl.main(["list", "--node", "elsewhere", "--status", "ok", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["node"] for r in rows] == ["elsewhere"]
    assert calls == [["list", "-n", "20", "--status", "ok", "--json"]]
    # A node that answers with something other than a listing is a failed node.
    monkeypatch.setattr(rl, "_remote", lambda node, args: (0, "not json"))
    assert rl.main(["list", "--node", "elsewhere", "--json"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == [] and "elsewhere: listing failed" in captured.err


def test_logs_list_passes_the_positional_workflow_to_remote_nodes(tmp_path, monkeypatch):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.setattr(rl, "_node", lambda: "here")
    calls = []
    monkeypatch.setattr(rl, "_remote", lambda node, args: (calls.append((node, args)) or 0, ""))

    assert rl.main(["list", "session", "--node", "elsewhere", "-n", "3"]) == 0
    assert calls == [("elsewhere", ["list", "session", "-n", "3"])]


# A fleet map in the shape of config/nodes.json, with documentation addresses
# (RFC 5737): this file is exported, so no real node name or tailnet address.
FLEET = {
    "camera": {"ssh": "camera@192.0.2.10", "checkout": "~/source", "roles": ["overhead-depth"]},
    "arm": {"ssh": "arm@192.0.2.11", "checkout": "~/source", "roles": ["arm"]},
    "retired": {"ssh": "retired@192.0.2.12", "checkout": "~/source", "roles": []},
}


def test_remote_command_resolves_the_checkout_like_the_on_hop():
    """`logs list --all-nodes` dials a node's checkout from config/nodes.json.

    It used to glob `$(cd ~/tatbot* && pwd)` on the remote, which `cd` refuses
    the moment the log root sits beside the checkout, so two fleet nodes ran
    `python3 /scripts/lib/tatbot_runlog.py` (2026-09-17). The target and the
    checkout now come from tatbot_cli.nodes, as `tatbot --on <node>` reads them.
    """
    from tatbot_cli import nodes

    cmd = rl._remote_argv("camera", ["list", "-n", "20"], FLEET)
    assert cmd[:len(rl.SSH)] == rl.SSH
    assert cmd[-2] == nodes.ssh_target(FLEET, "camera") == "camera@192.0.2.10"
    assert cmd[-1] == (f"python3 {nodes.remote_checkout(FLEET, 'camera')}/scripts/lib/tatbot_runlog.py "
                       "'list' '-n' '20'")
    assert "$HOME/source/scripts/lib/tatbot_runlog.py" in cmd[-1]
    assert "tatbot*" not in cmd[-1]
    # Arguments are quoted for the remote shell, whatever they hold.
    assert rl._remote_argv("camera", ["list", "--workflow", "it's"], FLEET)[-1].endswith("'it'\\''s'")


def test_fetch_dials_the_ssh_target_at_the_remote_log_root(tmp_path, monkeypatch):
    """rsync reaches the node as `list` and `show` do, not by a bare name ~/.ssh/config may lack."""
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.setattr(rl, "_node", lambda: "here")
    monkeypatch.setattr(rl, "_fleet_map", lambda: FLEET)
    monkeypatch.setattr(rl, "_remote", lambda node, args: (0, "/srv/camera-logs\n"))
    calls = []
    monkeypatch.setattr(rl.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    assert rl.main(["fetch", "20260821T164233Z-camera-a3f1"]) == 0
    assert calls[0][-2] == "camera@192.0.2.10:/srv/camera-logs/*/20260821T164233Z-camera-a3f1*/"


@pytest.mark.parametrize("roles, capped", [(["ros"], True), (["sim2"], False)])
def test_a_fetch_off_the_ros_node_is_rate_capped(tmp_path, monkeypatch, roles, capped):
    """The arm's real-time report shares that node's port; a copy at line rate latched the arm."""
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.setattr(rl, "_node", lambda: "here")
    monkeypatch.setattr(rl, "_fleet_map", lambda: {"camera": {**FLEET["camera"], "roles": roles}})
    monkeypatch.setattr(rl, "_remote", lambda node, args: (0, "/srv/camera-logs"))
    calls = []
    monkeypatch.setattr(rl.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    assert rl.main(["fetch", "20260821T164233Z-camera-a3f1"]) == 0
    assert ("--bwlimit=5000" in calls[0]) is capped


def test_show_reads_a_fetched_run_after_the_source_goes_offline(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.setattr(rl, "_node", lambda: "here")
    monkeypatch.setattr(rl, "_fleet_map", lambda: FLEET)
    monkeypatch.setattr(rl, "_remote", lambda node, args: (0, "/srv/camera-logs"))
    run_id = "20200101T000000Z-camera-0001"

    def copy_run(cmd):
        destination = Path(cmd[-1])
        destination.mkdir()
        (destination / "console.log").write_text("copied console output\n")
        return 0

    monkeypatch.setattr(rl.subprocess, "call", copy_run)
    assert rl.main(["fetch", run_id]) == 0
    monkeypatch.setattr(rl, "_remote", lambda node, args: (255, "offline"))
    assert rl.main(["show", run_id]) == 0
    assert "copied console output" in capsys.readouterr().out


def test_remote_command_dials_an_unmapped_node_by_name():
    """A node the fleet map does not know (a bare --node alias, a public clone
    with no config/nodes.json) is dialed as given at the public repo's path."""
    cmd = rl._remote_argv("elsewhere", ["show", "x"], {})
    assert cmd[-2] == "elsewhere"
    assert cmd[-1].startswith("python3 $HOME/tatbot/scripts/lib/tatbot_runlog.py ")


def test_all_nodes_sweep_leaves_a_retired_node_out(tmp_path, monkeypatch, capsys):
    """A node with no roles is retired: nothing runs there and it is usually
    off, so dialing it cost every sweep a connect timeout and a non-zero exit.
    The sweep names it and moves on, the way `tatbot status --fleet` reports
    it retired."""
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.delenv("TATBOT_NODES", raising=False)
    monkeypatch.setattr(rl, "_node", lambda: "here")
    monkeypatch.setattr(rl, "_fleet_map", lambda: FLEET)
    sweep_set = ["arm", "camera", "here", "retired"]
    monkeypatch.setattr(rl, "load_config", lambda: {**rl.DEFAULT_CONFIG, "nodes": sweep_set})
    dialed = []
    monkeypatch.setattr(rl, "_remote", lambda node, args: dialed.append(node) or (0, ""))

    assert rl._sweep_nodes({"nodes": sweep_set}, FLEET) == (["arm", "camera", "here"], ["retired"])
    assert rl._sweep_nodes({}, FLEET) == (["camera", "arm"], ["retired"])
    assert rl.main(["list", "--all-nodes"]) == 0
    out = capsys.readouterr().out
    assert dialed == ["arm", "camera"]
    assert "--- retired ---\n(retired: no roles in config/nodes.json; not swept" in out

    # TATBOT_NODES is an explicit request: swept as given, retired or not.
    monkeypatch.setenv("TATBOT_NODES", "retired arm")
    assert rl._sweep_nodes({}, FLEET) == (["retired", "arm"], [])


def test_init_with_explicit_root_indexes_and_prunes_only_that_root(tmp_path, monkeypatch):
    """init(..., root=custom) must not write index rows to or prune the global log_root()."""
    global_root = tmp_path / "global-logs"
    custom_root = tmp_path / "custom-logs"
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(global_root))
    old_global = _aged_run(global_root / "selftest", "20200101T000000Z-nodeb-0001", 30)
    old_custom = _aged_run(custom_root / "selftest", "20200101T000000Z-nodeb-0002", 30)
    cfg = rl.load_config()
    cfg["workflows"]["selftest"] = {"keep_days": 1, "keep_runs": 0}
    monkeypatch.setattr(rl, "load_config", lambda: json.loads(json.dumps(cfg)))

    run = rl.init("selftest", root=custom_root, prune_first=True, emit_banner=False)
    run.finalize(0)

    assert old_global.is_dir()
    assert not old_custom.exists()
    assert not (global_root / "index.jsonl").exists()
    custom_rows = [json.loads(line) for line in (custom_root / "index.jsonl").read_text().splitlines()]
    statuses = [(r["run_id"], r["status"]) for r in custom_rows]
    assert (run.run_id, "running") in statuses
    assert (run.run_id, "ok") in statuses
    assert (old_custom.name, "pruned") in statuses


def test_show_run_displays_live_ci_yield_and_hides_it_after_finalize(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.setenv("TATBOT_NODE", "testnode")
    monkeypatch.setattr(rl, "_HOST_NODE", "testnode")

    run = rl.init("sim2-campaign", prune_first=False, emit_banner=False)
    run.set_field("ci_wait", {
        "since": 1000.0,
        "kind": "ci",
        "label": "yielding to CI jetson-cuda",
        "why": "CI job unit active (jetson-cuda): tatbot-ci-job-20261206T000000Z-a.service",
        "suite": "jetson-cuda",
        "suites": ["jetson-cuda"],
        "units": ["tatbot-ci-job-20261206T000000Z-a.service"],
    })
    assert rl._show_run(run.run_id, tail=0) == 0
    out = capsys.readouterr().out
    assert "wait    yielding to CI jetson-cuda" in out
    assert "tatbot-ci-job-20261206T000000Z-a.service" in out

    run.set_field("ci_wait", None)
    assert "ci_wait" not in run.read_meta()
    assert rl._show_run(run.run_id, tail=0) == 0
    assert "wait    " not in capsys.readouterr().out

    run.set_field("ci_wait", {"since": 1000.0, "label": "yielding to CI sim2-gpu"})
    run.finalize(0)
    assert "ci_wait" not in run.read_meta()
    assert rl._show_run(run.run_id, tail=0) == 0
    assert "wait    " not in capsys.readouterr().out
