"""Exercise the worker shell, timeout process group, and stream/child lifetime with a local provider stub."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from tatbot_agent import COORDINATOR

REPO = Path(__file__).resolve().parents[2]
AGY = '''#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
from pathlib import Path

report = Path(os.environ["TATBOT_WORKER_REPORT"])
mode = (report.parent / "mode").read_text()
report.write_text("finished work" if mode != "empty" else "")
command = ["sleep", "30"]
if mode == "stubborn":
    command = ["sh", "-c", "trap '' TERM; exec sleep 30"]
child = subprocess.Popen(command, start_new_session=mode in {"hang", "stubborn"})
(report.parent / "child.pid").write_text(str(child.pid))
def emit(kind, **fields):
    print(json.dumps({"event": "step_update", "step_update": {"state": "DONE", "step_type": kind, **fields}}), flush=True)
def result():
    print(json.dumps({"event": "result", "result": {"status": "SUCCESS"}}), flush=True)

emit("agent_response")
path = report.with_name("other.md") if mode == "wrong_path" else report
emit("tool", tool_name="write_file", tool_info={"parameters": {"Path": str(path)}})
if mode == "interim_work":
    emit("tool", tool_name="schedule", tool_info={"parameters": {"DurationSeconds": 60}})
if mode != "wrong_order":
    emit("agent_response")
if mode in {"hang", "stubborn"}:
    expected = signal.SIGKILL if mode == "stubborn" else signal.SIGTERM
    try:
        assert child.wait(timeout=16 if mode == "stubborn" else 8) == -expected
    finally:
        child.kill()
        child.wait()
elif mode == "stream":
    for i in range(5):
        time.sleep(1)
        assert child.poll() is None, "child terminated while streaming"
        emit("agent_response")
else:
    if mode == "result":
        result()
    time.sleep(5)
    assert child.poll() is None, "child terminated before post-report conditions held"
result()
# Leave any live child holding stdout; the wrapper must clean up its private group on exit.
'''


def executable(path, text):
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def worker(tmp_path):
    loop = tmp_path / "internal/loop"
    lib = tmp_path / "scripts/lib"
    bin_dir = tmp_path / "bin"
    run = tmp_path / "run"
    for directory in (loop, lib, bin_dir, run):
        directory.mkdir(parents=True)
    shutil.copy(REPO / "internal/loop/coordinator-worker.sh", loop)
    (loop / "WORKER.md").write_text("Worker rules.\n")
    (tmp_path / ".git").touch()
    executable(bin_dir / "git", '#!/bin/sh\necho "agent/test/stub"\n')
    executable(bin_dir / "agy", AGY)
    executable(tmp_path / "scripts/tatbot", '#!/bin/sh\nprintf "%s\\n" "$@"\n')
    # Use the real tee/finalize path, with only the runlog storage backend stubbed.
    shutil.copy(REPO / "scripts/lib/runlog.sh", lib)
    backend = tmp_path / "runlog.py"
    backend.write_text('import os, sys\nif sys.argv[1] == "begin": print(os.environ["TEST_RUN_DIR"])\n')
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "TEST_RUN_DIR": str(run),
           "TATBOT_RUNLOG": "1", "TATBOT_RUNLOG_PY": str(backend), "TATBOT_RUNLOG_PYTHON": "python3",
           "TATBOT_COORDINATOR_STATE": str(tmp_path / "state"), "TATBOT_WORKER_POST_REPORT_GRACE_S": "2"}
    def invoke(mode, provider="agy", env_overrides=None):
        (run / "mode").write_text(mode)
        run_env = dict(env)
        if env_overrides:
            for key, value in env_overrides.items():
                if value is None:
                    run_env.pop(key, None)
                else:
                    run_env[key] = value
        return subprocess.run(["bash", loop / "coordinator-worker.sh", provider, "model", "high"],
                              input="test task", capture_output=True, text=True, env=run_env, timeout=20 if mode == "stubborn" else 12)
    return run, invoke


def test_agy_finishes_after_watchdog_reaps_child(worker):
    run, invoke = worker
    start = time.monotonic()
    result = invoke("hang")
    assert result.returncode == 0, result.stdout + result.stderr
    assert time.monotonic() - start < 10
    assert (run / "report.md").read_text() == "finished work"
    assert json.loads((run / "console.log").read_text().splitlines()[-1])["event"] == "result"
    assert not Path(f"/proc/{(run / 'child.pid').read_text()}").exists()


@pytest.mark.parametrize("mode", ["stream", "wrong_order", "wrong_path", "empty", "result", "interim_work"])
def test_watchdog_preserves_children_until_worker_finishes(worker, mode):
    run, invoke = worker
    result = invoke(mode)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"event": "result"' in (run / "console.log").read_text()
    # Captured output returns only once the leftover child has closed the runlog pipe.
    stat = Path(f"/proc/{(run / 'child.pid').read_text()}/stat")
    if stat.exists():
        assert stat.read_text().split()[2] == "Z"


def test_watchdog_escalates_for_term_resistant_child(worker):
    run, invoke = worker
    result = invoke("stubborn")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not Path(f"/proc/{(run / 'child.pid').read_text()}").exists()


def test_other_provider_retains_brief_on_stdin_and_failure_status(worker):
    run, invoke = worker
    executable(run.parent / "bin/codex", '#!/bin/sh\ncat > "$TATBOT_WORKER_REPORT"\nexit 7\n')
    assert invoke("stdin", provider="codex").returncode == 7
    text = (run / "report.md").read_text()
    assert text.startswith("Worker rules.\n\n**Run budget:") and text.endswith("\n\ntest task\n")
    # Group cleanup must leave the completion wake to reach its normal recipient.
    wake = run / "wake.log"
    expected = ["agent", "run", COORDINATOR, "--completed", run.name]
    for _ in range(100):
        if wake.exists() and wake.read_text().splitlines() == expected:
            break
        time.sleep(0.01)
    assert wake.read_text().splitlines() == expected


def test_worker_falls_back_when_user_env_is_unset(worker):
    run, invoke = worker
    executable(run.parent / "bin/codex", '#!/bin/sh\nprintf "%s" "$USER" > "$TATBOT_WORKER_REPORT"\n')
    result = invoke("no_user", provider="codex", env_overrides={"USER": None})
    assert result.returncode == 0, result.stdout + result.stderr
    assert (run / "report.md").read_text().strip() != ""


def test_claude_worker_enforces_quota_gate_and_records_stream_usage(worker):
    run, invoke = worker
    loop_dir = run.parent / "internal/loop"
    state_dir = run.parent / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    for name in ("quota.py", "models.py", "models.json"):
        shutil.copy(REPO / "internal/loop" / name, loop_dir)
    # 1. Capped Fable cache blocks a Fable launch mechanically (exit 3) without running claude.
    now = time.time()
    cache = state_dir / "claude-usage.json"
    cache.write_text(json.dumps({
        "weekly_used_pct": 47.0, "resets_at": int(now + 86400), "status": "allowed",
        "fable_used_pct": 94.0, "fable_resets_at": int(now + 86400), "fable_status": "allowed_warning",
        "recorded_at": now, "fable_recorded_at": now,
    }))
    marker = run / "claude-ran"
    executable(run.parent / "bin/claude", f'#!/bin/sh\ntouch "{marker}"\n')
    blocked = subprocess.run(
        ["bash", loop_dir / "coordinator-worker.sh", "claude", "claude-fable-5-2", "high"],
        input="test task", capture_output=True, text=True,
        env={**os.environ, "PATH": f"{run.parent / 'bin'}:{os.environ['PATH']}", "TEST_RUN_DIR": str(run),
             "TATBOT_RUNLOG": "1", "TATBOT_RUNLOG_PY": str(run.parent / "runlog.py"),
             "TATBOT_RUNLOG_PYTHON": "python3", "TATBOT_COORDINATOR_STATE": str(state_dir)},
        timeout=12,
    )
    assert blocked.returncode == 3 and "fable" in blocked.stderr and "Traceback" not in blocked.stderr and not marker.exists()

    # 2. Allowed Opus launch runs with stream-json and merges rate_limit_event into claude-usage.json.
    reset_ts = int(now + 86400)
    stream_line = json.dumps({
        "type": "rate_limit_event",
        "rate_limit_info": {"status": "allowed", "resetsAt": reset_ts,
                            "unifiedWindows": {"seven_day": {"utilization": 0.51, "resetsAt": reset_ts, "status": "allowed"}}},
    })
    executable(run.parent / "bin/claude",
               f'#!/bin/sh\nprintf \'%s\\n\' \'{stream_line}\'\nprintf ok > "$TATBOT_WORKER_REPORT"\n')
    ok = subprocess.run(
        ["bash", loop_dir / "coordinator-worker.sh", "claude", "claude-opus-5-5", "high"],
        input="test task", capture_output=True, text=True,
        env={**os.environ, "PATH": f"{run.parent / 'bin'}:{os.environ['PATH']}", "TEST_RUN_DIR": str(run),
             "TATBOT_RUNLOG": "1", "TATBOT_RUNLOG_PY": str(run.parent / "runlog.py"),
             "TATBOT_RUNLOG_PYTHON": "python3", "TATBOT_COORDINATOR_STATE": str(state_dir)},
        timeout=12,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    updated = json.loads(cache.read_text())
    assert updated["weekly_used_pct"] == 51.0 and updated["fable_used_pct"] == 94.0


def test_worktree_flock_refuses_duplicate_concurrent_worker(worker):
    import fcntl

    run, invoke = worker
    state_dir = run.parent / "state"
    lock_path = state_dir / "locks" / f"{run.parent.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    marker = run / "dup-ran"
    executable(run.parent / "bin/codex", f'#!/bin/sh\ntouch "{marker}"\n')
    with lock_path.open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dup = invoke("dup", provider="codex")
    assert dup.returncode == 6 and "already running" in dup.stderr and not marker.exists()


def test_agy_3p_dispatches_through_agy_cli_with_watchdog(worker):
    run, invoke = worker
    done = invoke("hang", provider="agy-3p")
    assert done.returncode == 0
    assert (run / "report.md").read_text() == "finished work"
    assert not (run / "grandchild.alive").exists()
    brief = (run / "brief.md").read_text()
    assert "**Run budget:** wall-clock cap" in brief and "hard timeout at" in brief
