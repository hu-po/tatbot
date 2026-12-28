"""Processes started on a Lifeline end with the process that holds it, however that process ends."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import lifeline
import pytest

pytestmark = pytest.mark.skipif(not Path("/proc/self/environ").exists(),
                                reason="finds processes through /proc")

# What a stack does that a signal to its group cannot follow: a child in a session of its own.
STACK = "import subprocess, time; subprocess.Popen(['sleep', '600'], start_new_session=True); time.sleep(600)"
# A harness: a lifeline, a stack on it, and then nothing. It never stops the stack itself.
HARNESS = f"""
import os, subprocess, sys, time
sys.path.insert(0, {str(Path(lifeline.__file__).parent)!r})
from lifeline import Lifeline
line = Lifeline(sys.argv[1])
subprocess.Popen([sys.executable, "-c", {STACK!r}], env=dict(os.environ, **line.env), start_new_session=True)
print(line.token, line.watcher.pid, flush=True)
time.sleep(600)
"""


def until(done, timeout_s: float = 15.0):
    """done()'s first truthy value, or its last one when the time is up."""
    deadline = time.monotonic() + timeout_s
    while not (value := done()) and time.monotonic() < deadline:
        time.sleep(0.05)
    return value


def ended(pid: int) -> bool:
    """Gone, or dead and not yet collected by its parent."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def stack_on(line: lifeline.Lifeline) -> subprocess.Popen:
    stack = subprocess.Popen([sys.executable, "-c", STACK], env=dict(os.environ, **line.env),
                             stderr=subprocess.DEVNULL, start_new_session=True)
    assert until(lambda: len(line.carriers()) == 2), "the stack did not start"
    return stack


@pytest.fixture
def harness(tmp_path):
    """Start HARNESS with extra environment: the process, its lifeline's token and its watcher's pid."""
    started = []

    def start(**env) -> tuple[subprocess.Popen, str, int]:
        owner = subprocess.Popen([sys.executable, "-c", HARNESS, str(tmp_path / "harness.log")],
                                 env=dict(os.environ, **env), stdout=subprocess.PIPE, text=True)
        started.append(owner)
        token, watcher = owner.stdout.readline().split()
        assert until(lambda: len(lifeline.carriers(token)) == 2), "the stack did not start"
        return owner, token, int(watcher)

    yield start
    for owner in started:   # a failed test leaves nothing either: its harness is killed, so its stack ends
        owner.kill()
        owner.wait()


@pytest.mark.parametrize("ending", [signal.SIGKILL, signal.SIGTERM])
def test_a_stack_ends_with_the_harness_that_was_killed(harness, ending):
    owner, token, watcher = harness()
    owner.send_signal(ending)
    owner.wait(timeout=10)
    assert until(lambda: not lifeline.carriers(token)), lifeline.carriers(token)
    assert until(lambda: ended(watcher)), "the watcher stayed after its work"


def test_cutting_the_lifeline_ends_what_a_group_signal_missed(tmp_path):
    line = lifeline.Lifeline(tmp_path / "lifeline.log")
    stack = stack_on(line)
    # How a harness stops its stack. The detached child is in another group and stays.
    os.killpg(stack.pid, signal.SIGINT)
    stack.wait(timeout=10)
    assert len(line.carriers()) == 1
    line.cut()
    assert line.carriers() == []


def test_a_lifeline_ends_only_what_carries_its_own_token(tmp_path):
    ours, theirs = lifeline.Lifeline(tmp_path / "ours.log"), lifeline.Lifeline(tmp_path / "theirs.log")
    kept = subprocess.Popen(["sleep", "600"], env=dict(os.environ, **theirs.env))
    gone = subprocess.Popen(["sleep", "600"], env=dict(os.environ, **ours.env))
    ours.cut()
    assert gone.wait(timeout=10) == -signal.SIGKILL and kept.poll() is None
    theirs.cut()
    assert kept.wait(timeout=10) == -signal.SIGKILL


def test_a_harness_that_is_itself_on_a_lifeline_still_ends_its_stack(harness, tmp_path):
    outer = lifeline.Lifeline(tmp_path / "outer.log")
    owner, token, _ = harness(**outer.env)
    # The harness carries the outer token and ends with it. Its own watcher must not.
    outer.cut()
    assert owner.wait(timeout=10) == -signal.SIGKILL
    assert until(lambda: not lifeline.carriers(token)), lifeline.carriers(token)
