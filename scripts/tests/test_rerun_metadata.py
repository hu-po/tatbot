"""Tests for Python Rerun producer provenance."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
import tatbot_rerun as tr


class StalledViewer:
    """A rerun module whose hub reads nothing until `reads` is set."""

    def __init__(self):
        self.reads, self.rows, self.now = threading.Event(), [], None
        self.Scalars = lambda value: value

    def set_time(self, timeline, timestamp):
        self.now = int(timestamp.astype("int64"))

    def reset_time(self):
        self.now = None

    def log(self, entity, *components, static=False):
        assert self.reads.wait(10.0)
        if components == ("bad",):
            raise ValueError("no such component")
        self.rows.append((entity, *components, static, self.now))

    def get_global_data_recording(self):
        return SimpleNamespace(flush=lambda timeout_sec: None)


def test_a_stalled_viewer_holds_nothing_up_and_costs_only_its_own_rows(monkeypatch):
    """2026-12-29: the ROS bridge stood still in rr.log, and the kiosk no longer heard of the ultrasound probe."""
    monkeypatch.setattr(tr, "_never_waits", None)
    hub, said = StalledViewer(), []
    rr = tr.never_wait(hub, said.append)
    assert rr.Scalars(3) == 3
    started = time.monotonic()
    rr.log("mesh", "first", static=True)
    for n in range(1000):
        tr.set_capture_time(n)
        rr.log("tip", n)
    rr.log("mesh", "last", static=True)
    with pytest.raises(RuntimeError, match="still wait"):
        rr.get_global_data_recording().flush(timeout_sec=0.05)
    assert time.monotonic() - started < 2.0
    assert rr.dropped >= 1000 - 257 and len(said) == 1 and "takes no rows" in said[0]

    hub.reads.set()
    rr.log("tip", "bad")
    rr.log("tip", "worse", static=True)
    rr.flush(timeout_sec=5.0)
    kept = [row for row in hub.rows if row[0] == "tip" and not row[2]]
    assert [row[1] for row in kept] == list(range(len(kept))) and all(row[1] == row[3] for row in kept)   # in order, on time
    assert [row[1] for row in hub.rows if row[2]] == ["first", "last", "worse"]
    assert "takes rows again" in said[1]
