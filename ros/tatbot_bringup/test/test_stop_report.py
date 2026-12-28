"""Stop report conventions with a synthetic tool pointing down and a 400 Hz driver."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stop_report as sr


class Kin:
    @staticmethod
    def fk(q):
        pose = np.diag([1., -1., -1., 1.])
        pose[:3, 3] = q[:3]
        return pose


def ring():
    r = np.zeros(200, dtype=sr.flight_summary.DTYPE)
    r["t"] = np.arange(len(r)) / 400
    r["controller_us"] = 1000 + np.arange(len(r)) * 2500
    r["latched"][80:180] = 1
    r["latch_reason"][80:180] = sr.STALE
    r["estop_age_s"][80] = .151
    r["q"][:81, 2] = (80 - np.arange(81)) * .0001
    r["qd"][:90, 2] = -.04
    return r


def test_rebound_and_a_second_burst_after_apparent_stillness():
    r = ring()
    r["q"][81:90, 2] = -.002
    r["qd"][109:120, 0] = .03
    r["q"][110:120, 0] = .001
    event, = sr.analyze(r, Kin(), .150)
    assert event["heartbeat"]["before_latch_tcp"]["path_mm"] == 6.
    assert event["heartbeat"]["through_hold_tcp"]["peak_mm"] == 8.
    assert event["heartbeat"]["age_minus_timeout_ms"] == 1.
    assert event["terminal_quiet_start_ms"] == 100.
    assert event["unlatch_ms"] == 250.
    tcp = event["tcp_to_quiet"]
    assert tcp["path_mm"] == 6.
    assert tcp["peak_mm"] == tcp["forward_mm"] == 2.
    assert tcp["final_mm"] == 0.
    assert tcp["transverse_mm"] == 1.


def test_no_borrowing_quiet_from_a_later_latch_or_recovery():
    r = ring()
    r["latched"][100:110] = 0
    r["latch_reason"][110:] = 1
    a, b = sr.analyze(r)
    assert "gap" in a and "terminal_quiet_start_ms" not in a
    assert b["terminal_quiet_start_ms"] == 0.
    assert "heartbeat" not in b and "tcp_full_hold" not in b


@pytest.mark.parametrize("fault", ["stale", "missing", "reversed", "nonfinite", "jump", "changed", "gap"])
def test_bad_feedback_cannot_supply_an_apparent_stop(fault):
    r = ring()
    if fault == "stale":
        r["controller_us"][120:135] = r["controller_us"][119]
    elif fault == "missing":
        r["controller_us"] = 0
    elif fault == "reversed":
        r["controller_us"][92] -= 4000
    elif fault == "nonfinite":
        r["qd"][143] = np.nan
    elif fault == "jump":
        r["t"][105:] += .03
    elif fault == "changed":
        r["controller_us"][81] = r["controller_us"][80]
        r["q"][81, 0] = .01
    else:
        r["t"][80:] += .02
    event, = sr.analyze(r, Kin())
    assert "gap" in event and "tcp_full_hold" not in event and "terminal_quiet_start_ms" not in event


def test_partial_recordings_preserve_unknowns():
    event, = sr.analyze(ring()[50:170], Kin())
    assert "gap" in event["heartbeat"]
    assert "recovery_gap" in event and "unlatch_ms" not in event
    event, = sr.analyze(ring()[90:])
    assert "gap" in event and "terminal_quiet_start_ms" not in event
    with pytest.raises(ValueError):
        sr.analyze(ring()[::-1])


def test_matching_stack_and_missing_description(tmp_path, monkeypatch):
    draw, stack = tmp_path / "draw", tmp_path / "stack"
    draw.mkdir()
    stack.mkdir()
    meta = {"run_id": "draw", "runtime": {"controller_reference": "/logs/stack/controller-process.json"},
            "started_at": "2026-01-01T00:00:00Z", "ended_at": "2026-01-01T00:00:00.5Z"}
    (draw / "meta.json").write_text(json.dumps(meta))
    (stack / "meta.json").write_text(json.dumps({"run_id": "other", "workflow": "ros-stack"}))
    with pytest.raises(ValueError, match="controller reference"):
        sr.report(draw, stack)
    (stack / "meta.json").write_text(json.dumps({"run_id": "stack", "workflow": "ros-stack"}))
    (stack / "xarm-flight.bin").write_bytes(b"tatbot-flight 2 xarm realtime0=1767225600 256\n" + ring().tobytes())

    def missing(_):
        raise ImportError("no ROS")

    monkeypatch.setattr(sr, "_geometry", missing)
    result = sr.report(draw, stack)
    assert result["physical_verdict"] == "inconclusive"
    assert result["gaps"] and result["recorded_urdf_sha256"] is None
    assert result["latches"][0]["terminal_quiet_start_ms"] == 25.
