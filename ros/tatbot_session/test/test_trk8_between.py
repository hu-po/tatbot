"""Unit tests for the TRK8 Tracker relative-motion adapter (anchor_relative / feed_relative / project_relative_se2)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_session import track
from tatbot_session.page_filter import PageFilter
from tatbot_session.reading_log import ReadingLog

REPO = Path(__file__).resolve().parents[3]


def _se2(dx: float, dy: float, dth: float) -> np.ndarray:
    c, s = float(np.cos(dth)), float(np.sin(dth))
    return np.array([[c, -s, dx], [s, c, dy], [0.0, 0.0, 1.0]], dtype=float)


def _se3_z(dx: float, dy: float, dz: float, yaw: float) -> np.ndarray:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([
        [c, -s, 0.0, dx],
        [s, c, 0.0, dy],
        [0.0, 0.0, 1.0, dz],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)


def _make_tracker(tmp_path: Path, modes: dict[str, str], moves=()) -> track.Tracker:
    (tmp_path / "program.json").write_text(json.dumps({"substrate": "human_skin", "placement": {"site": "forearm"}}))
    cal = tmp_path / "wrist-gauge-xarm-wrist_1.json"
    cal.write_text(json.dumps({"tip_cam_m": [0.0, 0.0, 0.1]}))
    ex = SimpleNamespace(
        repo=REPO,
        arm="xarm",
        run_dir=tmp_path,
        overhead_at=0.0,
        pen=SimpleNamespace(mode="ink"),
        tool_id="lutin-3rl-bugpin",
        _timed_moves=lambda since: [(t, m) for t, m in moves if t > since],
        _followed=lambda: np.eye(3),
        clock=SimpleNamespace(now=lambda: 10.0),
    )
    tracker = track.Tracker.__new__(track.Tracker)
    tracker.ex = ex
    tracker.tracker_modes = dict(modes)
    tracker.field = PageFilter(centre=(0.0, 0.0))
    tracker._fed = 0.0
    tracker._viewing = False
    tracker.last_hover_markers = None
    tracker.views = ()
    tracker.readings = ReadingLog(ex, cal, [])
    return tracker


def test_project_relative_se2_recovers_setup_page_motion_across_camera_move():
    """Camera-frame 3D skin motion projects cleanly into setup_page SE(2) even when camera moves between t0 and t1."""
    setup_page = _se3_z(0.35, -0.12, 0.05, np.radians(25.0))
    base_from_cam_0 = _se3_z(0.36, -0.10, 0.22, np.radians(-15.0))
    base_from_cam_1 = _se3_z(0.39, -0.07, 0.24, np.radians(-10.0))

    # True sheet motion in setup_page: +3.0 mm X, -2.0 mm Y, +1.5 deg yaw
    true_dx, true_dy, true_yaw = 0.003, -0.002, float(np.radians(1.5))
    t_page_motion = _se3_z(true_dx, true_dy, 0.0, true_yaw)
    t_base_motion = setup_page @ t_page_motion @ np.linalg.inv(setup_page)
    cam_motion_3d = np.linalg.inv(base_from_cam_1) @ t_base_motion @ base_from_cam_0

    projected = track.Tracker.project_relative_se2(cam_motion_3d, base_from_cam_0, base_from_cam_1, setup_page)
    expected = _se2(true_dx, true_dy, true_yaw)
    assert np.allclose(projected, expected, atol=1e-9)


@pytest.mark.parametrize("mode, expect_verdict, expect_log, expect_shift", [
    ("off", None, False, False),
    ("shadow", None, True, False),
    ("fused", "added", True, True),
])
def test_feed_relative_honors_mode_and_logs_valid_track_reading(tmp_path, mode, expect_verdict, expect_log, expect_shift):
    """TRK8: feed_relative respects off/shadow/fused, updates PageFilter only when fused, and writes valid readings."""
    lib = str(REPO / "scripts" / "lib")
    if lib not in sys.path:
        sys.path.insert(0, lib)
    from track_reading import read_readings
    from tracker_catalogue import load

    tracker = _make_tracker(tmp_path, {"wrist_tags": "fused", "overhead_tags": "off", "skin_dense": mode})
    try:
        # Seed initial wrist pose at t=1.0
        row0 = {"inliers": 6, "rms_m": 0.0005, "cam_from_print": np.eye(4), "yaw_rad": 0.0}
        assert tracker._sample(1.0, np.zeros(2), np.zeros(2), row0, np.eye(3), False) == "added"
        assert (1.0 in tracker.field._anchors) is (mode == "fused")

        move = _se2(0.002, -0.0015, float(np.radians(0.4)))
        cov = np.diag([0.0006 ** 2, 0.0006 ** 2, float(np.radians(0.5)) ** 2])
        verdict = tracker.feed_relative("skin_dense", 1.0, 2.0, move, cov, count=420)
        assert verdict == expect_verdict
        if expect_shift:
            assert tracker.field.x[0] > 2e-4
            assert tracker.field.x[1] < -1.5e-4
        else:
            assert np.allclose(tracker.field.x[:3], 0.0, atol=1e-9)
    finally:
        tracker.readings.close(wait=True)

    path = tmp_path / "track-readings.jsonl"
    rows = []
    if path.exists():
        with path.open() as stream:
            rows = list(read_readings(stream, load(), allow_truncated_tail=False))
    rel_rows = [r for r in rows if r["tracker"] == "skin_dense"]
    assert bool(rel_rows) is expect_log
    if expect_log:
        assert rel_rows[0]["mode"] == mode
        assert rel_rows[0]["measures"] == "skin_motion"
        assert rel_rows[0]["reference"] == "between_frames"
        assert rel_rows[0]["count"] == 420
        assert rel_rows[0]["value"]["frame"] == "setup_page"
        assert rel_rows[0]["value"]["t0"] == 1.0
        assert rel_rows[0]["value"]["t1"] == 2.0


def test_feed_relative_handles_cleared_anchor_and_nis_outlier(tmp_path):
    """After rebased()/retracked() clears anchors, feed_relative returns None cleanly; wild jumps are gated ('held')."""
    tracker = _make_tracker(tmp_path, {"wrist_tags": "fused", "overhead_tags": "off", "skin_dense": "fused"})
    try:
        assert tracker.anchor_relative(1.0) is True
        cov = np.diag([0.0006 ** 2, 0.0006 ** 2, float(np.radians(0.5)) ** 2])
        # Wild 50 mm jump must be rejected by NIS gate
        before = tracker.field.x.copy()
        assert tracker.feed_relative("skin_dense", 1.0, 2.0, _se2(0.05, 0.0, 0.0), cov, count=350) == "held"
        assert np.allclose(tracker.field.x, before, atol=1e-12)

        # After retracked() clears anchors, stale t0=1.0 returns None without raising KeyError
        tracker.field.retracked(0.003, 0.05)
        assert tracker.feed_relative("skin_dense", 1.0, 3.0, _se2(0.001, 0.0, 0.0), cov, count=350) is None
    finally:
        tracker.readings.close(wait=True)


def test_feed_relative_alongside_overhead_and_wrist_preserves_fk_gradient_and_pd_cov(tmp_path):
    """Fusing between() alongside overhead_tags and wrist_tags keeps FK gradient x[3:9] bounded and P positive definite."""
    moves = [
        (2.0, (0.0, 0.0, _se2(0.001, 0.0, 0.0), None, None, 6)),
        (4.0, (0.0, 0.0, _se2(0.002, -0.001, 0.0), None, None, 6)),
    ]
    tracker = _make_tracker(tmp_path, {"wrist_tags": "fused", "overhead_tags": "fused", "skin_dense": "fused"}, moves=moves)
    try:
        # Establish wrist tag samples across the page so FK gradient x[3:9] is observable
        for k, (t, u) in enumerate(((1.0, [-0.03, -0.02]), (1.5, [0.03, -0.02]), (1.8, [0.0, 0.03]))):
            row = {"inliers": 8, "rms_m": 0.0004, "cam_from_print": np.eye(4), "yaw_rad": 0.0}
            assert tracker._sample(t, np.asarray(u), np.array([0.0005, -0.0003]), row, np.eye(3), k > 0) == "added"

        grad_before = tracker.field.x[3:9].copy()
        cov = np.diag([0.0006 ** 2, 0.0006 ** 2, float(np.radians(0.5)) ** 2])
        assert tracker.feed_relative("skin_dense", 1.0, 2.5, _se2(0.001, 0.0, 0.0), cov, count=500) == "added"
        assert tracker.feed_relative("skin_dense", 1.0, 4.5, _se2(0.002, -0.001, 0.0), cov, count=500) == "added"

        # Covariance remains symmetric positive definite and FK gradient does not blow up
        p = tracker.field.P
        assert np.allclose(p, p.T, atol=1e-12)
        assert float(np.linalg.eigvalsh(p)[0]) > 0.0
        assert float(np.linalg.norm(tracker.field.x[3:9] - grad_before)) < 0.05
    finally:
        tracker.readings.close(wait=True)
