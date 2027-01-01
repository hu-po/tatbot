"""The wrist hand-eye's fit (tatbot_calib.wristcam)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from tatbot_calib import camera_fit, wristcam


@pytest.mark.parametrize("record", [{}, {"mount_only": True}, {"end_radius_m": 0.009}])
def test_a_fit_its_holds_do_not_settle_leaves_the_installed_gauge(tmp_path, record):
    """2026-12-28: four holds of a palette that moved in the run, any one of which turned the answer over, replaced a
    good gauge with a camera 20 mm from its mount."""
    path = tmp_path / "wrist-gauge.json"
    path.write_text("{}\n")
    cal = SimpleNamespace(run=SimpleNamespace(dir=tmp_path), say=lambda *a: None)
    result = {"tip_spread_m": 53.093, "tip_seen_apart_px": 0.5, "tip_seen_depth_m": 0.15}
    lines = []
    assert wristcam._finish(cal, path, result, record, lines, True) == 3
    assert "Keep the palette and the arm's stand still" in lines[-1] and "opaque" not in lines[-1]
    assert path.read_text() == "{}\n" and not wristcam.hand_eye_path(path).exists()
    assert wristcam._finish(cal, path, {**result, "tip_spread_m": 0.0041}, record, [], True) == 0


def test_a_scattered_run_keeps_its_views_and_a_tight_one_drops_its_bad_one():
    # a marker's run of 2026-12-30: cut at 3 px it kept 4 of 20, and any one of those moved the tip 6 mm
    scattered = [4.2, 2.7, 6.9, 10.1, 6.8, 6.6, 10.3, 4.4, 3.1, 2.5,
                 2.5, 3.7, 4.2, 7.1, 4.2, 2.6, 4.6, 3.1, 7.2, 3.2]
    assert len(camera_fit.kept(scattered)) >= 18
    assert camera_fit.kept([0.5, 0.6, 4.0, 0.4, 0.7, 0.5]).tolist() == [0, 1, 3, 4, 5]
