"""The wrist gauge on the probe body's top (tatbot_calib.gaugecal)."""
from __future__ import annotations

from tatbot_calib import gaugecal


def test_a_tight_correction_past_three_mm_is_not_adopted(tmp_path):
    """2026-10-22: a setup left on the wrist tags' registration read the station's height ~9 mm off, and its gauge
    holds agreed on +8.75 +- 0.09 mm, which was adopted: the known heights were wrong, not the gauge."""
    from types import SimpleNamespace

    said = []
    cal = SimpleNamespace(say=said.append, run=SimpleNamespace(dir=tmp_path), tip0=None)
    rows = [{"known_m": 0.011 + d, "read_m": 0.011 - 0.00875, "normal_cam": [0.0, 0.0, -1.0]}
            for d in (0.0, 0.0001, -0.0001, 0.00005)]
    installed = tmp_path / "wrist-gauge-xarm.json"
    installed.write_text('{"tip_cam_m": [0.0, 0.0, 0.15]}')
    assert gaugecal.finish(cal, rows, {"tip_cam_m": [0.0, 0.0, 0.15]}, installed, "a-tool", adopt=True) == 3
    assert "not adopted" in said[-1] and installed.read_text() == '{"tip_cam_m": [0.0, 0.0, 0.15]}'
