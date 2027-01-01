"""The palette-tag fix's freshness checks with clock-skew tolerance (ros/README.md section 7)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from tatbot_calib import station
from tatbot_description import repo_root

PALETTE, CAPS = station.palette_files(repo_root(None), "merged_palette_v9")   # the ink palette: caps and a camera
T0 = station.parse_utc("2026-09-28T16:00:00Z")


def rigid(xyz, yaw_deg=0.0):
    out = np.eye(4)
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    out[:2, :2] = [[c, -s], [s, c]]
    out[:3, 3] = xyz
    return out


def fix_at(xyz, yaw_deg=0.0, source="overhead_tag", utc="2026-09-28T16:00:00Z"):
    base_from_palette = rigid(xyz, yaw_deg)
    ball = (base_from_palette @ np.append(station.ball_in_palette(PALETTE), 1.0))[:3]
    return station.StationFix("left", base_from_palette, ball, utc, source)


def test_a_fix_from_before_the_run_or_too_old_is_refused():
    fix = fix_at([0.21, -0.27, 0.064])
    assert station.require_fresh(fix, T0 - 60.0, now=T0 + 30.0) == pytest.approx(30.0)
    with pytest.raises(station.StaleStationError, match="before this run started"):
        station.require_fresh(fix, T0 + 60.0, now=T0 + 90.0)   # the palette can have moved since
    with pytest.raises(station.StaleStationError, match="ago"):
        station.require_fresh(fix, T0 - 60.0, now=T0 + 700.0)
    with pytest.raises(station.StaleStationError, match="ahead"):
        station.require_fresh(fix, T0 - 60.0, now=T0 - 30.0)
    # a few seconds of skew between the camera node's stamp and this node's clock is not a refusal
    assert station.require_fresh(fix, T0 + 3.0, now=T0 - 2.0) == 0.0
