"""Unit tests for pure overhead and wrist watch predicates in tatbot_session.watch."""

from __future__ import annotations

import numpy as np
import pytest
from tatbot_session import watch


def test_tilt_step_rad_uses_normal_angle_for_slopes_and_falls_back_to_scalar():
    # Zero step on identical slopes.
    s0 = (0.0, 0.0)
    assert watch.tilt_step_rad((0.0, s0), (0.0, s0)) == pytest.approx(0.0, abs=1e-12)

    # Same-axis rigid roll 0 -> 8 deg.
    s8 = (float(np.tan(np.radians(8.0))), 0.0)
    assert watch.tilt_step_rad((0.0, s0), (np.radians(8.0), s8)) == pytest.approx(np.radians(8.0), abs=1e-9)

    # Sign-reversing rigid roll +3 deg -> -3 deg: scalar |Δtilt| is 0, vectorial normal angle is 6 deg.
    sp3 = (float(np.tan(np.radians(3.0))), 0.0)
    sm3 = (-float(np.tan(np.radians(3.0))), 0.0)
    assert watch.tilt_step_rad((np.radians(3.0), sp3), (np.radians(3.0), sm3)) == pytest.approx(
        np.radians(6.0), abs=1e-9
    )

    # Orthogonal tilt +3 deg x -> +3 deg x, +5 deg y: exact normal angle > scalar difference (2.83 deg).
    s_orth = (float(np.tan(np.radians(3.0))), float(np.tan(np.radians(5.0))))
    step_orth = watch.tilt_step_rad((np.radians(3.0), sp3), (np.arctan(np.hypot(*s_orth)), s_orth))
    assert np.degrees(step_orth) == pytest.approx(4.993, abs=0.02)

    # Steep flank 14 deg -> 16 deg along the same axis stays exact 2.0 deg (no sec^2 inflation).
    s14 = (float(np.tan(np.radians(14.0))), 0.0)
    s16 = (float(np.tan(np.radians(16.0))), 0.0)
    assert watch.tilt_step_rad((np.radians(14.0), s14), (np.radians(16.0), s16)) == pytest.approx(
        np.radians(2.0), abs=1e-9
    )

    # Scalar-only fallback when either slope is absent.
    assert watch.tilt_step_rad((np.radians(1.8), None), (np.radians(7.7), None)) == pytest.approx(
        np.radians(5.9), abs=1e-12
    )
    assert watch.tilt_step_rad((np.radians(1.8), sp3), (np.radians(7.7), None)) == pytest.approx(
        np.radians(5.9), abs=1e-12
    )
