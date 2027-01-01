"""gauge_derive: a wrist gauge's tip follows the fitted cartridge's tip through its camera's hand-eye, replayed on
the 3RL -> 7RL swap of 2026-11-10, where the session camera's gauge was also measured again."""
from __future__ import annotations

import gauge_derive
import pytest

# The session camera's gauge before the swap (measured with the 3RL), its hand-eye from that morning's `calib
# wristcam`, the tip the sweep adopted for the 7RL (across its axis only), and the gauge `calib gauge` then measured.
BEFORE = {"tip_cam_m": [0.0048783, 2.58e-05, 0.1570501], "cone_end_cam_m": [0.0016647, 0.0009743, 0.1516806],
          "axis_cam": [0.7287099, -0.2206857, 0.6482898], "normal_cam": [-0.7287099, 0.2206857, -0.6482898],
          "tip_length_m": 0.0060322, "measured_with": "lutin-3rl-bugpin", "tool": "lutin-3rl-bugpin",
          "utc": "2026-11-10T17:04:21Z", "run": "20261110T165856Z-node-8676", "correction_m": -0.0017322}
MOUNT_FROM_CAMERA = [[0.6848225, 0.2345825, -0.6899197, 0.1060959], [0.000178, 0.9467148, 0.3220731, -0.0525109],
                     [0.7287099, -0.2206857, 0.6482898, -0.032699], [0.0, 0.0, 0.0, 1.0]]
TIP_3RL, TIP_7RL = [0.002817, -0.002736, 0.070932], [0.002582, -0.002697, 0.070932]
SWEEP = "20261110T193725Z-node-5042"


def _derived(gauge=BEFORE, then=TIP_3RL, now=TIP_7RL):
    return gauge_derive.derive(gauge, then, now, [row[:3] for row in MOUNT_FROM_CAMERA[:3]], tool_id="lutin-7rl",
                               run=SWEEP, utc="2026-11-10T19:46:46Z")


def test_derive_refuses_wide_end_cross_tool_and_large_body_jumps():
    """Deriving a needle pen from a wide-end tool (e.g. a laser pen) or across a >25 mm tip jump would carry over
    incompatible end_radius_m and hand-eye geometry; derive must refuse both."""
    wide = {**BEFORE, "measured_with": "picosecond-laser-pen", "tool": "picosecond-laser-pen",
            "end_radius_m": 0.009, "body_radius_m": 0.027}
    with pytest.raises(gauge_derive.NotDerivedError, match="wide end_radius_m"):
        _derived(gauge=wide)
    far_tip = [TIP_3RL[0], TIP_3RL[1], TIP_3RL[2] + 0.064]
    with pytest.raises(gauge_derive.NotDerivedError, match="derive limit"):
        _derived(now=far_tip)
