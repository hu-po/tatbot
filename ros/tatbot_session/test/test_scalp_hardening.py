"""Tests for scalp hardening: peel-gate streak confirmation, 2-marker RMS tolerance, and depth-hold headroom."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_session import state
from tatbot_session.executor import ArmExecutor
from tatbot_session.executor_page import _PageMixin
from tatbot_session.track import Tracker


def test_peel_rejection_requires_consecutive_frames_before_aborting():
    ex = SimpleNamespace(stack={"page": {"constellation": {"peel_confirm_frames": 2}}}, _peel_reacquire_why="")
    trk = SimpleNamespace(ex=ex, _peel_streak=0)
    # Single noisy frame does not trigger stroke abort
    assert Tracker._record_peel_rejection(trk, "constellation sticker peel gate ({420: 10.75, 422: 10.75})") is False
    assert ex._peel_reacquire_why == ""
    # Second consecutive rejection confirms and aborts
    assert Tracker._record_peel_rejection(trk, "constellation sticker peel gate ({420: 10.75, 422: 10.75})") is True
    assert "420: 10.75" in ex._peel_reacquire_why


def test_two_marker_clean_subset_allows_4p75px_rms_when_geometry_holds():
    ref_corners = {
        421: np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.01, 0.01, 0.0], [0.0, 0.01, 0.0]]),
        422: np.array([[0.05, 0.0, 0.0], [0.06, 0.0, 0.0], [0.06, 0.01, 0.0], [0.05, 0.01, 0.0]]),
    }
    tracker = SimpleNamespace(
        profile=SimpleNamespace(sigma_warp_m=0.001),
        reference=SimpleNamespace(corners_base=ref_corners, overhead_bias={}),
    )
    clean_warp = SimpleNamespace(reproj_rms_px=4.75, warps_m={}, rot=np.eye(3))
    wrist = [SimpleNamespace(sigma_px=0.8)]
    why = _PageMixin._verify_two_marker_clean_subset(
        tracker, clean_warp, [421, 422], 420, wrist=wrist, overhead=None, pre_rot=np.eye(3), full_rot=np.eye(3),
    )
    assert why == ""
    # Still rejects genuinely bad RMS (> 5.5 px)
    bad_warp = SimpleNamespace(reproj_rms_px=6.2, warps_m={}, rot=np.eye(3))
    why_bad = _PageMixin._verify_two_marker_clean_subset(
        tracker, bad_warp, [421, 422], 420, wrist=wrist, overhead=None, pre_rot=np.eye(3), full_rot=np.eye(3),
    )
    assert "reprojection RMS 6.20px" in why_bad


def test_depth_hold_upward_headroom_past_4mm_and_preserved_on_take():
    events, ledger_rows = [], []
    ex = state.bare(ArmExecutor)
    ex.arm = "xarm"
    ex.motion = {
        "pen": {
            "trim": {
                "step_m": 0.00025,
                "limit_m": 0.004,
                "hold": {"up_limit_m": 0.008, "mode": "preview", "draw_offset_m": 0.0},
            }
        }
    }
    ex.resource = {"id": "blue", "tool": {"id": "marker"}}
    ex.trims = {"marker": 0.004}
    ex.depth_holding = True
    ex._hold_from = 0.004
    ex.pen = None
    ex.depth_held = frozenset()
    ex.depth_layers = {}
    ex.ledger = SimpleNamespace(append=lambda *a, **k: ledger_rows.append((a, k)))
    ex.node = SimpleNamespace(event=lambda *a, **k: events.append(k.get("text", "")))
    ex._curved = lambda: True
    ex._hold_mode = lambda: "preview"
    ex.trim_in_use = lambda: ex.trim_target()

    # While holding at +4.00 mm, Fn+W (up) can lift past +4.00 mm up to +8.00 mm
    for _ in range(4):
        ex.on_key("up")
    assert ex.trim_target() == pytest.approx(0.005)
    assert any("-4.0/+8.0" in msg for msg in events)

    # Taking the depth at +5.00 mm preserves +5.00 mm instead of clamping down to +4.00 mm
    op = {"id": "s0001"}
    ex._depth_take(op, [{"trim_m": 0.005, "held_m": 0.005, "xy_m": [0.0, 0.0]}], ex.ledger)
    assert ex.trim_target() == pytest.approx(0.005)

    # Downward limit remains strictly -4.00 mm
    ex.depth_holding = False
    ex.trims["marker"] = -0.004
    ex.on_key("down")
    assert ex.trim_target() == pytest.approx(-0.004)
