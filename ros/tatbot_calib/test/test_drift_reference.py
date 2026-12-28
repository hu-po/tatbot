"""Wrist and palette signals confirm, expire and recover independently."""
from types import SimpleNamespace as Obj

import cv2
import numpy as np
import pytest
from tatbot_calib import drift_reference as drift
from tatbot_calib.registration_watch import SECOND, Evidence, Watch
from tatbot_description import names, tool_spec


def test_direction_confirmation_and_recovery():
    state = Evidence()
    for i, value in enumerate([3, 3, -3, -3, -3]):
        state.depth(i * SECOND, value)
        assert state.alert == (i == 4)
    with pytest.raises(ValueError, match="repeated"):
        state.depth(4 * SECOND, 0.)
    with pytest.raises(ValueError, match="invalid"):
        state.depth(5 * SECOND, np.nan)
    for i in [5, 6, 11, 12, 13]:
        state.depth(i * SECOND, 0.)
        assert state.alert == (i < 13)


def test_binding(monkeypatch, tmp_path):
    binding = {"arm": "test", "bundle": "lens", "tool": "probe", "offsets": [0], "palette": {"ids": [1]}}
    site = {"binding": binding, "optical_center": [0, 0, .5]}
    record = {"arm": "test", "calibration_id": "lens", "rig": {"capture": "first"},
              "joint": {"site": site, "verification": {"site": site, "training_run": "first"},
                        "hub_camera_from_base": np.eye(4).tolist()}}
    monkeypatch.setattr(tool_spec, "active_tool_id", lambda *_: "probe")
    monkeypatch.setattr(drift.station, "joint_offsets", lambda *_: [0])
    args = record, Obj(arm="test"), None, tmp_path
    assert drift.hub(*args)[1] == "hub"
    np.testing.assert_allclose(drift.height(record, {"ids": [1]}), [0, 0, .5])
    record["joint"]["method"] = drift.joint_registration.METHOD
    with pytest.raises(ValueError, match="invalid verification depth"):
        drift.height(record, {"ids": [1]})
    site["depth_center"] = [0, 0, .503]
    np.testing.assert_allclose(drift.height(record, {"ids": [1]}), [0, 0, .503])
    with pytest.raises(ValueError, match="palette"):
        drift.height(record, {"ids": [2]})
    record["joint"]["hub_camera_from_base"][0][0] = 2.
    with pytest.raises(ValueError, match="rigid"):
        drift.hub(*args)
    binding["tool"] = "marker"
    with pytest.raises(ValueError, match="tool"):
        drift.hub(*args)
    record["calibration_id"] = "other"
    with pytest.raises(ValueError, match="binding"):
        drift.height(record, {"ids": [1]})


def depth_frame(mm):
    msg = Obj(stamp=Obj(sec=1, nanosec=0), frame_id=names.WORLD)
    raw = np.full((64, 64), mm, dtype=np.uint16)
    return Obj(header=msg, format="16UC1; png", data=cv2.imencode(".png", raw)[1].tobytes())


def test_matched_depth_on_relocated_tag():
    watch = Watch.__new__(Watch)
    watch.reset()
    watch.center = np.array([.1, .2, .5])
    watch.transform = np.eye(4)
    watch.info = {"intrinsics": {"width": 64, "height": 64, "fx": 80., "fy": 80., "ppx": 32., "ppy": 32.},
                  "depth_units_m": .001}
    watch.identity = {"target": "palette"}
    watch.inventory = Obj(target=lambda name: Obj(name=name, ids=[1] if name == "palette" else [2]))
    seen = [Obj(tag_id=1, corners_px=np.array([[12, 12], [52, 12], [52, 52], [12, 52]]))]
    assert watch.check_depth(SECOND + 1, depth_frame(503), seen) == "no matched depth"
    assert "hidden" in watch.check_depth(SECOND, depth_frame(503), [])
    assert "expected one" in watch.check_depth(SECOND, depth_frame(503), seen + [Obj(tag_id=2)])
    assert "insufficient" in watch.check_depth(SECOND, depth_frame(0), seen)
    assert watch.depth.last is None
    assert watch.check_depth(SECOND, depth_frame(503), seen) == "suspect"
    assert watch.depth.last["delta_mm"] == pytest.approx(3., abs=.001)
    assert not watch.evidence.alert


def test_late_depth_waits_from_receipt_not_exposure(monkeypatch):
    from collections import deque

    from tatbot_calib import registration_watch as monitor

    monkeypatch.setattr(monitor.time, "time_ns", lambda: SECOND + 300_000_000)
    monkeypatch.setattr(monitor.time, "monotonic", lambda: 10.)
    color, depth, old = depth_frame(500), depth_frame(500), depth_frame(500)
    old.header.stamp.sec = 0
    images = deque([(color, 9.98)])
    assert monitor.take_pair(images, [old]) is None
    assert monitor.take_pair(images, [old, depth]) == (SECOND, color, depth)
    assert not images
    images.append((color, 9.8))
    assert monitor.take_pair(images, [old]) == (SECOND, color, None)
