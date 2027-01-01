"""A touch stops once what it is aimed by has moved: the overhead camera before it, the palette before and during it."""
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_calib import moved, program

SHA = "a" * 64


class Watch:
    """The file the stack's registration watch writes, one row a picture."""

    def __init__(self, tmp_path):
        self.path, self.stamp = tmp_path / "registration-watch.json", 0

    def see(self, centre=None, *, off_px=None, alert=False, registration=SHA, age_s=0.0):
        self.stamp += 1
        last = None if off_px is None else {"high": off_px > 4, "median_px": off_px, "limit_px": 4.0}
        self.path.write_text(json.dumps({
            "updated_ns": int((time.time() - age_s) * 1e9), "wrist_alert": alert, "registration": registration, "last": last,
            "palette": None if centre is None else {"stamp_ns": self.stamp, "centre_px": centre, "limit_px": 4.0}}))


@pytest.fixture
def watch(tmp_path, monkeypatch):
    found = Watch(tmp_path)
    monkeypatch.setattr(moved, "path", lambda: found.path)
    monkeypatch.setattr(moved, "STANDS_S", 0.0)
    return found


def test_a_moved_camera_is_the_watchs_alert_for_the_registration_in_use(watch):
    """2026-12-28: 97 px off, 73 s before the fix that the lens was aimed by."""
    watch.see(off_px=97.0, alert=True)
    assert "the overhead camera has moved since it was calibrated (97 px off, limit 4)" in moved.camera(moved.reading(), SHA)
    assert moved.camera(moved.reading(), "b" * 64) is None        # measured again since
    watch.see(off_px=97.0)                                        # one picture, as the arm swings: no alert yet
    assert moved.camera(moved.reading(), SHA) is None
    watch.see(off_px=1.0, alert=True)                             # seen in place again, not yet three times
    assert moved.camera(moved.reading(), SHA) is None
    watch.see(off_px=97.0, alert=True, age_s=60.0)                # the stack stopped a minute ago
    assert moved.reading() == {}
    watch.path.unlink()
    assert moved.reading() == {} and moved.camera({}, SHA) is None


class Goal:
    """An accepted Touch goal that ends once it is cancelled."""

    def __init__(self):
        self.cancelled = False

    def get_result_async(self):
        return SimpleNamespace(done=lambda: self.cancelled, result=lambda: None)

    def cancel_goal_async(self):
        self.cancelled = True


def rig_that_asks(why):
    rig = program.Rig.__new__(program.Rig)
    rig.node, rig.moved = None, why
    rig.rclpy = SimpleNamespace(ok=lambda: True, spin_until_future_complete=lambda node, future, timeout_sec: None)
    return rig


def test_a_running_touch_is_cancelled_and_the_way_home_is_not(watch):
    goal, said = Goal(), iter([None, None, "the palette moved"])
    rig = rig_that_asks(lambda: next(said))
    with pytest.raises(moved.MovedError, match="the palette moved"):
        rig._finish(goal)
    assert goal.cancelled
    for _ in range(2):                                            # nor is a caller's next try sent: there is no client
        with pytest.raises(moved.MovedError, match="the palette moved"):
            rig.goal(np.eye(4))
    cal = SimpleNamespace(rig=rig, stuck=True)
    rig.close = lambda: None
    program.close_rig(cal)
    assert rig.moved is None                                      # the lift after it goes ahead
