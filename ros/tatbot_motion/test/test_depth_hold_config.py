"""The dry depth hold's operator mode and clearance settings in motion.yaml."""

import pytest
import tatbot_motion as motion


def test_stock_depth_hold_is_an_unpowered_preview():
    hold = motion.load_motion()["pen"]["trim"]["hold"]
    assert hold["mode"] == "preview"
    assert hold["preview_lift_m"] == 0.001
    assert hold["preview_clearance_m"] == 0.0027


@pytest.mark.parametrize("mode", ["preview", "tactile"])
def test_accepts_both_depth_hold_modes(mode):
    pen = motion.load_motion()["pen"]
    pen["trim"]["hold"].update(mode=mode, preview_lift_m=0.0, preview_clearance_m=0.0027)
    motion._check_pen(pen, "test")


@pytest.mark.parametrize(("key", "bad"), [
    ("mode", "powered"), ("mode", None), ("preview_lift_m", -0.001), ("preview_lift_m", 0.011),
    ("preview_lift_m", float("nan")), ("preview_lift_m", None), ("preview_clearance_m", 0), ("preview_clearance_m", -0.001),
    ("preview_clearance_m", "high"), ("preview_clearance_m", 0.011), ("preview_clearance_m", float("inf")),
])
def test_refuses_invalid_depth_hold_settings(key, bad):
    pen = motion.load_motion()["pen"]
    pen["trim"]["hold"][key] = bad
    with pytest.raises(ValueError, match=key):
        motion._check_pen(pen, "test")
