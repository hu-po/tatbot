"""The ultrasound display's echoes."""
import numpy as np
from sensor_msgs.msg import Image
from tatbot_rerun import ultrasound


def test_live_scan_takes_the_echoes_of_the_same_picture_and_never_the_picture_itself():
    from types import SimpleNamespace

    from builtin_interfaces.msg import Time as Stamp

    placed = []
    node = SimpleNamespace(create_subscription=lambda *a, **k: None, failed=set(), bus=None,
                           tr=SimpleNamespace(RateLimiter=lambda hz: SimpleNamespace(ready=lambda: True)),
                           splats=SimpleNamespace(ingest_ultrasound_frame=lambda pixels, *a, **k: placed.append(pixels)),
                           _lookup=lambda *a: np.eye(4), _page_pose=lambda: None)
    view = ultrasound.UltrasoundView(node, "draw/ros")
    view.geometry = {"picture": {"rows": 2, "cols": 2, "pixel_mm": 1.0, "x0_mm": 0.0, "z0_mm": 0.0}}
    view._draw = lambda *a: None

    def image(level, sec):
        msg = Image(height=2, width=2, encoding="mono8", step=2, data=bytes([level] * 4))
        msg.header.stamp = Stamp(sec=sec)
        return msg

    view.on_image(image(200, 1))                       # in air: no echoes were sent
    view.on_echoes(image(90, 2))
    view.on_image(image(200, 2))
    view.on_image(image(200, 3))                       # the last picture's echoes are not this one's
    assert not node.failed and [int(p[0, 0]) for p in placed] == [90]
