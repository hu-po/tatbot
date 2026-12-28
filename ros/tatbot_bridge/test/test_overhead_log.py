"""overhead_log: its settings, the info record, and one capture published as JPEG colour and lossless PNG depth."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
from tatbot_bridge import overhead_log_node as ol

INTRINSICS = {"schema": "tatbot.camera-intrinsics/1", "fx": 640.0, "fy": 640.0, "ppx": 320.0, "ppy": 240.0}


def _shot(stamp_ns=1_700_000_000_123_456_789):
    image = np.zeros((48, 64, 3), np.uint8)
    image[10:20, 10:30] = (0, 0, 255)
    units = 0.0001
    raw = np.arange(48 * 64, dtype=np.uint16).reshape(48, 64) * 7
    return {"image": image, "stamp_ns": stamp_ns,
            "metadata": {"attributes": {"intrinsics": json.dumps(INTRINSICS)}},
            "depth_metadata": {"attributes": {"depth_units_m": units}},
            "depth_m": raw.astype(np.float32) * np.float32(units)}, raw


def test_settings_take_stack_yaml_over_the_defaults():
    assert ol.settings({}) == {"hz": 1.0, "depth_every_s": 10.0, "jpeg_quality": 85}
    assert ol.settings({"overhead_log": {"hz": 2, "depth_every_s": 0}})["hz"] == 2.0


def test_a_capture_goes_out_as_jpeg_colour_png_depth_and_its_optics():
    live = []
    sent = {"image": [], "depth": [], "info": []}
    node = SimpleNamespace(cfg=ol.settings({}), info=None, depth_at=-1e9,
                           pub_watch=SimpleNamespace(publish=live.append, get_subscription_count=lambda: 1),
                           pub_image=SimpleNamespace(publish=sent["image"].append),
                           pub_depth=SimpleNamespace(publish=sent["depth"].append),
                           pub_info=SimpleNamespace(publish=sent["info"].append))
    shot, raw = _shot()
    ol.OverheadLog._publish(node, shot)
    (image,), (depth,), (info,) = sent["image"], sent["depth"], sent["info"]
    assert json.loads(info.data)["stamp_ns"] == shot["stamp_ns"]
    assert image.format == "jpeg" and image.header.frame_id == "world"
    assert (image.header.stamp.sec, image.header.stamp.nanosec) == (1_700_000_000, 123_456_789)
    assert cv2.imdecode(np.frombuffer(bytes(image.data), np.uint8), cv2.IMREAD_COLOR).shape == (48, 64, 3)
    back = cv2.imdecode(np.frombuffer(bytes(depth.data), np.uint8), cv2.IMREAD_UNCHANGED)
    assert depth.format == "16UC1; png" and back.dtype == np.uint16 and np.array_equal(back, raw)   # lossless
    record = json.loads(info.data)
    assert record["intrinsics"]["fx"] == 640.0 and record["depth_units_m"] == 0.0001
    ol.OverheadLog._publish(node, shot)                       # the same optics, and depth only every 10 s
    assert len(sent["info"]) == 1 and len(sent["depth"]) == 1 and len(sent["image"]) == 2
    shot["stamp_ns"] += 1
    shot["metadata"]["calibration_id"] = "other"
    ol.OverheadLog._publish(node, shot)
    assert json.loads(sent["info"][-1].data)["calibration_id"] == "other"
    assert len(live) == 3 and len(sent["depth"]) == 1
    assert live[0] is depth and live[-1].header == sent["image"][-1].header
    node.cfg["depth_every_s"] = 0
    ol.OverheadLog._publish(node, shot)
    assert len(live) == 3 and len(sent["depth"]) == 1
