"""The session tests use a synthetic registry for both xArm D405s."""
from __future__ import annotations

import pytest

XARM_WRIST = """
schema_version = 1
[sync]
""" + "".join(f"""
[[cameras.realsense]]
name = "{name}"
serial = "{serial}"
role = "{role}"
group = "d405"
arm = "xarm"
owner_role = "ros"
optical_frame = "xarm/{prefix}_color_optical_frame"
depth_optical_frame = "xarm/{prefix}_depth_optical_frame"
[cameras.realsense.color]
stream = "color"
width = 640
height = 480
fps_num = 30
fps_den = 1
[cameras.realsense.depth]
stream = "depth"
width = 640
height = 480
fps_num = 30
fps_den = 1
""" for name, serial, role, prefix in (("realsense2", "000000000000", "wrist_2", "realsense2"),
                                       ("realsense1", "000000000001", "wrist_1", "realsense1")))


@pytest.fixture(autouse=True)
def _xarm_wrist_cameras(tmp_path, monkeypatch):
    import tatbot_description  # noqa: F401  (it puts scripts/lib, wrist_cameras' home, on the path)
    import wrist_cameras

    path = tmp_path / "vision.toml"
    path.write_text(XARM_WRIST)
    monkeypatch.setattr(wrist_cameras, "registry_path", lambda _repo: path)
