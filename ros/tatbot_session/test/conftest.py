"""The session tests use a local station touch and a synthetic registry for both xArm D405s."""
from __future__ import annotations

import os

import pytest
from tatbot_motion.testing import capped_repo, use_capped_palette  # noqa: F401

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
def _no_live_constellation_store(tmp_path, monkeypatch):
    """A test's limb constellations stay in its own folder: the real store holds the person in the chair's enrolled
    limb, and a test that wrote there forgot the owner's forearm (2026-12-16)."""
    from tatbot_session import limb_constellation

    monkeypatch.setattr(limb_constellation, "STORE", tmp_path / "constellations")


@pytest.fixture(autouse=True)
def _no_live_station_touch(tmp_path, monkeypatch):
    from tatbot_motion import station

    monkeypatch.setattr(station, "touch_path", lambda arm: tmp_path / f"no-station-touch-{arm}.json")


@pytest.fixture(autouse=True)
def _xarm_wrist_cameras(tmp_path, monkeypatch):
    import tatbot_description  # noqa: F401  (it puts scripts/lib, wrist_cameras' home, on the path)
    import wrist_cameras

    path = tmp_path / "vision.toml"
    path.write_text(XARM_WRIST)
    monkeypatch.setattr(wrist_cameras, "registry_path", lambda _repo: path)


_over_budget = []


def pytest_runtest_logreport(report):
    budget = float(os.environ.get("TATBOT_TEST_BUDGET_S", "60"))
    if (report.when == "call" and report.passed and "slow" not in report.keywords
            and budget > 0 and report.duration > budget):
        _over_budget.append((report.nodeid, report.duration))


def pytest_sessionfinish(session, exitstatus):
    if _over_budget:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        for nodeid, duration in _over_budget:
            reporter.write_line(f"{nodeid}: {duration:.1f}s exceeds the test budget; mark slow or make cheaper")
        session.exitstatus = max(int(exitstatus), 1)
