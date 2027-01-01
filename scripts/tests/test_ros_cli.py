"""`tatbot ros`: black-box CLI dry runs and kept helper contracts (no ssh, no ROS)."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
from types import SimpleNamespace

import pytest
from cli_runner import REPO, tatbot
from tatbot_cli import nodes, stack

NMAP = nodes.load(REPO)
HAS_ROS_NODE = len(nodes.nodes_with(NMAP, "ros")) == 1
needs_fleet = pytest.mark.skipif(not HAS_ROS_NODE, reason="config/nodes.json names no single ros node")
ARM = stack.drawing_arm(REPO)


def stack_arm_program(arm: str = ARM) -> dict:
    """The fixture program, prepared for the stack's drawing arm (xArm)."""
    from ros_program_fixtures import program

    return {**program(), "arm": arm}


def _native_probe():
    path = REPO / "ros/tatbot_bringup/scripts/check_native.py"
    spec = importlib.util.spec_from_file_location("check_native", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    return probe


@needs_fleet
def test_a_draw_uses_the_xarm_and_refuses_other_arm_programs(tmp_path):
    theirs, others = tmp_path / "program.json", tmp_path / "other.json"
    theirs.write_text(json.dumps(stack_arm_program()))
    others.write_text(json.dumps(stack_arm_program("other")))
    proc = tatbot("--dry-run", "ros", "draw", str(theirs), "--no-wake")
    assert proc.returncode == 0 and "client land" in proc.stdout
    proc = tatbot("--dry-run", "ros", "draw", str(others), "--no-wake")
    assert proc.returncode == 2 or "dry run exits 2" in proc.stdout
    status = tatbot("--dry-run", "ros", "status").stdout
    assert "page_watch --seconds 2" in status


@needs_fleet
def test_down_and_up_land_first_unless_hold():
    lane = {"TATBOT_ROS_ROOT": "~/tatbot-ros-lanes/test"}
    out = tatbot("--dry-run", "ros", "down", env=lane).stdout
    assert out.index("[arms]") < out.index("[stop]") and "client land" in out
    out = tatbot("--dry-run", "ros", "down", "--hold", env=lane).stdout
    assert "[arms]" not in out and "--hold: stopping without landing" in out
    out = tatbot("--dry-run", "ros", "up", "--hardware", "real", "--estop", "none", "--page", "fixed", env=lane).stdout
    assert "[arms]" in out and "rocker switch is the only stop" in out
    out = tatbot("--dry-run", "ros", "up", "--hardware", "real", "--estop", "serial", env=lane).stdout
    assert "rocker switch" not in out


def test_native_build_check_rejects_a_shadowing_overlay_and_stale_binding(monkeypatch, tmp_path):
    probe = _native_probe()
    module = SimpleNamespace(__file__=str(tmp_path / "old/_native.so"))
    monkeypatch.setattr(probe, "import_module", lambda name: module)
    with pytest.raises(ImportError, match="must load"):
        probe.check(tmp_path / "install")
    module.__file__ = str(tmp_path / "install/_native.so")
    with pytest.raises(ImportError, match="lacks .*, rebuild tatbot_motion"):
        probe.check(tmp_path / "install")
