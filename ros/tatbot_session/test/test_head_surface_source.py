"""Tests for HeadDomeSurfaceSource (`ports.SurfaceSource` backed by live head pose + DomePrior)."""
from __future__ import annotations

import numpy as np
import pytest
from tatbot_description import arm_model, repo_root
from tatbot_motion import collision, dome
from tatbot_session import head_surface

REPO = repo_root()


def test_head_dome_surface_source_freezes_continuations_and_updates_guard():
    model = arm_model.for_arm("xarm", REPO)
    rest = np.asarray(model.rest, float)
    scene = collision.Scene.from_repo(REPO, arms=("xarm",), registrations={"xarm": np.eye(4)})
    guard = collision.Guard(scene, {"xarm": rest}, obstacle_margin_m=0.010)

    pose = np.eye(4, dtype=float)
    pose[:3, 3] = [0.39, -0.014, -0.030]
    current = [pose.copy()]

    src = head_surface.HeadDomeSurfaceSource(lambda: current[0], prior=dome.DomePrior(), guard=guard)
    s1 = src.snapshot({"id": "s1", "kind": "stroke"})
    assert not s1.flat
    assert len(guard._obstacles) == 2

    # Move head by 10 mm: continuation op must keep the frozen surface s1
    moved = pose.copy()
    moved[:3, 3] += [0.010, 0.0, 0.0]
    current[0] = moved
    s_cont = src.snapshot({"id": "s2", "kind": "stroke", "continues": True})
    assert s_cont is s1

    # Fresh op picks up the moved head pose
    s_fresh = src.snapshot({"id": "s3", "kind": "stroke"})
    assert not np.allclose(s_fresh.base[:3, 3], s1.base[:3, 3])

    # Missing head pose raises RuntimeError
    current[0] = None
    with pytest.raises(RuntimeError, match="head pose unavailable"):
        src.snapshot({"id": "s4", "kind": "stroke"})
