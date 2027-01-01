"""The xArm collision scene and its clearance checks."""
from __future__ import annotations

import json

import numpy as np
import pytest
from tatbot_description import arm_model, robot_description, tool_spec
from tatbot_motion import _kernels, load_motion
from tatbot_motion.collision import Guard, Scene

# world <- base (the D555's colour optical frame is the world), from its registration that evening
REGISTRATION = [[-0.879673, -0.475165, -0.019833, 0.310598], [-0.408991, 0.777131, -0.478325, -0.043666],
                [0.242696, -0.412658, -0.877959, 0.847485], [0.0, 0.0, 0.0, 1.0]]


def test_a_build_without_the_arm_library_cannot_plan_or_check_a_path(monkeypatch):
    monkeypatch.setattr(_kernels, "native", object())
    with pytest.raises(ImportError, match="TATBOT_WITH_PINOCCHIO"):
        Scene("<robot/>")


def _bodies(scene, arm="xarm"):
    """The names of the bodies the scene pairs on the arm, by index."""
    return {k: scene._native.body_name(k).split("/")[1] for pair in scene.self_pairs[arm] for k in pair}


def _way(a, b, n=200):
    return np.linspace(a, b, n)


@pytest.mark.parametrize("relative", [False, True], ids=["absolute", "beside-stack"])
def test_the_registered_arm_its_tool_and_both_wrist_cameras_are_in_the_scene(tmp_path, relative):
    path = tmp_path / "xarm.json"
    path.write_text(json.dumps({"world_from_arm_base": REGISTRATION}))
    stack = {"arms": ["xarm"], "config_path": str(tmp_path / "stack.yaml"),
             "registration": {"xarm": path.name if relative else str(path)}}
    guard, text = Guard.from_stack(None, stack, load_motion())
    assert guard.scene.arms == ["xarm"] and "kept off itself" in text
    assert {"tool_0", "realsense1_link_0", "realsense2_link_0", "end_effector_0"} <= set(_bodies(guard.scene).values())


def test_the_xarms_wrist_cameras_their_cables_and_the_hubs_parts_are_kept_off_the_arm_below_the_wrist():
    """urdf/xarm7.urdf gives the hub and each part on its ports, each camera's case and body and its cable a collision
    (scripts/gen_arm_urdf.py): they ride link 7, so the guard pairs them with the base and links 1 to 4, not the wrist
    they turn about. A pose that swings D405-1's case into the base, the core 74 mm clear of everything, is found and a
    way to it refused."""
    scene = Scene(robot_description(arms=("xarm",)), {"xarm": tool_spec.load_tool("lutin-3rl-bugpin").profile})
    names = _bodies(scene)
    carried = {f"realsense{n}_{part}" for n in (1, 2) for part in ("mount_d405_0", "link_0", "link_1")}
    carried |= {f"end_effector_{k}" for k in range(6)}   # the hub, both camera modules, the light module, its lamp and face
    assert carried <= set(names.values())
    pairs = {tuple(sorted(names[k] for k in pair)) for pair in scene.self_pairs["xarm"]}
    assert all(tuple(sorted((lower, body))) in pairs for body in carried for lower in ("base_link_0", "link4_0"))
    assert not any(tuple(sorted((wrist, body))) in pairs for body in carried
                   for wrist in ("link5_0", "link6_0", "link7_0"))
    rest = np.array(arm_model.for_arm("xarm").rest)
    assert scene.self_clearance("xarm", rest).distance_m > 0.1
    swung = np.array([-3.09, -0.42, -2.68, 0.31, 0.62, 1.35, -0.07])
    gap = scene.self_clearance("xarm", swung)
    assert gap.distance_m < -0.02 and gap.body_a == "xarm/base_link_0" and gap.body_b.startswith("xarm/realsense1_")
    core = [k for k, (i, j) in enumerate(scene.self_pairs["xarm"]) if not {names[i], names[j]} & carried]
    assert scene.self_gaps("xarm", swung)[core].min() > 0.05
    why = Guard(scene, {"xarm": rest}).refusal("xarm", _way(rest, swung))
    assert why is not None and "realsense1_" in why and "base_link" in why, why
