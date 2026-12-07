"""The arm model as data: scripts/lib/arm_model.py and config/arm-models/."""
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import arm_model
import kinematic_calibration
import pytest
from tool_spec import _rpy_matrix, parse_simple_yaml

REPO = Path(__file__).resolve().parents[2]


def _xarm() -> dict:
    return parse_simple_yaml((REPO / "config" / "arm-models" / "ufactory-xarm7.yaml").read_text())


def test_every_physical_arm_names_a_model_that_loads():
    arms = json.loads((REPO / "config" / "arms.json").read_text())
    assert arms["schema"] == "tatbot.arms/2"
    for arm, entry in arms["arms"].items():
        model = arm_model.for_arm(arm, REPO)
        assert model.id == entry["model"] and (REPO / model.urdf).is_file()


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(version=2), "not tatbot.arm-model/1"),
    (lambda d: d["joints"].append(dict(d["joints"][0])), "repeat"),
    (lambda d: d["joints"][0].update(kind="spherical"), "unknown"),
    (lambda d: d["joints"][0].update(kind="prismatic"), "unknown"),
    (lambda d: d["rest"].pop(), "one value per joint"),
    (lambda d: d["wrist_range_rad"].pop(), "one range per wrist joint"),
    (lambda d: d["wrist_range_rad"].__setitem__(0, [0.3, -0.3]), "empty"),
    (lambda d: d.update(calibrated_offsets=[7]), "revolute joints"),
    (lambda d: d.update(command_delay_s=-0.01), "a delay"),
    (lambda d: d.update(controller="kuka"), "controller 'kuka' is none of xarm"),
    (lambda d: d.update(collision_sensitivity=6), "0 \\(off\\) to 5"),
])
def test_a_malformed_model_says_what_is_wrong(change, message):
    document = _xarm()
    change(document)
    with pytest.raises(ValueError, match=message):
        arm_model.parse(document)


def test_a_chain_longer_than_the_task_needs_a_posture_for_its_self_motion():
    document = _xarm()
    document.pop("posture")
    with pytest.raises(ValueError, match="needs a posture"):
        arm_model.parse(document)
    document["posture"] = {"gain_s": 1.0, "target": [0.0] * 6, "weights": [1.0] * 7, "max_rad_s": 0.25}
    with pytest.raises(ValueError, match="a target and non-negative weights per joint"):
        arm_model.parse(document)


def test_offsets_are_one_per_joint_and_nonzero_only_where_the_model_calibrates():
    model = replace(arm_model.for_arm("xarm", REPO), calibrated_offsets=(1, 2, 3, 4))
    assert kinematic_calibration.validate_offsets(None, model) == [0.0] * 7
    assert kinematic_calibration.validate_offsets([0, 0.1, -0.2, 0, 0.3, 0, 0], model)[4] == 0.3
    with pytest.raises(ValueError, match="nonzero only on joints 1, 2, 3, 4"):
        kinematic_calibration.validate_offsets([0, 0, 0, 0, 0, 0.1, 0], model)
    with pytest.raises(ValueError, match="7 finite values"):
        kinematic_calibration.validate_offsets([0.0] * 6, model)
    # joint 6 is revolute here: its offset is the model's to allow
    calibrates_last = replace(arm_model.for_arm("xarm", REPO), calibrated_offsets=(6,))
    assert kinematic_calibration.validate_offsets([0, 0, 0, 0, 0, 0, 0.1], calibrates_last)[6] == 0.1


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("distance_from_lock", [0.0, 7e-9])
def test_joint_offset_preserves_orientation_at_and_near_vertical_pitch(sign, distance_from_lock):
    model = replace(arm_model.for_arm("xarm", REPO), calibrated_offsets=(0,))
    pitch = sign * (math.pi / 2 - distance_from_lock)
    offset = sign * 0.15
    yaw = 0.7
    joint = ET.Element("joint", name=model.joint_names(None)[0], type="revolute")
    origin = ET.SubElement(joint, "origin", rpy=f"0 {pitch - offset} {yaw}")
    ET.SubElement(joint, "axis", xyz="0 1 0")

    kinematic_calibration.apply_origins([joint], None, [offset] + [0.] * (model.n - 1), model)

    actual = _rpy_matrix(tuple(map(float, origin.attrib["rpy"].split())))
    for row, expected in zip(actual, _rpy_matrix((0., pitch, yaw)), strict=True):
        assert row == pytest.approx(expected, rel=0, abs=1e-12)


def test_the_xarm_is_seven_revolute_joints_with_its_wrist_last():
    model = arm_model.load("ufactory-xarm7", REPO)
    assert model.joint_names("xarm") == tuple(f"xarm/joint{i}" for i in range(1, 8))
    assert model.arm_index == slice(0, 7) and model.wrist == (4, 5, 6)
    assert model.calibrated_offsets == () and model.command_delay_s == pytest.approx(0.095)
    assert len(model.posture.target) == 7 and model.posture.gain_s > 0
    assert model.posture.target != model.rest
    assert kinematic_calibration.validate_offsets(None, model) == [0.0] * 7
    with pytest.raises(ValueError, match="nonzero only on joints"):
        kinematic_calibration.validate_offsets([0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0], model)


def test_the_posture_target_defaults_to_rest_and_honors_an_explicit_target():
    """Without `posture.target` the self-motion pulls toward `rest` (so a rest move updates it automatically);
    when a model states an explicit `posture.target` (as xArm does for its upright posture decoupled from
    side-tucked `rest`), the parser preserves it."""
    import yaml

    document = yaml.safe_load((REPO / "config/arm-models/ufactory-xarm7.yaml").read_text())
    assert "target" in document["posture"]
    assert arm_model.parse(document).posture.target == tuple(document["posture"]["target"])
    no_target = {**document, "posture": {k: v for k, v in document["posture"].items() if k != "target"}}
    assert arm_model.parse(no_target).posture.target == tuple(no_target["rest"])
    moved = {**no_target, "rest": [0.1, -0.2, 0.0, 0.9, 0.0, 1.1, 0.0]}
    assert arm_model.parse(moved).posture.target == tuple(moved["rest"])
    own = {**no_target, "posture": {**no_target["posture"], "target": [0.0] * 7}}
    assert arm_model.parse(own).posture.target == (0.0,) * 7
