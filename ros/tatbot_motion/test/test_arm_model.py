"""Compare the installed controller snapshot to the source model and rendered robot."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from tatbot_description import arm_model, repo_root, robot_description, tool_spec
from tatbot_motion import Kinematics
from tatbot_motion.collision import Scene


def document():
    path = repo_root() / "config/arm-models" / f"{arm_model.for_arm('xarm').id}.yaml"
    return tool_spec.parse_simple_yaml(path.read_text())


def write_model(repo: Path, data, arm="xarm"):
    config = repo / "config"
    models = config / "arm-models"
    models.mkdir(parents=True, exist_ok=True)
    inventory = {"schema": "tatbot.arms/2", "arms": {arm: {"model": "fixture"}}}
    (config / "arms.json").write_text(json.dumps(inventory))
    path = models / "fixture.yaml"
    path.write_text("\n".join(f"{k}: {json.dumps(v)}" for k, v in {"id": "fixture", **data}.items()))
    return path


def test_controller_permutation_and_changed_rendered_limit_follow_names(tmp_path):
    data = document()
    order = np.arange(len(data["joints"]))[::-1]
    for key in ("joints", "rest", "view_weights", "wrist_range_rad"):
        data[key].reverse()
    data["posture"].pop("target")
    data["posture"]["weights"].reverse()
    data["calibrated_offsets"] = [1]
    data["id"] = "fixture"
    write_model(tmp_path, data)
    expected = arm_model.for_arm("xarm", tmp_path)
    tree = ET.fromstring(robot_description(arms=("xarm",)))
    joint = expected.joint_names("xarm")[0]
    tree.find(f"joint[@name='{joint}']/limit").set("upper", "1.625")
    xml = ET.tostring(tree, encoding="unicode")
    original = Kinematics(xml)
    kin = Kinematics(xml, repo=tmp_path)
    scene = Scene(xml, repo=tmp_path)
    assert kin.arm_model == expected
    assert kin.arm_model.posture.target == expected.rest
    assert kin.joint_names == original.joint_names[::-1]
    assert kin.upper[0] == 1.625
    np.testing.assert_array_equal(kin.lower, original.lower[order])
    np.testing.assert_array_equal(kin.upper, original.upper[order])
    np.testing.assert_array_equal(kin.fk(expected.rest), original.fk(expected.rest[::-1]))
    np.testing.assert_array_equal(scene._rest["xarm"], expected.rest)
    np.testing.assert_array_equal(scene.self_gaps("xarm", expected.rest), Scene(xml).self_gaps("xarm", expected.rest[::-1]))
