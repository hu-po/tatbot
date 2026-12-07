"""stack.yaml carries its one format/version pair; controllers.yaml renders under the names module's names."""
import json
from pathlib import Path

import yaml
from tatbot_description import controllers, names, repo_root

CONFIG = Path(__file__).resolve().parents[1] / "config"


def _rendered(arms=names.ARMS) -> dict:
    return yaml.safe_load(controllers.render_text(CONFIG / "controllers.yaml", arms))


def test_stack_yaml_format():
    stack = yaml.safe_load((CONFIG / "stack.yaml").read_text())
    assert (stack["format"], stack["version"]) == ("tatbot-ros-stack", 1)
    assert stack["estop"]["source"] in names.ESTOP_SOURCE
    assert tuple(stack["arms"]) == names.ARMS == ("xarm",)


def test_the_stacks_arms_are_physical_arms_of_the_control_role_and_the_programs():
    from tatbot_contracts import ros_program

    arms = json.loads((repo_root() / "config" / "arms.json").read_text())["arms"]
    assert all(arms[arm]["control_role"] == "arm" for arm in names.ARMS)
    assert ros_program.ARMS == names.ARMS


def test_controllers_match_names():
    config = _rendered()
    assert config["controller_manager"]["ros__parameters"]["update_rate"] == names.CONTROL_RATE_HZ
    assert "per_arm" not in config
    for arm in names.ARMS:
        jtc = config[names.arm_controller(arm)]["ros__parameters"]
        assert tuple(jtc["joints"]) == names.joint_names(arm)
        assert tuple(jtc["command_interfaces"]) == names.JOINT_COMMAND_INTERFACES
        gpio = config[names.safety_controller(arm)]["ros__parameters"]
        assert gpio["gpios"] == [names.safety_gpio(arm)]
        assert tuple(gpio["command_interfaces"][names.safety_gpio(arm)]["interfaces"]) == names.SAFETY_COMMAND_INTERFACES
        assert tuple(gpio["state_interfaces"][names.safety_gpio(arm)]["interfaces"]) == names.SAFETY_STATE_INTERFACES


def test_only_the_driven_arms_get_controllers():
    manager = _rendered(("xarm",))["controller_manager"]["ros__parameters"]
    assert set(manager) == {"update_rate", names.JOINT_STATE_BROADCASTER, names.arm_controller("xarm"),
                            names.safety_controller("xarm")}


