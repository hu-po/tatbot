"""The generated description: one root, the TCP from workspace.yaml, and the
<ros2_control> systems for mock, fake and real hardware."""
import shutil
import xml.etree.ElementTree as ET

import pytest
from tatbot_description import hardware_params, load_stack, names, repo_root, robot_description

# `real` needs the private arm addresses (config/profiles/<profile>.json); a public clone has none.
HAS_PROFILE = (repo_root() / "config" / "profiles" / f"{load_stack()['profile']}.json").is_file()
VARIANTS = [pytest.param(hw, ("xarm",), id=f"{hw}-xarm",
                         marks=pytest.mark.skipif(hw == "real" and not HAS_PROFILE, reason="no profile"))
            for hw in (None, "mock", "fake", "real")]


def _joints(robot):
    return {joint.attrib["name"]: joint for joint in robot.findall("joint") if "name" in joint.attrib}


def test_registration_places_the_base(tmp_path):
    matrix = [[0.0, -1.0, 0.0, 0.1], [1.0, 0.0, 0.0, -0.2], [0.0, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 1.0]]
    path = tmp_path / "arm-registration-xarm-current.json"
    path.write_text('{"world_from_arm_base": %s}' % matrix)
    joint = _joints(ET.fromstring(robot_description(arms=("xarm",), registrations={"xarm": path})))["xarm/world_joint"]
    origin = joint.find("origin")
    assert origin is not None
    xyz_str, rpy_str = origin.attrib.get("xyz"), origin.attrib.get("rpy")
    assert xyz_str is not None and rpy_str is not None
    assert [float(v) for v in xyz_str.split()] == [0.1, -0.2, 0.3]
    assert [float(v) for v in rpy_str.split()] == pytest.approx([0.0, 0.0, 1.5707963])


@pytest.mark.parametrize("hardware,arms", [v for v in VARIANTS if v.values[0]])
def test_ros2_control_systems(hardware, arms):
    robot = ET.fromstring(robot_description(arms=arms, hardware=hardware))
    systems = robot.findall("ros2_control")
    assert [s.get("name") for s in systems] == [names.hardware_name(arm) for arm in arms]
    for arm, system in zip(arms, systems, strict=True):
        plugin_elem = system.find("hardware/plugin")
        assert plugin_elem is not None
        plugin = plugin_elem.text
        params = {p.get("name"): p.text or "" for p in system.findall("hardware/param")}
        if hardware == "mock":
            assert plugin == "mock_components/GenericSystem" and params == {}
        else:
            assert plugin == "tatbot_hardware/TatbotArm"
            extra = ("fake_delay_s", "fake_lag_s", "fake_page_z", "fake_page_stiffness_n_m") if hardware == "fake" else ()
            assert set(params) == set(names.HARDWARE_PARAMETERS + extra)
            assert (params["arm"], params["sdk"]) == (arm, hardware)
            assert (params["base_frame"], params["tcp_frame"]) == (names.base_frame(arm), names.tcp_frame(arm))
            assert params["collision_sensitivity"] in tuple("12345")    # empty leaves the controller's own trip setting
        joints = system.findall("joint")
        assert tuple(j.get("name") for j in joints) == names.joint_names(arm)
        for joint in joints:
            assert tuple(i.get("name") for i in joint.findall("command_interface")) == names.JOINT_COMMAND_INTERFACES
            assert tuple(i.get("name") for i in joint.findall("state_interface")) == names.JOINT_STATE_INTERFACES
        (gpio,) = system.findall("gpio")
        assert gpio.get("name") == names.safety_gpio(arm)
        states = gpio.findall("state_interface")
        assert tuple(i.get("name") for i in gpio.findall("command_interface")) == names.SAFETY_COMMAND_INTERFACES
        assert tuple(i.get("name") for i in states) == names.SAFETY_STATE_INTERFACES
        initial = {i.get("name"): i.find("param") for i in states}
        if hardware == "mock":
            assert {k: float(v.text) for k, v in initial.items() if v is not None and v.text is not None} == {
                k: (1.0 if k == "estop_ok" else 0.0) for k in names.SAFETY_STATE_INTERFACES}
            from tatbot_description import rest_positions

            positions = []
            for j in joints:
                p_elem = j.find("state_interface/param")
                assert p_elem is not None and p_elem.text is not None
                positions.append(float(p_elem.text))
            assert positions == rest_positions(None, arm)
        else:
            assert all(v is None for v in initial.values())


def test_hardware_params_follow_the_stack():
    stack = load_stack()
    stack["estop"].update(source="udp", relay_addr="192.0.2.7")
    stack["rt"]["cpus"] = [4, 5]
    stack["flight_path"] = "/tmp/run"
    params = hardware_params(None, "xarm", stack, "fake")
    assert params["estop_timeout_s"] == repr(stack["estop"]["udp_timeout_s"])
    assert params["estop_relay_addr"] == "192.0.2.7"
    assert params["rt_cpus"] == "4,5"
    assert params["tip_lag_trip_m"] == repr(stack["safety"]["tip_lag"]["trip_m"])
    assert params["snag_off_m"] == repr(stack["safety"]["snag"]["off_m"])
    assert params["landing_budget_s"] == repr(stack["safety"]["landing"]["budget_s"])
    assert params["flight_path"] == "/tmp/run"
    assert len(params["staged_positions"].split(",")) == 7
    stack["estop"]["source"] = "serial"
    assert hardware_params(None, "xarm", stack, "fake")["estop_timeout_s"] == repr(stack["estop"]["serial_timeout_s"])


def test_real_needs_an_arm_address():
    stack = load_stack()
    stack["profile"] = "no-such-profile"
    assert hardware_params(None, "xarm", stack, "fake")["ip"] == ""
    with pytest.raises(ValueError, match="no address"):
        hardware_params(None, "xarm", stack, "real")
    with pytest.raises(ValueError):
        hardware_params(None, "xarm", stack, "sim")


def test_a_tool_in_its_own_mount_carries_its_own_payload_and_a_cartridge_the_arms():
    """The removal wand rides a clamshell in place of the Lutin's cradle: another mass and centre on the flange."""
    from tatbot_description import tool_payload

    wand = tool_payload(repo_root(), "picosecond-laser-pen")
    assert 0.9 < wand["mass_kg"] < 1.3 and len(wand["com_m"]) == 3
    assert tool_payload(repo_root(), "lutin-7rl") == {} and tool_payload(repo_root(), None) == {}


def test_collision_sensitivity_scales_by_tool_kind_and_rejects_disabled(tmp_path):
    """Tattooing keeps default 3, markers use 2, ultrasound uses 1, and 0 (off) is refused."""
    from tatbot_description import tool_collision_sensitivity

    root = repo_root()
    assert tool_collision_sensitivity(root, "lutin-7rl", 3) == 3
    assert tool_collision_sensitivity(root, "kasimir-felt-marker", 3) == 2
    assert tool_collision_sensitivity(root, "eagleview-dual-convex", 3) == 1
    assert tool_collision_sensitivity(root, "eagleview-dual-linear", 3) == 1
    assert tool_collision_sensitivity(root, None, 3) == 3

    (tmp_path / "config" / "tools").mkdir(parents=True)
    raw = (root / "config" / "tools" / "eagleview-dual-convex.yaml").read_text()
    (tmp_path / "config" / "tools" / "eagleview-dual-convex.yaml").write_text(
        raw.replace("collision_sensitivity: 1", "collision_sensitivity: 0")
    )
    with pytest.raises(ValueError, match="collision_sensitivity"):
        tool_collision_sensitivity(tmp_path, "eagleview-dual-convex", 3)


def test_a_ros_owners_fitted_cartridge_is_the_tcp_and_the_tool_it_models(tmp_path):
    """On a ROS owner (calib/ beside its deployed repo/) the cartridge fitted there, not git's tool, hangs off the mount:
    its tip is <arm>/tcp and the tool block is its datasheet's, re-rendered at every start; no record, git's as is."""
    import cartridge_fit
    import tool_spec

    repo, source = tmp_path / "repo", repo_root()
    (repo / "config").mkdir(parents=True)
    (repo / "urdf").symlink_to(source / "urdf", target_is_directory=True)
    for name in ("arms.json", "arm-models", "tools"):
        (repo / "config" / name).symlink_to(source / "config" / name)
    shutil.copy(source / "config" / "workspace.yaml", repo / "config" / "workspace.yaml")
    committed = robot_description(repo, arms=("xarm",))
    assert committed == robot_description(arms=("xarm",)).replace(str(source), str(repo))

    other = "lutin-5rl-mast"
    seed = cartridge_fit.seeded(tool_spec.read_workspace(repo)["xarm"], "xarm")
    cartridge_fit.write(repo, cartridge_fit.fit(seed, other, tool_spec.load_tool(other, repo).touchoff_nominal_m,
                                                instance=None, utc="2026-11-10T18:00:00Z"))
    fitted = ET.fromstring(robot_description(repo, arms=("xarm",)))
    tcp = _joints(fitted)["xarm/tcp_joint"].find("origin")
    assert tcp is not None
    assert [float(v) for v in tcp.attrib["xyz"].split()] == list(tool_spec.load_tool(other, repo).touchoff_nominal_m)
    import tool_urdf

    model = ET.fromstring(tool_urdf.build(repo, repo / "urdf" / "xarm7.urdf", ["xarm"], tool_spec.read_workspace(repo)))
    pen, before, its = (_joints(robot)["xarm/tattoo_pen_joint"].find("origin")
                        for robot in (fitted, ET.fromstring(committed), model))
    assert pen is not None and before is not None and its is not None
    assert pen.attrib == its.attrib != before.attrib
