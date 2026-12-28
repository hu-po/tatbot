"""stack.launch.py: its arguments are the contract's, and empty ones fall back to stack.yaml."""
import importlib.util
from pathlib import Path

import pytest
import yaml

pytest.importorskip("launch_ros")
LAUNCH = Path(__file__).resolve().parents[1] / "launch" / "stack.launch.py"
spec = importlib.util.spec_from_file_location("stack_launch", LAUNCH)
stack_launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stack_launch)


def test_empty_arguments_keep_stack_yaml():
    stack = stack_launch.effective_stack(dict.fromkeys(stack_launch.ARGUMENTS, ""))
    expected = yaml.safe_load((LAUNCH.parents[1] / "config" / "stack.yaml").read_text())
    assert {key: value for key, value in stack.items() if key not in ("config_path", "runtime_record")} == expected


def test_overrides():
    stack = stack_launch.effective_stack({
        "hardware": "fake", "estop_source": "udp", "estop_udp_port": "7641",
        "estop_relay_addr": "192.0.2.9", "estop_device": "/dev/ttyACM3", "page_source": "fixed",
        "touch": "false", "rerun": "true", "record": "true", "profile": "bench",
        "keypad_from": "192.0.2.4"})
    assert stack["keypad"] == {**stack["keypad"], "from_addr": "192.0.2.4"}
    assert stack["arms"] == ["xarm"]
    assert stack["estop"] == {**stack["estop"], "source": "udp", "udp_port": 7641, "relay_addr": "192.0.2.9",
                              "serial_device": "/dev/ttyACM3"}
    assert (stack["hardware"], stack["profile"], stack["page"]["source"]) == ("fake", "bench", "fixed")
    assert stack["page"]["surface"]["mode"] == "fitted"
    assert (stack["touch"]["enabled"], stack["rerun"]["enabled"], stack["record"]) == (False, True, True)
    with pytest.raises(ValueError):
        stack_launch.effective_stack({"touch": "maybe"})


def test_registrations_only_existing(tmp_path):
    path = tmp_path / "reg.json"
    path.write_text("{}")
    stack = {"arms": ["xarm"], "registration": {"xarm": str(path), "left": str(tmp_path / "missing.json")}}
    assert stack_launch.registrations(stack) == {"xarm": str(path)}


def test_config_argument_and_checkout_default(tmp_path):
    path = tmp_path / "stack.yaml"
    path.write_text("arms: [xarm]\nhardware: fake\n")
    record = str(tmp_path / "runtime.json")
    assert stack_launch.effective_stack({"config": str(path), "runtime_record": record}) == {
        "arms": ["xarm"], "hardware": "fake", "config_path": str(path), "runtime_record": record}
    default = stack_launch.effective_stack({})
    assert default["format"] == "tatbot-ros-stack"
    assert default["config_path"].endswith("ros/tatbot_bringup/config/stack.yaml")


def test_runtime_record_defaults_to_the_workspace_root(tmp_path):
    """A deployed repo is <root>/repo, so its stack's record is <root>/runtime.json (~/tatbot-ros/runtime.json)."""
    stack = stack_launch.effective_stack({"repo": str(tmp_path / "tatbot-ros" / "repo"),
                                          "config": str(LAUNCH.parents[1] / "config" / "stack.yaml")})
    assert stack["runtime_record"] == str(tmp_path / "tatbot-ros" / "runtime.json")


@pytest.mark.parametrize("hardware,source,raises", [
    ("real", "constellation", True), ("real", "fixed", False),
    ("mock", "constellation", False), ("fake", "constellation", False)])
def test_real_constellation_needs_a_registration(hardware, source, raises):
    stack = {"arms": ["xarm"], "hardware": hardware, "page": {"source": source},
             "registration": {"xarm": "/nonexistent/arm-registration-xarm-current.json"}}
    placed = stack_launch.registrations(stack)
    if raises:
        with pytest.raises(RuntimeError, match="xarm"):
            stack_launch.check_placement(stack, placed)
    else:
        stack_launch.check_placement(stack, placed)
    stack_launch.check_placement(stack, {"xarm": "/some/file.json"})


def test_the_bridge_gets_its_isolated_sdk_and_never_the_helper_that_shadows_it(tmp_path, monkeypatch):
    """rerun-sdk from <stack root>/rerun-sdk (`tatbot ros deploy`) on the bridge's PYTHONPATH alone, and scripts/lib
    off it: its tatbot_rerun.py would shadow the bridge's own package."""
    repo, sdk = tmp_path / "repo", tmp_path / "rerun-sdk"
    (repo / "scripts" / "lib").mkdir(parents=True)
    (repo / "scripts" / "lib" / "tatbot_rerun.py").write_text("")
    (sdk / "rerun_sdk" / "rerun").mkdir(parents=True)
    (sdk / "rerun_sdk" / "rerun" / "__init__.py").write_text("")
    monkeypatch.setenv("PYTHONPATH", f"{repo / 'scripts' / 'lib'}:{tmp_path / 'contracts'}")
    env = stack_launch._rerun({"rerun": {"enabled": True}}, repo)
    assert env["PYTHONPATH"].split(":") == [str(sdk), str(sdk / "rerun_sdk"), str(tmp_path / "contracts")]
    assert stack_launch._rerun({"rerun": {"enabled": False}}, repo) is None


def test_default_page_source_is_constellation():
    stack = stack_launch.effective_stack(dict.fromkeys(stack_launch.ARGUMENTS, ""))
    assert stack["page"]["source"] == "constellation"
    assert "pattern_id" not in stack["page"]


def test_actions_builds_from_effective_stack_without_geometry_key(tmp_path):
    from types import SimpleNamespace

    stack = stack_launch.effective_stack(dict.fromkeys(stack_launch.ARGUMENTS, ""))
    stack["hardware"] = "mock"
    run = SimpleNamespace(dir=tmp_path, run_id="test-run", event=lambda *a, **kw: None, finalize=lambda rc: None)
    actions = stack_launch._actions(run, stack_launch.repo_root(None), stack, ("xarm",), {})
    assert actions and (tmp_path / "stack.yaml").is_file()


def test_the_ultrasound_node_starts_while_the_probe_is_the_fitted_tool(monkeypatch, tmp_path):
    fitted = pytest.importorskip("tatbot_ultrasound_node.fitted")
    monkeypatch.setattr(stack_launch, "get_package_share_directory", lambda name: str(tmp_path))
    params, stack = [{"config": "stack.yaml"}], {"ultrasound": {"enabled": "fitted", "arm": "xarm"}}
    monkeypatch.setattr(fitted, "fitted_ultrasound", lambda repo, arm: None)                  # a machine fitted
    assert stack_launch._ultrasound(stack, params, tmp_path) == []
    probe = {"tool_id": "eagleview-dual-linear", "head": "linear", "mark_side": None, "model": "SX-8CT"}
    monkeypatch.setattr(fitted, "fitted_ultrasound", lambda repo, arm: probe)
    assert len(stack_launch._ultrasound(stack, params, tmp_path)) == 1
    assert len(stack_launch._ultrasound({"ultrasound": {"enabled": True}}, params, tmp_path)) == 1
    assert stack_launch._ultrasound({"ultrasound": {"enabled": False}}, params, tmp_path) == []
    assert stack_launch._ultrasound({}, params, tmp_path) == []
    with pytest.raises(ValueError, match="fitted"):
        stack_launch._ultrasound({"ultrasound": {"enabled": "yes"}}, params, tmp_path)

    def unreadable(repo, arm):
        raise ValueError("no record")

    monkeypatch.setattr(fitted, "fitted_ultrasound", unreadable)                     # never stops the stack
    assert stack_launch._ultrasound(stack, params, tmp_path) == []

    def not_installed(name):
        raise LookupError(name)

    monkeypatch.setattr(stack_launch, "get_package_share_directory", not_installed)  # a public install
    assert stack_launch._ultrasound(stack, params, tmp_path) == []


@pytest.mark.parametrize("tool_id", ["kasimir-felt-marker", "eagleview-dual-convex"])
def test_capless_launch_keeps_probe_and_estop_without_a_machine(monkeypatch, tool_id):
    import palette_fit
    import tool_spec

    monkeypatch.setattr(palette_fit, "load", lambda repo: None)
    monkeypatch.setattr(tool_spec, "load_active_tool", lambda repo: tool_spec.load_tool(tool_id, repo))
    stack = stack_launch.effective_stack({"hardware": "real", "probe": "true", "estop_source": "udp",
                                          "estop_relay_addr": "192.0.2.4", "probe_relay_addr": "192.0.2.4"})
    assert stack["machine"]["switch"] == "none"
    assert stack["probe"]["enabled"] and stack["probe"]["relay_addr"] == "192.0.2.4"
    assert stack["estop"]["source"] == "udp" and stack["estop"]["relay_addr"] == "192.0.2.4"


def test_machine_relay_cannot_silently_disappear(monkeypatch):
    from types import SimpleNamespace

    import palette_fit
    import tool_spec

    monkeypatch.setattr(tool_spec, "load_active_tool",
                        lambda repo: SimpleNamespace(kind="rotary_pen", tool_id="pen", stroke_m=0.004))
    monkeypatch.setattr(palette_fit, "load", lambda repo: None)
    with pytest.raises(ValueError, match="needs machine.addr"):
        stack_launch.effective_stack({"hardware": "real"})
    args = {"hardware": "real", "machine_addr": "192.0.2.98"}
    assert stack_launch.effective_stack(args)["machine"]["switch"] == "pi"
    monkeypatch.setattr(palette_fit, "load", lambda repo: {"revision": palette_fit.serving(repo, "marker")})
    with pytest.raises(ValueError, match="no machine switch"):
        stack_launch.effective_stack({"hardware": "real"})
