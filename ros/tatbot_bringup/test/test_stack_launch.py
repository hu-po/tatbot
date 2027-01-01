"""stack.launch.py on real hardware: the rig's overlay, the registration it needs, and its e-stop, probe and machine
sources."""
import importlib.util
from pathlib import Path

import pytest
import yaml

pytest.importorskip("launch_ros")
LAUNCH = Path(__file__).resolve().parents[1] / "launch" / "stack.launch.py"
spec = importlib.util.spec_from_file_location("stack_launch", LAUNCH)
stack_launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stack_launch)


def test_on_rig_lies_over_the_stack_only_on_real_hardware(tmp_path):
    plain = yaml.safe_load((LAUNCH.parents[3] / "ros/tatbot_bringup/config/stack.yaml").read_text())
    rig = plain["on_rig"]
    for hardware in ("mock", "fake", "sim"):
        stack = stack_launch.effective_stack({"hardware": hardware})
        assert "keepouts" not in stack and stack["safety"] == plain["safety"] and stack["page"] == plain["page"]
    real = stack_launch.effective_stack({"hardware": "real", "machine_addr": "127.0.0.1", "page_source": "fixed"})
    assert real["keepouts"] == rig["keepouts"] and (LAUNCH.parents[3] / rig["keepouts"]).is_file()
    assert real["safety"]["contact"] == {**plain["safety"]["contact"], **rig["safety"]["contact"]}
    assert real["page"]["clear_m"] == rig["page"]["clear_m"] and real["page"]["size_m"] == plain["page"]["size_m"]
    assert real["page"]["source"] == "fixed"   # what the operator names on the command line comes last
    path = tmp_path / "stack.yaml"
    path.write_text(yaml.safe_dump({**plain, "on_rig": {"safety": {"contact": {"force": 2.0}}}}))
    with pytest.raises(ValueError, match=r"on_rig.safety.contact.force replaces nothing"):
        stack_launch.effective_stack({"config": str(path), "hardware": "real"})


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


@pytest.mark.parametrize("then,replaced", [
    ("exec sleep 30", 1),
    ("for i in 1 2 3 4 5; do sleep .3; echo \"Waiting for data on 'robot_description' topic\"; done; "
     "echo 'Received robot description from topic.'; exec sleep 30", 0)], ids=["silent", "waits_then_takes_it"])
def test_only_a_silent_manager_is_stuck(monkeypatch, then, replaced):
    from launch import LaunchDescription, LaunchService
    from launch.actions import ExecuteProcess, Shutdown, TimerAction

    monkeypatch.setattr(stack_launch, "MANAGER_SILENT_S", 1.0)
    manager = ExecuteProcess(cmd=["sh", "-c", "echo \"Subscribing to '/robot_description' topic\"; " + then])
    calls = []
    service = LaunchService(argv=[])
    service.include_launch_description(LaunchDescription([
        stack_launch.watch_manager(manager, lambda: calls.append(1)), manager,
        TimerAction(period=3.5, actions=[Shutdown()])]))
    service.run()
    assert len(calls) == replaced
