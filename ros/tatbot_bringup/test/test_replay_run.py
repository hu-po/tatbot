"""replay_run.py: which run and stack it replays, and that it plays into its own domain and router."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "replay_run.py"
spec = importlib.util.spec_from_file_location("replay_run", SCRIPT)
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


def _stack(root: Path, run_id: str) -> Path:
    run = root / "ros-stack" / run_id
    run.mkdir(parents=True)
    (run / "stack.yaml").write_text("arms: [xarm]\n")
    (run / "robot_description.urdf").write_text("<robot/>")
    return run


def test_the_draw_replays_under_the_newest_stack_that_started_before_it(tmp_path):
    _stack(tmp_path, "20261221T120000Z-node-aaaa")
    under = _stack(tmp_path, "20261221T140000Z-node-bbbb")
    _stack(tmp_path, "20261221T150000Z-node-cccc")                   # started after the draw
    (tmp_path / "ros-draw" / "20261221T141558Z-node-8d6b" / "bag").mkdir(parents=True)
    assert rp.find_run(tmp_path, "20261221T141558Z-node-8d6b").parent.name == "ros-draw"
    assert rp.stack_run(tmp_path, "20261221T141558Z-node-8d6b") == under
    with pytest.raises(SystemExit):
        rp.find_run(tmp_path, "20261221T000000Z-node-none")


def test_it_plays_on_its_own_domain_and_router_with_the_bridge_in_replay(tmp_path, monkeypatch):
    lib = tmp_path / "repo" / "scripts" / "lib"
    lib.mkdir(parents=True)
    (lib / "tatbot_rerun.py").write_text("")
    monkeypatch.setenv("PYTHONPATH", f"{lib}:/elsewhere")
    monkeypatch.setenv("ROS_DOMAIN_ID", "0")
    env = rp.isolated_env(tmp_path)
    assert env["ROS_DOMAIN_ID"] == str(rp.DOMAIN) != "0"
    assert f"127.0.0.1:{rp.PORT}" in env["ZENOH_CONFIG_OVERRIDE"] and "multicast/enabled=false" in env["ZENOH_ROUTER_OVERRIDE"]
    path = env["PYTHONPATH"].split(":")
    assert path[0] == str(tmp_path / "rerun-sdk") and str(lib) not in path and "/elsewhere" in path
    router, bridge, play = rp.commands(tmp_path / "run", tmp_path / "stack", 2.0)
    assert "rmw_zenohd" in router
    assert {"bus:='off'", "replay:='true'", "use_sim_time:=true"} <= set(bridge)
    assert play[play.index("--rate") + 1] == "2" and "--clock" in play
