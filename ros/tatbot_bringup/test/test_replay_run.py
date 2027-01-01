"""replay_run.py: it plays into its own domain and router."""
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "replay_run.py"
spec = importlib.util.spec_from_file_location("replay_run", SCRIPT)
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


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
    for bag in ("bag", "bag-2"):   # the run was resumed once
        (tmp_path / "run" / bag).mkdir(parents=True)
        (tmp_path / "run" / bag / f"{bag}_0.mcap").touch()
    router, bridge, plays = rp.commands(tmp_path / "run", tmp_path / "stack", 2.0)
    assert "rmw_zenohd" in router
    assert {"bus:='off'", "replay:='true'", "use_sim_time:=true"} <= set(bridge)
    assert [play[play.index("mcap") + 1].split("/")[-2] for play in plays] == ["bag", "bag-2"]
    assert all(play[play.index("--rate") + 1] == "2" and "--clock" in play for play in plays)
