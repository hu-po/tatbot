"""`tatbot rig lan-install`'s generated files: the ssh fallback and the rig clock. No ssh."""

from __future__ import annotations

import ipaddress
import shutil
import subprocess

import pytest
from tatbot_cli import rig_lan

SUBNET = ipaddress.IPv4Network("192.0.2.0/24")
NMAP = {
    "__rig__": {"subnet": str(SUBNET), "gateway": "192.0.2.1"},
    "clock": {"ssh": "u@198.51.100.4", "lan": "192.0.2.4", "hostname": "clock-host", "roles": ["station", "rig-clock"]},
    "ros": {"ssh": "u@198.51.100.5", "lan": "192.0.2.5", "roles": ["ros"]},
    "desk": {"ssh": "u@198.51.100.6", "roles": ["operator"]},
    "away": {"ssh": "u@198.51.100.7", "lan": "203.0.113.7", "roles": []},
}


def test_ssh_config_falls_back_to_each_rig_nodes_lan_with_the_tailnet_host_key():
    text = rig_lan.ssh_config(NMAP, SUBNET)
    assert 'Match host 198.51.100.4,clock,clock-host exec "ip -4 -o addr show to 192.0.2.0/24' in text
    assert "  HostName 192.0.2.5\n  HostKeyAlias 198.51.100.5\n" in text
    assert "! timeout 1 bash -c '</dev/tcp/198.51.100.5/22' 2>/dev/null && timeout 1 bash -c '</dev/tcp/192.0.2.5/22'" in text
    # no rig address, or one off the rig subnet: no block
    assert "198.51.100.6" not in text and "203.0.113.7" not in text


@pytest.mark.skipif(not shutil.which("ssh"), reason="no ssh client")
def test_ssh_parses_the_generated_config(tmp_path):
    cfg = tmp_path / "config"
    cfg.write_text(rig_lan.ssh_config(NMAP, SUBNET) + "\nHost ros\n  HostName 198.51.100.5\n")
    r = subprocess.run(["ssh", "-F", str(cfg), "-G", "u@198.51.100.5"], capture_output=True, text=True,
                       timeout=10, check=False)
    assert r.returncode == 0, r.stderr
    # this test host is not on the example subnet, so the exec fails and the tailnet target stands
    assert "hostname 198.51.100.5" in r.stdout.splitlines()


def test_clock_node_is_the_one_rig_clock_with_a_lan():
    assert rig_lan.clock_node(NMAP) == "clock"
    with pytest.raises(ValueError):
        rig_lan.clock_node({k: v for k, v in NMAP.items() if k != "clock"})
    with pytest.raises(ValueError):
        rig_lan.clock_node({**NMAP, "clock": {**NMAP["clock"], "lan": None}})


def test_clock_files():
    server = rig_lan.chrony_server(SUBNET)
    assert "allow 192.0.2.0/24\n" in server and f"local stratum {rig_lan.LOCAL_STRATUM}\n" in server
    assert rig_lan.chrony_client("192.0.2.4").endswith("server 192.0.2.4 iburst prefer\n")
    assert rig_lan.timesyncd_client("192.0.2.4").endswith(f"[Time]\nNTP=192.0.2.4 {rig_lan.TIMESYNCD_SECOND}\n")


@pytest.mark.parametrize("fail_cmd", ["mkdir", "tee"])
def test_timesyncd_script_fails_when_sudo_write_fails(tmp_path, fail_cmd):
    """`set -e` is disabled inside `if put ...`, so failing mkdir/tee must not silently report `written`."""
    import os

    import rig_lan as rig_lan_driver

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    sudo = fake_bin / "sudo"
    sudo.write_text(
        "#!/usr/bin/env bash\n"
        "[ \"$1\" = -n ] && shift\n"
        "cmd=\"$1\"; shift\n"
        f"if [ \"$cmd\" = {fail_cmd} ]; then echo \"$cmd failed\" >&2; exit 1; fi\n"
        "if [ \"$cmd\" = cat ]; then exit 1; fi\n"
        "exit 0\n"
    )
    sudo.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", "-c", rig_lan_driver.TIMESYNCD_SCRIPT],
                       input="[Time]\nNTP=192.0.2.4\n", capture_output=True, text=True, env=env, timeout=10)
    assert r.returncode != 0
    assert "written" not in r.stdout.splitlines()


def test_timesyncd_script_writes_once_and_skips_restart_when_unchanged(tmp_path):
    """Writing new content reports `written` and restarts timesyncd; identical content reports `unchanged`."""
    import os

    import rig_lan as rig_lan_driver

    root = tmp_path / "fs"
    restarts = tmp_path / "restarts"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    sudo = fake_bin / "sudo"
    sudo.write_text(
        "#!/usr/bin/env bash\n"
        "[ \"$1\" = -n ] && shift\n"
        "cmd=\"$1\"; shift\n"
        "case \"$cmd\" in\n"
        f"  cat) exec /bin/cat \"{root}$1\" ;;\n"
        f"  mkdir) exec /bin/mkdir -p \"{root}$2\" ;;\n"
        f"  tee) exec /usr/bin/tee \"{root}$1\" ;;\n"
        f"  systemctl) echo \"$*\" >> \"{restarts}\"; exit 0 ;;\n"
        "  *) exit 1 ;;\n"
        "esac\n"
    )
    sudo.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
    content = "[Time]\nNTP=192.0.2.4\n"
    first = subprocess.run(["bash", "-c", rig_lan_driver.TIMESYNCD_SCRIPT],
                           input=content, capture_output=True, text=True, env=env, timeout=10)
    assert first.returncode == 0, first.stderr
    assert first.stdout.strip().splitlines()[-1] == "written"
    assert len(restarts.read_text().splitlines()) == 1

    second = subprocess.run(["bash", "-c", rig_lan_driver.TIMESYNCD_SCRIPT],
                            input=content, capture_output=True, text=True, env=env, timeout=10)
    assert second.returncode == 0, second.stderr
    assert second.stdout.strip().splitlines()[-1] == "unchanged"
    assert len(restarts.read_text().splitlines()) == 1


def test_rig_addressing_validates_controller_ip_from_arms_registry(tmp_path):
    """The controller field named by config/arms.json must sit on an accepted rig subnet, including during migration."""
    import json

    from tatbot_cli import rig_addressing

    (tmp_path / "config" / "profiles").mkdir(parents=True)
    (tmp_path / "config" / "arms.json").write_text(json.dumps({
        "arms": {"test-arm": {"profile_ip_field": "controller_ip"}},
    }))
    (tmp_path / "config" / "nodes.json").write_text(json.dumps({
        "__rig__": {"subnet": "192.0.2.0/24", "gateway": "192.0.2.1"},
        "ros": {"ssh": "u@198.51.100.5", "lan": "192.0.2.5", "roles": ["ros"]},
    }))
    prof = tmp_path / "config" / "profiles" / "rig.json"

    prof.write_text(json.dumps({"hardware": True, "driver": {"controller_ip": "not-an-ip"}}))
    problems, skip = rig_addressing.check(tmp_path)
    assert skip is None
    assert any("driver.controller_ip" in p and "IPv4" in p for p in problems)

    prof.write_text(json.dumps({"hardware": True, "driver": {"controller_ip": "203.0.113.197"}}))
    problems, skip = rig_addressing.check(tmp_path)
    off_rig = "config/profiles/rig.json: driver.controller_ip 203.0.113.197"
    assert skip is None and problems == [f"{off_rig} is not in 192.0.2.0/24"]

    path = tmp_path / "config/nodes.json"
    fleet = json.loads(path.read_text())
    fleet["__rig__"]["migrating_from"] = "203.0.113.0/24"
    path.write_text(json.dumps(fleet))
    assert rig_addressing.check(tmp_path) == ([], None)
    assert rig_addressing.remaining(tmp_path) == [off_rig]

    prof.write_text(json.dumps({"hardware": True, "driver": {"controller_ip": None}}))
    assert rig_addressing.check(tmp_path) == ([], None)

    prof.write_text(json.dumps({"hardware": True, "driver": {"controller_ip": "192.0.2.50"}}))
    assert rig_addressing.check(tmp_path) == ([], None)
