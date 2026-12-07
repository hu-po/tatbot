"""The session reads an arm's registration where tatbot_description.registration_path puts it: beside the
stack.yaml that names it when the path is relative (a simulator's stack), so the overhead read, the station prime
and the run's meta all see the file the guard and the launch placed the arm by."""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest
from tatbot_bridge import station as bridge_station
from tatbot_description import repo_root
from tatbot_session import cap


def _stack(tmp_path, registration=None):
    """A stack.yaml in its own directory naming the arm's registration relative to it (written when given)."""
    source = tmp_path / "sim"
    source.mkdir(exist_ok=True)
    stack = {"config_path": str(source / "stack.yaml"), "hardware": "real"}
    if registration is not None:
        (source / "overhead-registration.json").write_text(json.dumps(registration))
        stack["registration"] = {"xarm": "overhead-registration.json"}
    return stack


def _ex(tmp_path, stack):
    return SimpleNamespace(arm="xarm", repo=repo_root(), stack=stack, station_reader=None)   # observe imports its readers


@pytest.mark.parametrize("read", [cap.station_inputs, cap.overhead_fix])
def test_the_overhead_read_takes_the_registration_beside_its_stack(tmp_path, monkeypatch, read):
    seen = []
    monkeypatch.setattr(bridge_station, "observe", lambda repo, arm, shots, directory, path: seen.append(path) or "fix")
    monkeypatch.setattr(cap.station, "load_touch", lambda arm: None)
    monkeypatch.setattr(cap, "_declared_loads", lambda ex: None)
    import ink_spec

    monkeypatch.setattr(ink_spec, "load_palette_load", lambda repo: None)
    assert read(_ex(tmp_path, _stack(tmp_path, {})), tmp_path / "run")[0] == "fix"
    assert seen == [tmp_path / "sim" / "overhead-registration.json"] and seen[0].is_file()


@pytest.mark.parametrize("read", [cap.station_inputs, cap.overhead_fix])
def test_a_stack_without_a_registration_is_an_unmeasured_station_not_a_key_error(tmp_path, read):
    with pytest.raises(bridge_station.UnmeasuredError, match="no adopted registration"):
        read(_ex(tmp_path, _stack(tmp_path)), tmp_path / "run")


def test_the_station_is_primed_when_the_stack_names_a_registration(tmp_path):
    named, bare = _ex(tmp_path, _stack(tmp_path, {})), _ex(tmp_path, _stack(tmp_path))
    assert cap._station_to_prime(named, dips=True) and cap._station_to_prime(named, dips=False)
    assert not cap._station_to_prime(bare, dips=True) and not cap._station_to_prime(bare, dips=False)


def test_run_meta_records_the_registration_beside_its_stack_and_its_hash(tmp_path, monkeypatch):
    pytest.importorskip("rclpy")
    from tatbot_session import config, runtime
    from tatbot_session.node import SessionNode

    monkeypatch.setattr(config, "revision", lambda _repo: None)
    monkeypatch.setattr(runtime, "current", lambda _id: {})
    monkeypatch.setattr(config, "workspace_arm", lambda _repo, _arm: {"tool_id": "t1"})
    node = SessionNode.__new__(SessionNode)
    node.repo, node.runtime_identity = tmp_path, {}
    base = {"estop": {"source": "none"}, "touch": {"enabled": False}, "page": {"source": "fixed"}}
    node.stack = {**base, **_stack(tmp_path, {"world_from_arm_base": []})}
    path = tmp_path / "sim" / "overhead-registration.json"
    arm = node._run_meta(["xarm"], None)["arms"]["xarm"]
    assert arm["registration"] == str(path)
    assert arm["registration_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    node.stack = {**base, **_stack(tmp_path)}
    arm = node._run_meta(["xarm"], None)["arms"]["xarm"]
    assert arm["registration"] == "" and arm["registration_sha256"] is None
