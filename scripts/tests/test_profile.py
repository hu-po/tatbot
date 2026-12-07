"""Structural prerequisites for the CLI motion gate."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

import tatbot_profile as tp  # noqa: E402
from cli_runner import tatbot  # noqa: E402
from tatbot_cli import cli, nodes  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(tp.ENV, raising=False)


def test_repo_profiles_all_load_and_scan_shape():
    for name in tp.available(REPO):
        p = tp.load(REPO, name)
        assert p["name"] == name
        assert p["schema"] == tp.SCHEMA


def test_example_profile_is_structurally_gate_incapable():
    p = tp.load(REPO, "example")
    errs = tp.hardware_errors(REPO, p)
    assert any("hardware != true" in e for e in errs)
    assert any("no driver stanza" in e for e in errs)
    # flipping the single hardware field must NOT arm it: still no driver
    p["hardware"] = True
    assert tp.hardware_errors(REPO, p), "example armed by editing one field"


@pytest.fixture
def xarm_profile(tmp_path, monkeypatch):
    profile = tp.load(REPO, "tatbot")
    path = tmp_path / "xarm-only.json"
    path.write_text(json.dumps(profile))
    monkeypatch.setenv(tp.ENV, str(path))
    return profile


def test_cli_motion_gate_accepts_an_xarm_only_profile(xarm_profile):
    ctx = cli.Ctx(repo=REPO, node=nodes.example_node("ros"))
    env, stop = cli._motion_gates(ctx, [])
    assert stop is None and env["TATBOT_ESTOP_DEVICE"] == xarm_profile["driver"]["estop_device"]


def test_motion_gate_reads_the_controller_field_from_the_arm_registry(tmp_path, xarm_profile):
    path = tmp_path / "config/arms.json"
    path.parent.mkdir()
    binding = json.loads((REPO / "config/arms.json").read_text())["arms"]["xarm"]
    binding["profile_ip_field"] = "controller_ip"
    path.write_text(json.dumps({"schema": "tatbot.arms/2", "arms": {"xarm": binding}}))
    driver = xarm_profile["driver"]
    assert any("driver.controller_ip not stated" in err for err in tp.hardware_errors(tmp_path, xarm_profile))
    driver["controller_ip"] = driver.pop("xarm_ip")
    assert tp.hardware_errors(tmp_path, xarm_profile) == []


@pytest.mark.parametrize(("section", "key", "diagnostic"), [
    ("driver", "xarm_ip", "driver.xarm_ip"),
    ("driver", "estop_device", "driver.estop_device"),
    ("arm", "limits", "arm.limits.source"),
    ("arm", "provenance", "arm.provenance"),
])
def test_motion_gate_still_requires_rig_prerequisites(xarm_profile, section, key, diagnostic):
    del xarm_profile[section][key]
    assert any(diagnostic in err for err in tp.hardware_errors(REPO, xarm_profile))


def test_tatbot_profile_passes_the_gate():
    p = tp.load(REPO, "tatbot")
    assert tp.hardware_errors(REPO, p) == []
    ex = tp.env_exports(p)
    assert ex["TATBOT_ESTOP_DEVICE"]
    import hashlib
    assert ex["TATBOT_PROFILE_SHA256"] == hashlib.sha256(Path(p["_path"]).read_bytes()).hexdigest()
    assert ex["TATBOT_PROFILE_PATH"] == str(Path(p["_path"]).resolve())


def test_resolution_precedence(monkeypatch, tmp_path):
    # explicit > env > tatbot-if-present > none
    assert tp.resolve_name(REPO, "example") == "example"
    monkeypatch.setenv(tp.ENV, "example")
    assert tp.resolve_name(REPO) == "example"
    monkeypatch.delenv(tp.ENV)
    assert tp.resolve_name(REPO) == "tatbot"  # private file exists here
    (tmp_path / "config").mkdir()
    assert tp.resolve_name(tmp_path) is None  # public clone: no default


def test_missing_and_malformed_fail_closed(tmp_path):
    (tmp_path / "config" / "profiles").mkdir(parents=True)
    with pytest.raises(tp.ProfileError, match="no hardware profile stated"):
        tp.load(tmp_path)
    with pytest.raises(tp.ProfileError, match="not found"):
        tp.load(tmp_path, "ghost")
    bad = tmp_path / "config" / "profiles" / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(tp.ProfileError, match="unreadable"):
        tp.load(tmp_path, "bad")
    bad.write_text(json.dumps({"schema": 99, "name": "bad"}))
    with pytest.raises(tp.ProfileError, match="schema"):
        tp.load(tmp_path, "bad")


def test_cli_refuses_motion_without_valid_profile(monkeypatch, capsys):
    monkeypatch.setenv("TATBOT_NODE", nodes.example_node("ros"))
    monkeypatch.setenv(tp.ENV, "example")
    monkeypatch.setattr(os, "execvpe", lambda *a: pytest.fail("invalid profile reached the launcher"))
    assert cli.main(["--json", "ros", "draw", "program.json"]) == 3
    out = json.loads(capsys.readouterr().err)
    assert out["gate"] == "profile"
    assert "cannot drive hardware" in out["reason"]


def test_profile_show_and_check_use_the_xarm_gate(xarm_profile):
    show = tatbot("profile", "show")
    assert show.returncode == 0, show.stderr
    assert xarm_profile["driver"]["xarm_ip"] in show.stdout and "hardware: YES" in show.stdout
    check = tatbot("--json", "profile", "check")
    assert check.returncode == 0, check.stderr
    assert json.loads(check.stdout)["complete"] is True
