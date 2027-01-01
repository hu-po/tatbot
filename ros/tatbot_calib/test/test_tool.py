"""The calibration executable resolves the fitted tool from the cartridge record over config/workspace.yaml. If the
stated tool differs or the datasheet lacks a probe contact model, calib run returns 3 before it constructs the rig or
sends a probe goal."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from tatbot_calib import program
from tatbot_description import repo_root

REPO = repo_root(None)


def checkout(tmp_path: Path, tool_id: str | None, datasheets=("lutin-11rl-wormhole", "lutin-3rl-bugpin"),
             edit=None) -> Path:
    """A checkout's config: the named datasheets and a workspace fitting `tool_id` on the xarm arm."""
    tools = tmp_path / "config" / "tools"
    tools.mkdir(parents=True)
    for name in datasheets:
        text = (REPO / "config" / "tools" / f"{name}.yaml").read_text()
        (tools / f"{name}.yaml").write_text(edit(name, text) if edit else text)
    for mesh in (REPO / "config" / "tools").glob("*.stl"):
        shutil.copy(mesh, tools / mesh.name)
    line = f"  tool_id: {tool_id}\n" if tool_id else ""
    (tmp_path / "config" / "workspace.yaml").write_text(f"xarm:\n  tip_frame: xarm/tool_mount\n{line}")
    return tmp_path


def drop_calibration(name, text):
    """The 3RL's datasheet without its contact model."""
    return text.split("\ncalibration:")[0] + "\n" if name == "lutin-3rl-bugpin" else text


@pytest.mark.parametrize("command", [
    ["check-tool"],
    ["run", "--station", "absent.json", "--run-started", "0"],
    ["run", "--station", "absent.json", "--run-started", "0", "--station-only"],
])
def test_calib_refuses_a_tool_without_a_contact_model_with_exit_3_before_anything(command, tmp_path, monkeypatch, capsys):
    repo = checkout(tmp_path, "lutin-3rl-bugpin", edit=drop_calibration)
    monkeypatch.setenv("TATBOT_REPO", str(repo))
    assert program.main(command) == 3
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["ok"] is False and "no contact model" in out["message"]
