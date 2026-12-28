"""The calibration executable resolves the fitted tool from the cartridge record over config/workspace.yaml. If the
stated tool differs or the datasheet lacks a probe contact model, calib run returns 3 before it constructs the rig or
sends a probe goal."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from tatbot_calib import program
from tatbot_calib.tool import ToolRefusedError, fitted_tool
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


def test_no_fitted_tool_and_a_stated_other_tool_are_refused(tmp_path):
    with pytest.raises(ToolRefusedError, match="no tool is fitted on the xarm arm"):
        fitted_tool(checkout(tmp_path, None), "xarm", "lutin-11rl-wormhole")   # a statement does not stand in
    with pytest.raises(ToolRefusedError, match="the stack plans every touch through that tool's tip"):
        fitted_tool(checkout(tmp_path / "b", "lutin-11rl-wormhole"), "xarm", "lutin-3rl-bugpin")


def test_the_needle_cartridge_is_touched_on_its_tube_end(tmp_path):
    # the needles stay inside the tube with the machine off: the probe meets the tube's end, a ring around a hole
    # the ball cannot enter
    _, nose = fitted_tool(checkout(tmp_path, "lutin-3rl-bugpin"), "xarm")
    assert not nose.hole_takes_ball and not nose.edges_trip
    assert nose.hole_radius_m < nose.rim_radius_m < nose.wall_radius_m == nose.radius_at(0.0)


def drop_calibration(name, text):
    """The 3RL's datasheet without its contact model."""
    return text.split("\ncalibration:")[0] + "\n" if name == "lutin-3rl-bugpin" else text


def test_a_tool_whose_datasheet_declares_no_contact_model_is_refused(tmp_path):
    with pytest.raises(ToolRefusedError, match="face_kind is None, not halo.*no contact model"):
        fitted_tool(checkout(tmp_path, "lutin-3rl-bugpin", edit=drop_calibration), "xarm")

    def widen_the_hole(name, text):
        return text.replace("face_radius_m: 0.0006", "face_radius_m: 0.0095")

    with pytest.raises(ToolRefusedError, match="out of order"):
        fitted_tool(checkout(tmp_path / "b", "lutin-11rl-wormhole", edit=widen_the_hole), "xarm")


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


def test_check_tool_accepts_a_probe_model_without_a_station_fix(tmp_path, monkeypatch):
    repo = checkout(tmp_path, "lutin-3rl-bugpin")
    monkeypatch.setenv("TATBOT_REPO", str(repo))
    assert program.main(["check-tool", "--tool", "lutin-3rl-bugpin"]) == 0


def test_check_tool_refuses_a_stated_mismatch_and_honors_the_owners_cartridge_record(tmp_path, monkeypatch, capsys):
    repo = checkout(tmp_path / "repo", "lutin-11rl-wormhole", edit=drop_calibration)
    monkeypatch.setenv("TATBOT_REPO", str(repo))
    assert program.main(["check-tool", "--tool", "lutin-3rl-bugpin"]) == 3
    mismatch = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert mismatch["ok"] is False and "is fitted on the xarm arm" in mismatch["message"]

    # The ROS owner's cartridge record overrides git's workspace.yaml: a probe-less fitted cartridge is refused.
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()
    (calib_dir / "cartridge-xarm.json").write_text(json.dumps({
        "schema": "tatbot.cartridge-fit/1",
        "arm": "xarm",
        "tool_id": "lutin-3rl-bugpin",
        "tips": {"lutin-3rl-bugpin": {"section": {"pen_tip_offset_x": 0.0, "pen_tip_offset_y": 0.0,
                                                  "pen_tip_offset_z": 0.07}}},
    }))
    assert program.main(["check-tool"]) == 3
    overlay = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert overlay["ok"] is False and "no contact model" in overlay["message"]


@pytest.mark.parametrize("capped", [False, True])
@pytest.mark.parametrize(("tool_id", "mode"), [
    ("lutin-7rl", "tube"), ("eagleview-dual-convex", "lens"),
    ("eagleview-dual-linear", "lens"),
    ("kasimir-felt-marker", "optical"), ("uv-paint-stick", "optical"),
])
def test_rig_profile_uses_fitted_tool_and_installed_palette(tmp_path, monkeypatch, capsys, capped, tool_id, mode):
    import palette_fit
    import yaml

    repo = checkout(tmp_path / "repo", tool_id, datasheets=[tool_id])   # its calib/ in tmp_path
    (repo / "urdf").mkdir()
    (repo / "rust/visiond").mkdir(parents=True)
    shutil.copytree(REPO / "rust/visiond/config", repo / "rust/visiond/config")
    for name in ("config/arms.json", "config/palette.yaml", "config/palette_geometry.json",
                 "urdf/merged_palette_v9.urdf", "urdf/ultrasound_palette_v1.urdf"):
        shutil.copy(REPO / name, repo / name)
    palette_fit.fit(repo, "merged_palette_v9" if capped else "ultrasound_palette_v1")
    monkeypatch.setenv("TATBOT_REPO", str(repo))
    code = program.main(["check-tool", "--rig-only"])
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    if mode == "tube" and not capped:
        assert code == 3 and "ink-cap palette" in result["message"]
    else:
        assert code == 0, result
        assert (result["mode"], result["tool"]) == (mode, tool_id)
        assert bool(result["caps"]) == capped
        assert set(result["cameras"]) == {"wrist_1", "wrist_2"}
    if capped:   # a cap the URDF has and the slots do not
        palette = yaml.safe_load((repo / "config/palette.yaml").read_text())
        del palette["palettes"]["merged_palette_v9"]["slots"]["inkcap_small_10"]
        (repo / "config/palette.yaml").write_text(yaml.safe_dump(palette))
        assert program.main(["check-tool", "--rig-only"]) == 3
        assert "slots disagree" in capsys.readouterr().out
