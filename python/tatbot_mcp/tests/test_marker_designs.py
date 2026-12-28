"""With a marker fitted and no internet, every design the kiosk offers can be drawn, or it says what to do instead."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tatbot_mcp.backends.real import CmdResult, RealBackend
from tatbot_mcp.server import build_mcp_server

REPO_ROOT = Path(__file__).resolve().parents[3]


def _design(root: Path, name: str, width_mm: int | None = 35) -> Path:
    design = root / "designs" / name
    (design / "input").mkdir(parents=True)
    (design / "input" / "source.png").write_bytes(b"png")
    if width_mm is not None:
        (design / "acq").mkdir()
        (design / "acq" / "artwork.json").write_text("{}")
        (design / "job.json").write_text(json.dumps({"size_mm": [width_mm, width_mm]}))
    return design


def _station(tmp_path: Path, tool: str = "kasimir-felt-marker", minutes: float = 1.0):
    (tmp_path / "demo" / "lettering-top" / "jobs").mkdir(parents=True)
    seen: list[list[str]] = []

    def runner(argv: list[str], _timeout: float) -> CmdResult:
        seen.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"tool_id": tool}))
        if argv[0].endswith("station-demo"):
            return CmdResult(0, "lettering-top: about 9 min\n")
        if "compile" in argv:
            out = Path(argv[argv.index("-o") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "program.json").write_text("{}")
            return CmdResult(0, json.dumps({"est_s": minutes * 60}))
        if argv[0].endswith("station-design"):
            made = _design(tmp_path, "20270105-120000-made", int(argv[argv.index("--size-mm") + 1]))
            return CmdResult(0, f"design: {made}\n")
        return CmdResult(0, "{}")

    return RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=runner, design_options=1), seen


def test_a_marker_is_offered_only_designs_it_can_draw(tmp_path: Path):
    marker, seen = _station(tmp_path)
    _design(tmp_path, "20270105-110000-sun")
    (tmp_path / "designs" / "20270105-100000-red-fox" / "jobs").mkdir(parents=True)
    assert [d.name for d in marker.designs().designs] == ["20270105-110000-sun"]
    for name in ("lettering-top", "red-fox"):
        early, _, plan = marker.prepare_draw(name)
        assert early is not None and plan is None and early.status == "refused"      # not "missing inks": none would help
        assert "marker is fitted" in early.message and "single-colour" in early.message
    assert not any("prepare" in cmd for cmd in seen)

    needle, _ = _station(tmp_path / "needle", "lutin-3rl-bugpin")
    assert [d.name for d in needle.designs().designs] == ["lettering-top"]


def test_a_long_marker_design_is_not_answered_with_ink_designs(tmp_path: Path):
    marker, _ = _station(tmp_path, minutes=14)
    _design(tmp_path, "20270105-110000-maze")
    early, _, _ = marker.prepare_draw("maze")
    assert early is not None and early.status == "needs_long_confirmation"
    assert early.alternatives == [] and "smaller" in early.message


def test_a_picture_that_never_became_pen_paths_is_neither_listed_nor_picked(tmp_path: Path):
    marker, _ = _station(tmp_path)
    _design(tmp_path, "20270105-110000-sun")
    _design(tmp_path, "20270105-110000-sun-2", width_mm=None)
    assert [d.name for d in marker.designs().designs] == ["20270105-110000-sun"]
    assert marker.designs(action="show", design="sun").shown.name == "20270105-110000-sun"


async def test_an_edit_keeps_the_size_the_person_chose(tmp_path: Path):
    marker, seen = _station(tmp_path)
    _design(tmp_path, "20270105-110000-sun", width_mm=50)
    server = build_mcp_server(marker, profile="station").server
    await server.call_tool("make_design", {"subject": "add a moon", "edit_design": "sun"})
    made = next(cmd for cmd in seen if cmd[0].endswith("station-design"))
    assert made[made.index("--size-mm") + 1] == "50"


def test_an_offline_station_sends_no_picture_to_the_cloud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TATBOT_STATION_OFFLINE", "1")
    marker, seen = _station(tmp_path)
    _design(tmp_path, "20270105-110000-sun")
    said, raw = marker.preview_on_skin("sun")
    assert not said.ok and raw is None and "internet" in said.message
    assert not any("preview-skin" in cmd for cmd in seen)
