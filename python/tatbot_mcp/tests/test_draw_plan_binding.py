"""A draw that was approved stays bound to the plan that approval saw.

Another draw during the wait, a newer design the same key would now find, a tool
swap inside the status cache, and a program rewritten while preparing again each
refuse. They do not start the arm.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from tatbot_mcp.approval import ApprovalDecision, ApprovalGate
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.real import CmdResult, RealBackend
from tatbot_mcp.models import DesignEntry
from tatbot_mcp.server import build_mcp_server

REPO_ROOT = Path(__file__).resolve().parents[3]


def _station_design(name: str) -> DesignEntry:
    return DesignEntry(name=name, kind="station", summary=name, minutes=4, inks=["true_black"])


def _write_design(root: Path, name: str, tool_id: str) -> Path:
    design = root / "designs" / name
    prepared = design / "prepared"
    prepared.mkdir(parents=True)
    program = prepared / "program.json"
    program.write_text(json.dumps({"resources": [{"tool": {"id": tool_id}}], "design": name}))
    (prepared / "summary.json").write_text(json.dumps({"minutes": 3}))
    (design / "acq").mkdir()
    (design / "acq/artwork.json").write_text("{}")
    return program


async def test_an_interleaving_draw_cannot_unbind_an_approved_call():
    """A second draw that fails or is declined clears the shared slot. The call still waiting keeps its plan."""
    backend = MockBackend()
    assert backend.execute_draw("lettering-top", in_air=True).ok
    backend.advance_draw(status="cancelled", ops_done=4)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def on_approval(_action: str, summary: str) -> ApprovalDecision:
        if not entered.is_set():
            assert "lettering-top" in summary
            entered.set()
            await release.wait()
            return ApprovalDecision(approved=True, status="approved")
        return ApprovalDecision(approved=False, status="approval_declined", reason="declined")

    bundle = build_mcp_server(backend, profile="station", approval=ApprovalGate(callback=on_approval))
    waiting = asyncio.create_task(bundle.server.call_tool("draw", {"resume": True}))
    await entered.wait()
    assert backend.active_draw is not None
    backend.active_draw.design = "lettering-bottom"
    failed = await bundle.server.call_tool("draw", {"design": ""})
    declined = await bundle.server.call_tool("draw", {"design": "lettering-bottom", "in_air": True})
    release.set()
    res = await waiting

    assert failed.structured_content is not None and failed.structured_content["ok"] is False
    assert declined.structured_content is not None and declined.structured_content["ok"] is False
    assert res.structured_content is not None
    assert res.structured_content["ok"] is False and res.structured_content["exit_code"] == 3
    assert backend.active_draw.status == "cancelled"
    assert not any(entry["action"] == "draw_resume" for entry in backend.action_log)


def test_a_newer_mock_design_with_the_same_key_is_not_drawn():
    backend = MockBackend()
    backend.station_designs.append(_station_design("20261216-dragon-1"))
    _early, _summary, plan = backend.prepare_draw("dragon")
    assert plan is not None and plan.resolved_design == "20261216-dragon-1"
    backend.discard_draw_plan()
    backend.station_designs.append(_station_design("20261216-dragon-2"))
    refused = backend.execute_draw("dragon", plan=plan)
    assert not refused.ok and refused.exit_code == 3
    assert backend.active_draw is None


def test_a_newer_design_directory_is_not_what_was_approved(tmp_path: Path):
    program = _write_design(tmp_path, "20261216-dragon-1", "lutin-3rl-bugpin")
    calls: list[list[str]] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"tool_id": "lutin-3rl-bugpin"}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    _early, summary, plan = real.prepare_draw("dragon")
    assert plan is not None and plan.resolved_design == "20261216-dragon-1" and "dragon-1" in summary
    real.discard_draw_plan()
    _write_design(tmp_path, "20261216-dragon-2", "lutin-3rl-bugpin")
    calls.clear()
    refused = real.execute_draw("dragon", plan=plan)
    assert not refused.ok and refused.exit_code == 3
    assert not any(cmd[1:3] == ["ros", "draw"] for cmd in calls)
    assert program.is_file()


def test_a_tool_swap_during_approval_is_refused_inside_the_status_cache():
    backend = MockBackend(fitted_tool="kasimir-felt-marker")
    _early, _summary, plan = backend.prepare_draw("lettering-top", in_air=True)
    assert plan is not None and plan.fitted_tool == "kasimir-felt-marker"
    backend.discard_draw_plan()
    backend.fitted_tool = "lutin-3rl-bugpin"
    refused = backend.execute_draw("lettering-top", in_air=True, plan=plan)
    assert not refused.ok and refused.exit_code == 3
    assert backend.active_draw is None


def test_a_tool_swap_during_approval_is_refused_on_the_real_backend_within_the_cache(tmp_path: Path):
    _write_design(tmp_path, "bolt-1", "kasimir-felt-marker")
    fitted = {"id": "kasimir-felt-marker"}
    calls: list[list[str]] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": fitted["id"]}))
        if "compile" in argv:
            out = Path(argv[argv.index("-o") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "program.json").write_text(json.dumps({"resources": [{"tool": {"id": fitted["id"]}}]}))
            return CmdResult(0, json.dumps({"est_s": 60.0, "strokes": 2, "dips": 0}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run, ros_status_ttl_s=60.0)
    _early, _summary, plan = real.prepare_draw("bolt-1")
    assert plan is not None and plan.fitted_tool == "kasimir-felt-marker"
    real.discard_draw_plan()
    fitted["id"] = "lutin-3rl-bugpin"
    calls.clear()
    refused = real.execute_draw("bolt-1", plan=plan)
    assert not refused.ok and refused.exit_code == 3
    assert any("cartridge" in cmd for cmd in calls)
    assert not any(cmd[1:3] == ["ros", "draw"] for cmd in calls)
    assert not any("compile" in cmd for cmd in calls)


def test_a_program_rewritten_by_prepare_is_not_sent(tmp_path: Path):
    demo = tmp_path / "demo" / "lettering-top"
    (demo / "jobs").mkdir(parents=True)
    written: list[Path] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"tool_id": "lutin-3rl-bugpin"}))
        if argv and "station-demo" in argv[0] and "prepare" in argv:
            path = demo / "prepared" / ("program.json" if not written else "program-v2.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"v": len(written) + 1}))
            written.append(path)
            return CmdResult(0, f"tatbot ros draw {path}\n")
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    _early, _summary, plan = real.prepare_draw("lettering-top")
    assert plan is not None and plan.program is not None and json.loads(Path(plan.program).read_text())["v"] == 1
    real.discard_draw_plan()
    calls: list[list[str]] = []
    previous = run

    def recording(argv: list[str], timeout: float) -> CmdResult:
        calls.append(argv)
        return previous(argv, timeout)

    real.runner = recording
    refused = real.execute_draw("lettering-top", plan=plan)
    assert not refused.ok and refused.exit_code == 3
    assert len(written) == 2 and json.loads(written[1].read_text())["v"] == 2
    assert not any(cmd[1:3] == ["ros", "draw"] for cmd in calls)
