"""Unit tests for MockBackend, RealBackend (stubbed CLI), and Sim2Backend."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.real import CmdResult, RealBackend
from tatbot_mcp.backends.sim2 import Sim2Backend
from tatbot_mcp.models import DisruptionConfig

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_mock_palette_preserves_unnamed_slots_and_distinguishes_empty_vs_absent():
    b = MockBackend()
    res = b.palette(assignments="empty=M2 M1=blue@6", drop="S1")
    assert res.ok
    assert res.slots["M2"] == "none"
    assert res.slots["M1"] == "true_blue"
    assert res.slots["S1"] == "absent"
    assert res.slots["L2"] == "true_black"
    assert res.slots["CUP"] == "water"
    assert res.levels_mm["M1"] == 6.0

    bad = b.palette(assignments="nonsense=ZZ9")
    assert not bad.ok and bad.exit_code == 2


def test_mock_refused_landing_requires_second_attempt_after_clear():
    b = MockBackend(landed=False, disruptions=DisruptionConfig(refused_landing_reason="no lift off skin planned"))
    early, needs_approval, _ = b.prepare_stop_or_land()
    assert early is None and needs_approval is True
    first = b.execute_stop_or_land(land=True)
    assert not first.ok and first.status == "held_over_skin"
    assert b.landed is False
    _, needs_approval_2, summary_2 = b.prepare_stop_or_land()
    assert needs_approval_2 and "needles" in summary_2
    second = b.execute_stop_or_land(land=True)
    assert second.ok and second.status == "landed"
    assert b.landed is True


def test_real_backend_wraps_cli_without_touching_hardware(tmp_path):
    seen: list[list[str]] = []
    demo_dir = tmp_path / "demo" / "lettering-top"
    (demo_dir / "jobs").mkdir(parents=True)
    (demo_dir / "prepared").mkdir(parents=True)
    (demo_dir / "prepared" / "preview.svg").write_text("<svg/>")
    (demo_dir / "prepared" / "program.json").write_text("{}")
    (demo_dir / "prepared" / "summary.json").write_text(json.dumps({"minutes": 9}))
    progress_seq = [
        {"verb": "draw", "run": "r-1", "status": "running", "program": str(demo_dir / "prepared/program.json")},
        {"verb": "draw", "run": "r-1", "status": "ok", "program": str(demo_dir / "prepared/program.json")},
    ]
    draw_calls = 0

    def fake_runner(argv: list[str], _timeout: float) -> CmdResult:
        nonlocal draw_calls
        seen.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "lutin-3rl-bugpin"}))
        if argv[-2:] == ["status", "--json"]:
            payload = {
                "arm": "xarm",
                "effective": "hardware=real page=constellation",
                "units": {"tatbot-ros.service": "active"},
                "stack": {"safety": {"xarm": {"landed": True, "estop_ok": True, "latched": False}}},
                "page": {"summary": {"measured": 4}},
            }
            return CmdResult(0, json.dumps(payload))
        if "station-progress" in argv[0] and argv[-1] == "draw":
            idx = min(draw_calls, len(progress_seq) - 1)
            draw_calls += 1
            return CmdResult(0, json.dumps(progress_seq[idx]))
        if "station-progress" in argv[0]:
            return CmdResult(0, json.dumps({"verb": "setup", "run": None, "status": "no_run"}))
        if "station-inks" in argv[0]:
            return CmdResult(0, "L2=true_black M2=bright_red CUP=water")
        if argv[-2:] == ["rig", "check"]:
            return CmdResult(5, "pink drawing: NOT READY (1 failed)")
        if "compile" in argv:
            out_dir = Path(argv[argv.index("-o") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "program.json").write_text(json.dumps({"resources": [{"tool": {"id": "lutin-3rl-bugpin"}}]}))
            return CmdResult(0, json.dumps({"est_s": 65.0, "strokes": 4, "dips": 0}))
        return CmdResult(0, "ok")

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=fake_runner)
    st = real.robot_state("summary")
    assert st.ok and st.state.arm.ready_to_draw is False  # draw r-1 is running
    hw = real.robot_state("hardware")
    assert hw.ok is False and hw.exit_code == 5
    early, summary = real.prepare_draw("lettering-top", in_air=True)
    assert early is None and "in the air" in summary
    ts = real.task_status(events_since=0)
    assert len(ts.events) == 1 and ts.events[0].kind == "task_finished"
    shown = real.designs(action="show", design="lettering-top")
    assert shown.ok and shown.preview_ready and shown.shown is not None and shown.shown.name == "lettering-top"
    pal = real.palette(assignments="blue=M1", drop="S2")
    assert pal.ok
    assert any("station-inks" in cmd[0] and "--update" in cmd and "absent=S2" in cmd for cmd in seen)
    cal = real.execute_calibrate()
    assert cal.ok
    assert any("setup" in cmd and "--pattern" not in cmd for cmd in seen)

    custom_dir = tmp_path / "designs" / "star-1"
    (custom_dir / "acq").mkdir(parents=True)
    (custom_dir / "acq" / "artwork.json").write_text(json.dumps({"content_sha256": "abc123"}))
    (custom_dir / "job.json").write_text(json.dumps({"size_mm": [25], "drawing_set": {"pens": [{"id": "pen-1"}]}}))
    prog, mins, _, err = real._compile_black_station_design(custom_dir)
    assert err == "" and prog is not None and mins == 1
    assert any("--ee-tool" in cmd and "lutin-3rl-bugpin" in cmd and "compile" in cmd for cmd in seen)

    # Dry-dips requires in_air=True, compiles with --inks bound to the cap, and passes --dry-dips L1.
    bad_dip, _ = real.prepare_draw("star-1", in_air=False, dry_dips="L1")
    assert bad_dip is not None and not bad_dip.ok and bad_dip.exit_code == 2
    ok_dip, dip_summary = real.prepare_draw("star-1", in_air=True, dry_dips="L1")
    assert ok_dip is None and "dry dips over L1" in dip_summary
    inks_yaml = (custom_dir / "prepared" / "dry-dips-l1" / "inks.yaml").read_text()
    assert "activation:" in inks_yaml and "slot: inkcap_large_1" in inks_yaml
    res_dip = real.execute_draw("star-1", in_air=True, dry_dips="L1")
    assert res_dip.ok
    assert any("--rehearse" in cmd and "--dry-dips" in cmd and "L1" in cmd for cmd in seen)

    # Resume preserves --rehearse when previous run was a rehearsal.
    progress_seq.append(
        {"verb": "draw", "run": "r-2", "status": "stopped", "rehearse": True, "program": prog}
    )
    draw_calls = len(progress_seq) - 1
    res_res = real.execute_draw(resume=True)
    assert res_res.ok
    assert any("--resume" in cmd and "--rehearse" in cmd for cmd in seen)

    # Cancel waits while status=="running" even if ended=="cancelled" (arm still landing).
    real.cancel_poll_s = 0.0
    progress_seq.extend(
        [
            {"verb": "draw", "run": "r-3", "status": "running", "ended": "cancelled", "program": prog},
            {"verb": "draw", "run": "r-3", "status": "fail", "ended": "cancelled", "program": prog},
        ]
    )
    draw_calls = len(progress_seq) - 2
    stop_res = real.execute_stop_or_land(land=False)
    assert stop_res.ok and stop_res.status == "cancelled"
    assert stop_res.task is not None and stop_res.task.status == "cancelled"
    assert draw_calls == len(progress_seq)


@pytest.mark.needs_sim2
def test_sim2_backend_live_cli_path_parses_structured_record():
    recorded_argv: list[list[str]] = []

    def fake_sim_runner(argv: list[str], _timeout: float) -> tuple[int, str, str]:
        recorded_argv.append(argv)
        out = json.dumps(
            {
                "ok": True,
                "run_id": "sim-test-0001",
                "sim_time_s": 42.5,
                "lateral_p50_mm": 0.21,
                "lateral_p90_mm": 0.44,
                "false_stops": 0,
                "safety_breaches": [],
            }
        )
        return 0, out, ""

    sim = Sim2Backend(repo_root=REPO_ROOT, sim_mode="live_cli", sim_node="sim-host", sim_runner=fake_sim_runner)
    res = sim.sim_run_scenario("xarm-bottle-still", runspec="acceptance", seed=7)
    assert res.ok and res.run_id == "sim-test-0001"
    assert res.metrics.lateral_p90_mm == 0.44
    assert "--on" in recorded_argv[0] and "sim-host" in recorded_argv[0]


def test_mock_and_real_backend_rig_power_sleep_wake(tmp_path, monkeypatch):
    mock = MockBackend()
    assert mock.rig_power("status").status == "awake"
    mock.landed = False
    refused = mock.rig_power("sleep")
    assert not refused.ok and refused.status == "refused" and refused.exit_code == 3
    mock.landed = True
    slept = mock.rig_power("sleep")
    assert slept.ok and slept.status == "asleep" and slept.rig_asleep is True
    assert mock.live_state().rig_asleep is True and not mock.live_state().arm.ready_to_draw
    early, _ = mock.prepare_draw("lettering-top")
    assert early is not None and early.exit_code == 5
    woke = mock.rig_power("wake")
    assert woke.ok and woke.status == "awake" and woke.rig_asleep is False
    assert mock.live_state().arm.ready_to_draw is True

    marker = tmp_path / "rig-state.json"
    monkeypatch.setenv("TATBOT_RIG_STATE", str(marker))
    calls: list[list[str]] = []

    def fake_runner(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        if argv[-2:] == ["rig", "sleep"]:
            marker.write_text(json.dumps({"schema": "tatbot.rig-state/1", "state": "asleep"}))
            return CmdResult(0, json.dumps({"state": "asleep", "nodes": {"ros-node": {"host": "awake"}}, "notes": []}))
        if argv[-2:] == ["rig", "wake"]:
            marker.write_text(json.dumps({"schema": "tatbot.rig-state/1", "state": "awake"}))
            return CmdResult(0, json.dumps({"state": "awake", "nodes": {"ros-node": {"host": "awake"}}, "notes": []}))
        if argv[-2:] == ["rig", "status"]:
            return CmdResult(0, json.dumps({"state": "asleep", "nodes": {}, "notes": []}))
        if "status" in argv and "--json" in argv:
            return CmdResult(
                0,
                json.dumps(
                    {
                        "arm": "xarm",
                        "units": {"tatbot-ros.service": "active"},
                        "stack": {"safety": {"xarm": {"estop_ok": True, "landed": True, "latched": False}}},
                        "page": {"summary": {"measured": 5}},
                    }
                ),
            )
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=fake_runner)
    r_sleep = real.rig_power("sleep")
    assert r_sleep.ok and r_sleep.status == "asleep" and r_sleep.rig_asleep is True
    live_asleep = real.live_state(force_ros=True)
    assert live_asleep.rig_asleep is True and not live_asleep.arm.ready_to_draw
    assert any("asleep" in b for b in live_asleep.arm.blockers)
    r_wake = real.rig_power("wake")
    assert r_wake.ok and r_wake.status == "awake" and r_wake.rig_asleep is False
    live_awake = real.live_state(force_ros=True)
    assert live_awake.rig_asleep is False and live_awake.arm.ready_to_draw is True
