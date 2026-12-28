"""Unit tests for MockBackend, RealBackend (stubbed CLI), and Sim2Backend."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.real import DEPTH_HOLD, MARKER_RUN_OPTIONS, CmdResult, RealBackend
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


def test_palette_accepts_a_named_cap_past_the_second_of_each_size():
    """L3, M4 and S3–S10 are installed caps; a request that names only those is not refused as unparsed."""
    b = MockBackend()
    res = b.palette(assignments="black=L3 red=M4@6 green=S10", drop="S3")
    assert res.ok, res.message
    assert res.slots["L3"] == "true_black"
    assert res.slots["M4"] == "bright_red"
    assert res.levels_mm["M4"] == 6.0
    assert res.slots["S10"] == "bright_green"
    assert res.slots["S3"] == "absent"
    assert res.slots["L2"] == "true_black"

    refused = b.palette(assignments="black=L4 blue=M9 yellow=S11")
    assert not refused.ok and refused.exit_code == 2
    assert refused.slots["L3"] == "true_black"


def test_palette_refuses_a_bad_token_or_fill_instead_of_applying_the_rest():
    """A mistyped cap or fill must not update the other named caps and report success.

    ``station-inks`` refuses the whole ``--update`` when one token is unreadable. Skipping that
    token here used to load ``black=L2`` and ignore ``red=NOTACAP``, and ``red=M2@6mm`` used to
    fill M2 at the default depth.
    """
    mock = MockBackend()
    mixed = mock.palette(assignments="black=L3 red=NOTACAP")
    assert not mixed.ok and mixed.exit_code == 2
    assert "L3" not in mock.palette_slots
    assert mock.palette_slots["L2"] == "true_black"
    bad_fill = mock.palette(assignments="red=M2@6mm")
    assert not bad_fill.ok and bad_fill.exit_code == 2
    assert mock.palette_slots["M2"] == "bright_red"
    assert "M2" not in mock.palette_levels_mm
    for fill in ("nan", "inf", "-3", "0"):
        refused = mock.palette(assignments=f"red=M2@{fill}")
        assert not refused.ok and refused.exit_code == 2, fill
        assert "M2" not in mock.palette_levels_mm

    seen: list[list[str]] = []

    def runner(argv: list[str], _timeout: float) -> CmdResult:
        seen.append(argv)
        return CmdResult(0, "ok")

    real = RealBackend(repo_root=REPO_ROOT, runner=runner)
    dropped = real.palette(assignments="black=L2 red=NOTACAP")
    assert not dropped.ok and dropped.exit_code == 2
    assert not any("--update" in argv for argv in seen)
    unread = real.palette(assignments="red=M2@6mm")
    assert not unread.ok and unread.exit_code == 2
    assert not any("--update" in argv for argv in seen)


def test_real_preview_and_edit_fold_the_same_design_key_as_show(tmp_path: Path):
    """``designs show`` folds case and spaces; preview and edit used the raw string and missed the design."""
    demo = tmp_path / "demo" / "lettering-top"
    (demo / "jobs").mkdir(parents=True)
    (demo / "prepared").mkdir()
    (demo / "prepared" / "preview.svg").write_text("<svg/>")
    (demo / "input").mkdir()
    (demo / "input" / "source.png").write_bytes(b"\x89PNG")
    station = tmp_path / "designs" / "sun-2"
    (station / "jobs").mkdir(parents=True)
    (station / "prepared").mkdir()
    (station / "prepared" / "preview.svg").write_text("<svg/>")
    (station / "input").mkdir()
    (station / "input" / "source.png").write_bytes(b"\x89PNG")

    def runner(argv: list[str], _timeout: float) -> CmdResult:
        if "preview-skin" in argv:
            out = Path(argv[argv.index("--out") + 1])
            out.write_bytes(b"\x89PNG")
            return CmdResult(0, "ok")
        if "station-design" in argv[0]:
            made = tmp_path / "designs" / "sun-3"
            (made / "prepared").mkdir(parents=True)
            (made / "prepared" / "program.json").write_text("{}")
            (made / "prepared" / "summary.json").write_text(json.dumps({"minutes": 4}))
            return CmdResult(0, f"design: {made}\n")
        if "compile" in argv:
            out_dir = Path(argv[argv.index("-o") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "program.json").write_text("{}")
            return CmdResult(0, json.dumps({"est_s": 60.0, "strokes": 4, "dips": 0}))
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "lutin-3rl-bugpin"}))
        return CmdResult(0, "ok")

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=runner)
    shown = real.designs(action="show", design="Lettering Top")
    assert shown.ok and shown.shown is not None and shown.shown.name == "lettering-top"
    preview, raw = real.preview_on_skin("Lettering Top")
    assert preview.ok and raw is not None, preview.message
    edited_demo = real.edit_design("Lettering Top", "make it bigger")
    assert not edited_demo.ok and "cannot be edited" in edited_demo.message

    shown_sun = real.designs(action="show", design="Sun-2")
    assert shown_sun.ok and shown_sun.shown is not None and shown_sun.shown.name == "sun-2"
    preview_sun, sun_raw = real.preview_on_skin("Sun-2")
    assert preview_sun.ok and sun_raw is not None, preview_sun.message
    edited = real.edit_design("Sun-2", "make the rays longer")
    assert edited.ok and edited.design == "sun-3", edited.message


def test_resume_refuses_a_from_stroke_with_no_stroke_number(tmp_path: Path):
    """Approval said 'from beginning', then the real draw resumed from where it stopped."""
    mock = MockBackend()
    assert mock.execute_draw("lettering-top", in_air=True).ok
    mock.advance_draw(status="cancelled", ops_done=4)
    early, _, _plan = mock.prepare_draw(resume=True, from_stroke="beginning")
    assert early is not None and not early.ok and early.exit_code == 2
    refused = mock.execute_draw(resume=True, from_stroke="beginning")
    assert not refused.ok and refused.exit_code == 2
    assert mock.active_draw is not None and mock.active_draw.status == "cancelled"

    prog = tmp_path / "program.json"
    prog.write_text("{}")
    calls: list[list[str]] = []

    def runner(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "lutin-3rl-bugpin"}))
        if "station-progress" in argv[0]:
            return CmdResult(0, json.dumps({
                "verb": "draw", "run": "r-9", "status": "fail",
                "program": str(prog), "ops_done": 4,
            }))
        return CmdResult(0, "ok")

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=runner)
    early, _, plan = real.prepare_draw(resume=True, from_stroke="beginning")
    assert early is not None and not early.ok and early.exit_code == 2
    ran = real.execute_draw(resume=True, from_stroke="beginning", plan=plan)
    assert not ran.ok and ran.exit_code == 2
    assert not any("draw" in argv and "--resume" in argv for argv in calls)


def _station_inks_load(tmp_path: Path, *tokens: str) -> tuple[int, str, list[str]]:
    """Run the real ``station-inks`` and return its exit, stderr, and the ``palette load`` argv."""
    record = tmp_path / "calls.jsonl"
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir(parents=True)
    tatbot = fakebin / "tatbot"
    tatbot.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"open({str(record)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    tatbot.chmod(0o755)
    env = {**os.environ, "PATH": f"{fakebin}{os.pathsep}{os.environ.get('PATH', '')}", "TATBOT_REPO": str(REPO_ROOT)}
    script = REPO_ROOT / "station" / "bin" / "station-inks"
    res = subprocess.run([str(script), "--update", *tokens], capture_output=True, text=True, env=env)
    recorded = [json.loads(line) for line in record.read_text().splitlines()] if record.is_file() else []
    load = next((argv for argv in recorded if argv[:3] == ["ros", "palette", "load"]), [])
    return res.returncode, res.stderr, load


def test_real_palette_words_load_the_same_inks_as_station_inks(tmp_path):
    """Colour words and an empty cap must reach station-inks unchanged.

    Rewriting them first sends bright_green and bright_pink, which are not in config/inks.yaml, so
    station-inks rejects the update, and sends true_black where the same word records dynamic_black.
    The kiosk's ``none`` is the empty cap station-inks spells ``empty``; sent as ``none`` it is refused.
    """
    words = ["water=CUP", "black=L2", "red=M2@6", "white=M3", "blue=M4", "green=S1", "pink=S2", "empty=S3", "absent=S4"]
    direct_code, direct_err, direct_load = _station_inks_load(tmp_path / "direct", *words)
    assert direct_code == 0, direct_err

    seen: list[list[str]] = []

    def runner(argv: list[str], _timeout: float) -> CmdResult:
        seen.append(argv)
        return CmdResult(0, "ok")

    res = RealBackend(repo_root=REPO_ROOT, runner=runner).palette(
        assignments="water=CUP black=L2 red=M2@6 white=M3 blue=M4 green=S1 pink=S2 none=S3",
        drop="S4",
    )
    assert res.ok, res.message
    cmd = next(argv for argv in seen if "station-inks" in argv[0] and "--update" in argv)
    tokens = cmd[cmd.index("--update") + 1:]
    code, err, load = _station_inks_load(tmp_path / "kiosk", *tokens)
    assert code == 0, err
    assert load == direct_load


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
            return CmdResult(5, "drawing: NOT READY (1 failed)")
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
    early, summary, _plan = real.prepare_draw("lettering-top", in_air=True)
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
    bad_dip, _, _plan = real.prepare_draw("star-1", in_air=False, dry_dips="L1")
    assert bad_dip is not None and not bad_dip.ok and bad_dip.exit_code == 2
    ok_dip, dip_summary, _plan = real.prepare_draw("star-1", in_air=True, dry_dips="L1")
    assert ok_dip is None and "dry dips over L1" in dip_summary
    inks_yaml = (custom_dir / "prepared" / "dry-dips-l1" / "inks.yaml").read_text()
    assert "activation:" in inks_yaml and "slot: inkcap_large_1" in inks_yaml
    res_dip = real.execute_draw("star-1", in_air=True, dry_dips="L1")
    assert res_dip.ok
    assert any("--rehearse" in cmd and "--dry-dips" in cmd and "L1" in cmd for cmd in seen)

    # Resume preserves --rehearse when previous run was a rehearsal.
    progress_seq.append(
        {"verb": "draw", "run": "r-2", "status": "stopped", "rehearse": True, "program": prog, "ops_done": 3}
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
    early, _, _plan = mock.prepare_draw("lettering-top")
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


def test_constellation_runs_the_cli_for_the_kiosk_site_and_relays_what_it_asks(tmp_path):
    mock = MockBackend()
    assert mock.constellation("measure").status == "refused"
    assert mock.constellation("enroll").patches == [[197, 199, 270, 274], [198, 273]]
    assert mock.constellation("measure").clear_mm == 138.0 and mock.constellation("status").status == "kept"
    assert mock.constellation("forget").status == "forgotten" and mock.constellation("status").status == "not_enrolled"

    calls: list[list[str]] = []
    said = "[constellation] ssh ros-node python3 -m tatbot_cli.ros_constellation enroll --site forearm:left\n"
    record = {"patches": [[197, 199, 270, 274], [198, 273]], "ends": [197, 198], "span_mm": 176.2,
              "strays": [421, 422, 423, 426], "measured": {"clear_mm": 138.4}}
    replies = {
        "enroll": CmdResult(0, said + json.dumps({"ok": True, "action": "enroll", "site": "forearm:left",
                                                  "record": record})),
        "measure": CmdResult(3, said + "tatbot ros constellation: stickers 198 moved up to 4.1 mm while measuring: "
                                       "keep the limb still and measure again\n"),
        "status": CmdResult(0, json.dumps({"ok": True, "action": "status", "in_view": [197, 199, 270],
                                           "sites": {"forearm:left": {"patches": record["patches"],
                                                                      "measured_utc": "2026-12-16T18:40:00Z",
                                                                      "clear_mm": 138.4}}})),
    }

    def fake_runner(argv: list[str], timeout: float) -> CmdResult:
        calls.append(argv)
        assert timeout >= 60.0
        return replies[argv[3]]

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=fake_runner)
    unsited = real.constellation("enroll")
    assert not unsited.ok and unsited.exit_code == 2 and not calls   # no body site chosen: nothing runs
    (tmp_path / "kiosk-site.json").write_text(json.dumps({"schema": "tatbot.kiosk-site/1", "site_id": "forearm:left",
                                                          "site_auto": True}))
    enrolled = real.constellation("enroll")
    kept = json.loads((tmp_path / "kiosk-constellation.json").read_text())   # the 3D view's enrolled stickers
    assert kept["site"] == "forearm:left" and kept["ids"] == [197, 198, 199, 270, 273, 274] and kept["ends"] == [197, 198]
    assert calls[-1][1:] == ["ros", "constellation", "enroll", "--json", "--site", "forearm:left"]
    assert enrolled.ok and enrolled.status == "enrolled" and enrolled.patches == record["patches"]
    assert "176.2 mm apart; 4 other stickers in view stayed put" in enrolled.message
    moved = real.constellation("measure")
    assert not moved.ok and moved.status == "refused" and moved.exit_code == 3
    assert moved.message.startswith("stickers 198 moved up to 4.1 mm") and "measure again" in moved.message
    status = real.constellation("status")
    assert status.status == "kept" and status.clear_mm == 138.4
    assert "In view now: patch 1 3 of 4, patch 2 0 of 2." in status.message


def test_mock_edits_inherit_the_selected_parent_size():
    mock = MockBackend()
    original = mock.make_design("fox", size_mm=30)
    mock.make_design("other", size_mm=45)
    edit = mock.edit_design(original.design, "bushy tail")
    assert edit.size_mm == 30
    larger = mock.edit_design(edit.design, "add a star", size_mm=52)
    assert mock.edit_design(larger.design, "remove star").size_mm == 52


def test_mock_edit_design_decompose_and_preview_on_skin():
    mock = MockBackend()
    made = mock.make_design("swallow carrying a rose", size_mm=40, colour=True, decompose=True)
    assert made.ok and made.design is not None
    edited = mock.edit_design(made.design, "replace rose with lightning bolt")
    assert edited.ok and edited.design is not None and edited.design != made.design
    refused = mock.edit_design("lettering-top", "make it bigger")
    assert not refused.ok and "cannot be edited" in refused.message
    meta, raw = mock.preview_on_skin(edited.design, placement="inner forearm", width_mm=50)
    assert meta.ok and meta.advisory_only is True and raw is not None and raw.startswith(b"\x89PNG")


def test_real_backend_names_the_kiosk_on_the_rig(tmp_path, monkeypatch):
    """One session has the rig at a time (`tatbot ros turn`). The kiosk's commands carry its name, so a
    visitor's drawing holds the arm between its runs like any session's; a name its launcher set stands."""
    backend = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path)
    monkeypatch.delenv("TATBOT_RIG_TURN", raising=False)
    assert backend._cmd_env()["TATBOT_RIG_TURN"] == "kiosk"
    monkeypatch.setenv("TATBOT_RIG_TURN", "kiosk-booth-2")
    assert backend._cmd_env()["TATBOT_RIG_TURN"] == "kiosk-booth-2"


def test_an_unreachable_robot_is_not_ready_to_draw(tmp_path: Path):
    arm = MockBackend(disruptions=DisruptionConfig(hardware_unreachable=True)).live_state().arm
    assert not arm.ready_to_draw and "unreachable" in arm.blockers[0]

    def ros_silent(argv: list[str], _timeout: float) -> CmdResult:
        if "status" in argv and "--json" in argv:
            return CmdResult(5, "", "ros node did not respond")
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=ros_silent)
    arm = real.live_state(force_ros=True).arm
    assert not arm.ready_to_draw and "ros node did not respond" in arm.blockers[0]


def test_mock_faults_the_harder_cases_need():
    mock = MockBackend(disruptions=DisruptionConfig(draw_fails_with="the page was lost"))
    assert mock.execute_draw("lettering-top").ok
    draw = mock.task_status().draw
    assert draw is not None and draw.status == "failed" and draw.error == "the page was lost" and mock.landed

    down = MockBackend(disruptions=DisruptionConfig(design_error="no internet"))
    assert not down.make_design("fox").ok and not down.station_designs

    cups = MockBackend()
    for bad in ("water=M1", "black=CUP"):
        refused = cups.palette(bad)
        assert not refused.ok and "rinse cup" in refused.message and refused.slots == cups.palette_slots
    assert cups.palette("water=CUP absent=M2").ok and cups.palette_slots["M2"] == "absent"


def test_tool_aware_marker_and_ultrasound_guards(tmp_path: Path):
    marker_mock = MockBackend(
        fitted_tool="uv-paint-stick",
        palette_slots={"L2": "absent", "M2": "absent", "CUP": "absent"},
    )
    st = marker_mock.live_state()
    assert st.fitted_tool == "uv-paint-stick" and st.fitted_tool_kind == "marker"
    colour_refused = marker_mock.make_design("rose", size_mm=40, colour=True)
    assert not colour_refused.ok and colour_refused.exit_code == 2 and "marker" in colour_refused.message
    quick = marker_mock.make_design("lightning bolt", size_mm=35, colour=False)
    assert quick.ok and quick.design is not None and not quick.missing_inks
    early, _, _plan = marker_mock.prepare_draw(quick.design)
    assert early is None

    probe_mock = MockBackend(fitted_tool="eagleview-dual-linear")
    assert probe_mock.live_state().fitted_tool_kind == "ultrasound_probe"
    refused_draw, _, _plan = probe_mock.prepare_draw("lettering-top")
    assert refused_draw is not None and not refused_draw.ok and refused_draw.status == "refused"

    calls: list[list[str]] = []

    def stub_runner(tool_id: str):
        def _run(argv: list[str], _timeout: float) -> CmdResult:
            calls.append(argv)
            if "cartridge" in argv:
                return CmdResult(0, json.dumps({"ok": True, "tool_id": tool_id}))
            if argv[-2:] == ["status", "--json"]:
                return CmdResult(0, json.dumps({"arm": "xarm", "units": {"tatbot-ros.service": "active"}}))
            return CmdResult(0, json.dumps({"status": "no_run"}))
        return _run

    real_marker = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=stub_runner("uv-paint-stick"))
    live = real_marker.live_state(force_ros=True)
    assert live.fitted_tool == "uv-paint-stick" and live.fitted_tool_kind == "marker"
    res = real_marker.make_design("rose", colour=True)
    assert not res.ok and res.exit_code == 2 and "marker" in res.message
    assert not any("station-design" in cmd[0] for cmd in calls)

    real_probe = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=stub_runner("eagleview-dual-linear"))
    assert real_probe.live_state(force_ros=True).fitted_tool_kind == "ultrasound_probe"
    probe_refused, _, _plan = real_probe.prepare_draw("lettering-top")
    assert probe_refused is not None and not probe_refused.ok and probe_refused.status == "refused"


def test_a_fitted_marker_draws_with_the_forearm_run_options(tmp_path: Path):
    design = tmp_path / "designs" / "bolt-1"
    (design / "prepared").mkdir(parents=True)
    program = design / "prepared" / "program.json"
    program.write_text(json.dumps({"resources": [{"tool": {"id": "kasimir-felt-marker"}}]}))
    (design / "prepared" / "summary.json").write_text(json.dumps({"minutes": 3}))
    calls: list[list[str]] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "kasimir-felt-marker"}))
        if "station-progress" in argv[0] and argv[-1] == "draw":
            return CmdResult(0, json.dumps({"verb": "draw", "run": "r-1", "status": "stopped", "program": str(program),
                                            "ops_done": 3}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    assert real.execute_draw("bolt-1").ok
    draw = next(cmd for cmd in calls if cmd[1:3] == ["ros", "draw"])
    assert all(option in draw for option in (*MARKER_RUN_OPTIONS, DEPTH_HOLD))
    assert not any(arg.startswith("--trim-mm") for arg in draw)

    calls.clear()
    assert real.execute_draw("bolt-1", in_air=True).ok
    rehearsal = next(cmd for cmd in calls if cmd[1:3] == ["ros", "draw"])
    assert "--rehearse" in rehearsal and "--pace=balanced" in rehearsal
    assert DEPTH_HOLD not in rehearsal and not any(arg.startswith("--trim-mm") for arg in rehearsal)

    calls.clear()
    assert real.execute_draw(resume=True).ok
    resume = next(cmd for cmd in calls if "--resume" in cmd)
    assert "--no-inspect" in resume and "--pace=balanced" not in resume and "--ends=fly" not in resume
    assert DEPTH_HOLD not in resume and not any(arg.startswith("--trim-mm") for arg in resume)


def test_a_tattoo_cartridge_draws_without_the_marker_options(tmp_path: Path):
    design = tmp_path / "designs" / "bolt-1"
    (design / "prepared").mkdir(parents=True)
    (design / "prepared" / "program.json").write_text(json.dumps({"resources": [{"tool": {"id": "lutin-3rl-bugpin"}}]}))
    (design / "prepared" / "summary.json").write_text(json.dumps({"minutes": 3}))
    calls: list[list[str]] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "lutin-3rl-bugpin"}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    assert real.execute_draw("bolt-1").ok
    draw = next(cmd for cmd in calls if cmd[1:3] == ["ros", "draw"])
    assert not any(option in draw for option in MARKER_RUN_OPTIONS)
    assert not any(arg.startswith("--trim-mm") for arg in draw)
    assert DEPTH_HOLD in draw


def test_an_ultrasound_probe_refuses_a_draw_with_a_result(tmp_path: Path):
    def run(argv: list[str], _timeout: float) -> CmdResult:
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "eagleview-dual-linear"}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    refused = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run).execute_draw("bolt-1")
    assert not refused.ok and refused.status == "refused" and "ultrasound" in refused.message


def test_commands_run_outside_the_daemons_own_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    venv = tmp_path / "venv"
    monkeypatch.setenv("VIRTUAL_ENV", str(venv))
    monkeypatch.setenv("PATH", f"{venv / 'bin'}:/usr/local/bin:/usr/bin")
    env = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path)._cmd_env()
    path = env["PATH"].split(":")
    assert "VIRTUAL_ENV" not in env
    assert str(venv / "bin") not in path
    assert path[0] == str(tmp_path / "bin") and path[-2:] == ["/usr/local/bin", "/usr/bin"]


def _station_design_runner(tmp_path: Path, calls: list[list[str]], *, fail: bool = False):
    """A runner whose station-design makes a design folder per call, as the station's does, and whose compile works."""
    import threading

    lock = threading.Lock()
    made: list[Path] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        with lock:
            calls.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "kasimir-felt-marker"}))
        if argv[0].endswith("station-design"):
            if fail:
                return CmdResult(1, "", "ModuleNotFoundError: No module named 'PIL'")
            with lock:
                d = tmp_path / "designs" / ("20261216-154110-sun" + (f"-{len(made) + 1}" if made else ""))
                made.append(d)
            (d / "acq").mkdir(parents=True)
            (d / "acq" / "artwork.json").write_text("{}")
            (d / "job.json").write_text(json.dumps({"size_mm": [35]}))
            return CmdResult(0, f"design: {d}\n")
        if "compile" in argv:
            out = Path(argv[argv.index("-o") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "program.json").write_text(json.dumps({"resources": [{"tool": {"id": "kasimir-felt-marker"}}]}))
            return CmdResult(0, json.dumps({"est_s": 300.0, "strokes": 20, "dips": 0}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    return run


def test_a_new_design_comes_as_two_options_to_pick_from(tmp_path: Path):
    calls: list[list[str]] = []
    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=_station_design_runner(tmp_path, calls))
    res = real.make_design("sun", size_mm=35)
    assert res.ok and res.options == ["20261216-154110-sun", "20261216-154110-sun-2"] and res.design == res.options[0]
    assert "option 2: 20261216-154110-sun-2" in res.message
    assert sum(1 for cmd in calls if cmd[0].endswith("station-design")) == 2
    assert not any(cmd[0].endswith("station-preview") for cmd in calls)   # nothing on the viewer until one is picked
    assert all((tmp_path / "designs" / name / "prepared" / "program.json").is_file() for name in res.options)


def test_design_options_that_all_fail_say_why(tmp_path: Path):
    calls: list[list[str]] = []
    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=_station_design_runner(tmp_path, calls, fail=True))
    res = real.make_design("sun")
    assert not res.ok and not res.options and "PIL" in res.message


def test_the_page_gets_the_options_of_the_newest_design():
    from tatbot_mcp.ui.session import _extract_preview_options

    made = {"tool": "make_design", "result": {"ok": True, "design": "a", "options": ["a", "a-2"]}}
    single = {"tool": "make_design", "result": {"ok": True, "design": "b", "options": []}}
    assert _extract_preview_options([made]) == ["a", "a-2"]
    assert _extract_preview_options([made, single]) == []
    assert _extract_preview_options([{"tool": "draw", "result": {"ok": True}}]) == []


def test_a_stale_arm_status_is_served_at_once_and_refreshed_behind(tmp_path: Path):
    import threading

    gate = threading.Semaphore(0)               # a background reading waits here until the test lets it through
    reads: list[int] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        if argv[1:3] == ["ros", "status"]:
            if threading.current_thread().name == "ros-status":
                gate.acquire(timeout=5)
            reads.append(len(reads) + 1)
            return CmdResult(0, json.dumps({"arm": "xarm", "read": reads[-1]}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run, ros_status_ttl_s=0.0)
    assert real._ros_status_json()[0]["read"] == 1          # the first reading waits for it
    assert real._ros_status_json()[0]["read"] == 1          # stale: served at once, a refresh started behind
    assert real._ros_status_json()[0]["read"] == 1          # one refresh at a time
    gate.release()
    real._ros_refresh.join(timeout=5)
    assert reads == [1, 2] and real._ros_cache["read"] == 2
    assert real._ros_status_json(force=True)[0]["read"] == 3   # forced: waits for a reading of its own


def test_the_polled_state_never_waits_to_hear_which_tool_is_fitted_again(tmp_path: Path):
    """Asking the arm's computer takes 4 s. The poll that asked again every 15 s took 11 s in all, the page server gave
    up at 10, and the kiosk flashed OFFLINE (2026-12-27). What prepares a drawing still waits for a new reading."""
    import threading

    gate, reads = threading.Semaphore(0), []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        if argv[1:3] == ["ros", "status"]:
            return CmdResult(0, json.dumps({"arm": "xarm"}))
        if "cartridge" in argv:
            if reads and threading.current_thread().name == "fitted-tool":
                gate.acquire(timeout=5)
            reads.append(f"tool-{len(reads) + 1}")
            return CmdResult(0, json.dumps({"tool_id": reads[-1]}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run, ros_status_ttl_s=0.0)
    assert real.live_state().fitted_tool == "tool-1"     # the first waits for it
    assert real.live_state().fitted_tool == "tool-1"     # old: shown while the next is read behind it
    assert reads == ["tool-1"]
    gate.release()
    real._tool_refresh.join(timeout=5)
    assert real._tool_cache == "tool-2"
    assert real._fitted_tool_id() == "tool-3"            # a drawing's preparation reads anew
    assert real.live_state(force_ros=True).fitted_tool == "tool-4"


def test_a_tool_read_before_it_was_changed_is_not_kept(tmp_path: Path):
    import threading

    release = threading.Event()

    def run(argv: list[str], _timeout: float) -> CmdResult:
        if threading.current_thread().name == "fitted-tool":
            release.wait(5)
            return CmdResult(0, json.dumps({"tool_id": "before"}))
        return CmdResult(0, json.dumps({"tool_id": "now"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run, ros_status_ttl_s=60.0)
    real._refresh_fitted_tool_soon()
    real._invalidate_ros_cache()                         # the tool was changed meanwhile
    assert real._read_fitted_tool() == "now"
    release.set()
    real._tool_refresh.join(timeout=5)
    assert real._fitted_tool_id() == "now"


def test_a_reading_from_before_an_invalidation_is_not_kept(tmp_path: Path):
    import threading

    release = threading.Event()

    def run(argv: list[str], _timeout: float) -> CmdResult:
        if argv[1:3] == ["ros", "status"]:
            behind = threading.current_thread().name == "ros-status"
            if behind:
                release.wait(5)                 # the background refresh is still on its way when the draw starts
            return CmdResult(0, json.dumps({"arm": "xarm", "read": "behind" if behind else "now"}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run, ros_status_ttl_s=0.0)
    real._ros_status_json()                     # the first reading
    real._ros_status_json()                     # stale: a refresh starts behind
    real._invalidate_ros_cache()                # a draw started meanwhile
    assert real._ros_status_json()[0]["read"] == "now"
    release.set()
    real._ros_refresh.join(timeout=5)
    assert real._ros_cache["read"] == "now"     # the refresh from before the draw came back and was dropped


def test_a_draw_the_stack_refused_says_why():
    from tatbot_mcp.backends.real import _task_from_progress

    refused = {"run": "r-1", "status": "fail", "error": None, "ops": 11, "ops_done": 0,
               "ended": "error: constellation placement refused: stroke s0001 overlaps fiducial sticker 199 (...)"}
    snap = _task_from_progress("draw", refused)
    assert snap.status == "failed" and snap.error.startswith("constellation placement refused: stroke s0001")
    assert _task_from_progress("draw", {**refused, "ended": "cancelled"}).error is None
    assert _task_from_progress("draw", {**refused, "status": "ok", "ended": "ok"}).error is None


def test_the_failed_event_carries_the_cause(tmp_path: Path):
    progress = [{"verb": "draw", "run": "r-1", "status": "running", "ops": 11},
                {"verb": "draw", "run": "r-1", "status": "fail", "ops": 11, "error": None,
                 "ended": "error: constellation placement refused: stroke s0001 overlaps fiducial sticker 199"}]

    def run(argv: list[str], _timeout: float) -> CmdResult:
        if "station-progress" in argv[0] and argv[-1] == "draw":
            return CmdResult(0, json.dumps(progress[0] if len(progress) > 1 else progress[-1]))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    real.task_status()
    progress.pop(0)
    events = real.task_status().events
    assert events and events[-1].kind == "task_failed"
    assert "overlaps fiducial sticker 199" in events[-1].message


def test_a_design_is_compiled_for_the_kiosks_body_site(tmp_path: Path):
    (tmp_path / "kiosk-site.json").write_text(json.dumps({"schema": "tatbot.kiosk-site/1", "site_id": "forearm:left",
                                                          "site_auto": True}))
    design = tmp_path / "designs" / "20261216-165755-sun-2"
    (design / "acq").mkdir(parents=True)
    (design / "acq" / "artwork.json").write_text("{}")
    (design / "job.json").write_text(json.dumps({"size_mm": [35]}))
    (design / "prepared").mkdir()
    (design / "prepared" / "program.json").write_text(json.dumps({"resources": [{"tool": {"id": "kasimir-felt-marker"}}]}))
    (design / "prepared" / "summary.json").write_text(json.dumps({"minutes": 5}))   # compiled before, for no site
    calls: list[list[str]] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "kasimir-felt-marker"}))
        if "compile" in argv:
            out, site = Path(argv[argv.index("-o") + 1]), argv[argv.index("--site") + 1]
            (out / "program.json").write_text(json.dumps({"resources": [{"tool": {"id": "kasimir-felt-marker"}}],
                                                          "placement": {"site": site}}))
            return CmdResult(0, json.dumps({"est_s": 300.0, "strokes": 11, "dips": 0}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    program, _, _, err = real._compile_black_station_design(design)
    compiles = [cmd for cmd in calls if "compile" in cmd]
    assert not err and len(compiles) == 1 and compiles[0][compiles[0].index("--site") + 1] == "forearm:left"
    calls.clear()
    real._compile_black_station_design(design)          # compiled for this site already: reused
    assert not any("compile" in cmd for cmd in calls)


def test_resuming_a_run_that_drew_nothing_starts_its_design_again(tmp_path: Path):
    design = tmp_path / "designs" / "20261216-165755-sun-2"
    (design / "prepared").mkdir(parents=True)
    program = design / "prepared" / "program.json"
    program.write_text(json.dumps({"resources": [{"tool": {"id": "kasimir-felt-marker"}}]}))
    (design / "prepared" / "summary.json").write_text(json.dumps({"minutes": 5}))
    progress = {"verb": "draw", "run": "r-1", "status": "fail", "ops": 11, "ops_done": 0, "program": str(program),
                "ended": "error: constellation placement refused: stroke s0001 overlaps fiducial sticker 199"}
    calls: list[list[str]] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "kasimir-felt-marker"}))
        if "station-progress" in argv[0] and argv[-1] == "draw":
            return CmdResult(0, json.dumps(progress))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    early, summary, _plan = real.prepare_draw(resume=True)
    assert early is None and "again from the start" in summary
    assert real.execute_draw(resume=True).ok
    draw = next(cmd for cmd in calls if cmd[1:3] == ["ros", "draw"])
    assert "--resume" not in draw and DEPTH_HOLD in draw            # a new run of the same design

    calls.clear()
    progress.update(ops_done=4, status="stopped", ended="stopped")
    assert real.execute_draw(resume=True).ok
    assert any("--resume" in cmd and "r-1" in cmd for cmd in calls)  # one that drew goes on where it stopped


def test_a_cleared_chat_leaves_the_last_visitors_drawing_behind(tmp_path: Path):
    from tatbot_mcp.ui.scene import VISITOR_STATE_FILE, save_visitor_reset

    program = tmp_path / "program.json"
    program.write_text("{}")
    progress = {"verb": "draw", "run": "20261216T180052Z-ros-330a", "status": "fail", "ops": 11, "ops_done": 0,
                "program": str(program), "ended": "error: stroke s0001 overlaps fiducial sticker 274"}

    def run(argv: list[str], _timeout: float) -> CmdResult:
        if "station-progress" in argv[0] and argv[-1] == "draw":
            return CmdResult(0, json.dumps(progress))
        if argv[1:3] == ["ros", "status"]:
            return CmdResult(0, json.dumps({"arm": "xarm"}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    assert real.live_state().active_draw is not None                       # before any clear: the visitor's own
    save_visitor_reset(tmp_path / VISITOR_STATE_FILE, now_unix_s=1797451260.0)   # cleared at 18:01 UTC, after it began
    assert real.live_state().active_draw is None
    assert real.task_status().draw is None                                 # the model reads this as well as live state
    refused, _, _plan = real.prepare_draw(resume=True)
    assert refused is not None and refused.exit_code == 2 and "before the chat was cleared" in refused.message
    progress.update(run="20261216T183000Z-ros-41aa", status="running")   # a drawing started since is this visitor's
    assert real.live_state().active_draw is not None


def test_approving_a_resume_after_the_chat_was_cleared_does_not_move_the_arm(tmp_path: Path):
    """A resume can be prepared, then the chat cleared while the operator confirms it. The arm must stay put:
    clearing the chat is what leaves the last visitor's drawing behind, including one that drew nothing and would
    otherwise start again."""
    from tatbot_mcp.ui.scene import VISITOR_STATE_FILE, save_visitor_reset

    design = tmp_path / "designs" / "20261216-165755-sun-2"
    (design / "prepared").mkdir(parents=True)
    program = design / "prepared" / "program.json"
    program.write_text(json.dumps({"resources": [{"tool": {"id": "kasimir-felt-marker"}}]}))
    (design / "prepared" / "summary.json").write_text(json.dumps({"minutes": 5}))
    progress = {"verb": "draw", "run": "20261216T180052Z-ros-330a", "status": "fail", "ops": 11, "ops_done": 0,
                "program": str(program), "ended": "error: stroke s0001 overlaps fiducial sticker 274"}
    calls: list[list[str]] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "kasimir-felt-marker"}))
        if "station-progress" in argv[0] and argv[-1] == "draw":
            return CmdResult(0, json.dumps(progress))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    early, summary, _plan = real.prepare_draw(resume=True)
    assert early is None and "again from the start" in summary
    calls.clear()
    save_visitor_reset(tmp_path / VISITOR_STATE_FILE, now_unix_s=1797451260.0)
    resumed = real.execute_draw(resume=True)
    assert not resumed.ok and resumed.exit_code == 2 and "before the chat was cleared" in resumed.message
    assert not any(cmd[1:3] == ["ros", "draw"] for cmd in calls)

    progress.update(ops_done=4, ended="stopped")
    calls.clear()
    resumed_mid = real.execute_draw(resume=True)
    assert not resumed_mid.ok and resumed_mid.exit_code == 2
    assert not any("--resume" in cmd for cmd in calls)


def test_a_depth_hold_the_kiosk_first_reads_is_announced_and_so_is_its_end(tmp_path: Path):
    """A drawing starts at its depth hold, so the first progress read is already held, and it later finishes
    straight from that hold. Both have to reach the kiosk: it said nothing for the whole run."""
    hold = ("depth hold at the start of s0001: touch, the pen at its stroke height, kasimir-felt-marker "
            "on the station keyboard")
    program = str(tmp_path / "program.json")
    progress = [
        {"verb": "draw", "run": "r-hold", "status": "running", "held": hold, "ops": 4, "ops_done": 0,
         "program": program},
        {"verb": "draw", "run": "r-hold", "status": "running", "held": hold, "ops": 4, "ops_done": 0,
         "program": program},
        {"verb": "draw", "run": "r-hold", "status": "ok", "ops": 4, "ops_done": 4, "program": program},
    ]

    def run(argv: list[str], _timeout: float) -> CmdResult:
        if "station-progress" in argv[0] and argv[-1] == "draw":
            return CmdResult(0, json.dumps(progress.pop(0)))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    first = real.task_status()
    assert [e.kind for e in first.events] == ["task_held"]
    assert hold in first.events[0].message
    quiet = real.task_status(events_since=first.event_cursor)
    assert quiet.events == []
    done = real.task_status(events_since=quiet.event_cursor)
    assert [e.kind for e in done.events] == ["task_finished"]
    assert done.draw is not None and done.draw.status == "completed"


def test_a_warm_up_reads_the_arm_once_for_the_first_visitor(tmp_path: Path):
    import threading

    gate = threading.Event()
    reads: list[int] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        if argv[1:3] == ["ros", "status"]:
            gate.wait(5)                                   # the arm node takes its time
            reads.append(len(reads) + 1)
            return CmdResult(0, json.dumps({"arm": "xarm", "read": reads[-1]}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    real.warm_up()
    threading.Timer(0.05, gate.set).start()
    assert real._ros_status_json()[0]["read"] == 1        # the first read takes the warm-up's reading
    assert reads == [1]


def test_a_draw_prepared_in_the_air_does_not_run_on_the_skin():
    """The operator approves the prepared call. Flipping in_air before execute must not touch the skin."""
    backend = MockBackend()
    early, summary, _plan = backend.prepare_draw("lettering-top", in_air=True)
    assert early is None and "in the air" in summary
    refused = backend.execute_draw("lettering-top", in_air=False)
    assert not refused.ok and refused.exit_code == 3 and backend.active_draw is None


def test_a_resume_prepared_for_one_drawing_does_not_run_another():
    """While approval waits, the drawing being resumed must not be swapped for a different one."""
    backend = MockBackend()
    assert backend.execute_draw("lettering-top", in_air=True).ok
    backend.advance_draw(status="cancelled", ops_done=4)
    early, summary, _plan = backend.prepare_draw(resume=True, from_stroke="s0003")
    assert early is None and "lettering-top" in summary and "s0003" in summary
    backend.active_draw.design = "lettering-bottom"
    refused = backend.execute_draw(resume=True, from_stroke="s0003")
    assert not refused.ok and refused.exit_code == 3
    assert backend.active_draw.status == "cancelled"
    assert not any(entry["action"] == "draw_resume" for entry in backend.action_log)


def test_a_prepared_draw_does_not_follow_a_body_site_changed_while_it_waited(tmp_path: Path):
    """Approval names one site. A kiosk site change before execute must not draw the other."""
    from tatbot_mcp.ui.scene import SITE_STATE_FILE, save_site_state

    design = tmp_path / "designs" / "bolt-1"
    (design / "prepared").mkdir(parents=True)
    program = design / "prepared" / "program.json"
    program.write_text(json.dumps({
        "resources": [{"tool": {"id": "lutin-3rl-bugpin"}}],
        "placement": {"site": "forearm:left"},
    }))
    (design / "prepared" / "summary.json").write_text(json.dumps({"minutes": 3}))
    save_site_state(tmp_path / SITE_STATE_FILE, "forearm:left", False)
    calls: list[list[str]] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "lutin-3rl-bugpin"}))
        if "compile" in argv:
            out = Path(argv[argv.index("-o") + 1])
            site = argv[argv.index("--site") + 1]
            out.mkdir(parents=True, exist_ok=True)
            (out / "program.json").write_text(json.dumps({
                "resources": [{"tool": {"id": "lutin-3rl-bugpin"}}],
                "placement": {"site": site},
            }))
            (out / "summary.json").write_text(json.dumps({"minutes": 3}))
            return CmdResult(0, json.dumps({"est_s": 180.0, "strokes": 4, "dips": 0}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    early, summary, _plan = real.prepare_draw("bolt-1")
    assert early is None and "bolt-1" in summary
    calls.clear()
    save_site_state(tmp_path / SITE_STATE_FILE, "thigh:right", False)
    refused = real.execute_draw("bolt-1")
    assert not refused.ok and refused.exit_code == 3
    assert not any(cmd[1:3] == ["ros", "draw"] for cmd in calls)


def test_real_backend_land_uses_single_arm_decide_grammar(tmp_path: Path):
    calls: list[list[str]] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        return CmdResult(code=0, stdout='{"accepted": true, "reason": "landed"}\n', stderr="")

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    res = real.execute_stop_or_land(land=True)
    assert res.ok and res.status == "landed"
    assert calls == [[str(REPO_ROOT / "scripts" / "tatbot"), "ros", "decide", "land"]]


def test_program_has_dips_recognizes_v2_op_field(tmp_path: Path):
    from tatbot_mcp.backends.real import _program_has_dips_if_needed

    program = tmp_path / "program.json"
    program.write_text(json.dumps({
        "schema": "tatbot-program/2",
        "ops": [{"op": "dip", "id": "d0001", "slot": "inkcap_large_1"}],
    }))
    assert _program_has_dips_if_needed(program, "L1") is True


def test_real_backend_without_station_dir_handles_active_site():
    real = RealBackend(repo_root=REPO_ROOT, station_dir=None)
    assert real._active_site_id() is None


