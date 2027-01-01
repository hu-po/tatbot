"""MockBackend and RealBackend (stubbed CLI): what a draw, a resume and a landing send to the arm."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tatbot_mcp.backend import STOP_PRESSED, held_words
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.real import DEPTH_HOLD, MARKER_RUN_OPTIONS, CmdResult, RealBackend

REPO_ROOT = Path(__file__).resolve().parents[3]


UP = json.dumps({"arm": "xarm", "units": {"session": "active"}, "stack": {"safety": {"xarm": {"estop_ok": True, "landed": True}}}})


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
        return CmdResult(0, UP if argv[1:3] == ["ros", "status"] else json.dumps({"status": "no_run"}))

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
        return CmdResult(0, UP if argv[1:3] == ["ros", "status"] else json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    assert real.execute_draw("bolt-1").ok
    draw = next(cmd for cmd in calls if cmd[1:3] == ["ros", "draw"])
    assert not any(option in draw for option in MARKER_RUN_OPTIONS)
    assert not any(arg.startswith("--trim-mm") for arg in draw)
    assert DEPTH_HOLD in draw


def test_a_design_made_with_the_probe_on_is_made_for_the_marker(tmp_path: Path):
    """It was compiled for the ultrasound probe, which has no stroke, and the visitor read that error (2026-12-31)."""
    calls: list[list[str]] = []

    def run(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "eagleview-dual-linear"}))
        if argv[0].endswith("station-design"):
            (tmp_path / "designs" / "star-1" / "acq").mkdir(parents=True, exist_ok=True)
            return CmdResult(0, f"design: {tmp_path / 'designs' / 'star-1'}\n")
        if "compile" in argv:
            out = Path(argv[argv.index("-o") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "program.json").write_text("{}")
            (out / "summary.json").write_text(json.dumps({"minutes": 3}))
            return CmdResult(0, json.dumps({"est_s": 180.0, "strokes": 4, "dips": 0}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    assert real.make_design("star", size_mm=25).ok
    traced = next(cmd for cmd in calls if cmd[0].endswith("station-design"))
    compiled = next(cmd for cmd in calls if "compile" in cmd)
    assert "--mark-mm" in traced and compiled[compiled.index("--ee-tool") + 1] == "kasimir-felt-marker"


def test_an_ultrasound_probe_refuses_a_draw_with_a_result(tmp_path: Path):
    def run(argv: list[str], _timeout: float) -> CmdResult:
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "eagleview-dual-linear"}))
        return CmdResult(0, UP if argv[1:3] == ["ros", "status"] else json.dumps({"status": "no_run"}))

    refused = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run).execute_draw("bolt-1")
    assert not refused.ok and refused.status == "refused" and "ultrasound" in refused.message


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
        return CmdResult(0, UP if argv[1:3] == ["ros", "status"] else json.dumps({"status": "no_run"}))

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


def test_a_change_of_tool_and_a_dip_are_no_strokes(tmp_path: Path):
    """2026-12-31: "1 of 7 strokes done" with only the tool put on, and the chat said that a stroke had been drawn. The
    session's words are read as the station reads them, then those of a run that goes on with an earlier one."""
    kinds = ("tool_change", "dip", "stroke", "stroke", "dip", "stroke", "stroke")
    program = tmp_path / "designs" / "smiley" / "prepared" / "program.json"
    program.parent.mkdir(parents=True)
    program.write_text(json.dumps({"ops": [{"op": kind, "id": f"{kind[0]}{k:04d}"} for k, kind in enumerate(kinds)]}))
    calls: list[list[str]] = []

    def stopped_run(name: str, *said: str, resumes: tuple[str, ...] = ()) -> None:
        run = tmp_path / "logs" / "ros-cli" / name
        run.mkdir(parents=True)
        (run / "meta.json").write_text(json.dumps({
            "status": "fail", "started_at": "2026-12-31T19:12:57Z", "ended_at": "2026-12-31T19:20:00Z", "exit_code": 1,
            "cmd": {"argv": ["ros", "draw", str(program), *resumes]}}))
        (run / "console.log").write_text("".join(f"19:13:01 {line}\n" for line in (*said, "[xarm] run_end  xarm: cancelled")))

    def run(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "lutin-3rl-bugpin"}))
        if argv[0].endswith("station-progress") and argv[1] == "draw":
            env = {**os.environ, "PATH": "/usr/bin:/bin", "TATBOT_LOG_ROOT": str(tmp_path / "logs")}   # no installed tatbot
            read = subprocess.run([sys.executable, *argv], env=env, capture_output=True, text=True, check=True)
            return CmdResult(0, read.stdout)
        return CmdResult(0, UP if argv[1:3] == ["ros", "status"] else json.dumps({"status": "no_run"}))

    def progress() -> tuple:
        task = real.live_state().active_draw
        return task and (task.step, task.ops_done, task.ops_total)

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    stopped_run("20261231T191257Z-station-a", "[-] run_start  r-1 7 ops, 0 of 4 strokes done, arms ['xarm'] motion.yaml 7a46",
                "[xarm] op_done t0000 0 of 4 strokes done", "[xarm] op_done d0001 0 of 4 strokes done")
    assert progress() == ("0 of 4 strokes done", 0, 4)
    assert "the last run drew nothing" in real.prepare_draw(resume=True)[1]

    stopped_run("20261231T192157Z-station-b", "[-] run_start  r-1 7 ops, 2 of 4 strokes done, arms ['xarm'] motion.yaml 7a46",
                "[xarm] op_done d0004 2 of 4 strokes done", "[xarm] op_done s0005 3 of 4 strokes done",
                resumes=("--resume", "20261231T191257Z-station-a"))
    assert progress() == ("3 of 4 strokes done", 3, 4)
    assert "from stroke 4 of 4" in real.prepare_draw(resume=True, from_stroke="4")[1]
    calls.clear()
    assert real.execute_draw(resume=True, from_stroke="4").ok
    [resume] = [argv for argv in calls if "--resume" in argv]
    assert resume[-2:] == ["--from-op", "s0006"]
    assert not real.execute_draw(resume=True, from_stroke="7").ok


def test_a_draw_prepared_in_the_air_does_not_run_on_the_skin():
    """The operator approves the prepared call. Flipping in_air before execute must not touch the skin."""
    backend = MockBackend()
    early, summary, _plan = backend.prepare_draw("lettering-top", in_air=True)
    assert early is None and "in the air" in summary
    refused = backend.execute_draw("lettering-top", in_air=False)
    assert not refused.ok and refused.exit_code == 3 and backend.active_draw is None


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
        return CmdResult(0, UP if argv[1:3] == ["ros", "status"] else json.dumps({"status": "no_run"}))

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


def test_a_drawing_asked_for_with_the_arms_software_off_starts_it_first(tmp_path: Path):
    """A scan did, and a drawing answered "no server (is the stack up?)"."""
    prepared = tmp_path / "designs" / "bolt-1" / "prepared"
    prepared.mkdir(parents=True)
    (prepared / "program.json").write_text(json.dumps({"resources": [{"tool": {"id": "kasimir-felt-marker"}}]}))
    (prepared / "summary.json").write_text(json.dumps({"minutes": 3}))
    calls: list[list[str]] = []
    pressed = False

    def run(argv: list[str], _timeout: float) -> CmdResult:
        calls.append(argv[1:3])
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "kasimir-felt-marker"}))
        if argv[1:3] == ["ros", "up"] and pressed:
            return CmdResult(3, "", f"tatbot ros up: {STOP_PRESSED}")
        if argv[1:3] == ["ros", "status"]:
            return CmdResult(0, UP if ["ros", "up"] in calls and not pressed else json.dumps({"units": {"session": "inactive"}}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run, cancel_poll_s=0.01)
    assert real.execute_draw("bolt-1").ok
    assert calls.count(["ros", "up"]) == 1 and calls.index(["ros", "up"]) < calls.index(["ros", "draw"])

    calls.clear()
    pressed, real = True, RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run, cancel_poll_s=0.01)
    refused = real.execute_draw("bolt-1")
    assert not refused.ok and "ask for the drawing again" in refused.message and ["ros", "draw"] not in calls


def test_a_drawing_that_waits_says_why_and_what_to_press():
    """2026-12-31: "The draw is HELD: the page: it has not lain still for 60 s." and no more."""
    for log, why, todo in (
        ("the page: it has not lain still for 60 s", "does not lie still", "hold Continue on the screen"),
        ("the page: no camera has seen two of its stickers for 60 s", "do not see the stickers", "hold Continue on the screen"),
        ("waiting for the sheet: the overhead camera sees none of its stickers", "does not see all", "goes on by itself"),
        ("latched: stall", "could not push past", "then press STOP"),
        ("the page was set up 5 times and s0003 did not begin, the last time because the sheet sank 6.1 mm since it was "
         "touched (limit 5.0 mm) before s0003. See to that, then continue", "the skin moved", "hold Continue on the screen"),
        ("latched: estop", "the emergency stop was pressed", "before the button is released"),
    ):
        said = held_words(log)
        assert why in said and todo in said and "page" not in said and "latched" not in said and "sheet" not in said
