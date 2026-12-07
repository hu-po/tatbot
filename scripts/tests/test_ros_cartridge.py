"""`tatbot ros cartridge` and `calib apply`'s tip on the ROS owner: fitting writes the owner's record, never git's
workspace; a fresh cartridge's status names what it still needs measured; an adoption moves the fitted cartridge's tip
and makes it measured; a tool or tip the description cannot carry is refused before anything is written."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cartridge_fit
import pytest
import tool_spec
from tatbot_cli import ros_cartridge

REPO = Path(__file__).resolve().parents[2]
TOOL = tool_spec.parse_simple_yaml((REPO / "config" / "workspace.yaml").read_text())["xarm"]["tool_id"]   # the seed's
OTHER = next(name for name in ("lutin-5rl-mast", "lutin-3rl-bugpin") if name != TOOL)


@pytest.fixture
def owner(tmp_path, monkeypatch, capsys):
    """A ROS owner's layout (repo/ and calib/ side by side) and its module's JSON line per call."""
    repo = tmp_path / "repo"
    (repo / "config").mkdir(parents=True)
    shutil.copy(REPO / "config" / "workspace.yaml", repo / "config" / "workspace.yaml")
    shutil.copytree(REPO / "config" / "tools", repo / "config" / "tools")
    monkeypatch.setenv("TATBOT_REPO", str(repo))
    monkeypatch.setattr(ros_cartridge, "CALIB_RUNS", tmp_path / "ros-calib")

    def call(*argv):
        assert ros_cartridge.main(list(argv)) == 0
        return json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    call.repo = repo
    return call


def gauge(repo: Path, role: str, tool: str, utc: str) -> None:
    name = f"wrist-gauge-xarm-{role}.json"
    (cartridge_fit.calib_dir(repo) / name).write_text(json.dumps({"measured_with": tool, "utc": utc}))


def test_fitting_writes_the_owners_record_and_names_what_a_fresh_cartridge_needs(owner):
    git = (owner.repo / "config" / "workspace.yaml").read_text()
    before = owner("status")
    assert before["tool_id"] == TOOL and before["record"] is None and before["tip"]["state"] == "carried"
    report = owner("fit", OTHER, "--instance", "box 2")
    assert (owner.repo / "config" / "workspace.yaml").read_text() == git
    assert report["tool_id"] == OTHER and report["instance"] == "box 2" and report["tip"]["state"] == "nominal"
    assert tool_spec.active_tool_id(owner.repo, "xarm") == OTHER
    assert any("calib sweep" in step for step in report["next"])
    gauge(owner.repo, "wrist_2", OTHER, "2000-01-01T00:00:00Z")
    gauge(owner.repo, "wrist_1", TOOL, "2999-01-01T00:00:00Z")
    stale = owner("status")
    assert not stale["gauges"]["wrist_2"]["current"], "measured before this cartridge was fitted"
    assert not stale["gauges"]["wrist_1"]["current"], "measured with another cartridge"
    assert sum("calib wristcam" in step for step in stale["next"]) == 2
    assert {role for role in ("wrist_1", "wrist_2") if any(f"--camera {role}" in step for step in stale["next"])} == \
        {"wrist_1", "wrist_2"}


def test_an_adoption_moves_the_fitted_cartridges_tip_and_makes_it_measured(owner):
    owner("fit", TOOL, "--instance", "fresh")
    section = tool_spec.read_workspace(owner.repo)["xarm"]
    tip0 = [section[f"pen_tip_offset_{axis}"] for axis in "xyz"]
    run = owner.repo.parent / "ros-calib" / "20991231T000000Z-node-abcd"
    run.mkdir(parents=True)
    run.joinpath("candidate.json").write_text(json.dumps({
        "arm": "xarm", "tool": TOOL, "run_id": run.name, "utc": "2999-01-01T00:00:00Z", "contacts": 20,
        "tip0_m": tip0, "fit": {"tip_m": [tip0[0] + 0.001, tip0[1] - 0.0005, tip0[2] + 0.002], "rms_m": {"a": 1e-4},
                                "length_measured": True}}))
    report = owner("adopt", "--run", run.name, "--across-only")
    assert report["moved_mm"] == [1.0, -0.5, 0.0] and report["tip"]["state"] == "measured"
    assert tool_spec.read_workspace(owner.repo)["xarm"]["mechanical_contact_session"] == run.name


def test_adopting_the_adopted_run_again_writes_nothing_and_says_so(owner):
    """The second `calib apply` of a run finds its tip installed: the record is not rewritten, no copy is kept beside
    it, and the report says nothing changed (so the CLI leaves the running stack alone)."""
    owner("fit", TOOL)
    section = tool_spec.read_workspace(owner.repo)["xarm"]
    tip0 = [section[f"pen_tip_offset_{axis}"] for axis in "xyz"]
    run = owner.repo.parent / "ros-calib" / "20991231T000000Z-node-abcd"
    run.mkdir(parents=True)
    run.joinpath("candidate.json").write_text(json.dumps({
        "arm": "xarm", "tool": TOOL, "run_id": run.name, "utc": "2999-01-01T00:00:00Z", "contacts": 20,
        "tip0_m": tip0, "fit": {"tip_m": [tip0[0] + 0.001, tip0[1] - 0.0005, tip0[2] + 0.002], "rms_m": {"a": 1e-4},
                                "length_measured": True}}))
    first = owner("adopt", "--run", run.name)
    assert first["moved_mm"] == [1.0, -0.5, 2.0] and first["changed"]
    calib = cartridge_fit.calib_dir(owner.repo)
    files = {path.name: path.read_text() for path in calib.iterdir()}
    again = owner("adopt", "--run", run.name)
    assert again["moved_mm"] == [0.0, 0.0, 0.0] and not again["changed"] and again["adopted"] == run.name
    assert again["tip"] == first["tip"]
    assert {path.name: path.read_text() for path in calib.iterdir()} == files


def test_wrist_gauges_follow_an_adopted_tip_only_when_asked_and_say_why_when_they_cannot(owner):
    """`calib apply` reports how each wrist gauge would follow the tip and leaves the files; --derive-gauges moves
    them, keeping the measured one beside it. A gauge of another cartridge that records no tip is not derived."""
    owner("fit", TOOL)
    section = tool_spec.read_workspace(owner.repo)["xarm"]
    tip0 = [section[f"pen_tip_offset_{axis}"] for axis in "xyz"]
    calib = cartridge_fit.calib_dir(owner.repo)
    turned = [[0.0, -1.0, 0.0, 0.1], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    session = {"tip_cam_m": [0.005, 0.0, 0.157], "cone_end_cam_m": [0.005, 0.0, 0.153], "normal_cam": [0.0, 0.0, -1.0],
               "measured_with": TOOL, "tool": TOOL, "utc": "2999-01-01T00:00:00Z", "run": "a-gauge-run",
               "mount_from_camera": turned, "tip_mount_m": tip0}
    (calib / "wrist-gauge-xarm-wrist_2.json").write_text(json.dumps(session))
    gauge(owner.repo, "wrist_1", OTHER, "2999-01-01T00:00:00Z")

    def sweep(name: str, start: list[float], moved: list[float]) -> str:
        run = owner.repo.parent / "ros-calib" / name
        run.mkdir(parents=True)
        run.joinpath("candidate.json").write_text(json.dumps({
            "arm": "xarm", "tool": TOOL, "run_id": name, "utc": "2999-01-02T00:00:00Z", "contacts": 20, "tip0_m": start,
            "fit": {"tip_m": [a + b for a, b in zip(start, moved, strict=True)], "rms_m": {"a": 1e-4},
                    "length_measured": True}}))
        return name

    told = owner("adopt", "--run", sweep("first", tip0, [0.001, 0.0, 0.002]))["gauges_followed"]
    # mount x is the camera's -y here; the 2 mm of length stands 2 mm farther from the camera, along -normal
    assert told["wrist_2"] == {"derived": False, "tip_moved_cam_mm": [0.0, -1.0, 2.0], "along_normal_mm": -2.0}
    assert not told["wrist_1"]["derived"] and OTHER in told["wrist_1"]["why"]
    assert json.loads((calib / "wrist-gauge-xarm-wrist_2.json").read_text()) == session, "reported, not written"

    tip1 = [tip0[0] + 0.001, tip0[1], tip0[2] + 0.002]
    report = owner("adopt", "--run", sweep("second", tip1, [0.0, 0.0005, 0.0]), "--derive-gauges")
    # the gauge still stands for the first tip (it was not derived then), so it follows both adoptions at once
    assert report["gauges_followed"]["wrist_2"] == {"derived": True, "tip_moved_cam_mm": [0.5, -1.0, 2.0],
                                                    "along_normal_mm": -2.0}
    derived = json.loads((calib / "wrist-gauge-xarm-wrist_2.json").read_text())
    assert derived["tip_cam_m"] == pytest.approx([0.0055, -0.001, 0.159]) and derived["derived"][-1]["run"] == "second"
    assert derived["tip_mount_m"] == pytest.approx([tip1[0], tip1[1] + 0.0005, tip1[2]])
    assert [json.loads(p.read_text()) for p in calib.glob("wrist-gauge-xarm-wrist_2.json.replaced-*")] == [session]
    assert report["gauges"]["wrist_2"]["derived"] == "second" and report["gauges"]["wrist_2"]["current"]
    assert report["gauges"]["wrist_1"]["derived"] is None


def test_a_tool_or_tip_the_description_cannot_carry_is_refused_before_anything_is_written(owner):
    unknown = owner("fit", "no-such-cartridge")
    assert not unknown["ok"] and unknown["code"] == 2 and OTHER in unknown["message"]
    owner("fit", TOOL)
    record = cartridge_fit.path(owner.repo, "xarm").read_text()
    section = tool_spec.read_workspace(owner.repo)["xarm"]
    run = owner.repo.parent / "ros-calib" / "far"
    run.mkdir(parents=True)
    tip0 = [section[f"pen_tip_offset_{axis}"] for axis in "xyz"]
    run.joinpath("candidate.json").write_text(json.dumps({
        "arm": "xarm", "tool": TOOL, "run_id": "far", "utc": "2999-01-01T00:00:00Z", "contacts": 20, "tip0_m": tip0,
        "fit": {"tip_m": [tip0[0], tip0[1], tip0[2] + 0.03], "rms_m": {"a": 1e-4}, "length_measured": True}}))
    far = owner("adopt", "--run", "far")
    assert not far["ok"] and far["code"] == 3 and f"from {TOOL}'s nominal tip" in far["message"]
    assert cartridge_fit.path(owner.repo, "xarm").read_text() == record


def touch(repo: Path, tool: str, tcp: list[float]) -> None:
    """A station touch's record, as far as status reads it."""
    cartridge_fit.calib_dir(repo).mkdir(parents=True, exist_ok=True)
    (cartridge_fit.calib_dir(repo) / "station-touch-xarm.json").write_text(json.dumps({
        "tool_id": tool, "tcp_m": tcp, "measured_utc": "2000-01-01T00:00:00Z",
        "height_source": "the palette camera, a-height-run"}))


def test_a_swap_to_a_measured_type_needs_calib_swap_alone_and_keeps_the_stack_running(owner):
    """A fresh cartridge of the fitted type starts at its type's tip: the station touch carries it (a tcp within
    station.TOUCH_TCP_CHANGE_M of the touch's, the same machine), so the swap is the one step, and the stack, which
    plans with that tool and tip already, is not restarted. A touch the tcp moved past is named first."""
    section = tool_spec.read_workspace(owner.repo)["xarm"]
    tip0 = [section[f"pen_tip_offset_{axis}"] for axis in "xyz"]
    touch(owner.repo, TOOL, tip0)
    gauge(owner.repo, "wrist_1", TOOL, "2000-01-01T00:00:00Z")
    report = owner("fit", TOOL, "--instance", "fresh")
    assert report["tip"]["state"] == "carried" and not report["changed"]
    assert report["station_touch"]["before_fit"] and report["station_touch"]["not_carried"] is None
    assert len(report["next"]) == 1 and report["next"][0].startswith("tatbot ros calib cartridge")
    touch(owner.repo, TOOL, [tip0[0] + 0.006, tip0[1], tip0[2]])
    moved = owner("status")["next"]
    assert len(moved) == 2 and "--station-only" in moved[0] and "6.0 mm" in moved[0] and "calib cartridge" in moved[1]
    assert owner("fit", OTHER)["changed"], "another tool: the stack restarts to plan with it"


def swap_run(repo: Path, tip0: list[float], moved: list[float], gauges: dict, held: bool = False,
             name: str = "20991231T000000Z-node-5a5a") -> str:
    """A calib swap run's candidate (tatbot_calib.swap): its tip across the axis and each camera's gauge; `held`: a
    calib cartridge wrist pass, the tcp the sweep's."""
    run = repo.parent / "ros-calib" / name
    run.mkdir(parents=True, exist_ok=True)
    run.joinpath("candidate.json").write_text(json.dumps({
        "arm": "xarm", "tool": TOOL, "run_id": run.name, "utc": "2999-01-01T00:00:00Z", "contacts": 0, "tip0_m": tip0,
        "method": "the pen's end as each wrist camera sees it", "gauges": gauges, "tcp_held": held,
        "fit": {"tip_m": [a + b for a, b in zip(tip0, moved, strict=True)], "rms_m": {"wrist_2": 1e-4},
                "length_measured": False}}))
    return run.name


def test_a_swap_runs_gauges_go_in_with_its_tip_and_leave_nothing_to_measure(owner):
    owner("fit", TOOL)
    section = tool_spec.read_workspace(owner.repo)["xarm"]
    tip0 = [section[f"pen_tip_offset_{axis}"] for axis in "xyz"]
    touch(owner.repo, TOOL, tip0)
    calib = cartridge_fit.calib_dir(owner.repo)
    gauge(owner.repo, "wrist_1", TOOL, "2000-01-01T00:00:00Z")
    old = (calib / "wrist-gauge-xarm-wrist_1.json").read_text()
    swapped = {f"wrist-gauge-xarm{suffix}.json": {"arm": "xarm", "tool": TOOL, "measured_with": TOOL,
                                                  "utc": "2999-01-01T00:00:00Z", "tip_cam_m": [0.007, 0.0, 0.157]}
               for suffix in ("-wrist_1", "-wrist_2")}
    run = swap_run(owner.repo, tip0, [0.0004, -0.0003, 0.0], swapped)
    report = owner("adopt", "--run", run, "--across-only")
    assert report["moved_mm"] == [0.4, -0.3, 0.0] and report["tip"]["state"] == "measured" and report["changed"]
    assert sorted(report["gauges_installed"]) == sorted(swapped) and report["gauges_followed"] == {}
    for file, want in swapped.items():
        assert json.loads((calib / file).read_text()) == want
    assert [p.read_text() for p in calib.glob("wrist-gauge-xarm-wrist_1.json.replaced-*")] == [old]
    assert report["next"] == [] and all(g["current"] for g in report["gauges"].values())
    files = {path.name: path.read_text() for path in calib.iterdir()}
    again = owner("adopt", "--run", run, "--across-only")
    assert not again["changed"] and again["gauges_installed"] == []
    assert {path.name: path.read_text() for path in calib.iterdir()} == files


def test_a_held_wrist_pass_installs_its_gauges_and_leaves_the_sweeps_tip_and_source(owner):
    """calib cartridge: the sweep's tip adopted, then its wrist pass (swap --keep-tcp) installs the gauges alone."""
    owner("fit", TOOL)
    section = tool_spec.read_workspace(owner.repo)["xarm"]
    tip0 = [section[f"pen_tip_offset_{axis}"] for axis in "xyz"]
    touch(owner.repo, TOOL, tip0)
    swept = owner("adopt", "--run", swap_run(owner.repo, tip0, [0.0004, -0.0003, 0.0], {}, name="20991231T000000Z-node-5eep"),
                  "--across-only")
    assert swept["moved_mm"] == [0.4, -0.3, 0.0]
    record = json.loads(cartridge_fit.path(owner.repo, "xarm").read_text())
    gauges = {f"wrist-gauge-xarm{suffix}.json": {"arm": "xarm", "tool": TOOL, "measured_with": TOOL,
                                                 "utc": "2999-01-01T00:00:00Z", "tip_cam_m": [0.007, 0.0, 0.157]}
              for suffix in ("-wrist_1", "-wrist_2")}
    now = [a + b for a, b in zip(tip0, [0.0004, -0.0003, 0.0], strict=True)]
    report = owner("adopt", "--run", swap_run(owner.repo, now, [0.0, 0.0, 0.0], gauges, held=True), "--across-only")
    assert report["changed"] and sorted(report["gauges_installed"]) == sorted(gauges) and report["next"] == []
    after = json.loads(cartridge_fit.path(owner.repo, "xarm").read_text())
    assert {k: v for k, v in after.items() if k != "stored"} == record   # its tip still the sweep's
    assert after["stored"][TOOL]["gauges"] == gauges and after["stored"][TOOL]["tip"] == record["tips"][TOOL]["section"]


def _calibrated(owner, instance="fresh"):
    """TOOL fitted as `instance` and calibrated as calib cartridge does: a sweep's tip adopted across its axis, then a
    wrist pass that held it, its gauges installed. (its gauges, the wrist pass's run id)"""
    owner("fit", TOOL, "--instance", instance)
    section = tool_spec.read_workspace(owner.repo)["xarm"]
    tip0 = [section[f"pen_tip_offset_{axis}"] for axis in "xyz"]
    touch(owner.repo, TOOL, tip0)
    owner("adopt", "--run", swap_run(owner.repo, tip0, [0.0004, -0.0003, 0.0], {}, name="20991231T000000Z-node-5eep"),
          "--across-only")
    run = "20991231T000000Z-node-5a5a"
    gauges = {f"wrist-gauge-xarm{suffix}.json": {"arm": "xarm", "tool": TOOL, "measured_with": TOOL, "run": run,
                                                 "utc": "2999-01-01T00:00:00Z", "tip_cam_m": [0.007, 0.0, 0.157]}
              for suffix in ("-wrist_1", "-wrist_2")}
    now = [a + b for a, b in zip(tip0, [0.0004, -0.0003, 0.0], strict=True)]
    owner("adopt", "--run", swap_run(owner.repo, now, [0.0, 0.0, 0.0], gauges, held=True, name=run), "--across-only")
    return gauges, run


def test_a_cartridges_calibration_is_stored_and_refitting_it_restores_it(owner):
    """calib cartridge's wrist pass stores the type's whole calibration. Fitting that type again, its own instance or
    none named (a keypad swap), puts its tip and both gauges back with nothing left to measure; a fit naming another
    instance is a new cartridge, measured afresh (2026-11-20: the same 3RL refitted read its tip 0.035 mm off)."""
    gauges, run = _calibrated(owner)
    calib = cartridge_fit.calib_dir(owner.repo)
    stored = json.loads(cartridge_fit.path(owner.repo, "xarm").read_text())
    assert stored["stored"][TOOL]["run"] == run and stored["stored"][TOOL]["instance"] == "fresh"
    tip = stored["tips"][TOOL]["section"]
    owner("fit", OTHER)
    for role in ("wrist_1", "wrist_2"):   # another cartridge's calibration rewrites the gauges
        gauge(owner.repo, role, OTHER, "2999-01-02T00:00:00Z")
    for named in ((), ("--instance", "fresh")):
        back = owner("fit", TOOL, *named)
        assert back["restored"] == run and back["tip"]["state"] == "restored" and back["next"] == []
        assert back["changed"] and back["instance"] == "fresh" and all(g["current"] for g in back["gauges"].values())
        assert {file: json.loads((calib / file).read_text()) for file in gauges} == gauges
        assert json.loads(cartridge_fit.path(owner.repo, "xarm").read_text())["tips"][TOOL]["section"] == tip
        owner("fit", OTHER)
    new = owner("fit", TOOL, "--instance", "a new box")
    assert new["restored"] is None and new["tip"]["state"] != "restored" and new["instance"] == "a new box"


def test_remember_stores_a_past_wrist_pass_as_its_types_calibration(owner):
    gauges, run = _calibrated(owner)
    record = json.loads(cartridge_fit.path(owner.repo, "xarm").read_text())
    record.pop("stored")
    cartridge_fit.write(owner.repo, record)
    owner("fit", OTHER)
    assert owner("remember", "--run", run, "--instance", "fresh")["remembered"] == {TOOL: run}
    assert owner("fit", TOOL)["restored"] == run
    sweep = "20991231T000000Z-node-5eep"   # a sweep, no wrist pass: nothing to store
    assert ros_cartridge.main(["remember", "--run", sweep]) == 0


@pytest.mark.parametrize("file,arm,tool", [("wrist-gauge-xarm.json", "xarm", TOOL),
                                           ("../cartridge-xarm.json", "xarm", TOOL),
                                           ("wrist-gauge-xarm.json", "xarm", TOOL),
                                           ("wrist-gauge-xarm-wrist_1.json", "xarm", OTHER)])
def test_a_swap_gauge_of_another_arm_tool_or_file_is_refused_before_anything_is_written(owner, file, arm, tool):
    owner("fit", TOOL)
    section = tool_spec.read_workspace(owner.repo)["xarm"]
    tip0 = [section[f"pen_tip_offset_{axis}"] for axis in "xyz"]
    calib = cartridge_fit.calib_dir(owner.repo)
    files = {path.name: path.read_text() for path in calib.iterdir()}
    run = swap_run(owner.repo, tip0, [0.0004, 0.0, 0.0], {file: {"arm": arm, "measured_with": tool}})
    refused = owner("adopt", "--run", run)
    assert not refused["ok"] and refused["code"] == 3 and file in refused["message"]
    assert {path.name: path.read_text() for path in calib.iterdir()} == files


def test_follow_gauges_does_not_report_derived_when_tip_did_not_move(owner):
    """When write=True and tip_moved_mount_mm is zero, no gauge is written so derived must be False."""
    owner("fit", TOOL)
    section = tool_spec.read_workspace(owner.repo)["xarm"]
    tip0 = [section[f"pen_tip_offset_{axis}"] for axis in "xyz"]
    calib = cartridge_fit.calib_dir(owner.repo)
    turned = [[0.0, -1.0, 0.0, 0.1], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    session = {"tip_cam_m": [0.005, 0.0, 0.157], "cone_end_cam_m": [0.005, 0.0, 0.153], "normal_cam": [0.0, 0.0, -1.0],
               "measured_with": TOOL, "tool": TOOL, "utc": "2999-01-01T00:00:00Z", "run": "a-gauge-run",
               "mount_from_camera": turned, "tip_mount_m": tip0}
    (calib / "wrist-gauge-xarm-wrist_2.json").write_text(json.dumps(session))
    followed, wrote = ros_cartridge.follow_gauges(calib, "xarm", TOOL, tip0, None, tip0, "noop", write=True)
    assert not wrote and followed["wrist_2"]["derived"] is False
    assert list(calib.glob("*.replaced-*")) == []


def test_install_gauges_creates_calib_dir_for_tcp_held_adopt_on_seeded_arm(owner):
    """Adopting a tcp_held wrist pass before any cartridge fit must create calib/ instead of raising FileNotFoundError."""
    section = tool_spec.read_workspace(owner.repo)["xarm"]
    tip0 = [section[f"pen_tip_offset_{axis}"] for axis in "xyz"]
    calib = cartridge_fit.calib_dir(owner.repo)
    assert not calib.exists()
    gauges = {"wrist-gauge-xarm-wrist_1.json": {"arm": "xarm", "tool": TOOL, "measured_with": TOOL,
                                                "utc": "2999-01-01T00:00:00Z", "tip_cam_m": [0.007, 0.0, 0.157]}}
    run = swap_run(owner.repo, tip0, [0.0, 0.0, 0.0], gauges, held=True)
    report = owner("adopt", "--run", run, "--across-only")
    assert report["ok"] is True and report["gauges_installed"] == ["wrist-gauge-xarm-wrist_1.json"]
    assert (calib / "wrist-gauge-xarm-wrist_1.json").is_file()


def test_remember_and_held_adopt_refuse_a_wrist_pass_pinned_to_a_different_tip(owner):
    """A tcp_held wrist pass whose fit.tip_m differs from the record's current tip must not be stored or installed
    beside that newer tip."""
    _, old_pass = _calibrated(owner)
    section = tool_spec.read_workspace(owner.repo)["xarm"]
    tip_before = [section[f"pen_tip_offset_{axis}"] for axis in "xyz"]
    newer_sweep = swap_run(owner.repo, tip_before, [-0.0001, 0.00004, 0.0], {}, name="20991231T010000Z-node-5ee2")
    assert owner("adopt", "--run", newer_sweep, "--across-only")["changed"]
    calib = cartridge_fit.calib_dir(owner.repo)
    record_before = cartridge_fit.path(owner.repo, "xarm").read_text()
    files_before = {path.name: path.read_text() for path in calib.iterdir()}

    for action in ("remember", "adopt"):
        refused = owner(action, "--run", old_pass)
        assert not refused["ok"] and refused["code"] == 3 and old_pass in refused["message"]
        assert "tatbot ros calib cartridge" in refused["message"]
        assert cartridge_fit.path(owner.repo, "xarm").read_text() == record_before
        assert {path.name: path.read_text() for path in calib.iterdir()} == files_before


@pytest.mark.parametrize("fit", [{}, {"tip_m": [0.0]}, None])
def test_held_pass_needs_a_complete_tip_before_adopt_or_remember(owner, fit):
    _, run = _calibrated(owner)
    path = owner.repo.parent / "ros-calib" / run / "candidate.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "fit": fit}))
    calib = cartridge_fit.calib_dir(owner.repo)
    before = {p.name: p.read_bytes() for p in calib.iterdir()}
    for action in ("adopt", "remember"):
        refused = owner(action, "--run", run)
        assert not refused["ok"] and refused["code"] == 3 and run in refused["message"]
        assert {p.name: p.read_bytes() for p in calib.iterdir()} == before


@pytest.mark.parametrize(("held_z", "ok"), [(0.070941, True), (0.070942, True), (0.070943, False)])
def test_held_tip_match_includes_the_ten_micrometre_boundary(held_z, ok):
    candidate = {"tool": TOOL, "fit": {"tip_m": [0.0, 0.0, held_z]}}
    section = {"pen_tip_offset_x": 0.0, "pen_tip_offset_y": 0.0, "pen_tip_offset_z": 0.070932}
    if ok:
        ros_cartridge._check_held_tip(candidate, section)
    else:
        with pytest.raises(ros_cartridge.RefusedError) as refused:
            ros_cartridge._check_held_tip(candidate, section)
        assert refused.value.code == 3


def test_fit_refuses_an_invalid_stored_gauge_before_writing_the_cartridge_record(owner):
    """If a stored calibration carries a gauge that swap_gauges refuses, fit must not overwrite cartridge-<arm>.json."""
    _calibrated(owner)
    owner("fit", OTHER)
    record_path = cartridge_fit.path(owner.repo, "xarm")
    corrupt = json.loads(record_path.read_text())
    corrupt["stored"][TOOL]["gauges"] = {"../cartridge-xarm.json": {"arm": "xarm", "measured_with": TOOL}}
    record_path.write_text(json.dumps(corrupt, indent=1) + "\n")
    calib = cartridge_fit.calib_dir(owner.repo)
    before = {path.name: path.read_bytes() for path in calib.iterdir()}

    refused = owner("fit", TOOL)
    assert not refused["ok"] and refused["code"] == 3 and "../cartridge-xarm.json" in refused["message"]
    assert {path.name: path.read_bytes() for path in calib.iterdir()} == before


@pytest.mark.parametrize("prop", ["qc-02", "braun-pl7"])
def test_sim_handpiece_is_unknown_to_the_rig(prop):
    from tatbot_cli import gates

    assert prop not in tool_spec.list_tools(REPO)
    assert prop not in gates.known_tools(REPO)  # tatbot tool list
    assert "unknown tool" in gates.resolve_tool(REPO, prop)[2]
    with pytest.raises(ros_cartridge.RefusedError, match="not a datasheet"):
        ros_cartridge.fit(REPO, "xarm", prop, None)
