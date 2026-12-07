"""`tatbot ros`: the backend's pure helpers and every verb's dry run (no ssh, no ROS)."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from cli_runner import REPO, tatbot
from tatbot_cli import nodes

BACKEND = REPO / "scripts" / "lib" / "tatbot_cli" / "tatbot_ros.py"
spec = importlib.util.spec_from_file_location("tatbot_ros_backend", BACKEND)
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)

NMAP = nodes.load(REPO)
HAS_ROS_NODE = len(nodes.nodes_with(NMAP, "ros")) == 1
needs_fleet = pytest.mark.skipif(not HAS_ROS_NODE, reason="config/nodes.json names no single ros node")
ARM = backend.drawing_arm()   # stack.yaml arms: the arm a verb given no --arm drives


def stack_arm_program(arm: str = ARM) -> dict:
    """The fixture program, prepared for the stack's drawing arm (xArm)."""
    from ros_program_fixtures import program

    return {**program(), "arm": arm}


@needs_fleet
def test_a_draw_uses_the_xarm_and_refuses_other_arm_programs(tmp_path):
    theirs, others = tmp_path / "program.json", tmp_path / "other.json"
    theirs.write_text(json.dumps(stack_arm_program()))
    others.write_text(json.dumps(stack_arm_program("other")))
    proc = tatbot("--dry-run", "ros", "draw", str(theirs), "--no-wake")
    assert proc.returncode == 0 and "client land" in proc.stdout
    proc = tatbot("--dry-run", "ros", "draw", str(others), "--no-wake")
    assert "dry run exits 2" in proc.stdout
    status = tatbot("--dry-run", "ros", "status").stdout
    assert "page_watch --seconds 2" in status


def test_a_rehearsal_reports_its_program_not_its_dry_dip_cap():
    """`--dry-dips M1` before the program made --progress report the cap as the program."""
    assert backend.draw_program(["ros", "draw", "--rehearse", "--dry-dips", "M1", "x.json"]) == "x.json"


def test_tip_adoption_imports_without_ros_or_site_packages():
    code = (f'import sys; sys.path.insert(0, {str(REPO / "scripts/lib")!r}); import probe_calibration_adopt; '
            'assert probe_calibration_adopt.apply({"arm": "xarm", "tool": "x"}, {"tool_id": "y"})[1]')
    subprocess.run([sys.executable, '-S', '-c', code], check=True, capture_output=True, text=True)


def test_palette_tag_adoption_runs_without_site_packages():
    """`tatbot ros calib apply --run <wristcam>` calls palette_tag_adopt in the bare stdlib CLI."""
    design = json.dumps({
        "probe": {"xy": [10.0, 20.0], "ball_z": 60.0},
        "runtime": {"ball_above_root_mm": 55.6, "installed_tag": {"xyz_mm": [12.0, 18.0, 40.0], "yaw_deg": 0.0}},
    })
    urdf = (
        '<robot><joint name="palette_tag_joint" type="fixed">'
        '<parent link="palette_root"/><child link="palette_tag"/>'
        '<origin xyz="0.002000000 -0.002000000 0.035600000" rpy="0.000000000 0.000000000 0.000000000"/>'
        '</joint></robot>'
    )
    candidate = {
        # Half-hundredth shifts distinguish the stored seat's rounding from round(value, 2).
        "tag_seat": {"turn_deg": 1.25, "shift_mm": [0.025, -0.055],
                     "against": {"xyz_m": [0.002, -0.002, 0.0356], "yaw_deg": 0.0}},
        "gauge": {"arm": "xarm", "run": "20261123T000000Z-node-0001"},
    }
    code = (
        f"import json, sys; sys.path.insert(0, {str(REPO / 'scripts/lib')!r}); "
        "import palette_tag_adopt; "
        f"edited_design, edited_urdf, lines = palette_tag_adopt.apply({candidate!r}, {design!r}, {urdf!r}); "
        "tag = json.loads(edited_design)['runtime']['installed_tag']; "
        "assert tag['xyz_mm'] == [12.02, 17.94, 40.0] and tag['yaw_deg'] == 1.25; "
        "assert 'xyz=\"0.002020000 -0.002060000 0.035600000\"' in edited_urdf and lines; "
        "assert 'numpy' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_changed_packages_from_itemized_rsync():
    itemized = "\n".join([
        ">f.st...... ros/tatbot_bridge/tatbot_bridge/page.py",
        "<f.st...... ros/tatbot_interfaces/action/Touch.action",
        "*deleting   ros/tatbot_rerun/test/old_test.py",
        ".d..t...... ros/tatbot_session/",
        ">f+++++++++ config/nodes.json",
        ">f.st...... ros/README.md",
        "cd+++++++++ ros/tatbot_new/",
        "*deleting   ros/tatbot_motion/tatbot_motion/__pycache__/plan.cpython-312.pyc",
        "*deleting   ros/tatbot_ink/test/.pytest_cache/",
    ])
    assert backend.changed_packages(itemized) == {"tatbot_bridge", "tatbot_interfaces", "tatbot_rerun", "tatbot_new"}
    said = []
    runner = type("R", (), {"say": lambda self, text: said.append(text)})()
    assert backend.buildable({"tatbot_bridge", "tatbot_estop_relay", "tatbot_new"}, runner) == {"tatbot_bridge"}
    assert len(said) == 1 and "tatbot_new" in said[0]


@pytest.mark.skipif(shutil.which("rsync") is None, reason="no rsync on this node")
def test_a_deploy_sends_only_changed_content_and_what_it_sends_lands_new(tmp_path):
    """A file the node holds with the same content (a time the node set) is not sent, so its package is not rebuilt;
    a changed one is, with the transfer's time, newer than any build of the file it replaced; and a second sync
    sends nothing."""
    checkout, node = tmp_path / "checkout", tmp_path / "node"
    old = 1767225600   # 2026-01-01: the checkout's files are older than anything built on the node
    for root, b in ((checkout, "two\n"), (node, "one\n")):
        for package, text in (("tatbot_a", "same\n"), ("tatbot_b", b)):
            path = root / "ros" / package / "x.py"
            path.parent.mkdir(parents=True)
            path.write_text(text)
            os.utime(path, (old, old))
    os.utime(node / "ros/tatbot_a/x.py")   # touched or built there since

    def sync() -> str:
        return subprocess.run([*backend.SYNC, f"{checkout}/", f"{node}/"], capture_output=True, text=True,
                              check=True).stdout

    assert backend.changed_packages(sync()) == {"tatbot_b"}
    assert (node / "ros/tatbot_b/x.py").read_text() == "two\n"
    assert (node / "ros/tatbot_b/x.py").stat().st_mtime > old + 86400
    assert sync() == ""


def up_ns(**kw):
    base = {"hardware": None, "estop": None, "relay_addr": None, "page": None, "arms": None, "no_touch": False,
            "rerun": False, "probe": False}
    return argparse.Namespace(**{**base, **kw})


class _Listing:
    """A Runner that answers every captured remote step with `out`."""
    dry = False

    def __init__(self, out=""):
        self.out, self.commands = out, []

    def step(self, label, argv, *, capture=False, stdin=None):
        self.commands.append(argv[-1])
        return 0, self.out


def test_pattern_names_one_installed_print_by_the_digits_its_sheet_prints():
    """`ros up --pattern` resolves the hex digits a print sheet shows against the prints installed on the ros node;
    none or several is refused before the stack restarts, and the stack gets the full pattern id."""
    target = argparse.Namespace(node="ros", shell=lambda command: ["ssh", "ros", command])
    full = "stencil-71f05c95e635" + "0" * 52
    steps = _Listing(f"{full}/\n")
    assert backend.installed_pattern(target, steps, "71f05c95e635") == full
    assert "ls -d stencil-71f05c95e635*/" in steps.commands[0]
    assert backend.installed_pattern(target, _Listing(f"{full}/\n"), full) == full
    with pytest.raises(backend.VerbError) as error:
        backend.installed_pattern(target, _Listing(""), "71f05c95e635")
    assert error.value.code == backend.EXIT_GATE and "no print is installed" in str(error.value)
    with pytest.raises(backend.VerbError, match="2 prints"):
        backend.installed_pattern(target, _Listing(f"{full}/\n{full[:-1]}1/\n"), "71f05c95e635")
    with pytest.raises(backend.VerbError) as error:
        backend.installed_pattern(target, _Listing(), "71f0; rm -rf")
    assert error.value.code == backend.EXIT_USAGE
    assert backend.launch_args(up_ns(pattern_id=full))[-1] == f"pattern_id:={full}"


def test_a_sweep_meters_the_room_but_never_takes_more_light_than_the_dark_rooms_still():
    """2026-10-27: a lit venue's stills at the dark room's 60 ms and gain 8 clipped half of each frame and the park
    read the pen on the ball. The camera's own metering sets a brighter room's exposure; a darker room, or a meter
    that cannot be read, keeps the exposure the finders were tuned on."""
    class Meter(_Steps):
        def __init__(self, out):
            super().__init__("")
            self.out = out

        def step(self, label, argv, capture=False, stdin=None):
            self.steps.append((label, argv))
            if self.out is None:
                raise backend.VerbError(5, "meter: ssh could not reach the node (exit 255)")
            return 0, self.out

    cam = argparse.Namespace(local=False, ssh="pi@camera", shell=lambda script: ["ssh", "pi@camera", script])
    venue = Meter(json.dumps({"ExposureTime": 30300, "AnalogueGain": 2.0, "Lux": 748.5}))
    assert backend.meter(cam, venue) == (30300, 2.0)
    assert "--metadata" in venue.steps[0][1][-1]
    assert backend.meter(cam, Meter(json.dumps({"ExposureTime": 66666, "AnalogueGain": 16.0}))) == backend.STILL_MAX
    assert backend.meter(cam, Meter("")) == backend.STILL_MAX
    assert backend.meter(cam, Meter(None)) == backend.STILL_MAX


@needs_fleet   # it resolves the ros node; the public export describes no fleet
def test_a_rehearsal_draws_the_program_in_the_air_without_its_inspection(tmp_path):
    program = tmp_path / "program.json"
    program.write_text(json.dumps(stack_arm_program()))
    proc = tatbot("--dry-run", "ros", "draw", str(program), "--rehearse", "--standoff-mm", "7")
    assert proc.returncode == 0, proc.stderr
    assert "rehearse: 1 strokes in the air at 7 mm, the machine off, 0 dip(s) left out" in proc.stdout
    assert "client draw" in proc.stdout and "client inspect" not in proc.stdout and "client land" in proc.stdout
    proc = tatbot("--dry-run", "ros", "draw", str(program), "--standoff-mm", "7")
    assert "--standoff-mm is a rehearsal's height" in proc.stdout and "dry run exits 2" in proc.stdout
    proc = tatbot("--dry-run", "ros", "draw", str(program), "--rehearse", "--standoff-mm", "1")
    assert "hover_height_m" in proc.stdout and "dry run exits 2" in proc.stdout


@pytest.mark.parametrize("option,reason", [
    ("--standoff-mm=", "argument --standoff-mm: invalid float value: ''"),
    ("--dry-dips=", "--dry-dips and --real-dips dip a rehearsal: add --rehearse"),
    ("--trim-mm=", "argument --trim-mm: invalid float value: ''"),
])
def test_empty_draw_operands_reach_backend_validation(tmp_path, option, reason):
    program = tmp_path / "program.json"
    program.write_text(json.dumps(stack_arm_program()))
    proc = tatbot("--dry-run", "ros", "draw", str(program), option)
    assert reason in proc.stdout
    assert "dry run exits 2" in proc.stdout


def test_a_trim_file_carries_the_start_trim_in_the_program(tmp_path):
    path = tmp_path / "program.json"
    path.write_text(json.dumps(stack_arm_program()))
    said = []
    out = backend.start_trim_file(path, -1.75, SimpleNamespace(dry=False, say=said.append))
    assert json.loads(out.read_text())["start_trim_m"] == pytest.approx(-0.00175)
    assert said and "-1.75 mm" in said[0] and "start_trim_m" not in path.read_text()


@pytest.mark.parametrize('document', [
    {'format': 'tatbot-program', 'version': 2, 'ops': []},
    {'format': 'tatbot-program', 'version': 1, 'ops': [{'op': 'dip'}]},
    {'format': 'tatbot-program', 'version': 1, 'ops': [{'op': 'tool_change'}]},
])
def test_program_refusal_precedes_any_send_or_wake(tmp_path, document):
    path = tmp_path / 'program.json'
    path.write_text(json.dumps(document))
    with pytest.raises(backend.VerbError) as error:
        backend.program_file(str(path), argparse.Namespace(at=None, width=None, speed=None), None)
    assert error.value.code == backend.EXIT_USAGE


@needs_fleet
def test_missing_program_is_a_usage_error_in_the_plan(tmp_path):
    proc = tatbot("--dry-run", "ros", "draw", str(tmp_path / "absent.json"))
    assert proc.returncode == 0  # the CLI's dry run plans; the backend's own dry run names the problem
    assert "the backend's dry run exits 2" in proc.stdout
    assert backend.main(["--dry-run", "draw", str(tmp_path / "absent.json")]) == 2


def test_the_keypad_takes_keys_from_the_station_alone(monkeypatch):
    defaults = {**backend.stack_defaults(), "machine_switch": "none", "estop": "serial"}
    monkeypatch.setattr(backend, "role_lan", lambda role: {"station": "192.0.2.4"}.get(role))
    for given, expected in (({}, ["keypad_from:=192.0.2.4"]),
                            ({"keypad_from": "192.0.2.5"}, []),   # stack.yaml names its own sender
                            ({"keypad_port": "0"}, [])):          # no keypad node
        monkeypatch.setattr(backend, "stack_defaults", lambda given=given: {**defaults, **given})
        assert backend.launch_args(up_ns()) == expected
    monkeypatch.setattr(backend, "role_lan", lambda role: None)   # no station: the node keeps to its own host
    monkeypatch.setattr(backend, "stack_defaults", lambda: defaults)
    assert backend.launch_args(up_ns()) == []


def test_effective_settings_merge_flags_over_stack_yaml():
    d = backend.stack_defaults()
    base = {k: v for k, v in d.items() if not k.startswith("machine_") and k != "keypad_from"}
    assert set(base) == {"hardware", "estop", "relay_gpio", "probe_gpio", "probe_touched", "page", "pattern_id", "arms", "keypad_port",
                         "session_camera"}
    assert all(base.values()) and d["keypad_from"] == ""   # the CLI resolves the station's lan
    assert set(d) - set(base) - {"keypad_from"} == {f"machine_{k}" for k in ("switch", "addr", "gpio", "port", "estop_port",
                                                           "period_s", "timeout_s", "confirm_s", "sim_endpoint")}
    eff = backend.effective(up_ns(hardware="real", estop="udp"))
    assert eff.startswith("hardware=real estop=udp page=") and "arms=" not in eff


@needs_fleet
def test_lane_up_down_use_transient_units_and_production_the_installed_ones():
    lane = {"TATBOT_ROS_ROOT": "~/tatbot-ros-lanes/test"}
    out = tatbot("--dry-run", "ros", "up", "--hardware", "mock", env=lane).stdout
    assert "systemd-run" in out and "tatbot-ros-lane-test.service" in out and "LimitRTPRIO=95" in out
    assert "systemctl restart tatbot-ros" not in out and "hardware=mock estop=" in out
    assert "rerun:=false (on stdin)" in out   # a lane never draws over the standing recording
    out = tatbot("--dry-run", "ros", "down", env=lane).stdout
    assert "stop tatbot-ros-lane-test.service" in out and "tatbot-ros.service" not in out.replace("lane-test.service", "")
    out = tatbot("--dry-run", "ros", "up", env={"TATBOT_ROS_ROOT": "~/tatbot-ros"}).stdout
    assert "sudo systemctl restart tatbot-ros-router.service tatbot-ros.service" in out and "systemd-run" not in out
    assert "rerun:=false" not in out


@needs_fleet
def test_deploy_records_pending_packages_before_anything_can_fail():
    out = tatbot("--dry-run", "ros", "deploy", "--no-build", env={"TATBOT_ROS_ROOT": "~/tatbot-ros-lanes/test"}).stdout
    steps = [line.split("]")[0].split("[")[-1] for line in out.splitlines() if "] " in line and "[" in line]
    assert steps.index("pending") == steps.index("sync") + 1 and "build" not in steps
    assert "rerun-sdk" not in steps           # a lane's stack runs without the bridge
    assert "opencv" in steps                  # and reads markers with the same OpenCV as production


@needs_fleet
def test_the_stack_reads_markers_with_its_own_pinned_opencv():
    out = tatbot("--dry-run", "ros", "deploy", "--no-build", env={"TATBOT_ROS_ROOT": "~/tatbot-ros"}).stdout
    step = next(line for line in out.splitlines() if "[opencv]" in line)
    assert "--no-deps" in step and "--target" in step and "tatbot-ros/opencv" in step     # never the system site's numpy
    assert "opencv-python-headless==5.0.0.93" in step
    env = (REPO / "ros/tatbot_bringup/scripts/env.sh.in").read_text()
    path = next(line for line in env.splitlines() if line.startswith("export PYTHONPATH="))
    assert path.split('"')[1].split(":")[0] == "@ROOT@/opencv"                           # ahead of the distribution's


@needs_fleet
def test_down_and_up_land_first_unless_hold():
    lane = {"TATBOT_ROS_ROOT": "~/tatbot-ros-lanes/test"}
    out = tatbot("--dry-run", "ros", "down", env=lane).stdout
    assert out.index("[arms]") < out.index("[stop]") and "client land" in out
    out = tatbot("--dry-run", "ros", "down", "--hold", env=lane).stdout
    assert "[arms]" not in out and "--hold: stopping without landing" in out
    out = tatbot("--dry-run", "ros", "up", "--hardware", "real", "--estop", "none", "--page", "fixed", env=lane).stdout
    assert "[arms]" in out and "rocker switch is the only stop" in out
    out = tatbot("--dry-run", "ros", "up", "--hardware", "real", "--estop", "serial", env=lane).stdout
    assert "rocker switch" not in out


class _Steps:
    """A Runner that answers the probe and records the other steps; land steps fail when told to."""

    def __init__(self, probe: str, fail_land: bool = False, in_cap: str = ""):
        self.dry, self.probe, self.fail_land, self.steps, self.said = False, probe, fail_land, [], []
        self.in_cap = in_cap

    def say(self, text):
        self.said.append(text)

    def step(self, label, argv, capture=False, stdin=None):
        self.steps.append(label)
        if label.startswith("land") and self.fail_land:
            raise backend.VerbError(1, f"{label} failed (exit 1)")
        return 0, self.probe if label == "arms" else self.in_cap if label == "in-cap" else ""


def _probe(effective, safety):
    return f"effective={effective}\nclient={json.dumps({'safety': safety})}\n"


def test_land_before_stop_lands_each_arm_that_has_not_landed():
    try:
        target = backend.Target(backend.fleet.this_node(NMAP) or "", root="~/tatbot-ros-lanes/test")
    except backend.VerbError:
        pytest.skip("this node is not in config/nodes.json")
    hold = argparse.Namespace(hold=False)
    arm = {"landed": False, "latched": False, "latch_reason": "none", "estop_ok": True, "controller_error": False}
    r = _Steps(_probe("hardware=real estop=udp page=stencil", {"xarm": arm}))
    backend.land_before_stop(target, r, hold)
    assert r.steps == ["arms", "land xarm"] and any("xarm: landed=False" in t for t in r.said)
    r = _Steps(_probe("hardware=real estop=udp page=stencil", {"xarm": {**arm, "landed": True}}))
    backend.land_before_stop(target, r, hold)
    assert r.steps == ["arms"]
    r = _Steps(_probe("hardware=mock estop=none page=fixed", {"xarm": arm}))
    backend.land_before_stop(target, r, hold)
    assert r.steps == ["arms"]
    r = _Scripts(_probe("hardware=real estop=udp page=stencil", {"xarm": {**arm, "controller_error": True}}))
    assert backend.land_before_stop(target, r, hold) == ["xarm"]
    assert r.steps == ["arms", "in-cap"] and any("lands after the restart" in t for t in r.said)
    assert "in-cap-xarm.json" in r.scripts["in-cap"] and "in-cap-*.json" not in r.scripts["in-cap"]
    r = _Steps("")  # the stack is not running
    backend.land_before_stop(target, r, hold)
    assert r.steps == ["arms"]
    r = _Steps(_probe("hardware=real estop=udp page=stencil", {"xarm": arm}), fail_land=True)
    with pytest.raises(backend.VerbError, match="still up and holding"):
        backend.land_before_stop(target, r, hold)
    r = _Scripts("")
    backend.land_before_stop(target, r, argparse.Namespace(hold=True))
    assert r.steps == ["in-cap"] and "in-cap-*.json" in r.scripts["in-cap"]
    # an arm stopped unlanded sags (9 mm at the palette, 2026-10-05): never with a tool that may be in a cap
    r = _Steps("", in_cap="~/.local/state/tatbot/in-cap-xarm.json\n")
    with pytest.raises(backend.VerbError, match="drop it into the cap") as refused:
        backend.land_before_stop(target, r, argparse.Namespace(hold=True))
    assert refused.value.code == backend.EXIT_GATE


def _unanswered(effective, lock=None, client="{}"):
    """A running stack's probe with no SafetyState: what a deaf client or a hung session prints."""
    return f"effective={effective}\n" + (f"driver_lock={lock}\n" if lock else "") + f"client={client}\n"


def test_a_running_stack_whose_arms_do_not_answer_is_refused_while_a_driver_may_hold_one(monkeypatch):
    """'No SafetyState' is not 'nothing to land': after a deploy rebuilt tatbot_interfaces under a running stack its
    clients were deaf to it (rmw_zenoh keys topics by type hash, 2026-10-18), and a hung session's driver still holds
    the arm. Either way a restart drops an arm that has not landed. A stack whose arm never came up holds no driver
    lock and restarts as before (10-18 03:00: its spawner had timed out)."""
    try:
        target = backend.Target(backend.fleet.this_node(NMAP) or "", root="~/tatbot-ros-lanes/test")
    except backend.VerbError:
        pytest.skip("this node is not in config/nodes.json")
    hold = argparse.Namespace(hold=False)
    real = "hardware=real estop=udp page=stencil"
    for probe in (_unanswered(real, "held"), _unanswered(real, "held", '{"error": "timeout"}'),
                  _unanswered(real, "unknown", ""), _unanswered(real)):   # held, unreadable, or not reported
        r = _Steps(probe)
        with pytest.raises(backend.VerbError, match="no arm answered.*tatbot ros down --hold") as refused:
            backend.land_before_stop(target, r, hold)
        assert refused.value.code == backend.EXIT_GATE and r.steps == ["arms"]
    r = _Steps(_unanswered(real, "free"))   # no driver holds an arm: nothing can drop
    assert backend.land_before_stop(target, r, hold) == [] and r.steps == ["arms"]
    for effective in ("hardware=mock estop=none page=fixed", "hardware=fake estop=none",
                      "hardware=sim lane=7 config=/x/stack.yaml"):
        r = _Steps(_unanswered(effective, "held"))   # a stack that drives no arm
        assert backend.land_before_stop(target, r, hold) == [] and r.steps == ["arms"]
    with pytest.raises(backend.VerbError, match="hardware unknown"):
        backend.land_before_stop(target, _Steps(_unanswered("estop=udp", "held")), hold)
    defaults = backend.stack_defaults()
    for hardware, refused in (("real", True), ("mock", False)):   # no TATBOT_ROS_EFFECTIVE line: stack.yaml's
        monkeypatch.setattr(backend, "stack_defaults", lambda hardware=hardware: {**defaults, "hardware": hardware})
        r = _Steps(_unanswered("", "held"))
        with pytest.raises(backend.VerbError) if refused else contextlib.nullcontext():
            backend.land_before_stop(target, r, hold)
    r = _Steps(_unanswered(real, "held"))
    backend.land_before_stop(target, r, argparse.Namespace(hold=True))   # --hold: the operator saw it at rest
    assert r.steps == ["in-cap"]


class _Build(_Steps):
    """A Runner whose `probe` step answers what the node's install and .build-pending say."""

    def __init__(self, probe: str, seq: list, dry: bool = False):
        super().__init__(probe)
        self.dry, self.steps = dry, seq

    def step(self, label, argv, capture=False, stdin=None):
        self.steps.append(label)
        return 0, self.probe if label == "probe" else ""


def test_deploy_lands_and_stops_a_running_stack_before_rebuilding_its_message_types(monkeypatch):
    """A build of tatbot_interfaces (or a clean one) under a running stack would leave every client of the new
    install unable to land it, so the stack is landed and stopped first, while the old install still hears it, and
    never while a draw, touch or calibration runs. `tatbot ros setup`'s own deploy goes the same way."""
    seq, up = [], {"rc": 0}
    monkeypatch.setattr(backend, "down", lambda ns, r: seq.append(f"down hold={ns.hold}"))
    monkeypatch.setattr(backend, "ros_busy", lambda t: seq.append("busy?"))
    monkeypatch.setattr(backend.subprocess, "run", lambda *a, **k: types.SimpleNamespace(returncode=up["rc"]))
    t = types.SimpleNamespace(root="/r", host=lambda c: ["host", c], shell=lambda c: ["ssh", c], container=False,
                              units=("router", "stack"))
    plain, clean = argparse.Namespace(clean=False), argparse.Namespace(clean=True)
    for changed, probe, ns, expect in (
            ({"tatbot_interfaces"}, "installed\n", plain, ["probe", "busy?", "down hold=False", "build"]),
            ({"tatbot_session"}, "installed\ntatbot_interfaces\n", plain, ["probe", "busy?", "down hold=False", "build"]),
            ({"tatbot_session"}, "installed\n", plain, ["probe", "build"]),
            (set(), "installed\n", clean, ["busy?", "down hold=False", "clean", "probe", "build"])):
        seq.clear()
        backend.build(t, _Build(probe, seq), ns, set(changed))
        assert seq == expect, (changed, probe)
    up["rc"] = 1   # no stack running: nothing to stop
    seq.clear()
    backend.build(t, _Build("installed\n", seq), plain, {"tatbot_interfaces"})
    assert seq == ["probe", "build"]
    up["rc"] = 0
    monkeypatch.setattr(backend, "ros_busy", lambda t: (_ for _ in ()).throw(backend.VerbError(6, "a draw runs")))
    seq.clear()
    with pytest.raises(backend.VerbError, match="a draw runs"):
        backend.build(t, _Build("installed\n", seq), plain, {"tatbot_interfaces"})
    assert seq == ["probe"]   # neither landed, stopped nor built
    monkeypatch.setattr(backend.subprocess, "run", lambda *a, **k: pytest.fail("a dry run starts no process"))
    seq.clear()
    backend.build(t, _Build("", seq, dry=True), clean, {"tatbot_interfaces"})
    assert seq == ["clean", "build"]


def test_an_arm_whose_controller_dropped_is_landed_after_a_restart(monkeypatch):
    """2026-10-06: the controller closed its connection 49 s into a stroke and the 3RL's needles stayed in the
    skin; the stack that lost it cannot move it. A failed draw on such an arm restarts the stack and lands it (the
    session withdraws the pen first); any other failure leaves the arm holding for a decision."""
    try:
        target = backend.Target(backend.fleet.this_node(NMAP) or "", root="~/tatbot-ros-lanes/test")
    except backend.VerbError:
        pytest.skip("this node is not in config/nodes.json")
    restarts = []
    monkeypatch.setattr(backend, "restart", lambda t, r: restarts.append(t))
    arm = {"landed": False, "latched": True, "latch_reason": "controller_error", "estop_ok": True,
           "controller_error": True}
    r = _Steps(_probe("hardware=real estop=udp page=stencil", {"xarm": arm}))
    backend.recover_controller(target, r, "xarm")
    assert r.steps == ["arms", "arms", "in-cap", "ready", "land xarm"] and len(restarts) == 1
    assert any("withdrawing the pen and landing it" in t for t in r.said)
    r = _Steps(_probe("hardware=real", {"xarm": arm}), in_cap="in-cap-xarm.json")
    with pytest.raises(backend.VerbError, match="drop it into the cap") as refused:
        backend.recover_controller(target, r, "xarm")
    assert refused.value.code == backend.EXIT_GATE and len(restarts) == 1
    r = _Steps(_probe("hardware=real estop=udp page=stencil", {"xarm": {**arm, "controller_error": False,
                                                                                    "latch_reason": "estop"}}))
    backend.recover_controller(target, r, "xarm")
    assert r.steps == ["arms"] and len(restarts) == 1


def test_a_draw_wakes_its_landed_arm_alone_and_waits_for_it():
    """Not the stack: a restart would take the other arm down mid-goal (2026-09-30, two agents on one rig)."""
    try:
        target = backend.Target(backend.fleet.this_node(NMAP) or "", root="~/tatbot-ros-lanes/test")
    except backend.VerbError:
        pytest.skip("this node is not in config/nodes.json")
    arm = {"landed": False, "latched": False, "latch_reason": "none", "estop_ok": True, "controller_error": False}
    r = _Steps(_probe("hardware=real estop=none page=stencil", {"xarm": arm}))
    backend.wake(target, r, "xarm")
    assert r.steps == ["arms"]
    r = _Steps(_probe("hardware=real estop=none page=stencil", {"xarm": {**arm, "landed": True}}))
    backend.wake(target, r, "xarm")
    assert r.steps == ["arms", "wake xarm", "ready"] and any("landed and idle" in t for t in r.said)
    assert "restart" not in " ".join(r.said)
    r = _Steps("")  # no stack answering: the draw itself reports it
    backend.wake(target, r, "xarm")
    assert r.steps == ["arms"]


def test_a_calibration_lands_an_awake_arm_first_so_it_starts_from_rest():
    """A calibration wakes its arm at rest: one still awake where its last goal left it lands first, then is woken
    (2026-09-29: from a free-air touch 0.3 m out, every way to the station met joint_1's limit)."""
    try:
        target = backend.Target(backend.fleet.this_node(NMAP) or "", root="~/tatbot-ros-lanes/test")
    except backend.VerbError:
        pytest.skip("this node is not in config/nodes.json")
    arm = {"landed": False, "latched": False, "latch_reason": "none", "estop_ok": True, "controller_error": False}
    r = _Steps(_probe("hardware=real estop=udp page=stencil", {"xarm": arm}))
    backend.wake(target, r, "xarm", page=False, rest=True)
    assert r.steps == ["arms", "land xarm", "wake xarm", "ready"] and any("awake where" in t for t in r.said)
    r = _Steps(_probe("hardware=real estop=udp page=stencil", {"xarm": {**arm, "landed": True}}))
    backend.wake(target, r, "xarm", page=False, rest=True)
    assert r.steps == ["arms", "wake xarm", "ready"]
    r = _Steps("")  # no stack answering: the calibration itself reports it
    backend.wake(target, r, "xarm", page=False, rest=True)
    assert r.steps == ["arms"]


class _NotReady(_Steps):
    def step(self, label, argv, capture=False, stdin=None):
        if label == "ready":
            self.steps.append(label)
            raise backend.VerbError(1, "ready failed (exit 1)")
        return super().step(label, argv, capture, stdin)


def test_a_draw_that_cannot_get_ready_lands_the_arm_it_woke():
    try:
        target = backend.Target(backend.fleet.this_node(NMAP) or "", root="~/tatbot-ros-lanes/test")
    except backend.VerbError:
        pytest.skip("this node is not in config/nodes.json")
    arm = {"landed": True, "latched": False, "latch_reason": "none", "estop_ok": True, "controller_error": False}
    r = _NotReady(_probe("hardware=real estop=none page=stencil", {"xarm": arm}))
    with pytest.raises(backend.VerbError, match="ready failed"):
        backend.wake(target, r, "xarm")
    assert r.steps == ["arms", "wake xarm", "ready", "land xarm"]


class _Scripts(_Steps):
    """A _Steps that also keeps each step's command line."""

    def step(self, label, argv, capture=False, stdin=None):
        self.scripts = {**getattr(self, "scripts", {}), label: " ".join(argv)}
        return super().step(label, argv, capture, stdin)


@pytest.fixture
def local_target(monkeypatch):
    monkeypatch.setattr(backend.fleet, "load", lambda repo: {})
    monkeypatch.setattr(backend.fleet, "this_node", lambda nmap: "fixture")
    return backend.Target("fixture", root="~/tatbot-ros")


def test_a_draw_puts_the_viewer_back_on_live_and_goes_on_whatever_it_answers(monkeypatch):
    """A window off its live playhead goes blank once its memory cap drops that time, so a draw resets the viewer
    before the arm wakes. It is a display: a reset that fails, hangs or cannot start never stops the draw."""
    monkeypatch.setattr(backend.fleet, "load", lambda repo: {"arm": {"ssh": "u@arm", "roles": ["ros"]},
                                                             "other": {"ssh": "u@other", "roles": []}})
    monkeypatch.setattr(backend.fleet, "this_node", lambda nmap: "elsewhere")
    ran, said, answers = [], [], [SimpleNamespace(returncode=0, stderr="")]

    def run(argv, **kwargs):
        ran.append((argv, kwargs["timeout"]))
        answer = answers.pop()
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(backend.subprocess, "run", run)
    live = SimpleNamespace(dry=False, say=said.append)
    owner = backend.Target("arm")
    backend.viewer_live(owner, live)
    (argv, timeout), = ran
    assert argv[1:] == ["viewer", "reset"] and timeout == backend.VIEWER_RESET_S and len(said) == 1
    assert Path(argv[0]).name == "tatbot" and os.access(argv[0], os.X_OK)   # the launcher itself: a shell script
    for answer, why in ((SimpleNamespace(returncode=5, stderr="x\nviewer not answering\n"), "viewer not answering"),
                        (SimpleNamespace(returncode=1, stderr=""), "exit 1"),
                        (subprocess.TimeoutExpired("tatbot", 10.0), "timed out"), (OSError("no tatbot"), "no tatbot")):
        answers.append(answer)
        backend.viewer_live(owner, live)
        assert why in said[-1] and "the draw goes on" in said[-1]
    ran.clear()
    backend.viewer_live(owner, SimpleNamespace(dry=True, say=said.append))     # a dry run only names it
    assert said[-1].endswith("viewer reset")
    backend.viewer_live(backend.Target("arm", root="~/lane"), live)            # a lane's stack
    backend.viewer_live(backend.Target("other"), live)                         # another host's
    assert ran == []


def test_a_fixed_page_is_never_waited_for_on_the_bus():
    """Waking a landed arm waits for a measured page only when the stencil tracker supplies it: a fixed page
    never reaches the bus, so waiting for one failed every draw after the first on a fixed-page stack."""
    assert backend.page_on_bus("hardware=real estop=udp page=stencil")
    assert not backend.page_on_bus("hardware=real estop=udp page=fixed")
    assert backend.page_on_bus("")   # a stack.env from before TATBOT_ROS_EFFECTIVE waits, as it always did
    assert "page_watch" in backend.ready_wait("~/tatbot-ros", "xarm", True)
    fixed = backend.ready_wait("~/tatbot-ros", "xarm", False)
    assert "page_watch" not in fixed and fixed.rstrip().endswith("exit 0")
    try:
        target = backend.Target(backend.fleet.this_node(NMAP) or "", root="~/tatbot-ros-lanes/test")
    except backend.VerbError:
        pytest.skip("this node is not in config/nodes.json")
    arm = {"landed": True, "latched": False, "latch_reason": "none", "estop_ok": True, "controller_error": False}
    for page, waits in (("fixed", False), ("stencil", True)):
        r = _Scripts(_probe(f"hardware=real estop=udp page={page}", {"xarm": arm}))
        backend.wake(target, r, "xarm")
        assert r.steps == ["arms", "wake xarm", "ready"] and ("page_watch" in r.scripts["ready"]) is waits
        assert "client wake" in r.scripts["wake xarm"]


class _Woken(_Scripts):
    """A _Scripts whose `client wake` answers as the real one does once the arm is awake and free."""

    def __init__(self, probe: str, said: str):
        super().__init__(probe)
        self.said_by_wake = said

    def step(self, label, argv, capture=False, stdin=None):
        code, out = super().step(label, argv, capture, stdin)
        return (code, self.said_by_wake) if label.startswith("wake") else (code, out)


def test_a_wake_that_says_the_arm_is_free_is_not_polled_for_again():
    """`client wake` returns once the arm reports awake, unlatched, e-stop clear and unfaulted: what the ready step's
    status poll waited for again, ~4 s a command (2026-11-18). A draw still waits for a measured page, ending at the
    first; a calibration, or a fixed page, waits for nothing; any other answer is polled for as before."""
    assert backend.woke('{"ok": true, "arm": "xarm", "woken": true, "latched": false}\n')
    assert not backend.woke('{"ok": false, "arm": "xarm", "woken": true, "latched": true}')
    assert not backend.woke('{"ok": true, "arm": "xarm", "woken": false}') and not backend.woke("") \
        and not backend.woke("not json")
    page = backend.page_wait("~/tatbot-ros")
    assert "--until-measured" in page and "client status" not in page and page.startswith("source ~/tatbot-ros/env.sh")
    try:
        target = backend.Target(backend.fleet.this_node(NMAP) or "", root="~/tatbot-ros-lanes/test")
    except backend.VerbError:
        pytest.skip("this node is not in config/nodes.json")
    landed = {"landed": True, "latched": False, "latch_reason": "none", "estop_ok": True, "controller_error": False}
    free = '{"ok": true, "arm": "xarm", "woken": true, "latched": false, "message": "xarm: awake, holding its rest"}'
    r = _Woken(_probe("hardware=real estop=udp page=stencil", {"xarm": landed}), free)
    backend.wake(target, r, "xarm")
    assert r.steps == ["arms", "wake xarm", "ready"]
    assert "--until-measured" in r.scripts["ready"] and "client status" not in r.scripts["ready"]
    for effective, kwargs in (("page=fixed", {}), ("page=stencil", {"page": False, "rest": True})):
        r = _Woken(_probe(f"hardware=real estop=udp {effective}", {"xarm": landed}), free)
        backend.wake(target, r, "xarm", **kwargs)
        assert r.steps == ["arms", "wake xarm"]
    r = _Woken(_probe("hardware=real estop=udp page=stencil", {"xarm": landed}), "")
    backend.wake(target, r, "xarm")
    assert r.steps == ["arms", "wake xarm", "ready"] and "client status" in r.scripts["ready"]


def test_the_probes_go_on_when_systemd_does_not_answer():
    """A full system bus makes `systemctl is-active` print "Failed to ..."; that must not read as a stopped
    stack, or `up` restarts an arm that has not landed without landing it."""
    import subprocess

    check = backend.UNIT_UP.format(unit="x.service")
    fake = lambda out: f'systemctl() {{ echo "{out}"; }}; {check}'   # noqa: E731
    run = lambda out: subprocess.run(["bash", "-c", fake(out)]).returncode   # noqa: E731
    assert run("active") == 0
    assert run("Failed to retrieve unit state: No buffer space available") == 0
    assert run("inactive") != 0 and run("failed") != 0




def test_a_tracked_page_is_reported_in_the_set_up_pages_frame():
    """A page turned -90 deg in the base (its x along base -y): a pose 2 mm further along base -y and 1 mm along +x
    stands +2 mm along the page's x and +1 mm along its y, turned by the heading difference."""
    placed = [[0.0, 1.0, 0.0, 0.300], [-1.0, 0.0, 0.0, 0.070], [0.0, 0.0, 1.0, 0.040], [0.0, 0.0, 0.0, 1.0]]
    moved = backend.page_moved(placed, [301.0, 68.0, 40.0], [0.0, 0.0, -88.5])
    assert moved == {"x_mm": 2.0, "y_mm": 1.0, "turn_deg": 1.5}


def test_the_newest_run_goes_by_its_id_not_the_time_a_prune_left_on_an_old_one(tmp_path):
    logs, old, new = tmp_path / "tatbot-logs", "20261022T164432Z-node-aaaa", "20261105T202938Z-node-bbbb"
    for workflow in ("ros-draw", "ros-touch"):
        for run in (old, new):
            (logs / workflow / run).mkdir(parents=True)
            (logs / workflow / run / "page.json").write_text("{}")
        for path in (logs / workflow / old, logs / workflow / old / "page.json"):
            os.utime(path, (2e9, 2e9))
        (logs / workflow / "latest").symlink_to(old)

    def run(script):
        env = {**os.environ, "HOME": str(tmp_path), "TATBOT_LOG_ROOT": str(logs)}
        return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True).stdout

    status = run(backend.STATUS_SCRIPT.format(root=tmp_path, root_arg=tmp_path, unit_lines="", unit_up="false", arm=ARM))
    assert f"newest_run={new}" in status
    (tmp_path / "env.sh").write_text("")
    page = run(backend.PAGE_SCRIPT.format(root=tmp_path, seconds=0, timeout=1, arm="xarm"))
    assert f'"run": "{new}"' in page


def test_the_page_report_gives_the_set_up_surface_and_says_when_the_stencil_is_not_seen(capsys):
    placed = [[0.0, 1.0, 0.0, 0.309], [-1.0, 0.0, 0.0, 0.072], [0.0, 0.0, 1.0, 0.034], [0.0, 0.0, 0.0, 1.0]]
    sample = {"base_xyz_mm": [306.0, 73.0, 42.0], "base_rpy_deg": [0.0, 0.0, -90.0], "sigma_mm": 4.0}
    out = "\n".join([f"setup={json.dumps({'run': 'r1', 'used': placed})}", json.dumps(sample),
                     json.dumps({"summary": {"pattern_id": "p", "seconds": 5.0, "measured": 1, "lost": 0}})])
    backend.print_page(backend.page_report(out))
    text = capsys.readouterr().out
    assert "surface 34 mm up" in text and "overhead alone reads 42" in text and "73 mm left" in text
    lost = backend.page_report(json.dumps({"summary": {"pattern_id": "p", "seconds": 5.0, "measured": 0, "lost": 5}}))
    backend.print_page(lost)
    assert capsys.readouterr().out.startswith("stencil NOT seen: 0 of 5")


def test_the_page_report_lists_the_prints_other_sheets(capsys):
    page, spare = {"page": True, "arm_mm": 310, "markers": 19}, {"page": False, "arm_mm": 919, "markers": 20,
                                                                  "base_xy_mm": [400.4, -830.0]}
    sample = {"base_xyz_mm": [306.0, 73.0, 42.0], "base_rpy_deg": [0.0, 0.0, -90.0], "sigma_mm": 4.0,
              "sheets": [spare, page]}
    summary = {"summary": {"pattern_id": "p", "seconds": 5.0, "measured": 1, "lost": 0}}
    backend.print_page(backend.page_report("\n".join([json.dumps(sample), json.dumps(summary)])))
    assert "also in view, not the page: at 400,-830 mm (20 markers)" in capsys.readouterr().out
    lone = {**sample, "sheets": [page]}
    backend.print_page(backend.page_report("\n".join([json.dumps(lone), json.dumps(summary)])))
    assert "also in view" not in capsys.readouterr().out


def test_the_page_report_says_when_sheets_are_in_view_but_none_is_the_page(capsys):
    row = {"source": "lost", "sheets": [{"page": False, "arm_mm": 932, "markers": 21}]}
    summary = {"summary": {"pattern_id": "p", "seconds": 5.0, "measured": 0, "lost": 1}}
    backend.print_page(backend.page_report("\n".join([json.dumps(row), json.dumps(summary)])))
    text = capsys.readouterr().out
    assert text.startswith("stencil NOT placed: 1 sheet(s) of the print in view, none the page: 932 mm")
    assert "--sheet-at=X,Y chooses one" in text


def test_the_page_report_says_not_the_page_when_the_stacks_bridge_holds_none(capsys):
    """2026-11-22: page_watch chose the bottle's sheet afresh and said "tracked" while the running bridge still followed
    a spare that had left the view, and the session refused the page. The bridge's own page sources over the same
    seconds decide: none measured says the sheet is not the page and names --sheet-at there; any measured, or no
    reading of the bridge, reads as before."""
    sample = {"base_xyz_mm": [403.6, -22.4, 35.0], "base_rpy_deg": [0.0, 0.0, 10.0], "sigma_mm": 4.0}
    summary = json.dumps({"summary": {"pattern_id": "p", "seconds": 5.0, "measured": 1, "lost": 4}})
    for bridge, expect in (("bridge=2 2 2 2 2 ", "stencil NOT the page"), ("bridge=2 1 2 2 2 ", "stencil tracked"),
                           ("bridge=", "stencil tracked")):
        report = backend.page_report("\n".join([bridge, json.dumps(sample), summary]))
        backend.print_page(report)
        text = capsys.readouterr().out
        assert text.startswith(expect), (bridge, text)
        assert ("--sheet-at=404,-22 makes this sheet the page" in text) == (expect == "stencil NOT the page")


def test_a_setup_whose_process_died_reads_as_stopped_at_its_step(tmp_path, capsys):
    """10-13: the station agent's tool timeout killed a setup mid-touch; its meta still said running."""
    run = tmp_path / "20261013T140923Z-node-9d63"
    run.mkdir()
    (run / "meta.json").write_text(json.dumps({"status": "running", "started_at": "2026-10-13T14:09:23Z",
                                               "node": {"pid": 2 ** 22 + 12345}, "cmd": {"argv": ["x", "setup"]}}))
    (run / "console.log").write_text("\n".join([
        "# setup: restart with a fixed page", "# setup: register the arm to the D555", "hold 03: tags [3]",
        "# fit: 16 holds", "# setup: touch the station probe", "10:22:25 S1 search -p: no trigger within its retries"]))
    state = backend.setup_state(run)
    assert state["status"].startswith("stopped") and state["step"] == "touch the station probe"
    backend.print_setup_state(state)
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and out[1].startswith("  stopped at: touch the station probe -- 10:22:25")
    (run / "console.log").write_text("# setup: register the arm to the D555 3.8 min\n# setup: set the page up 3.3 min\n")
    meta = json.loads((run / "meta.json").read_text())
    (run / "meta.json").write_text(json.dumps({**meta, "status": "ok", "exit_code": 0,
                                               "ended_at": "2026-10-13T14:22:44Z"}))
    state = backend.setup_state(run)
    assert state["status"] == "ok" and state["minutes"] == 13.3 and state["done"][-1] == ("set the page up", 3.3)


def test_following_a_setup_prints_its_log_and_returns_its_exit_code(tmp_path, capsys):
    run = tmp_path / "20261013T151106Z-node-e0ff"
    run.mkdir()
    (run / "console.log").write_text("# setup: register the arm to the D555 3.8 min\n")
    (run / "meta.json").write_text(json.dumps({"status": "fail", "exit_code": 3, "started_at": "2026-10-13T15:11:06Z",
                                               "ended_at": "2026-10-13T15:20:00Z", "cmd": {"argv": ["x", "setup"]}}))
    assert backend.setup_follow(run) == 3
    assert "register the arm" in capsys.readouterr().out


@pytest.mark.parametrize("own_log", [True, False])
def test_a_setup_that_may_run_starts_its_own_session(monkeypatch, capsys, tmp_path, own_log):
    """Two launches can pass the busy check together. Only the new child's log acknowledges this launch."""
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    monkeypatch.setattr(backend, "ros_busy", lambda t: None)
    monkeypatch.setattr(backend, "ros_target", lambda: None)
    monkeypatch.setattr(backend.time, "sleep", lambda seconds: None)

    def start(argv, **kwargs):
        assert "--child" in argv and kwargs["start_new_session"]
        root = tmp_path / "ros-cli"
        root.mkdir()
        # The unrelated run sorts first and has already finished successfully.
        for run, owner, status in [("2000-other", os.getpid() + 1, "ok"), ("2000-child", os.getpid(), "running")]:
            if status == "running" and not own_log:
                continue
            (root / run).mkdir()
            (root / run / "meta.json").write_text(json.dumps({
                "cmd": {"argv": ["tatbot_ros.py", "setup", "--child"]}, "node": {"pid": owner}, "status": status,
                "exit_code": None if status == "running" else 0, "started_at": "2000-01-01T00:00:00Z"}))
        return SimpleNamespace(pid=os.getpid(), poll=lambda: None)

    monkeypatch.setattr(backend.subprocess, "Popen", start)
    monkeypatch.setattr(backend.sys, "argv", ["tatbot_ros.py", "setup", "--detach"])
    monkeypatch.setitem(backend.DETACH_WATCH_S, "setup", 0.0)
    ns = argparse.Namespace(detach=True, verb="setup")
    if not own_log:
        with pytest.raises(backend.VerbError, match="did not start a run log"):
            backend.setup_detach(ns, backend.Runner(False))
        return
    assert backend.setup_detach(ns, backend.Runner(False)) == 0
    assert "started in the background: run 2000-child" in capsys.readouterr().out


def test_a_running_setup_asked_again_soon_answers_in_one_line(tmp_path, monkeypatch, capsys):
    """10-13: the station's agent asked --progress 41 times in the first minutes of one setup."""
    import os

    run = tmp_path / "20261013T171034Z-node-00ce"
    run.mkdir()
    (run / "meta.json").write_text(json.dumps({"status": "running", "started_at": "2026-10-13T17:10:34Z",
                                               "node": {"pid": os.getpid()}, "cmd": {"argv": ["x", "setup"]}}))
    (run / "console.log").write_text("# setup: register the arm to the D555\nhold 03: tags [3]\n")
    monkeypatch.setattr(backend, "setup_runs", lambda verb="setup": [run])
    ns = argparse.Namespace(json=False, verb="setup")
    backend.setup_progress(ns, backend.Runner(False))
    first = capsys.readouterr().out.splitlines()
    assert first[0].startswith("calibration running") and "now: register the arm" in first[0]
    assert f"of about {backend.setup_minutes(None)} min" in first[0]
    assert "stop here" in first[1]
    backend.setup_progress(ns, backend.Runner(False))
    again = capsys.readouterr().out.splitlines()
    assert len(again) == 1 and again[0].startswith("unchanged: still register the arm")


def test_a_resumed_running_setup_reports_the_minutes_from_its_starting_step(tmp_path, capsys):
    """Progress used a stale 15-minute constant instead of SETUP_MIN from the run's --from step."""
    import os

    for name, argv in (("space", ["x", "setup", "--from", "page"]), ("eq", ["x", "setup", "--from=page"])):
        run = tmp_path / f"20261122T200000Z-node-{name}"
        run.mkdir()
        (run / "meta.json").write_text(json.dumps({"status": "running", "started_at": "2026-11-22T20:00:00Z",
                                                   "node": {"pid": os.getpid()}, "cmd": {"argv": argv}}))
        (run / "console.log").write_text("# setup: set the page up\n")
        state = backend.setup_state(run)
        assert state["from"] == "page"
        backend.print_setup_state(state)
        out = capsys.readouterr().out.splitlines()
        assert f"of about {backend.setup_minutes('page')} min" in out[0]


def test_a_drawing_reports_its_strokes_done(tmp_path, monkeypatch, capsys):
    """A draw runs in its own session like a setup; its progress counts strokes from the stack's own lines."""
    import os

    run = tmp_path / "20261013T200000Z-node-d0d0"
    run.mkdir()
    (run / "meta.json").write_text(json.dumps({"status": "running", "started_at": "2026-10-13T20:00:00Z",
                                               "node": {"pid": os.getpid()}, "cmd": {"argv": ["x", "draw", "--child"]}}))
    (run / "console.log").write_text("12:04:04 [-] run_start  20261013T200005Z-node-1aea 157 ops arms ['xarm']\n"
                                     "12:11:17 [right] op_done s0001 \n12:13:17 [right] op_done s0002 \n")
    monkeypatch.setattr(backend, "setup_runs", lambda verb="setup": [run])
    backend.setup_progress(argparse.Namespace(json=False, verb="draw"), backend.Runner(False))
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("drawing running") and "2 of 157 strokes done" in out[0]


def _draw_run(tmp_path, log: str, *, status="running", pid=None, argv=("x", "draw", "--child", "prog.json")):
    import os

    run = tmp_path / "20261014T002916Z-node-bd15"
    run.mkdir(exist_ok=True)
    meta = {"status": status, "started_at": "2026-10-14T00:29:16Z", "node": {"pid": pid or os.getpid()},
            "cmd": {"argv": list(argv)}}
    if status != "running":
        meta.update(exit_code=1, ended_at="2026-10-14T00:29:34Z")
    (run / "meta.json").write_text(json.dumps(meta))
    (run / "console.log").write_text(log)
    return run


@pytest.mark.parametrize("verb", ["draw", "setup"])
@pytest.mark.parametrize("mode", ["--progress", "--wait"])
def test_progress_and_wait_json_for_empty_and_populated_histories(tmp_path, monkeypatch, capsys, verb, mode):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    assert backend.main([verb, mode]) == 0
    assert capsys.readouterr().out == f"no {backend.OWN_SESSION[verb]} has run from this computer\n"
    assert backend.main([verb, mode, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"verb": verb, "run": None, "status": "no_run"}

    history = tmp_path / "ros-cli"
    history.mkdir()
    run = _draw_run(history, "", status="failed", argv=("x", verb, "--child"))
    assert backend.main([verb, mode, "--json"]) == (1 if mode == "--wait" else 0)
    state = json.loads(capsys.readouterr().out)
    assert (state["verb"], state["run"], state["status"], state["exit_code"]) == (verb, run.name, "failed", 1)


def test_a_paused_drawing_says_why_until_a_stroke_moves_on(tmp_path, capsys):
    """10-18: a draw paused off-plan for 16 min while nobody looked; the pause line is the stack's own words."""
    log = ("16:12:23 [-] run_start  20261018T201223Z-node-4704 115 ops arms ['xarm']\n"
           "16:17:54 [right] op_done s0007\n16:17:54 [right] 8/115 s0008 plan\n"
           "16:17:55 [right] pause s0008 track: the last strokes ended off the plan (s0006 2.4 mm). Hold it down\n"
           "16:17:55 [right] 8/115 s0008 paused\n")
    run = _draw_run(tmp_path, log, argv=("x", "draw", "--child", "/d/prepared/program.json",
                                         "--resume", "20261013T234612Z-node-bb82", "--from-op", "s0017"))
    state = backend.setup_state(run)
    assert state["held"].startswith("track: the last strokes ended off the plan") and state["ops_done"] == 1
    assert state["program"] == "/d/prepared/program.json" and state["resumes"] == "20261013T234612Z-node-bb82"
    backend.print_setup_state(state)
    assert "HELD: track: the last strokes" in capsys.readouterr().out
    (run / "console.log").write_text(log + "16:20:01 [right] 8/115 s0008 travel\n")
    assert backend.setup_state(run)["held"] is None


def test_a_drawing_that_ended_says_how_on_the_ros_node(tmp_path, capsys):
    log = ("20:06:57 [-] run_start  20261013T234628Z-node-3e58 430 ops arms ['xarm']\n"
           "20:08:44 [-] run_end  xarm: error: page moved 9.9 mm, 10.6 deg from the pose this run touched\n")
    state = backend.setup_state(_draw_run(tmp_path, log, status="fail"))
    assert state["ended"].startswith("error: page moved 9.9 mm") and state["held"] is None
    backend.print_setup_state(state)
    assert "ended on the ros node: error: page moved" in capsys.readouterr().out


def test_a_drawing_whose_land_was_refused_says_the_arm_holds_over_the_skin(tmp_path, capsys):
    """The land after the draw holds the arm over the skin when no lift off it plans (its sweep would cross the skin);
    the station called that arm "awake and holding (normal)" and said it lands after a stop."""
    log = ("20:06:57 [-] run_start  20261013T234628Z-node-3e58 4 ops arms ['xarm']\n"
           "20:08:44 [-] run_end  xarm: complete\n"
           '{"ok": false, "landed": [false], "message": "xarm: not landing: no lift off the skin plans from here"}\n')
    run = _draw_run(tmp_path, log, status="fail")
    state = backend.setup_state(run)
    assert state["ended"] == "complete" and state["not_landed"] == "xarm: not landing: no lift off the skin plans from here"
    backend.print_setup_state(state)
    assert "NOT LANDED, the arm holds over the skin: xarm: not landing" in capsys.readouterr().out
    (run / "console.log").write_text(log.replace('"ok": false, "landed": [false]', '"ok": true, "landed": [true]'))
    assert backend.setup_state(run)["not_landed"] is None


def test_a_drawing_at_a_cartridge_swap_is_held_until_the_swap_is_handed_on(tmp_path, capsys):
    """2026-11-21: `client draw` waited for Fn+Enter after its run_end while --progress said it was running."""
    log = ("15:49:27 [-] run_start  20261121T204927Z-node-085e 8 ops arms ['xarm']\n"
           "15:52:31 [xarm] pause t0004 fit true_black (lutin-3rl-bugpin, resource black_3rl) on the xarm arm, then "
           "resume: tatbot ros draw <program> --resume 20261121T204927Z-node-085e\n"
           "15:52:38 [-] run_end  xarm: landed (fit true_black (lutin-3rl-bugpin, resource black_3rl) on the xarm arm)\n"
           "15:52:39 [xarm] cartridge swap t0004 (black_3rl): fit the lutin-3rl-bugpin, then press Fn+Enter on the "
           "station keyboard (Ctrl-C leaves it to: tatbot ros cartridge fit lutin-3rl-bugpin)\n")
    run = _draw_run(tmp_path, log)
    state = backend.setup_state(run)
    assert state["held"] == "cartridge swap: fit the lutin-3rl-bugpin, then press Fn+Enter on the station keyboard"
    backend.print_setup_state(state)
    assert "HELD: cartridge swap: fit the lutin-3rl-bugpin" in capsys.readouterr().out
    (run / "console.log").write_text(log + '{"swapped": {"arm": "xarm", "op": "t0004"}, "next": "..."}\n')
    assert backend.setup_state(run)["held"] is None


def _waited(monkeypatch, tmp_path, states, *, wait=60.0, clock_step=1.0):
    """`--wait` over a run whose state reads `states` in turn (the last repeating), on a clock `clock_step` s a read."""
    run = _draw_run(tmp_path, "")
    reads = iter(states)
    last = {}

    def state(_run):
        last["s"] = next(reads, last.get("s"))
        return {"run": run.name, "verb": "draw", "minutes": 1.0, "done": [], "error": None, "ended": None,
                "not_landed": None, "exit_code": None, "held": None, "step": "1 of 8 strokes done", **last["s"]}

    clock = iter(range(0, 10_000, int(clock_step)))
    monkeypatch.setattr(backend, "setup_runs", lambda verb="setup": [run])
    monkeypatch.setattr(backend, "setup_state", state)
    monkeypatch.setattr(backend.time, "sleep", lambda s: None)
    monkeypatch.setattr(backend.time, "monotonic", lambda: float(next(clock)))
    return backend.setup_wait(argparse.Namespace(verb="draw", wait=wait, json=False), backend.Runner(False))


def test_a_wait_returns_the_drawings_exit_code_once_its_process_ended(tmp_path, monkeypatch, capsys):
    """2026-11-21: an agent waited for the draw's last line in a tail of its log and sat ten minutes past its end."""
    running = {"status": "running"}
    ended = {"status": "ok", "exit_code": 0, "ended": "complete", "step": "8 of 8 strokes done"}
    assert _waited(monkeypatch, tmp_path, [running, running, ended]) == 0
    assert "drawing 20261014T002916Z-node-bd15: ok" in capsys.readouterr().out
    failed = {"status": "fail", "exit_code": 1, "ended": "error: page moved 9.9 mm"}
    assert _waited(monkeypatch, tmp_path, [running, failed]) == 1


def test_a_wait_returns_busy_on_a_new_hold_and_waits_out_the_one_it_started_in(tmp_path, monkeypatch, capsys):
    swap = "cartridge swap: fit the lutin-3rl-bugpin, then press Fn+Enter on the station keyboard"
    running, held = {"status": "running"}, {"status": "running", "held": swap}
    assert _waited(monkeypatch, tmp_path, [running, held]) == backend.EXIT_BUSY
    out = capsys.readouterr().out
    assert f"HELD: {swap}" in out and "tell them this line" in out
    done = {"status": "ok", "exit_code": 0, "ended": "complete"}
    assert _waited(monkeypatch, tmp_path, [held, held, running, done]) == 0   # told, then waited on to its end
    assert _waited(monkeypatch, tmp_path, [held, running, held]) == backend.EXIT_BUSY   # a hold after the release


def test_a_wait_that_runs_out_of_time_says_the_run_goes_on(tmp_path, monkeypatch, capsys):
    assert _waited(monkeypatch, tmp_path, [{"status": "running"}], wait=5.0) == backend.EXIT_BUSY
    assert "still running after 5 s" in capsys.readouterr().out.splitlines()[-1]


def test_a_detached_drawing_that_fails_at_once_says_so(tmp_path, monkeypatch, capsys):
    """10-14: three resumes failed 20 s in; `--detach` had said "started in the background" each time."""
    log = "20:29:31 [-] run_end  _: error: [Errno 2] No such file or directory: 'program.json'\n"
    run = _draw_run(tmp_path, log, status="fail")
    assert backend.detach_report(run, "draw") == 1
    out = capsys.readouterr().out
    assert out.startswith("the drawing did NOT start") and "No such file" in out


def test_a_detached_drawing_returns_once_the_ros_node_took_it(tmp_path, capsys):
    run = _draw_run(tmp_path, "12:04:04 [-] run_start  20261013T200005Z-node-1aea 157 ops arms ['xarm']\n")
    assert backend.detach_report(run, "draw") == 0
    assert "the ros node took it, 157 ops" in capsys.readouterr().out


def test_detach_report_returns_zero_when_a_detached_run_finishes_cleanly(tmp_path, capsys):
    """A fast detached draw or setup that exits 0 before DETACH_WATCH_S must report success, not exit 1."""
    run = _draw_run(tmp_path, "12:04:04 [-] run_start  20261013T200005Z-node-1aea 1 ops arms ['xarm']\n"
                              "12:04:10 [-] run_end  xarm: complete\n", status="ok")
    meta = json.loads((run / "meta.json").read_text())
    (run / "meta.json").write_text(json.dumps({**meta, "exit_code": 0}))
    assert backend.detach_report(run, "draw") == 0
    out = capsys.readouterr().out
    assert "did NOT start" not in out and "drawing 20261014T002916Z-node-bd15: ok" in out


def test_detach_report_retries_transient_unreadable_meta_until_deadline(tmp_path, monkeypatch, capsys):
    """A transient read error on the first poll must not end the watch loop early and hide an immediate failure."""
    run = _draw_run(tmp_path, "tatbot ros draw: bad program\n", status="fail")
    meta = json.loads((run / "meta.json").read_text())
    (run / "meta.json").write_text(json.dumps({**meta, "exit_code": 2}))
    real_state = backend.setup_state
    calls = {"n": 0}

    def flaky_state(path):
        calls["n"] += 1
        if calls["n"] == 1:
            raise json.JSONDecodeError("truncated", "", 0)
        return real_state(path)

    sleeps: list[float] = []
    monkeypatch.setattr(backend, "setup_state", flaky_state)
    monkeypatch.setattr(backend.time, "monotonic", lambda: sum(sleeps))
    monkeypatch.setattr(backend.time, "sleep", sleeps.append)
    monkeypatch.setitem(backend.DETACH_WATCH_S, "draw", 5.0)
    assert backend.detach_report(run, "draw") == 2
    assert calls["n"] == 2 and "did NOT start" in capsys.readouterr().out


@pytest.mark.parametrize("read_initial_running", [False, True])
def test_detach_cannot_confirm_an_unreadable_run(tmp_path, monkeypatch, capsys, read_initial_running):
    run = _draw_run(tmp_path, "")
    meta = run / "meta.json"
    if not read_initial_running:
        meta.write_text("{")
    clock = []
    monkeypatch.setitem(backend.DETACH_WATCH_S, "draw", 1.0)
    monkeypatch.setattr(backend.time, "monotonic", lambda: sum(clock))

    def sleep(seconds):
        clock.append(seconds)
        meta.write_text("{")

    monkeypatch.setattr(backend.time, "sleep", sleep)
    assert backend.detach_report(run, "draw") == 1
    out = capsys.readouterr().out
    assert run.name in out and "started in the background" not in out


def test_detach_requires_a_clean_status_for_a_zero_exit(tmp_path):
    run = _draw_run(tmp_path, "", status="fail")
    path = run / "meta.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "exit_code": 0}))
    assert backend.detach_report(run, "draw") == 1


def test_a_setup_resumes_at_the_step_it_names_and_keeps_the_stencil_restart(capsys, monkeypatch, local_target):
    """2026-10-16: three setups re-ran ten minutes of registration for a later step's failure."""
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    assert backend.main(["--dry-run", "setup", "--hardware", "real", "--estop", "udp",
                         "--relay-addr", "relay.example", "--from", "gauge"]) == 0
    out = capsys.readouterr().out
    steps = [line.split("# setup: ", 1)[1] for line in out.splitlines()
             if line.startswith("# setup: ") and not line.endswith(" min")]
    assert steps == ["restart on the stencil", "measure the wrist gauge on the probe's top",
                     "set the page up"]
    launches = [line for line in out.splitlines() if "ros2 launch tatbot_bringup stack.launch.py" in line]
    assert len(launches) == 1 and "page_source:=stencil" in launches[0]
    assert backend.main(["--dry-run", "setup", "--hardware", "real", "--estop", "udp",
                         "--relay-addr", "relay.example", "--from", "page"]) == 0
    out = capsys.readouterr().out   # the page alone: one restart, on the drawing gains
    steps = [line.split("# setup: ", 1)[1] for line in out.splitlines()
             if line.startswith("# setup: ") and not line.endswith(" min")]
    launches = [line for line in out.splitlines() if "ros2 launch tatbot_bringup stack.launch.py" in line]
    assert steps == ["restart on the stencil", "set the page up"] and len(launches) == 1 and "tuning:=" not in launches[0]


def test_a_setup_keeps_the_wrist_cameras_registration_not_the_tags(capsys, monkeypatch, local_target):
    """2026-10-22: the agent's calibration adopted the wrist tags' registration, which put the station 9 mm low;
    the tags' now only aims the wrist's, which is the one kept."""
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    backend.main(["--dry-run", "setup", "--hardware", "real", "--estop", "udp", "--relay-addr", "relay.example"])
    out = capsys.readouterr().out   # (the height step stops it here: this fleet names no relay node)
    steps = [line.split("# setup: ", 1)[1] for line in out.splitlines()
             if line.startswith("# setup: ") and not line.endswith(" min")]
    assert steps[:5] == ["restart with a fixed page", "register the arm to the D555", "restart on the stencil",
                         "register the D555 through the wrist", "touch the station probe"]
    overhead = next(line for line in out.splitlines() if "tatbot_calib overhead" in line)
    assert "--adopt" in overhead and "--pattern" in overhead
    backend.main(["--dry-run", "setup", "--hardware", "real", "--estop", "udp", "--relay-addr", "relay.example",
                  "--from", "overhead"])
    steps = [line.split("# setup: ", 1)[1] for line in capsys.readouterr().out.splitlines()
             if line.startswith("# setup: ") and not line.endswith(" min")]
    assert steps[:2] == ["restart on the stencil", "register the D555 through the wrist"]


def test_a_setup_hands_every_step_the_prints_full_id(capsys, monkeypatch, local_target):
    """2026-11-10: `setup --pattern 981a6476` restarted the stack on the print (up resolves the digits) but handed calib
    overhead the digits, which it does not resolve: "no fiducial tile '981a6476' is installed", the setup stopped."""
    full = "stencil-981a6476" + "0" * 56
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    monkeypatch.setattr(backend, "installed_pattern", lambda t, r, pattern: full)
    backend.main(["--dry-run", "setup", "--hardware", "real", "--estop", "udp", "--relay-addr", "relay.example",
                  "--pattern", "981a6476", "--from", "overhead"])
    out = capsys.readouterr().out
    overhead = next(line for line in out.splitlines() if "tatbot_calib overhead" in line)
    assert f"--pattern {full}" in overhead
    assert all(f"pattern_id:={full}" in line for line in out.splitlines() if "stack.launch.py" in line)


def test_a_station_fix_asks_a_just_restarted_d555_owner_again(monkeypatch, local_target):
    """2026-10-22: the agent's setup fixed the station 9 s after the tags' adoption restarted the D555's owner."""
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    monkeypatch.setattr(backend.time, "sleep", lambda s: None)
    codes, said = [5, 5, 0], []

    class Runner:
        dry = False

        def step(self, label, argv, **kw):
            code = codes.pop(0)
            if code:
                raise backend.VerbError(code, "no frame")
            return 0, '{"ok": true, "run_dir": "/runs/fix"}'

        def say(self, text):
            said.append(text)

    assert backend.station_fix("", Runner()) == "/runs/fix"
    assert len(said) == 2 and "again" in said[0]
    codes[:] = [3]
    with pytest.raises(backend.VerbError) as error:   # a station the D555 cannot measure is not asked again
        backend.station_fix("", Runner())
    assert error.value.code == 3 and not codes


def test_a_gauge_its_holds_do_not_agree_on_keeps_the_installed_one_and_the_setup_goes_on(monkeypatch, local_target):
    """2026-10-22: the station agent's setup stopped at the gauge (known to 1.17 mm, 0.25 wanted), its page unset."""
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    ran, said, gauge_file = [], [], ["yes"]
    r = SimpleNamespace(dry=False, say=said.append, step=lambda label, command, **kw: (0, gauge_file[0] + "\n"))
    monkeypatch.setattr(backend, "wake", lambda *a, **k: None)
    monkeypatch.setattr(backend, "run_cancellable", lambda *a: ran.append("page") or 0)

    def calib(ns, runner):
        ran.append(ns.action + (" --adopt" if ns.adopt else ""))
        if ns.action == "gauge":
            raise backend.VerbError(3, "gauge failed (exit 3)")
        return 0

    monkeypatch.setattr(backend, "calib", calib)
    ns = SimpleNamespace(arm="xarm", ee_tool=None, pattern=None)
    steps = {label: body for _, label, body in backend.setup_steps(ns, r, local_target, {})}
    assert steps["measure the wrist gauge on the probe's top"]() == 0 and "installed gauge stays" in said[-1]
    assert steps["set the page up"]() == 0 and ran == ["gauge", "page"]
    gauge_file[0] = "no"   # a camera's first gauge file: the wrist hand-eye's, adopted, before the gauge refines it
    ran.clear()
    assert steps["measure the wrist gauge on the probe's top"]() == 0 and ran == ["wristcam --adopt", "gauge"]
    gauge_file[0] = "yes"

    def broken(ns, runner):
        raise backend.VerbError(1, "gauge failed (exit 1)")

    monkeypatch.setattr(backend, "calib", broken)   # anything else still stops the setup
    with pytest.raises(backend.VerbError):
        steps["measure the wrist gauge on the probe's top"]()


def test_a_stated_heading_goes_to_the_station_touch_alone(monkeypatch, local_target):
    """The station touch's heading is every dip's and rinse's after it. On 2026-11-21 set-up could take none, and the
    touch at -45 deg was run by hand."""
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    sent = []
    monkeypatch.setattr(backend, "calib", lambda ns, runner: sent.append((ns.action, ns.heading_deg)) or 0)
    r = SimpleNamespace(dry=False, say=lambda text: None, step=lambda label, command, **kw: (0, "yes\n"))
    for stated, heading in ((-45.0, "-45"), (None, "")):
        sent.clear()
        ns = SimpleNamespace(arm="xarm", ee_tool=None, pattern=None, heading_deg=stated)
        steps = {label: body for _, label, body in backend.setup_steps(ns, r, local_target, {})}
        for label in ("touch the station probe", "measure the ball's height", "measure the wrist gauge on the probe's top"):
            steps[label]()
        assert sent == [("run", heading), ("height", ""), ("gauge", "")]


UNREACHABLE = "the palette camera's node cam cannot be reached from here"


def _setup_from_station(monkeypatch, local_target, *, unreachable: str, session_camera: str = "wrist_1",
                        height_code: int = 0, gauge_error: backend.VerbError | None = None):
    """`tatbot ros setup --from station`, as rig recover's Stage 2 runs it, with every step's body recorded;
    `gauge_error` is what calib gauge raises."""
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    monkeypatch.setattr(backend, "palette_camera_unreachable", lambda runner: unreachable, raising=False)
    monkeypatch.setattr(backend, "stack_defaults", lambda: {"session_camera": session_camera})
    monkeypatch.setattr(backend, "up", lambda ns, runner: 0)
    monkeypatch.setattr(backend, "wake", lambda *a, **k: None)
    ran, said = [], []
    monkeypatch.setattr(backend, "run_cancellable", lambda *a: ran.append(("page", "")) or 0)

    def calib(ns, runner):
        ran.append((ns.action, ns.camera))
        if ns.action == "gauge" and gauge_error is not None:
            raise gauge_error
        return height_code if ns.action == "height" else 0

    monkeypatch.setattr(backend, "calib", calib)
    r = SimpleNamespace(dry=False, say=said.append, step=lambda label, command, **kw: (0, "yes\n"))
    ns = SimpleNamespace(arm=ARM, ee_tool=None, pattern=None, heading_deg=None, start="station",
                         hardware="real", estop="udp", relay_addr=None, rerun=False)

    def timed(label, body):
        if code := body() or 0:
            raise backend.VerbError(code, f"{label} failed (exit {code})")

    return ns, ran, said, lambda: backend.run_setup_steps(ns, backend.setup_steps(ns, r, local_target, {}), timed)


def test_setup_from_station_measures_the_height_with_the_palette_camera_when_it_can_reach_it(monkeypatch,
                                                                                             local_target):
    _, ran, said, run = _setup_from_station(monkeypatch, local_target, unreachable="")
    run()
    assert ran == [("run", ""), ("height", ""), ("gauge", ""), ("page", "")]


def test_setup_from_station_reads_the_height_through_the_wrist_gauge_when_the_palette_camera_is_unreachable(
        monkeypatch, local_target):
    """2026-12-06: rig recover's Stage 2 ran setup from a node with no host key for the palette camera's, and its
    sweep stopped at the first still. The session camera's gauge measures the height instead, and the gauge is not
    fitted against that reading (calib gauge refuses one it read itself): the installed gauge stays, the page is set."""
    _, ran, said, run = _setup_from_station(monkeypatch, local_target, unreachable=UNREACHABLE)
    run()
    assert ran == [("run", ""), ("height", "wrist_1"), ("page", "")]
    assert any(UNREACHABLE in line and "calib height --camera wrist_1" in line for line in said)
    assert any("installed gauge stays" in line for line in said)


def test_a_wrist_gauge_height_that_fails_stops_the_setup_at_the_height_step(monkeypatch, local_target):
    _, ran, _, run = _setup_from_station(monkeypatch, local_target, unreachable=UNREACHABLE, height_code=3)
    with pytest.raises(backend.VerbError) as error:
        run()
    assert error.value.code == 3 and "--from height" in str(error.value)
    assert ran == [("run", ""), ("height", "wrist_1")]


def test_an_unreachable_palette_camera_with_no_session_camera_stops_before_any_height(monkeypatch, local_target):
    _, ran, _, run = _setup_from_station(monkeypatch, local_target, unreachable=UNREACHABLE, session_camera="")
    with pytest.raises(backend.VerbError) as error:
        run()
    assert error.value.code == backend.EXIT_UNREACHABLE and UNREACHABLE in str(error.value)
    assert ran == [("run", "")]


@pytest.mark.parametrize("code", [1, backend.EXIT_UNREACHABLE])
def test_a_calib_gauge_that_raises_stops_the_setup_at_the_gauge_step(monkeypatch, local_target, code):
    """Anything but calib's exit-3 refusal stops the setup at the gauge step in the raised error's own words."""
    error = backend.VerbError(code, "gauge: ssh could not reach the node (exit 255)" if code != 1 else
                              "the gauge's holds left no reading")
    ns, ran, _, run = _setup_from_station(monkeypatch, local_target, unreachable="", gauge_error=error)
    with pytest.raises(backend.VerbError) as stopped:
        run()
    assert stopped.value.code == code and stopped.value.__cause__ is error
    resume = f"tatbot ros setup {shlex.join(backend.resume_flags(ns))} --from gauge --detach"
    assert str(stopped.value) == f"{error}; once fixed, resume from this step: {resume}"
    assert ran == [("run", ""), ("height", ""), ("gauge", "")]     # the page is never set up


def test_a_calib_gauge_refusal_keeps_the_installed_gauge_and_sets_the_page_up(monkeypatch, local_target):
    _, ran, said, run = _setup_from_station(monkeypatch, local_target, unreachable="",
                                            gauge_error=backend.VerbError(3, "gauge failed (exit 3)"))
    run()
    assert ran == [("run", ""), ("height", ""), ("gauge", ""), ("page", "")]
    assert any("installed gauge stays" in line for line in said)


def test_palette_camera_unreachable_names_only_an_ssh_that_could_not_reach_the_node(monkeypatch):
    monkeypatch.setattr(backend.fleet, "load", lambda repo: {"cam": {"ssh": "u@cam", "roles": ["estop-relay"]},
                                                             "here": {"ssh": "u@here", "roles": []}})
    monkeypatch.setattr(backend.fleet, "this_node", lambda nmap: "here")
    asked = []

    def step_with(code):
        def step(label, argv, **kw):
            asked.append((label, argv))
            if code:
                raise backend.VerbError(code, f"{label}: ssh could not reach the node (exit 255)")
            return 0, ""
        return SimpleNamespace(dry=False, say=lambda text: None, step=step)

    assert backend.palette_camera_unreachable(step_with(0)) == ""
    # one bounded, non-interactive ssh: a node that asks for a password or never answers fails it in 10 s, not hangs
    assert asked == [("palette camera", ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "u@cam", "true"])]
    assert backend.palette_camera_unreachable(step_with(backend.EXIT_UNREACHABLE)) == UNREACHABLE
    for code in (1, backend.EXIT_GATE):    # a reached node whose `true` failed is not an unreachable one
        with pytest.raises(backend.VerbError) as error:
            backend.palette_camera_unreachable(step_with(code))
        assert error.value.code == code
    monkeypatch.setattr(backend.fleet, "load", lambda repo: {})   # no camera described: the sweep says so itself
    assert backend.palette_camera_unreachable(step_with(backend.EXIT_UNREACHABLE)) == ""


def test_palette_camera_unreachable_asks_nothing_of_a_local_camera_or_a_dry_run(monkeypatch, capsys):
    monkeypatch.setattr(backend.fleet, "load", lambda repo: {"cam": {"ssh": "u@cam", "roles": ["estop-relay"]}})
    monkeypatch.setattr(backend.fleet, "this_node", lambda nmap: "cam")
    asked = []
    r = SimpleNamespace(dry=False, say=lambda text: None, step=lambda label, argv, **kw: asked.append(argv) or (0, ""))
    assert backend.palette_camera_unreachable(r) == "" and asked == []    # this node is the camera's (cam.local)

    def no_child(*a, **k):
        raise AssertionError("a dry run started a child")

    monkeypatch.setattr(backend.fleet, "this_node", lambda nmap: "here")
    monkeypatch.setattr(backend.subprocess, "Popen", no_child)
    assert backend.palette_camera_unreachable(backend.Runner(True)) == ""   # r.dry: named, never run
    assert "[palette camera] ssh -o BatchMode=yes -o ConnectTimeout=10 u@cam true" in capsys.readouterr().out


def test_a_failed_setup_step_says_how_to_resume_there(monkeypatch):
    ns = argparse.Namespace(arm="xarm", hardware="real", estop="udp", relay_addr=None, pattern=None,
                            arms=None, rerun=True)
    assert backend.resume_flags(ns) == ["--hardware", "real", "--estop", "udp", "--rerun"]


# --- sim lanes: the ros-sim owner, a container, never the ros node -------------------------------------------------
HAS_SIM_NODE = len(nodes.nodes_with(NMAP, "ros-sim")) == 1
needs_sim_fleet = pytest.mark.skipif(not (HAS_SIM_NODE and HAS_ROS_NODE), reason=(
    "config/nodes.json names no single ros-sim and ros node" if NMAP else "needs a described fleet (config/nodes.json)"))


def test_a_sim_lane_comes_only_from_the_lane_variable(monkeypatch):
    monkeypatch.delenv("TATBOT_ROS_LANE", raising=False)
    assert backend.sim_lane() is None and backend.sim_lane("real") is None
    with pytest.raises(backend.VerbError) as error:   # an implicit lane: the next `ros down` would stop the live stack
        backend.sim_lane("sim")
    assert error.value.code == backend.EXIT_USAGE and "TATBOT_ROS_LANE" in str(error.value)
    monkeypatch.setenv("TATBOT_ROS_LANE", "3")
    assert backend.sim_lane() == 3 and backend.sim_lane("sim") == 3
    for hardware in ("real", "fake", "mock"):   # a lane is never a way onto real or fake hardware
        with pytest.raises(backend.VerbError) as error:
            backend.sim_lane(hardware)
        assert error.value.code == backend.EXIT_USAGE
    for bad in ("40", "-1", "x"):
        monkeypatch.setenv("TATBOT_ROS_LANE", bad)
        with pytest.raises(backend.VerbError):
            backend.sim_lane()


@needs_sim_fleet
def test_a_sim_lane_targets_the_ros_sim_owner_in_its_container(monkeypatch):
    for name in ("TATBOT_ROS_NODE", "TATBOT_ROS_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TATBOT_ROS_LANE", "2")
    t = backend.ros_target()
    assert t.node == nodes.require_role(NMAP, "ros-sim") != nodes.require_role(NMAP, "ros")
    assert (t.root_arg, t.domain, t.port, t.lane) == ("~/tatbot-ros-sim/2", "62", "7462", 2)
    assert t.container and not t.production and t.units == ("tatbot-ros-sim-2",)
    assert t.sim_endpoint == "tcp://127.0.0.1:7654"
    inner = t.shell("source $HOME/tatbot-ros-sim/2/env.sh && ros2 node list")[-1]
    assert inner.startswith("$HOME/tatbot-ros-sim/2/repo/containers/ros-sim/run.sh exec $HOME/tatbot-ros-sim/2 '")
    assert "run.sh" not in t.host("true")[-1]
    assert backend.stack_up(t) == "pgrep -f '[s]tack.launch.py' >/dev/null"   # never its own command line
    assert "systemctl" not in backend.unit_lines(t)
    monkeypatch.setenv("TATBOT_ROS_NODE", nodes.require_role(NMAP, "ros"))   # never the ros node
    with pytest.raises(backend.VerbError) as error:
        backend.ros_target()
    assert error.value.code == backend.EXIT_WRONG_NODE
    monkeypatch.delenv("TATBOT_ROS_LANE")
    monkeypatch.delenv("TATBOT_ROS_NODE")
    plain = backend.ros_target()
    assert not plain.container and plain.node == nodes.require_role(NMAP, "ros")
    assert backend.stack_up(plain) == backend.UNIT_UP.format(unit="tatbot-ros.service")


def sim_dry_run(capsys, *argv, lane: str | None = None, monkeypatch=None) -> tuple[int, str]:
    for name in ("TATBOT_ROS_NODE", "TATBOT_ROS_ROOT", "TATBOT_ROS_LANE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TATBOT_NODE", "operator.invalid")   # never the ros-sim owner, where --config must exist
    if lane is not None:
        monkeypatch.setenv("TATBOT_ROS_LANE", lane)
    code = backend.main(["--dry-run", *argv])
    captured = capsys.readouterr()
    return code, captured.out + captured.err


@needs_sim_fleet
def test_up_hardware_sim_routes_to_the_ros_sim_owner_and_prints_the_container_command(capsys, monkeypatch):
    ros_ssh = nodes.ssh_target(NMAP, nodes.require_role(NMAP, "ros"))
    code, out = sim_dry_run(capsys, "up", "--hardware", "sim", "--config", "/srv/run/inputs/stack.yaml", lane="0",
                            monkeypatch=monkeypatch)
    assert code == 0, out
    assert "sim lane 0, container tatbot-ros-sim-0" in out
    assert "$HOME/tatbot-ros-sim/0/repo/containers/ros-sim/run.sh up $HOME/tatbot-ros-sim/0 --mount /srv/run/inputs" in out
    args = "hardware:=sim config:=/srv/run/inputs/stack.yaml sim_endpoint:=tcp://127.0.0.1:7650 rerun:=false"
    assert f"TATBOT_ROS_ARGS={args} (on stdin)" in out
    assert "tatbot-ci-job-*" in out and "label=tatbot.ci.run" in out   # CI first
    assert (ros_ssh or "\0") not in out and "systemd-run" not in out and "sudo" not in out
    code, out = sim_dry_run(capsys, "up", "--hardware", "sim", "--config", "/srv/x/stack.yaml", lane="5",
                            monkeypatch=monkeypatch)
    assert code == 0 and "ROS_DOMAIN_ID 65, router 127.0.0.1:7465, sim server tcp://127.0.0.1:7660" in out
    assert "machine relay udp://127.0.0.1:7661" in out


@needs_sim_fleet
@pytest.mark.parametrize("argv,lane", [
    (["up", "--hardware", "sim", "--config", "/x/stack.yaml"], None),             # no TATBOT_ROS_LANE
    (["up", "--hardware", "sim"], "0"),                                           # no --config
    (["up", "--hardware", "sim", "--config", "stack.yaml"], "0"),                 # not absolute
    (["up", "--hardware", "sim", "--config", "/x/stack.yaml", "--estop", "udp"], "0"),
    (["up", "--hardware", "sim", "--config", "/x/stack.yaml", "--rerun"], "0"),
    (["up", "--hardware", "real"], "1"),                                          # a lane is sim only
    (["up", "--config", "/x/stack.yaml"], None),                                  # --config is a lane's
    (["deploy", "--units"], "1"),
])
def test_sim_lane_misuse_is_refused_before_anything_runs(capsys, monkeypatch, argv, lane):
    code, out = sim_dry_run(capsys, *argv, lane=lane, monkeypatch=monkeypatch)
    assert code == backend.EXIT_USAGE, out
    assert "[" not in out.split("tatbot ros")[0]   # no step printed


@needs_sim_fleet
def test_a_sim_lanes_deploy_down_status_and_logs_stay_in_its_container(capsys, monkeypatch):
    code, out = sim_dry_run(capsys, "deploy", lane="1", monkeypatch=monkeypatch)
    assert code == 0, out
    assert "containers/ros-sim" in out and "run.sh build $HOME/tatbot-ros-sim/1" in out
    assert "source /opt/ros/jazzy/setup.bash" not in out and "sudo" not in out
    code, out = sim_dry_run(capsys, "down", lane="1", monkeypatch=monkeypatch)
    assert code == 0 and "run.sh down $HOME/tatbot-ros-sim/1" in out and "systemctl stop" not in out
    code, out = sim_dry_run(capsys, "status", lane="1", monkeypatch=monkeypatch)
    assert code == 0 and "run.sh exec $HOME/tatbot-ros-sim/1" in out and "tatbot-ros-sim-1=" in out
    code, out = sim_dry_run(capsys, "logs", "last", lane="1", monkeypatch=monkeypatch)
    assert code == 0 and "run.sh exec $HOME/tatbot-ros-sim/1" in out


def test_a_sim_lane_never_lands_on_the_ros_node_even_if_nodes_json_puts_it_there(monkeypatch):
    """2026-10-18: no sim lanes on the ros node. A nodes.json that gave the ros owner the
    ros-sim role too is refused, not obeyed."""
    for name in ("TATBOT_ROS_NODE", "TATBOT_ROS_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TATBOT_ROS_LANE", "0")
    monkeypatch.setattr(backend, "owner", lambda role: "same-node")
    with pytest.raises(backend.VerbError) as error:
        backend.ros_target()
    assert error.value.code == backend.EXIT_WRONG_NODE and "never runs on the ros node" in str(error.value)


def _views(monkeypatch, tmp_path, **given):
    """backend.views on a stand-in remote ros node: what it runs there and what it fetches."""
    ran, steps = [], []
    target = SimpleNamespace(local=False, ssh="user@ros", node="ros")
    monkeypatch.setattr(backend, "ros_target", lambda: target)
    monkeypatch.setattr(backend, "wake", lambda t, r, arm: steps.append(("wake", arm)))
    monkeypatch.setattr(backend, "run_cancellable", lambda t, command, r: ran.append(command) or 0)
    runner = SimpleNamespace(dry=False, say=lambda text: None,
                             step=lambda label, argv, **kw: steps.append((label, argv)) or (0, ""))
    ns = SimpleNamespace(arm="xarm", label="card-p0001-run-01-before", points="-40,52;0,52", run="", frames=None,
                         fetch=str(tmp_path / "before"), land=True, wake=True, overhead=False, wrist=True,
                         hover_mm=None, overhead_pages="", sheet_at="", depth=False)
    for key, value in given.items():
        setattr(ns, key, value)
    return backend.views(ns, runner), ran, steps


def test_views_capture_on_the_ros_node_lands_after_and_fetch_the_frames_here(monkeypatch, tmp_path):
    code, ran, steps = _views(monkeypatch, tmp_path)
    assert code == 0 and steps[0] == ("wake", "xarm")
    assert ran[0].startswith("ros2 run tatbot_session client views "
                             "--out ~/tatbot-logs/ros-views/card-p0001-run-01-before --points=")
    assert "-40,52;0,52" in ran[0] and "client land" in ran[0]
    assert steps[1] == ("fetch", ["rsync", "-a", "--bwlimit=5000", "user@ros:tatbot-logs/ros-views/card-p0001-run-01-before/",
                                  f"{tmp_path / 'before'}/"])


def test_views_held_for_a_draw_run_the_capture_alone_and_an_after_names_its_page(monkeypatch, tmp_path):
    code, ran, _ = _views(monkeypatch, tmp_path, land=False, run="20261108T100000Z-ros-aaaa", hover_mm=35.0)
    assert code == 0 and ran[0].startswith("exec ros2 run tatbot_session client views")
    assert "--run=20261108T100000Z-ros-aaaa" in ran[0] and "land" not in ran[0] and "--hover=0.035" in ran[0]


def test_views_forwards_depth_without_aim_points(monkeypatch, tmp_path):
    code, ran, _ = _views(monkeypatch, tmp_path, points="", depth=True, wake=False, land=False)
    assert code == 0 and ran[0].endswith(" --depth") and "--points" not in ran[0]


def test_views_refuse_a_label_that_is_no_directory_name(monkeypatch, tmp_path):
    with pytest.raises(backend.VerbError, match="--label"):
        _views(monkeypatch, tmp_path, label="../escape")


def test_views_of_the_overhead_alone_never_wake_or_land_the_arm(monkeypatch, tmp_path):
    code, ran, steps = _views(monkeypatch, tmp_path, points="", overhead=True, wrist=False)
    assert code == 0 and not any(step[0] == "wake" for step in steps)
    assert ran[0].startswith("exec ") and ran[0].endswith("--overhead --no-wrist") and "land" not in ran[0]
    with pytest.raises(backend.VerbError, match="add --overhead"):
        _views(monkeypatch, tmp_path, overhead=False, wrist=False)


def test_views_aimed_by_the_overhead_name_the_print(monkeypatch, tmp_path):
    code, ran, _ = _views(monkeypatch, tmp_path, points="", overhead_pages="981a6476", hover_mm=35.0)
    assert code == 0 and "--overhead-pages=981a6476" in ran[0] and "--hover=0.035" in ran[0]
    code, ran, _ = _views(monkeypatch, tmp_path, points="", overhead_pages="981a6476", sheet_at="-40,520")
    assert code == 0 and "--sheet-at=-40,520" in ran[0]


@pytest.mark.parametrize("station_only,stated", [
    (False, ""), (False, "lutin-3rl-bugpin"), (True, ""), (True, "lutin-3rl-bugpin"),
])
def test_calibration_refuses_a_probeless_tool_before_station_fix_or_wake(monkeypatch, local_target, station_only, stated):
    steps = []
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    monkeypatch.setattr(backend, "station_fix", lambda *args: steps.append("station fix") or "/runs/fix")
    monkeypatch.setattr(backend, "wake", lambda *args, **kwargs: steps.append("wake"))

    def refuse(label, argv):
        steps.append(argv)
        raise backend.VerbError(3, "check tool failed (exit 3)")

    ns = argparse.Namespace(action="run", arm="xarm", ee_tool=stated, station_only=station_only,
                            attitudes=None, heading_deg=None)
    with pytest.raises(backend.VerbError, match="cannot be calibrated on the station probe") as error:
        backend.calib(ns, SimpleNamespace(step=refuse, dry=False))
    assert error.value.code == 3
    tool = f" --tool {stated}" if stated else ""
    assert steps == [local_target.shell(local_target.in_env(f"exec ros2 run tatbot_calib calib check-tool{tool}"))]


@pytest.mark.parametrize("station_only,stated", [(False, ""), (True, "lutin-3rl-bugpin")])
def test_calibration_checks_tool_before_station_fix_wake_and_probe_run(monkeypatch, local_target, station_only, stated):
    events = []
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    monkeypatch.setattr(backend, "station_fix", lambda *args: events.append(("station fix", args[:2])) or "/runs/fix")
    monkeypatch.setattr(backend, "wake", lambda *args, **kwargs: events.append(("wake", kwargs)))

    def step(label, argv):
        events.append((label, argv[-1]))
        return 0, '{"ok": true}\n' if label == "calibrate" else ""

    ns = argparse.Namespace(action="run", arm="xarm", ee_tool=stated, station_only=station_only,
                            attitudes=None, heading_deg=None)
    assert backend.calib(ns, SimpleNamespace(step=step, dry=False)) == 0
    assert [name for name, _ in events] == ["check tool", "station fix", "wake", "calibrate"]
    assert events[2][1] == {"page": False, "rest": True}
    tool = f" --tool {stated}" if stated else ""
    assert events[0][1].endswith(f"exec ros2 run tatbot_calib calib check-tool{tool}")
    assert "exec ros2 run tatbot_calib calib run --station /runs/fix/station.json --run-started " in events[3][1]
    assert (f" --tool {stated}" in events[3][1]) is bool(stated)
    assert (" --station-only" in events[3][1]) is station_only


def test_a_swap_adopts_its_own_run_across_the_axis_and_a_refusal_adopts_nothing(monkeypatch, local_target):
    """`calib swap` measures on the ros node and adopts that run's tip and gauges through calib apply (one stack
    restart there); its refusal (exit 3) stops before any adoption."""
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    monkeypatch.setattr(backend, "station_fix", lambda against, r: "/runs/fix")
    monkeypatch.setattr(backend, "wake", lambda *a, **k: None)
    applied, commands = [], []
    monkeypatch.setattr(backend, "calib_apply", lambda ns, r: applied.append((ns.run, ns.across_only)) or 0)
    out = ['{"ok": true, "refused": false, "run_dir": "/runs/R", "run_id": "R"}']

    def step(label, command, **kw):
        commands.append(" ".join(command))
        if out[0] == "refused":
            raise backend.VerbError(3, "swap failed (exit 3)")
        return 0, "a line\n" + out[0] + "\n"

    r = SimpleNamespace(dry=False, say=lambda text: None, step=step)
    ns = argparse.Namespace(arm="xarm", ee_tool="", run="", across_only=False, derive_gauges=False)
    assert backend.calib_swap(ns, r) == 0 and applied == [("R", True)]
    assert "ros2 run tatbot_calib swap --station /runs/fix/station.json" in commands[0]
    out[0] = "refused"
    with pytest.raises(backend.VerbError, match="refused, nothing adopted") as error:
        backend.calib_swap(ns, r)
    assert error.value.code == 3 and applied == [("R", True)]


def _swapping_draw(monkeypatch, local_target, tmp_path, codes, measured=0, restored=False, filename="three-liner.json"):
    """`tatbot ros draw` over a fake ros node: each drawing exits as `codes` says, the swap file says the 5RL went in
    at t0004 of run R1, and the fit restored its stored calibration or left it to measure (`restored`); what was
    fitted, calibrated and drawn is recorded."""
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    monkeypatch.setattr(backend, "program_file", lambda path, ns, r: Path(path))
    monkeypatch.setattr(backend, "run_options_file", lambda program, ns, r: program)
    did, codes = [], list(codes)
    monkeypatch.setattr(backend, "viewer_live", lambda t, r: did.append(("step", "viewer", None)))
    monkeypatch.setattr(backend, "wake", lambda *a, **k: did.append(("step", "wake", None)))
    monkeypatch.setattr(backend, "recover_controller", lambda *a: None)
    monkeypatch.setattr(backend, "run_cancellable", lambda t, command, r: did.append(("draw", command)) or codes.pop(0))
    monkeypatch.setattr(backend, "cartridge", lambda ns, r: did.append(("fit", ns.action, ns.tool)) or 0)
    status = ({"next": [], "tip": {"state": "restored", "source": "W1"}} if restored else
              {"next": ["tatbot ros calib cartridge: ..."], "tip": {"state": "carried", "source": "S0"}})
    monkeypatch.setattr(backend, "owner_cartridge", lambda t, r, *args: status)

    def calib_cartridge(ns, r):
        did.append(("calibrate", ns.arm, ns.action))
        if measured == 3:
            raise backend.VerbError(3, "calib swap refused, nothing adopted (the lines above say why)")
        return measured

    monkeypatch.setattr(backend, "calib_cartridge", calib_cartridge)
    swap = {"arm": "xarm", "op": "t0004", "resource_id": "black_5rl", "tool": "lutin-5rl-mast", "run_id": "R1"}

    def step(label, command, capture=False, stdin=None):
        did.append(("step", label, command))
        return 0, json.dumps(swap) + "\n" if label == "swapped" else ""

    r = SimpleNamespace(dry=False, say=lambda text: None, step=step)
    program = tmp_path / filename
    program.write_text("{}")
    ns = argparse.Namespace(program=str(program), arm="xarm", rehearse=False, trim_mm=None, resume=None,
                            from_op="t0000", sheet_at=None, wake=True, inspect=True, land=True)
    return backend.draw(ns, r), did


def test_a_draw_stopped_for_a_cartridge_records_it_measures_it_and_resumes_the_run(monkeypatch, local_target, tmp_path):
    """Fn+Enter at a cartridge swap (client draw exits DRAW_SWAPPED, the swap beside the program it was sent): the
    cartridge fitted, calibrated at the probe station (calib cartridge), then the run resumed by its id, not started
    again."""
    code, did = _swapping_draw(monkeypatch, local_target, tmp_path, [backend.DRAW_SWAPPED, 0])
    assert code == 0
    draws = [command for kind, command, *_ in did if kind == "draw"]
    assert "--from-op t0000" in draws[0] and "--run-id R1" in draws[1] and "--from-op" not in draws[1]
    assert "client inspect" in draws[1]   # the whole drawing is looked at once, at its end
    swapped = next(command for kind, label, command in (d for d in did if d[0] == "step") if label == "swapped")
    assert swapped[-1].endswith(".swap.json") and "three-liner-" in swapped[-1]
    order = [d[0] for d in did if d[0] != "step"]
    assert order == ["draw", "fit", "calibrate", "draw"] and ("fit", "fit", "lutin-5rl-mast") in did
    labels = [d[1] for d in did if d[0] == "step" and d[1] in ("viewer", "wake")]
    assert labels[:2] == ["viewer", "wake"] and labels.count("viewer") == 1   # once a draw, before the arm moves


def test_a_swapped_cartridge_with_a_stored_calibration_resumes_without_calibrating(monkeypatch, local_target, tmp_path):
    code, did = _swapping_draw(monkeypatch, local_target, tmp_path, [backend.DRAW_SWAPPED, 0], restored=True)
    assert code == 0 and [d[0] for d in did if d[0] != "step"] == ["draw", "fit", "draw"]


def test_a_refused_swap_calibration_leaves_the_run_at_its_cartridge_swap(monkeypatch, local_target, tmp_path):
    with pytest.raises(backend.VerbError, match="waits at its cartridge swap.*--resume R1") as error:
        _swapping_draw(monkeypatch, local_target, tmp_path, [backend.DRAW_SWAPPED, 0], measured=3)
    assert error.value.code == 3
    with pytest.raises(backend.VerbError, match="did not finish.*--resume R1"):
        _swapping_draw(monkeypatch, local_target, tmp_path, [backend.DRAW_SWAPPED, 0], measured=1)


def test_a_cartridge_is_calibrated_by_its_sweep_across_then_a_wrist_pass_that_holds_that_tip(monkeypatch):
    """calib cartridge: the palette camera's sweep adopted across its axis, then calib swap --keep-tcp."""
    did = []
    monkeypatch.setattr(backend, "sweep_run", lambda ns, r: did.append(("sweep", ns.action))
                        or {"ok": True, "run_dir": "/logs/ros-calib/S1"})
    monkeypatch.setattr(backend, "calib_apply", lambda ns, r: did.append(("apply", ns.run, ns.across_only)) or 0)
    monkeypatch.setattr(backend, "calib_swap", lambda ns, r: did.append(("swap", ns.keep_tcp)) or 0)
    ns = argparse.Namespace(arm="xarm", action="cartridge", ee_tool="", heading_deg="", run="", across_only=False,
                            derive_gauges=False)
    assert backend.calib(ns, SimpleNamespace(dry=False)) == 0
    assert did == [("sweep", "sweep"), ("apply", "S1", True), ("swap", True)]
    did.clear()
    monkeypatch.setattr(backend, "sweep_run", lambda ns, r: {"ok": False})
    assert backend.calib(ns, SimpleNamespace(dry=False)) == 1 and did == []   # a failed sweep adopts nothing


def test_a_draw_stopped_for_a_cartridge_swap_keeps_its_exit_whatever_the_land_after_it_says(local_target):
    ns = argparse.Namespace(inspect=True, rehearse=False, land=True)
    script = backend.draw_script(local_target, ns, "p.json", "")
    import re

    script = re.sub(r"ros2 run tatbot_session client draw [^;]*", f"(exit {backend.DRAW_SWAPPED})", script)
    out = subprocess.run(["bash", "-c", script.replace("ros2 run tatbot_session client land", "false")],
                         capture_output=True)
    assert out.returncode == backend.DRAW_SWAPPED


def test_the_cli_and_the_client_agree_on_the_swap_exit():
    client = (REPO / "ros/tatbot_session/tatbot_session/client.py").read_text()
    assert f"EXIT_SWAPPED = {backend.DRAW_SWAPPED} " in client


@pytest.mark.parametrize("changed", [True, False])
def test_a_fit_restarts_the_stack_only_when_its_tool_or_tip_changed(monkeypatch, local_target, changed, capsys):
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    monkeypatch.setattr(backend, "ros_busy", lambda t: None)
    monkeypatch.setattr(backend, "owner_cartridge", lambda t, r, *args: {"ok": True, "changed": changed})
    restarted = []
    monkeypatch.setattr(backend, "reload_stack", lambda t, r, why: restarted.append(why))
    said = []
    r = SimpleNamespace(dry=False, say=said.append)
    ns = argparse.Namespace(action="fit", tool="lutin-3rl-bugpin", arm="xarm", instance="", json=True)
    assert backend.cartridge(ns, r) == 0
    assert bool(restarted) == changed and any("keeps running" in text for text in said) != changed


def test_progress_does_not_suppress_a_new_hold_within_the_repeat_window(tmp_path, monkeypatch, capsys):
    """A running draw that enters a hold (pause, lost page, cartridge swap) on the same step must report HELD
    immediately instead of being collapsed into `unchanged:` for PROGRESS_REPEAT_S."""
    log = ("15:49:27 [-] run_start  20261121T204927Z-node-085e 8 ops arms ['xarm']\n"
           "15:50:10 [xarm] op_done s0001\n")
    run = _draw_run(tmp_path, log)
    monkeypatch.setattr(backend, "setup_runs", lambda verb="setup": [run])
    ns = argparse.Namespace(json=False, verb="draw")
    backend.setup_progress(ns, backend.Runner(False))
    first = capsys.readouterr().out
    assert "now: 1 of 8 strokes done" in first and "HELD:" not in first
    (run / "console.log").write_text(
        log + "15:52:39 [xarm] cartridge swap t0004 (black_3rl): fit the lutin-3rl-bugpin, then press Fn+Enter on the "
              "station keyboard\n")
    backend.setup_progress(ns, backend.Runner(False))
    held_out = capsys.readouterr().out
    assert "HELD: cartridge swap: fit the lutin-3rl-bugpin" in held_out
    assert not held_out.startswith("unchanged:")
    backend.setup_progress(ns, backend.Runner(False))
    assert capsys.readouterr().out.startswith("unchanged:")


def test_dry_run_preserves_the_hold_message_for_the_first_poll(tmp_path, monkeypatch, capsys):
    run = _draw_run(tmp_path, "[xarm] pause s01 waiting for the operator\n")
    monkeypatch.setattr(backend, "setup_runs", lambda verb="setup": [run])
    ns = argparse.Namespace(verb="draw", json=False)
    backend.setup_progress(ns, backend.Runner(dry=True))
    capsys.readouterr()
    assert not (run / "progress-asked.json").exists()
    backend.setup_progress(ns, backend.Runner(dry=False))
    assert "HELD: waiting for the operator" in capsys.readouterr().out


def test_wait_does_not_sleep_past_a_fractional_deadline(tmp_path, monkeypatch):
    run = _draw_run(tmp_path, "[xarm] pause s01 waiting for the operator\n")
    monkeypatch.setattr(backend, "setup_runs", lambda verb="setup": [run])
    sleeps = []
    monkeypatch.setattr(backend.time, "monotonic", lambda: sum(sleeps))
    monkeypatch.setattr(backend.time, "sleep", sleeps.append)
    ns = argparse.Namespace(verb="draw", json=True, wait=1.25)
    assert backend.setup_wait(ns, backend.Runner(dry=False)) == backend.EXIT_BUSY
    assert sum(sleeps) == ns.wait


@pytest.mark.parametrize("home_relative", [False, True])
def test_stack_flag_reads_the_target_file_as_one_path(tmp_path, monkeypatch, home_relative):
    root = tmp_path / "work space's $data"
    root.mkdir()
    (root / "stack.env").write_text("TATBOT_ROS_EFFECTIVE=hardware=mock pattern=fixture\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    target = backend.Target("fixture", root=f"~/{root.name}" if home_relative else str(root), local=True)
    assert backend.stack_flag(target, backend.Runner(False), "pattern") == "fixture"


def test_stack_flag_tolerates_only_a_missing_file(tmp_path):
    target = backend.Target("fixture", root=str(tmp_path), local=True)
    assert backend.stack_flag(target, backend.Runner(False), "pattern") == ""
    (tmp_path / "stack.env").mkdir()
    with pytest.raises(backend.VerbError):
        backend.stack_flag(target, backend.Runner(False), "pattern")


@pytest.mark.parametrize("local", [True, False], ids=["cp", "scp"])
def test_draw_copies_an_absolute_local_source(monkeypatch, tmp_path, local):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(backend.fleet, "load", lambda repo: {"fixture": {"ssh": "u@fixture"}})
    target = backend.Target("fixture", local=local)
    filename = "-page:one.json"
    _, did = _swapping_draw(monkeypatch, target, Path("."), [0], filename=filename)
    copy = next(entry[2] for entry in did if entry[:2] == ("step", "send"))
    assert copy[0] == ("cp" if local else "scp") and copy[-2] == str(tmp_path / filename)


def test_draws_in_the_same_second_have_distinct_programs_and_swap_files(monkeypatch, tmp_path, local_target):
    fixed_time = backend.time.gmtime(0)
    monkeypatch.setattr(backend.time, "gmtime", lambda: fixed_time)
    programs, sidecars = set(), set()
    for filename, prefix in (("a b.json", "a-b-"), ("a-b.json", "a-b-"), ("a-b.json", "a-b-"),
                             ("a" * 245 + ".json", "aaaa")):
        _, did = _swapping_draw(monkeypatch, local_target, tmp_path, [backend.DRAW_SWAPPED, 0], filename=filename)
        steps = dict(entry[1:] for entry in did if entry[0] == "step")
        staged = Path(steps["send"][-1]).name
        swap = Path(shlex.split(steps["swapped"][-1])[-1]).name
        assert staged.startswith(prefix)
        assert staged not in programs and swap not in sidecars
        assert swap == Path(staged).with_suffix(".swap.json").name and len(swap) <= 255
        for kind, script, *_ in did:
            if kind == "draw":
                argv = shlex.split(script)
                assert Path(argv[argv.index("draw") + 1].rstrip(";")).name == staged
        programs.add(staged)
        sidecars.add(swap)


def test_manual_swap_recovery_command_preserves_its_arguments(monkeypatch, tmp_path, local_target):
    filename = "page one's $ink.json"
    with pytest.raises(backend.VerbError) as error:
        _swapping_draw(monkeypatch, local_target, tmp_path, [backend.DRAW_SWAPPED], measured=3, filename=filename)
    command = str(error.value).split("after that, ")[1]
    assert shlex.split(command) == ["tatbot", "ros", "draw", str(tmp_path / filename), "--resume", "R1"]


def test_calib_forwards_negative_attitudes_and_heading_as_assigned_flags():
    """Passing `--attitudes=-45/0,0/0,45/0` through the CLI must not split the flag so tatbot_ros.py reads it as an option."""
    from tatbot_cli import cli
    from tatbot_cli.registry import Ctx, find

    verb = find("ros", "calib")
    ns, _ = cli.build_noun_parser("ros").parse_known_args(
        ["calib", "run", "--attitudes=-45/0,0/0,45/0", "--heading-deg=-30"]
    )
    plan = verb.run(Ctx(repo=REPO, node="fixture"), ns, [])
    parsed = backend.parser().parse_args(plan.argv[2:])
    assert parsed.attitudes == "-45/0,0/0,45/0"
    assert parsed.heading_deg == "-30"


@pytest.mark.parametrize("action", ["sweep", "height"])
def test_calib_preserves_a_negative_exponent_as_one_yaw_argument(action, monkeypatch, local_target, capsys):
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    monkeypatch.setattr(backend, "owner", lambda role: local_target.node)
    assert backend.main(["--dry-run", "calib", action, "--heading-deg=-1e-5"]) == 0
    sweep = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("[sweep] "))
    command = shlex.split(sweep)[-1]
    assert "--yaw=-1e-05" in shlex.split(command)


def test_explicit_numeric_flags_at_their_boundaries_reach_ros_clients(monkeypatch, local_target):
    from tatbot_cli import cli
    from tatbot_cli.registry import Ctx, find

    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    seen: list[str] = []
    monkeypatch.setattr(backend, "exec_remote", lambda t, cmd, r, **kw: seen.append(cmd) or 0)
    monkeypatch.setattr(backend, "run_cancellable", lambda t, cmd, r: seen.append(cmd) or 0)
    monkeypatch.setattr(backend, "wake", lambda *a, **kw: None)
    runner = SimpleNamespace(dry=False, say=lambda text: None, step=lambda *a, **kw: (0, ""))

    cases = [
        (["jog", "--joint", "0", "--delta", "0.02", "--speed", "0"], backend.jog, ["--speed 0.0"]),
        (["touch", "--start", "0.3", "0", "0.2", "--prior", "0", "--speed", "0", "--max-travel", "0"],
         backend.touch, ["--prior 0.0", "--speed 0.0", "--max-travel 0.0"]),
        (["inspect", "--frames", "1", "--poses", "1"], backend.inspect, ["--frames 1", "--poses 1"]),
        (["views", "--label", "zero-check", "--frames", "1", "--seconds", "0", "--overhead", "--no-wrist"],
         backend.views, ["--frames=1", "--seconds=0.0"]),
    ]
    ctx = Ctx(repo=REPO, node="fixture")
    parser = cli.build_noun_parser("ros")
    for argv, handler, expected in cases:
        seen.clear()
        verb = find("ros", argv[0])
        ns, _ = parser.parse_known_args(argv)
        plan = verb.run(ctx, ns, [])
        backend_ns = backend.parser().parse_args(plan.argv[2:])
        backend_ns.arm = ARM
        assert handler(backend_ns, runner) == 0
        for fragment in expected:
            assert fragment in seen[-1], (argv, plan.argv, seen[-1])


@pytest.mark.parametrize("entry", ["public", "backend"])
@pytest.mark.parametrize("verb,option", [("inspect", "--frames"), ("inspect", "--poses"), ("views", "--frames")])
@pytest.mark.parametrize("count", ["0", "-1"])
def test_unusable_capture_counts_are_usage_errors_before_dispatch(entry, verb, option, count, capsys):
    args = [verb, option, count]
    if verb == "views":
        args += ["--label", "capture"]
    if entry == "public":
        proc = tatbot("--dry-run", "ros", *args)
        assert proc.returncode == 2
        message = proc.stderr
    else:
        with pytest.raises(SystemExit) as error:
            backend.parser().parse_args(args)
        assert error.value.code == 2
        message = capsys.readouterr().err
    assert option in message and "at least 1" in message


@pytest.mark.parametrize("installed", [True, False], ids=["installed-only", "lane-only"])
def test_setup_checks_the_gauge_that_wristcam_adopts(monkeypatch, tmp_path, installed):
    home, lane = tmp_path / "home", tmp_path / "lane"
    role = "wrist_2"
    monkeypatch.setattr(backend, "stack_defaults", lambda: {"session_camera": role})
    target = backend.Target("fixture", root=str(lane), local=True)
    gauge_dir = (home / "tatbot-ros" if installed else lane) / "calib"
    gauge_dir.mkdir(parents=True)
    (gauge_dir / f"wrist-gauge-{ARM}-{role}.json").write_text("{}")

    def probe(label, argv, **kw):
        assert label == "gauge file"
        return 0, subprocess.check_output(["bash", "-c", argv[-1]], env={**os.environ, "HOME": str(home)}, text=True)

    ran = []
    monkeypatch.setattr(backend, "calib", lambda ns, r: ran.append((ns.action, ns.adopt)) or 0)
    runner = SimpleNamespace(dry=False, say=lambda text: None, step=probe)
    ns = SimpleNamespace(arm=ARM, ee_tool=None, pattern=None)
    steps = {label: body for _, label, body in backend.setup_steps(ns, runner, target, {})}
    assert steps["measure the wrist gauge on the probe's top"]() == 0
    assert ran == ([("gauge", False)] if installed else [("wristcam", True), ("gauge", False)])


def test_page_script_reads_setup_page_from_tatbot_log_root(tmp_path):
    """PAGE_SCRIPT must honor TATBOT_LOG_ROOT (e.g. a sim lane's logs/) instead of hardcoding ~/tatbot-logs."""
    home = tmp_path / "home"
    home.mkdir()
    logs = tmp_path / "lane-logs"
    run = "20261105T202938Z-node-bbbb"
    (logs / "ros-touch" / run).mkdir(parents=True)
    (logs / "ros-touch" / run / "page.json").write_text(json.dumps({"used": [[1, 0, 0, 0]] * 4}))
    (tmp_path / "env.sh").write_text("")
    env = {**os.environ, "HOME": str(home), "TATBOT_LOG_ROOT": str(logs)}
    out = subprocess.run(
        ["bash", "-c", backend.PAGE_SCRIPT.format(root=tmp_path, seconds=0, timeout=1)],
        env=env, capture_output=True, text=True,
    ).stdout
    assert f'"run": "{run}"' in out


def test_draw_program_and_resume_parse_sheet_at_and_assigned_resume(tmp_path, monkeypatch):
    """`--sheet-at` takes a value in draw_program, and `--resume=RUN_ID` is parsed by setup_state and draw_run_id."""
    assert backend.draw_program(["ros", "draw", "--sheet-at", "400,-100", "prog.json"]) == "prog.json"
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path))
    ros_cli = tmp_path / "ros-cli"
    ros_cli.mkdir()
    parent = "20261013T234612Z-node-bb82"
    run = _draw_run(ros_cli, "", argv=("x", "draw", "--child", "prog.json", f"--resume={parent}"))
    assert backend.setup_state(run)["resumes"] == parent
    assert backend.draw_run_id(run.name) == parent


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -1.0])
def test_wait_and_page_seconds_refuse_negative_or_nonfinite_durations(monkeypatch, local_target, bad):
    """Non-finite or negative --wait / --seconds must raise a usage error rather than looping forever or crashing."""
    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    with pytest.raises(backend.VerbError) as wait_err:
        backend.setup_wait(argparse.Namespace(verb="draw", wait=bad, json=False), backend.Runner(False))
    assert wait_err.value.code == backend.EXIT_USAGE
    with pytest.raises(backend.VerbError) as page_err:
        backend.page(argparse.Namespace(seconds=bad, json=False), backend.Runner(False))
    assert page_err.value.code == backend.EXIT_USAGE


def test_setup_gauge_step_stops_when_initial_wristcam_fails(monkeypatch, local_target):
    """When no gauge file exists and wristcam --adopt returns nonzero, setup must not ignore it and run calib gauge."""
    ran = []
    r = SimpleNamespace(dry=False, say=lambda text: None, step=lambda label, command, **kw: (0, "no\n"))

    def calib(ns, runner):
        ran.append((ns.action, ns.adopt))
        return 1 if ns.action == "wristcam" else 0

    monkeypatch.setattr(backend, "calib", calib)
    ns = SimpleNamespace(arm=ARM, ee_tool=None, pattern=None)
    steps = {label: body for _, label, body in backend.setup_steps(ns, r, local_target, {})}
    assert steps["measure the wrist gauge on the probe's top"]() == 1
    assert ran == [("wristcam", True)]


@pytest.mark.parametrize("value", [-1e-19, -5e-324])
def test_negative_vector_operand_round_trips_at_any_float_exponent(value):
    from tatbot_cli.arguments import decimal_token

    operand = decimal_token(value)
    assert "e" not in operand
    assert backend.parser().parse_args(["touch", "--start", "0", operand, "0"]).start[1] == value


def test_small_negative_floats_reach_ros_backend_and_clients(monkeypatch, local_target, tmp_path):
    """Small negative floats (-0.00001 -> '-1e-05') must not be split so argparse misreads them as unknown flags."""
    from tatbot_cli import cli
    from tatbot_cli.registry import Ctx, find

    monkeypatch.setattr(backend, "ros_target", lambda: local_target)
    seen: list[str] = []
    monkeypatch.setattr(backend, "exec_remote", lambda t, cmd, r, **kw: seen.append(cmd) or 0)
    monkeypatch.setattr(backend, "run_cancellable", lambda t, cmd, r: seen.append(cmd) or 0)
    runner = SimpleNamespace(dry=False, say=lambda text: None,
                             step=lambda label, argv, **kw: seen.append(argv[-1]) or (0, '{"ok": true}\n'))
    ctx = Ctx(repo=REPO, node="fixture")
    parser = cli.build_noun_parser("ros")

    def parse_remote(cmd: str, flags: list[tuple[str, int | None]]):
        p = argparse.ArgumentParser()
        for name, nargs in flags:
            p.add_argument(name, type=float, nargs=nargs)
        tokens = shlex.split(cmd)
        start = next(i for i, tok in enumerate(tokens) if tok.startswith("--"))
        return p.parse_args(tokens[start:])

    ns, _ = parser.parse_known_args(["jog", "--joint", "0", "--delta=-0.00001"])
    plan = find("ros", "jog").run(ctx, ns, [])
    bns = backend.parser().parse_args(plan.argv[2:])
    bns.arm = ARM
    assert backend.jog(bns, runner) == 0
    assert parse_remote(seen[-1], [("--joint", None), ("--delta", None)]).delta == pytest.approx(-1e-5)

    ns, _ = parser.parse_known_args(["touch", "--start", "0.4", "-0.00001", "0.15",
                                     "--rpy", "0", "-0.00001", "0", "--direction", "0", "-0.00001", "-1"])
    plan = find("ros", "touch").run(ctx, ns, [])
    bns = backend.parser().parse_args(plan.argv[2:])
    bns.arm = ARM
    assert backend.touch(bns, runner) == 0
    parsed = parse_remote(seen[-1], [("--start", 3), ("--rpy", 3), ("--direction", 3)])
    assert parsed.start == pytest.approx([0.4, -1e-5, 0.15])
    assert parsed.rpy == pytest.approx([0.0, -1e-5, 0.0])
    assert parsed.direction == pytest.approx([0.0, -1e-5, -1.0])

    ns, _ = parser.parse_known_args(["register", "--table-z=-0.00001", "--center", "0.4", "-0.00001"])
    plan = find("ros", "register").run(ctx, ns, [])
    bns = backend.parser().parse_args(plan.argv[2:])
    bns.arm = ARM
    assert backend.register(bns, runner) == 0
    parsed = parse_remote(seen[-1], [("--table-z", None), ("--center", 2)])
    assert parsed.table_z == pytest.approx(-1e-5) and parsed.center == pytest.approx([0.4, -1e-5])

    program = tmp_path / "program.json"
    program.write_text(json.dumps(stack_arm_program()))
    ns, _ = parser.parse_known_args(["draw", str(program), "--rehearse", "--standoff-mm=-1e-5"])
    plan = find("ros", "draw").run(ctx, ns, [])
    bns = backend.parser().parse_args(plan.argv[2:])
    assert bns.standoff_mm == pytest.approx(-1e-5)


def test_drawing_arm_returns_first_configured_arm(tmp_path):
    from tatbot_cli import stack

    cfg = tmp_path / stack.STACK_YAML
    cfg.parent.mkdir(parents=True)
    cfg.write_text("arms: [xarm, aux]\nhardware: mock\n")
    assert stack.drawing_arm(tmp_path) == "xarm"


@pytest.mark.parametrize("payload", ["[]", "null", '"text"', "42"])
def test_program_file_rejects_non_object_json_as_usage_error(tmp_path, payload):
    """Non-object JSON passed to `ros draw` must raise EXIT_USAGE instead of an uncaught AttributeError."""
    path = tmp_path / "not-object.json"
    path.write_text(payload)
    with pytest.raises(backend.VerbError) as error:
        backend.program_file(str(path), argparse.Namespace(at=None, width=None, speed=None, stencil=None), None)
    assert error.value.code == backend.EXIT_USAGE


def test_meter_handles_null_lux_malformed_json_and_nonpositive_exposure():
    """meter() must fall back to STILL_MAX on malformed or non-positive exposure and tolerate null Lux."""
    class Meter(_Steps):
        def __init__(self, out):
            super().__init__("")
            self.out = out

        def step(self, label, argv, capture=False, stdin=None):
            return 0, self.out

    cam = argparse.Namespace(shell=lambda script: ["ssh", "pi@camera", script])
    assert backend.meter(cam, Meter(json.dumps({"ExposureTime": 30300, "AnalogueGain": 2.0, "Lux": None}))) == (30300, 2.0)
    for bad in ("[]", '{"ExposureTime": null, "AnalogueGain": 2.0}', '{"ExposureTime": 0, "AnalogueGain": 2.0}',
                '{"ExposureTime": 30000, "AnalogueGain": 0.0}', '{"ExposureTime": -100, "AnalogueGain": 2.0}',
                '{"ExposureTime": true, "AnalogueGain": 2.0}'):
        assert backend.meter(cam, Meter(bad)) == backend.STILL_MAX, bad


@pytest.mark.parametrize("field,number", [
    ("ExposureTime", "1e999"), ("ExposureTime", "9" * 400),
    ("AnalogueGain", "9" * 400), ("Lux", "9" * 400),
])
def test_meter_tolerates_numeric_overflow(field, number):
    metadata = {"ExposureTime": "30300", "AnalogueGain": "2", "Lux": "16"}
    metadata[field] = number
    raw = "{" + ", ".join(f'"{key}": {value}' for key, value in metadata.items()) + "}"
    runner = _Steps("")
    runner.step = lambda *args, **kwargs: (0, raw)
    camera = SimpleNamespace(shell=lambda script: [script])
    assert backend.meter(camera, runner) == ((30300, 2.0) if field == "Lux" else backend.STILL_MAX)
    if field == "Lux":
        assert "(? lux)" in runner.said[-1]


def test_runner_step_handles_broken_pipe_when_child_exits_before_reading_stdin(capsys):
    """A child that exits before reading stdin must raise VerbError with its exit code, not BrokenPipeError."""
    argv = [sys.executable, "-c", "import sys; print('ssh refused'); sys.exit(7)"]
    with pytest.raises(backend.VerbError) as error:
        backend.Runner(False).step("env", argv, stdin="x" * 200_000)
    assert error.value.code == 7
    assert "ssh refused" in capsys.readouterr().out


def test_runner_step_refuses_partial_input_even_when_the_child_exits_zero(capsys):
    argv = [sys.executable, "-c", "import sys; sys.stdin.buffer.read(1); print('read one byte')"]
    with pytest.raises(backend.VerbError, match="input") as error:
        backend.Runner(False).step("copy", argv, stdin="x" * (1 << 20))
    assert error.value.code == 1
    assert "read one byte" in capsys.readouterr().out


def test_stills_close_reaps_killed_process_and_closes_stdout(local_target):
    """Stills.close() must reap a killed camera process and close its stdout pipe."""
    stills = backend.Stills(local_target, local_target, SimpleNamespace(dry=False, say=lambda _: None))
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    real_wait = proc.wait

    def fake_wait(timeout=None):
        if timeout is not None:
            raise subprocess.TimeoutExpired(proc.args, timeout)
        return real_wait()

    proc.wait = fake_wait
    stills.proc = proc
    try:
        stills.close()
        assert proc.returncode is not None
        assert proc.stdout.closed
    finally:
        if proc.poll() is None:
            proc.kill()
            real_wait()
        if not proc.stdout.closed:
            proc.stdout.close()


def test_a_second_sigterm_does_not_abort_the_cancel(monkeypatch, local_target):
    """The cancel owns the draw's landing: a second signal while it runs must not interrupt the wait for it."""
    import signal

    monkeypatch.setattr(local_target, "reachable", lambda r: None)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    child = [sys.executable, "-u", "-c", "print('ready', flush=True); input()"]
    monkeypatch.setattr(local_target, "shell", lambda script, **kw: child)
    previous = signal.getsignal(signal.SIGTERM)
    cancels, spawned = [], []
    real_popen = subprocess.Popen

    def popen(argv, **kwargs):
        spawned.append(real_popen(argv, **{**kwargs, "stdin": subprocess.PIPE}))
        return spawned[-1]

    def cancel(argv, **kwargs):
        cancels.append(argv)
        os.kill(os.getpid(), signal.SIGTERM)
        spawned[0].stdin.close()
        return subprocess.CompletedProcess(argv, 0, "cancelled\n", "")

    monkeypatch.setattr(backend.subprocess, "Popen", popen)
    monkeypatch.setattr(backend.subprocess, "run", cancel)
    r = SimpleNamespace(dry=False, run=object(),
                        say=lambda line: os.kill(os.getpid(), signal.SIGTERM) if line == "ready" else None)
    try:
        assert backend.run_cancellable(local_target, "draw", r) == 130
        assert len(cancels) == 1
        assert signal.getsignal(signal.SIGTERM) is previous
    finally:
        if spawned[0].poll() is None:
            spawned[0].kill()
        spawned[0].wait()
        spawned[0].stdout.close()


@needs_fleet
def test_the_supply_runs_this_checkouts_driver_on_the_relay_node():
    relay = NMAP[nodes.nodes_with(NMAP, "estop-relay")[0]]["ssh"]
    out = tatbot("--dry-run", "ros", "supply", "set", "--volts", "7.5", "--amps", "1").stdout
    assert f"[supply] ssh -o BatchMode=yes -o ConnectTimeout=10 {relay} 'python3 - set --volts 7.5 --amps 1'" in out
    assert "--json" in tatbot("--dry-run", "--json", "ros", "supply", "status").stdout
    assert tatbot("--dry-run", "ros", "supply", "sweep").returncode == 2


@needs_fleet
def test_the_supply_bench_checks_the_stack_then_holds_the_switch_from_the_ros_node():
    out = tatbot("--dry-run", "ros", "supply", "bench", "--volts", "5,6", "--dwell", "2").stdout
    stack, hold, sweep = (out.index(mark) for mark in ("[stack]", "[hold]", "[supply]"))
    assert stack < hold < sweep and "tatbot-ros.service" in out
    d = backend.stack_defaults()
    assert f"machine_hold.py --addr {backend.role_lan('estop-relay')} --port {d['machine_port']}" in out
    assert "--seconds 19" in out                                # two steps of 2 s, each with its settle, and 10 s
    assert "'python3 - sweep --volts 5,6 --dwell 2 --readings'" in out
    assert "sweep --volts 5,6,7,8,9,10,11,12 --dwell 3" in tatbot("--dry-run", "ros", "supply", "bench").stdout


def test_the_supply_bench_is_refused_while_the_stack_is_up(monkeypatch):
    class Up(backend.Runner):
        def step(self, label, argv, **kw):
            return 0, "stack=up\n"

    monkeypatch.setattr(backend, "ros_target", lambda: SimpleNamespace(node="ros", units=("r", "s"), host=lambda c: ["sh"]))
    monkeypatch.setattr(backend, "role_lan", lambda role: "192.0.2.9")
    with pytest.raises(backend.VerbError, match="its session owns the machine switch") as refusal:
        backend.supply_bench(SimpleNamespace(volts="", dwell=""), Up(False))
    assert refusal.value.code == backend.EXIT_BUSY
