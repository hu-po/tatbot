"""An isolated ROS graph for tatbot_session's end-to-end tests: its own rmw_zenohd on a free port, a
random ROS_DOMAIN_ID, logs under tmp, then robot_state_publisher, ros2_control_node with the given
description, the three controllers and tatbot_session: the session's part of stack.launch.py.
tatbot_bringup exec-depends on tatbot_session, so its config is read from the checkout.
With a scene, `up` also starts the camera stand-in (standin_cameras.py), which holds the truth: `tell` moves its
sheet, `landed` says where the lines really are.
The graph is on a lifeline (scripts/lib/lifeline.py): it ends with the test process, even one that is killed."""
from __future__ import annotations

import contextlib
import json
import os
import random
import shutil
import signal
import site
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

ZENOHD = Path("/opt/ros/jazzy/lib/rmw_zenoh_cpp/rmw_zenohd")


def repo() -> Path:
    from tatbot_description import repo_root

    return repo_root(None)


def bringup_config(name: str) -> Path:
    return repo() / "ros" / "tatbot_bringup" / "config" / name


def executable(package: str, name: str) -> str:
    from ament_index_python.packages import get_package_prefix

    return str(Path(get_package_prefix(package)) / "lib" / package / name)


def free_port(kind=socket.SOCK_STREAM) -> int:
    with socket.socket(socket.AF_INET, kind) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def base_stack(**changes) -> dict:
    """The committed stack for this harness, driving the xArm. In the room the rig stands in, with its touch guard and its bare
    patch: of `on_rig` only the needle's power switch is left out, which needs somebody to answer."""
    stack = yaml.safe_load(bringup_config("stack.yaml").read_text())
    rig = stack["on_rig"]
    stack["keepouts"], stack["page"]["clear_m"] = rig["keepouts"], rig["page"]["clear_m"]
    stack["safety"]["contact"].update(rig["safety"]["contact"])
    stack.update(registration={}, arms=["xarm"], **changes)
    stack["page"]["source"] = "fixed"
    stack["touch"]["enabled"] = False
    stack["page"].setdefault("locate", {})["wrist"] = False
    stack["session"]["estop_release"] = "decide"   # these tests drive the decisions; release's land has its own
    return stack


def fast_motion(*, mock: bool = False) -> dict:
    """Temporary mock tuning; fake-driver contact/interlock sequences keep the original motion."""
    import tatbot_motion

    motion = tatbot_motion.load_motion()
    if mock:   # GenericSystem tracks instantly; fake-driver timing/interlock tests retain their motion.
        motion["touch"]["settle_s"] = 0.0
        for mode in ("press", "ride", "hover"):
            motion["pen"][mode]["settle_s"] = 0.0
        motion["approach"].update(omega_max_rad_s=0.8, angular_accel_rad_s2=0.8,
                                  final_m_s=0.020, lift_m_s=0.040)
        motion["corners"].update(pen_up_m_s2=0.1, touchdown_m_s2=0.030)
    return motion


def private_repo(tmp: Path, address: str) -> Path:
    """The checkout under another path, every node of its map at `address`: what looks up the fleet's bus finds this
    test's own router, and nothing here can reach the rig."""
    overlay = tmp / "repo"
    (overlay / "config").mkdir(parents=True)
    for folder, into in ((repo(), overlay), (repo() / "config", overlay / "config")):
        for entry in folder.iterdir():
            if entry.name not in ("config", "nodes.json"):
                (into / entry.name).symlink_to(entry)
    nodes = json.loads((repo() / "config/nodes.json").read_text())
    for name, node in nodes.items():
        if isinstance(node, dict) and "roles" in node:
            nodes[name] = {**node, "ssh": f"nobody@{address}", "lan": address}
    (overlay / "config/nodes.json").write_text(json.dumps(nodes))
    return overlay


class Graph:
    """`bus`: the router also stands in for the fleet's, at an address of this graph's own, for calibration's request to
    the overhead camera; the processes then read the node map that says so (private_repo)."""

    def __init__(self, tmp: Path, *, bus: bool = False):
        import tatbot_description  # noqa: F401 - it puts scripts/lib, lifeline's home, on the path
        from lifeline import Lifeline

        self.tmp = tmp
        self.camera_socket: Path | None = None
        self.procs: list[subprocess.Popen] = []
        # Each process gets a session of its own, and the session gives its bag recorder one: stop() ends them,
        # and the lifeline ends them when this process is gone without having stopped them.
        self.lifeline = Lifeline(tmp / "lifeline.log")
        port = free_port()
        self.env = dict(os.environ, RMW_IMPLEMENTATION="rmw_zenoh_cpp", ROS_DOMAIN_ID=str(random.randint(100, 200)),
                        TATBOT_REPO=str(repo()), TATBOT_LOG_ROOT=str(tmp / "logs"), ROS_LOG_DIR=str(tmp / "ros"),
                        ZENOH_CONFIG_OVERRIDE=f'connect/endpoints=["tcp/127.0.0.1:{port}"];scouting/multicast/enabled=false',
                        **self.lifeline.env)
        listen, self.bus = [f"tcp/127.0.0.1:{port}"], None
        if bus:
            address = "127." + ".".join(str(random.randint(2, 250)) for _ in range(3))
            self.bus = f"tcp/{address}:7447"
            listen.append(self.bus)
            self.env.update(TATBOT_REPO=str(private_repo(tmp, address)), TATBOT_BUS_CREDENTIALS="")
        self.start([str(ZENOHD)], "router", ZENOH_CONFIG_OVERRIDE=
                   f'listen/endpoints={json.dumps(listen)};scouting/multicast/enabled=false')
        time.sleep(1.0)

    def up(self, urdf: str, stack: dict, *, motion: dict | None = None, scene: dict | None = None) -> Graph:
        """robot_state_publisher, ros2_control_node, the spawners and tatbot_session; waits for /tatbot/safety.
        TATBOT_SESSION_PROGRAM: another build of the session program than the installed one. `scene`: the cameras are
        there too, seeing this ({}: four stickers on a flat sheet on the fixed page; standin_cameras.SCENE)."""
        if scene is not None:
            self._see(urdf, stack, scene)
        (self.tmp / "rsp.yaml").write_text(yaml.safe_dump(
            {"robot_state_publisher": {"ros__parameters": {"robot_description": urdf}}}))
        from tatbot_description import controllers as controller_config
        from tatbot_description import names

        controller_text = controller_config.render_text(bringup_config('controllers.yaml'), ("xarm",))
        controller_file = self.tmp / 'controllers.yaml'
        controller_file.write_text(controller_text)
        runs = {"root": self.env["TATBOT_LOG_ROOT"], "node": "harness",   # the launch's own word, as stack.launch.py has it
                "revision": {"sha": "0" * 40, "dirty": True}}
        (self.tmp / "stack.yaml").write_text(yaml.safe_dump({**stack, "runs": runs}))
        controllers = str(controller_file)
        manager = [executable("controller_manager", "ros2_control_node"), "--ros-args", "--params-file", controllers,
                   "-r", "/controller_manager/robot_description:=/robot_description"]
        control = self.start(manager, "control")
        self.start([executable("robot_state_publisher", "robot_state_publisher"), "--ros-args",
                    "--params-file", str(self.tmp / "rsp.yaml")], "rsp")
        # As stack.launch.py (watch_manager): one fresh start in the place of a manager that sleeps beside its description.
        if not self.wait_for("control.log", "Received robot description", 5) and control.poll() is None:
            print("controller_manager is stuck: it never took the robot description. Starting it afresh, once")
            os.killpg(control.pid, signal.SIGKILL)
            control.wait()
            (self.tmp / "control.log").rename(self.tmp / "control-stuck.log")
            self.start(manager, "control")
        spawn = self.run([executable("controller_manager", "spawner"), "joint_state_broadcaster",
                          names.arm_controller("xarm"), names.safety_controller("xarm"), "--param-file", controllers,
                          "--controller-manager-timeout", "60"], timeout=90)
        assert spawn.returncode == 0, spawn.stdout + spawn.stderr
        # The session reads the arm's description from beside its stack.yaml, where the launch writes it.
        (self.tmp / "robot_description.urdf").write_text(urdf)
        session = [os.environ.get("TATBOT_SESSION_PROGRAM") or executable("tatbot_session", "session"),
                   "--ros-args", "-p", f"stack:={self.tmp / 'stack.yaml'}"]
        if motion is not None:
            (self.tmp / "motion.yaml").write_text(yaml.safe_dump(motion))
            session += ["-p", f"motion:={self.tmp / 'motion.yaml'}"]
        self.start(session, "session")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            status = self.client("status", "--json", timeout=20)
            if status.returncode == 0:
                return self
        raise AssertionError((self.tmp / "session.log").read_text())

    def _see(self, urdf: str, stack: dict, scene: dict) -> None:
        """Start the camera stand-in, point `stack` at it, and leave the calibration a calibrated arm has: its files say
        where the stand-in's cameras truly are. A file already in `self.calib` is kept, by both."""
        import standin_cameras
        import tool_spec
        from tatbot_calib.wristcam import gauge_record

        page = stack["page"]["fixed"]["xarm"]
        scene = {**scene, "sheet": {"xyz": page["xyz"], "rpy": page["rpy"], **scene.get("sheet", {})}}
        whole = standin_cameras.merged(standin_cameras.SCENE, scene)
        self.calib.mkdir(parents=True, exist_ok=True)
        self.env.update(HOME=str(self.tmp / "home"), PYTHONUSERBASE=site.getuserbase())   # calibration is read from ~
        description = self.tmp / "standin.urdf"
        description.write_text(urdf)
        tool, arm = tool_spec.active_tool_id(repo(), "xarm"), standin_cameras.Arm(description)
        tip = arm.across(standin_cameras.MOUNT, standin_cameras.TIP)[:3, 3]
        for camera in standin_cameras.wrist_cameras():
            file = self.calib / f"wrist-gauge-xarm-{camera['role']}.json"
            if not file.exists():
                file.write_text(json.dumps(gauge_record(
                    arm.across(standin_cameras.MOUNT, camera["optical_frame"]), tip, "xarm", tool)))
        registration = self.calib / "arm-registration-xarm-current.json"
        registration.write_text(json.dumps(standin_cameras.registration(whole)))
        (self.tmp / "scene.json").write_text(json.dumps(scene))
        # Beside the logs, or in a long TMPDIR, the path could pass the 107 bytes a socket's may have.
        self.camera_socket = Path(tempfile.mkdtemp(prefix="tatbot-cameras-", dir="/tmp")) / "d405.sock"
        self.truth = self.tmp / "truth.jsonl"
        stack["registration"] = {"xarm": str(registration)}
        stack["wrist_source"].update(mode="owner", socket=str(self.camera_socket))
        stack["sensing"]["wrist"] = "real"   # `auto` is no camera on a fake arm
        self.start([sys.executable, str(Path(__file__).with_name("standin_cameras.py")), "serve",
                    "--socket", str(self.camera_socket), "--log", str(self.truth), "--scene", str(self.tmp / "scene.json"),
                    "--urdf", str(description), "--calib", str(self.calib), "--tool", tool,
                    *(["--bus", self.bus] if self.bus else [])], "cameras")
        assert self.wait_for("cameras.log", "serving", 30), (self.tmp / "cameras.log").read_text()

    @property
    def calib(self) -> Path:
        return self.tmp / "home" / "tatbot-ros" / "calib"

    def tell(self, order: str, **given) -> dict:
        """An order to the camera stand-in: tell("slide", x_mm=10, after_drawn_mm=15), tell("silence", camera="both")."""
        import standin_cameras

        return standin_cameras.tell(self.camera_socket, order, **given)

    def landed(self, program: Path | None = None, *, placing=None) -> dict:
        """Where the lines drawn so far lie on the true sheet and how high the pen ran (standin_cameras.judge)."""
        import standin_cameras

        return standin_cameras.judge(self.truth, program=program, placing=placing)

    def start(self, argv, name: str, **env) -> subprocess.Popen:
        log = open(self.tmp / f"{name}.log", "w")  # noqa: SIM115 - lives as long as the process
        proc = subprocess.Popen(argv, env=dict(self.env, **env), stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        self.procs.append(proc)
        return proc

    def run(self, argv, timeout: float = 30.0) -> subprocess.CompletedProcess:
        return subprocess.run(argv, env=self.env, capture_output=True, text=True, timeout=timeout, check=False)

    def client(self, *args, timeout: float = 30.0) -> subprocess.CompletedProcess:
        """The session client to its end; past `timeout` its goal is cancelled (`end`), then TimeoutExpired. Killed
        instead, a timed-out touch kept the arm busy and failed the module's next tests."""
        proc = subprocess.Popen([executable("tatbot_session", "client"), *args], env=self.env, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.end(proc)
            raise
        return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)

    def end(self, proc: subprocess.Popen) -> None:
        """A client still running: `client cancel` cancels every goal and the client gets a minute to see its own end.
        Not a signal, so the cleanup does not hang on the client under test handling one."""
        if proc.poll() is None:
            self.run([executable("tatbot_session", "client"), "cancel"])
            try:
                proc.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()

    def runs(self) -> list[Path]:
        """This graph's ros-draw run directories, oldest first."""
        return sorted((self.tmp / "logs" / "ros-draw").glob("*"))

    def client_bg(self, *args, log: str) -> subprocess.Popen:
        stream = open(self.tmp / log, "w")  # noqa: SIM115 - closed by the OS with the client
        return subprocess.Popen([executable("tatbot_session", "client"), *args], env=self.env, stdout=stream,
                                stderr=subprocess.STDOUT, text=True)

    def wait_for(self, log: str, text: str, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if text in (self.tmp / log).read_text():
                return True
            time.sleep(0.2)
        return False

    def stop(self) -> None:
        # Keep the router alive until its clients have left: killing it alongside them made zenoh shutdown
        # wait for disconnected peers. Each process group owns only this fixture's descendants.
        for proc in reversed(self.procs):
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        if self.camera_socket:
            shutil.rmtree(self.camera_socket.parent, ignore_errors=True)
        for log in sorted(self.tmp.glob("*.log")):
            sys.stdout.write(f"--- {log.name}\n{log.read_text()[-3000:]}\n")
        self.lifeline.cut()   # what no group above held, such as the recorder of a session that had to be killed


def square_program(tmp: Path, *, name: str, sides=(0.010,), speed_m_s: float = 0.020) -> Path:
    """Compile closed squares, centred at successive 15 mm offsets along y starting at zero."""
    return path_program(tmp, name=name, paths=[[[0, 0], [side, 0], [side, side], [0, side]] for side in sides],
                        closed=True, speed_m_s=speed_m_s)


def path_program(tmp: Path, *, name: str, paths, closed: bool = False, speed_m_s: float = 0.020, tool: str | None = None) -> Path:
    """Compile one stroke for each path (its points in metres, from 0 up), centred at successive 15 mm offsets along y
    starting at zero, for the fitted tool or for `tool`."""
    from tatbot_contracts.artwork import freeze_artwork
    from tatbot_contracts.paths import freeze_program
    from tatbot_ink import compile, write_program

    def artwork(points):
        element = {"id": "e", "kind": "path", "closed": closed, "fill": False, "width_m": 0.0005, "deposition": 1,
                   "points_m": points}
        program = {"canvas_m": {side: max(0.001, *axis) for side, axis in zip(("width", "height"), zip(*points, strict=True),
                                                                              strict=True)},
                   "inks": [{"id": "black", "color_srgb": [0.0, 0.0, 0.0]}],
                   "layers": [{"id": "layer-0", "ink_id": "black", "elements": [element]}],
                   "negative_space_masks": []}
        program, _ = freeze_program(program, source_sha256='a'*64, name=name, adapter='dbv3-batik-paths/1')
        return freeze_artwork(program, name=name,
                              source={'kind': 'fixture', 'identifier': 'synthetic-e2e-square', 'license': None,
                                      'attribution': None, 'generation': None},
                              conversion={'adapter': 'dbv3-batik-paths/1', 'recipe_sha256': 'b'*64,
                                          'chord_error_m': .000005})

    directory = tmp / name
    directory.mkdir(parents=True, exist_ok=True)
    # Each fixture artwork is prepared independently through the single-pen
    # shorthand. The test explicitly binds their acquired identities to the
    # same configured assembly when composing several placements.
    import copy

    from tatbot_contracts.ros_program import validate_for_execution

    prepared = []
    for index, points in enumerate(paths):
        identity = f"p{index}"
        artwork_path = directory / (identity + ".json")
        artwork_path.write_text(json.dumps(artwork(points)))
        # Preparation binds the same temporary tuning that the fixture node reloads, so the program's motion
        # digest is the one the node draws with.
        from unittest.mock import patch

        motion = tmp / "motion.yaml"
        override = (patch("tatbot_ink.program.load_motion", return_value=yaml.safe_load(motion.read_text()))
                    if motion.exists() else contextlib.nullcontext())
        with override:
            value = compile(artwork_path, repo=repo(), tool_id=tool, speed_m_s=speed_m_s, at_m=[0.0, 0.015 * index])
        for op in value['ops']:
            if op['op'] == 'stroke':
                op['src']['placement'] = identity
        prepared.append(value)
    program = copy.deepcopy(prepared[0])
    program['ops'] = [program['ops'][0], *[op for value in prepared for op in value['ops'] if op['op'] == 'stroke']]
    for index, op in enumerate(program['ops']):
        op['id'] = ('t' if op['op'] == 'tool_change' else 's')+f'{index:04d}'
    program['preparation']['pen_bindings'] = [binding for value in prepared for binding in value['preparation']['pen_bindings']]
    validate_for_execution(program)
    return write_program(program, directory / "program.json")


def last_json(text: str) -> dict:
    """Last JSON object line in `text`, ignoring trailing middleware shutdown noise on stdout."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    assert lines, "no output"
    for line in reversed(lines):
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise json.JSONDecodeError("No JSON object line found", lines[-1], 0)


def ledger(run_dir) -> list[dict]:
    return [json.loads(line) for line in (Path(run_dir) / "ledger.jsonl").read_text().splitlines()]
