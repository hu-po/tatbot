"""What the stand-in programs of the fake-arm jobs share: how a test starts one and gives it orders, the record each
writes, and where the fake arm's tip really is.

A stand-in is a process of its own on the session's real wire. It takes one order a line on its standard input, answers
each with a line of JSON, and ends when that input closes, so it never outlives the test that started it."""
from __future__ import annotations

import contextlib
import copy
import json
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

PAGE_Z_M = -0.130           # in the arm's base: the rig's page of 2026-12-31. The arm rests 23 cm over it


class StandIn:
    """A running stand-in: `standin("fault silent")` gives an order and returns its answer, the stand-in's state."""

    def __init__(self, proc: subprocess.Popen, log: Path, record: Path):
        self.proc, self.log, self.record = proc, log, record
        self.ready = self._answer()

    def _answer(self) -> dict:
        line = self.proc.stdout.readline()
        while line and not line.startswith("{"):       # Zenoh warns on standard output
            line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"the stand-in ended: {self.log.read_text()[-2000:]}")
        answer = json.loads(line)
        if "error" in answer:
            raise ValueError(answer["error"])
        return answer

    def __call__(self, order: str = "state") -> dict:
        self.proc.stdin.write(order + "\n")
        self.proc.stdin.flush()
        return self._answer()

    def rows(self) -> list[dict]:
        return rows(self.record)


def rows(record) -> list[dict]:
    """A record's rows so far; the last line may still be half written."""
    lines = Path(record).read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith("\n")]


@contextlib.contextmanager
def running(program: str, options: dict, env: dict, folder: Path):
    """`program` started with `options` (None and False are left out) and its log and record in `folder`."""
    log, record = Path(folder) / f"{Path(program).stem}.log", Path(folder) / f"{Path(program).stem}.jsonl"
    argv = [sys.executable, str(Path(__file__).with_name(program)), "--record", str(record)]
    for key, value in options.items():
        if value is None or value is False:
            continue
        argv.append("--" + key.replace("_", "-"))
        if value is not True:
            argv += [str(v) for v in value] if isinstance(value, (list, tuple)) else [str(value)]
    with log.open("w") as err, subprocess.Popen(argv, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                stderr=err, text=True) as proc:
        try:
            yield StandIn(proc, log, record)
        finally:
            proc.stdin.close()   # its order to end
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def serve(ready: dict, take, state) -> None:
    """The stand-in's side: says it is `ready`, then hands each order's words to `take` and answers with `state()`,
    until its input closes."""
    print(json.dumps(ready), flush=True)
    for line in sys.stdin:
        words = line.split()
        try:
            if words and words != ["state"]:
                take(*words)
            print(json.dumps(state()), flush=True)
        except (TypeError, ValueError, KeyError) as error:
            print(json.dumps({"error": f"{line.strip()!r}: {error}"}), flush=True)


def serve_node(name: str, make) -> None:
    """`serve` for a stand-in that is the ROS node `name`: `make(node)` is it, with its `take` and `state`."""
    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=[])
    node = rclpy.create_node(name)
    made = make(node)

    def spin():
        with contextlib.suppress(ExternalShutdownException):
            rclpy.spin(node)

    thread = threading.Thread(target=spin, daemon=True)
    thread.start()
    serve({}, made.take, made.state)
    rclpy.try_shutdown()
    thread.join(timeout=5)


def snagging(stack: dict, *, at_m: float = 0.0, lean_deg: float = 10.0, ride_m: float = 0.0017) -> dict:
    """The stack to render the fake arm's robot description from, for work that catches the needle at `at_m` along the
    page's +x from its middle. It leans the fixed page of `stack`, the session's own, down that way, and makes the
    driver's flat skin hard: a tip sent below it stands still. So a tip that rides `ride_m` over the page meets it
    there and the driver's own snag guard trips (latch reason 11), at 10 deg some 9 mm of stroke later. Going up frees
    the needle, and it catches again at the same place."""
    page, driver = stack["page"]["fixed"]["xarm"], copy.deepcopy(stack)
    lean = np.radians(lean_deg)
    page["rpy"][1] = float(lean)
    driver["fake"] = {"page": True, "page_stiffness_n_m": 0.0}   # it does not give
    driver["page"]["fixed"]["xarm"]["xyz"][2] += float(ride_m * np.cos(lean) - at_m * np.sin(lean))
    return driver


class Record:
    """One JSON row a line, each stamped `utc` (as the run's ledger) and `mono` (CLOCK_MONOTONIC, the session's clock)."""

    def __init__(self, path):
        self.out, self.lock = open(path, "w", buffering=1), threading.Lock()  # noqa: SIM115 - as long as the process

    def __call__(self, event: str, **row) -> None:
        with self.lock:
            self.out.write(json.dumps({"utc": time.time(), "mono": time.monotonic(), "event": event, **row}) + "\n")


def fitted(folder, tool: str) -> Path:
    """The checkout as it is with `tool` on the arm, for a graph's TATBOT_REPO: its files by link, and beside them the
    cartridge record a ROS owner keeps. With a probe or a needle fitted, not the tool git names."""
    from tatbot_description import repo_root

    source, repo = repo_root(), Path(folder) / "repo"
    repo.mkdir()
    for entry in source.iterdir():
        (repo / entry.name).symlink_to(entry)
    import cartridge_fit
    import tool_spec

    seed = cartridge_fit.seeded(tool_spec.read_workspace(source)["xarm"], "xarm")
    tip = tool_spec.load_tool(tool, source).touchoff_nominal_m
    cartridge_fit.path(repo, "xarm").parent.mkdir()
    cartridge_fit.write(repo, cartridge_fit.fit(seed, tool, tip, instance=None, utc="2026-01-01T00:00:00Z"))
    return repo


def turn(axis, angle: float) -> np.ndarray:
    """The rotation by `angle` about the unit vector `axis`."""
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k


def pose(xyz, rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = turn((0, 0, 1), rpy[2]) @ turn((0, 1, 0), rpy[1]) @ turn((1, 0, 0), rpy[0])
    out[:3, 3] = xyz
    return out


class Tip:
    """<arm>/base_link <- <arm>/tcp as the arm measures it: each /joint_states through the graph's own robot
    description. `on_move(stamp_s, pose)` is called for every one."""

    def __init__(self, node, arm: str = "xarm", on_move=None):
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String

        self.base, self.tcp, self.on_move = f"{arm}/base_link", f"{arm}/tcp", on_move
        self.chain, self.now = [], None                  # now: (stamp_s, pose)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, "/robot_description", self._description, latched)
        node.create_subscription(JointState, "/joint_states", self._joints, qos_profile_sensor_data)

    def _description(self, msg) -> None:
        joints = {joint.find("child").get("link"): joint for joint in ET.fromstring(msg.data).findall("joint")}
        chain, link = [], self.tcp
        while link != self.base:
            joint = joints[link]
            origin = joint.find("origin")
            at = [[float(v) for v in ((origin.get(key) if origin is not None else None) or "0 0 0").split()]
                  for key in ("xyz", "rpy")]
            axis = None
            if joint.get("type") != "fixed":
                axis = [float(v) for v in joint.find("axis").get("xyz").split()]
            chain.insert(0, (joint.get("name"), pose(*at), axis))
            link = joint.find("parent").get("link")
        self.chain = chain

    def _joints(self, msg) -> None:
        if not self.chain:
            return
        q, out = dict(zip(msg.name, msg.position, strict=True)), np.eye(4)
        for name, origin, axis in self.chain:
            out = out @ origin
            if axis is not None:
                out[:3, :3] = out[:3, :3] @ turn(axis, q[name])
        self.now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, out
        if self.on_move is not None:
            self.on_move(*self.now)
