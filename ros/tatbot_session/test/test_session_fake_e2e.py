"""The session's jobs, whole, through the installed client, on TatbotArm with its fake SDK: every driver interlock live, no
network, no lock. Where things really were comes from the driver's own 400 Hz record, the run's bag, /proc and the
stand-ins, never from the session's word. Each job ends by printing one line, read from the run folder and /proc (pytest -s).

One job:  python3 -m pytest -s -q -p no:cacheprovider -m "slow or not slow" <this file> -k touch_line_lift
from any folder but ros/tatbot_session, where Python would take the package's source for the installed one.
TATBOT_SESSION_PROGRAM names another build of the session than the installed one.

A job that cannot fail proves nothing. TATBOT_JOB_BREAK breaks its world, never the program, and it must then fail:

| Job (-k) | TATBOT_JOB_BREAK | What is broken |
|---|---|---|
| 1 start_touch_line_lift_land | no_paper | there is no paper: no touch may count, and nothing may be drawn |
|   | no_touch | the stack says not to touch: the line lies at the height the stack was told, 1.5 mm off the paper |
|   | driver_lands | the driver is told to land past the session, so nobody lifts the pen first |
| 2 three_touches | no_paper | as above |
| 3 estop_in_a_stroke_then_continue | no_press, no_release | the button is not pressed; it is never let go |
| 4 stop_signal | no_signal | nobody tells the client to stop |
| 4 stop_signal_at_full_speed | no_signal | as above |
| 5 estop_in_a_stroke_then_land | driver_lands | as above |
| 5 started_again_over_the_paper, touched_beside | driver_lands | as above |
| 5 released_estop_lands | decide | the stack says to wait for a person, as in the other jobs |
| 5 goes_silent | heard | the driver goes on saying where the arm stands, and how |
| 5 killed_on_a_touchs_way_down | low | motion.yaml ends the fast way down 1 mm over the paper, not 10 |
| 5 a_lift_that_fails | goes_up | the controller takes the ways up |
| 5 no_way_up_is_free | no_shelf | nothing hangs over the camera |
| 5 no_way_home_is_free | no_shelf | nothing stands where the tip comes to rest |
| 5 a_snagged_needle | no_snag | the driver's snag guard is not armed when the needle is held |
| 6 keys | no_keys | nobody presses one |
| 6 joined_strokes | stop_ends, no_keys | motion.yaml has strokes stop at their ends, so none flies into the next; as above |
| 6 no_deeper_than_the_bound | loose_bound, no_keys | motion.yaml allows 5 mm, not 2; as above |
| 6 depth_hold | no_keys | as above |
| 7 cancelled | redrawn | a second drawing instead of going on with the first |
| 7 killed | alive | the session is not killed |
| 7 from_op | redrawn | as with cancelled |
| 8 through_a_keepout | no_shelf | nothing hangs over the page |
| 8 only_the_tool | short_post | the post ends 30 mm under the tip |
| 8 post_between | no_post | nothing stands between the strokes |
| 8 depth_bound | loose_bound | motion.yaml allows 5 mm, not 2 |
| 8 without_the_depth_key | key_kept | motion.yaml keeps it |
| 8 faster_than_its_guard | slow | the touch is asked at an ordinary speed |
| 8 tool_in_a_cap | no_cap | no file says so |
| 8 another_tools_program | same_tool | the program is for the fitted tool |
| 8 accepted_after_a_stop | no_stop | nobody stops |
| 8 accepted_as_the_session_ends | no_stop | nobody ends the session |
| 8 accepted_late | dated | the late goal says it was due 2 s ago |
| 9 calibration | silent_ball, another_client | the probe says nothing; a second program can send the arm trajectories |
| 9 dead_probe | well | the probe answers as it should |
| 10 real_drawing | from_the_fourth | the client asks for the drawing from its fourth stroke on |
| 16 palette_in_the_way | untold | neither the overhead camera nor the file says where the palette stands |
| 16 palette_on_the_drawing | beside | it stands beside it |
| 17 its_own_heading | unsaid, beside | the program names none; the second line begins where the first one ends |

Two words break the wrist cameras as the rig's own break, and every job must still pass, those without cameras given some:
`gaps`, their pictures come and go as in the two worst minutes of a night (wrist_gaps.json), or `gaps:40` from the 40th second of
them on; `one_wrist`, wrist_2 never sends one.

Job 10 plays a drawing the rig made: TATBOT_JOB_RECORDING names its run folder. Without one it is skipped.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import runpy
import signal
import site
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import session_graph as sg
import standin
import standin_palette

pytestmark = pytest.mark.skipif(not sg.ZENOHD.exists(), reason="needs ROS 2 Jazzy with rmw_zenoh_cpp")
slow = pytest.mark.slow   # over about 40 s, or a busy machine's uneven 400 Hz spoils it; `scripts/check ros` runs these too, alone and after the units
BREAK, _, GAPS_FROM_S = os.environ.get("TATBOT_JOB_BREAK", "").partition(":")
CAME_AND_LOST = json.loads(Path(__file__).with_name("wrist_gaps.json").read_text())["came_and_lost"]
HALF = len(CAME_AND_LOST) // 4 * 2   # the two cameras' bad minutes do not fall together
WRIST = {"gaps": {"wrist_1": CAME_AND_LOST, "wrist_2": CAME_AND_LOST[HALF:] + CAME_AND_LOST[:HALF]}, "one_wrist": {"wrist_2": [0, 1]}}
TOLD_M = 0.0015   # the stack is told the paper this much too high, so only touches can say where it is
FLIGHT = runpy.run_path(str(sg.bringup_config("..").resolve() / "scripts/flight_summary.py"))


class Pico:
    """EST1 frames at 100 Hz from 127.0.0.1, like the relay forwarding a Pico: `state` 1 released, 0 pressed. In a process of
    its own: a test busy with its own sums held the frames back until the driver took the button for dead."""

    SENDS = """
import os, select, socket, sys
state, seq, sock = 1, 0, socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
while True:
    if select.select([0], [], [], 0.01)[0]:
        told = os.read(0, 64).split()
        if not told:
            break
        state = int(told[-1])
    seq += 1
    sock.sendto(b"EST1 %d %d\\n" % (seq, state), ("127.0.0.1", int(sys.argv[1])))
"""

    def __init__(self, port: int):
        self.sends = subprocess.Popen([sys.executable, "-c", self.SENDS, str(port)], stdin=subprocess.PIPE, text=True, bufsize=1)

    def _tell(self, state: int) -> None:
        self.sends.stdin.write(f"{state}\n")

    state = property(fset=_tell)

    def end(self) -> None:
        self.sends.stdin.close()
        self.sends.wait()


class Keypad:
    """The person's keypad: a node that is there before they need it. A new process for each press came up to 4 s late on a busy
    machine, and the stroke was over by then."""

    PRESSES = """
import sys, time
import rclpy
from std_msgs.msg import String
rclpy.init()
node = rclpy.create_node("keypad")
keys = node.create_publisher(String, sys.argv[1], 10)
while not keys.get_subscription_count():
    time.sleep(0.05)
for line in sys.stdin:
    key, times = line.split()
    for _ in range(int(times)):
        keys.publish(String(data=key))
        time.sleep(0.05)
    print("pressed", flush=True)
"""

    def __init__(self, env: dict):
        from tatbot_description import names

        self.node = subprocess.Popen([sys.executable, "-c", self.PRESSES, names.keys_topic("xarm")], env=env, text=True, bufsize=1,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def press(self, key: str, times: int) -> None:
        self.node.stdin.write(f"{key} {times}\n")
        assert "pressed\n" in iter(self.node.stdout.readline, ""), "the keypad is gone"   # zenoh writes its warnings there, too

    def end(self) -> None:
        self.node.kill()
        self.node.wait()


class Lamp:
    """The light service's end of the wire (docs/lights.md): what the session said of itself, each time it changed."""

    def __init__(self):
        self.said, self.sock = [], socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.2)
        self.addr, self.running = f"127.0.0.1:{self.sock.getsockname()[1]}", True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while self.running:
            with contextlib.suppress(TimeoutError):
                message = json.loads(self.sock.recv(4096))
                assert (message["schema"], message["op"], message["source"]) == ("tatbot.light/1", "facts", "session")
                assert message.get("bye") or message["ttl_s"] == 2.0
                now = "bye" if message.get("bye") else message["facts"]
                if not self.said or self.said[-1] != now:
                    self.said.append(now)

    def showed(self, **facts) -> bool:
        return any(now != "bye" and facts.items() <= now.items() for now in self.said)

    def end(self) -> list:
        self.running = False
        self.thread.join()
        self.sock.close()
        return self.said


def _fake_urdf(stack: dict, *, paper: bool = True) -> str:
    from tatbot_description import robot_description

    # the fake paper lies where the fixed page says and gives like the arm and EE mount
    stack["fake"] = {"page": paper, "page_stiffness_n_m": 1500.0, **stack.get("fake", {})}
    return robot_description(sg.repo(), arms=("xarm",), hardware="fake", ros2_control=stack)


def _fake_motion() -> dict:
    """The configured motion with quicker guarded descents, at 0.5 mm/s and not the rig's 0.2: a first one starts 4 mm over
    where the stack puts the paper, not 10. The settling stays. On the configured motion three touches took 250 s (2026-11-18)."""
    motion = sg.fast_motion()
    motion["touch"].update(start_above_m=0.004, slow_m_s=0.0005)
    return motion


@contextlib.contextmanager
def _world(tmp: Path, *, motion: dict | None = None, told_m: float = 0.0, paper: bool = True, touch: bool = False,
           change=lambda stack: None, home: Path | None = None, scene: dict | None = None):
    """A graph with an e-stop button and a paper as high as the rig's (standin.PAGE_Z_M). `told_m`: the stack says it lies this much higher.
    `change` makes the session's stack another; what it returns, if anything, is the driver's own. `home`: a home folder of
    its own, for what the session keeps there. `scene`: what the cameras see (Graph.up)."""
    port = sg.free_port(socket.SOCK_DGRAM)
    stack = sg.base_stack(hardware="fake", flight_path=str(tmp))
    stack["touch"]["enabled"] = touch
    stack["estop"].update(source="udp", udp_port=port, relay_addr="127.0.0.1")
    page = stack["page"]["fixed"]["xarm"]
    page["xyz"][2] = standin.PAGE_Z_M
    arm = change(stack)
    urdf = _fake_urdf(arm or stack, paper=paper)
    pico, keypad = Pico(port), None
    g = sg.Graph(tmp)
    if home:
        g.env.update(HOME=str(home), PYTHONUSERBASE=site.getuserbase())
    g.pico, g.page_z, g.motion, g.base_from_paper = pico, page["xyz"][2], motion or _fake_motion(), _pose(page)
    g.page_told_m, g.page_size_m = told_m, stack["page"]["size_m"]
    if BREAK in WRIST:
        scene = {"sheet": {"xyz": list(page["xyz"])}, **(scene or {})}   # a job without cameras gets them: its paper is the sheet
        scene["wrist"] = {**scene.get("wrist", {}), "gaps": WRIST[BREAK], "gaps_from_s": float(GAPS_FROM_S or 0)}
    page["xyz"][2] += told_m
    try:
        g.up(urdf, stack, motion=g.motion, scene=scene)
        g.session = g.procs[-1]
        g.keypad = keypad = Keypad(g.env)
        yield g
    finally:
        if keypad:
            keypad.end()
        g.stop()
        pico.end()


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    """Jobs 2 to 7 share one. Its drawings do not touch first, so they lie where the stack puts the paper: TOLD_M over it."""
    with _world(tmp_path_factory.mktemp("fake_e2e"), told_m=TOLD_M, paper=BREAK != "no_paper") as g:
        yield g


def _status(graph) -> dict:
    return sg.last_json(graph.client("status", "--json").stdout)["safety"]["xarm"]


def _decide(graph, decision: str) -> dict:
    return sg.last_json(graph.client("decide", decision).stdout)


def _until(true, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if true():
            return True
        time.sleep(0.2)
    return False


def _write_to_the_driver(graph, name: str, value: float) -> None:
    from tatbot_description import names

    group = names.safety_gpio("xarm")
    asked = graph.run(["ros2", "topic", "pub", "--once", "-w", "1", names.safety_commands_topic("xarm"),
                       "control_msgs/msg/DynamicInterfaceGroupValues",
                       json.dumps({"interface_groups": [group],
                                   "interface_values": [{"interface_names": [name], "values": [float(value)]}]})])
    assert asked.returncode == 0, asked.stdout + asked.stderr


def _land_past_the_session(graph) -> None:
    """The driver's landing, asked for as the session asks: nobody lifts the pen first. For breaking a job."""
    _write_to_the_driver(graph, "land", time.time())


# What really happened ------------------------------------------------------------------------------------------------
RUNNING, LANDING, LANDED = 1, 4, 5   # the driver's phases (tatbot_hardware core.hpp)


def _pose(page: dict) -> np.ndarray:
    """base_from_page of a stack's fixed page: xyz and fixed-axis roll, pitch, yaw."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(page["rpy"]), np.sin(page["rpy"])
    out = np.eye(4)
    out[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                   [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]]
    out[:3, 3] = page["xyz"]
    return out


def _flight(graph) -> np.ndarray:
    """Every record of the driver's 400 Hz flight log so far (ros/README.md "Flight log")."""
    records = FLIGHT["read"](graph.tmp / "xarm-flight.bin")
    assert records.dtype == FLIGHT["DTYPES"][2]
    return records


class Way:
    """Where the arm really was from `since` on, 100 times a second, by the driver's own record and the arm's kinematics:
    `t` (Unix s), `phase`, `q`, and over the true paper `xy` (its own frame), `height` and `turn`, the tool's direction."""

    def __init__(self, graph, since: int = 0):
        import tatbot_motion

        records = _flight(graph)[since:]
        self.latched = [(float(r["t"]), int(r["latch_reason"])) for r in
                        records[1:][(np.diff(records["latched"].astype(int)) == 1)]]
        records = records[::4]
        origin = FLIGHT["header"](graph.tmp / "xarm-flight.bin")["realtime0"]
        self.latched = [(origin + t, reason) for t, reason in self.latched]
        self.t, self.phase, self.q = origin + records["t"], records["phase"], records["q"].astype(float)
        kin = tatbot_motion.Kinematics.from_repo(arm="xarm")
        tips = np.linalg.inv(graph.base_from_paper) @ np.array([kin.fk(q) for q in self.q])
        self.xy, self.height, self.turn = tips[:, :2, 3], tips[:, 2, 3], tips[:, :3, 2]


def _bag(run: Path, *topics: str):
    """(Unix s, topic, message) from the run's bags, in the order they were recorded."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    for bag in sorted(Path(run).glob("bag*/")):
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
        kinds = {topic.name: get_message(topic.type) for topic in reader.get_all_topics_and_types() if topic.name in topics}
        assert set(kinds) == set(topics), f"{bag} has no {set(topics) - set(kinds)}"
        reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
        while reader.has_next():
            name, data, stamp = reader.read_next()
            yield stamp * 1e-9, name, deserialize_message(data, kinds[name])


def _guard_modes(run: Path) -> tuple[np.ndarray, np.ndarray]:
    """When the driver said which guard was armed: its own echo, from the bag."""
    from tatbot_description import names

    said = [(t, dict(zip(m.interface_values[0].interface_names, m.interface_values[0].values, strict=True))["guard_mode"])
            for t, _, m in _bag(run, names.safety_states_topic("xarm"))]
    return np.array([t for t, _ in said]), np.array([mode for _, mode in said])


class Inside:
    """The session's process and all it starts, looked at in /proc 50 times a second: is there Python anywhere?"""

    def __init__(self, graph):
        self.pid, self.found, self.seen, self.running = graph.session.pid, set(), set(), True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        turn = 0
        while self.running:
            self._look(maps=turn % 50 == 0)
            turn += 1
            time.sleep(0.02)

    def _look(self, *, maps: bool) -> None:
        tree = [self.pid]
        while tree:
            pid = tree.pop()
            with contextlib.suppress(OSError):   # it ended meanwhile
                program = os.readlink(f"/proc/{pid}/exe")
                if "python" in Path(program).name:
                    self.found.add(Path(program).name)
                if maps or pid not in self.seen:
                    self.seen.add(pid)
                    self.found.update(Path(line.split()[-1]).name for line in Path(f"/proc/{pid}/maps").read_text().splitlines()
                                      if "libpython" in line)
                for task in os.listdir(f"/proc/{pid}/task"):
                    tree += map(int, Path(f"/proc/{pid}/task/{task}/children").read_text().split())

    def end(self) -> str:
        """"no", or what was found."""
        self.running = False
        self.thread.join()
        assert Path(f"/proc/{self.pid}").exists(), "the session is gone"
        self._look(maps=True)
        assert self.seen
        return ", ".join(sorted(self.found)) or "no"


def _rows(run) -> list[dict]:
    """The run's ledger; none for a goal refused before its run had one."""
    return sg.ledger(run) if (Path(run) / "ledger.jsonl").exists() else []


@contextlib.contextmanager
def _job(graph, name: str):
    """One whole job: watches for Python while it runs, then prints its line from what the job put in `facts` and what the
    run folder holds. `facts["run"]` is the folder."""
    inside, facts = Inside(graph), {}
    try:
        yield facts
    finally:
        python = inside.end()
        run, said = facts.pop("run", None), "no run"
        if run:
            rows = _rows(run)
            events = [r["event"] for r in rows if r["event"] in ("sent", "aborted", "done", "skipped") and r["op"][0] != "t"]
            said = f"{json.loads((Path(run) / 'meta.json').read_text())['status']}  ledger: {', '.join(events) or 'none'}"
        print(f"\n{name}  {said}  {'  '.join(facts.values())}  python in process: {python}  run: {run}", flush=True)
    assert python == "no", f"{name}: Python in the session's process tree: {python}"


def _lines(program: Path) -> dict[str, np.ndarray]:
    """What was asked for: each stroke's points every 0.2 mm, in page metres."""
    out = {}
    for op in json.loads(Path(program).read_text())["ops"]:
        if op["op"] == "stroke":
            points = np.array(op["points_m"])
            along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
            at = np.linspace(0.0, along[-1], max(2, int(along[-1] / 0.0002)))
            out[op["id"]] = np.stack([np.interp(at, along, points[:, k]) for k in (0, 1)], axis=1)
    return out


def _ride_m(program: Path, motion: dict) -> float:
    """How high over the paper the cartridge's tube rides: motion.yaml's share of the needles' stroke."""
    return motion["pen"]["ride"]["fraction"] * json.loads(Path(program).read_text())["resources"][0]["tool"]["stroke_mm"] / 1000


def _read_back(run, motion: dict, *, status: str = "ok") -> str:
    """The programs that read a run folder, on this one: the log's index, Rerun's scene and the dose report."""
    from tatbot_contracts import ros_drawn, ros_progress
    from tatbot_contracts.ros_scene import DrawState
    from tatbot_ink import dose

    run, row = Path(run), {}
    for line in (run.parents[1] / "index.jsonl").read_text().splitlines():
        row |= one if (one := json.loads(line))["run_id"] == run.name else {}
    meta = json.loads((run / "meta.json").read_text())
    assert (row["status"], row["dir"], row["exit_code"]) == (status, str(run), meta["exit_code"]) and meta["status"] == status
    assert row["pid"] == meta["node"]["pid"] and row["ended_at"] == meta["ended_at"] > row["started_at"]
    scene = DrawState.load(run)
    scene.poll()
    assert scene.page["used"] and not scene.drawing() and scene.summary()["index"] is None
    ends = [r["op"] for r in _rows(run) if r["event"] in ("done", "aborted") and r.get("line")]
    assert [len(scene.lines[op]) for op in scene.lines] == [ends.count(op) for op in scene.lines] and scene.lines.keys() == set(ends)
    record = dose.drawn(json.loads((run / "program.json").read_text()), motion, ros_drawn.timed_from_rows(ros_progress.read(run / "ledger.jsonl"), "xarm"))
    sent, drawn = (record[key]["middle_per_mm"]["median"] for key in ("sent", "drawn"))
    assert record["unfinished"] == 0 and abs(drawn / sent - 1) < 0.1, dose.drawn_headline(record)
    return f"index, scene and dose read it ({sent:.0f} pokes/mm sent, {drawn:.0f} drawn)"


def _far(points: np.ndarray, from_: np.ndarray) -> float:
    """The farthest any of `points` lies from the nearest of `from_`, metres."""
    return max(float(np.linalg.norm(from_ - p, axis=1).min()) for p in points)


def _marks(way: Way, over_m: float, motion: dict, since: float) -> np.ndarray:
    """When the needles could mark: within the fly's band (motion.yaml draw.fly.band_m) over their path's height."""
    return (way.t > since) & (way.height < over_m + motion["draw"]["fly"]["band_m"]) & (way.phase == RUNNING)


def _drawn(way: Way, line: np.ndarray, over_m: float, motion: dict, *, since: float = 0.0, stopped=()) -> str:
    """The pen marked all of `line` once and nothing beside it, at `over_m` over the true paper away from its ends and from
    where it `stopped` (places on the line)."""
    marks = _marks(way, over_m, motion, since)
    assert marks.any(), f"the pen never came down to {over_m * 1000:.1f} mm over the paper"
    missed, strayed = _far(line, way.xy[marks]), _far(way.xy[marks], line)
    assert missed < 0.0006 and strayed < 0.0015, f"missed {missed * 1000:.2f} mm, strayed {strayed * 1000:.2f} mm"
    length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    travelled = np.linalg.norm(np.diff(way.xy, axis=0), axis=1)[marks[1:] & marks[:-1]].sum()
    assert travelled < length + 0.004 * (1 + len(stopped)), (
        f"{travelled * 1000:.1f} mm under the pen for a line of {length * 1000:.1f} mm")
    inner = marks.copy()
    for end in (line[0], line[-1], *stopped):
        inner &= np.linalg.norm(way.xy - end, axis=1) > 0.004
    off = np.quantile(np.abs(way.height[inner] - over_m), 0.99)
    assert off < 0.0005, f"{off * 1000:.2f} mm off its height"
    return (f"line {np.median(way.height[inner]) * 1000:.2f} mm over the paper (asked {over_m * 1000:.2f}), "
            f"{missed * 1000:.2f} mm off the design")


def _up_before_home(way: Way, owed_m: float = 0.040) -> str:
    """The pen went up along the paper's normal before the driver's landing turned the arm: the 40 mm a landing owes, less 5
    for a tip read while it still moves, and no turn or sideways sweep in the first 20 off the line."""
    home = int(np.flatnonzero(way.phase == LANDING)[0])
    assert way.height[home] > owed_m - 0.005, f"turned home {way.height[home] * 1000:.1f} mm over the paper"
    down = np.flatnonzero(way.height[:home] < 0.005)
    if len(down):
        rise = slice(down[-1], down[-1] + int(np.argmax(way.height[down[-1]:] > 0.020)))
        turned = np.degrees(np.arccos(np.clip(way.turn[rise] @ way.turn[down[-1]], -1, 1))).max()
        swept = np.linalg.norm(way.xy[rise] - way.xy[down[-1]], axis=1).max()
        assert turned < 5 and swept < 0.015, f"turned {turned:.0f} degrees and swept {swept * 1000:.0f} mm close to the paper"
    assert way.phase[-1] == LANDED, "the arm did not come to rest"
    return f"up {way.height[home] * 1000:.0f} mm before it turned home"


def _ready(graph) -> None:
    """The arm awake and free, whatever the job before left."""
    if _status(graph)["landed"]:
        woken = graph.client("wake", timeout=60)
        assert woken.returncode == 0, woken.stdout + woken.stderr
    if _status(graph)["latched"]:   # the driver may come up latched: the e-stop's first frame can be late
        assert _decide(graph, "continue")["accepted"] is True


# The jobs -----------------------------------------------------------------------------------------------------------
@slow
def test_1_start_touch_line_lift_land(tmp_path):
    """Job 1, the smallest whole one. The stack is told the paper 1.5 mm too high, so only touches can say where it is: the
    line must then lie at the ride's height over the true paper, within 0.5 mm, and on the design. A trip is not yet the
    paper: the guard wants 3 N, and the fake paper gives 1 mm for 1.5 N, as the rig's arm and mount do (motion.yaml
    touch.give_n_m). The pen comes straight up off the line before the arm turns home, by the 40 mm the landing owes less
    5 mm for a tip read while it still moves."""
    from tatbot_description import names

    with _world(tmp_path, told_m=TOLD_M, touch=BREAK != "no_touch", paper=BREAK != "no_paper") as graph:
        _ready(graph)
        program = sg.path_program(tmp_path, name="line", paths=[[[0, 0], [0.020, 0.008]]], speed_m_s=0.005)
        line, ride = _lines(program)["s0001"], _ride_m(program, graph.motion)
        with _job(graph, "start_touch_line_lift_land") as facts:
            began = len(_flight(graph))
            draw = graph.client("draw", str(program), timeout=400)
            facts["run"] = run = Path(sg.last_json(draw.stdout)["run_dir"])
            assert draw.returncode == 0, draw.stdout + draw.stderr
            rows = sg.ledger(run)
            assert [r["event"] for r in rows if r.get("op") == "s0001"] == ["sent", "done"], rows
            assert {r["op"]: r["event"] for r in rows if r.get("op")}["t0000"] == "done", rows
            if BREAK == "driver_lands":
                _land_past_the_session(graph)
            else:
                landed = graph.client("decide", "land", timeout=90)
                assert landed.returncode == 0, landed.stdout + landed.stderr
            assert _until(lambda: _status(graph)["landed"], 30) and _status(graph)["latched"] is False

            way = Way(graph, began)
            sent = next(r["t"] for r in rows if r.get("op") == "s0001")
            trips = [t for t, reason in way.latched if reason == names.LATCH_GUARD_TIP_LAG and t < sent]
            assert len(trips) >= 3, f"the paper was touched {len(trips)} times: {way.latched}"
            armed_t, armed = _guard_modes(run)
            low = way.height < graph.page_told_m + 0.002   # nearly down to where the stack puts a paper nobody has touched yet
            for i in np.flatnonzero(low[1:] & ~low[:-1] & (way.t[1:] < trips[0])):
                assert armed[np.searchsorted(armed_t, way.t[i + 1]) - 1] == names.GUARD_TIP_LAG, "went down with no guard armed"
            facts["touched"] = f"touched the paper {len(trips)} times"

            facts["line"] = _drawn(way, line, ride, graph.motion, since=sent)
            facts["up"] = _up_before_home(way)


def test_startup_latch_clears_with_continue_without_a_step(graph):
    # Whether the driver comes up latched (e-stop stale before the first frame, or a first command inside
    # the feedback warm-up) depends on start-up timing; either way `continue` leaves it unlatched.
    latched, at = _status(graph)["latched"], _flight(graph)["q"][-1]
    decision = _decide(graph, "continue")
    assert decision["accepted"] is latched, decision
    right = _status(graph)
    assert right["latched"] is False and right["estop_ok"] is True and right["estop_source"] == 2
    assert np.abs(_flight(graph)["q"][-1] - at).max() < 1e-3


@slow
def test_2_three_touches_find_the_page(graph):
    """Job 2. The stack is told the paper TOLD_M too high. The plane and the three contacts the client gets lie on the true
    paper within 0.3 mm, and the driver's own guard stopped the arm at three places at least."""
    from tatbot_description import names

    _ready(graph)
    with _job(graph, "three_touches") as facts:
        began, touch = len(_flight(graph)), graph.motion["touch"]
        # Three descents confirm the first place and two each of the others, each up to its whole leg and 20 s to plan and
        # travel (the arm node took 387 s in all at the rig's speed, 2026-10-04).
        proc = graph.client("touch", timeout=7 * (touch["max_travel_m"] / touch["slow_m_s"] + 20.0))
        result = sg.last_json(proc.stdout)
        facts["run"] = result["run_dir"]
        assert proc.returncode == 0 and result["tripped"], proc.stdout
        normal, d = np.array(result["plane"][:3]), result["plane"][3]
        off = [abs(-d - graph.page_z), *(abs(c[2] - graph.page_z) for c in result["contacts"])]
        facts["plane"] = f"{len(off) - 1} contacts and the plane at most {max(off) * 1000:.2f} mm off the true paper"
        assert normal[2] > 0.9999 and len(off) == 4 and max(off) < 0.0003, result
        way = Way(graph, began)
        places = np.array([way.xy[np.searchsorted(way.t, t)] for t, reason in way.latched if reason == names.LATCH_GUARD_TIP_LAG])
        assert len(places) >= 6 and np.ptp(places, axis=0).min() > 0.007, places   # the rig touches within 10 mm
        assert _status(graph)["latched"] is False and _status(graph)["guard_mode"] == names.GUARD_NONE


def _stands_still(graph, seconds: float = 3.0) -> bool:
    began = len(_flight(graph))
    time.sleep(seconds)
    return bool(np.ptp(_flight(graph)["q"][began:].astype(float), axis=0).max() < 2e-4)


def test_4_a_stop_signal_in_a_touch_cancels_it(graph):
    """Job 4. A signal to a client in a page touch's guarded descent, where nothing calls the client back until the trip:
    one that waited for a callback ran its handler only then (2026-10-04). It cancels within a wake now, before anything
    was touched, the guard goes off, nothing latches and the arm stands where it was."""
    from tatbot_description import names

    _ready(graph)
    log = "touch-sigterm.log"
    with _job(graph, "sigterm_mid_touch") as facts:
        began = len(_flight(graph))
        proc = graph.client_bg("touch", log=log)
        try:
            deadline = time.monotonic() + 300
            while _status(graph)["guard_mode"] != names.GUARD_TIP_LAG:
                assert proc.poll() is None and time.monotonic() < deadline, (graph.tmp / log).read_text()
            if BREAK != "no_signal":
                proc.send_signal(signal.SIGTERM)
            assert graph.wait_for(log, "cancelling; the arm holds", 2), (graph.tmp / log).read_text()
            # The bag's end may take 15 s, the trajectory's cancel 2, the goal's 5, the client's shutdown 10.
            assert proc.wait(timeout=35) == 1
        finally:
            graph.end(proc)
        result = sg.last_json((graph.tmp / log).read_text())
        facts["run"] = result["run_dir"]
        assert result["message"] == "cancelled" and result["tripped"] is False
        assert Way(graph, began).latched == [], "a cancel latched the arm, or it had touched the paper"
        right = _status(graph)
        assert right["guard_mode"] == names.GUARD_NONE and right["latched"] is False
        assert _stands_still(graph), "the arm still moves after the cancel"
        facts["held"] = "no trip, not latched, the arm stands"


def test_4_a_stop_signal_at_full_speed(graph):
    """Job 4. The client is stopped while the arm crosses the page as fast as it goes. It slows down along its way: a goal cancelled
    there holds the arm where its joints are, 40 mrad behind the command, and the driver latches for that step (2026-12-30)."""
    _ready(graph)
    (x, y, z), turn = HOVER
    with _job(graph, "stop_signal_at_full_speed") as facts:
        across = [("touch", "--move", "--start", x, side, z, "--rpy", *turn) for side in (y, str(float(y) - 0.150))]
        assert graph.client(*across[0], timeout=60).returncode == 0
        began, fastest = len(_flight(graph)), 0.0
        proc = graph.client_bg(*across[1], log="fast.log")
        try:
            while proc.poll() is None:
                last = _flight(graph)[-40:]
                now = float(np.abs(last["q"][-1].astype(float) - last["q"][0]).max() / (last["t"][-1] - last["t"][0]))
                if fastest > 0.2 and now < 1.02 * fastest:   # it no longer gets faster
                    break
                fastest = max(fastest, now)
                time.sleep(0.02)
            if BREAK != "no_signal":
                proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=35) == 1, "it was not stopped"
        finally:
            graph.end(proc)
        result = sg.last_json((graph.tmp / "fast.log").read_text())
        facts["run"] = result["run_dir"]
        assert result["message"] == "cancelled" and Way(graph, began).latched == [] and _stands_still(graph)
        _no_step(graph, began)
        facts["braked"] = f"from {fastest:.2f} rad/s: cancelled, not latched, no step"


@slow
def test_4_a_touch_whose_guard_is_lost(graph):
    """Job 4. The driver answered that the touch guard is on, and lets go of it while the pen goes down: a controller that started
    again, or another program's word. The touch ends there, over the paper, and lifts."""
    from tatbot_description import names

    _ready(graph)
    log = "touch-unguarded.log"
    with _job(graph, "guard_lost_in_a_touch") as facts:
        began = len(_flight(graph))
        proc = graph.client_bg("touch", log=log)
        try:
            deadline = time.monotonic() + 120
            while _status(graph)["guard_mode"] != names.GUARD_TIP_LAG:
                assert proc.poll() is None and time.monotonic() < deadline, (graph.tmp / log).read_text()
            time.sleep(1.0)                           # it stood when the guard went on: now it goes down
            if BREAK != "guard_kept":
                _write_to_the_driver(graph, "guard_mode", names.GUARD_NONE)
            assert proc.wait(timeout=90) == 1, (graph.tmp / log).read_text()
        finally:
            graph.end(proc)
        result = sg.last_json((graph.tmp / log).read_text())
        facts["run"], facts["said"] = result["run_dir"], result["message"]
        assert "let go of the guard" in result["message"], result
        way = Way(graph, began)
        low, after = int(way.height.argmin()), way.height[-1]
        facts["way"] = f"it ended {way.height[low] * 1000:.1f} mm over the paper and stands {after * 1000:.1f} mm over it"
        assert way.latched == [] and way.height[low] > 0.0005 and after > way.height[low] + 0.015, facts["way"]


def _strokes(run) -> list[dict]:
    return [r for r in _rows(run) if r["event"] in ("sent", "aborted", "done", "skipped") and r["op"][0] == "s"]


def _draw_into_a_stroke(graph, name: str, *, drawn_m: float = 0.010, option: dict | None = None, **program):
    """A drawing (a 10 mm square) begun, and `drawn_m` of its first stroke on the paper by the driver's own record, whatever
    the session says it does: its program and the client. `option`: what `tatbot ros draw` wrote onto the copy it sent."""
    path = sent = sg.square_program(graph.tmp, name=name, speed_m_s=0.005, **program)
    if option:
        sent = path.with_name("sent.json")
        sent.write_text(json.dumps(json.loads(path.read_text()) | option))
    began, over = len(_flight(graph)), TOLD_M + _ride_m(path, graph.motion)
    proc = graph.client_bg("draw", str(sent), log=f"{name}.log")
    assert _until(lambda: proc.poll() is not None or _has_drawn(graph, began, over) >= drawn_m, 90) and proc.poll() is None, (
        graph.tmp / f"{name}.log").read_text()
    return path, proc


def _has_drawn(graph, since: int, over_m: float) -> float:
    if len(_flight(graph)) < since + 40:
        return 0.0
    way = Way(graph, since)
    on = _marks(way, over_m, graph.motion, 0.0)
    return float(np.linalg.norm(np.diff(way.xy, axis=0), axis=1)[on[1:] & on[:-1]].sum())


def _no_step(graph, since: int) -> None:
    """No command of the driver since `since` lies further from the one before than 1.6 rad/s take a joint in the time between
    them; a busy machine's driver takes one command twice and the next at double length, so a late record near it counts."""
    records = _flight(graph)[since:]
    step = np.abs(np.diff(records["cmd_q"].astype(float), axis=0)).max(axis=1)
    late = np.lib.stride_tricks.sliding_window_view(np.pad(np.diff(records["t"]), 5, mode="edge"), 11).max(axis=1)
    worst = int(np.argmax(step - 1.6 * np.maximum(late, 0.0025)))
    assert step[worst] <= 1.6 * max(late[worst], 0.0025), f"a step of {step[worst] * 1000:.1f} mrad at {records['t'][worst]:.3f} s"


def _press(graph, name: str) -> None:
    if BREAK != "no_press":
        graph.pico.state = 0
    assert graph.wait_for(f"{name}.log", " latched ", 5), "nothing latched"


def _arc(line: np.ndarray, xy: np.ndarray) -> float:
    """How far along `line` the place nearest to `xy` lies."""
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return float(along[int(np.linalg.norm(line - xy, axis=1).argmin())])


def test_3_estop_in_a_stroke_then_continue(graph):
    """Job 3. While the button is pressed the arm stands and `continue` is refused, naming it. Released and continued, no
    step, and the stroke goes on where the pen had stood: the whole line once."""
    from tatbot_description import names

    _ready(graph)
    name = "estop-continue"
    with _job(graph, "estop_mid_stroke") as facts:
        began = len(_flight(graph))
        program, proc = _draw_into_a_stroke(graph, name)
        try:
            _press(graph, name)
            refused = _decide(graph, "continue")
            assert refused["accepted"] is False and "e-stop" in refused["reason"], refused
            assert _stands_still(graph, 2.0), "the arm moves with the e-stop pressed"
            if BREAK != "no_release":
                graph.pico.state = 1
            assert graph.wait_for(f"{name}.log", " released ", 5), "the release was not seen"
            assert _decide(graph, "continue")["accepted"] is True
            assert proc.wait(timeout=120) == 0, (graph.tmp / f"{name}.log").read_text()
        finally:
            graph.pico.state = 1
            graph.end(proc)
        facts["run"] = run = sg.last_json((graph.tmp / f"{name}.log").read_text())["run_dir"]
        rows, line = _strokes(run), _lines(program)["s0001"]
        assert [r["event"] for r in rows] == ["sent", "aborted", "sent", "done"], rows
        way = Way(graph, began)
        assert [reason for _, reason in way.latched] == [names.LATCH_ESTOP], way.latched
        stood = way.xy[np.searchsorted(way.t, way.latched[0][0]) + 50]   # half a second later: it has stopped
        assert abs(_arc(line, stood) - rows[1]["arc_m"]) < 0.002, (rows[1], _arc(line, stood))
        assert rows[2]["arc_m"] == rows[1]["arc_m"] > 0.001
        _no_step(graph, began)
        facts["again"] = f"resumed at {rows[2]['arc_m'] * 1000:.1f} mm"
        facts["line"] = _drawn(way, line, TOLD_M + _ride_m(program, graph.motion), graph.motion, since=rows[0]["t"], stopped=[stood])


def test_5_estop_in_a_stroke_then_land(graph):
    """Job 5. The person chooses to land: the pen is on the paper, so it comes up first, along the paper's normal. Then the
    arm is at rest and a touch, a move and a drawing are refused, saying how to wake it, with the joints unchanged and no run
    opened (2026-09-29: a move was reported a success with the arm at rest)."""
    _ready(graph)
    name = "estop-land"
    with _job(graph, "estop_then_land") as facts:
        began = len(_flight(graph))
        _, proc = _draw_into_a_stroke(graph, name)
        try:
            _press(graph, name)
            graph.pico.state = 1
            assert graph.wait_for(f"{name}.log", " released ", 5)
            if BREAK == "driver_lands":   # cancelled, unlatched, and landed from where the pen stands
                graph.end(proc)
                assert _decide(graph, "continue")["accepted"] is True
                _land_past_the_session(graph)
            else:
                assert _decide(graph, "land")["accepted"] is True
            assert proc.wait(timeout=120) == 1   # landed, not complete
        finally:
            graph.pico.state = 1
            graph.end(proc)
        facts["run"] = run = sg.last_json((graph.tmp / f"{name}.log").read_text())["run_dir"]
        assert [r["event"] for r in _strokes(run)] == ["sent", "aborted"]
        assert _until(lambda: _status(graph)["landed"], 60) and _status(graph)["latched"] is False
        facts["up"] = _up_before_home(Way(graph, began))
        facts["then"] = _refused_at_rest(graph)


def _refused_at_rest(graph) -> str:
    runs, at = _runs(graph), _flight(graph)["q"][-1].astype(float)
    # a registration hold of 2026-09-29, 120 mm over the page: from rest a joint move reaches it
    program = str(sg.square_program(graph.tmp, name="landed"))
    for goal in (["touch"], ["touch", "--move", "--start", *HOVER[0], "--rpy", *HOVER[1]],
                 ["draw", program]):
        asked = graph.client(*goal)
        assert asked.returncode == 1 and "until it is woken" in asked.stderr, asked.stdout + asked.stderr
    assert _runs(graph) == runs and _status(graph)["landed"] is True
    assert np.abs(_flight(graph)["q"][-1] - at).max() < 1e-6, "a landed arm moved"
    return "at rest it refused a touch, a move and a drawing"


def _runs(graph) -> set[str]:
    return {run.name for workflow in ("ros-touch", "ros-draw") for run in (graph.tmp / "logs" / workflow).glob("*")}


SAYS_CONTINUE = """
import sys
import rclpy
from control_msgs.msg import DynamicInterfaceGroupValues
from tatbot_interfaces.srv import Decide
rclpy.init()
node = rclpy.create_node("says_continue")
decide = node.create_client(Decide, "/tatbot/decide")
heard = []
def hear(message):
    values = message.interface_values[0]
    heard.append(dict(zip(values.interface_names, values.values))["estop_ok"])
node.create_subscription(DynamicInterfaceGroupValues, sys.argv[1], hear, 10)
decide.wait_for_service()
while not (0.0 in heard and heard[-1] == 1.0):
    rclpy.spin_once(node)
asked = decide.call_async(Decide.Request(decision=Decide.Request.CONTINUE))
rclpy.spin_until_future_complete(node, asked, timeout_sec=10.0)
print("accepted" if asked.result().accepted else "refused: " + asked.result().reason, flush=True)
"""


@pytest.mark.parametrize("said", ["continue", "land", "latched_before"])
def test_5_on_the_rig_a_released_estop_lands(tmp_path, said):
    """Job 5 with the rig's own setting, session.estop_release: land. Held, the button holds the arm; released, the pen comes up
    and the arm lands by itself, though somebody said `land` too early, or says `continue` in the same moment: that one won over
    the landing (2026-12-30). `latched_before`: pressed on an arm that had latched in the stroke for another reason, which is
    the one the driver keeps (here a guard whose probe does not answer)."""
    from tatbot_description import names

    def rig(stack):
        stack["session"]["estop_release"] = "decide" if BREAK == "decide" else "land"

    name = "estop-released"
    with _world(tmp_path, told_m=TOLD_M, change=rig) as graph:
        _ready(graph)
        with _job(graph, f"estop_released_lands_{said}_said") as facts:
            began = len(_flight(graph))
            _, proc = _draw_into_a_stroke(graph, name)
            try:
                if said == "latched_before":
                    _write_to_the_driver(graph, "guard_mode", names.GUARD_PROBE)
                    assert graph.wait_for(f"{name}.log", " latched ", 5), "nothing latched"
                _press(graph, name)
                if said == "continue":
                    graph.start([sys.executable, "-c", SAYS_CONTINUE, names.safety_states_topic("xarm")], "says-continue")
                elif said == "land" and BREAK != "decide":
                    assert _decide(graph, said)["accepted"] is True
                assert _stands_still(graph, 5.0), "the arm moves with the e-stop pressed"
                graph.pico.state = 1
                assert proc.wait(timeout=120) == 1, "nothing landed"
            finally:
                graph.pico.state = 1
                graph.end(proc)
            facts["run"] = run = sg.last_json((graph.tmp / f"{name}.log").read_text())["run_dir"]
            assert [r["event"] for r in _strokes(run)] == ["sent", "aborted"]
            assert [r["decision"] for r in sg.ledger(run) if r["event"] == "decision"] == (["land"] if said == "land" else [])
            if said == "continue":
                assert "refused" in (heard := (tmp_path / "says-continue.log").read_text()), heard
            assert _until(lambda: _status(graph)["landed"], 60)
            facts["up"] = _up_before_home(Way(graph, began))
            facts["then"] = _refused_at_rest(graph)


def _smooth(graph, since: int) -> np.ndarray:
    """The driver's commanded tip over the true paper while it ran, every record since `since`: no step in it. A tip no
    further than 15 um from the mean of its five neighbours, and as far as it flies in the time a record near it was late
    (a busy machine's driver takes one command twice and the next one at double length)."""
    import tatbot_motion

    kin, records = tatbot_motion.Kinematics.from_repo(arm="xarm"), _flight(graph)[since:]
    records = records[records["phase"] == RUNNING]
    turn, base = graph.base_from_paper[:3, :3], graph.base_from_paper[:3, 3]
    tips = np.array([kin.fk(q)[:3, 3] for q in records["cmd_q"].astype(float)]) @ turn - base @ turn
    off = np.linalg.norm(tips[2:-2] - np.stack([np.convolve(tips[:, k], np.ones(5) / 5, mode="valid") for k in range(3)], 1), axis=1)
    gaps = np.lib.stride_tricks.sliding_window_view(np.pad(np.diff(records["t"]), 3, mode="edge"), 10)
    speed = np.linalg.norm(tips[4:] - tips[:-4], axis=1) / gaps[:, 3:7].sum(axis=1)
    step = off - speed * np.abs(gaps - 0.0025).max(axis=1)
    assert step.max() < 1.5e-5, f"a step of {off[step.argmax()] * 1e6:.0f} um at {records['t'][step.argmax() + 2]:.3f} s"
    return tips


def _keys(graph, key: str, times: int = 1) -> None:
    if BREAK != "no_keys":
        graph.keypad.press(key, times)


@slow
def test_6_keys_in_a_stroke(graph):
    """Job 6. The person's depth keys while a stroke is drawn: each press is a pen_trim row and moves the pen motion.yaml's
    step along the paper's normal, with no step in the driver's 400 Hz record, one goal for the ledger. Twenty presses more
    stop at pen.trim.limit_m, and forty down never bring it under what the depth bound leaves."""
    _ready(graph)
    trim, step = graph.motion["pen"]["trim"], graph.motion["pen"]["trim"]["step_m"]
    bound = graph.motion["safety"]["max_depth_below_surface_m"]
    with _job(graph, "keys_mid_stroke") as facts:
        began = len(_flight(graph))
        program = sg.square_program(graph.tmp, name="keys", sides=(0.015,), speed_m_s=0.003)
        proc = graph.client_bg("draw", str(program), log="keys.log")
        try:
            assert _until(lambda: _has_drawn(graph, began, TOLD_M + _ride_m(program, graph.motion)) > 0.002, 90)
            for key, times in (("up", 1), ("up", 1), ("down", 1), ("up", 20), ("down", 40)):
                _keys(graph, key, times)
                time.sleep(2 * trim["limit_m"] / trim["speed_m_s"] if times == 20 else 1.0)   # it takes its time to the limit
            assert proc.wait(timeout=180) == 0
        finally:
            graph.end(proc)
        facts["run"] = run = sg.last_json((graph.tmp / "keys.log").read_text())["run_dir"]
        trims = [r["trim_m"] for r in sg.ledger(run) if r["event"] == "pen_trim"]
        assert trims[:3] == pytest.approx([step, 2 * step, step]), trims
        assert max(trims) == pytest.approx(trim["limit_m"]) and min(trims) < 0, trims
        assert [r["event"] for r in _strokes(run)] == ["sent", "done"]
        tips, over = _smooth(graph, began), TOLD_M + _ride_m(program, graph.motion)
        line = _lines(program)["s0001"]
        on = np.array([np.linalg.norm(line - p, axis=1).min() < 0.0005 for p in tips[::40, :2]]).repeat(40)[:len(tips)]
        drawing = np.flatnonzero(on & (tips[:, 2] < over + trim["limit_m"] + 1e-4))
        heights = tips[drawing[0]:drawing[-1] + 1, 2] - over
        for level in (step, 2 * step, trim["limit_m"]):
            assert (np.abs(heights - level) < 2e-5).sum() > 40, f"the pen was never {level * 1000:.2f} mm up"
        assert tips[:, 2].min() > TOLD_M - bound, "deeper than the bound"
        facts["heights"] = f"rode {heights.max() * 1000:.2f} mm up and {-heights.min() * 1000:.2f} mm down, no step"


@slow
def test_6_joined_strokes(tmp_path):
    """Job 6. Three strokes in a row are joined in the air: the pen flies off the end of one and into the next without
    standing at the top of the lift between them, and nothing steps where they join. Four presses up in the first one hold for
    all that follow."""
    motion = _fake_motion()
    if BREAK == "stop_ends":
        motion["draw"]["ends"] = "stop"
    with _world(tmp_path, told_m=TOLD_M, motion=motion) as graph:
        _ready(graph)
        with _job(graph, "joined_strokes") as facts:
            began = len(_flight(graph))
            program = sg.path_program(tmp_path, name="joined", paths=[[[0, 0], [0.020, 0]]] * 3, speed_m_s=0.005)
            over = TOLD_M + _ride_m(program, motion)
            proc = graph.client_bg("draw", str(program), log="joined.log")
            try:
                assert _until(lambda: _has_drawn(graph, began, over) > 0.004, 90), (graph.tmp / "joined.log").read_text()
                _keys(graph, "up", 4)
                assert proc.wait(timeout=180) == 0, (graph.tmp / "joined.log").read_text()
            finally:
                graph.end(proc)
            facts["run"] = run = sg.last_json((graph.tmp / "joined.log").read_text())["run_dir"]
            assert [r["event"] for r in _strokes(run)] == ["sent", "done"] * 3
            way, higher = Way(graph, began), over + 4 * motion["pen"]["trim"]["step_m"]
            marks = np.flatnonzero(_marks(way, higher, motion, 0.0))
            assert _far(np.concatenate(list(_lines(program).values())), way.xy[marks]) < 0.0006
            sent = [r["t"] for r in _strokes(run) if r["event"] == "sent"]
            rode = [float(np.median(way.height[marks][(way.t[marks] > a) & (way.t[marks] < b)])) - over
                    for a, b in zip(sent[1:], (*sent[2:], np.inf), strict=True)]
            assert rode == pytest.approx([higher - over] * 2, abs=1e-4), f"the later strokes rode {rode} m higher"
            _smooth(graph, began)
            tips = np.column_stack([way.xy, way.height - over])
            speed = np.convolve(np.linalg.norm(np.diff(tips, axis=0), axis=1) * 100, np.ones(5) / 5, mode="same")
            up = np.flatnonzero(tips[:-1, 2] > 0.005)
            slowest = speed[up[(up > marks[0]) & (up < marks[-1])]].min()
            assert slowest > 0.002, "it lifted and stood still between two strokes, as after a last one"
            facts["joins"] = (f"in the air between strokes never under {slowest * 1000:.0f} mm/s, the later ones "
                              f"{rode[0] * 1000:.2f} and {rode[1] * 1000:.2f} mm higher, no step")


@slow
def test_6_no_deeper_than_the_bound(tmp_path, monkeypatch):
    """Interlock. The depth bound holds for the keys, too: sixteen presses down in a stroke ask for 4 mm, and the pen goes to
    motion.yaml's 2 mm under the page and no deeper, in this stroke and in the one joined on."""
    monkeypatch.setenv("TATBOT_REPO", str(standin.fitted(tmp_path, "kasimir-felt-marker")))
    motion, bound = _fake_motion(), 0.002
    motion["safety"]["max_depth_below_surface_m"] = 0.005 if BREAK == "loose_bound" else bound
    with _world(tmp_path, motion=motion, paper=False) as graph:
        _ready(graph)
        with _job(graph, "no_deeper_than_the_bound") as facts:
            began = len(_flight(graph))
            program = sg.path_program(tmp_path, name="deep", paths=[[[0, 0], [0.040, 0]]] * 2, speed_m_s=0.005, tool="kasimir-felt-marker")
            proc = graph.client_bg("draw", str(program), log="deep.log")
            try:
                assert _until(lambda: _has_drawn(graph, began, motion["pen"]["press"]["lift_m"]) > 0.004, 90), (graph.tmp / "deep.log").read_text()
                _keys(graph, "down", 16)
                assert proc.wait(timeout=180) == 0, (graph.tmp / "deep.log").read_text()
            finally:
                graph.end(proc)
            facts["run"] = run = sg.last_json((graph.tmp / "deep.log").read_text())["run_dir"]
            assert [r["event"] for r in _strokes(run)] == ["sent", "done"] * 2
            tips, way = _smooth(graph, began), Way(graph, began)
            second = way.t > [r["t"] for r in _strokes(run) if r["event"] == "sent"][1]
            lowest = tips[:, 2].min(), way.height[second].min()
            facts["depth"] = f"sent to {-lowest[0] * 1000:.3f} mm under the page at most, the second stroke at {-lowest[1] * 1000:.2f} mm"
            assert -bound - 1e-5 < lowest[0] < 1e-4 - bound and lowest[1] < 2e-4 - bound, facts["depth"]


def _hold(graph, log: str, run_key, *, seconds: float = 90) -> None:
    """A person at the keypad: when the pen stands at a depth hold, `run_key` presses, and Fn+E takes the depth. Pressed before the
    pen is down, it takes none."""
    assert graph.wait_for(log, "Fn+E takes the", seconds), (graph.tmp / log).read_text()
    _keys(graph, "dip")
    assert _until(lambda: _stands_still(graph, 1.0), 30), "the pen does not come to stand"
    run_key()
    _keys(graph, "dip")


@slow
def test_6_the_depth_hold(tmp_path, monkeypatch):
    """Job 6. What the kiosk asks for in every drawing: the marker stands 4 mm over its first point, the keys lower it until it
    touches a paper the stack puts 1.5 mm too high, Fn+E takes that depth, the pen comes up, and both strokes are drawn there. It
    stands for longer than one window of the hold, and nothing steps where the next one begins. Stopped in the second stroke and
    resumed, it draws the rest at the depth that was taken, and asks nobody again. Neither the taking nor the stop steps."""
    from tatbot_contracts.ros_program import held_first

    monkeypatch.setenv("TATBOT_REPO", str(standin.fitted(tmp_path, "kasimir-felt-marker")))
    motion = _fake_motion()
    trim, lift = motion["pen"]["trim"], motion["pen"]["press"]["lift_m"]
    trim["hold"]["window_s"] = 4.0
    with _world(tmp_path, told_m=TOLD_M, motion=motion) as graph:
        _ready(graph)
        with _job(graph, "depth_hold") as facts:
            began, heights = len(_flight(graph)), {}
            program = sg.path_program(tmp_path, name="hold", paths=[[[0, 0], [0.020, 0]]] * 2, speed_m_s=0.005,
                                      tool="kasimir-felt-marker")
            program.write_text(json.dumps(held_first(json.loads(program.read_text()))))
            down = round((trim["hold"]["start_m"] + lift + TOLD_M) / trim["step_m"])   # to the paper, a step at a time

            def stands(at: str) -> None:
                assert _until(lambda: _stands_still(graph, 1.0), 30)
                heights[at] = Way(graph, began).height[-1]

            def lower() -> None:
                stands("start")
                _keys(graph, "up", 2)                 # further up than any stroke may be: the skin may stand higher than it was told
                stands("two up")
                _keys(graph, "down", 8)
                stands("six down")
                _keys(graph, "reset")
                stands("reset")
                time.sleep(4.0)                       # into another window
                _keys(graph, "down", down)
                stands("touch")

            proc = graph.client_bg("draw", str(program), log="hold.log")
            try:
                _hold(graph, "hold.log", lower)
                assert graph.wait_for("hold.log", "s0002 draw", 60), (graph.tmp / "hold.log").read_text()
                time.sleep(1.5)
                proc.send_signal(signal.SIGTERM)
                assert proc.wait(timeout=60) == 1, (graph.tmp / "hold.log").read_text()
            finally:
                graph.end(proc)
            _smooth(graph, began)
            stopped = sg.last_json((graph.tmp / "hold.log").read_text())
            facts["run"] = run = stopped["run_dir"]
            again = graph.client("draw", str(program), "--run-id", stopped["run_id"], timeout=120)
            assert again.returncode == 0, again.stdout + again.stderr
            start = trim["hold"]["start_m"] + lift + TOLD_M
            assert [heights[at] for at in ("start", "two up", "six down", "reset", "touch")] == pytest.approx(
                [start, start + 2 * trim["step_m"], start - 6 * trim["step_m"], start, 0.0], abs=1e-4), heights
            taken = -lift - TOLD_M
            holds = [r for r in sg.ledger(run) if r["event"] == "depth_hold"]
            assert [(r["state"], r["op"], r["mode"], r.get("trim_m")) for r in holds] == [
                ("holding", "s0001", "touch", None), ("taken", "s0001", "touch", pytest.approx(taken))], holds
            assert holds[1]["dry_s"] > 8.0
            first = next(r for r in sg.ledger(run) if r["event"] == "pen_trim")
            assert (first["trim_m"], first["start"]) == (trim["hold"]["start_m"], True), first
            assert [r["event"] for r in _strokes(run)] == ["sent", "done", "sent", "aborted", "sent", "done"]
            way, lines = Way(graph, began), _lines(program)
            sent = next(r["t"] for r in _strokes(run))
            up = way.height[(way.t > holds[1]["t"] - 0.5) & (way.t < sent)].max()
            assert up > 0.005, f"up {up * 1000:.1f} mm between the hold and its stroke"
            marks = _marks(way, 0.0, motion, sent)
            missed = _far(np.concatenate(list(lines.values())), way.xy[marks])
            resumed = way.t > next(r["t"] for r in reversed(_strokes(run)) if r["event"] == "sent")
            deep, then = np.median(way.height[marks & ~resumed]), np.median(way.height[marks & resumed])
            assert missed < 0.0006 and max(abs(deep), abs(then)) < 2e-4, (
                f"missed {missed * 1000:.2f} mm, drew at {deep * 1000:.2f} mm, resumed at {then * 1000:.2f} mm")
            facts["depth"] = (f"stood {heights['start'] * 1000:.2f} mm up, taken at {taken * 1000:+.2f} mm after {holds[1]['dry_s']} s, "
                              f"drew {deep * 1000:.2f} mm over the paper, {then * 1000:.2f} mm when resumed")


def test_6_dots(graph):
    """Job 6. Shading by dots (a stipple op): the needle goes in at each one, stays for its dwell, and is up to hop_m over the
    path in between."""
    _ready(graph)
    with _job(graph, "dots") as facts:
        began = len(_flight(graph))
        program = sg.path_program(graph.tmp, name="dots", paths=[[[0, 0], [0.010, 0]]], speed_m_s=0.005)
        asked = json.loads(program.read_text())
        dots = np.array([[x, y] for y in (-0.004, 0.0, 0.004) for x in (-0.006, 0.0, 0.006)])
        op = next(o for o in asked["ops"] if o["op"] == "stroke")
        for key in ("closed", "continues", "planned_drawing_s", "deposition"):
            op.pop(key, None)
        op.update(op="stipple", points_m=dots.tolist(), dwell_s=0.1, hop_m=0.003)
        program.write_text(json.dumps(asked))
        done = graph.client("draw", str(program), timeout=120)
        facts["run"] = run = sg.last_json(done.stdout)["run_dir"]
        assert done.returncode == 0, done.stdout + done.stderr
        assert [(r["event"], r["arc_m"]) for r in _strokes(run)] == [("sent", 0.0), ("done", 9.0)]
        way, over = Way(graph, began), TOLD_M + _ride_m(program, graph.motion)
        low = np.flatnonzero((np.abs(way.height - over) < 1e-4) & (way.phase == RUNNING))
        made = np.split(low, np.flatnonzero(np.diff(low) > 1) + 1)
        off = [np.linalg.norm(way.xy[one].mean(axis=0) - dot) for one, dot in zip(made, dots, strict=True)]
        stays = [len(one) / 100 for one in made]
        hops = [way.height[a[-1]:b[0]].max() - over for a, b in zip(made, made[1:], strict=False)]
        assert max(off) < 2e-4 and min(stays) > 0.08 and min(hops) > 0.0028, (off, stays, hops)
        facts["dots"] = (f"{len(made)} dots, {max(off) * 1000:.2f} mm off at most, {min(stays):.2f} to {max(stays):.2f} s in, "
                         f"{min(hops) * 1000:.1f} mm up between them")


def test_5_started_again_over_the_paper_then_land(tmp_path):
    """The session dies with the pen on the paper. The one started in its place knows no page: told to land, it backs the pen
    out along its own axis first (motion.yaml approach.withdraw_m), then the arm turns home."""
    with _world(tmp_path, told_m=TOLD_M) as graph:
        _ready(graph)
        _, proc = _draw_into_a_stroke(graph, "died")
        graph.session.kill()
        graph.session.wait()
        proc.wait(timeout=60)
        assert _until(lambda: _stands_still(graph, 1.0), 60)
        began = len(_flight(graph))
        graph.session = graph.start(graph.session.args, "session-again")
        assert _until(lambda: graph.client("status", "--json").returncode == 0, 30)
        with _job(graph, "land_without_a_page") as facts:
            facts["run"] = max((graph.tmp / "logs/ros-draw").glob("2*"))
            if BREAK == "driver_lands":
                _land_past_the_session(graph)
            else:
                assert _decide(graph, "land")["accepted"] is True
            assert _until(lambda: _status(graph)["landed"], 60)
            facts["up"] = _up_before_home(Way(graph, began), graph.motion["approach"]["withdraw_m"])


# What a landing owes the skin (tatbot_session/native/touch.hpp, Lander) ---------------------------------------------------
REFUSE_WAYS = """
import pathlib, sys
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
kind, (asked, true, stuck) = FollowJointTrajectory.Impl.SendGoalService, sys.argv[1:]
rclpy.init()
node = rclpy.create_node("refuses_ways")
group = ReentrantCallbackGroup()
client = node.create_client(kind, true, callback_group=group)
async def pass_on(request, response):
    if pathlib.Path(stuck).exists() and len(request.goal.trajectory.points) > 1:
        print("refused a way", flush=True)
        return response
    return await client.call_async(request)
node.create_service(kind, asked, pass_on, callback_group=group)
print("up", flush=True)
rclpy.spin(node, MultiThreadedExecutor(4))
"""


def _again(graph, *args: str) -> None:
    """Another session in the place of this one."""
    graph.session.kill()
    graph.session.wait()
    graph.session = graph.start([*graph.session.args, *args], f"session-{len(graph.procs)}")
    assert _until(lambda: graph.client("status", "--json").returncode == 0, 30)


def _stays_down(graph, began: int, asked, *why: str, low: float = 0.002) -> str:
    """A landing that was refused: it says why, the driver never began one, and the pen is where it was."""
    text = asked if isinstance(asked, str) else asked["reason"]
    assert "does not land" in text and all(word in text for word in why), text
    way = Way(graph, began)
    assert not np.isin(way.phase, (LANDING, LANDED)).any(), "it turned home with the pen on the paper"
    assert abs(way.height[-1]) < low, f"{way.height[-1] * 1000:.1f} mm over the paper"
    return text


def _land_action(graph, clear_of_skin: bool = False) -> str:
    """A program's landing: nobody has looked at the needle. `clear_of_skin`: it says that it checked the way, as calibration does."""
    asked = graph.run(["ros2", "action", "send_goal", "/tatbot/land", "tatbot_interfaces/action/Land",
                       json.dumps({"arms": ["xarm"], "clear_of_skin": clear_of_skin})], timeout=90)
    assert re.search(r"landed:\s+- false", asked.stdout), asked.stdout + asked.stderr
    return asked.stdout


def test_5_a_lift_that_fails_does_not_land(tmp_path):
    """The pen stands on the paper and the controller takes no way up. The landing would turn the wrist and sweep the needles
    over the skin, so nothing lands: not the run itself, not a program, not a person's first word. A person who has heard why
    and says it again lands from there."""
    from tatbot_description import names

    send = f"/{names.arm_controller('xarm')}/follow_joint_trajectory/_action/send_goal"
    stuck, name = tmp_path / "stuck", "no-lift"
    with _world(tmp_path, told_m=TOLD_M) as graph:
        graph.start([sys.executable, "-c", REFUSE_WAYS, "/judge/send_goal", send, str(stuck)], "relay")
        assert graph.wait_for("relay.log", "up", 20), (tmp_path / "relay.log").read_text()
        _again(graph, "-r", f"{send}:=/judge/send_goal")
        _ready(graph)
        with _job(graph, "a_lift_that_fails") as facts:
            _, proc = _draw_into_a_stroke(graph, name)
            try:
                _press(graph, name)
                if BREAK != "goes_up":
                    stuck.touch()
                began = len(_flight(graph))
                graph.pico.state = 1
                assert graph.wait_for(f"{name}.log", " released ", 5)
                assert _decide(graph, "land")["accepted"] is True
                assert proc.wait(timeout=120) == 1
            finally:
                graph.pico.state = 1
                graph.end(proc)
            said = (tmp_path / f"{name}.log").read_text()
            facts["run"] = sg.last_json(said)["run_dir"]
            _stays_down(graph, began, said, low=TOLD_M + 0.002)
            _stays_down(graph, began, _land_action(graph), low=TOLD_M + 0.002)
            first = _decide(graph, "land")
            assert first["accepted"] is False
            _stays_down(graph, began, first, "a second", low=TOLD_M + 0.002)
            assert _decide(graph, "land")["accepted"] is True
            assert _until(lambda: _status(graph)["landed"], 30)
            facts["landed"] = "held three times with the pen down, landed on a person's second word"


def _switch(graph, how: str, controller: str) -> None:
    if BREAK != "heard":
        done = graph.run(["ros2", "control", "switch_controllers", "--strict", f"--{how}", controller])
        assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("what", ["joints", "driver"])
def test_5_the_arm_goes_silent(tmp_path, what):
    """Interlock. The pen is on the paper, and nobody hears any more where the arm stands, or whether the driver has latched. The
    session takes no old word for it: a stroke under a silent driver stops, and nothing lands, however often it is asked. Heard
    again, the pen comes up and the arm lands."""
    name, controller, why = f"silent-{what}", *{"joints": ("joint_state_broadcaster", "/joint_states is silent"),
                                                "driver": ("xarm_safety_controller", "safety state is silent")}[what]
    with _world(tmp_path, told_m=TOLD_M) as graph:
        _ready(graph)
        with _job(graph, f"silent_{what}") as facts:
            _, proc = _draw_into_a_stroke(graph, name)
            try:
                if what == "joints":
                    _press(graph, name)
                _switch(graph, "deactivate", controller)
                assert _until(lambda: _stands_still(graph, 0.5), 5), "it draws on under a silent driver"
                began, graph.pico.state = len(_flight(graph)), 1
                assert graph.wait_for(f"{name}.log", " latched ", 5)
                if what == "joints":
                    assert graph.wait_for(f"{name}.log", " released ", 5)
                _decide(graph, "land")
                assert proc.wait(timeout=120) == 1
            finally:
                graph.pico.state = 1
                graph.end(proc)
            said = (tmp_path / f"{name}.log").read_text()
            facts["run"] = sg.last_json(said)["run_dir"]
            for asked in (said, *(_decide(graph, "land")["reason"] for _ in range(2))):
                assert why in asked, asked
            way = Way(graph, began)
            assert not np.isin(way.phase, (LANDING, LANDED)).any() and way.height[-1] < TOLD_M + 0.002, "it landed, or left the paper"
            _switch(graph, "activate", controller)
            assert _until(lambda: _decide(graph, "land")["accepted"], 30)
            assert _until(lambda: _status(graph)["landed"], 60)
            facts["up"] = f"held three times, then {_up_before_home(Way(graph, began))}"


def test_5_killed_on_a_touchs_way_down(tmp_path):
    """Interlock. A touch's fast way down stops 10 mm over where the paper is expected (motion.yaml touch.slow_above_m), and the
    driver's guard goes on there, before the slow way is sent. So a session that dies on the way leaves the pen up there: as one goal
    with the guard put on in the middle, it went 15 mm into the paper (2026-12-30)."""
    motion = _fake_motion()
    motion["touch"]["max_travel_m"] = 0.025
    if BREAK == "low":
        motion["touch"]["slow_above_m"] = 0.001
    with _world(tmp_path, motion=motion) as graph:
        _ready(graph)
        over, began = (graph.base_from_paper @ [0.0, 0.0, 0.020, 1.0])[:3], len(_flight(graph))
        proc = graph.client_bg("touch", "--start", *(f"{v:.4f}" for v in over), "--direction", "0", "0", "-1", "--prior", "0.020",
                               log="killed.log")
        assert _until(lambda: len(_flight(graph)) > began + 40 and Way(graph, began).height[-1] < 0.018, 60), (tmp_path / "killed.log").read_text()
        graph.session.kill()
        proc.wait(timeout=60)
        assert _until(lambda: _stands_still(graph, 1.0), 60)
        _again(graph)
        with _job(graph, "killed_on_a_touchs_way_down") as facts:
            facts["run"] = max((tmp_path / "logs/ros-touch").glob("2*"))
            low = Way(graph, began).height.min()
            assert low > 0.008, f"the pen went on to {low * 1000:.1f} mm over the paper"
            facts["stood"] = f"stopped {low * 1000:.1f} mm over the paper"


def test_5_no_way_up_is_free(tmp_path):
    """The session died with the pen on the paper, and now a shelf hangs 17 mm over a wrist camera's plug. The one
    started in its place knows no page, so it goes out along the pen: no 30 mm, no 15, but one step of 5. It holds there and names the shelf.
    A person's second word lands it."""
    import tatbot_motion
    import yaml

    with _world(tmp_path, told_m=TOLD_M) as graph:
        _ready(graph)
        _, proc = _draw_into_a_stroke(graph, "died")
        graph.session.kill()
        graph.pico.state = 0
        proc.wait(timeout=60)
        assert _until(lambda: _stands_still(graph, 0.5), 20)
        graph.pico.state = 1
        camera = tatbot_motion.Kinematics.from_repo(arm="xarm").frame(_flight(graph)["q"][-1].astype(float), "xarm/realsense1_link")
        plug = camera[:3, :3] @ [-0.0185, 0.075, 0.0] + camera[:3, 3]   # 13 mm thick all round, and nothing else over it
        gap = 0.200 if BREAK == "no_shelf" else 0.017
        shelf = _keepout(tmp_path, id="judge_shelf", kind="box", center_m=(plug + [0.0, 0.0, 0.013 + gap + 0.010]).tolist(),
                         size_m=[0.02, 0.02, 0.02])
        stack = yaml.safe_load((tmp_path / "stack.yaml").read_text())
        (tmp_path / "stack.yaml").write_text(yaml.safe_dump({**stack, "keepouts": shelf}))
        began = len(_flight(graph))
        _again(graph)
        with _job(graph, "no_way_up_is_free") as facts:
            facts["run"] = max((tmp_path / "logs/ros-draw").glob("2*"))
            first = _decide(graph, "land")
            assert first["accepted"] is False
            _stays_down(graph, began, first, "judge_shelf", "a second", low=0.010)
            way = Way(graph, began)
            up = way.height[-1] - way.height[0]
            assert 0.004 < up < 0.006, f"it went {up * 1000:.1f} mm up"
            facts["up"] = f"went {up * 1000:.1f} mm up to the shelf"
            assert _decide(graph, "land")["accepted"] is True
            assert _until(lambda: _status(graph)["landed"], 30)
            facts["landed"] = "held there, landed on a person's second word"


def test_5_no_way_home_is_free(tmp_path):
    """After a drawing the lift works, but a box stands where the landing's swing ends. The arm holds up there and names the box,
    whoever asks and however often: a person's second word is for a needle that cannot come up, not for a way through a box."""
    import tatbot_motion
    import yaml

    with _world(tmp_path) as graph:
        rest = tatbot_motion.Kinematics.from_repo(arm="xarm").fk(_flight(graph)["q"][-1].astype(float))[:3, 3]
        _ready(graph)
        program = sg.path_program(tmp_path, name="line", paths=[[[0, 0], [0.010, 0.0]]], speed_m_s=0.01)
        draw = graph.client("draw", str(program), timeout=300)
        assert draw.returncode == 0, draw.stdout + draw.stderr
        box = _keepout(tmp_path, id="judge_box", kind="box", center_m=(rest - [0, 0, 0.5 if BREAK == "no_shelf" else 0]).tolist(),
                       size_m=[0.05, 0.05, 0.05])
        stack = yaml.safe_load((tmp_path / "stack.yaml").read_text())
        (tmp_path / "stack.yaml").write_text(yaml.safe_dump({**stack, "keepouts": box}))
        _again(graph)
        with _job(graph, "no_way_home_is_free") as facts:
            facts["run"] = max((tmp_path / "logs/ros-draw").glob("2*"))
            began = len(_flight(graph))
            said, up = [_land_action(graph)], Way(graph, began).height[-1]
            said += [_decide(graph, "land") for _ in range(3)]
            assert not any(answer["accepted"] for answer in said[1:]), said
            assert all("judge_box" in text for text in (said[0], *(answer["reason"] for answer in said[1:]))), said
            way = Way(graph, began)
            assert not np.isin(way.phase, (LANDING, LANDED)).any() and way.height[-1] > 0.035, "it turned home"
            assert abs(way.height[-1] - up) < 0.001, "it goes further up with every word"
            facts["held"] = f"held {way.height[-1] * 1000:.0f} mm up, asked four times"


@slow
@pytest.mark.parametrize("work", ["lets_go", "holds"])
def test_5_a_snagged_needle_comes_out_first(tmp_path, work):
    """The work holds the needle and the driver's snag guard has stopped the arm. A landing goes 10 mm out along the needle
    with that guard still on, stops, and only then lifts. When the guard trips on the way out as well, the arm holds and a
    person is asked to free the needle; until it is free no word of his lands it, not a third either, and no program that
    says it checked the way."""
    from tatbot_description import names

    motion = _fake_motion()
    motion["pen"]["mode"] = "press"
    motion["pen"]["press"]["lift_m"] = -0.003   # the paper stops the tip, so the arm falls 3 mm behind its command

    def held(stack):
        stack["fake"] = {"page": True, "page_stiffness_n_m": 0.0}
        stack["safety"]["snag"]["off_m"] = 0.00005 if work == "holds" else 0.0015   # on the way out it lags by 0.1 mm

    with _world(tmp_path, motion=motion, paper=None, change=held) as graph:
        _ready(graph)
        proc = graph.client_bg("draw", str(sg.square_program(tmp_path, name="snagged", sides=(0.015,))), log="snagged.log")
        assert graph.wait_for("snagged.log", " s0001 draw", 60), (tmp_path / "snagged.log").read_text()
        time.sleep(1.0)
        graph.session.kill()
        if BREAK != "no_snag":
            _write_to_the_driver(graph, "guard_mode", names.GUARD_SNAG)
        proc.wait(timeout=60)
        assert _until(lambda: _stands_still(graph, 0.5), 20)
        assert _flight(graph)["latch_reason"][-1] == names.LATCH_GUARD_SNAG, "the driver's snag guard did not stop it"
        began = len(_flight(graph))
        _again(graph)
        with _job(graph, f"a_snagged_needle_{work}") as facts:
            facts["run"] = max((tmp_path / "logs/ros-draw").glob("2*"))
            asked = _decide(graph, "land")
            if work == "holds":
                for again in (asked, _decide(graph, "land"), _decide(graph, "land")):
                    assert again["accepted"] is False
                    said = _stays_down(graph, began, again, "free it", low=0.030)   # each try pulls some millimetres
                _stays_down(graph, began, _land_action(graph, clear_of_skin=True), "free it", low=0.040)
                facts["said"] = f'"{said}"'
                return
            assert asked["accepted"] is True and _until(lambda: _status(graph)["landed"], 60)
            way = Way(graph, began)
            home = int(np.flatnonzero(way.phase == LANDING)[0])
            still = np.abs(np.gradient(way.height[:home], way.t[:home])) < 0.0005
            rests = way.height[:home][still & (way.height[:home] > 0.005) & (way.height[:home] < 0.030)]
            assert len(rests) and np.ptp(rests) < 0.002, "it did not stop on the way out"
            out = np.median(rests) - way.height[0]
            assert 0.008 < out < 0.012, f"first {out * 1000:.1f} mm out"
            facts["up"] = f"first {out * 1000:.1f} mm out along the needle, then {_up_before_home(way)}"


@slow
def test_5_touched_beside_the_page_then_land(tmp_path):
    """The page was touched, and then the table 50 mm beside its edge, where the tip stays. Told to land, the pen comes up
    before the arm turns home (both rivals' first programs took a tip that far off for one clear of the skin, 2026-12-30), and
    crosses well over where it stood: nobody told what it touched, and a limb's crest may stand between there and its rest."""
    with _world(tmp_path) as graph:
        _ready(graph)
        with _job(graph, "land_beside_the_page") as facts:
            assert graph.client("touch", timeout=200).returncode == 0
            beside = (graph.base_from_paper @ [graph.page_size_m[0] / 2 + 0.050, 0.0, 0.004, 1.0])[:3]
            asked = graph.client("touch", "--start", *(f"{v:.4f}" for v in beside), "--direction", "0", "0", "-1", timeout=90)
            result, began = sg.last_json(asked.stdout), len(_flight(graph))
            facts["run"] = result["run_dir"]
            assert asked.returncode == 0 and result["tripped"], asked.stdout + asked.stderr
            if BREAK == "driver_lands":
                _land_past_the_session(graph)
            else:
                assert _decide(graph, "land")["accepted"] is True
            assert _until(lambda: _status(graph)["landed"], 60)
            way = Way(graph, began)
            assert way.height[0] < 0.002, f"the tip did not stay on the paper: {way.height[0] * 1000:.1f} mm"
            facts["up"] = _up_before_home(way, graph.motion["approach"]["withdraw_m"])
            between = (np.linalg.norm(way.xy - way.xy[0], axis=1) > 0.010) & (np.linalg.norm(way.xy - way.xy[-1], axis=1) > 0.035)
            facts["across"] = f"{(across := way.height[between].min()) * 1000:.0f} mm over the touched place"
            assert across > 0.080, f"it crosses only {facts['across']}"


@slow
def test_7_cancelled_in_a_stroke_then_resumed(graph):
    """Job 7. A drawing cancelled in its first stroke goes on by its run id at the same place, and does so again when it is
    cancelled in what was left of it: the line lies there once, and whole. It was begun with `tatbot ros draw --site`, which
    is written onto the copy sent and refused with --resume: that sends the file as it is."""
    _ready(graph)
    name = "cancelled"
    with _job(graph, "cancelled_then_resumed") as facts:
        began = len(_flight(graph))
        program, proc = _draw_into_a_stroke(graph, name, option={"placement": {"site": "forearm:left"}})
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=60) == 1
        first = sg.last_json((graph.tmp / f"{name}.log").read_text())
        facts["run"] = run = first["run_dir"]
        assert _stands_still(graph) and _status(graph)["latched"] is False
        go_on = [] if BREAK == "redrawn" else ["--run-id", first["run_id"]]
        proc = graph.client_bg("draw", str(program), *go_on, log="again.log")
        assert graph.wait_for("again.log", " draw", 90), (graph.tmp / "again.log").read_text()
        time.sleep(2.0)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=60) == 1
        again = graph.client("draw", str(program), *go_on, timeout=120)
        assert again.returncode == 0, again.stdout + again.stderr
        assert sg.last_json(again.stdout)["run_id"] == first["run_id"]
        rows, line = _strokes(run), _lines(program)["s0001"]
        assert [r["event"] for r in rows] == ["sent", "aborted", "sent", "aborted", "sent", "done"], rows
        at = [r["arc_m"] for r in rows]
        assert at[2] == at[1] and at[4] == at[3] and 0.0 < at[1] < at[3] - 0.004 < 0.034, at
        facts["again"] = f"resumed at {at[2] * 1000:.1f} and {at[4] * 1000:.1f} mm"
        facts["line"] = _drawn(Way(graph, began), line, TOLD_M + _ride_m(program, graph.motion), graph.motion,
                               stopped=[line[int(arc / 0.040 * (len(line) - 1))] for arc in (at[1], at[3])])
        facts["read"] = _read_back(run, graph.motion)


@slow
def test_7_from_op_leaves_the_rest_out(tmp_path):
    """Job 7. A drawing begun at its second stroke and cancelled there goes on there: the first stroke, which may be on the
    skin already, stays left out."""
    with _world(tmp_path, told_m=TOLD_M) as graph:
        _ready(graph)
        program = sg.path_program(tmp_path, name="from", paths=[[[0, 0], [0.020, 0]], [[0, 0.01], [0.030, 0.01]]], speed_m_s=0.005)
        with _job(graph, "from_op") as facts:
            began, over = len(_flight(graph)), TOLD_M + _ride_m(program, graph.motion)
            proc = graph.client_bg("draw", str(program), "--from-op", "s0002", log="from.log")
            try:
                assert _until(lambda: _has_drawn(graph, began, over) > 0.008, 90), (graph.tmp / "from.log").read_text()
                proc.send_signal(signal.SIGTERM)
                assert proc.wait(timeout=60) == 1
            finally:
                graph.end(proc)
            first = sg.last_json((graph.tmp / "from.log").read_text())
            again = graph.client("draw", str(program), *([] if BREAK == "redrawn" else ["--run-id", first["run_id"]]), timeout=180)
            assert again.returncode == 0, again.stdout + again.stderr
            facts["run"] = run = first["run_dir"]
            assert [(r["op"], r["event"]) for r in _strokes(run)] == [
                ("s0001", "skipped"), ("s0002", "sent"), ("s0002", "aborted"), ("s0002", "sent"), ("s0002", "done")]
            way = Way(graph, began)
            assert _far(way.xy[_marks(way, over, graph.motion, 0.0)], _lines(program)["s0002"]) < 0.0015


@slow
@pytest.mark.parametrize("answer", ["redraw", "skip"])
def test_7_killed_in_a_stroke_then_resumed(tmp_path, answer, monkeypatch):
    """Job 7. The session dies in the first of two strokes. Started again at once, it stops the arm, which still flies that
    stroke. Told to go on, it lifts the pen out of the line and does not guess how much of that is on the skin: it asks. `redraw` draws it from its start,
    `skip` leaves it, and the second stroke follows. The lamp is told all of it, and no recorder outlives its session."""
    lamp = Lamp()
    monkeypatch.setenv("TATBOT_LIGHT_ADDR", lamp.addr)
    with _world(tmp_path, told_m=TOLD_M) as graph:
        _ready(graph)
        program, proc = _draw_into_a_stroke(graph, "killed", sides=(0.010, 0.010))
        run = max((graph.tmp / "logs/ros-draw").glob("2*"))
        killed = len(_flight(graph))
        if BREAK != "alive":
            graph.session.kill()
            graph.session.wait()
        graph.session = graph.start(graph.session.args, "session-again")
        proc.wait(timeout=60)
        assert [r["event"] for r in _strokes(run)] == ["sent"], "a stroke with nobody to see it end was written as ended"
        assert _until(lambda: graph.client("status", "--json").returncode == 0, 30)
        _ready(graph)
        with _job(graph, f"killed_then_{answer}") as facts:
            facts["run"], began = run, len(_flight(graph))
            alone = _has_drawn(graph, killed, TOLD_M + _ride_m(program, graph.motion))
            assert alone < 0.020, f"the arm drew {alone * 1000:.0f} of the 30 mm left with nobody watching"
            facts["alone"] = f"drew on for {alone * 1000:.0f} mm alone"
            again = graph.client_bg("draw", str(program), "--run-id", run.name, log="again.log")
            try:
                assert graph.wait_for("again.log", " s0001 paused", 60), (graph.tmp / "again.log").read_text()
                assert _stands_still(graph, 1.0) and _decide(graph, "continue")["accepted"] is False
                assert Way(graph, began).height[-1] > 0.010, "a person is asked to look at the skin, and the pen still stands in it"
                assert _decide(graph, answer)["accepted"] is True
                assert again.wait(timeout=120) == 0, (graph.tmp / "again.log").read_text()
            finally:
                graph.end(again)
            rows = [(r["event"], r["op"]) for r in _strokes(run)]
            assert rows == {"redraw": [("sent", "s0001"), ("aborted", "s0001"), ("sent", "s0001"), ("done", "s0001")],
                            "skip": [("sent", "s0001"), ("skipped", "s0001")]}[answer] + [("sent", "s0002"), ("done", "s0002")], rows
            way, lines = Way(graph, began), _lines(program)
            marks = _marks(way, TOLD_M + _ride_m(program, graph.motion), graph.motion, 0.0)
            drawn = [_far(lines[op], way.xy[marks]) < 0.0006 for op in ("s0001", "s0002")]
            assert drawn == [answer == "redraw", True], drawn
            facts["asked"] = f"asked, was told {answer}, then drew {'both' if drawn[0] else 'the second alone'}"
            facts["read"] = _read_back(run, graph.motion)
            assert [(run / bag / "metadata.yaml").exists() for bag in ("bag", "bag-2")] == [True, True], "a recorder still runs"
            assert lamp.showed(goal=True, waiting="uncertain", run_id=run.name, stopped=None, latch_reason=0), lamp.said
            assert _until(lambda: lamp.said[-1] == {**lamp.said[-1], "goal": False, "waiting": None, "run_id": None}, 2), lamp.said
    assert lamp.end()[-1] == "bye", "the lamp was not told that the session is gone"


# Job 8: each refusal names its reason, and the arm does not move -------------------------------------------------------
HOVER = (("0.4000", "0.0233", f"{standin.PAGE_Z_M + 0.083:.3f}"), ("-2.9391", "-0.1671", "-0.8897"))   # xyz, rpy: over the page, reached from rest


@contextlib.contextmanager
def _nothing_moves(graph, facts: dict):
    """Neither the joints nor what the driver was commanded change."""
    time.sleep(0.5)
    began = len(_flight(graph))
    yield
    time.sleep(1.0)
    flight = _flight(graph)[began:]
    moved = {key: float(np.ptp(flight[key].astype(float), axis=0).max()) for key in ("q", "cmd_q")}
    assert moved["cmd_q"] < 1e-6 and moved["q"] < 2e-4, f"the arm moved: {moved} rad"
    facts["still"] = f"the joints stayed within {moved['q']:.0e} rad"


def _refusal(asked, *reason: str) -> str:
    """What the client was told, which must say why: every pattern of `reason`, in one line of it."""
    text = asked.stdout + asked.stderr
    assert asked.returncode == 1, text
    said = [line for line in text.splitlines() if all(re.search(pattern, line) for pattern in reason)]
    assert said and not re.search(r"not built|session cannot .* yet", text), f"no line names {reason}: {text}"
    if asked.stdout.strip().endswith("}"):
        said = [sg.last_json(asked.stdout).get("message") or said[-1]]
    return said[-1].strip()


def _refused_draw(graph, program, facts: dict, *reason: str) -> None:
    asked = graph.client("draw", str(program), timeout=120)
    facts["said"] = f'"{_refusal(asked, *reason)}"'
    run = facts["run"] = sg.last_json(asked.stdout).get("run_dir") if asked.stdout.strip() else None
    assert not run or not _strokes(run), "the ledger says a stroke was sent"


def _view(graph, xyz, rpy) -> str:
    """Calibration's move to a view (MODE_VIEW), which the client has no word for; what came back."""
    turn = [float(v) / 2 for v in rpy]
    (cr, cp, cy), (sr, sp, sy) = np.cos(turn), np.sin(turn)
    x, y, z, w = sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy
    goal = {"mode": 3, "arm": "xarm", "start_pose": {"header": {"frame_id": "xarm/base_link"}, "pose": {
        "position": dict(zip("xyz", map(float, xyz), strict=True)), "orientation": {"x": float(x), "y": float(y), "z": float(z), "w": float(w)}}}}
    asked = graph.run(["ros2", "action", "send_goal", "/tatbot/touch", "tatbot_interfaces/action/Touch", json.dumps(goal)], timeout=90)
    return asked.stdout + asked.stderr


def _keepout(tmp: Path, **obstacle) -> str:
    file = tmp / "keepouts.yaml"
    file.write_text(json.dumps({"schema": "tatbot.sim-scene-obstacles/1", "id": "judge", "frame": "xarm/base_link",
                                "overhead_mount": "listed", "obstacles": [{
                                    "rpy_rad": [0.0, 0.0, 0.0], "uncertainty_m": [0.0, 0.0, 0.0], "safety_margin_m": 0.0, **obstacle}]}))
    return str(file)


def test_8_through_a_keepout(tmp_path):
    """A shelf hangs 60 mm over the page. No way to the drawing is clear, so nothing starts, and the shelf is named; nor does
    a move into it. A room whose list is misspelt is no empty room: the next goal is refused, and a session does not start."""
    z = standin.PAGE_Z_M + (0.46 if BREAK == "no_shelf" else 0.07)
    shelf = _keepout(tmp_path, id="judge_shelf", kind="box", center_m=[0.40, 0.0, z], size_m=[0.16, 0.16, 0.02])
    with _world(tmp_path, change=lambda stack: stack.update(keepouts=shelf)) as graph:
        _ready(graph)
        with _job(graph, "through_a_keepout") as facts, _nothing_moves(graph, facts):
            _refused_draw(graph, sg.square_program(tmp_path, name="under-a-shelf"), facts, "judge_shelf")
            move = graph.client("touch", "--move", "--start", "0.40", "0.0", f"{standin.PAGE_Z_M + 0.06:.2f}", "--rpy", "3.14159", "0", "0", timeout=60)
            facts["move"] = f'then "{_refusal(move, "judge_shelf")}"'
            Path(shelf).write_text(Path(shelf).read_text().replace('"obstacles"', '"obstacle"'))
            facts["misspelt"] = f'then "{_refusal(graph.client("touch", timeout=90), "keepouts.yaml", "no list of obstacles")}"'
            another = graph.run(graph.session.args, timeout=30)
            assert another.returncode != 0 and "no list of obstacles" in another.stdout + another.stderr, another.stdout + another.stderr


def test_8_a_view_only_the_tool_blocks(tmp_path):
    """Calibration's move to a view, with a post that ends 15 mm over where the tip would be: the arm's links and cameras
    clear it, the pen does not. Refused, naming the tool and the post."""
    (x, y, z), rpy = HOVER
    top = float(z) + (-0.030 if BREAK == "short_post" else 0.015)
    post = _keepout(tmp_path, id="judge_post", kind="cylinder", center_m=[float(x), float(y), top - 0.06],
                    radius_m=0.010, height_m=0.12)
    with _world(tmp_path, change=lambda stack: stack.update(keepouts=post)) as graph:
        _ready(graph)
        with _job(graph, "view_only_the_tool_blocks") as facts, _nothing_moves(graph, facts):
            text = _view(graph, (x, y, z), rpy)
            said = re.search(r"brings its tool\S* -?\d+ mm from judge_post[^\n]*", text)
            assert said and "ABORTED" in text and "tripped: false" in text, text
            facts["said"] = f'"{said[0]}"'


@slow
@pytest.mark.parametrize("what", ["joined", "dots", "line"])
def test_8_a_post_between(tmp_path, what):
    """A post stands on the page between where one stroke ends and the next begins, or between two dots, or on the line between its
    two points, and only the tool would hit it. The pen flies off the first stroke and comes up; the next one is refused, naming
    the post, and nothing goes near it. The board the paper lies on is no such thing: the first stroke is drawn over it."""
    post, top = np.array([0.030, 0.0]), 0.020

    def change(stack):
        at = _pose(stack["page"]["fixed"]["xarm"]) @ [*post, top / 2, 1.0]
        if BREAK != "no_post":
            stack["keepouts"] = _keepout(tmp_path, id="judge_post", kind="cylinder", center_m=[float(v) for v in at[:3]],
                                         radius_m=0.003, height_m=top)
            if what == "line":
                file, board = Path(stack["keepouts"]), _pose(stack["page"]["fixed"]["xarm"]) @ [0.0, 0.0, -0.013, 1.0]
                room = json.loads(file.read_text())
                room["obstacles"].append({**room["obstacles"][0], "id": "judge_board", "kind": "box", "size_m": [0.2, 0.2, 0.010],
                                          "center_m": [float(v) for v in board[:3]]})
                file.write_text(json.dumps(room))

    with _world(tmp_path, change=change) as graph:
        _ready(graph)
        with _job(graph, f"post_between_{what}") as facts:
            began = len(_flight(graph))
            program = sg.path_program(tmp_path, name="post", paths=[[[0, 0], [0.020, 0]]] * 3, speed_m_s=0.005)
            asked = json.loads(program.read_text())
            before, after, beside = (o for o in asked["ops"] if o["op"] == "stroke")   # the last one: the arm sets up beside the post
            before["points_m"], after["points_m"] = [[0.030, -0.040], [0.030, -0.020]], [[0.030, 0.036], [0.030, 0.050]]
            beside["points_m"] = [[-0.030, 0.0], [-0.030, 0.010]]
            if what == "line":
                after["points_m"] = [[0.030, -0.030], [0.030, 0.040]]
            if what == "dots":
                for key in ("closed", "continues", "planned_drawing_s", "deposition"):
                    after.pop(key, None)
                after.update(op="stipple", points_m=[[0.030, -0.030], [0.030, 0.040]], dwell_s=0.1, hop_m=0.003)
            program.write_text(json.dumps(asked))
            draw = graph.client("draw", str(program), timeout=180)
            facts["run"] = run = sg.last_json(draw.stdout)["run_dir"]
            way = Way(graph, began)
            low = way.height < top
            near = np.linalg.norm(way.xy[low] - post, axis=1).min()
            facts["way"] = f"the tip kept {near * 1000:.0f} mm off the post's axis under its top"
            facts["said"] = f'"{_refusal(draw, "s0002", "tool", "judge_post")}"'
            assert [r["event"] for r in _strokes(run)] == ["sent", "done"]
            assert near > 0.006, facts["way"]


def test_8_past_the_depth_bound(tmp_path):
    """motion.yaml presses the pen 3 mm into the page and lets no stroke go deeper than 2: refused at planning, with both
    numbers."""
    motion = _fake_motion()
    motion["pen"]["mode"] = "press"
    motion["pen"]["press"]["lift_m"] = -0.003
    motion["safety"]["max_depth_below_surface_m"] = 0.005 if BREAK == "loose_bound" else 0.002
    with _world(tmp_path, motion=motion) as graph:
        _ready(graph)
        with _job(graph, "past_the_depth_bound") as facts, _nothing_moves(graph, facts):
            _refused_draw(graph, sg.square_program(tmp_path, name="deep"), facts, "depth", r"3\.0\d* mm", r"2\.0\d* mm")


def test_8_without_the_depth_key(tmp_path):
    """motion.yaml without safety.max_depth_below_surface_m, or with half a metre there, bounds nothing. A running session that is
    given one refuses the next goals, a session started with one does not start. Both name the key."""
    key = "max_depth_below_surface_m"
    with _world(tmp_path) as graph:
        _ready(graph)
        with _job(graph, "without_the_depth_key") as facts, _nothing_moves(graph, facts):
            program = sg.square_program(tmp_path, name="unbounded")
            if BREAK != "key_kept":
                text = (tmp_path / "motion.yaml").read_text()
                (tmp_path / "motion.yaml").write_text(re.sub(rf"(?m)^( *{key}:).*\n", r"\1 0.5\n", text))
                _refused_draw(graph, program, facts, key)
                (tmp_path / "motion.yaml").write_text(re.sub(rf"(?m)^ *{key}:.*\n", "", text).replace("safety:\n", "safety: {}\n"))
            _refused_draw(graph, program, facts, key)
            _refusal(graph.client("touch", timeout=90), key)
            another = graph.run(graph.session.args, timeout=30)
            assert another.returncode != 0 and key in another.stdout + another.stderr, another.stdout + another.stderr
            facts["start"] = "nor did a session start with it"


def test_8_a_touch_faster_than_its_guard(tmp_path):
    """Interlock. The driver's tip-lag guard feels nothing until 1.8 s after it was armed (stack.yaml safety). A touch at 100 mm/s
    went 40 mm into the paper in that time (2026-12-30): a speed that gets there first is refused."""
    with _world(tmp_path) as graph:
        _ready(graph)
        with _job(graph, "a_touch_faster_than_its_guard") as facts, _nothing_moves(graph, facts):
            over = [f"{v:.4f}" for v in (graph.base_from_paper @ [0.0, 0.0, 0.004, 1.0])[:3]]
            for speed in ("0.1", "0.005"):
                _refusal(graph.client("touch", "--start", *over, "--prior", "0.004", "--speed", "0.0005" if BREAK == "slow" else speed,
                                      timeout=60), "guard feels anything")
            facts["said"] = "refused at 100 and at 5 mm/s"


def test_8_a_tool_in_a_cap_does_not_land(tmp_path):
    """The file a dip leaves says the tool may be in a cap: the driver's landing would sweep it through the cap's wall.
    Refused to a person and to a program, naming the cap."""
    file = tmp_path / "home/.local/state/tatbot/in-cap-xarm.json"
    file.parent.mkdir(parents=True)
    if BREAK != "no_cap":
        file.write_text(json.dumps({"run": "20270101T000000Z-judge-0000", "op": "d0001", "slot": "inkcap_large_2",
                                    "resource": {}, "return_tcp": np.eye(4).tolist()}))
    with _world(tmp_path, home=tmp_path / "home") as graph:
        _ready(graph)
        with _job(graph, "tool_in_a_cap") as facts, _nothing_moves(graph, facts):
            decided = _decide(graph, "land")
            assert decided["accepted"] is False and "inkcap_large_2" in decided["reason"], decided
            facts["said"] = f'"{decided["reason"]}"'
            asked = graph.run(["ros2", "action", "send_goal", "/tatbot/land", "tatbot_interfaces/action/Land", '{arms: [xarm]}'], timeout=60)
            assert re.search(r"landed:\s+- false", asked.stdout) and "inkcap_large_2" in asked.stdout, asked.stdout + asked.stderr
            assert _status(graph)["landed"] is False


def test_8_another_tools_program(tmp_path):
    """A program prepared for a tool that is not in the mount."""
    with _world(tmp_path) as graph:
        _ready(graph)
        with _job(graph, "another_tools_program") as facts, _nothing_moves(graph, facts):
            other = None if BREAK == "same_tool" else "lutin-3rl-bugpin"
            program = sg.path_program(tmp_path, name="other-tool", paths=[[[0, 0], [0.010, 0]]], tool=other)
            _refused_draw(graph, program, facts, "lutin-3rl-bugpin", "fitted")


HOLD_GOALS = """
import os, pathlib, sys, time
import numpy as np
import rclpy
import tatbot_motion
from control_msgs.action import FollowJointTrajectory
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
kind, (held, true, gate, under_m) = FollowJointTrajectory.Impl.SendGoalService, sys.argv[1:]
kin = tatbot_motion.Kinematics.from_repo(arm="xarm")
rclpy.init()
node = rclpy.create_node("held_goals")
group = ReentrantCallbackGroup()
client = node.create_client(kind, true, callback_group=group)
async def pass_on(request, response):
    if min(kin.fk(np.array(p.positions))[2, 3] for p in request.goal.trajectory.points) < float(under_m):
        print("holding a goal", flush=True)
        while not pathlib.Path(gate).exists():
            time.sleep(0.01)
        if os.environ.get("TATBOT_JOB_BREAK") == "dated":   # as if it had been due 2 s ago
            request.goal.trajectory.header.stamp = (node.get_clock().now() - Duration(seconds=2)).to_msg()
    answer = await client.call_async(request)
    print("answered: accepted", answer.accepted, flush=True)
    return answer
node.create_service(kind, held, pass_on, callback_group=group)
print("up", flush=True)
rclpy.spin(node, MultiThreadedExecutor(4))
"""


@contextlib.contextmanager
def _held_answers(tmp: Path, under_m):
    """A world where the controller's answer to a goal that takes the tip under `under_m`(world) waits for a file: the gate."""
    from tatbot_description import names

    send, gate = f"/{names.arm_controller('xarm')}/follow_joint_trajectory/_action/send_goal", tmp / "gate"
    with _world(tmp) as graph:
        graph.session.kill()
        graph.session.wait()
        graph.start([sys.executable, "-c", HOLD_GOALS, "/judge/send_goal", send, str(gate), str(under_m(graph))], "relay")
        assert graph.wait_for("relay.log", "up", 20), (tmp / "relay.log").read_text()
        graph.session = graph.start([*graph.session.args, "-r", f"{send}:=/judge/send_goal"], "session-relayed")
        assert _until(lambda: graph.client("status", "--json").returncode == 0, 30)
        _ready(graph)
        yield graph, gate


LATE_S = 3.0   # longer than any goal is dated ahead: a yes this late begins in the middle of the motion


@pytest.mark.parametrize("goal", ["move", "stroke"])
def test_8_a_goal_accepted_after_a_stop(tmp_path, goal):
    """The controller's answer to the session's goal, a move's or the one that takes the pen down, is held back; the client is
    stopped; then the controller accepts. The session must not let that motion run. A move goes through afterwards."""
    move = ("touch", "--move", "--start", *HOVER[0], "--rpy", *HOVER[1])
    asked = move if goal == "move" else ("draw", str(sg.square_program(tmp_path, name="late")))
    with _held_answers(tmp_path, lambda graph: 9.0 if goal == "move" else graph.page_z + 0.010) as (graph, gate), \
            _job(graph, f"{goal}_accepted_after_a_stop") as facts:
        proc = graph.client_bg(*asked, log="stopped.log")
        try:
            assert graph.wait_for("relay.log", "holding", 60), (tmp_path / "stopped.log").read_text()
            at = _flight(graph)["q"][-1].astype(float)
            if BREAK != "no_stop":
                proc.send_signal(signal.SIGTERM)
                assert graph.wait_for("stopped.log", "cancelling", 5)
            time.sleep(LATE_S)
            gate.touch()
            assert graph.wait_for("relay.log", "accepted True", 5), (tmp_path / "relay.log").read_text()
            assert proc.wait(timeout=60) == 1, (tmp_path / "stopped.log").read_text()
        finally:
            gate.touch()
            graph.end(proc)
        facts["run"] = sg.last_json((tmp_path / "stopped.log").read_text())["run_dir"]
        time.sleep(2.0)
        moved = np.abs(_flight(graph)["q"].astype(float)[-400:] - at).max()
        assert moved < 0.003 and _stands_still(graph), f"the late goal moved the arm {moved:.3f} rad"
        facts["still"] = f"accepted after the stop, it moved the arm {moved:.1e} rad"
        again = graph.client(*move, timeout=60)
        assert again.returncode == 0, again.stdout + again.stderr
        assert np.abs(_flight(graph)["q"][-1] - at).max() > 0.1, "the same move did nothing afterwards"


def test_8_a_goal_accepted_as_the_session_ends(tmp_path):
    """Interlock. The session is told to end while the controller's yes to a move is on its way. It waits for the answer and cancels
    the goal: once it is gone, nobody could stop the arm."""
    move = ("touch", "--move", "--start", *HOVER[0], "--rpy", *HOVER[1])
    with _held_answers(tmp_path, lambda graph: 9.0) as (graph, gate):
        proc = graph.client_bg(*move, log="ended.log")
        try:
            assert graph.wait_for("relay.log", "holding", 60), (tmp_path / "ended.log").read_text()
            at = _flight(graph)["q"][-1].astype(float)
            if BREAK != "no_stop":
                graph.session.send_signal(signal.SIGTERM)
            time.sleep(1.0)
            gate.touch()
            assert graph.wait_for("relay.log", "accepted True", 5), (tmp_path / "relay.log").read_text()
            assert BREAK == "no_stop" or graph.session.wait(timeout=20) is not None
        finally:
            gate.touch()
            graph.end(proc)
        time.sleep(3.0)
        moved = np.abs(_flight(graph)["q"].astype(float)[-400:] - at).max()
        _again(graph)
        with _job(graph, "accepted_as_the_session_ends") as facts:
            facts["run"] = max((tmp_path / "logs/ros-touch").glob("2*"))
            assert moved < 0.003, f"the arm moved {moved:.3f} rad with nobody left to stop it"
            facts["still"] = f"accepted a second after the signal, it moved the arm {moved:.1e} rad"


def test_8_a_stroke_accepted_late(tmp_path):
    """Nobody stops, the controller's yes to the stroke only comes LATE_S late. Drawn or refused, the arm never jumps into the
    middle of the motion: a step, and the driver's own over-velocity stop, on the fake arm (2026-12-30)."""
    with _held_answers(tmp_path, lambda graph: graph.page_z + 0.010) as (graph, gate), _job(graph, "accepted_late") as facts:
        began = len(_flight(graph))
        proc = graph.client_bg("draw", str(sg.square_program(tmp_path, name="late")), log="late.log")
        try:
            assert graph.wait_for("relay.log", "holding", 60), (tmp_path / "late.log").read_text()
            time.sleep(LATE_S)
            gate.touch()
            assert _until(lambda: proc.poll() is not None or _status(graph)["latched"], 120)
        finally:
            gate.touch()
            graph.end(proc)
        facts["run"] = max((tmp_path / "logs/ros-draw").glob("2*"))
        _no_step(graph, began)
        assert Way(graph, began).latched == []
        facts["then"] = f"{'drew it' if proc.returncode == 0 else 'did not draw it'}, no step"


# Job 9 ----------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _station(tmp: Path, ball: str = "ok"):
    """A world with the palette and its touch probe beside the page, seen where the overhead camera puts it."""
    import tool_spec

    port = sg.free_port(socket.SOCK_DGRAM)

    def probe(stack):
        stack["probe"].update(enabled=True, udp_port=port, relay_addr="127.0.0.1")

    home, place = tmp / "home", (0.350, 0.184, -0.167, -3.1, -3.3, 0)   # as the rig's on 2026-12-31
    _last_seen(home, (*np.add(place[:3], standin_palette.OFF), *place[3:]))
    with _world(tmp, motion=sg.fast_motion(), change=probe, home=home) as graph, standin_palette.running(
            graph.env, tmp, place=place, probe_port=port, tool=tool_spec.active_tool_id(sg.repo(), "xarm"), ball=ball) as palette:
        graph.palette = palette
        _ready(graph)
        yield graph


WHO_MOVES = """
import json, sys, time
import rclpy
rclpy.init()
node = rclpy.create_node("who_moves_the_arm")
time.sleep(3.0)
who = []
for name, space in node.get_node_names_and_namespaces():
    asks = node.get_client_names_and_types_by_node(name, space) + node.get_publisher_names_and_types_by_node(name, space)
    if {topic for topic, _ in asks} & set(sys.argv[1:]):
        who.append(name)
print(json.dumps({"who": who}))
"""


def _who_moves_the_arm(graph) -> list[str]:
    """The nodes that can send the arm a trajectory, or write to the driver's safety commands."""
    from tatbot_description import names

    arm = f"/{names.arm_controller('xarm')}"
    doors = [f"{arm}/follow_joint_trajectory/_action/send_goal", f"{arm}/joint_trajectory", names.safety_commands_topic("xarm")]
    return sg.last_json(graph.run([sys.executable, "-c", WHO_MOVES, *doors], timeout=60).stdout)["who"]


@slow
def test_9_calibrations_own_touches_and_moves(tmp_path, monkeypatch):
    """Job 9. Calibration's own code fixes the station by touching the probe's ball and holds a wrist camera's views; the
    session answers each goal and is the only one that moves the arm. The fix is the ball's true place, across the tool. With
    the rig's marker and its measured palette, which the overhead camera puts 4 mm too high: the session refused the first touch
    on the ball's side there (2026-12-31). The tool stays off the probe's collar and body, by where they truly stand."""
    from tatbot_description import names

    repo = standin.fitted(tmp_path, "kasimir-felt-marker")
    standin_palette.measured(repo)
    monkeypatch.setenv("TATBOT_REPO", str(repo))
    with _station(tmp_path, ball="silent" if BREAK == "silent_ball" else "ok") as graph, _job(graph, "calibration") as facts:
        began = len(_flight(graph))
        if BREAK == "another_client":
            graph.start([sys.executable, "-c", OTHER_CLIENT, f"/{names.arm_controller('xarm')}/follow_joint_trajectory"], "other")
        moves = graph.start([sys.executable, str(Path(__file__).with_name("calibration_moves.py")), str(tmp_path), "6"], "calibration")
        said = tmp_path / "calibration.log"
        assert _until(lambda: moves.poll() is not None or "tripped" in _touches(tmp_path), 200), said.read_text()
        movers = _who_moves_the_arm(graph)
        assert movers == ["tatbot_session"], f"these can move the arm: {movers}"
        assert moves.wait(timeout=900) == 0, said.read_text()[-3000:]
        held = sg.last_json(said.read_text())["held"]
        touches = [json.loads(line) for line in _touches(tmp_path).splitlines()]
        tripped = sum(t["tripped"] for t in touches)
        way = Way(graph, began)
        stops = [reason for _, reason in way.latched]
        assert set(stops) == {names.LATCH_GUARD_PROBE} and len(stops) == tripped >= 6, (stops, tripped)
        assert len(held) == 6 and way.phase[-1] == LANDED
        fix, = (tmp_path / "home").rglob("station-touch-xarm.json")
        kept, = (tmp_path / "home").rglob("station-guard-xarm.json")
        palette = graph.palette()
        off, kept_off = (np.array(json.loads(file.read_text())["ball"]) - palette["ball_m"] for file in (fix, kept))
        assert np.linalg.norm(off[:2]) < 0.0005, f"the ball is {np.round(off * 1000, 2)} mm off"
        assert np.linalg.norm(kept_off) < 0.001, f"the arm is kept off a palette {np.round(kept_off * 1000, 2)} mm from the real one"
        near = min(palette["beside_m"].values())
        assert near > 0.010, f"the tool came within {near * 1000:.1f} mm of the probe: {palette['beside_m']}"
        facts["did"] = (f"{len(touches)} touches, {tripped} met the ball, found {np.linalg.norm(off[:2]) * 1000:.2f} mm from where it "
                        f"stands, {len(held)} views held, {near * 1000:.1f} mm off the probe's collar and body, only {', '.join(movers)} moves the arm")
        facts["run"] = max((graph.tmp / "logs/ros-touch").glob("2*"))


def _touches(tmp: Path) -> str:
    found = list((tmp / "logs/ros-calib").glob("2*/touches.jsonl"))
    return found[0].read_text() if found else ""


OTHER_CLIENT = """
import sys
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
rclpy.init()
node = rclpy.create_node("somebody_else")
client = ActionClient(node, FollowJointTrajectory, sys.argv[1])
rclpy.spin(node)
"""


@pytest.mark.parametrize(("ball", "why"), [("silent", "no fresh probe frame"), ("pressed", "triggered when armed")])
def test_9_a_dead_probe_is_not_touched_with(tmp_path, ball, why):
    """A probe that says nothing, or that reads touched before anything is, cannot stop a touch: refused, saying which, and
    the arm stays free for the next goal."""
    with _station(tmp_path, ball="ok" if BREAK == "well" else ball) as graph:
        with _job(graph, f"{ball}_probe") as facts, _nothing_moves(graph, facts):
            asked = graph.client("touch", "--probe", "--start", *HOVER[0], "--rpy", *HOVER[1], "--prior", "0.005", timeout=60)
            facts["said"] = f'"{_refusal(asked, why)}"'
            facts["run"] = sg.last_json(asked.stdout)["run_dir"]
        assert _status(graph)["latched"] is False


def test_9_a_touch_that_meets_nothing_backs_out(tmp_path):
    """No ball where one was expected: the touch ends at its cap, says it met nothing, and stands back 3 mm (motion.yaml
    probe.back_off_m) with the guard off."""
    from tatbot_description import names

    with _station(tmp_path) as graph, _job(graph, "touch_met_nothing") as facts:
        began = len(_flight(graph))
        asked = graph.client("touch", "--probe", "--start", *HOVER[0], "--rpy", *HOVER[1], "--prior", "0.005", timeout=60)
        result = sg.last_json(asked.stdout)
        facts["run"] = result["run_dir"]
        assert asked.returncode == 0 and result["tripped"] is False, result
        way, start = Way(graph, began), float(HOVER[0][2]) - graph.page_z
        leg = way.height[np.flatnonzero(way.height > start - 0.0005)[-1]:]     # from its start on, not from where it rested
        back = leg[-1] - leg.min()
        assert way.latched == [] and 0.0025 < back < 0.0040, f"{back * 1000:.1f} mm back"
        assert _status(graph)["guard_mode"] == names.GUARD_NONE
        facts["back"] = f"went down {(start - leg.min()) * 1000:.1f} mm, came back {back * 1000:.1f}"


# Job 16 ---------------------------------------------------------------------------------------------------------------
# A palette between where the arm rests and the page: the straight way over it is blocked to every heading, and each of them
# is clear over the page itself. And one that stands on the drawing. IN_ITS_SWING: the driver's own landing hits it, too.
IN_THE_WAY, ON_THE_DRAWING, AWAY = ((*xy, standin.PAGE_Z_M, 0, 0, 0) for xy in ((0.28, -0.08), (0.39, 0.0), (0.36, 0.32)))
IN_ITS_SWING = (0.32, -0.20, standin.PAGE_Z_M + 0.080, 0, 0, 0)


def _palette_at(place):
    """The palette's record, as the overhead camera's node writes it, for one standing there."""
    from tatbot_motion import station

    root = standin.pose(place[:3], np.radians(place[3:]))
    ball = (root @ np.append(station.ball_in_palette(station.fitted_palette_urdf(sg.repo())), 1.0))[:3]
    return station.StationFix("xarm", root, ball, "2026-12-30T12:00:00.000Z", "overhead_tag", {})


def _last_seen(home: Path, place) -> None:
    """The file that keeps where the palette was last seen, as the arm node has it."""
    file = home / "tatbot-ros/calib/station-guard-xarm.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(_palette_at(place).as_dict()))


def _kept_off(graph, way: Way, place, truth: Path) -> str:
    """The arm and its tool went round the palette that stands at `place`, and straight over to the page they would have hit
    it: both by calibration's own check, which reads the palette's place from its file (in `truth`)."""
    from tatbot_motion.collision import Guard

    guard = Guard.from_registrations(sg.repo(), {"xarm": np.eye(4)}, graph.motion)
    _last_seen(truth, place)
    with mock.patch.dict(os.environ, HOME=str(truth)):
        guard.restore_station(sg.repo(), "xarm")
    there = int(np.argmax(way.height < graph.motion["approach"]["standoff_m"] + 0.001))
    straight = guard.refusal("xarm", np.linspace(way.q[0], way.q[there], 200), check_tool=True)
    assert straight, "nothing was in the way: this world proves nothing"
    room = min(guard.pose_clearance_m("xarm", q, check_tool=True) for q in way.q[::5]) + guard.obstacle_margin_m
    assert room > 0.008, f"the arm came within {room * 1000:.0f} mm of the palette; straight over it: {straight}"
    return f"there and back {room * 1000:.0f} mm off the palette or more (straight over: {straight})"


@pytest.mark.parametrize("known", ["seen", "remembered", "measured_since", "torn"])
def test_16_a_palette_in_the_way(tmp_path, known):
    """A drawing beside a palette that blocks the straight way: the arm goes round it, draws the line and goes round it home.
    It is `seen` by the overhead camera as the goal starts, and stands elsewhere than the file of its last place says; or its
    tag is covered, and it stands where the file says (`remembered`), also when that was written after the session had started
    (`measured_since`): the landing, which is no part of the drawing's goal, went by what the session had read at its start.
    `torn`: the file is there and breaks off in the middle. Nothing moves and nothing lands, until a drawing sees the tag."""
    place = IN_ITS_SWING if known == "measured_since" else IN_THE_WAY
    if BREAK != "untold" and known != "measured_since":
        _last_seen(tmp_path / "home", IN_THE_WAY if known == "remembered" else AWAY)
        if known == "torn":
            os.truncate(tmp_path / "home/tatbot-ros/calib/station-guard-xarm.json", 200)
    covered = "none" if known == "seen" and BREAK != "untold" else "unseen"
    with _world(tmp_path, home=tmp_path / "home") as graph, standin_palette.running(
            graph.env, tmp_path, place=place, fault=covered) as palette:
        _ready(graph)
        if BREAK != "untold" and known == "measured_since":
            _last_seen(tmp_path / "home", place)
        program = sg.path_program(tmp_path, name="beside-the-palette", paths=[[[0, 0], [0.020, 0.008]]], speed_m_s=0.010)
        with _job(graph, f"palette_in_the_way_{known}") as facts:
            if known == "torn":
                said = ("station-guard-xarm.json", "tatbot ros station")
                with _nothing_moves(graph, facts):
                    _refused_draw(graph, program, facts, *said)
                    _refusal(graph.client("touch", timeout=60), *said)
                    asked = _decide(graph, "land")
                    assert asked["accepted"] is False and all(word in asked["reason"] for word in said), asked
                palette("fault none")
            began = len(_flight(graph))
            draw = graph.client("draw", str(program), timeout=300)
            facts["run"] = run = sg.last_json(draw.stdout).get("run_dir")
            assert draw.returncode == 0, draw.stdout + draw.stderr
            if known == "torn":
                _last_seen(tmp_path / "home", place)      # as the camera's own node does with each answer
            landed = graph.client("decide", "land", timeout=90)
            assert landed.returncode == 0 and _until(lambda: _status(graph)["landed"], 30), landed.stdout + landed.stderr
            way = Way(graph, began)
            facts["way"] = _kept_off(graph, way, place, tmp_path / "truth")
            sent = next(r["t"] for r in sg.ledger(run) if r.get("op") == "s0001")
            facts["line"] = _drawn(way, _lines(program)["s0001"], _ride_m(program, graph.motion), graph.motion, since=sent)


def test_16_a_palette_on_the_drawing(tmp_path):
    """The palette stands on the drawing. No way there is free: refused by name, before anything moves. Then somebody takes it away
    and its tag is covered: it counts where it stood, and the refusal says when that was and what helps. That does help: with the
    tag open to the camera, wherever the palette stands now, the drawing is drawn."""
    with _world(tmp_path, home=tmp_path) as graph, standin_palette.running(
            graph.env, tmp_path, place=IN_THE_WAY if BREAK == "beside" else ON_THE_DRAWING) as palette:
        _ready(graph)
        program = sg.square_program(tmp_path, name="under-the-palette")
        with _job(graph, "palette_on_the_drawing") as facts:
            with _nothing_moves(graph, facts):
                _refused_draw(graph, program, facts, "palette_|probe_|inkcap_")
                assert "Lay its sticker" not in facts["said"], facts["said"]
                palette("place " + " ".join(map(str, AWAY)))
                palette("fault unseen")
                _refused_draw(graph, program, facts, "palette_|probe_|inkcap_", r"not seen the palette since 20\d\d-", "Lay its sticker open to the camera")
            palette("fault none")
            draw = graph.client("draw", str(program), timeout=300)
            facts["run"] = sg.last_json(draw.stdout).get("run_dir")
            assert draw.returncode == 0, draw.stdout + draw.stderr


# Job 17 ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("page", ["flat", "leaning"])
def test_17_its_own_heading(tmp_path, page):
    """A program that says how the tool has to be turned is drawn with the tool turned so. On a page that leans until the wrist
    stands almost straight over it, the arm cannot follow the way over the paper from the first line to the second (that ended
    a scalp drawing at line 174 of 319, 2026-12-31): it goes up, by the posture it was set up in, and down to the line."""
    import tatbot_motion

    leans = page == "leaning"
    first, second = [[-0.030, -0.018], [-0.019, 0.001]], [[0.044, 0.036], [0.043, 0.044]]
    if BREAK == "beside":
        second = [[-0.017, 0.004], [-0.013, 0.011]]

    def change(stack):
        if leans:
            stack["page"]["fixed"]["xarm"].update(xyz=[0.490, 0.0, 0.125], rpy=[0.052, -0.663, 0.0])

    with _world(tmp_path, change=change) as graph:
        _ready(graph)
        program = sg.path_program(tmp_path, name="turned", paths=[[[0, 0], [0.020, 0.008]]] * (1 + leans), speed_m_s=0.010)
        asked = json.loads(program.read_text())
        if leans:
            for op, points in zip((o for o in asked["ops"] if o["op"] == "stroke"), (first, second), strict=True):
                op["points_m"] = points
        if BREAK != "unsaid":
            asked["page"] = asked.get("page", {}) | {"heading_deg": 60.0}
        program.write_text(json.dumps(asked))
        with _job(graph, f"its_own_heading_{page}") as facts:
            began = len(_flight(graph))
            draw = graph.client("draw", str(program), timeout=300)
            facts["run"] = run = sg.last_json(draw.stdout).get("run_dir")
            assert draw.returncode == 0, draw.stdout + draw.stderr
            way, kin = Way(graph, began), tatbot_motion.Kinematics.from_repo(arm="xarm")
            marks = _marks(way, _ride_m(program, graph.motion), graph.motion, 0.0)
            along = np.array([(np.linalg.inv(graph.base_from_paper) @ kin.fk(q))[:2, 0] for q in way.q[marks]])
            turned = np.degrees(np.arctan2(along[:, 1], along[:, 0]))
            off = np.abs((turned - 60.0 + 90.0) % 180.0 - 90.0).max()   # either way along it
            facts["heading"] = f"drew at {np.median(turned):.1f} deg (asked 60)"
            assert off < 1.0, f"the tool was turned {off:.0f} degrees off"
            if leans:
                missed = _far(np.concatenate(list(_lines(program).values())), way.xy[marks])
                on = np.flatnonzero(marks)
                gap = int(np.argmax(np.diff(on)))     # the longest time off the paper: between the two lines
                there = slice(on[gap], on[gap + 1])
                ready = json.loads((Path(run) / "page.json").read_text())["ready"]["q"]
                near = float(np.abs(way.q[there] - ready).max(axis=1).min())
                ends = np.minimum(*(np.linalg.norm(way.xy[there] - end, axis=1) for end in (first[1], second[0])))
                low = float(way.height[there][ends > 0.008].min(initial=1.0))   # past the lines' own flying ends, 6.5 mm long here
                facts["way"] = (f"joint 6 at {way.q[there][0][5]:.2f} rad after the first line; to the second one within {near:.3f} rad of the "
                                f"set-up's posture, {low * 1000:.1f} mm over the paper or more; {missed * 1000:.2f} mm off the design")
                assert missed < graph.motion["clik"]["max_model_error_m"], facts["way"]
                assert near < 0.01 and low > 0.8 * graph.motion["approach"]["standoff_m"], facts["way"]


# Job 10 ---------------------------------------------------------------------------------------------------------------
@slow
def test_10_a_real_drawing(tmp_path, monkeypatch):
    """Job 10. A drawing the rig made, whole, on a flat page: every operation ends, and every stroke lies where the program
    has it, at its own height."""
    recording = Path(os.environ.get("TATBOT_JOB_RECORDING") or "/no recording")
    if not (recording / "program.json").exists():
        pytest.skip("TATBOT_JOB_RECORDING names no run folder with a program.json")
    program = recording / "program.json"
    asked = json.loads(program.read_text())
    pen, = asked["resources"]
    monkeypatch.setenv("TATBOT_REPO", str(standin.fitted(tmp_path, pen["tool"]["id"])))
    with _world(tmp_path) as graph:
        _ready(graph)
        with _job(graph, "real_drawing") as facts:
            began = len(_flight(graph))
            first = ["--from-op", "s0004"] if BREAK == "from_the_fourth" else []
            # It waits at a depth hold for the person who had the keypad: they take the depth they took on the day.
            taken = next((r["trim_m"] for r in map(json.loads, (recording / "ledger.jsonl").read_text().splitlines())
                          if r["event"] == "depth_hold" and r["state"] == "taken"), 0.0) if asked.get("depth_hold") else 0.0
            trim = graph.motion["pen"]["trim"]
            proc = graph.client_bg("draw", str(program), *first, log="real.log")
            try:
                if asked.get("depth_hold"):
                    _hold(graph, "real.log", lambda: _keys(graph, "down", round((trim["hold"]["start_m"] - taken) / trim["step_m"])))
                assert proc.wait(timeout=20 * asked["stats"]["est_s"]) == 0, (graph.tmp / "real.log").read_text()
            finally:
                graph.end(proc)
            facts["run"] = run = sg.last_json((graph.tmp / "real.log").read_text())["run_dir"]
            ends = {r["op"]: r["event"] for r in _rows(run) if r.get("op") and r["event"] in ("sent", "aborted", "done", "skipped")}
            assert ends == {op["id"]: "done" for op in asked["ops"]}, ends
            pen_mode, motion, lines = pen["pen_mode"], graph.motion, _lines(program)
            over = {"hover": lambda: motion["pen"]["hover"]["height_m"], "press": lambda: motion["pen"]["press"]["lift_m"],
                    "ride": lambda: _ride_m(program, motion)}[pen_mode]() + taken
            way = Way(graph, began)
            began_drawing = next(r["t"] for r in _strokes(run))
            marks = way.xy[_marks(way, over, motion, began_drawing)]
            missed = max(_far(line, marks) for line in lines.values())
            strayed = _far(marks, np.concatenate(list(lines.values())))
            facts["lines"] = f"{len(lines)} strokes, {missed * 1000:.2f} mm off the design at most"
            assert missed < 0.0006 and strayed < 0.0015, f"missed {missed * 1000:.2f} mm, strayed {strayed * 1000:.2f} mm"
