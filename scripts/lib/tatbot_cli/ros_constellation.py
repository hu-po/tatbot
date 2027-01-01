"""`tatbot ros constellation enroll|measure|forget|status` on the ROS owner: a limb's fiducial constellation, per site,
from the overhead's sticker readings (`/tatbot/constellation_overhead`). Moves nothing.

    enroll --site forearm:left --seconds 20     the stickers the overhead reads (moving the limb helps)
    measure --site forearm:left --seconds 5     the person holds it still, the arm at rest out of the overhead's view
    patch --site scalp --width-mm 18 --height-mm 18   where a design that size goes on a head (head_patch): bare skin
                                                clear of the stickers, and the page a program places there
    forget --site forearm:left
    status [--site forearm:left]                what is kept, which stickers the overhead sees, the watch's state
    watch --site forearm:left [--fresh]         learn the limb by itself from now on (LimbWatch), detached;
                                                --fresh forgets every limb kept first, a new visitor's
    unwatch

The record (tatbot_cli.limb_constellation) lives in ~/tatbot-ros/calib/constellations/, which deploy never
touches; a draw on that site sets its page up from it. Prints one JSON line, `ok` false with the exit code and why
when it refuses.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TOPIC = "/tatbot/constellation_overhead"
EXIT_USAGE, EXIT_GATE = 2, 3
LIMB_TOPIC, LIMB_SCHEMA = "tatbot/tracking/limb/status", "tatbot.limb-watch/1"   # the watch's status on the bus
RUN = Path("~/tatbot-ros/run")              # the watch's pid and its newest status
WATCH_PID, WATCH_STATUS = RUN / "limb-watch.pid", RUN / "limb-watch.json"
WATCH_LOGS = Path("~/tatbot-logs/limb-watch")
WATCH_EVERY_S = 1.0                         # the watch looks again this often


def fiducial_config(repo: Path, *, limb: bool = False) -> tuple[set[int], list[float]]:
    """The constellation sticker ids and edge sizes (config/fiducials.json), as the session reads them. A `limb` (an arm
    or a leg) carries none of a fixture's own: the practice block beside the silicone arm, both still, lent it two of
    its stickers, and the middle of the arm was 24 mm to the side at that end (2026-12-31)."""
    data = json.loads((repo / "config" / "fiducials.json").read_text())
    cfg = data.get("constellation") or {}
    allowed: set[int] = set()
    for lo, hi in cfg.get("id_ranges") or [[100, 586]]:
        allowed.update(range(max(0, int(lo)), int(hi) + 1))
    excluded = {int(i) for i in cfg.get("excluded_ids") or (0, 1, 4, 5, 30)}
    for target in (data.get("targets") or {}).values():
        excluded.update(int(i) for i in target.get("ids") or ())
    if limb:
        excluded.update(int(i) for ids in (cfg.get("fixture_ids") or {}).values() for i in ids)
    return allowed - excluded, [float(v) for v in (cfg.get("edge_sizes_m") or [0.012, 0.020])]


def body_turns(reading: str) -> dict[int, dict]:
    """The body observer's turns that came with an overhead reading: stamp -> bone -> (its place in the world, m, and
    whether it was seen or guessed)."""
    turns = {}
    for turn in (json.loads(reading).get("body") or {}).get("turns") or ():
        bones = {name: (np.asarray(v[:3], float) / 1000.0, bool(v[3])) for name, v in (turn.get("bones") or {}).items()}
        if bones:
            turns[int(turn["stamp_ns"])] = bones
    return turns


def collect(seconds: float, allowed: set[int], bodies: dict[int, dict] | None = None) -> list[dict[int, list]]:
    """The overhead's constellation readings for `seconds`: sticker id -> four corners in the arm base, a frame each.
    `bodies` takes the body observer's turns that came with them: stamp -> bone -> (its place in the world, seen)."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String

    frames: list[dict[int, list]] = []

    def on_reading(msg) -> None:
        try:
            corners = json.loads(msg.data).get("corners") or {}
        except (ValueError, AttributeError):
            return
        frames.append({int(m): c for m, c in corners.items() if int(m) in allowed})
        if bodies is not None:
            bodies.update(body_turns(msg.data))

    rclpy.init()
    node = Node("tatbot_constellation_cli")
    try:
        node.create_subscription(String, TOPIC, on_reading, qos_profile_sensor_data)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return frames


def is_limb(site: str, repo: Path) -> bool:
    """Whether the site is on an arm or a leg (tatbot_contracts.body_sites), whose stickers sit in a patch at each end
    of the drawing."""
    from tatbot_contracts import body_sites

    try:
        return body_sites.is_limb(site, repo)
    except (OSError, ValueError):
        return False


SHOT_EVERY_S = 0.5    # measure: an overhead RGB-D shot this often while the limb is still


def collect_still(seconds: float, allowed: set[int], repo: Path, arm: str = "xarm"):
    """A still limb for `seconds`: the overhead's sticker readings (as `collect`) and its skin points in the arm base
    (`overhead_points` of an RGB-D shot every SHOT_EVERY_S), refused unless the arm stayed at rest the whole time,
    the pose its model chooses to clear the overhead's view, and the shots are in the camera bundle the arm is
    registered in."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from tatbot_bridge import arm_state, capture
    from tatbot_description import names, rest_positions

    registration = _registration(arm)
    base_from_world = np.linalg.inv(np.asarray(registration["world_from_arm_base"], float))
    wanted, rest = names.joint_names(arm), rest_positions(None, arm)
    frames: list[dict[int, list]] = []
    away: list[str] = []
    joints_read = [0]

    def on_reading(msg) -> None:
        try:
            corners = json.loads(msg.data).get("corners") or {}
        except (ValueError, AttributeError):
            return
        frames.append({int(m): c for m, c in corners.items() if int(m) in allowed})

    def on_joints(msg) -> None:
        joints = arm_state.arm_joints(msg.name, msg.position, msg.velocity, wanted, rest)
        if joints is not None:
            joints_read[0] += 1
            if not joints.get("at_rest"):
                away.append("moving" if joints["moving"] else "away from rest")

    cam = capture.Camera(repo)
    shots: list[dict] = []
    rclpy.init()
    node = Node("tatbot_constellation_measure")
    try:
        node.create_subscription(String, TOPIC, on_reading, qos_profile_sensor_data)
        node.create_subscription(JointState, names.JOINT_STATES_TOPIC, on_joints, qos_profile_sensor_data)
        start = time.monotonic()
        after_ns, next_shot = time.time_ns(), start
        while time.monotonic() < start + seconds:
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() >= next_shot:
                shot = cam.capture(after_ns)
                after_ns, next_shot = int(shot["stamp_ns"]) + 1, time.monotonic() + SHOT_EVERY_S
                shots.append(shot)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        cam.close()
    _check_still(arm, joints_read[0], away)
    _check_bundle(arm, shots, registration)
    k, dist = capture.k_dist(capture.intrinsics_of(shots[0]["metadata"]))
    return frames, overhead_points([shot["depth_m"] for shot in shots], k, dist, base_from_world)


def patch(ns, repo: Path, arm: str = "xarm") -> dict:
    """Where a design --width-mm by --height-mm goes on the head under the overhead camera (tatbot_cli.head_patch),
    from its depth, its picture and its sticker readings of the next second."""
    import cv2
    from tatbot_bridge import capture

    from tatbot_cli import head_patch
    from tatbot_cli.limb_constellation import RefusedError

    if not (ns.width_mm > 0 and ns.height_mm > 0):
        return {"ok": False, "code": EXIT_USAGE, "message": "patch needs --width-mm and --height-mm, both over 0"}
    allowed, _sizes = fiducial_config(repo)
    frames = collect(watch_seconds(ns.seconds, 1.0), allowed)
    seen: dict[int, list] = {}
    for frame in frames:
        for m, corners in frame.items():
            seen.setdefault(m, []).append(corners)
    registration = _registration(arm)
    cam = capture.Camera(repo)
    try:
        shots, after = [], time.time_ns() - 400_000_000
        for _ in range(3):
            shots.append(cam.capture(after))
            after = int(shots[-1]["stamp_ns"]) + 1
    finally:
        cam.close()
    try:
        _check_bundle(arm, shots, registration)
        k, dist = capture.k_dist(capture.intrinsics_of(shots[0]["metadata"]))
        points, pixels = lifted_pixels([shot["depth_m"] for shot in shots], k, dist,
                                       np.linalg.inv(np.asarray(registration["world_from_arm_base"], float)))
        lab = cv2.cvtColor(shots[-1]["image"], cv2.COLOR_BGR2LAB)[pixels[:, 1], pixels[:, 0]].astype(float)
        stickers = {m: np.median(np.asarray(c, float), axis=0) for m, c in seen.items()}
        found = head_patch.place(points, lab, stickers, (ns.width_mm / 1e3, ns.height_mm / 1e3))
    except (RefusedError, head_patch.NoPlaceError) as refused:
        return {"ok": False, "code": EXIT_GATE, "message": str(refused)}
    return {"ok": True, "action": "patch", "site": ns.site, **found}


def _registration(arm: str) -> dict:
    """The arm's adopted registration (its world_from_arm_base and the camera bundle it was made in)."""
    from tatbot_bridge import stack

    from tatbot_cli.limb_constellation import RefusedError

    path = stack.registration_path(stack.load(), arm)
    if path is None or not path.is_file():
        raise RefusedError(f"no adopted registration for the {arm} arm: tatbot ros register")
    return json.loads(path.read_text())


def _check_still(arm: str, joints_read: int, away: list[str]) -> None:
    """Refuse a measure whose arm left rest, or never reported."""
    from tatbot_cli.limb_constellation import RefusedError

    if not joints_read or away:
        raise RefusedError(f"the {arm} arm was {away[0] if away else 'not reported'} while measuring, and away from "
                           "rest it can block the overhead's view of the limb: land it, then measure again")


def _check_bundle(arm: str, shots: list[dict], registration: dict) -> None:
    """Refuse shots that are not in the camera bundle the arm is registered in."""
    from tatbot_cli.limb_constellation import RefusedError

    bundles = {shot["metadata"].get("calibration_id") for shot in shots}
    if bundles != {registration.get("calibration_id")}:
        raise RefusedError(f"the overhead's shots are in camera bundle {sorted(map(str, bundles))} but the {arm} arm "
                           f"is registered in {registration.get('calibration_id')!r}: tatbot ros register")


def overhead_points(depths, k, dist, base_from_world, stride: int = 1) -> np.ndarray:
    """`lifted_pixels`' points alone."""
    return lifted_pixels(depths, k, dist, base_from_world, stride)[0]


def lifted_pixels(depths, k, dist, base_from_world, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """The overhead's points in the arm base from still shots' aligned depth: every `stride`th pixel's median depth
    over them, lifted along its undistorted ray as the drawing's set-up
    does. Every pixel: at 0.76 m a pixel spans about 0.8 mm of skin, and every
    second one left about one point in each of the prior's 2 mm cells, which want three. With each point's (u, v)."""
    import warnings

    import cv2

    stacked = np.stack([np.where(d[::stride, ::stride] > 0.2, d[::stride, ::stride], np.nan) for d in depths])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # a pixel no shot read
        depth = np.nanmedian(stacked, axis=0)
    rows, cols = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    z = depth.ravel()
    ok = np.isfinite(z) & (z < 2.0)
    px = np.c_[cols.ravel()[ok], rows.ravel()[ok]].astype(np.float64) * stride
    rays = cv2.undistortPoints(px.reshape(-1, 1, 2), np.asarray(k, float), np.asarray(dist, float))[:, 0]
    world = np.c_[rays, np.ones(len(rays))] * z[ok][:, None]
    return world @ base_from_world[:3, :3].T + base_from_world[:3, 3], px.astype(int)


def watch_seconds(given: float | None, default: float) -> float:
    """How long to watch the overhead. None is the action's default; an explicit 0 is a watch of no time."""
    return default if given is None else float(given)


def saved_constellations() -> list[tuple[str, dict | None]]:
    """Each constellation on disk as (the site it was enrolled under, its record). The file is that site's slug
    (`forearm:left` is `forearm-left.json`); a file that is not a constellation is (its name, None)."""
    from tatbot_cli import limb_constellation as lc

    found = []
    for path in sorted(lc.STORE.expanduser().glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            record = None
        if isinstance(record, dict) and record.get("schema") == lc.SCHEMA:
            site = record.get("site")
            name = site.strip() if isinstance(site, str) and site.strip() else path.stem
            found.append((name, record))
        else:
            found.append((path.stem, None))
    return found


def watch_run(site: str, repo: Path, arm: str = "xarm") -> int:
    """The watch itself, until SIGTERM: the overhead's stickers and the arm's state from the fleet bus into a LimbWatch
    every WATCH_EVERY_S, its status to the bus (LIMB_TOPIC) and WATCH_STATUS. A plain bus client: the bus carries
    the corners (lifted into the arm base by the registration, as the bridge lifts them) and the arm's at_rest."""
    import queue
    import signal
    import threading
    from contextlib import closing

    from tatbot_bridge import arm_state, capture, constellation, stack

    from tatbot_cli import limb_constellation as lc

    allowed, sizes = fiducial_config(repo, limb=is_limb(site, repo))
    registration = _registration(arm)
    recalibrated = False
    world_from_base = np.asarray(registration["world_from_arm_base"], float)
    watch = lc.LimbWatch(site, sizes, limb=is_limb(site, repo))
    inbox: queue.SimpleQueue = queue.SimpleQueue()   # bus callbacks run on the bus's threads: the loop alone feeds it
    on_corners, on_arm = _bus_feeds(watch, inbox, world_from_base, allowed)
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    cam = capture.Camera(repo)
    skin = _skin_reader(cam, arm, registration, world_from_base)
    with closing(stack.open_bus(stack.bus_endpoint())) as bus:
        publish = _status_publisher(bus.declare_publisher(LIMB_TOPIC))
        subscribers = [bus.declare_subscriber(constellation.TOPIC, on_corners),
                       bus.declare_subscriber(arm_state.topic(arm), on_arm)]
        try:
            while not stopping.wait(WATCH_EVERY_S):
                while not inbox.empty():
                    add, t, value = inbox.get_nowait()
                    add(t, value)
                publish(watch.step(time.time(), skin, on_measuring=publish))
                if recalibrated := _registered_anew(arm, registration):
                    break
        finally:
            for subscriber in subscribers:
                subscriber.undeclare()
            cam.close()
            _write_status(watch.status("stopped", ""))
    if recalibrated:   # the same watch again, with where the camera stands now
        os.execv(sys.executable, sys.orig_argv)
    return 0


def _registered_anew(arm: str, registration: dict) -> bool:
    from tatbot_cli.limb_constellation import RefusedError

    try:
        return _registration(arm) != registration
    except (RefusedError, OSError, ValueError):   # being written
        return False


def _bus_feeds(watch, inbox, world_from_base: np.ndarray, allowed: set[int]):
    """The bus callbacks that queue the overhead's sticker frames (in the arm base) and the arm's at_rest for `watch`."""
    from tatbot_bridge import constellation

    def on_corners(sample) -> None:
        reading = constellation.parse(sample.payload.to_bytes())
        if reading is not None:
            corners = constellation.base_from_world_corners(world_from_base, reading["corners_world"])
            inbox.put((watch.add_frame, time.time(), {m: c for m, c in corners.items() if m in allowed}))

    def on_arm(sample) -> None:
        try:
            body = json.loads(sample.payload.to_bytes())["payload"]
        except (ValueError, KeyError, TypeError):
            return
        if "at_rest" in body:
            inbox.put((watch.add_rest, time.time(), bool(body["at_rest"])))

    return on_corners, on_arm


def _skin_reader(cam, arm: str, registration: dict, world_from_base: np.ndarray):
    """skin(): four overhead RGB-D shots 0.3 s apart, lifted to skin points in the arm base (`overhead_points`)."""
    from tatbot_bridge import capture

    from tatbot_cli.limb_constellation import RefusedError

    def skin() -> np.ndarray:
        shots, after = [], time.time_ns()
        for _ in range(4):
            try:
                shot = cam.capture(after)
            except RuntimeError as missed:   # it ended the watch, and the kiosk could place nothing after (2026-12-31)
                raise RefusedError("the overhead camera gave no picture just now") from missed
            after = int(shot["stamp_ns"]) + 1
            shots.append(shot)
            time.sleep(0.3)
        _check_bundle(arm, shots, registration)
        k, dist = capture.k_dist(capture.intrinsics_of(shots[0]["metadata"]))
        return overhead_points([shot["depth_m"] for shot in shots], k, dist, np.linalg.inv(world_from_base))

    return skin


def _status_publisher(publisher):
    """publish(status): to WATCH_STATUS and, as a LIMB_SCHEMA envelope, to the bus."""
    seq = [0]

    def publish(status: dict) -> None:
        seq[0] += 1
        _write_status(status)
        publisher.put(json.dumps({"schema": LIMB_SCHEMA, "producer": {"service": "limb-watch"}, "seq": seq[0],
                                  "stamp": {"mono_ns": 0, "wall_ns": time.time_ns(), "basis": "wall"},
                                  "payload": status}))

    return publish


def _write_status(status: dict) -> None:
    path = WATCH_STATUS.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({**status, "at": round(time.time(), 3)}) + "\n")
    tmp.replace(path)


def read_watch() -> dict | None:
    """The watch's newest status and how old it is, or None when none was ever written."""
    try:
        status = json.loads(WATCH_STATUS.expanduser().read_text())
    except (OSError, ValueError):
        return None
    return {**status, "age_s": round(time.time() - float(status.get("at") or 0.0), 1), "running": _watch_pid() is not None}


def _watch_pid() -> int | None:
    """The running watch's pid: the pid file's, while that process is still a watch (a pid is reused)."""
    try:
        pid = int(WATCH_PID.expanduser().read_text())
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError):
        return None
    return pid if b"ros_constellation" in command and b"watch-run" in command else None


def stop_watch() -> bool:
    """Stop the running watch, if any (SIGTERM, then 5 s for it to go)."""
    import signal

    pid = _watch_pid()
    if pid is None:
        return False
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 5.0
    while _watch_pid() is not None and time.monotonic() < deadline:
        time.sleep(0.1)
    WATCH_PID.expanduser().unlink(missing_ok=True)
    return True


def start_watch(site: str, repo: Path, *, fresh: bool) -> dict:
    """Start the watch for `site` again, detached from this command; `fresh` first forgets every limb kept, as a new
    visitor's limb is none of the last one's."""
    import subprocess

    from tatbot_cli import limb_constellation as lc

    replaced = stop_watch()
    forgot = []
    if fresh:
        for path in sorted(lc.STORE.expanduser().glob("*.json")):
            path.unlink()
            forgot.append(path.stem)
    logs = WATCH_LOGS.expanduser()
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.log"
    with log.open("ab") as out:
        proc = subprocess.Popen([sys.executable, "-m", "tatbot_cli.ros_constellation", "watch-run", "--site", site],
                                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True, cwd=str(repo))
    WATCH_PID.expanduser().parent.mkdir(parents=True, exist_ok=True)
    WATCH_PID.expanduser().write_text(f"{proc.pid}\n")
    return {"ok": True, "action": "watch", "site": site, "pid": proc.pid, "fresh": fresh, "forgot": forgot,
            "replaced": replaced, "log": str(log)}


def visible_now(record: dict, frames: list[dict[int, list]]) -> dict:
    """Which of a record's stickers the overhead read in `frames`, patch by patch."""
    seen = {m for f in frames for m in f}
    return {"frames": len(frames),
            "patches": [{"stickers": p, "in_view": [m for m in p if m in seen]} for p in record.get("patches") or ()],
            "others": sorted(m for m in seen if str(m) not in (record.get("stickers") or {}))}


def limb_deg(record: dict, frames: list[dict[int, list]]) -> float | None:
    """Which way the limb lies now on the page a draw would set up from these stickers, in the page's degrees; None
    until the overhead reads a sticker at each end. A program for the probe turns its lens by it: the page's own axes
    follow the arm's base, not the limb."""
    from tatbot_cli import limb_constellation as lc

    if len(record.get("patches") or ()) != 2:
        return None
    read = {m: np.median([np.asarray(f[m], float).reshape(4, 3) for f in frames if m in f], axis=0)
            for m in {m for f in frames for m in f}}
    seen, pair, _missing = lc.setup_view(record, read)
    if not pair:
        return None
    a, b = (np.mean([seen[int(m)] for m in patch if int(m) in seen], axis=(0, 1)) for patch in record["patches"])
    along = lc.sheet_frame(seen)[:3, :3].T @ (b - a)
    return round(float(np.degrees(np.arctan2(along[1], along[0]))), 1)


def stickers_deg(record: dict, frames: list[dict[int, list]]) -> float | None:
    """The way the stickers in view lie on the page, in its degrees: the long way of their layout, or 0 for one sticker.
    It is all there is to go by on a practice block, or on a part whose stickers make one patch and nothing tracks;
    None with none of them in view."""
    from tatbot_cli import limb_constellation as lc

    read = {m: np.median([np.asarray(f[m], float).reshape(4, 3) for f in frames if m in f], axis=0)
            for m in {m for f in frames for m in f}}
    seen, _pair, _missing = lc.setup_view(record, read)
    if not seen:
        return None
    centres = np.array([np.mean(c, axis=0) for c in seen.values()]) @ lc.sheet_frame(seen)[:3, :3]
    spread = centres[:, :2] - centres[:, :2].mean(axis=0)
    along = np.linalg.svd(spread)[2][0] if len(seen) > 1 else np.array([1.0, 0.0])
    return round((float(np.degrees(np.arctan2(along[1], along[0]))) + 90.0) % 180.0 - 90.0, 1)


TRACKED_LINES = dict.fromkeys(("neck", "throat"), ("Chest", "Neck1"))   # the two joints of the body observer's a part without two ends runs along
TRACKED_TURNS, TRACKED_SPREAD_DEG, TRACKED_NEAR_M = 3, 8.0, 0.16


def tracked_deg(site: str, record: dict, frames: list[dict[int, list]], turns: list[dict], base_from_world) -> float | None:
    """Which way a neck lies now on the page, in its degrees, by the body observer: the line from the person's chest to
    the base of their neck. A neck's stickers are one patch, which says where the skin is and not which way the body
    runs. None unless a few turns agree and the patch is on that person's neck, not somebody else's: whoever stands
    behind the bench is seen too. It says nothing of a practice head; who asks knows which it is.

    On three pictures of one person lying down it was within 7 deg of their neck's own middle line (2026-12-27)."""
    from tatbot_cli import limb_constellation as lc

    line = TRACKED_LINES.get(site.partition(":")[0])
    rows = [{n: (base_from_world @ np.r_[np.asarray(at, float), 1.0])[:3] for n, (at, _seen) in bones.items()}
            for bones in turns] if line else []
    rows = [r for r in rows if all(n in r for n in (*line, "Head"))]
    seen, _pair, _missing = lc.setup_view(record, {m: np.median([np.asarray(f[m], float).reshape(4, 3) for f in frames
                                                                 if m in f], axis=0) for m in {m for f in frames for m in f}})
    if len(rows) < TRACKED_TURNS or not seen:
        return None
    middle = np.mean(list(seen.values()), axis=(0, 1))
    root, head = (np.median([r[n] for r in rows], axis=0) for n in (line[1], "Head"))
    share = np.clip((middle - root) @ (head - root) / max(float((head - root) @ (head - root)), 1e-9), 0.0, 1.0)
    if np.linalg.norm(root + share * (head - root) - middle) > TRACKED_NEAR_M:
        return None
    page = lc.sheet_frame(seen)[:3, :3]
    way = np.array([(page.T @ (r[line[1]] - r[line[0]]))[:2] for r in rows])
    way = way[np.linalg.norm(way, axis=1) > 1e-6]
    turn = np.exp(1j * np.arctan2(way[:, 1], way[:, 0]))
    middle_deg = np.degrees(np.angle(turn.mean()))
    if len(way) < TRACKED_TURNS or np.degrees(np.abs(np.angle(turn / np.exp(1j * np.radians(middle_deg))))).max() > TRACKED_SPREAD_DEG:
        return None
    return round(float(middle_deg), 1)


def _tracked(site: str, record: dict, frames: list[dict[int, list]], bodies: dict[int, dict]) -> float | None:
    """`tracked_deg` of the turns that came with `frames`, through the arm's registration; None without one."""
    if not bodies or site.partition(":")[0] not in TRACKED_LINES:
        return None
    from tatbot_cli.limb_constellation import RefusedError

    try:
        base_from_world = np.linalg.inv(np.asarray(_registration("xarm")["world_from_arm_base"], float))
    except (RefusedError, KeyError, ValueError, OSError):
        return None
    return tracked_deg(site, record, frames, list(bodies.values()), base_from_world)


def _keeping(ns, repo: Path) -> dict:
    """forget, watch and unwatch: what is kept, and who keeps learning it."""
    from tatbot_cli import limb_constellation as lc

    if ns.action == "forget":
        return {"ok": True, "action": "forget", "site": ns.site, "forgot": lc.forget(ns.site)}
    if ns.action == "watch":
        return start_watch(ns.site, repo, fresh=bool(getattr(ns, "fresh", False)))
    return {"ok": True, "action": "unwatch", "stopped": stop_watch()}


def run(ns, repo: Path) -> dict:
    from tatbot_cli import limb_constellation as lc

    allowed, sizes = fiducial_config(repo, limb=bool(ns.site) and is_limb(ns.site, repo))
    if ns.action in ("enroll", "measure", "forget", "watch") and not ns.site:
        return {"ok": False, "code": EXIT_USAGE, "message": f"{ns.action} needs --site (a body site, e.g. forearm:left)"}
    if ns.action == "patch":
        return patch(ns, repo)
    if ns.action in ("forget", "watch", "unwatch"):
        return _keeping(ns, repo)
    if ns.action == "status":
        rows = [(ns.site, lc.load(ns.site))] if ns.site else saved_constellations()
        bodies: dict[int, dict] = {}
        frames = collect(watch_seconds(ns.seconds, 2.0), allowed, bodies)
        kept = {}
        for site, record in rows:
            if record is None:
                kept[site] = None
                continue
            kept[site] = {"enrolled_utc": record.get("enrolled_utc"), "patches": record.get("patches"),
                          "ends": record.get("ends"), "span_mm": record.get("span_mm"),
                          "measured_utc": (record.get("measured") or {}).get("measured_utc"),
                          "clear_mm": (record.get("measured") or {}).get("clear_mm"),
                          "limb_deg": limb_deg(record, frames), "stickers_deg": stickers_deg(record, frames),
                          "tracked_deg": _tracked(site, record, frames, bodies), "now": visible_now(record, frames)}
        return {"ok": True, "action": "status", "sites": kept,
                "in_view": sorted({m for f in frames for m in f}), "watch": read_watch()}
    try:
        if ns.action == "enroll":
            drop = [int(m) for m in ns.drop.split(",") if m.strip()] if ns.drop else []
            limb = is_limb(ns.site, repo)
            record = lc.enroll(ns.site, collect(watch_seconds(ns.seconds, 20.0), allowed), sizes, drop=drop, limb=limb)
        else:
            record = lc.load(ns.site)
            if record is None:
                return {"ok": False, "code": EXIT_GATE,
                        "message": f"nothing enrolled for {ns.site}: run tatbot ros constellation enroll --site {ns.site}"}
            frames, points = collect_still(watch_seconds(ns.seconds, 5.0), allowed, repo)
            record = lc.measure(record, frames, points_base=points)
    except lc.RefusedError as refused:
        return {"ok": False, "code": EXIT_GATE, "message": str(refused)}
    path = lc.save(record)
    return {"ok": True, "action": ns.action, "site": ns.site, "path": str(path), "record": record}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tatbot_cli.ros_constellation", description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("enroll", "measure", "forget", "status", "patch", "watch", "unwatch", "watch-run"))
    ap.add_argument("--site", default="")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--width-mm", type=float, default=0.0, help="patch: the design's width")
    ap.add_argument("--height-mm", type=float, default=0.0, help="patch: the design's height")
    ap.add_argument("--drop", default="", help="enroll: sticker ids to leave out, comma-separated")
    ap.add_argument("--fresh", action="store_true", help="watch: forget every limb kept first, a new visitor's")
    ns = ap.parse_args(argv)
    repo = Path(os.environ.get("TATBOT_REPO") or Path(__file__).resolve().parents[3])
    if ns.action == "watch-run":   # the detached watch start_watch runs: no report line, it runs until stopped
        return watch_run(ns.site, repo)
    try:
        report = run(ns, repo)
    except Exception as exc:  # one JSON line whatever happens, as the CLI reads it
        report = {"ok": False, "code": 1, "message": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(report, sort_keys=True), flush=True)
    return 0 if report.get("ok") else int(report.get("code") or 1)


if __name__ == "__main__":
    sys.exit(main())
