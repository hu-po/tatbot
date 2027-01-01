"""SonoBench's scan fixtures, and the private worker a visit starts for one: the installed session scans in a sim lane of
this node (``tatbot_sim2.lanes``), and its clock all but stands still while the visitor and the model talk."""

from __future__ import annotations

import hashlib
import json
import math
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Pose, atlas region, anchor triangle, bed yaw (degrees), standoff (metres).
# The fixtures test surface access. The two passes span 20 mm on curved sites and 56 mm on the legs.
PLACEMENTS = {
    "knee": ("supine-knee-bolster-relaxed", "knee:left", 9354, 180, 0.10),
    "flank": ("side-lying-arm-overhead-right-relaxed", "obliques:right", 25136, 270, 0.23),
    "chest": ("left-lateral-cardiac-relaxed", "pec:left", 6017, 200, 0.15),
    "costal-margin": ("supine-knee-bent-relaxed", "stomach", 24348, 5, 0.19),
    "abdomen": ("supine-relaxed", "stomach", 24745, 355, 0.20),
    "upper-abdomen": ("supine-arm-overhead-right-relaxed", "stomach", 24752, 0, 0.17),
    "neck": ("supine-neck-extended-left-relaxed", "neck", 21999, 165, 0.17),
    "outer-chest": ("supine-arm-overhead-left-oblique-relaxed", "pec:left", 6152, 180, 0.10),
    "ribs": ("side-lying-arm-overhead-left", "ribs:left", 6842, 275, 0.21),
    "thigh": ("supine-leg-externally-rotated-right-relaxed", "thigh:right", 26706, 0, 0.16),
}
POSITIONS = tuple(key for key, row in PLACEMENTS.items() if row[0].endswith("-relaxed"))
# Each entry is a fixed setup, chosen before the visit. Triangle 6000 is on
# the left of the midline in the atlas's unpaired chest region.
BODY_PLACEMENTS = {
    ("chest", "female-large"): ("chest", 6000, 180, .18),
    ("chest", "male-lean"): ("pec:left", 6028, 190, .14),
    ("chest", "male-large"): ("pec:left", 6028, 190, .14),
    ("thigh", "female-small"): ("thigh:right", 26706, 0, .11),
    ("neck", "female-large"): ("neck", 21999, 30, .15),
    ("neck", "female-small"): ("neck", 21999, 40, .16),
    ("neck", "female-average"): ("neck", 21671, 35, .16),
    ("neck", "male-large"): ("neck", 21999, 20, .14),
    ("outer-chest", "female-small"): ("pec:left", 6152, 180, .12),
    ("costal-margin", "female-large"): ("stomach", 24530, 0, .18),
    ("upper-abdomen", "female-large"): ("stomach", 24974, 0, .18),
    ("upper-abdomen", "female-average"): ("stomach", 24750, 0, .17),
    ("upper-abdomen", "male-large"): ("stomach", 24750, 0, .17),
    ("flank", "female-small"): ("obliques:right", 25138, 270, .23),
}
COMPACT = {
    "source": "program",
    "path": "config/sim2/programs/sonobench-linear-20.json",
    "sha256": "8eca74e433191c5b6d741f7354c9670f83054755d7446661ccc0f59c5ba9ffdc",
}
PRESETS = {"forearm": "armrest", "upper-arm": "bed", "calf": "bed"}
SITES = (*PRESETS, *PLACEMENTS)
# Saved linear fixtures use the station scan-plan format and the simulator’s normal resolver.
PLAN = "-plan"
PLAN_SITES = ("forearm" + PLAN, "neck" + PLAN)


def scan_side(region: str) -> str:
    """Unpaired atlas regions have a fixed right-sided anchor in these fixtures."""
    if region in PRESETS:
        return "right"
    return PLACEMENTS[region][1].partition(":")[2] or "right"


def scan_input(region: str, *, body: str = "reference"):
    """Resolve the fixed visit geometry. Never accept model-supplied paths or geometry."""
    from tatbot_sim2 import resolve

    if region in PLAN_SITES:
        return plan_input(region.removesuffix(PLAN), body)
    if body != "reference" and region not in POSITIONS:
        raise ValueError("body selection requires a SonoBench position")
    if region in PRESETS:
        return resolve.load_input(f"{region}-{PRESETS[region]}-eagleview-linear-contact", Path.cwd())
    pose, site, face, yaw, offset = PLACEMENTS[region]
    src = resolve.load_input("calf-bed-eagleview-linear-contact", Path.cwd())
    if region in POSITIONS:
        src["body"] = body
        src["gown"] = "short" if region in ("thigh", "knee") else "scan-window"
        site, face, yaw, offset = BODY_PLACEMENTS.get((region, body), (site, face, yaw, offset))
        if region not in ("thigh", "knee"):
            src["design"] = COMPACT.copy()
    src["id"] = f"{region}-bed-eagleview-linear-contact"
    src["scene"].update(id=src["id"], title=f"EagleView linear contact sweep on {site}")
    src["body_placement"] = {"pose": pose, "region": site, "face": face}
    src["rig"]["chair"] = {"yaw_deg": yaw, "standoff_m": offset}
    return src


def plan_input(region: str, body: str):
    """The scenario of the plan saved for this region, on the side these fixtures scan."""
    from tatbot_sim2 import resolve

    repo, side = Path.cwd(), scan_side(region)
    resolve.probe_python(repo)
    from tatbot_ultrasound import scan_plan

    plan = scan_plan.for_site(repo, f"{region}:{side}")
    if plan is None:
        raise ValueError(f"no scan plan for {region}:{side}")
    # The visits name the linear end as the one fitted.
    pose = "supine-knee-bent-relaxed" if region == "forearm" else PLACEMENTS[region][0]
    variant = "-large" if region == "neck" and body.endswith("-large") else ""
    if region == "forearm" and body.startswith("female"):
        variant = "-short"
        if body == "female-large":
            pose = "supine-leg-externally-rotated-right-relaxed"
    scan = {"plan": f"config/scans/sonobench/{plan['id']}{variant}.json", "side": side, "head": "linear", "pose": pose}
    source = resolve._read_input("scan-plan", repo)
    if region == "neck":
        yaw, distance = {
            "female-average": (150, .23), "female-large": (25, .223),
            "female-small": (40, .208), "male-large": (20, .20),
        }.get(body, (155, .235))
        source["rig"]["chair"] = {"yaw_deg": yaw, "standoff_m": distance}
    else:
        source["rig"]["chair"] = {"yaw_deg": 0, "standoff_m": .18}
    # The arm is told where the body lies: these visits test the talk and the flight, not the finding.
    return resolve.load_input({**source, "scan": scan, "body": body, "gown": "scan-window", "constellation": None}, repo)


HELD_RTF = 0.002
"""The scan's pace between turns, times real time: a reply that takes a minute costs it a tenth of a second. The lane's
arm must hear from its server every few seconds, so its clock cannot stop."""
TURNS_S = {b"progress\n": 24.0, b"receipt\n": math.inf}
"""Seconds into the scan at which each turn finds it. ``later`` is the plan's own (``checkpoint``)."""


def checkpoint(source) -> float:
    """Ask during the last tap, before shorter plans can finish and start landing."""
    path = source["design"].get("path", "")
    if path.endswith(("/carotid-large.json", "/forearm-short.json")):
        return 29.0
    if path.endswith("/forearm.json") and source.get("body") == "male-lean":
        return 30.5
    return 32.0


def run(channel, folder: Path, region: str, body: str = "reference") -> None:
    """One scan, told how far to go by the visit's turns: a JSON row of where it is after each, and at its end what came
    of it, with the digest of its record."""
    from tatbot_sim2 import lanes, resolve
    from tatbot_site.records.episode import Episode

    source = scan_input(region, body=body)
    (folder.parents[1] / "source.json").write_text(json.dumps(source, indent=2))
    r = resolve.resolve(source, "rigid-contact", Path.cwd())
    live, begun = {}, threading.Event()

    def begins(lane, server) -> None:
        live.update(lane=lane, server=server, began_s=server.t_ns * 1e-9)
        begun.set()

    def say(status: str, t_s: float, **more) -> None:
        channel.write(json.dumps({"status": status, "t_s": round(t_s, 6), **more}, allow_nan=False).encode() + b"\n")
        channel.flush()

    with ThreadPoolExecutor(1) as pool:
        scan = pool.submit(lanes.run_episode, r, folder, begun=begins)
        scan.add_done_callback(lambda _: begun.set())
        begun.wait()
        stopped, until = False, 2.0
        while live and not scan.done():
            server, lane = live["server"], live["lane"]
            if server.t_ns * 1e-9 - live["began_s"] < until:
                time.sleep(0.005)
                continue
            server.pace(HELD_RTF)
            try:
                say("running", server.t_ns * 1e-9)
                command = channel.readline(128)
            except OSError:
                command = b""
            if command == b"stop\n":
                stopped, until = True, math.inf
                server.pace(1.0)   # the word takes its second to arrive, as on the rig
                lane.tatbot(lanes.quiet_event, "ros", "decide", "land", check=False)
            elif command in TURNS_S or command == b"later\n":
                until = TURNS_S.get(command, checkpoint(source))
            else:   # the visit ended without the scan
                lane.down()
                until = math.inf
            server.pace(r.runspec.rtf)
        try:
            path = scan.result()
        except Exception as exc:
            say("failed", 0.0, landed=False, error=f"{type(exc).__name__}: {exc}")
            raise
    header = Episode.open(path).header
    landed, whole = bool(header["lane"]["landed"]), header["outcome"] == "complete"
    status = "completed" if whole and landed and not stopped else "stopped" if stopped and landed and not whole else "failed"
    say(status, live["server"].t_ns * 1e-9, landed=landed, outcome=header["outcome"], scenario=source["id"],
        sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as sock, sock.makefile("rwb") as stream:
        run(stream, Path(sys.argv[2]), *sys.argv[3:5])
