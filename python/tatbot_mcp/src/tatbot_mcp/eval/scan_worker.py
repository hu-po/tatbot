"""Private turn-synchronous scan worker for SonoBench. Only Sim 2's WorldPlant is reachable."""

from __future__ import annotations

import hashlib
import json
import math
import socket
import sys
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

    plan = scan_plan.for_site(repo, f"{region}:{side}")[0]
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
    return resolve.load_input({**source, "scan": scan, "body": body, "gown": "scan-window"}, repo)


class ScanOperator:
    """Block the simulation clock between visitor turns, including during inference."""

    def __init__(self, channel, *, later_s=32.0):
        self.later_s = later_s
        self.channel = channel
        self.until = 2.0
        self.stop_requested = False
        self.state = {}

    def step(self, executor, t_s, sample):
        self.t_s, self.gap = t_s, sample.h_m
        if t_s < self.until:
            return
        self.send("running")
        command = self.channel.readline(128)
        if command == b"stop\n":
            # Same asynchronous request as an active goal's LAND decision.
            # Never enter a second trajectory recursively from inside a plant tick.
            executor.land_requested = True
            self.stop_requested = True
            self.until = math.inf
        elif command in (b"progress\n", b"later\n", b"receipt\n"):
            self.until = {b"progress\n": 24.0, b"later\n": self.later_s, b"receipt\n": math.inf}[command]
        else:
            raise RuntimeError("missing or invalid visitor clock command")

    def finish(self, executor, outcome):
        self.until = math.inf
        if outcome == "complete":
            from tatbot_session import rules

            executor.decide(rules.LAND)
        landed = bool(executor.io.flag("landed"))
        self.state = {"landed": landed, "outcome": outcome}
        self.status = "failed"
        if landed and outcome == "complete" and not self.stop_requested:
            self.status = "completed"
        elif landed and self.stop_requested and outcome.startswith("landed"):
            self.status = "stopped"

    def send(self, status, **extra):
        gap = round(float(self.gap) * 1000, 3) if math.isfinite(self.gap) else None
        row = dict(status=status, t_s=round(self.t_s, 6), gap_mm=gap, **self.state, **extra)
        self.channel.write(json.dumps(row, allow_nan=False).encode() + b"\n")
        self.channel.flush()


def checkpoint(source):
    """Ask during the last tap, before shorter plans can finish and start landing."""
    path = source["design"].get("path", "")
    if path.endswith(("/carotid-large.json", "/forearm-short.json")):
        return 29.0
    if path.endswith("/forearm.json") and source.get("body") == "male-lean":
        return 30.5
    return 32.0


def run(channel, folder: Path, region: str, body: str = "reference"):
    from tatbot_sim2 import drive, resolve

    source = scan_input(region, body=body)
    (folder.parents[1] / "source.json").write_text(json.dumps(source, indent=2))
    resolved = resolve.resolve(source, "rigid-contact", Path.cwd())
    operator = ScanOperator(channel, later_s=checkpoint(source))
    record = drive.run_batch(resolved, folder, operator=operator)
    operator.send(operator.status, scenario=source["id"], sha256=hashlib.sha256(record.read_bytes()).hexdigest())


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as sock, sock.makefile("rwb") as stream:
        run(stream, Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "forearm",
            sys.argv[4] if len(sys.argv) > 4 else "reference")
