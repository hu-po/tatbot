"""Shared read-only progress queries for local `tatbot ros setup` and `tatbot ros draw` runs.

Stdlib only, so callers such as `station/bin/station-progress` can read
local run records without invoking the full CLI or waking a sleeping rig.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import re
from pathlib import Path

from tatbot_cli import nodes as fleet

SETUP_STEP = re.compile(r"^# setup: (.+?)(?: (\d+\.\d) min)?$")
SETUP_ACTIVITY = re.compile(r"^(\d\d:\d\d:\d\d |hold \d\d|# fit:|# rest prior)")
# The last line of a Python traceback, when it says something ("KeyError: 'x'" does not).
SETUP_RAISED = re.compile(r"^(?:\w+\.)*\w*(?:Error|Exception): (.+ .+)$")
DRAW_START = re.compile(r"run_start\s+\S+\s+(\d+) ops")
# How far the whole run is, a resumed one's earlier strokes too. An older session says only its ops, and the change of tool
# and the dips are counted as strokes then.
DRAW_COUNT = re.compile(r"\b(\d+) of (\d+) (strokes|passes) done\b")
DRAW_END = re.compile(r"\brun_end\s+\S+?:\s+(.*)$")
DRAW_PAUSE = re.compile(r"\[\w+\] pause \S+ (.*)$")
# Waiting for the stickers, and seen again. Each in the session's words first, then in those of the Python session, which
# the arm may still run.
DRAW_WAIT = re.compile(r"\[\w+\] page\s+(waiting for the (?:sheet|limb's other sticker patch): .*|the page has been lost .*waiting.*)$")
DRAW_SEEN = re.compile(r"\[\w+\] page\s+(?:the page is .* seen from above|sticker patches in view|scan overhead=)")
DRAW_SWAP = re.compile(r"\[\w+\] cartridge swap \S+ \(\S+\): fit the (\S+), then press Fn\+Enter")
DRAW_DEPTH_HOLD = re.compile(r"\[\w+\] pen_trim \S+ ((?:depth hold|depth sample) .*; Fn\+S .*Fn\+E takes the "
                             r"(?:depth|wet trim))$")
DRAW_DEPTH_TAKEN = re.compile(r"\[\w+\] pen_trim \S+ (?:touch|preview|tactile) (?:taken|sample \d+ of \d+ selected)")
DRAW_DECIDE = re.compile(r"\[\w+\] decision\s+(?:\S+ )?waiting for a decision: (.*)$")
DRAW_DECIDED = re.compile(r"\[\w+\] decision\s+(?:\S+ )?(?:continue|skip|redraw|land|landing)$")
DRAW_STEP = re.compile(r"\[\w+\] \d+/\d+ \S+ (plan|travel|descend|draw|lift)$")

SETUP_MIN = {"register": 12, "overhead": 10, "station": 6, "height": 2, "gauge": 13, "page": 3}
SHORT_SETUPS = ("--rig-only", "--cartridge-only", "--only")
def _option_value(argv: list[str], flag: str) -> str | None:
    """The value of `--flag VALUE` or `--flag=VALUE` in `argv`, or None."""
    if flag in argv[:-1]:
        return argv[argv.index(flag) + 1]
    prefix = f"{flag}="
    return next((arg[len(prefix):] for arg in argv if arg.startswith(prefix)), None)


def setup_runs(verb: str = "setup", *, pid: int | None = None, limit: int = 3) -> list[Path]:
    """This node's newest `tatbot ros <verb>` runs (setup or draw), newest first."""
    import tatbot_runlog

    root, name = str(tatbot_runlog.log_root() / "ros-cli"), f'"{verb}"'.encode()
    runs = []
    for run in sorted(os.listdir(root) if os.path.isdir(root) else (), reverse=True):
        if not run.startswith("2"):
            continue
        with contextlib.suppress(OSError, ValueError):
            with open(f"{root}/{run}/meta.json", "rb") as fh:
                record = fh.read()
            if name not in record:
                continue
            meta = json.loads(record)
            if verb in meta.get("cmd", {}).get("argv", [])[1:2]:
                runs.append((Path(root, run), (meta.get("node") or {}).get("pid")))
        if len(runs) >= limit:
            break
    return [run for run, owner in runs if pid is None or owner == pid]


def _read_client_result(line: str, out: dict) -> None:
    """A land result updates its own field and leaves the preceding refusal intact."""
    try:
        row = json.loads(line)
    except ValueError:
        return
    if "swapped" in row:
        out["held"] = None
    if isinstance(row.get("ok"), bool) and isinstance(row.get("landed"), list):
        out["not_landed"] = None if row["ok"] else str(row.get("message", "not landed"))
    elif row.get("ok") is False and "landed" not in row:
        why = row.get("why")
        reason = row.get("message") or ("; ".join(map(str, why)) if isinstance(why, list) else "")
        if reason:
            out["last"] = str(reason)


def _read_draw_line(line: str, out: dict) -> None:
    if (started := DRAW_START.search(line)) is not None:
        out["ops"] = int(started.group(1))
    if " op_done " in line:
        out["ops_done"] += 1
    if (count := DRAW_COUNT.search(line)) is not None:
        out["ops_done"], out["ops"], out["of"] = int(count.group(1)), int(count.group(2)), count.group(3)
    if (step := DRAW_STEP.search(line)) is not None and step.group(1) in ("descend", "draw"):
        out["drew"] = True   # the pen went to the skin
    if (end := DRAW_END.search(line)) is not None:
        out["ended"], out["held"] = end.group(1).strip(), None
    elif (held := DRAW_PAUSE.search(line) or DRAW_WAIT.search(line) or DRAW_DECIDE.search(line)) is not None:
        out["held"] = held.group(1).strip()
    elif (swap := DRAW_SWAP.search(line)) is not None:
        out["held"] = f"cartridge swap: fit the {swap.group(1)}, then press Fn+Enter on the station keyboard"
    elif (depth := DRAW_DEPTH_HOLD.search(line)) is not None:
        out["held"] = f"{depth.group(1)} on the station keyboard"
    elif (DRAW_STEP.search(line) or DRAW_DEPTH_TAKEN.search(line)
          or DRAW_SEEN.search(line) or DRAW_DECIDED.search(line)):
        out["held"] = None
    if line.lstrip().startswith("{"):
        _read_client_result(line, out)


def _read_run_log(log: Path) -> dict:
    out = {"done": [], "step": None, "last": None, "error": None, "ops": None, "ops_done": 0, "of": "strokes",
           "drew": False, "ended": None,
           "held": None, "not_landed": None}
    lost = None
    with contextlib.suppress(OSError):
        for line in log.read_text(errors="replace").splitlines():
            _read_draw_line(line, out)
            m = SETUP_STEP.match(line)
            if m and m.group(2):
                out["done"].append((m.group(1), float(m.group(2))))
            elif m:
                out["step"], out["last"] = m.group(1), None
            elif SETUP_ACTIVITY.match(line) and "] land: " not in line:
                out["last"] = line.strip()
            elif raised := SETUP_RAISED.match(line):
                out["last"] = raised.group(1)
            elif line.startswith(("tatbot ros setup: ", "tatbot ros draw: ")):
                out["error"] = line.split(": ", 1)[1].strip()
            elif line.startswith("tatbot_session client: "):
                lost = line.split(": ", 1)[1].strip()
    # A session that is gone writes no run_end: only its client says what happened.
    if out["ended"] is None and out["error"] is None:
        out["error"] = lost
    return out


def draw_program(argv: list[str]) -> str | None:
    """The program a `tatbot ros draw` run was given (its first operand), from its argv."""
    takes = {"--from-op", "--resume", "--speed", "--at", "--width", "--run-id", "--ee-tool",
             "--standoff-mm", "--trim-mm", "--dry-dips", "--ends", "--pace", "--works-on", "--site", "--constellation"}
    rest = argv[argv.index("draw") + 1:] if "draw" in argv else []
    skip = False
    for arg in rest:
        if skip:
            skip = False
        elif arg in takes:
            skip = True
        elif not arg.startswith("-"):
            return arg
    return None


def _setup_from(argv: list[str]) -> str | None:
    start = _option_value(argv, "--from")
    return start if start in SETUP_MIN else None


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def setup_state(run: Path) -> dict:
    """A setup or draw run read from its log."""
    meta = json.loads((run / "meta.json").read_text())
    status = meta.get("status") or "unknown"
    if status == "running" and not _pid_alive((meta.get("node") or {}).get("pid")):
        status = "stopped: its process was killed partway (a closed terminal or a command timeout), not a robot fault"
    started = dt.datetime.fromisoformat(meta["started_at"].replace("Z", "+00:00"))
    ended, log = meta.get("ended_at"), run / "console.log"
    if ended:
        until = dt.datetime.fromisoformat(ended.replace("Z", "+00:00"))
    elif status == "running" or not log.exists():
        until = dt.datetime.now(dt.timezone.utc)
    else:
        until = dt.datetime.fromtimestamp(log.stat().st_mtime, dt.timezone.utc)
    read = _read_run_log(log)
    counted = read.pop("of")
    if ended:
        read["held"] = None   # its last line may have asked for a cartridge: nothing waits for that any more
    argv = meta.get("cmd", {}).get("argv") or []
    verb = (argv or ["", "setup"])[1:2][0] if meta.get("cmd") else "setup"
    state = {"run": run.name, "verb": verb, "status": status,
             "minutes": round((until - started).total_seconds() / 60.0, 1), "exit_code": meta.get("exit_code"), **read}
    if verb == "draw":
        state["step"] = None if read["ops"] is None else f"{read['ops_done']} of {read['ops']} {counted} done"
        state["program"] = draw_program(argv)
        state["resumes"] = _option_value(argv, "--resume")
        state["rehearse"] = "--rehearse" in argv
    elif verb == "setup":
        state["from"] = _setup_from(argv)
        if "--rig-only" in argv:
            state["rig_only"] = True
        state["short"] = any(flag in argv for flag in SHORT_SETUPS)
    return state


def read_progress(verb: str) -> dict:
    """The newest local setup or draw state dict, or a no_run record."""
    runs = setup_runs(verb, limit=1)
    return setup_state(runs[0]) if runs else {"verb": verb, "run": None, "status": "no_run"}


def ros_shell_argv(repo: Path, script: str) -> list[str]:
    """Command line to execute `script` on the ROS owner (local bash or non-interactive ssh)."""
    nmap = fleet.load(repo)
    node = os.environ.get("TATBOT_ROS_NODE") or fleet.require_role(nmap, "ros")
    if fleet.this_node(nmap) == node:
        return ["bash", "-lc", script]
    ssh = fleet.ssh_target(nmap, node)
    if not ssh:
        raise ValueError(f"{node} has no ssh target in config/nodes.json")
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh, script]
