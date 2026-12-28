"""The rig turn: which session has the arm.

One arm, several agent sessions and a queue, and the owner's rule that one of them uses the rig at a time. A
session that runs an arm verb (`tatbot ros draw`, `up`, `deploy`, a calibration) has the rig from then until
GRACE_S after its last one ends, so the seconds between two of its runs are its too; `tatbot ros turn take`
holds it for longer. While a turn lasts, another session's arm verbs exit 6 and say whose it is and until when.

It was added after two sessions met on the rig twice in one afternoon (2026-12-14): a restart from one cut a
queued hover of another in mid-stroke, and, once `ros up` refused under a running draw, a retry 18 s later fell
between two hovers of a back-to-back sequence and ended the next one as it began. A process check sees a run.
It does not see a session between two of its runs.

The turn is a file on the arm node, kept by rig_turn_node.py under one lock and by that node's clock. A session
is named by TATBOT_RIG_TURN, or by its Claude Code session id; one with no name is refused under a turn like any
other and never holds one. A turn always runs out by itself, and `tatbot ros turn take "<why>" --over` replaces
one: it is an agreement between sessions that share the rig, not an interlock.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

ENV = "TATBOT_RIG_TURN"
GRACE_S = 300.0          # an arm verb leaves the rig its session's for this long after it ends
TAKE_MINUTES = 30.0      # `turn take` with no --minutes
MAX_MINUTES = 12 * 60.0  # the longest a turn may be asked for: a whole day's slot, never a forgotten week
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,63}")
FILE = "$HOME/tatbot-ros/turn.json"   # in the production workspace, whichever root a command names: one arm
NODE_SCRIPT = Path(__file__).with_name("rig_turn_node.py")


def who(named: str | None = None) -> str | None:
    """This session's name on the rig: `named` (--as), TATBOT_RIG_TURN, or a Claude Code session by its id."""
    name = named or os.environ.get(ENV) or ""
    if not name and os.environ.get("CLAUDE_CODE_SESSION_ID"):
        name = "claude-" + os.environ["CLAUDE_CODE_SESSION_ID"][:8]
    if name and not NAME.fullmatch(name):
        raise ValueError(f"a session's name on the rig is letters, digits and _ . : @ -, at most 64: not {name!r}")
    return name or None


def ask(target, request: dict, *, run=subprocess.run) -> dict:
    """One request to the turn's file on `target`'s node (rig_turn_node.apply): what stands after it."""
    command = f'python3 - "{FILE}" {shlex.quote(json.dumps(request, sort_keys=True))}'
    done = run(target.host(command), input=NODE_SCRIPT.read_text(), capture_output=True, text=True, timeout=30)
    if done.returncode == 255:
        raise ConnectionError(f"no answer from {target.node}: {done.stderr.strip()[-300:]}")
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        raise RuntimeError(f"the rig turn on {target.node} did not answer (exit {done.returncode}): "
                           f"{(done.stderr or done.stdout).strip()[-300:]}") from None


def live(turn, now_s: float) -> dict | None:
    """`turn` as a status probe read it, while it lasts by the node's `now_s`."""
    if not isinstance(turn, dict) or not turn.get("holder") or float(turn.get("until_s") or 0) <= now_s:
        return None
    return turn


def describe(turn: dict | None, now_s: float) -> str:
    """One line for a person: whose the rig is, until when, and why."""
    if turn is None:
        return "free"
    until = dt.datetime.fromtimestamp(turn["until_s"], dt.UTC)
    left = max(0.0, turn["until_s"] - now_s) / 60
    what = "; ".join(part for part in (turn.get("why") or "", f"its last arm verb: {turn['last']}" if turn.get("last") else "",
                                       f"taken over from {turn['over']['holder']}" if turn.get("over") else "") if part)
    return f"{turn['holder']}'s until {until:%H:%M:%SZ}, {left:.0f} min from now" + (f" ({what})" if what else "")


def refusal(turn: dict, now_s: float) -> str:
    """Why an arm verb did not run under another session's turn, and the ways on."""
    return (f"the rig is {describe(turn, now_s)}: wait for it, or ask the owner. Once he has given you the rig, "
            f"`tatbot ros turn take \"<why>\" --over` takes it")
