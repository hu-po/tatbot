"""The rig turn's file on the arm node: read, taken, renewed and released under one lock, by the node's clock.

tatbot_cli.rig_turn sends this file to the node's `python3 -` with the turn's path and one request, so the rule
is the calling checkout's and needs no deploy. Standard library only.

A turn is `{"holder", "why", "last", "by", "taken_s", "until_s"}`, and `over` when it replaced another's. A turn
whose `until_s` has passed is nobody's: it is never read again and the next writer replaces it.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import time


def live(path: str, now: float) -> dict | None:
    """The turn at `path` while it lasts, or None: no file, one that does not parse, or one that has run out."""
    try:
        with open(path) as fh:
            turn = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(turn, dict) or not turn.get("holder") or float(turn.get("until_s") or 0) <= now:
        return None
    return turn


def apply(path: str, ask: dict, now: float) -> dict:
    """What `ask` does to the turn at `path` at `now`: `{"now_s", "turn", "refused"}`, with `started` when a turn
    began and `was` when one was replaced or released.

    `ask["do"]` is one of:
    - `read`: nothing changes.
    - `use`: an arm verb of `holder`. Refused under another's turn. A named holder's own turn starts, or goes on
      to `seconds` from now when that is later than it already runs; an unnamed caller holds nothing.
    - `take`: `holder` has the rig for `seconds` from now, exactly. Refused under another's turn unless `over`.
    - `release`: the holder's own turn ends, or anyone's with `over`.
    """
    turn, holder, do = live(path, now), ask.get("holder"), ask["do"]
    theirs = turn is not None and turn["holder"] != holder
    out = {"now_s": now, "turn": turn, "refused": False}
    if do == "read":
        return out
    if theirs and not ask.get("over"):
        return {**out, "refused": True}
    if do == "release":
        if turn is not None:
            os.remove(path)
        return {**out, "turn": None, "was": turn}
    if not holder:
        return out
    mine = None if theirs else turn
    until = now + float(ask["seconds"])
    new = {"holder": holder, "why": ask.get("why") or (mine or {}).get("why", ""),
           "last": ask.get("last") or (mine or {}).get("last", ""), "by": ask.get("by", ""),
           "taken_s": mine["taken_s"] if mine else now,
           "until_s": max(until, mine["until_s"]) if mine and do == "use" else until}
    if theirs:
        new["over"] = {"holder": turn["holder"], "why": turn.get("why", "")}
    elif mine and mine.get("over"):
        new["over"] = mine["over"]
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(new, fh, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)
    return {**out, "turn": new, "started": mine is None, "was": turn if theirs else None}


def main(argv: list[str]) -> int:
    path, ask = os.path.expanduser(argv[0]), json.loads(argv[1])
    if not os.path.isdir(os.path.dirname(path)):   # no workspace on this node: nothing to hold, nobody to refuse
        print(json.dumps({"now_s": time.time(), "turn": None, "refused": False, "missing": True}))
        return 0
    with open(path + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(json.dumps(apply(path, ask, time.time()), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
