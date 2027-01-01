"""Run the `tatbot` CLI the way its tests do: one subprocess, one strict environment.

Ten test modules each carried their own copy of this, differing only by
accident — the default node, a 15/20/30/60 s timeout, whether a stray
TATBOT_EE_TOOL in the caller's shell was allowed to leak into a run. One
runner, one set of defaults; a module that needs another node passes it.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from tatbot_cli import nodes

REPO = Path(__file__).resolve().parents[2]
LAUNCHER = REPO / "scripts" / "tatbot"


def tatbot(*args: str, node: str | None = None, env: dict | None = None, timeout: float = 60,
           cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Invoke `scripts/tatbot` as `node` (default: the operator example node).

    A tool statement must come from the test, so drop the caller's TATBOT_EE_TOOL
    and ROS/turn overrides before applying `env`.
    """
    e = dict(os.environ, TATBOT_NODE=node or nodes.example_node("operator"))
    for key in ("TATBOT_EE_TOOL", "TATBOT_ROS_LANE", "TATBOT_ROS_NODE", "TATBOT_ROS_ROOT",
                "TATBOT_RIG_TURN", "CLAUDE_CODE_SESSION_ID"):
        e.pop(key, None)
    e.update(env or {})
    return subprocess.run([str(LAUNCHER), *args], capture_output=True, text=True, env=e,
                          timeout=timeout, cwd=cwd)
