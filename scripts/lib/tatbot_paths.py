"""Central filesystem-root resolution for every tatbot tool.

A fresh clone
must run with a clean environment from any location, so no tool may hardcode
the author's home directory or checkout path. Every root resolves through
here, with ONE precedence order, most explicit first:

    1. CLI flag           (the caller passes it in; never guessed here)
    2. TATBOT_* env var
    3. user config        ~/.config/tatbot/
    4. repo config        <repo>/config/
    5. XDG default        the state dir under the XDG base-dir spec

`~/tatbot-logs` is the private rig's convention, supplied by its repo config
layer (config/runlog.json) — it is deliberately NOT a default in this file.

STDLIB ONLY, ON PURPOSE — same contract as tatbot_runlog.py: disjoint
interpreters load this by path and none can install packages into the others.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# The script tree's import roots, relative to the checkout. Modules under
# scripts/ import each other by bare name (`import tool_spec`), so every
# root has to be on sys.path; no two roots share a module name, so the order
# only decides which shadows a same-named third-party package (none do today).
SCRIPT_ROOTS = ("scripts/lib", "scripts", "scripts/vision")
# The ROS drawing stack's packages the drawing is planned with: what `tatbot ros compile` runs offline,
# importing the planner the robot draws with.
DRAWING_ROOTS = ("ros/tatbot_ink", "ros/tatbot_motion", "ros/tatbot_description", "python/tatbot_contracts/src")
_ROOT: Path | None = None  # the checkout bootstrap() settled on, once per process


def bootstrap(root: Path | None = None) -> Path:
    """Put every script root on sys.path, once, and return the checkout root.

    ``root`` defaults to the checkout this file lives in. A caller whose
    checkout is chosen at run time (TATBOT_REPO, say) passes its own, so the
    script modules come from the same tree as everything else.

    The one path line an entry point needs, in place of per-file
    `sys.path.insert(0, ...)` arithmetic:

        sys.path.insert(0, str(Path(__file__).resolve().parents[N] / "scripts/lib"))
        from tatbot_paths import bootstrap  # noqa: E402
        REPO = bootstrap()

    Libraries never call this; the process that imports them already did (an
    entry script, the `tatbot` CLI, or scripts/tests/conftest.py). The roots
    settle once per process: a later call without ``root`` is a no-op that
    returns the root already chosen, so an entry script imported as a library
    (vision_capture by another tool, say) cannot re-front its own checkout over
    the one the process picked. An explicit ``root`` always wins and re-fronts.
    """
    global _ROOT
    if root is None and _ROOT is not None:
        return _ROOT
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[2]
    for sub in reversed(SCRIPT_ROOTS):
        entry = str(root / sub)
        if entry in sys.path:
            sys.path.remove(entry)
        sys.path.insert(0, entry)
    _ROOT = root
    return root


class PathConfigError(RuntimeError):
    """A required root is missing or invalid; message says how to supply it."""


def _xdg(env: str, fallback: str) -> Path:
    base = os.environ.get(env, "").strip()
    return Path(base) if base else Path.home() / fallback


def repo_root() -> Path:
    """The checkout this file lives in, or TATBOT_REPO when set."""
    env = os.environ.get("TATBOT_REPO")
    if env:
        try:
            p = Path(env).expanduser().resolve()
        except (OSError, RuntimeError) as exc:
            raise PathConfigError(f"TATBOT_REPO={env} cannot be resolved: {exc}") from exc
        if not (p / "config").is_dir():
            raise PathConfigError(
                f"TATBOT_REPO={env} is not a tatbot checkout (no config/ inside)")
        return p
    return Path(__file__).resolve().parents[2]


def state_root() -> Path:
    """Default writable state root (XDG state dir); created on demand."""
    return _xdg("XDG_STATE_HOME", ".local/state") / "tatbot"


def log_root(configured: str | None = None) -> Path:
    """Run-log root: TATBOT_LOG_ROOT > configured (runlog config) > XDG state.

    `configured` is the value the caller read from its config layers
    (config/runlog.json, then ~/.config/tatbot/runlog.json) — the private rig
    sets "~/tatbot-logs" there. A clean public clone lands in XDG state.
    """
    env = os.environ.get("TATBOT_LOG_ROOT")
    if env:
        return Path(env).expanduser()
    if configured:
        return Path(configured).expanduser()
    return state_root() / "logs"
