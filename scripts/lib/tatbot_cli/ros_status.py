"""Shared read-only ROS owner transport, stack status probes, fitted-palette and supply helpers.

Stdlib only, so `rig_check.py`, `rig_power.py` and other read-only Python
helpers share one implementation without depending on the CLI dispatcher.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from pathlib import Path

from tatbot_cli import nodes as fleet

REPO = Path(__file__).resolve().parents[3]

EXIT_USAGE, EXIT_GATE, EXIT_WRONG_NODE, EXIT_UNREACHABLE, EXIT_BUSY = 2, 3, 4, 5, 6
UNITS = ("tatbot-ros-router.service", "tatbot-ros.service")
PRODUCTION_ROOT = "~/tatbot-ros"
SIM_RUN = "repo/containers/ros-sim/run.sh"
SIM_ENDPOINT_PORT = 7650


class RosError(Exception):
    """`out`: what a failed step's program printed, for a caller that says why in plainer words."""

    def __init__(self, code: int, message: str, out: str = ""):
        super().__init__(message)
        self.code, self.out = code, out


def _target_local_ssh(node: str, local: bool | None, repo: Path = REPO) -> tuple[bool, str | None]:
    if local is True:
        return True, None
    nmap = fleet.load(repo)
    is_local = (fleet.this_node(nmap) == node) if local is None else False
    return is_local, None if is_local else fleet.ssh_target(nmap, node)


class Target:
    """A node and a workspace root there, and how to run things in it."""

    def __init__(self, node: str, *, root: str = PRODUCTION_ROOT, domain: str = "0", port: str = "7450",
                 lane: int | None = None, local: bool | None = None, repo: Path = REPO):
        self.node, self.domain, self.port, self.lane, self.repo = node, domain, port, lane, repo
        self.container = lane is not None   # a sim lane: its stack runs in containers/ros-sim, not systemd
        self.local, self.ssh = _target_local_ssh(node, local, repo)
        if not self.local and not self.ssh:
            raise RosError(EXIT_WRONG_NODE, f"{node} has no ssh target in config/nodes.json")
        if not root.startswith(("~/", "/")):
            raise RosError(EXIT_USAGE, f"workspace root must be ~/... or absolute, not {root!r}")
        self.root_arg = root
        self.production = root.rstrip("/") == PRODUCTION_ROOT and not self.container
        slug = re.sub(r"[^A-Za-z0-9_-]", "-", root.rstrip("/").rsplit("/", 1)[-1])
        if self.production:
            self.units = UNITS
        elif self.container:   # the lane's one container: its router and stack (run.sh names it so)
            self.units = (f"tatbot-ros-sim-{slug}",)
        else:  # transient units for a lane's root, named after its directory
            self.units = (f"tatbot-ros-lane-{slug}-router.service", f"tatbot-ros-lane-{slug}.service")
        # The root as a remote shell expands it, and as rsync/scp address it.
        self.root = "$HOME/" + root[2:] if root.startswith("~/") else root
        self.root_path = os.path.expanduser(root) if self.local else (root[2:] if root.startswith("~/") else root)
        self.run_sh = f"{self.root}/{SIM_RUN}"

    def dest(self, sub: str = "") -> str:
        path = f"{self.root_path}/{sub}" if sub else self.root_path
        return path if self.local else f"{self.ssh}:{path}"

    def shell(self, script: str, *, tty: bool = False) -> list[str]:
        """`script` where the stack runs: the node's shell, or a sim lane's container (run.sh exec)."""
        if self.container:
            script = f"{self.run_sh} exec {'--tty ' if tty else ''}{self.root} {shlex.quote(script)}"
        return self.host(script, tty=tty)

    def host(self, script: str, *, tty: bool = False) -> list[str]:
        """`script` in the node's own shell, outside any lane container."""
        if self.local:
            return ["bash", "-lc", script]
        # ssh hands the script to the login user's shell (bash on the fleet); env.sh brings ROS.
        return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", *(["-t"] if tty else []), self.ssh, script]

    @property
    def sim_endpoint(self) -> str:
        return f"tcp://127.0.0.1:{SIM_ENDPOINT_PORT + 2 * self.lane}" if self.container else ""

    def in_env(self, command: str) -> str:
        return f"source {self.root}/env.sh && {command}"

    def reachable(self, r) -> None:
        """Before an exec'd ssh: an unreachable node is exit 5, not ssh's 255 or the client's own code."""
        if self.local or r.dry:
            return
        proc = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.ssh, "true"],
                              capture_output=True, text=True)
        if proc.returncode:
            raise RosError(EXIT_UNREACHABLE, f"{self.node} ({self.ssh}) is unreachable: {proc.stderr.strip()[-300:]}")


def owner(role: str, repo: Path = REPO) -> str:
    try:
        return fleet.require_role(fleet.load(repo), role)
    except ValueError as error:
        raise RosError(EXIT_WRONG_NODE, f"config/nodes.json: {error}") from None


def fitted_palette(repo: Path = REPO):
    """Let the native CLI resolve the ROS owner and its fitted tool, including palette overrides."""
    import palette_fit

    try:
        status = subprocess.run([str(repo / "scripts/tatbot"), "--json", "ros", "palette", "status"],
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
        if status.returncode:
            detail = (status.stderr or status.stdout).strip()[-600:]
            raise RosError(status.returncode, detail or f"palette status exited {status.returncode}")
        report = json.loads(status.stdout)
        if report["ok"] is not True:
            raise RosError(EXIT_GATE, report.get("message") or "palette status refused")
        revision = report["palette"]["revision"]
        if not isinstance(revision, str) or not revision:
            raise ValueError("missing palette revision")
        return palette_fit.spec(repo, revision)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
        raise RosError(EXIT_UNREACHABLE, f"cannot read fitted palette: {error}") from error


def supply_argv(args: list[str], repo: Path = REPO, *, owner_fn=None) -> list[str]:
    """Command line to run the DP100 client installed alongside the machine relay."""
    import palette_fit

    try:
        role = palette_fit.carrying(repo, "machine").relay.role
    except FileNotFoundError as exc:
        raise RosError(EXIT_GATE, f"missing palette geometry: {exc.filename}") from exc
    node = owner(role, repo=repo) if owner_fn is None else owner_fn(role)
    return Target(node, repo=repo).host(f"~/tatbot-machine-relay/tatbot-relay supply {shlex.join(args)}")
