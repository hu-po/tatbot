#!/usr/bin/env python3
"""Backend of `tatbot ros <verb>` (scripts/lib/tatbot_cli/verbs/ros.py). Stdlib only.

It runs on any node. A verb that acts on the stack resolves the node owning the `ros` role in
config/nodes.json and runs there over ssh inside the workspace root (~/tatbot-ros; never that node's
own git checkout), or locally on the owner. `--dry-run` prints every command and runs nothing.

Overrides for a parallel workspace (a lane, the integration run), all environment:
  TATBOT_ROS_ROOT    the workspace root on the ros node (default ~/tatbot-ros)
  TATBOT_ROS_DOMAIN  ROS_DOMAIN_ID written into its env.sh (default 0)
  TATBOT_ROS_PORT    its rmw_zenohd port on 127.0.0.1 (default 7450)
  TATBOT_ROS_NODE    another host for the stack than the `ros` role's owner; every verb, `deploy` included,
                     acts on it
  TATBOT_ROS_LANE    a sim lane, 0-39 (`up --hardware sim` requires it): the stack runs on the `ros-sim`
                     role's owner, never the `ros` node, in a container (containers/ros-sim/run.sh) rooted at
                     ~/tatbot-ros-sim/<lane>, ROS_DOMAIN_ID 60 + lane, router port 7460 + lane, sim server
                     7650 + 2 lane (machine relay + 1); TATBOT_ROS_NODE may name only that owner
Every verb acts on that root. The installed units run ~/tatbot-ros; `up`/`down`/`status` on any other
root use transient units named after it (tatbot-ros-lane-<dir>[-router], systemd-run, same limits), and a
sim lane's its container: every remote command runs inside it (a one-off one while the lane is down).

Exit codes: 0 ok, 2 usage, 3 gate refused, 4 no ros node in config/nodes.json, 5 the node is unreachable,
6 busy (a calibration step or an arm run is in flight on the ros node, a sim lane is held, CI runs on its node, or
--wait timed out while running), else the remote command's own code. The LOGGED verbs write a `ros-cli` run log
here, as do a draw's child and a turn's take or release.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "lib"))
import palette_fit  # noqa: E402

from tatbot_cli import calib_due, rig_turn  # noqa: E402
from tatbot_cli import nodes as fleet  # noqa: E402
from tatbot_cli.arguments import decimal_token, positive_count  # noqa: E402
from tatbot_cli.stack import STACK_YAML, drawing_arm, stack_defaults  # noqa: E402

EXIT_USAGE, EXIT_GATE, EXIT_WRONG_NODE, EXIT_UNREACHABLE, EXIT_BUSY = 2, 3, 4, 5, 6
VIEWER_RESET_S = 10.0   # a draw waits this long at most for the viewer (`viewer_live`)
DRAW_SWAPPED = 10   # `client draw` stopped at a cartridge swap, the new cartridge in (tatbot_session.client.EXIT_SWAPPED)
# AGENTS.md marks repo/ as a checkout for scripts/lib/tatbot_runlog.py, which then reads config/runlog.json
# (log_root ~/tatbot-logs); without it every run on the ros node lands in ~/.local/state/tatbot/logs.
# rust/visiond/config: the D405 registry, which the calibration reads to find its arm's wrist camera
# python/tatbot_ultrasound: the probe's client, which the ultrasound node imports from the repo it runs from
DEPLOY_DIRS = ("ros", "config", "urdf", "scripts", "python/tatbot_contracts", "python/tatbot_ultrasound",
               "rust/visiond/config", "AGENTS.md")
UNITS = ("tatbot-ros-router.service", "tatbot-ros.service")
# The light service (scripts/lib/tatbot_light_service.py), from the installed root: deploy restarts it, and
# neither up nor down touches it.
LIGHT_UNIT = "tatbot-light.service"
RELAY_UNIT = "tatbot-estop-relay.service"
PROBE_UNIT = "tatbot-probe-relay.service"   # the same relay script as its own instance: never the e-stop's
MACHINE_UNIT = "tatbot-machine-relay.service"   # and the tattoo machine's switch, its own instance again
KEYS_UNIT = "tatbot-keys-relay.service"   # the station keyboard's drawing keys, on the station node
REGISTRATIONS = Path("~/tatbot-logs/vision").expanduser()
UDP_PORT = 7640  # stack.yaml estop.udp_port
PROBE_PORT = 7641  # stack.yaml probe.udp_port
UDEV_RULE = "config/udev/99-tatbot-estop.rules"  # /dev/tatbot-estop, wherever a Pico is read
PRODUCTION_ROOT = "~/tatbot-ros"
# Sim lanes (ros-sim role): roots, ROS domains, router and sim-server ports per lane, and the container runtime.
SIM_ROLE, SIM_ROOT, SIM_LANES = "ros-sim", "~/tatbot-ros-sim", 40
SIM_DOMAIN, SIM_ROUTER_PORT, SIM_ENDPOINT_PORT = 60, 7460, 7650
SIM_RUN = "repo/containers/ros-sim/run.sh"   # in the lane root, as deploy syncs it
SIM_DEPLOY_DIRS = ("containers/ros-sim",)
# The deploy's rsync into repo/. --checksum --no-times: a file is sent only when its content differs, and lands
# with the transfer's time, newer than any build of what it replaced, so the build cannot skip it (a rollback's
# older file left Touch.action's MODE_VIEW out of the generated Python, 2026-10-22). Copying this checkout's times
# and touching the sent files on the node after them made each one differ by time alone at the next deploy, which
# re-sent it and rebuilt every package, tatbot_interfaces among them, so each deploy landed and stopped the stack
# (2026-11-08).
SYNC = ("rsync", "-a", "--no-times", "--checksum", "--delete", "--delete-excluded", "--prune-empty-dirs",
        "--itemize-changes")


class VerbError(Exception):
    """`out`: what a failed step's program printed, for a caller that says why in plainer words."""
    def __init__(self, code: int, message: str, out: str = ""):
        super().__init__(message)
        self.code, self.out = code, out


def _target_local_ssh(node: str, local: bool | None) -> tuple[bool, str | None]:
    if local is True:
        return True, None
    nmap = fleet.load(REPO)
    is_local = (fleet.this_node(nmap) == node) if local is None else False
    return is_local, None if is_local else fleet.ssh_target(nmap, node)


class Target:
    """A node and a workspace root there, and how to run things in it."""

    def __init__(self, node: str, *, root: str = "~/tatbot-ros", domain: str = "0", port: str = "7450",
                 lane: int | None = None, local: bool | None = None):
        self.node, self.domain, self.port, self.lane = node, domain, port, lane
        self.container = lane is not None   # a sim lane: its stack runs in containers/ros-sim, not systemd
        self.local, self.ssh = _target_local_ssh(node, local)
        if not self.local and not self.ssh:
            raise VerbError(EXIT_WRONG_NODE, f"{node} has no ssh target in config/nodes.json")
        if not root.startswith(("~/", "/")):
            raise VerbError(EXIT_USAGE, f"workspace root must be ~/... or absolute, not {root!r}")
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

    def reachable(self, r: "Runner") -> None:
        """Before an exec'd ssh: an unreachable node is exit 5, not ssh's 255 or the client's own code."""
        if self.local or r.dry:
            return
        proc = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.ssh, "true"],
                              capture_output=True, text=True)
        if proc.returncode:
            raise VerbError(EXIT_UNREACHABLE, f"{self.node} ({self.ssh}) is unreachable: {proc.stderr.strip()[-300:]}")


def owner(role: str) -> str:
    try:
        return fleet.require_role(fleet.load(REPO), role)
    except ValueError as error:
        raise VerbError(EXIT_WRONG_NODE, f"config/nodes.json: {error}") from None


def home_relative(path: str) -> str:
    """A path under this node's HOME as `~/...` (the shell expanded the ~ in TATBOT_ROS_ROOT=~/x)."""
    home = os.path.expanduser("~")
    return "~/" + path[len(home) + 1:] if path.startswith(home + "/") else path


def sim_lane(hardware: str | None = None) -> int | None:
    """TATBOT_ROS_LANE; None for the `ros` node's stack. `--hardware sim` requires it: every later verb (draw,
    status, down) follows the variable, and without it would act on the ros node's live stack."""
    text = os.environ.get("TATBOT_ROS_LANE", "")
    if not text:
        if hardware == "sim":
            raise VerbError(EXIT_USAGE, f"--hardware sim needs TATBOT_ROS_LANE=<0-{SIM_LANES - 1}> exported: draw, "
                                        "status and down follow it, and without it act on the ros node's live stack")
        return None
    if not text.isdigit() or int(text) >= SIM_LANES:
        raise VerbError(EXIT_USAGE, f"TATBOT_ROS_LANE={text!r}: a sim lane is 0-{SIM_LANES - 1}")
    if hardware not in (None, "sim"):
        raise VerbError(EXIT_USAGE, f"TATBOT_ROS_LANE selects a sim lane, which runs hardware sim only, not {hardware}")
    return int(text)


def sim_target(lane: int) -> Target:
    """A sim lane on the `ros-sim` role's owner, which never falls back to the `ros` node."""
    node = owner(SIM_ROLE)
    if node == owner("ros"):   # 2026-10-18: no sim lanes beside the live stack, whatever nodes.json says
        raise VerbError(EXIT_WRONG_NODE, f"{node} holds both {SIM_ROLE} and ros: a sim lane never runs on the ros node")
    named = os.environ.get("TATBOT_ROS_NODE")
    if named and named != node:
        raise VerbError(EXIT_WRONG_NODE, f"a sim lane runs on the {SIM_ROLE} owner ({node}), not {named}")
    return Target(node, root=home_relative(os.environ.get("TATBOT_ROS_ROOT", f"{SIM_ROOT}/{lane}")),
                  domain=str(SIM_DOMAIN + lane), port=str(SIM_ROUTER_PORT + lane), lane=lane)


def ros_target() -> Target:
    """The stack's node and root: the `ros` role's owner (or TATBOT_ROS_NODE), or TATBOT_ROS_LANE's sim lane."""
    lane = sim_lane()
    if lane is not None:
        return sim_target(lane)
    return Target(os.environ.get("TATBOT_ROS_NODE") or owner("ros"),
                  root=home_relative(os.environ.get("TATBOT_ROS_ROOT", "~/tatbot-ros")),
                  domain=os.environ.get("TATBOT_ROS_DOMAIN", "0"), port=os.environ.get("TATBOT_ROS_PORT", "7450"))


# --- running ------------------------------------------------------------------------------------
class Runner:
    """Prints each step; runs it unless dry; tees output into the run log's console.log."""

    def __init__(self, dry: bool, run=None):
        self.dry, self.run = dry, run

    def say(self, text: str) -> None:
        print(text, flush=True)
        if self.run is not None:
            with open(self.run.dir / "console.log", "a") as fh:
                fh.write(text + "\n")

    def step(self, label: str, argv: list[str], *, capture: bool = False, stdin: str | None = None) -> tuple[int, str]:
        """Keep the child's diagnostics and exit code. A failed input write alone also fails the step."""
        self.say(f"[{label}] {shlex.join(argv)}")
        if self.dry:
            return 0, ""
        started = time.monotonic()
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL)
        lines = []
        incomplete_input = False
        if stdin is not None:
            try:
                with proc.stdin:
                    proc.stdin.write(stdin)
            except BrokenPipeError:
                incomplete_input = True
        for line in proc.stdout:
            lines.append(line)
            if not capture:
                self.say(line.rstrip("\n"))
        child_code = proc.wait()
        code = child_code or int(incomplete_input)
        if self.run is not None:
            self.run.event("step", label=label, exit_code=code, duration_s=round(time.monotonic() - started, 2))
        if code == 255 and argv[0] in ("ssh", "rsync", "scp"):
            raise VerbError(EXIT_UNREACHABLE, f"{label}: {argv[0]} could not reach the node (exit 255)")
        if incomplete_input and not child_code:
            raise VerbError(code, f"{label}: child closed stdin before the input could be written")
        if code:
            raise VerbError(code, f"{label} failed (exit {code})", "".join(lines))
        return code, "".join(lines)


def with_runlog(verb: str, dry: bool, body) -> int:
    """Run `body(runner)` inside a `ros-cli` run (not for a dry run)."""
    run = None
    if not dry:
        try:
            import tatbot_runlog
            run = tatbot_runlog.init("ros-cli", attach_logging=False, meta={"verb": verb, "backend_argv": sys.argv[1:]})
        except Exception as error:
            print(f"tatbot ros: run log unavailable: {error}", file=sys.stderr)
    runner = Runner(dry, run)
    code = 1  # an unexpected exception is a failed run
    try:
        code = body(runner) or 0   # a verb's own code: `calib` exits 3 when its candidate is not adopted
    except VerbError as error:
        runner.say(f"tatbot ros {verb}: {error}")
        code = error.code
    except KeyboardInterrupt:
        code = 130
    finally:
        if run is not None:
            run.finalize(code)
            print(tatbot_runlog.banner("end", run.run_id, f"exit={code} log={run.dir}"), file=sys.stderr, flush=True)
    return code


# --- deploy -------------------------------------------------------------------------------------
def tracked_files(dirs: tuple = DEPLOY_DIRS) -> list[str]:
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--", *dirs], check=True,
                         capture_output=True).stdout.decode()
    return sorted(f for f in out.split("\0") if f and (REPO / f).is_file())


def rsync_filter(files: list[str]) -> str:
    """Include exactly `files` (and their directories), exclude everything else."""
    dirs: set[str] = set()
    for f in files:
        parts = f.split("/")[:-1]
        dirs.update("/".join(parts[:i]) for i in range(1, len(parts) + 1))
    return "".join(f"+ /{d}/\n" for d in sorted(dirs)) + "".join(f"+ /{f}\n" for f in files) + "- *\n"


def revision(dirs: tuple = DEPLOY_DIRS) -> str:
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", *dirs],
                           capture_output=True, text=True).stdout.strip()
    return f"{sha or 'unknown'}\ndirty={int(bool(dirty))}\n"


def env_sh(t: Target) -> str:
    template = (REPO / "ros/tatbot_bringup/scripts/env.sh.in").read_text()
    return template.replace("@ROOT@", t.root).replace("@DOMAIN@", t.domain).replace("@PORT@", t.port)


def changed_packages(itemized: str) -> set[str]:
    """Packages under ros/ whose files rsync changed or deleted (`--itemize-changes` lines)."""
    packages = set()
    for line in itemized.splitlines():
        path = line.split(" ", 1)[1].strip() if " " in line else ""
        if "__pycache__" in path or ".pytest_cache" in path:
            continue   # a test run's byproduct, deleted by --delete-excluded: nothing to build
        if path.startswith("ros/") and path.count("/") >= 2 and not line.startswith(".d"):
            packages.add(path.split("/")[1])
    return packages


def buildable(packages: set[str], r: Runner) -> set[str]:
    """The changed packages colcon can build: a COLCON_IGNOREd one (the relay) builds nothing, and a
    removed one leaves its install behind until `deploy --clean`."""
    out = set()
    for name in packages:
        path = REPO / "ros" / name
        if (path / "COLCON_IGNORE").exists():
            continue
        if (path / "package.xml").is_file():
            out.add(name)
        else:
            r.say(f"# {name} is gone from ros/: its build and install stay until `tatbot ros deploy --clean`")
    return out


def colcon(t: Target, packages: str) -> str:
    """The build command, ROS sourced: on the node, or in a sim lane's image (no arm SDK)."""
    if t.container:
        return f"{t.run_sh} build {t.root} {packages}".rstrip()
    return (f"source /opt/ros/jazzy/setup.bash && cd {t.root} && colcon build --base-paths repo/ros --build-base build --install-base install "
            f"--symlink-install {packages}--event-handlers console_direct- "
            f"--cmake-args -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_BASE_DIR={t.root}/deps")


# The Rerun bridge's SDK: the fleet pin, and the newest pyarrow that still takes numpy 1 (26+ needs numpy 2).
RERUN_SDK = {"rerun": "0.36.0", "pyarrow": "25.0.1"}


def rerun_sdk(t: Target) -> str:
    """Install the Rerun bridge's SDK, isolated in <root>/rerun-sdk, unless the pinned versions already import there.

    `--no-deps --target`, never the user or system site: rerun-sdk asks for numpy 2, which there would shadow the apt
    numpy 1.26 that the stack's typesupport and scipy are built against; it runs on the apt numpy, attrs, Pillow and
    psutil. stack.launch.py puts the directory on the bridge's PYTHONPATH alone. Offline the deploy goes on and says
    loudly that the bridge will not start (display only)."""
    sdk = f"{t.root}/rerun-sdk"
    pins = " ".join(f"{name.replace('rerun', 'rerun-sdk')}=={version}" for name, version in RERUN_SDK.items())
    want = ", ".join(f"'{version}'" for version in RERUN_SDK.values())
    check = (f'PYTHONPATH="{sdk}:{sdk}/rerun_sdk" /usr/bin/python3 -c "import pyarrow, rerun; '
             f'assert (rerun.__version__, pyarrow.__version__) == ({want})"')
    return (f'{{ {check} 2>/dev/null && echo "rerun-sdk: present in {sdk}"; }} || {{ rm -rf "{sdk}" && /usr/bin/python3 '
            f'-m pip install --quiet --no-deps --retries 1 --timeout 20 --target "{sdk}" {pins} && {check} && echo '
            f'"rerun-sdk: installed in {sdk}"; }} || echo "WARNING: rerun-sdk is not installed in {sdk} (offline?): the '
            f'Rerun bridge will not start until a deploy installs it"')


# The stack's OpenCV: the fleet pin (page tracking and the tests), over the distribution's 4.6, whose
# marker decoder reads about half as many small or faint markers in the same frames.
OPENCV = "5.0.0.93"


def opencv(t: Target) -> str:
    """Install the stack's OpenCV, isolated in <root>/opencv, unless the pinned version already imports there.

    `--no-deps --target`, as the Rerun SDK is: the wheel asks for numpy 2 and runs on the apt numpy 1.26 that the
    typesupport and scipy are built against. env.sh puts the directory ahead of the system site for every stack
    process, so one decoder reads every camera. Offline the deploy goes on, the stack runs on the distribution's
    OpenCV, and the deploy says so."""
    sdk = f"{t.root}/opencv"
    version = OPENCV.rsplit(".", 1)[0]
    check = f'PYTHONPATH="{sdk}" /usr/bin/python3 -c "import cv2; assert cv2.__version__ == \'{version}\'"'
    return (f'{{ {check} 2>/dev/null && echo "opencv: {version} present in {sdk}"; }} || {{ rm -rf "{sdk}" && /usr/bin/python3 '
            f'-m pip install --quiet --no-deps --retries 1 --timeout 20 --target "{sdk}" opencv-python-headless=={OPENCV} '
            f'&& {check} && echo "opencv: {version} installed in {sdk}"; }} || echo "WARNING: OpenCV {version} is not '
            f'installed in {sdk} (offline?): the stack reads markers with the distribution\'s older OpenCV until a '
            f'deploy installs it"')


# Native AprilTag 3 accelerator for wrist constellation decode (falls back to OpenCV ArUco when absent).
APRILTAG = "1.0.4.post11"


def apriltag_sdk(t: Target) -> str:
    """Install `pupil-apriltags` isolated in <root>/apriltag (`--no-deps --target`, never shadowing apt numpy 1.26)."""
    sdk = f"{t.root}/apriltag"
    check = f'PYTHONPATH="{sdk}" /usr/bin/python3 -c "from pupil_apriltags import Detector; Detector(families=\'tag36h11\')"'
    return (f'{{ {check} 2>/dev/null && echo "apriltag: {APRILTAG} present in {sdk}"; }} || {{ rm -rf "{sdk}" && '
            f'/usr/bin/python3 -m pip install --quiet --no-deps --retries 1 --timeout 60 --target "{sdk}" '
            f'pupil-apriltags=={APRILTAG} && {check} && echo "apriltag: {APRILTAG} installed in {sdk}"; }} || '
            f'echo "WARNING: pupil-apriltags {APRILTAG} is not installed in {sdk} (offline?): wrist decode falls '
            f'back to OpenCV ArUco until a deploy installs it"')


def install_python_sdks(t: Target, r: Runner) -> None:
    if not t.container:   # a sim lane's image carries its own OpenCV
        r.step("opencv", t.shell(opencv(t)))
        r.step("apriltag", t.shell(apriltag_sdk(t)))
    if t.production:   # a lane's stack runs without the bridge unless `up --rerun`, which then needs its own install
        r.step("rerun-sdk", t.shell(rerun_sdk(t)))


def deploy_target(ns) -> tuple[Target, tuple]:
    """Where a deploy goes, and the tracked directories it syncs: a sim lane's also gets its container's."""
    t = ros_target()
    if not t.container:
        return t, DEPLOY_DIRS
    if ns.units:
        raise VerbError(EXIT_USAGE, "a sim lane runs in its container: it has no units to install")
    return t, DEPLOY_DIRS + SIM_DEPLOY_DIRS


def _sync_tracked(t: Target, dirs: tuple, r: Runner) -> str:
    """Rsync tracked files under `dirs` into `t`'s repo/, preserving site-owned palette_load.yaml; returns itemized lines."""
    # The owner's palette declarations (tatbot ros palette load) stay where they are; a first deploy gets this
    # checkout's.
    sync = [*SYNC, "--filter=P /config/palette_load.yaml", "--exclude=/config/palette_load.yaml"]
    if r.dry:  # a dry run starts no process and writes no file: not even git or the filter file
        r.say(f"# the tracked files under {', '.join(dirs)} (git ls-files), as an rsync include filter")
        r.step("sync", [*sync, "--filter=merge <tracked-files filter>", f"{REPO}/", t.dest("repo/")])
        return ""
    files = tracked_files(dirs)
    with tempfile.NamedTemporaryFile("w", suffix=".rsync-filter", delete=False) as fh:
        fh.write(rsync_filter(files))
    try:
        r.say(f"# {len(files)} tracked files under {', '.join(dirs)}")
        _, itemized = r.step("sync", [*sync, f"--filter=merge {fh.name}", f"{REPO}/", t.dest("repo/")], capture=True)
        return itemized
    finally:
        os.unlink(fh.name)


def deploy(ns, r: Runner) -> None:
    t, dirs = deploy_target(ns)
    started = time.monotonic()
    lane = f", sim lane {t.lane}, built in containers/ros-sim" if t.container else ""
    r.say(f"# deploy {REPO} -> {t.node}:{t.root_arg} (domain {t.domain}, router port {t.port}){lane}")
    r.step("dirs", t.host(f"mkdir -p {t.root}/repo/config {t.root}/calib {t.root}/inbox {t.root}/deps"))
    itemized = _sync_tracked(t, dirs, r)
    changed = buildable(changed_packages(itemized), r)
    r.say(f"# changed: {len([ln for ln in itemized.splitlines() if ln.strip()])} paths; ros packages: "
          f"{', '.join(sorted(changed)) or 'none'}" if not r.dry else "# changed: (from rsync --itemize-changes)")
    # Recorded on the node before anything else can fail or be skipped (--no-build, Ctrl-C): the build
    # step builds these plus whatever an earlier deploy left, and clears the file only on success.
    if changed or r.dry:
        r.step("pending", t.host(f"printf '%s\\n' {' '.join(sorted(changed)) or '<changed packages>'} "
                                 f">> {t.root}/.build-pending"))
    r.step("palette load", ["rsync", "-a", "--ignore-existing", str(REPO / "config/palette_load.yaml"),
                            t.dest("repo/config/palette_load.yaml")])
    registrations = sorted(REGISTRATIONS.glob("arm-registration-*-current.json"))
    if registrations:
        # --update: a registration adopted since on the ros node (a setup run from another node keeps its copy
        # there, 2026-10-12 from the station agent's node) is newer than this node's and stays; this node's replaces only older ones
        r.step("calib", ["rsync", "-a", "--update", *map(str, registrations), t.dest("calib/")])
    else:
        r.say(f"# no adopted registrations in {REGISTRATIONS}: each arm hangs at its nominal URDF mount")
    rev = "<git rev-parse HEAD> dirty=<0|1>" if r.dry else revision(dirs)
    r.say(f"# REVISION {' '.join(rev.split())}; env.sh from env.sh.in (domain {t.domain}, port {t.port}), on stdin")
    r.step("revision", t.host(f"cat > {t.root}/repo/REVISION"), stdin=rev)
    r.step("env", t.host(f"cat > {t.root}/env.sh"), stdin=env_sh(t))
    install_python_sdks(t, r)
    if not ns.no_build:
        build(t, r, ns, changed)
    elif not r.dry:
        r.say(f"# --no-build: {t.root_arg}/.build-pending keeps the synced packages for the next deploy")
    if ns.units:
        install_units(t, r)
    restart_light(t, r)
    r.say(f"# deployed {rev.splitlines()[0][:12]} to {t.node}:{t.root_arg} in {time.monotonic() - started:.1f} s")
    note_running_stack(t, r)


def build(t: Target, r: Runner, ns, changed: set) -> None:
    """colcon, after the sync: every package on the first build or with --clean, else the packages rsync changed
    plus any an earlier deploy left in .build-pending, and those above them."""
    if ns.clean:
        stop_for_rebuild(t, r, "a clean build deletes the install the stack runs from")
        r.step("clean", t.host(f"rm -rf {t.root}/build {t.root}/install {t.root}/log"))
    if r.dry:
        r.say("# build: every package on the first build or with --clean, else the packages rsync changed "
              "and those above them (--packages-above); none when no ros/ file changed. A running stack is landed "
              "and stopped first when the build includes tatbot_interfaces or is clean (stop_for_rebuild)")
        r.step("build", t.host(colcon(t, "")))
        return
    # .build-pending holds every package synced but not yet built (this deploy's and any earlier one's).
    _, probe = r.step("probe", t.host(f"test -f {t.root}/install/setup.bash && echo installed; "
                                      f"cat {t.root}/.build-pending 2>/dev/null; true"), capture=True)
    words = probe.split()
    first = ns.clean or "installed" not in words or "ALL" in words
    changed |= {w for w in words if w != "installed"}
    if not (first or changed):
        r.say("# build: no ros/ package changed; nothing to build")
        return
    if "tatbot_interfaces" in changed or "ALL" in words:
        stop_for_rebuild(t, r, "the build includes tatbot_interfaces, after which no client of this install hears "
                               "the running stack (rmw_zenoh keys topics by type hash)")
    pending = "ALL" if first else " ".join(sorted(changed))
    select = "" if first else f"--packages-above {pending} "
    r.step("build", t.host(f"echo {pending} > {t.root}/.build-pending && "
                           f"{colcon(t, select)} && rm -f {t.root}/.build-pending"))


def stop_for_rebuild(t: Target, r: Runner, why: str) -> None:
    """Land and stop a running stack before a build that would leave this install unable to reach it, while it still
    can: afterwards `up` and `down` could neither land its arms nor see them landed (refuse_unanswered). Refused,
    exit 6, while a calibration step or an arm run is in flight there: deploy never lands an arm out of a goal."""
    if r.dry or subprocess.run(t.shell(stack_up(t)), capture_output=True).returncode != 0:
        return
    ros_busy(t)
    r.say(f"# {why}: landing and stopping the running stack first; `tatbot ros up` (same flags) starts the new build")
    down(argparse.Namespace(router=False, hold=False), r)


def note_running_stack(t: Target, r: Runner) -> None:
    """The running stack loaded its packages when it started: a deployed fix to the session, dips or motion is not
    live until it restarts (10-13: a dip fix deployed under a running stack refused the next draw's first dip)."""
    if not r.dry and subprocess.run(t.shell(stack_up(t)), capture_output=True).returncode == 0:
        r.say("# the stack is running the build it started with: `tatbot ros up` (same flags) loads this one")


def render_unit(t: Target, unit: str) -> str:
    """The shell that writes `unit` from its deployed template, the login user and home filled in."""
    return (f"sed -e \"s|@USER@|$USER|g\" -e \"s|@HOME@|$HOME|g\" {t.root}/repo/ros/tatbot_bringup/systemd/{unit}.in "
            f"| sudo tee /etc/systemd/system/{unit} >/dev/null")


def install_units(t: Target, r: Runner) -> None:
    render = " && ".join(render_unit(t, u) for u in (*UNITS, LIGHT_UNIT))
    r.step("units", t.shell(f"{render} && sudo systemctl daemon-reload && sudo systemctl enable {UNITS[0]} {LIGHT_UNIT} "
                            f"&& systemctl cat {UNITS[1]} | head -3"))
    r.step("udev", t.shell(install_udev(f"{t.root}/repo/{UDEV_RULE}")))
    if not t.production:
        r.say(f"# note: the installed units run {PRODUCTION_ROOT}; up/down on {t.root_arg} use transient units")


def restart_light(t: Target, r: Runner) -> None:
    """Every deploy to the installed root restarts the light service, so it runs what was just synced. A node
    without its unit yet (the first deploy since the service existed) gets it installed and enabled first:
    the session reports facts and drives no lamp, so a stack restarted on this revision with no service would
    leave the wrist cameras' lamp dark. `--units` writes the unit again. Display only: a service that does not
    come up is said here and fails nothing."""
    if not t.production:
        return
    install = f"{render_unit(t, LIGHT_UNIT)} && sudo systemctl daemon-reload && sudo systemctl enable {LIGHT_UNIT}"
    r.step("light", t.shell(f"test -f /etc/systemd/system/{LIGHT_UNIT} || {{ {install}; }}; "
                            f"sudo systemctl restart {LIGHT_UNIT}; sleep 1; "
                            f'echo "{LIGHT_UNIT} $(systemctl is-active {LIGHT_UNIT})"'))


def install_udev(rule: str, subsystem: str = "tty", device: str = "/dev/tatbot-estop",
                 missing: str = "plug the Pico in") -> str:
    """A device's symlink rule, installed and applied: by default the Pico's /dev/tatbot-estop (the node reading
    `--estop serial`, and the estop-relay node)."""
    return (f"sudo install -m 644 {rule} /etc/udev/rules.d/ && sudo udevadm control --reload-rules "
            f"&& sudo udevadm trigger --subsystem-match={subsystem} "
            f"&& (ls -l {device} 2>/dev/null || echo 'no {device} yet: {missing}')")


# --- up / down / status -------------------------------------------------------------------------
def launch_args(ns, palette: palette_fit.Palette) -> list[str]:
    args = []
    for key, value in (("hardware", ns.hardware), ("estop_source", ns.estop), ("page_source", ns.page)):
        if value:
            args.append(f"{key}:={value}")
    args += senders(ns, stack_defaults(), palette)
    if ns.no_touch:
        args.append("touch:=false")
    if ns.rerun:
        args.append("rerun:=true")
    return args


def senders(ns, d: dict, palette: palette_fit.Palette) -> list[str]:
    """The addresses the stack takes frames and keys from: the fitted palette's relay node's for the e-stop, probe and
    machine, and the station's for the keypad, resolved from config/nodes.json unless stated."""
    args = []   # stack.yaml's udp needs the relay too, except on mock hardware (no e-stop reader)
    implied_udp = not ns.estop and d.get("estop") == "udp" and (ns.hardware or d.get("hardware")) != "mock"
    if ns.estop == "udp" or implied_udp:
        args.append(f"estop_relay_addr:={relay_addr(ns, palette, '--estop udp')}")
    elif ns.relay_addr:
        args.append(f"estop_relay_addr:={ns.relay_addr}")
    if ns.probe:   # the probe and machine relays are on the e-stop relay's node: its `lan`
        args += ["probe:=true", f"probe_relay_addr:={relay_addr(ns, palette, '--probe')}"]
    if d.get("machine_switch") == "pi" and not d.get("machine_addr") and palette.relay.machine:
        args.append(f"machine_addr:={relay_addr(ns, palette, 'machine.switch pi')}")
    if d.get("keypad_port", "0") != "0" and not d.get("keypad_from") and (station := role_lan("station")):
        args.append(f"keypad_from:={station}")
    return args


def relay_addr(ns, palette: palette_fit.Palette, what: str) -> str:
    """--relay-addr, else the `lan` of the node the fitted palette's relay plugs into; `what` names the need in the
    refusal."""
    relay = ns.relay_addr or role_lan(palette.relay.role)
    if not relay:
        raise VerbError(EXIT_USAGE, f"{what} needs the relay's address: pass --relay-addr ADDR, or record the "
                                    f"{palette.relay.role} node's `lan` in config/nodes.json ({palette.revision}'s relay)")
    return relay


def effective(ns) -> str:
    """What the stack will run with: the flags given, else stack.yaml."""
    d = stack_defaults()
    return " ".join(f"{k}={v}" for k, v in (("hardware", ns.hardware or d.get("hardware")),
                                            ("estop", ns.estop or d.get("estop")), ("page", ns.page or d.get("page"))))


def role_lan(role: str) -> str | None:
    """The `lan` of the one node holding `role`, or None (no such node, or more than one)."""
    nmap = fleet.load(REPO)
    holders = fleet.nodes_with(nmap, role)
    return nmap[holders[0]].get("lan") if len(holders) == 1 else None


def lane_start(t: Target) -> str:
    """Start a lane root's router and stack as transient system units with the installed units' settings."""
    router, stack = t.units
    run = 'sudo systemd-run --quiet --collect --uid "$USER" --setenv=HOME="$HOME" --unit'
    router_cmd = f'source {t.root}/env.sh && ZENOH_CONFIG_OVERRIDE="$ZENOH_ROUTER_OVERRIDE" exec ros2 run rmw_zenoh_cpp rmw_zenohd'
    stack_cmd = f"source {t.root}/env.sh && exec ros2 launch tatbot_bringup stack.launch.py $TATBOT_ROS_ARGS"
    return (f"sudo systemctl stop {stack} {router} 2>/dev/null; sudo systemctl reset-failed {stack} {router} 2>/dev/null; "
            f"{run} {router} -p Restart=on-failure -p RestartSec=2 /bin/bash -c {shlex.quote(router_cmd)} && "
            f"{run} {stack} -p Requires={router} -p After={router} -p LimitRTPRIO=95 -p LimitMEMLOCK=infinity "
            f"-p KillSignal=SIGINT -p TimeoutStopSec=20 -p EnvironmentFile=-{t.root}/stack.env "
            f"/bin/bash -c {shlex.quote(stack_cmd)}")


# `systemctl is-active` prints "Failed to ..." when systemd itself does not answer (a full system bus):
# that is not "the stack is stopped", so the probes go on and ask the stack.
UNIT_UP = 'case "$(systemctl is-active {unit} 2>&1)" in active|*"Failed to"*) true;; *) false;; esac'
# A sim lane's stack, from inside its container; the bracket keeps pgrep off this probe's own command line.
LANE_UP = "pgrep -f '[s]tack.launch.py' >/dev/null"


def stack_up(t) -> str:
    """A shell test, where the stack runs, that is true while it does: its unit, or a sim lane's launch."""
    return LANE_UP if getattr(t, "container", False) else UNIT_UP.format(unit=t.units[1])


def unit_lines(t) -> str:
    """The status script's `unit:<name>=<state>` lines: the stack's units, and beside the installed ones the
    light service's."""
    if getattr(t, "container", False):
        return f'echo "unit:{t.units[0]}=$({LANE_UP} && echo active || echo inactive)"'
    units = (*t.units, LIGHT_UNIT) if getattr(t, "production", False) else t.units
    return f'for u in {" ".join(units)}; do echo "unit:$u=$(systemctl is-active $u 2>/dev/null)"; done'

# The real-SDK driver holds DRIVER_LOCK from configure until its arm has landed idle, and to its exit while an
# arm is commanded (tatbot_hardware runtime.hpp DriverLock, tatbot_arm.cpp): free = no driver holds an arm.
# lslocks reads it without taking it; no lslocks, or one that fails, is "unknown".
DRIVER_LOCK = "/tmp/tatbot-arm-driver.lock"

LAND_PROBE = r"""
{unit_up} || exit 0
echo "effective=$(sed -n 's/^TATBOT_ROS_EFFECTIVE=//p' {root}/stack.env 2>/dev/null)"
lock=unknown; held=$(lslocks -n -u -o PATH 2>/dev/null) && {{ echo "$held" | grep -qx """ + DRIVER_LOCK + r""" && lock=held || lock=free; }}
echo "driver_lock=$lock"
source {root}/env.sh && echo "client=$(timeout 15 ros2 run tatbot_session client status --json 2>/dev/null | tail -1)"
"""


def _land_cmd(t: Target) -> list[str]:
    return t.shell(t.in_env("timeout 150 ros2 run tatbot_session client land"))


def _probe_arms(t: Target, r: Runner) -> dict:
    """Probe a running stack's effective flags, driver lock, and SafetyState."""
    probe = LAND_PROBE.format(unit_up=stack_up(t), root=t.root)
    if r.dry:
        r.step("arms", t.shell(probe))
        return {}
    _, out = r.step("arms", t.shell(probe), capture=True)
    return parse_status(out, t.node)


def land_before_stop(t: Target, r: Runner, ns) -> list[str]:
    """Land every arm of a running stack before it stops. The controller firmware idles when its driver's
    connection ends, so an arm that has not landed can drop when the stack process exits (README 8).
    Prints each arm's state; `--hold` stops without landing. A landing that fails leaves the stack up.
    Returns the arms whose controller reported an error (those cannot land until the stack restarts)."""
    if ns.hold:
        refuse_hold_in_cap(t, r)
        r.say("# --hold: stopping without landing; an arm that has not landed can drop when its driver exits")
        return []
    report = _probe_arms(t, r)
    if r.dry:
        r.say("# then, when the stack runs hardware other than mock: `client land` for each arm that has "
              "not landed and reports no controller error, before the stop (--hold skips this)")
        return []
    if "effective" not in report:
        return []  # the stack is not running: nothing to land
    safety = (report.get("stack") or {}).get("safety") or {}
    r.say(f"# the stack runs with {report['effective'] or '(stack.yaml defaults)'}")
    hardware = stack_hardware(report["effective"])
    if not safety:
        refuse_unanswered(report, hardware)
        r.say(f"# no SafetyState from the stack (hardware {hardware}, driver lock {report.get('driver_lock')}): "
              "no driver holds an arm, so nothing can drop")
        return []
    mock = hardware == "mock"
    faulted = []
    for arm, row in sorted(safety.items()):
        r.say(f"# {arm}: landed={row.get('landed')} latched={row.get('latched')} ({row.get('latch_reason')}) "
              f"estop_ok={row.get('estop_ok')} controller_error={row.get('controller_error')}")
        if mock or row.get("landed"):
            continue
        if row.get("controller_error"):
            refuse_hold_in_cap(t, r, arm)   # a restart would release this arm before it could land
            r.say(f"# {arm}: the controller reports an error and refuses to land; it lands after the restart")
            faulted.append(arm)
            continue
        try:
            r.step(f"land {arm}", _land_cmd(t))
        except VerbError as error:
            if error.code == EXIT_UNREACHABLE:
                raise
            raise VerbError(1, f"{arm} did not land ({error}); the stack is still up and holding. Release the "
                               f"e-stop and run `tatbot ros decide land`, or stop without landing: --hold") from None
    return faulted


def stack_hardware(effective: str) -> str:
    """The hardware a running stack drives, from its stack.env TATBOT_ROS_EFFECTIVE; stack.yaml's when that line is
    absent (the stack then runs stack.yaml's defaults). '' when the line names none."""
    if not effective:
        return stack_defaults().get("hardware") or ""
    return next((item.partition("=")[2] for item in effective.split() if item.startswith("hardware=")), "")


SIMULATED_HARDWARE = ("mock", "fake", "sim")   # stacks that drive no arm


def refuse_unanswered(report: dict, hardware: str) -> None:
    """A running stack none of whose arms answered can neither be landed nor be seen landed, and an arm that has not
    landed can drop when its driver exits (README 8): refused, exit 3, while a driver may hold an arm, i.e. on
    hardware that drives one with DRIVER_LOCK held or unreadable. A stack whose arm never came up (its spawner
    timed out, 10-18 03:00) holds no lock and restarts as before. The causes: a session that hung while its driver
    holds the arm, or a client deaf to the stack after its message types changed under it (rmw_zenoh keys topics by
    type hash; deploy now lands and stops a stack before rebuilding them, stop_for_rebuild)."""
    if hardware in SIMULATED_HARDWARE or report.get("driver_lock") == "free":
        return
    why = str((report.get("stack") or {}).get("error") or "no SafetyState")[:200]
    raise VerbError(EXIT_GATE, f"the stack is running (hardware {hardware or 'unknown'}, driver lock "
                               f"{report.get('driver_lock') or 'unknown'}) but no arm answered ({why}), so none can "
                               "be landed, or seen landed, before it stops; an arm that has not landed can drop when "
                               "its driver exits. Either its session hung while the driver holds the arm, or this "
                               "install's message types no longer match the running stack's. Look at the arm: once "
                               "it is at rest (or you accept the drop), `tatbot ros down --hold`, then go on (`tatbot "
                               "ros up` with the same flags, or the command that refused)")


def land_after_fault(t: Target, r: Runner, arm: str) -> None:
    """An arm whose controller reported an error before a restart: the restarted driver's configure cleared it
    and holds the arm where it lies, so land it now. The session first withdraws a pen that may be in the page
    along its own axis (README 8); on 2026-10-06 the controller dropped 49 s into a stroke and the 3RL's needles
    stayed in a half-skin until the operator came. The e-stop held down refuses both."""
    r.say(f"# {arm}: its controller reported an error before the restart: withdrawing the pen and landing it")
    r.step("ready", t.shell(ready_wait(t.root, arm, False)))
    r.step(f"land {arm}", _land_cmd(t))


def recover_controller(t: Target, r: Runner, arm: str) -> None:
    """After a draw that failed: an arm whose controller dropped cannot be moved by the stack that lost it (the SDK
    expects its process to end after one exception), so restart the stack and land it (land_after_fault)."""
    if r.dry:
        r.say(f"# a draw that ends with {arm}'s controller reporting an error restarts the stack and lands {arm}, "
              "the pen withdrawn first")
        return
    row = ((_probe_arms(t, r).get("stack") or {}).get("safety") or {}).get(arm) or {}
    if not row.get("controller_error"):
        return
    r.say(f"# {arm}: the controller dropped during the run; restarting the stack to withdraw the pen and land it")
    faulted = land_before_stop(t, r, argparse.Namespace(hold=False))   # the other arms land; this one cannot
    if not faulted:
        return
    restart(t, r)
    for each in faulted:
        land_after_fault(t, r, each)


def refuse_hold_in_cap(t: Target, r: Runner, arm: str | None = None) -> None:
    """An arm that has not landed sags when its driver exits: 9 mm down and 6.7 mm aside at the palette on
    2026-10-05, with the nozzle in a cap. The session's in-cap marker names that state; stopping unlanded is
    refused (exit 3) while it stands."""
    pattern = f"in-cap-{shlex.quote(arm)}.json" if arm else "in-cap-*.json"
    _, out = r.step("in-cap", t.shell(f"ls $HOME/.local/state/tatbot/{pattern} 2>/dev/null || true"), capture=True)
    if out.strip() and not r.dry:
        raise VerbError(EXIT_GATE, "a tool may be in a palette cap (" + out.strip().replace("\n", ", ") + "): "
                        "stopping without landing would drop it into the cap. Withdraw it first: resume the run "
                        "(tatbot ros draw <program> --resume <run>), whose next draw withdraws before anything, or, when "
                        "the stack cannot withdraw it, lift it out by hand and remove the marker once clear")


def refuse_restart_under_run(t: Target, r: Runner) -> None:
    """`up` restarts no stack under a run: refused, exit 6 (ros_busy), while the stack is up and a calibration step
    or an arm run is in flight on its node. The restart lands the arm first, and the session lands it out of whatever
    goal runs: a calibration touch (2026-11-14) and a queued hover in mid-stroke (2026-12-14) ended so, each another
    session's. A stack that is down starts whatever is left running on the node, since a start ends no goal: that
    is the way past a run that is stuck, its stack stopped on purpose with `tatbot ros down`."""
    if r.dry:
        r.say(f"# then refuse (exit 6) while the stack is up and its node runs {BUSY_WITH}")
        return
    if subprocess.run(t.shell(stack_up(t)), capture_output=True).returncode == 0:
        ros_busy(t, stuck=". A restart would land the arm out of it, so `up` refuses; a run that is stuck is "
                          "stopped with `tatbot ros down`, and `tatbot ros up` then starts the stack")


# What a start is refused with while a stop is in; the kiosk asks for its release on these words (tatbot_mcp backend.py
# STOP_PRESSED, BUTTON_PRESSED).
STOP_PRESSED = "the emergency stop on the arm's control box is pressed: twist the red button out, then start again"
BUTTON_PRESSED = "the palette's emergency stop button is pressed: release it, then start again"
BUTTON_SILENT = "the palette's emergency stop button does not answer: check that the palette's computer is on and connected"
ARM_STOP = Path(__file__).with_name("arm_stop.py")


def _read_stops(t: Target, r: Runner, relay: str = "") -> dict:
    """What _ask_stops finds, with the stack stopped first when it must be. A landed arm's driver has closed its session,
    so no state shows a stop pressed since, and its controller is the driver's to clear: whether the button is still
    in cannot be told beside it. The landed arm is at rest, and a start restarts the stack."""
    said = _ask_stops(t, r, relay)
    if said.get("stop") != "driven":
        return said
    safety = (_probe_arms(t, r).get("stack") or {}).get("safety") or {}
    if not safety or not all(row.get("landed") for row in safety.values()):
        return said
    r.say("# the arm's controller reports an emergency stop its landed driver does not see: stopping the stack to look")
    down(argparse.Namespace(router=False, hold=False), r)
    return _ask_stops(t, r, relay)


def _ask_stops(t: Target, r: Runner, relay: str) -> dict:
    """What arm_stop.py finds from the ros node, moving nothing: `stop`, the arm's own, told from one already out, and
    with `relay` the palette's `button`. A controller that does not answer is left for the driver to name."""
    try:
        from tatbot_cli import rig_check
    except ImportError:
        return {}
    arm = rig_check.drawing_controller(REPO)
    if arm["id"] != "xarm" or not arm["address"]:
        return {}
    heard = f" {shlex.quote(relay)} {UDP_PORT}" if relay else ""
    _, out = r.step("arm stop", t.host(f"python3 - {shlex.quote(arm['address'])}{heard}"), capture=True,
                    stdin=ARM_STOP.read_text())
    return next((json.loads(line) for line in reversed((out or "").splitlines()) if line.startswith("{")), {})


def refuse_pressed_stops(ns, t: Target, r: Runner) -> None:
    """A calibration's start is refused (exit 3) while either stop is in, naming each: the arm's own, and the palette's
    button. A stack starts with the button in and every move is then refused; with the stack down no state shows it
    (2026-12-28: a calibration ran three minutes so, after the other stop's release had been asked for)."""
    said = _read_stops(t, r, relay_addr(ns, fitted_palette(r), "--estop udp") if ns.estop == "udp" else "")
    button = said.get("button")
    if button == "driven":   # the running stack reads it
        button = "pressed" if held_by_stop(t, r, "xarm") else "released"
    pressed = [words for words, is_in in ((STOP_PRESSED, said.get("stop") == "pressed"),
                                          (BUTTON_PRESSED, button == "pressed"), (BUTTON_SILENT, button == "silent")) if is_in]
    if pressed:
        raise VerbError(EXIT_GATE, "; ".join(pressed))


def held_by_stop(t: Target, r: Runner, arm: str) -> bool:
    """Whether the running stack reads the palette's button pressed or silent. The driver then lands no arm."""
    safety = (_probe_arms(t, r).get("stack") or {}).get("safety") or {}
    return (safety.get(arm) or {}).get("estop_ok") is False


def refuse_pressed_stop(t: Target, r: Runner) -> None:
    """A start is refused (exit 3) while the red button on the arm's control box is in: the driver cannot ready the arm,
    and the stack exits seconds after it started."""
    said = _read_stops(t, r)
    if r.dry:
        r.say("# then refuse (exit 3) while the emergency stop on the arm's control box is pressed")
    elif said.get("stop") == "pressed":
        raise VerbError(EXIT_GATE, STOP_PRESSED)


def up(ns, r: Runner) -> None:
    lane = sim_lane(getattr(ns, "hardware", None))
    if lane is not None:
        return sim_up(ns, r, sim_target(lane))
    t = ros_target()
    if getattr(ns, "config", None):
        raise VerbError(EXIT_USAGE, "--config is a sim lane's stack (--hardware sim); the ros node runs deploy's")
    # stack.yaml starts the Rerun bridge into the fleet viewer's one standing recording: a lane's would draw over it
    args = " ".join(launch_args(ns, fitted_palette(r)) + ([] if t.production or ns.rerun else ["rerun:=false"]))
    eff = effective(ns)
    if getattr(ns, "if_needed", False) and not r.dry:
        report = _probe_arms(t, r)
        safety = (report.get("stack") or {}).get("safety") or {}
        if (report.get("effective") == eff and safety
                and all(not row.get("controller_error") and not row.get("latched") for row in safety.values())):
            r.say(f"# the stack already runs with {eff}; skipping restart")
            return None
    r.say(f"# up on {t.node}:{t.root_arg} ({' and '.join(t.units)}): {eff}")
    if "hardware=real" in eff and "estop=none" in eff:
        r.say("# note: hardware real with estop none: no e-stop input; the arm's rocker switch is the only stop "
              "(--estop udp|serial)")
    r.say(f"#   ros2 launch tatbot_bringup stack.launch.py {args}".rstrip())
    r.say(f"# {t.root_arg}/stack.env: TATBOT_ROS_ARGS={args} (on stdin)")
    refuse_restart_under_run(t, r)
    if "hardware=real" in eff:
        refuse_pressed_stop(t, r)
    faulted = land_before_stop(t, r, ns)  # a running stack lands before the restart
    r.step("stack.env", t.shell(f"cat > {t.root}/stack.env"), stdin=f"TATBOT_ROS_ARGS={args}\nTATBOT_ROS_EFFECTIVE={eff}\n")
    restart(t, r)
    for arm in faulted:   # its controller's error: cleared by the restart's configure
        land_after_fault(t, r, arm)
    if not r.dry and not getattr(ns, "no_wait", False):
        wait_answers(t, r)


# Before a sim lane starts: CI first (a running job or CI container on the node), and the lane free.
SIM_BUSY = r"""
systemctl --user list-units 'tatbot-ci-job-*' --state=active --no-legend 2>/dev/null | grep -q . && echo "busy=a CI job runs on this node"
for e in docker podman; do command -v $e >/dev/null && $e ps -q --filter label=tatbot.ci.run 2>/dev/null | grep -q . && echo "busy=a CI container runs on this node"; done
[ -x {run_sh} ] && {run_sh} running {root} 2>/dev/null && echo "busy=lane {lane} is up: TATBOT_ROS_LANE={lane} tatbot ros down first, or another lane"
[ -f {root}/env.sh ] && [ -f {root}/install/setup.bash ] || echo "missing=1"
true
"""
SIM_REFUSED = ("estop", "relay_addr", "probe", "pattern", "rerun")


def sim_up(ns, r: Runner, t: Target) -> None:
    """A sim lane's stack: hardware sim with the run's --config, in the lane's container on the ros-sim owner, its
    driver stepping the sim server at the lane's endpoint. Refused (exit 6) while CI runs there or the lane is up."""
    given = [f"--{name.replace('_', '-')}" for name in SIM_REFUSED if getattr(ns, name, None)]
    if given:
        raise VerbError(EXIT_USAGE, f"{', '.join(given)}: a sim lane takes its e-stop, probe and page from "
                                    "--config (the sim overlay), and runs without Rerun")
    if not ns.config:
        raise VerbError(EXIT_USAGE, "--hardware sim needs --config <stack.yaml>: the run's stack with the sim overlay, "
                                    f"a path on the {SIM_ROLE} owner")
    config = Path(ns.config).expanduser()
    if not config.is_absolute() or (t.local and not config.is_file()):
        raise VerbError(EXIT_USAGE, f"--config {ns.config}: an absolute path to a stack.yaml on {t.node}")
    args = " ".join(["hardware:=sim", f"config:={config}", f"sim_endpoint:={t.sim_endpoint}", "rerun:=false",
                     *(["touch:=false"] if ns.no_touch else [])])
    machine = f"udp://127.0.0.1:{SIM_ENDPOINT_PORT + 2 * t.lane + 1}"
    eff = f"hardware=sim lane={t.lane} config={config}"
    r.say(f"# up on {t.node}:{t.root_arg} (sim lane {t.lane}, container {t.units[0]}): {eff}")
    r.say(f"#   ros2 launch tatbot_bringup stack.launch.py {args}")
    r.say(f"#   ROS_DOMAIN_ID {t.domain}, router 127.0.0.1:{t.port}, sim server {t.sim_endpoint}, machine relay {machine}")
    _, out = r.step("busy", t.host(SIM_BUSY.format(run_sh=t.run_sh, root=t.root, lane=t.lane)), capture=True)
    if r.dry:
        r.say("# then refuse (exit 6) while CI runs on the node or the lane is up; exit 1 before a lane deploy")
    busy = [line[5:] for line in out.splitlines() if line.startswith("busy=")]
    if busy:
        raise VerbError(EXIT_BUSY, "; ".join(busy))
    if "missing=1" in out:
        raise VerbError(1, f"no built workspace at {t.node}:{t.root_arg}: TATBOT_ROS_LANE={t.lane} tatbot ros deploy")
    r.say(f"# {t.root_arg}/stack.env: TATBOT_ROS_ARGS={args} (on stdin)")
    r.step("stack.env", t.host(f"cat > {t.root}/stack.env"), stdin=f"TATBOT_ROS_ARGS={args}\nTATBOT_ROS_EFFECTIVE={eff}\n")
    r.step("start", t.host(f"{t.run_sh} up {t.root} --mount {shlex.quote(str(config.parent))} && sleep 3 && "
                           f"{t.run_sh} running {t.root}"))
    r.say(f"# lane {t.lane} is up: draw, status, logs and down follow it with TATBOT_ROS_LANE={t.lane}")


def restart(t: Target, r: Runner) -> None:
    """(Re)start the router and the stack with the stack.env already on the node."""
    if getattr(t, "container", False):   # the lane's container again, with the mounts its `up` recorded
        r.step("restart", t.host(f"{t.run_sh} down {t.root} && {t.run_sh} up {t.root} && sleep 3 && "
                                 f"{t.run_sh} running {t.root}"))
        return
    start = f"sudo systemctl restart {' '.join(t.units)}" if t.production else lane_start(t)
    try:
        # `systemctl is-active A B` is 0 when either is active: check each, so a stack that exited is a failure.
        # systemd not answering is reported and not failed on: the stack's own answer decides (wait_ready).
        check = " && ".join(UNIT_UP.format(unit=u) for u in t.units)
        r.step("restart", t.shell(f"{start} && sleep 3 && {check}"))
    except VerbError as error:
        hint = f"journalctl -u {t.units[1]} on {t.node}" + ("; units installed? (tatbot ros deploy --units)"
                                                            if t.production else "")
        # systemctl's own codes (3 inactive, 4 no such unit) would read as this CLI's; a failed start is 1
        raise VerbError(error.code if error.code == EXIT_UNREACHABLE else 1, f"{error}; {hint}") from None


def wait_answers(t: Target, r: Runner) -> None:
    """Wait for the stack `up` started to answer; one that has exited is a failure in its driver's own words. One still
    running after 30 s is only said."""
    _, out = r.step("ready", t.shell(UP_READY_WAIT.format(root=t.root, unit_up=stack_up(t), unit=t.units[-1])), capture=True)
    for line in out.splitlines():
        if not line.startswith("exited="):
            r.say(line)
            continue
        why = line.removeprefix("exited=") or f"no reason in its journal ({t.units[-1]} on {t.node})"
        if "emergency stop" in why:
            raise VerbError(EXIT_GATE, STOP_PRESSED)
        raise VerbError(1, f"the stack stopped as it started: {why}")


# The stack answering client status after `up`, without requiring the arm to be woken. `exited=` is the driver's reason.
UP_READY_WAIT = r"""
source {root}/env.sh
end=$((SECONDS + 30))
while :; do
  row=$(timeout 10 ros2 run tatbot_session client status --json 2>/dev/null | tail -1)
  echo "$row" | python3 -c 'import json, sys; d = json.load(sys.stdin); sys.exit(0 if d.get("safety") else 1)' 2>/dev/null && exit 0
  {unit_up} || {{ echo "exited=$(journalctl -u {unit} --since=-60s --no-pager -o cat 2>/dev/null |
    sed -nE 's/.*(xarm controller error|arm activate failed): //p' | tail -1)"; exit 0; }}
  [ $SECONDS -ge $end ] && {{ echo "# stack did not answer client status within 30 s"; exit 0; }}
  sleep 0.5
done
"""

# The arm answering, active and not landed: what a draw needs after a restart.
READY_WAIT = r"""
source {root}/env.sh
end=$((SECONDS + 90))
while :; do
  row=$(timeout 15 ros2 run tatbot_session client status --json 2>/dev/null | tail -1)
  echo "$row" | python3 -c 'import json, sys; a = json.load(sys.stdin)["safety"][sys.argv[1]]; sys.exit(a["landed"] or a["latched"])' {arm} 2>/dev/null && break
  [ $SECONDS -ge $end ] && {{ echo "{arm} not active 90 s after waking it: $row"; exit 1; }}
  sleep 0.5
done
"""
# Then, when the page comes from constellation tracking, a measured observation on the bus: at most PAGE_WAIT_S,
# and then the draw goes on.
PAGE_WAIT_S = 10   # 60 until 2026-11-18, when a resting arm hiding the sheet from the overhead took the whole minute
READY_PAGE = r"""
end=$((SECONDS + {wait_s}))
while [ $SECONDS -lt $end ]; do
  left=$((end - SECONDS))
  timeout $((left + 10)) ros2 run tatbot_bridge page_watch --seconds $left --until-measured --json 2>/dev/null | grep -q '"measured": [1-9]' && exit 0
  sleep 1
done
echo "no measured constellation from the overhead in {wait_s} s: the draw's set-up places it from the wrist"; exit 0
"""


def page_on_bus(effective: str) -> bool:
    """Whether a restarted stack's page arrives on the bus: constellation does, a fixed page never
    does. A stack.env with no page source (written before TATBOT_ROS_EFFECTIVE) waits, as it always did."""
    source = next((item.partition("=")[2] for item in effective.split() if item.startswith("page=")), "")
    return source in ("", "constellation")


def ready_wait(root: str, arm: str, page: bool) -> str:
    return READY_WAIT.format(root=root, arm=shlex.quote(arm)) + (READY_PAGE.format(root=root, wait_s=PAGE_WAIT_S) if page else "exit 0\n")


def page_wait(root: str) -> str:
    """READY_PAGE alone: the page wait after an arm `client wake` already reported awake and free."""
    return f"source {root}/env.sh\n" + READY_PAGE.format(root=root, wait_s=PAGE_WAIT_S)


def woke(output: str) -> bool:
    """Whether `client wake`'s JSON says it woke the arm and found it free: not landed, latched,
    e-stopped or faulted, the state READY_WAIT polls for. Scans from the end so trailing middleware
    shutdown logs on stdout (e.g. rmw_zenoh teardown traces) do not hide the JSON result."""
    for raw in reversed(output.splitlines()):
        line = raw.strip()
        if not line.startswith("{"):
            continue
        try:
            said = json.loads(line)
        except ValueError:
            continue
        if isinstance(said, dict):
            return said.get("ok") is True and said.get("woken") is True
    return False


def wake(t: Target, r: Runner, arm: str, page: bool = True, rest: bool = False) -> None:
    """A draw on an arm that landed (the end of the last draw, or a Decide LAND): the driver keeps a landed arm
    idle until it is woken, so wake that arm alone (`client wake`: its controllers and hardware cycled, the other
    arm untouched; a stack restart would take the other arm down mid-goal, 2026-09-30) and wait for it, and for a
    constellation page on the bus (a fixed page is never there) unless `page` is False: a calibration draws on no page.
    With `rest` an arm that has not landed lands first, so it is taken back at rest: a calibration's way to the
    station starts there (2026-09-29: from 0.3 m out, the planner's crossing to it met joint_1's limit)."""
    land = _land_cmd(t)
    awake = t.shell(t.in_env("timeout 60 ros2 run tatbot_session client wake"))
    report = _probe_arms(t, r)
    if r.dry:
        r.say((f"# then land {arm} unless it has landed" if rest else f"# then, when {arm} reports landed") +
              f": wake {arm} alone and wait for it active"
              + (" and, on the constellation page source, a measured page" if page else ""))
        return
    row = (((report.get("stack") or {}).get("safety") or {}).get(arm)) or {}
    if not row.get("landed"):
        if not (rest and row):   # awake and wanted where it is, or no stack answering (the run reports that)
            return
        r.say(f"# {arm} is awake where its last goal left it: landing it, so it is taken back at rest")
        r.step(f"land {arm}", land)
    r.say(f"# {arm} landed and idle: waking it alone")
    _, said = r.step(f"wake {arm}", awake)
    wait_page = page and page_on_bus(report.get("effective", ""))
    # `client wake` returns once the arm reports awake and free; polling the status for that again took ~4 s a
    # command (2026-11-18). Its page wait stays; any other answer is polled for as before.
    script = (page_wait(t.root) if wait_page else None) if woke(said) else ready_wait(t.root, arm, wait_page)
    try:
        if script is not None:
            r.step("ready", t.shell(script))
    except VerbError:
        # The draw will not run: put the arm back where it was, idle, rather than holding.
        r.say(f"# not ready: landing {arm} again")
        try:
            r.step(f"land {arm}", land)
        except VerbError as error:
            r.say(f"# {arm} did not land ({error}); it holds (tatbot ros decide land)")
        raise


# A sim lane's runs, once it is down, into the node's own log root and index (tatbot_runlog.adopt), with the
# deployed revision's logger: `tatbot logs` finds them there and retention prunes them. Its page-carry file and
# any unfinished run stay in the lane's log root. A failed adopt leaves them there and says so; the lane is down.
SIM_ADOPT = ('python3 {root}/repo/scripts/lib/tatbot_runlog.py adopt {root}/logs '
             '|| echo "# adopt failed (exit $?): the lane\'s runs stay in {root}/logs"')


def down(ns, r: Runner) -> None:
    t = ros_target()
    if getattr(t, "container", False):   # its router lives in the container too
        r.say(f"# down on {t.node}:{t.root_arg}: stop sim lane {t.lane} ({t.units[0]})")
        land_before_stop(t, r, ns)
        r.step("stop", t.host(f"{t.run_sh} down {t.root}"))
        r.step("adopt", t.host(SIM_ADOPT.format(root=t.root)))
        return
    units = t.units[::-1] if ns.router else t.units[1:]
    r.say(f"# down on {t.node}:{t.root_arg}: stop {' '.join(units)}")
    land_before_stop(t, r, ns)
    r.step("stop", t.shell(f"sudo systemctl stop {' '.join(units)}; systemctl is-active {' '.join(t.units)} || true"))


# Both scripts take the newest run by its id, which starts with its UTC time: a prune stripping a run's media leaves the
# directory's own time newer than any run's.
STATUS_SCRIPT = r"""
cd {root} 2>/dev/null || {{ echo "missing=1"; exit 0; }}
echo "root={root_arg}"
echo "revision=$(head -1 repo/REVISION 2>/dev/null)"
echo "registration_watch=$(cat registration-watch.json 2>/dev/null)"
echo "dirty=$(sed -n 2p repo/REVISION 2>/dev/null | cut -d= -f2)"
echo "args=$(sed -n 's/^TATBOT_ROS_ARGS=//p' stack.env 2>/dev/null)"
echo "effective=$(sed -n 's/^TATBOT_ROS_EFFECTIVE=//p' stack.env 2>/dev/null)"
{unit_lines}
newest=$(ls -1 "${{TATBOT_LOG_ROOT:-$HOME/tatbot-logs}}"/ros-draw 2>/dev/null | grep '^2' | tail -1); echo "newest_run=$newest"
echo "turn=$(cat "{turn_file}" 2>/dev/null)"; echo "now_s=$(date +%s)"
[ -f env.sh ] && source env.sh && echo "page=$(timeout 10 ros2 run tatbot_bridge page_watch --seconds 2 --json 2>/dev/null | grep '"summary"')"
if {unit_up} && [ -f env.sh ]; then
  echo "client=$(timeout 15 ros2 run tatbot_session client status --json 2>&1 | tail -1)"
fi
""".replace("{turn_file}", rig_turn.FILE)   # one arm: the turn's file is not the workspace's to choose


def parse_status(out: str, node: str) -> dict:
    """The status script's `key=value` lines as one report."""
    report: dict = {"node": node, "units": {}}
    for line in out.splitlines():
        key, _, value = line.partition("=")
        if key.startswith("unit:"):
            report["units"][key[5:]] = value
        elif key in ("client", "page", "registration_watch"):
            try:
                report["stack" if key == "client" else key] = json.loads(value)
            except ValueError:
                report["stack" if key == "client" else key] = {"error": value}
        elif key == "turn":
            with contextlib.suppress(ValueError):
                report["turn"] = json.loads(value)
        elif key:
            report[key] = value
    if "registration_watch" in report:
        watch = report["registration_watch"]
        age = int(report.get("now_s", 0)) - watch.get("updated_ns", 0) / 1e9
        if not watch.get("updated_ns") or not -1 <= age < 4:
            report["registration_watch"] = {"status": "unavailable"}
    return report


def registration_status(watch):
    signal = "DRIFT WARNING" if watch.get("alert") else "monitor"
    detail = watch.get("status", "unavailable")
    last = watch.get("last")
    if last:
        age = max(0, (watch["updated_ns"] - last["stamp_ns"]) / 1e9)
        detail += f", last {last['median_px']:.2f} px / {last['limit_px']:.2f} px limit ({age:.0f}s ago)"
    if "reference" in watch:
        detail = f"{watch['reference']} {detail}"
        depth = watch["depth"]
        detail += ", palette depth " + ("WARNING " if depth["alert"] else "") + depth["status"]
        if sample := depth["last"]:
            age = max(0, (watch["updated_ns"] - sample["stamp_ns"]) / 1e9)
            detail += f" {sample['delta_mm']:+.2f} mm / ±{sample['limit_mm']:g} mm ({age:.0f}s ago)"
    return f"{signal} {detail}"


def print_status(report: dict, root_arg: str) -> None:
    print(f"ros node   {report['node']}:{report.get('root', root_arg)}  revision {report.get('revision', '?')[:12]}"
          f"{' (dirty)' if report.get('dirty') == '1' else ''}")
    print(f"runs with  {report.get('effective') or '(stack.yaml defaults: no tatbot ros up yet)'}")
    print(f"draws with {report.get('arm', '?')}")
    print("units      " + "  ".join(f"{u} {s}" for u, s in report["units"].items()))
    print(f"args       {report.get('args') or '(stack.yaml defaults)'}")
    print("overhead   " + registration_status(report.get("registration_watch", {})))
    print(f"newest run {report.get('newest_run') or '-'}")
    print(f"turn       {rig_turn.describe(report.get('turn'), report.get('now_s') or 0.0)}")
    page = (report.get("page") or {}).get("summary") or {}
    last = page.get("last") or {}
    print(f"page       {page.get('measured', '?')} measured / {page.get('lost', '?')} lost in 2 s on the bus; last "
          f"{last.get('source', '-')} age {last.get('age_ms', '-')} ms, in base {last.get('base_xyz_mm', '-')} mm")
    if "stack" in report:
        print("stack      " + json.dumps(report["stack"], sort_keys=True))


def status_script(t: Target) -> str:
    return STATUS_SCRIPT.format(root=t.root, root_arg=t.root_arg, unit_lines=unit_lines(t), unit_up=stack_up(t))


def read_status(t: Target, *, arm: str | None = None, timeout_s: float | None = None,
                runner=None) -> dict:
    """Run `tatbot ros status`'s probe against `t` and return its parsed report (with `arm`, and `turn`: the rig
    turn while it lasts by the node's clock, else None)."""
    arm = arm or drawing_arm()
    script = status_script(t)
    kwargs = {"capture_output": True, "text": True}
    if timeout_s is not None:
        kwargs["timeout"] = timeout_s
    proc = (runner or subprocess.run)(t.shell(script), **kwargs)
    if proc.returncode == 255 or not proc.stdout:
        raise VerbError(EXIT_UNREACHABLE, f"no answer from {t.node}: {proc.stderr.strip()[-300:]}")
    report = {**parse_status(proc.stdout, t.node), "arm": arm}
    if report.get("missing"):
        raise VerbError(1, f"no workspace at {t.node}:{t.root_arg} (tatbot ros deploy)")
    try:
        report["now_s"] = float(report["now_s"])
    except (KeyError, ValueError):   # the node's clock did not print: this one's is the next best
        report["now_s"] = time.time()
    report["turn"] = rig_turn.live(report.get("turn"), report["now_s"])
    return report


def status(ns, r: Runner) -> None:
    t = ros_target()
    arm = drawing_arm()
    if r.dry:
        script = status_script(t)
        r.step("status", t.shell(script))
        return
    report = read_status(t, arm=arm)
    if ns.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print_status(report, t.root_arg)


# Overhead constellation tracking (page_watch, read only), the page the newest set-up placed, and bridge constellation
# samples over the same seconds.
PAGE_SCRIPT = r"""
source {root}/env.sh
echo "setup=$(python3 -c 'import json, sys; p = json.load(open(sys.argv[1])); print(json.dumps({{"run": sys.argv[1].split("/")[-2], "used": p.get("used")}}))' "$(ls -1 "${{TATBOT_LOG_ROOT:-$HOME/tatbot-logs}}"/ros-touch/2*/page.json 2>/dev/null | tail -1)" 2>/dev/null)"
timeout {timeout} ros2 run tatbot_bridge page_watch --seconds {seconds} --json
"""


def page_moved(base_from_page: list, xyz_mm: list, rpy_deg: list | None = None) -> dict:
    """Where a tracked pose stands in a placed page's frame: along its x and y, mm, and turned about its normal, deg."""
    d = [xyz_mm[i] / 1000.0 - base_from_page[i][3] for i in range(3)]
    along = [sum(base_from_page[r][c] * d[r] for r in range(3)) * 1000.0 for c in range(2)]
    out = {"x_mm": round(along[0], 1), "y_mm": round(along[1], 1)}
    if rpy_deg is not None:
        placed_yaw = math.degrees(math.atan2(base_from_page[1][0], base_from_page[0][0]))
        out["turn_deg"] = round((rpy_deg[2] - placed_yaw + 180.0) % 360.0 - 180.0, 2)
    return out


def page_report(out: str) -> dict | None:
    """PAGE_SCRIPT's output as a report: the watch's counts, the samples' mean pose and spread, and where it stands from
    the set-up page; None when the watch printed no summary."""
    setup, samples, summary = None, [], None
    for line in out.splitlines():
        if line.startswith("setup="):
            with contextlib.suppress(ValueError):
                setup = json.loads(line[6:]) or None
        elif line.startswith("{"):
            row = json.loads(line)
            if "summary" in row:
                summary = row["summary"]
                continue
            if row.get("base_xyz_mm"):
                samples.append(row)
    if summary is None:
        return None
    report = {"topic": summary.get("topic"), "seconds": summary.get("seconds"),
              "measured": summary.get("measured"), "lost": summary.get("lost")}
    if not samples:
        return report
    xyz = [row["base_xyz_mm"] for row in samples]
    mean = [sum(v[i] for v in xyz) / len(xyz) for i in range(3)]
    last = samples[-1]
    report.update(base_xyz_mm=[round(v, 1) for v in mean],
                  marker_count=last.get("marker_count"),
                  marker_ids=last.get("marker_ids"),
                  spread_mm=round(max(max(v[i] for v in xyz) - min(v[i] for v in xyz) for i in range(3)), 2),
                  sigma_mm=last.get("sigma_mm"), age_ms=last.get("age_ms"))
    if "base_rpy_deg" in last:
        report["heading_deg"] = round(last["base_rpy_deg"][2], 2)
    if setup and setup.get("used"):
        report["from_setup"] = {"run": setup["run"], "surface_z_mm": round(setup["used"][2][3] * 1000.0, 1),
                                **page_moved(setup["used"], mean, last.get("base_rpy_deg"))}
    return report


def print_page(report: dict) -> None:
    """Short lines a small agent can repeat as they stand: tracked or not, where (with the surface height the set-up
    measured, since the overhead alone reads the skin 3-8 mm high), and how far off the set-up page."""
    seen, n = report["measured"], report["measured"] + report["lost"]
    if "base_xyz_mm" not in report:
        print(f"constellation NOT seen: 0 of {n} samples in {report['seconds']:g} s "
              "(covered, out of view, or unregistered)")
        return
    x, y, z = report["base_xyz_mm"]
    where = f"centre {x:.0f} mm ahead, {abs(y):.0f} mm {'left' if y >= 0 else 'right'} of the arm (at {x:.0f},{y:.0f})"
    markers = f", {report['marker_count']} markers {report['marker_ids']}" if report.get("marker_ids") else ""
    print(f"constellation tracked: {seen} of {n} samples in {report['seconds']:g} s, "
          f"steady to {report['spread_mm']:.1f} mm{markers}")
    moved = report.get("from_setup")
    if not moved:
        print(f"  {where}; no set-up yet, so its height is the "
              f"overhead's {z:.0f} mm, which reads high")
    else:
        turn = f", {moved['turn_deg']:+.1f} deg" if "turn_deg" in moved else ""
        print(f"  {where}; surface {moved['surface_z_mm']:.0f} mm up (the "
              f"set-up's; the overhead alone reads {z:.0f})")
        print(f"  off the set-up page: {moved['x_mm']:+.1f} / {moved['y_mm']:+.1f} mm{turn} "
              "(1-3 mm is the set-up's own correction; more means the skin moved)")


def page(ns, r: Runner) -> int:
    """Overhead constellation tracking as page_watch sees it now, read only (no arm moves)."""
    seconds = float(ns.seconds)
    if not math.isfinite(seconds) or seconds < 0:
        raise VerbError(EXIT_USAGE, f"--seconds must be finite and >= 0, not {ns.seconds!r}")
    t = ros_target()
    script = PAGE_SCRIPT.format(root=t.root, seconds=seconds, timeout=int(seconds) + 20)
    if r.dry:
        r.step("page", t.shell(script))
        return 0
    proc = subprocess.run(t.shell(script), capture_output=True, text=True)
    if proc.returncode == 255:
        raise VerbError(EXIT_UNREACHABLE, f"no answer from {t.node}: {proc.stderr.strip()[-300:]}")
    report = page_report(proc.stdout)
    if report is None:
        raise VerbError(1, f"no page on the bus from {t.node}: {(proc.stderr or proc.stdout).strip()[-300:]}")
    if ns.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print_page(report)
    return 0


# --- offline, motion, decisions -----------------------------------------------------------------
def compile_argv(design, ns) -> tuple[list[str], dict]:
    designs = [design] if isinstance(design, str) else list(design)
    argv = [str(REPO / 'scripts/lib/drawing_python.sh'), "-m", "tatbot_ink", "compile", *designs]
    for flag, value in (("--ee-tool", ns.ee_tool), ("--speed", ns.speed), ("--inks", ns.inks), ("-o", ns.out)):
        if value:
            argv += [flag, value]
    for flag, dest in (("--max-segment-s", "max_segment_s"), ("--min-stroke-mm", "min_stroke_mm"),
                       ("--mark-width-mm", "mark_width_mm"), ("--max-stroke-mm", "max_stroke_mm"),
                       ("--join-mm", "join_mm"), ("--site", "site"), ("--constellation", "constellation")):
        if getattr(ns, dest, None):
            argv += [flag, getattr(ns, dest)]
    # `--at=X,Y` joined: a negative X would otherwise read as a flag
    argv += [f"{flag}={value}" for flag, value in (("--at", getattr(ns, "at", None)), ("--width", getattr(ns, "width", None)),
                                                   ("--keep-region", getattr(ns, "keep_region", None))) if value]
    argv += [arg for path in getattr(ns, "after", None) or [] for arg in ("--after", path)]
    argv += [flag for flag, dest in (("--wiped", "wiped"), ("--allow-borrowed-dip", "allow_borrowed_dip"))
             if getattr(ns, dest, False)]
    from tatbot_paths import DRAWING_ROOTS

    env = {"PYTHONPATH": os.pathsep.join([*(str(REPO / root) for root in DRAWING_ROOTS),
                                          os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep),
           "TATBOT_REPO": str(REPO)}
    return argv, env


def compile_(ns, r: Runner) -> int:
    argv, env = compile_argv(ns.design, ns)
    r.say(f"[compile] {' '.join(f'{k}={v}' for k, v in env.items())} {shlex.join(argv)}")
    if r.dry:
        return 0
    os.execvpe(argv[0], argv, {**os.environ, **env})


def program_file(path: str, ns, r: Runner) -> Path:
    """The program to send: a program.json as is; acquired artwork compiled here first."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise VerbError(EXIT_USAGE, f"no such file: {source}")
    try:
        from tatbot_contracts.canonical import parse_json

        doc = parse_json(source.read_bytes())
    except ValueError as error:
        raise VerbError(EXIT_USAGE, f"{source}: not JSON ({error})") from None
    if not isinstance(doc, dict):
        raise VerbError(EXIT_USAGE, f"{source}: expected a JSON object")
    if doc.get("format") == "tatbot-program":
        from tatbot_contracts.ros_program import validate_for_execution

        try:
            validate_for_execution(doc)
        except ValueError as error:
            raise VerbError(EXIT_USAGE, str(error)) from error
        if getattr(ns, 'arm', doc['arm']) != doc['arm']:
            raise VerbError(EXIT_USAGE, f"the program was prepared for the {doc['arm']} arm")
        if ns.at or ns.width or ns.speed or getattr(ns, "constellation", None):
            raise VerbError(EXIT_USAGE, "--at, --width, --speed and --constellation apply to acquired artwork, "
                                        "not a compiled program")
        return source
    out = Path("<a new temporary directory>") if r.dry else Path(tempfile.mkdtemp(prefix="tatbot-ros-compile-"))
    argv, env = compile_argv(str(source), argparse.Namespace(
        ee_tool=ns.ee_tool, speed=ns.speed, inks=None, out=str(out), at=ns.at, width=ns.width,
        site=getattr(ns, "site", None), constellation=getattr(ns, "constellation", None)))
    r.say(f"# {source.name} is not a tatbot-program: compiling it first")
    r.say(f"[compile] {shlex.join(argv)}")
    if not r.dry:
        subprocess.run(argv, env={**os.environ, **env}, check=True)
    return out / "program.json"


def _rehearsal_dips(ns) -> tuple[str | None, bool, str]:
    """The rehearsal's dips: the palette slot `--dry-dips` names, whether `--real-dips` keeps them, and the phrase
    a rehearsal line uses. The two flags cannot both be set; a dry dip must name a cap."""
    import ink_spec

    from tatbot_cli.ros_palette import aliases

    caps = aliases(ink_spec.load_palette())
    dry, real = getattr(ns, "dry_dips", None), bool(getattr(ns, "real_dips", False))
    slot = None if dry is None else caps.get(dry.upper(), dry)
    if dry is not None and slot not in caps.values():
        raise VerbError(EXIT_USAGE, f"--dry-dips {dry}: a cap, one of {', '.join(caps)}")
    if real and dry is not None:
        raise VerbError(EXIT_USAGE, "--dry-dips or --real-dips, not both")
    if real:
        phrase = "its dips and rinses into their own caps"
    elif slot is None:
        phrase = "no dips"
    else:
        phrase = f"its dips dry, to {dry.upper()}'s hover and back, not into it"
    return slot, real, phrase


def rehearsal_file(program: Path, ns, r: Runner) -> Path:
    """The program drawn in the air (tatbot_contracts.ros_program.rehearsal): the same strokes, page setup, gauge
    holds, hover stops and constellation follow, the pen --standoff-mm over the measured page (default motion.yaml's
    pen.hover.height_m), the tattoo machine off, no dips (--dry-dips or --real-dips keep them). Written beside a
    temporary copy; the run is its own."""
    from tatbot_contracts.canonical import parse_json
    from tatbot_contracts.ros_program import rehearsal

    slot, real, dips = _rehearsal_dips(ns)
    height = None if ns.standoff_mm is None else float(ns.standoff_mm) / 1000.0
    at = "motion.yaml's pen.hover height" if height is None else f"{height * 1e3:g} mm"
    if not program.is_file():   # a dry run's design, not compiled
        r.say(f"# rehearse: the compiled program in the air at {at}, the machine off, {dips}")
        return program
    source = parse_json(program.read_bytes())
    try:
        out = rehearsal(source, height, slot, real_dips=real)
    except ValueError as error:
        raise VerbError(EXIT_USAGE, f"rehearse: {error}") from error
    left = sum(op["op"] == "dip" for op in source["ops"])
    say = (f"# rehearse: {sum(op['op'] == 'stroke' for op in out['ops'])} strokes in the air at {at}, the machine off, "
           + (f"{left} dip(s) left out" if slot is None and not real else dips) + ", no inspection")
    if r.dry:
        r.say(say)
        return program
    path = Path(tempfile.mkdtemp(prefix="tatbot-ros-rehearse-")) / "program.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    r.say(f"{say}; {path}")
    return path


def _program_option_file(program: Path, say: str, flag: str, prefix: str, transform, r: Runner) -> Path:
    from tatbot_contracts.canonical import parse_json

    if r.dry or not program.is_file():   # a dry run's design, not compiled
        r.say(say)
        return program
    try:
        out = transform(parse_json(program.read_bytes()))
    except ValueError as error:
        raise VerbError(EXIT_USAGE, f"{flag}: {error}") from error
    path = Path(tempfile.mkdtemp(prefix=prefix)) / "program.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    r.say(f"{say}; {path}")
    return path


def start_trim_file(program: Path, trim_mm: float, r: Runner) -> Path:
    """The program with its run starting at the pen trim `trim_mm` (tatbot_contracts.ros_program.started_at)."""
    from tatbot_contracts.ros_program import started_at

    return _program_option_file(program, f"# the run starts its cartridge at a pen trim of {trim_mm:+.2f} mm",
                                "--trim-mm", "tatbot-ros-trim-", lambda doc: started_at(doc, trim_mm / 1000.0), r)


def _new_run_option(program: Path, ns, flag: str, say: str, prefix: str, fn, r: Runner) -> Path:
    if ns.resume:
        raise VerbError(EXIT_USAGE, f"{flag} starts a new run: a resume draws its program as it was sent")
    return _program_option_file(program, say, flag, prefix, fn, r)


def _hold_first_file(program: Path, ns, r: Runner) -> Path:
    """--depth-hold: the program with its run starting at a depth hold (tatbot_contracts.ros_program.held_first)."""
    from tatbot_contracts.ros_program import held_first

    if getattr(ns, "rehearse", False):
        raise VerbError(EXIT_USAGE, "--depth-hold takes the depth where the pen meets the skin: a rehearsal's never does")
    return _new_run_option(program, ns, "--depth-hold",
                           "# the run starts at a depth hold: Fn+S lowers the pen to the skin, Fn+E takes it",
                           "tatbot-ros-hold-", held_first, r)


def _works_on_file(program: Path, ns, r: Runner) -> Path:
    """--works-on: the program with its run on a person or a practice part. One that says neither is named: it runs as
    over a practice part."""
    from tatbot_contracts.ros_program import working_on

    what = getattr(ns, "works_on", None)
    if what:
        say = f"# the run works on a {what}" + (" part: the body tracker is not read" if what == "practice" else "")
        return _new_run_option(program, ns, "--works-on", say, "tatbot-ros-on-", lambda doc: working_on(doc, what), r)
    if not ns.resume and not r.dry and not _program_substrate(program):
        r.say("# the program does not say what it works on: the body tracker is not read, as over a practice part "
              "(--works-on person)")
    return program


def run_options_file(program: Path, ns, r: Runner) -> Path:
    """The program with a new run's own options written into it: --trim-mm's start trim, --depth-hold's hold,
    --rinse-first's rinse, --ends' stroke ends, --pace's speed/strictness preset, --works-on's person or practice part, --site's placement.site."""
    from tatbot_contracts.canonical import parse_json
    from tatbot_contracts.ros_program import ends_drawn, placed_at_site, rinsed_first, with_pace

    trim_mm, ends, site = getattr(ns, "trim_mm", None), getattr(ns, "ends", None), getattr(ns, "site", None)
    pace = getattr(ns, "pace", None)
    if trim_mm is not None:
        program = start_trim_file(program, trim_mm, r)
    if getattr(ns, "depth_hold", False):
        program = _hold_first_file(program, ns, r)
    if getattr(ns, "rinse_first", False):
        program = _new_run_option(program, ns, "--rinse-first", "# the run rinses its cartridge before its first ink",
                                  "tatbot-ros-rinse-", rinsed_first, r)
    if ends:
        program = _new_run_option(program, ns, "--ends",
                                  f"# the run draws its stroke ends {ends} (over motion.yaml draw.ends)",
                                  "tatbot-ros-ends-", lambda doc: ends_drawn(doc, ends), r)
    if pace:
        program = _new_run_option(program, ns, "--pace", f"# the run uses pace preset {pace}",
                                  "tatbot-ros-pace-", lambda doc: with_pace(doc, pace), r)
    program = _works_on_file(program, ns, r)
    if site and ns.resume:
        raise VerbError(EXIT_USAGE, "--site starts a new run: a resume draws its program as it was sent")
    if site:
        clean = site.strip()
        already = (program.is_file()
                   and ((parse_json(program.read_bytes()).get("placement") or {}).get("site") == clean))
        if not already:
            program = _program_option_file(program, f"# the run records placement.site={clean}",
                                           "--site", "tatbot-ros-site-", lambda doc: placed_at_site(doc, clean), r)
    return program


def exec_remote(t: Target, command: str, r: Runner, *, tty: bool, in_env: bool = True) -> int:
    argv = t.shell(t.in_env(command) if in_env else command, tty=tty and sys.stdin.isatty())
    r.say(f"[{t.node}] {shlex.join(argv)}")
    if r.dry:
        return 0
    t.reachable(r)
    os.execvp(argv[0], argv)


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def run_cancellable(t: Target, command: str, r: Runner) -> int:
    """Run a draw or touch on the ros node, and on Ctrl-C or SIGTERM here cancel its goal there
    (`client cancel`) before returning. An exec'd ssh cannot: without a tty the interrupt only killed ssh
    and the goal kept drawing; with one it reached a client that could not send the cancel."""
    # A setup's touch, in its own session: its lines go to that session's run log.
    to_log = r.run is not None and not sys.stdin.isatty()
    argv = t.shell(t.in_env(command), tty=sys.stdin.isatty())
    r.say(f"[{t.node}] {shlex.join(argv)}")
    if r.dry:
        return 0
    t.reachable(r)
    # SIGINT too: a job a script starts in the background inherits SIGINT ignored.
    previous = {sig: signal.signal(sig, _interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    proc = subprocess.Popen(argv, **({"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}
                                     if to_log else {}))
    try:
        if to_log:
            for line in proc.stdout:
                r.say(line.rstrip("\n"))
        return proc.wait()
    except KeyboardInterrupt:
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        cancel = t.shell(t.in_env("ros2 run tatbot_session client cancel"))
        r.say(f"[cancel] {shlex.join(cancel)}")
        done = subprocess.run(cancel, capture_output=True, text=True, timeout=60)
        r.say((done.stdout + done.stderr).strip() or f"cancel exit {done.returncode}")
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            proc.terminate()
        return 130 if done.returncode == 0 else 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def cancel(ns, r: Runner) -> int:
    return exec_remote(ros_target(), "exec ros2 run tatbot_session client cancel", r, tty=False)


def viewer_live(t: Target, r: Runner) -> None:
    """The fleet viewer's windows back on the live playhead before the drawing stack's arm moves (`tatbot viewer
    reset`, under a second). A touch or a key that takes a window off live leaves it playing or paused in the past,
    and once the window's memory cap has dropped that time its cameras are blank and its robot lacks links (2026-11-23).
    Display only: whatever goes wrong is said and the draw goes on. Not for a lane's stack or another host's."""
    if not t.production or "ros" not in fleet.load(REPO).get(t.node, {}).get("roles", []):
        return
    argv = [str(REPO / "scripts" / "tatbot"), "viewer", "reset"]
    r.say(f"[viewer] {shlex.join(argv)}")
    if r.dry:
        return
    try:
        done = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=VIEWER_RESET_S)
        failed = (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1] if done.returncode else ""
    except (OSError, subprocess.TimeoutExpired) as error:
        failed = str(error)
    if failed:
        r.say(f"# the viewer was not reset ({failed}): display only, the draw goes on")


def _program_substrate(program: Path) -> str | None:
    """The compiled program's top-level substrate, or None when unread or absent."""
    if not program.is_file():
        return None
    with contextlib.suppress(OSError, ValueError):
        from tatbot_contracts.canonical import parse_json

        doc = parse_json(program.read_bytes())
        if isinstance(doc, dict) and isinstance(doc.get("substrate"), str):
            return doc["substrate"]
    return None


def _should_inspect(ns, substrate: str | None) -> bool:
    """Whether post-draw wrist-camera inspection runs after a complete draw.
    Rehearsals never inspect; explicit --inspect/--no-inspect win; human_skin skips by default so a live person
    does not sit under multi-minute post-draw camera motion."""
    if getattr(ns, "rehearse", False):
        return False
    choice = getattr(ns, "inspect", None)
    if choice is not None:
        return bool(choice)
    return substrate != "human_skin"


def _post_draw_notice(ns, substrate: str | None, *, will_inspect: bool) -> str:
    """Clear stdout announcement right when drawing finishes and before inspection or landing starts."""
    if will_inspect:
        after = "then landing arm" if ns.land else "then leaving arm holding (--hold)"
        if substrate == "human_skin":
            return f"drawing complete: starting post-draw wrist-camera views (close-up skipped on human_skin), {after}"
        return f"drawing complete: starting post-draw inspection, {after}"
    after = "landing arm now" if ns.land else "leaving arm holding (--hold)"
    if getattr(ns, "rehearse", False):
        return f"rehearsal complete: skipping post-draw inspection, {after}"
    if getattr(ns, "inspect", None) is False:
        return f"drawing complete: skipping post-draw inspection (--no-inspect), {after}"
    if substrate == "human_skin":
        return f"drawing complete: skipping post-draw inspection on human_skin (pass --inspect to include), {after}"
    return f"drawing complete: skipping post-draw inspection, {after}"


def _validate_draw_args(ns) -> None:
    if not ns.program:
        raise VerbError(EXIT_USAGE, "draw needs a program (or --progress)")
    if getattr(ns, "inspect", None) is True and getattr(ns, "rehearse", False):
        raise VerbError(EXIT_USAGE, "--inspect cannot be combined with --rehearse: a rehearsal runs with no inspection")
    if getattr(ns, "standoff_mm", None) is not None and not ns.rehearse:
        raise VerbError(EXIT_USAGE, "--standoff-mm is a rehearsal's height: add --rehearse")
    if (getattr(ns, "dry_dips", None) is not None or getattr(ns, "real_dips", False)) and not ns.rehearse:
        raise VerbError(EXIT_USAGE, "--dry-dips and --real-dips dip a rehearsal: add --rehearse")
    if getattr(ns, "trim_mm", None) is not None and ns.resume:
        raise VerbError(EXIT_USAGE, "--trim-mm starts a new run: a resume keeps its ledger's trim")


def draw(ns, r: Runner) -> int:
    _validate_draw_args(ns)
    t = ros_target()
    program = program_file(ns.program, ns, r)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(ns.program).stem).strip("-")[:64] or "program"
    if getattr(ns, "rehearse", False):
        program, stem = rehearsal_file(program, ns, r), f"{stem}-rehearse"
    program = run_options_file(program, ns, r)
    substrate = _program_substrate(program)
    if not getattr(ns, "rehearse", False) and getattr(ns, "inspect", None) is None and substrate == "human_skin":
        r.say("# human_skin: skipping post-draw inspection by default (pass --inspect to include wrist-camera views)")
    name = f"{stem}-{uuid.uuid4().hex}.json"
    copy = ["cp"] if t.local else ["scp", "-q", "-o", "BatchMode=yes"]
    r.step("inbox", t.shell(f"mkdir -p {t.root}/inbox"))
    r.step("send", [*copy, str(program.absolute()), t.dest(f"inbox/{name}")])
    resume = draw_run_id(ns.resume) if ns.resume else ""
    if resume != (ns.resume or ""):
        r.say(f"# --resume {ns.resume} is this node's tatbot ros draw; its drawing on the ros node is {resume}")
    extra = "".join(f" {flag} {shlex.quote(value)}" for flag, value in (("--from-op", ns.from_op), ("--run-id", resume))
                    if value)
    viewer_live(t, r)
    if ns.wake:
        wake(t, r, ns.arm)
    rc = run_cancellable(t, draw_script(t, ns, name, extra, substrate=substrate), r)
    while rc == DRAW_SWAPPED:
        rc = run_cancellable(t, draw_script(t, ns, name, swapped(t, r, ns, name), substrate=substrate), r)
    if r.dry or rc not in (0, 130):   # 130: cancelled here
        recover_controller(t, r, ns.arm)
    return rc


def draw_script(t: Target, ns, name: str, flags: str, *, substrate: str | None = None) -> str:
    """The ros node's side of a draw: `client draw` on the sent program with `flags`. A complete draw prints a clear
    transition notice, runs post-draw wrist-camera inspection when enabled (skipped by default on human_skin and
    rehearsals), then lands the arm whether the draw succeeded or failed: sleep pose, controller idle, motors off,
    the pen lifted off the skin first. A draw that ended in an error left it awake over the skin (a refused set-up on
    a forearm, 2026-10-18); a pause still waits inside the draw (Decide). --hold leaves it holding."""
    draw_cmd = f"ros2 run tatbot_session client draw {t.root}/inbox/{name}{flags}"
    will_inspect = _should_inspect(ns, substrate)
    notice = f"printf '%s\\n' {shlex.quote(_post_draw_notice(ns, substrate, will_inspect=will_inspect))}"
    inspect = "ros2 run tatbot_session client inspect" if will_inspect else ""
    # a cartridge swap (DRAW_SWAPPED) left the arm landed for the operator: its land is skipped, so a land that answers
    # badly cannot turn the swap into a failure (2026-11-20: an empty Land result ended the CLI at the 5RL)
    land = (f"[ $rc -eq {DRAW_SWAPPED} ] || timeout 150 ros2 run tatbot_session client land || rc=1; "
            if ns.land else "")
    on_ok = f"{notice}; {inspect} || rc=1;" if inspect else f"{notice};"
    return f"{draw_cmd}; rc=$?; if [ $rc -eq 0 ]; then {on_ok} fi; {land}exit $rc"


def _tool_kind(tool_id: str) -> str:
    """Return the `kind` field from `config/tools/<tool_id>.yaml` (e.g. 'marker', 'rotary_pen'), or ''."""
    path = REPO / "config" / "tools" / f"{tool_id}.yaml"
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("kind:"):
            return line.split(":", 1)[1].strip().strip("\"'")
    return ""


def swapped(t: Target, r: Runner, ns, name: str) -> str:
    """After `client draw` exited DRAW_SWAPPED, a cartridge swap answered with Fn+Enter and the new cartridge in its
    mount: the cartridge recorded on the ROS owner (`cartridge fit`), which restores its type's stored calibration
    (the last `calib cartridge`'s tip and wrist gauges) when it has one, else calibrated at the probe station (`calib
    cartridge`: the palette camera's sweep for its tip, then both wrist gauges pinned at it, each adopted), the arm
    woken; the client's flags that resume the run. A fresh cartridge of the same type is measured too: one seated its
    tube's end 2 mm across from the last (2026-11-09). A refused calibration stops here, the run left at its swap."""
    _, text = r.step("swapped", t.shell(f"cat {t.root}/inbox/{Path(name).with_suffix('.swap.json')}"), capture=True)
    swap = json.loads(text)
    source = str(Path(ns.program).expanduser().absolute())
    by_hand = shlex.join(["tatbot", "ros", "draw", source, "--resume", swap["run_id"]])
    r.say(f"# {swap['tool']} fitted at {swap['op']} of run {swap['run_id']}: recording it, restoring its stored "
          "calibration or calibrating it at the probe station (calib cartridge), then resuming the run")
    try:
        cartridge(argparse.Namespace(action="fit", tool=swap["tool"], instance=None, json=False, arm=ns.arm), r)
        report = owner_cartridge(t, r, "status")
        if report is not None and not report.get("next") and report["tip"]["state"] == "restored":
            r.say(f"# {swap['tool']}: its stored calibration restored ({report['tip']['source']}): no calibration")
            measured = 0
        elif (getattr(ns, "depth_hold", False) and report is not None
              and report["tip"]["state"] == "carried" and _tool_kind(swap["tool"]) == "marker"):
            r.say(f"# {swap['tool']}: carried calibration kept under --depth-hold (marker swap): no station calibration")
            measured = 0
        else:
            measured = calib_cartridge(argparse.Namespace(arm=ns.arm, action="cartridge", ee_tool="", heading_deg="",
                                                          run="", across_only=True, derive_gauges=False, json=False), r)
    except VerbError as error:
        raise VerbError(error.code, f"{error}; the run waits at its cartridge swap: after that, {by_hand}") from None
    if measured != 0:
        raise VerbError(measured, f"calib cartridge did not finish; the run waits at its cartridge swap: {by_hand}")
    if ns.wake:
        wake(t, r, ns.arm)
    return f" --run-id {shlex.quote(swap['run_id'])}"


def touch(ns, r: Runner) -> int:
    extra = "".join(f" {flag} {' '.join(shlex.quote(decimal_token(v)) for v in value)}" for flag, value in
                    (("--start", ns.start), ("--rpy", ns.rpy), ("--direction", ns.direction)) if value)
    extra += "".join(f" {flag} {float(value)}" for flag, value in
                     (("--prior", ns.prior), ("--speed", ns.speed), ("--max-travel", ns.max_travel))
                     if value is not None)
    extra += " --probe" if ns.probe else ""
    extra += " --move" if ns.move else ""
    return run_cancellable(ros_target(), f"exec ros2 run tatbot_session client touch{extra}",
                           r)


def jog(ns, r: Runner) -> int:
    extra = f" --speed {float(ns.speed)}" if ns.speed is not None else ""
    return exec_remote(ros_target(), f"exec ros2 run tatbot_session client jog "
                                     f"--joint {int(ns.joint)} --delta={float(ns.delta)}{extra}", r, tty=True)


def inspect(ns, r: Runner) -> int:
    if getattr(ns, "photo", ""):
        return inspect_photo(ns, r)
    extra = "".join(f" {flag} {shlex.quote(str(value))}" for flag, value in
                    (("--run", ns.run), ("--frames", ns.frames), ("--poses", ns.poses)) if value not in (None, ""))
    extra += " --depth-only" if ns.depth_only else ""
    closeup = getattr(ns, "closeup", None)
    extra += " --closeup" if closeup is True else (" --no-closeup" if closeup is False else "")
    return exec_remote(ros_target(), f"exec ros2 run tatbot_session client inspect{extra}",
                       r, tty=True)


def inspect_photo(ns, r: Runner) -> int:
    """`inspect --photo FILE`: one picture of the newest drawing (or --run's) for the person who asked, copied to FILE
    here (tatbot_session.photo): the arm woken when it had landed, and landed after. Refused (exit 3) before it moves
    when the overhead cannot place the drawing's skin."""
    t = ros_target()
    wake(t, r, ns.arm)
    there = f"{VIEWS_DIR}/photo-{time.strftime('%Y%m%dT%H%M%S')}.jpg"
    run = f" --run {shlex.quote(ns.run)}" if ns.run else ""
    capture = f"ros2 run tatbot_session client inspect --photo ~/{there} --frames {ns.frames or 3}{run}"
    rc = run_cancellable(t, f"{capture}; rc=$?; timeout 150 ros2 run tatbot_session client land || rc=1; exit $rc", r)
    if rc:
        return rc
    here = Path(ns.photo).expanduser()
    if not r.dry:
        here.parent.mkdir(parents=True, exist_ok=True)
    return r.step("fetch", ["rsync", "-a", str(Path.home() / there) if t.local else f"{t.ssh}:{there}", str(here)])[0]


VIEWS_DIR = "tatbot-logs/ros-views"   # under the ros node's home: one directory a capture, named by its label
VIEW_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}")


def views(ns, r: Runner) -> int:
    """Page-point views (tatbot_session.views): `client views` on the ros node into
    ~/tatbot-logs/ros-views/<label>, with --overhead the overhead D555's view first; the arm woken first unless
    --no-wake and landed after unless --hold, and not touched at all with --no-wrist; with --fetch the frames and
    views.json are then copied into that directory here."""
    if not VIEW_LABEL.fullmatch(ns.label or ""):
        raise VerbError(EXIT_USAGE, "--label names the views: letters, digits and _ . - only")
    if not (ns.wrist or ns.overhead):
        raise VerbError(EXIT_USAGE, "--no-wrist leaves only the overhead: add --overhead")
    t = ros_target()
    reference = getattr(ns, "reference_z_mm", None)
    if reference is not None and (not math.isfinite(reference) or ns.points or not ns.depth or not ns.wrist):
        raise VerbError(EXIT_USAGE, "--reference-z-mm requires a finite Z, --depth and a wrist view without --points")
    out = f"{VIEWS_DIR}/{ns.label}"
    if ns.wake and ns.wrist:
        wake(t, r, ns.arm)
    extra = "".join(f" {flag}={shlex.quote(str(value))}" for flag, value in
                    (("--points", ns.points), ("--run", ns.run), ("--frames", ns.frames),
                     ("--wrist-profile", ns.wrist_profile))
                    if value not in (None, ""))
    extra += (" --overhead" if ns.overhead else "") + ("" if ns.wrist else " --no-wrist") + (" --depth" if ns.depth else "")
    extra += f" --hover={float(ns.hover_mm) / 1000.0:g}" if ns.hover_mm is not None else ""
    extra += f" --reference-z-mm={reference}" if reference is not None else ""
    capture = f"ros2 run tatbot_session client views --out ~/{out}{extra}"
    land = "timeout 150 ros2 run tatbot_session client land || rc=1; " if ns.land and ns.wrist else ""
    rc = run_cancellable(t, f"{capture}; rc=$?; {land}exit $rc" if land else f"exec {capture}", r)
    if rc or not ns.fetch:
        return rc
    here = Path(ns.fetch).expanduser()
    if not r.dry:
        here.mkdir(parents=True, exist_ok=True)
    there = f"{Path.home() / out}/" if t.local else f"{t.ssh}:{out}/"
    cap = [] if t.local else [f"--bwlimit={fleet.ROS_COPY_KIBPS}"]
    code, _ = r.step("fetch", ["rsync", "-a", *cap, there, f"{here}/"])
    return code


# Why the overhead camera could not place the palette, in words the kiosk says as they stand to the people at the rig.
PALETTE_HIDDEN = "the overhead camera can't fully see the palette's fiducial, so check that nothing is covering it"
PALETTE_DARK = "the overhead camera's picture is too dark to find the palette's fiducial, so turn on a light"
PALETTE_TILTED = "the palette looks tilted to the overhead camera, so set it level"
PALETTE_MOVING = "the palette moved while the overhead camera was looking at it, so keep it still"
OVERHEAD_SILENT = "the overhead camera is not sending pictures, so check its power and its cable"
STATION_MOVED = "the station moved since the fix it was compared with: the data taken between them is not used"


def station_refused(error: VerbError) -> str:
    """What a failed `tatbot_calib station fix` says: its exit code, and for a tag it could not place its message."""
    if error.code == 1:
        return STATION_MOVED
    if error.code == 5:
        return OVERHEAD_SILENT
    if error.code != 3:
        return str(error)
    said = str(_ok_result(error.out).get("message") or "")
    known = (("may need a light", PALETTE_DARK), ("the tag unseen", PALETTE_HIDDEN), (" deg from ", PALETTE_TILTED),
             ("moved during the fix", PALETTE_MOVING))
    return next((words for sign, words in known if sign in said),
                f"the overhead camera cannot place the palette: {said or 'it gave no reason'}")


def station(ns, r: Runner) -> int:
    """The station in an arm's frame, measured now from the palette's tag, never from a stored pose (the
    probe-calibration plan's principle 8): `tatbot_calib station fix` on the ros node, the overhead D555 through the
    arm's adopted registration. `--against` compares with an earlier fix; a move exits 1, a station the D555 cannot
    measure 3."""
    station_fix(ns.against, r)
    return 0


# A D555 owner just restarted (a registration's adoption) tells systemd it is ready once its frame socket is bound,
# seconds before the camera streams: the agent's setup fixed the station 9 s after one and got no frame (2026-10-22).
OWNER_TRIES, OWNER_WAIT_S = 4, 10.0


def _ok_result(out: str) -> dict:
    """The last `{"ok": ...}` JSON line printed by a remote ROS tool, or {}."""
    return next((json.loads(line) for line in reversed(out.splitlines()) if line.startswith('{"ok"')), {})


def station_fix(against: str, r: Runner, *, hover: bool = False, tries: int = OWNER_TRIES) -> str:
    """One fresh station fix (see `station`); returns its run directory on the ros node. An owner not streaming yet
    is asked again, OWNER_WAIT_S apart. `hover`: for a run that touches nothing (tatbot_calib station fix --hover)."""
    t = ros_target()
    compare = (" --hover" if hover else "") + (f" --against {shlex.quote(against)}" if against else "")
    effective = f"$(sed -n 's/^TATBOT_ROS_EFFECTIVE=//p' {t.root}/stack.env 2>/dev/null)"
    command = t.shell(t.in_env(f'exec env TATBOT_ROS_EFFECTIVE="{effective}" ros2 run tatbot_calib station fix{compare}'))
    for attempt in range(1, tries + 1):
        try:
            _, out = r.step("fix", command)
            break
        except VerbError as error:
            if error.code != 5 or attempt == tries:
                raise VerbError(error.code, station_refused(error)) from None
            r.say(f"# the D555's owner gave no frame yet: the fix again in {OWNER_WAIT_S:g} s")
            time.sleep(OWNER_WAIT_S)
    return _ok_result(out).get("run_dir", "<station run>")


def _inclination_flags(ns, joint, verify, extra, trial):
    if (not joint or ns.adopt or verify or extra or ns.palette_headings or ns.palette_heights_mm
            or ns.palette_offsets_mm or ns.approach_test or not 2 <= len(trial) <= 5
            or any(not v.isdecimal() for v in trial[1:])):
        raise VerbError(EXIT_USAGE, "--inclination-test needs RUN and 1–4 hold numbers alone in joint mode")
    return " --inclination-test " + shlex.join(trial)


def _diagnostic_flags(ns, joint, verify, extra):
    offsets = getattr(ns, "palette_offsets_mm", None)
    heights = getattr(ns, "palette_heights_mm", None)
    headings = getattr(ns, "palette_headings", None)
    if offsets and (len(offsets) != 2 * len(headings or []) or any(
        x*x + y*y > 35**2 for x, y in zip(offsets[::2], offsets[1::2], strict=True)
    )):
        raise VerbError(EXIT_USAGE, "--palette-offsets-mm needs one X Y pair within 35 mm per heading")
    if heights and (len(heights) != len(headings or []) or not all(80 <= h <= 125 for h in heights)):
        raise VerbError(EXIT_USAGE, "--palette-heights-mm needs one height in [80,125] per --palette-headings entry")
    if headings:
        if not joint or ns.adopt or verify or extra or ns.approach_test:
            raise VerbError(EXIT_USAGE, "--palette-headings requires joint mode without other tests or fit options")
        if not 2 <= len(headings) <= 12 or any(abs(y) > 180 for y in headings) or len({y % 360 for y in headings}) < 2:
            raise VerbError(EXIT_USAGE, "use 2–12 headings in [-180,180] with at least two distinct angles")
        suffix = " --palette-heights-mm " + " ".join(map(str, heights)) if heights else ""
        if offsets:
            suffix += " --palette-offsets-mm " + " ".join(map(str, offsets))
        return " --palette-headings " + " ".join(map(str, headings)) + suffix
    if mode := getattr(ns, "approach_test", None):
        if not joint or ns.adopt or verify or extra:
            raise VerbError(EXIT_USAGE, "--approach-test excludes adoption, verification, bootstrap and grid options")
        return " --approach-test " + shlex.quote(mode)
    return extra


def registration_flags(ns, joint, verify):
    def _reg_arg(flag: str, value) -> str:
        if isinstance(value, list):
            return f" {flag} {' '.join(shlex.quote(decimal_token(v) if isinstance(v, float) else str(v)) for v in value)}"
        if isinstance(value, float):
            return f" {flag}={value}"
        return f" {flag} {shlex.quote(str(value))}"

    extra = "".join(_reg_arg(flag, value)
                    for flag, value in (("--center", ns.center), ("--table-z", ns.table_z), ("--spread", ns.spread),
                                        ("--heights", ns.heights), ("--max-holds", ns.max_holds),
                                        ("--prior", ns.prior), ("--holds", ns.holds))
                    if value not in (None, "", []))   # 0.0 is a table height, not unset
    if trial := getattr(ns, "inclination_test", None):
        extra = _inclination_flags(ns, joint, verify, extra, trial)
    else:
        extra = _diagnostic_flags(ns, joint, verify, extra)
    flags = extra + (" --adopt" if ns.adopt else "") + (" --dry-run" if ns.plan_only else "")
    if joint:
        flags += " --joint"
        if verify:
            flags += _reg_arg("--verify", verify)
        if getattr(ns, "ee_tool", ""):
            flags += _reg_arg("--tool", ns.ee_tool)
    if joint or getattr(ns, "cover_tags", False):
        flags += " --cover-tags"
    return flags


def register(ns, r: Runner) -> int:
    """Fit a joint candidate, or independently verify it before adoption."""
    t = ros_target()
    verify = getattr(ns, "verify", "")
    joint = not getattr(ns, "wrist_only", False)
    if verify and (not joint or ns.plan_only):
        raise VerbError(EXIT_USAGE, "--verify requires a live joint registration")
    flags = registration_flags(ns, joint, verify)
    if joint and not ns.plan_only:
        wake(t, r, ns.arm, page=False, rest=True)

    effective = f"$(sed -n 's/^TATBOT_ROS_EFFECTIVE=//p' {t.root}/stack.env 2>/dev/null)"
    command = f'exec env TATBOT_ROS_EFFECTIVE="{effective}" ros2 run tatbot_calib register{flags}'
    _, out = r.step("register", t.shell(t.in_env(command)))
    if ns.plan_only:   # the reach check prints holds, no {"ok"} line; a failed one has already raised
        return 0
    done = _ok_result(out)
    if joint and ns.adopt and not r.dry and not done.get("adopted"):
        raise VerbError(EXIT_GATE, "registration was not adopted")
    if done.get("adopted"):
        # the owner reads the bundle when it starts: restart it so every frame is stamped with the new world
        r.step("owner", t.shell("sudo systemctl restart tatbot-visiond-d555.service"))
        r.say(f"# adopted on {t.node}: the D555 owner restarted under bundle {done.get('bundle_id', '')[:12]}")
        keep_registration(t, r, ns.arm)
    return 0 if done.get("ok", r.dry) else 3


def keep_registration(t: Target, r: Runner, arm: str) -> None:
    """The adopted registration into this node's REGISTRATIONS (~/tatbot-logs/vision), which `tatbot ros deploy`
    carries to the stack: left behind, the next deploy put the old one back (2026-09-29). The one it replaces is
    kept beside it."""
    if t.local:   # adopt wrote it there itself
        return
    name = f"arm-registration-{arm}-current.json"
    REGISTRATIONS.mkdir(parents=True, exist_ok=True)
    if (REGISTRATIONS / name).is_file() and not r.dry:
        shutil.copy2(REGISTRATIONS / name, REGISTRATIONS / f"{name}.replaced-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    r.step("keep", ["rsync", "-a", t.dest(f"calib/{name}"), str(REGISTRATIONS / name)])
    r.say(f"# {name} kept in {REGISTRATIONS}: the next deploy carries this registration")


def chain(ns, r: Runner) -> int:
    """What an arm's registrations leave, modelled over them on the ros node, where their runs are
    (`tatbot_calib chain`): the wrist tags' seat and the joints' offsets, each scored on runs it was not fitted to.
    Nothing moves; a wrist layout candidate is written to the run log and nothing is adopted."""
    t = ros_target()
    runs = " ".join(shlex.quote(run) for run in ns.runs)
    _, out = r.step("chain", t.shell(t.in_env(f"exec ros2 run tatbot_calib chain {runs}")))
    return 0 if _ok_result(out).get("ok", r.dry) else 1


def calib_apply(ns, r: Runner) -> int:
    """A calib run's or sweep's tip into the fitted cartridge's record on the ROS owner (ros_cartridge adopt), then a
    running stack restarted to plan with it; a calib wristcam run's palette tag seat into this checkout's palette.
    A run that is adopted already changes nothing, which is said, and the stack keeps running.
    With --derive-gauges each wrist gauge's tip follows the adopted tip through its camera's hand-eye (gauge_derive);
    without it the gauges stay and what each would become is said."""
    if not ns.run:
        raise VerbError(EXIT_USAGE, "calib apply needs --run <ros-calib run id>")
    t = ros_target()
    _, text = r.step("candidate", t.shell(f"cat $HOME/tatbot-logs/ros-calib/{shlex.quote(ns.run)}/candidate.json"),
                     capture=True)
    if not r.dry:
        candidate = json.loads(text)
        if "tag_seat" in candidate:   # a calib wristcam run: the palette tag's seat
            return apply_tag_seat(ns, r, candidate)
        ros_busy(t)
    report = owner_cartridge(t, r, "adopt", "--run", ns.run,
                             *(["--across-only"] if getattr(ns, "across_only", False) else []),
                             *(["--derive-gauges"] if getattr(ns, "derive_gauges", False) else []))
    if report is None:
        reload_stack(t, r, "the stack plans with the tip it started with")
        return 0
    if not report.get("changed", True):   # an owner deployed before the key reports every apply as one
        r.say(f"# already adopted: {ns.run} is the {ns.arm} arm's {report['tool_id']} tip on {t.node} "
              f"({report['record']}); nothing changed")
        return 0
    dx, dy, dz = report["moved_mm"]
    along = f" and {dz:+.2f} mm along it" if dz else " (its length kept)"
    r.say(f"# adopted {ns.run}: the {ns.arm} arm's {report['tool_id']} tip moved ({dx:+.2f}, {dy:+.2f}) mm across "
          f"its axis{along}, on {t.node} ({report['record']})")
    for line in gauge_lines(report.get("gauges_followed") or {}):
        r.say(f"# {line}")
    for file in report.get("gauges_installed") or []:
        r.say(f"# {file}: installed as {ns.run} measured it")
    reload_stack(t, r, "the stack plans with the tip it started with")
    for line in report["next"]:
        r.say(f"# next: {line}")
    return 0


def gauge_lines(followed: dict) -> list[str]:
    """What `calib apply` says of each wrist gauge against the tip it adopted (ros_cartridge.follow_gauges)."""
    lines = []
    for role, gauge in followed.items():
        if "why" in gauge:
            lines.append(f"wrist gauge {role}: cannot follow the tip: {gauge['why']}")
            continue
        x, y, z = gauge["tip_moved_cam_mm"]
        height = gauge["along_normal_mm"]
        moved = (f"its tip ({x:+.2f}, {y:+.2f}, {z:+.2f}) mm in its camera"
                 + ("" if height is None else f", {height:+.2f} mm along its plane's normal"))
        lines.append(f"wrist gauge {role}: derived from the tip, {moved}" if gauge["derived"] else
                     f"wrist gauge {role}: kept as measured; --derive-gauges would move {moved}")
    return lines


def apply_tag_seat(ns, r: Runner, candidate: dict) -> int:
    """calib apply of a calib wristcam run: the palette tag's seat it measured, into the design and URDF of the palette
    it measured (palette_tag_adopt), which the seat names."""
    import palette_fit
    import palette_tag_adopt

    arm = candidate.get("gauge", {}).get("arm")
    if arm != ns.arm:
        raise VerbError(EXIT_USAGE, f"run {ns.run} measured on the {arm} arm, not {ns.arm}")
    revision = candidate["tag_seat"].get("palette")
    if revision is None:   # before 2026-12-21 a seat did not say, and either palette may have been on
        raise VerbError(EXIT_USAGE, f"run {ns.run}'s tag seat names no palette: measure it again with calib wristcam")
    palette = palette_fit.spec(REPO, revision)
    design, urdf = REPO / palette.cad_design, palette.urdf_path(REPO)
    design_before, urdf_before = design.read_text(), urdf.read_text()
    try:
        design_text, urdf_text, lines = palette_tag_adopt.apply(candidate, design_before, urdf_before)
    except ValueError as error:
        r.say(f"# not adopted: {error}")
        return 3
    if (design_text, urdf_text) == (design_before, urdf_before):
        r.say(f"# {lines[0]}; nothing changed")
        return 0
    design.write_text(design_text)
    urdf.write_text(urdf_text)
    for line in lines:
        r.say(f"# adopted {ns.run}: {line}")
    r.say(f"# {design.relative_to(REPO)} and {urdf.relative_to(REPO)} changed: commit and land them, `tatbot ros "
          "deploy`, then touch the station again (its fix's yaw moved with the tag)")
    return 0


def palette(ns, r: Runner) -> int:
    """`palette status|load` read or declare the fitted palette's caps on the ROS owner; `palette fit` puts another
    palette on the rig than the fitted tool's, until the next cartridge fit."""
    t = ros_target()
    if ns.action == 'fit':
        if not r.dry:
            ros_busy(t)
        report = owner_report(t, r, 'palette', 'fit', *ns.caps)
        if report is not None:
            print(json.dumps(report, sort_keys=True))
            if not palette_swapped(r, report['before'], report['after']) and report['before'] != report['after']:
                reload_stack(t, r, "the stack places the palette it started with")
        return 0
    argv = ['python3', '-m', 'tatbot_cli.ros_palette', ns.action, *ns.caps]
    for value in ns.level_mm:
        argv.extend(('--level-mm', value))
    command = 'PYTHONPATH="$TATBOT_REPO/scripts/lib:$PYTHONPATH" '+shlex.join(argv)
    return exec_remote(t, command, r, tty=False)


def fitted_palette(r: Runner) -> palette_fit.Palette:
    """The palette on the rig, as the ROS owner has it fitted, described by this checkout's registry; in a dry run
    the one this checkout's tool would fit."""
    report = owner_report(ros_target(), r, 'palette', 'status')
    return palette_fit.spec(REPO, report['palette']['revision'] if report else None)


def palette_swapped(r: Runner, before: str | None, after: str | None) -> bool:
    """Say what a change of palette asks at the rig. True when its relay moved to another node: the stack started
    reading the old one's e-stop there, so it needs `tatbot ros up` again rather than a restart with its own flags."""
    if not before or not after or before == after:
        return False
    old, new = palette_fit.spec(REPO, before), palette_fit.spec(REPO, after)
    r.say(f"# palette: {before} -> {after}: put {after} on the rig in place of {before}")
    if (old.relay.role, old.relay.estop) == (new.relay.role, new.relay.estop):
        return False
    probe = "" if new.relay.probe == palette_fit.USB else " and `--probe`"
    r.say(f"# its e-stop and probe plug into the {new.relay.role} node ({owner(new.relay.role)}): `tatbot ros "
          f"relay-install`{probe} there once, then `tatbot ros up` so the stack reads them")
    return True


# --- supply -------------------------------------------------------------------------------------
SUPPLY = REPO / "ros" / "tatbot_machine_supply"
SUPPLY_FLAGS = (("volts", "--volts"), ("amps", "--amps"), ("hz", "--hz"), ("seconds", "--seconds"))
SUPPLY_DEFAULT_VOLTS = 6.5
SUPPLY_DEFAULT_AMPS = 1.5
BENCH_VOLTS = "5,6,7,8,9,10,11,12"   # the range the machine's own battery offers
BENCH_DWELL_S = 3.0
BENCH_SETTLE_S = 2.5                 # the driver's longest wait for one voltage to settle


def supply_defaults(repo: Path | None = None) -> tuple[float, float]:
    """Configured machine supply (volts, amps) from stack.yaml machine.supply, falling back to Lutin 3RL defaults."""
    path = (repo or REPO) / "ros" / "tatbot_bringup" / "config" / "stack.yaml"
    volts, amps = SUPPLY_DEFAULT_VOLTS, SUPPLY_DEFAULT_AMPS
    try:
        text = path.read_text()
    except OSError:
        return volts, amps
    in_machine = in_supply = False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line:
            continue
        indent = len(line) - len(line.lstrip())
        stripped = line.strip()
        if indent == 0:
            in_machine = stripped == "machine:"
            in_supply = False
        elif in_machine and indent == 2:
            in_supply = stripped == "supply:"
        elif in_supply and indent == 4 and ":" in stripped:
            key, val = (p.strip() for p in stripped.split(":", 1))
            if key == "volts":
                volts = float(val)
            elif key == "amps":
                amps = float(val)
    return volts, amps


def supply_argv(args: list[str]) -> list[str]:
    """The supply's driver on the node its USB is on (the relay node of the palette with the machine switch, the
    palette Pi). That node has no checkout:
    the driver goes down the connection's stdin, so it is always this checkout's."""
    try:
        role = palette_fit.carrying(REPO, "machine").relay.role
    except FileNotFoundError as exc:
        raise VerbError(EXIT_GATE, f"missing palette geometry: {exc.filename}") from exc
    return Target(owner(role)).host(shlex.join(["python3", "-", *args]))


def supply_driver(r: Runner, *args: str, capture: bool = False) -> str:
    _, out = r.step("supply", supply_argv(list(args)), capture=capture, stdin=(SUPPLY / "tatbot_dp100.py").read_text())
    return out


def supply(ns, r: Runner) -> int:
    """`supply`: the tattoo machine's bench supply read, switched and set (ros/tatbot_machine_supply/tatbot_dp100.py),
    or `bench`: each voltage held with the machine running, for the current it draws."""
    if ns.action == "bench":
        return supply_bench(ns, r)
    if ns.action == "on" and not ns.volts:
        volts, amps = supply_defaults()
        flags = ["--volts", f"{volts:g}", "--amps", str(ns.amps or f"{amps:g}")]
    else:
        flags = [part for dest, flag in SUPPLY_FLAGS if (value := getattr(ns, dest)) for part in (flag, value)]
    supply_driver(r, ns.action, *flags, *(["--json"] if ns.json and ns.action == "status" else []))
    return 0


def bench_report(r: Runner, lines: list[str]) -> list[dict]:
    """The bench's table from the sweep's JSON lines: what was left out, then a row a voltage held. Its steps."""
    steps = [json.loads(line)["step"] for line in lines if line.startswith('{"step"')]
    for line in lines:
        if line.startswith('{"skipped"'):
            skipped = json.loads(line)["skipped"]
            r.say(f"left out: {', '.join(f'{v:g}' for v in skipped['volts'])} V, more than the supply's "
                  f"{skipped['volts_in']:g} V input allows ({skipped['volts_max']:g} V)")
    r.say("  set V   mean V    min V   mean A    max A   limited   current ripple (unproven as the needle's rate)")
    for step in steps:
        line = step.get("ripple")
        ripple = f"{line['hz']:g} Hz, {line['amps'] * 1e3:.0f} mA, {line['over_median']}x the median" if line else "-"
        r.say(f"{step['set_volts']:7.2f} {step['volts_mean']:8.3f} {step['volts_min']:8.3f} {step['amps_mean']:8.3f} "
              f"{step['amps_max']:8.3f}   {step['limited']}/{step['readings']}   {ripple}")
    return steps


def supply_bench(ns, r: Runner) -> int:
    """The machine held on from the ros node (machine_hold.py, the session's own switch) while the supply holds each
    voltage and reads what it delivers. The stack must be down: a running session sends the switch `off` every
    period. Nothing moves; the machine runs in the air where the arm stands. The supply is left as it was found."""
    t, d = ros_target(), stack_defaults()
    addr = d.get("machine_addr") or role_lan(palette_fit.carrying(REPO, "machine").relay.role)
    if not addr:
        raise VerbError(EXIT_WRONG_NODE, "the machine switch has no address: stack.yaml machine.addr, or the "
                                         "estop-relay node's `lan` in config/nodes.json")
    volts, dwell = ns.volts or BENCH_VOLTS, float(ns.dwell or BENCH_DWELL_S)
    seconds = len(volts.split(",")) * (dwell + BENCH_SETTLE_S) + 10.0   # the hold's own end, should this node vanish
    hold_args = ["--addr", addr, "--port", d["machine_port"], "--period", d["machine_period_s"],
                 "--confirm", d["machine_confirm_s"], "--seconds", f"{seconds:g}"]
    sweep = ["sweep", "--volts", volts, "--dwell", f"{dwell:g}", "--readings"]
    _, state = r.step("stack", t.host(f"{stack_up(t)} && echo stack=up || echo stack=down"), capture=True)
    if "stack=up" in state:
        raise VerbError(EXIT_BUSY, "the stack is up and its session owns the machine switch: `tatbot ros down`, "
                                   "bench, then `tatbot ros up`")
    r.say(f"[hold] on {t.node}: machine_hold.py {shlex.join(hold_args)}")
    if r.dry:
        r.say(f"[supply] {shlex.join(supply_argv(sweep))}")
        return 0
    t.reachable(r)
    script = (SUPPLY / "machine_hold.py").read_text()
    hold = subprocess.Popen(t.shell(t.in_env(shlex.join(["python3", "-c", script, *hold_args]))), text=True,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        first = hold.stdout.readline().strip()
        r.say(f"[hold] {first}")
        if first != "powered":
            raise VerbError(EXIT_GATE, f"the machine did not start: {first or 'the hold said nothing'}")
        out = supply_driver(r, *sweep, capture=True)
    finally:
        hold.stdin.close()      # the hold asks the machine off when this end closes
        for line in hold.stdout:
            r.say(f"[hold] {line.strip()}")
        code = hold.wait()
    lines = [line for line in out.splitlines() if line.startswith("{")]
    if r.run is not None:
        (r.run.dir / "bench.jsonl").write_text("\n".join(lines) + "\n")
    steps = bench_report(r, lines)
    if code:
        raise VerbError(EXIT_GATE, "the machine stopped during the bench (the hold's lines above say why)")
    r.say(json.dumps({"ok": True, "steps": steps}))
    return 0


def owner_report(t: Target, r: Runner, name: str, *args: str) -> dict | None:
    """scripts/lib/tatbot_cli/ros_<name>.py on the ROS owner, in its ROS environment: its one-line JSON report, or
    VerbError with its refusal. None in a dry run."""
    command = 'PYTHONPATH="$TATBOT_REPO/scripts/lib:$PYTHONPATH" ' + shlex.join(
        ['python3', '-m', f'tatbot_cli.ros_{name}', *args])
    argv = t.shell(t.in_env(command))
    r.say(f"[{name}] {shlex.join(argv)}")
    if r.dry:
        return None
    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode == 255:
        raise VerbError(EXIT_UNREACHABLE, f"no answer from {t.node}: {proc.stderr.strip()[-300:]}")
    try:
        report = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        raise VerbError(1, f"no report from {t.node}: {(proc.stderr or proc.stdout).strip()[-600:]}") from None
    if not report.get("ok"):
        raise VerbError(report.get("code") or 1, report.get("message") or "refused")
    return report


def owner_cartridge(t: Target, r: Runner, *args: str) -> dict | None:
    """scripts/lib/tatbot_cli/ros_cartridge.py on the ROS owner (owner_report)."""
    return owner_report(t, r, "cartridge", *args)


def print_cartridge(report: dict) -> None:
    tip = report["tip"]
    touch = tip.get("touchoff") or {}
    instance = f" ({report['instance']})" if report.get("instance") else ""
    print(f"{report['arm']}: {report['tool_id']}{instance}, fitted {report.get('fitted_utc') or 'before the record'}")
    offset = ", ".join(f"{v * 1000:.3f}" for v in tip["pen_tip_offset_m"])
    print(f"  tip ({offset}) mm: {tip['state']}"
          + (f", {touch.get('method')} ({touch.get('session')}); {touch.get('note')}" if touch.get("session") else ""))
    station = report["station_touch"]
    if station.get("tool_id"):
        print(f"  station touch: {station['tool_id']}, {station['measured_utc']}, height "
              f"{station.get('height_source') or 'from the touches alone'}"
              + ("; before this cartridge was fitted" if station["before_fit"] else ""))
    for task, detail in report.get("ultrasound", {}).items():
        print(f"  {task}: {detail}")
    for role, gauge in report["gauges"].items():
        print(f"  wrist gauge {role}: {gauge['measured_with']}, {gauge['utc']}"
              + (f"; derived from the tip of {gauge['derived']}" if gauge.get("derived") else "")
              + ("" if gauge["current"] else "; not measured with this cartridge"))
    for file, why in (report.get("gauges_left_out") or {}).items():
        print(f"  stored {file.removesuffix('.json')}: not put back, {why}")
    for line in report["next"]:
        print(f"  next: {line}")


def print_modules(report: dict) -> None:
    print(f"Recorded tool {report['tool_id']}, expected module {report['expected_module'] or 'none'}")
    seen = [f"{tag['hub_module']} ({tag['family']} #{tag['id']})" for tag in report["visible_tags"]]
    print("Visible in overhead frame: " + (", ".join(seen) if seen else "no module tag detected"))


def cartridge(ns, r: Runner) -> int:
    """`cartridge status` reads the arm's fitted cartridge on the ROS owner; `cartridge fit` records the one now in the
    mount, then restarts a running stack so it plans with it."""
    t = ros_target()
    if ns.action == "observe":
        if ns.tool or ns.instance:
            raise VerbError(EXIT_USAGE, "cartridge observe takes no tool or instance")
        # Keep the remote command trace out of the machine-readable observation.
        with contextlib.redirect_stdout(sys.stderr) if ns.json and not r.dry else contextlib.nullcontext():
            report = owner_cartridge(t, r, "observe")
        return print_report(report, ns.json, print_modules)
    if ns.action == "fit":
        if not ns.tool:
            raise VerbError(EXIT_USAGE, "cartridge fit needs the cartridge's datasheet id (tatbot tool list)")
        if not r.dry:
            ros_busy(t)
        report = owner_cartridge(t, r, "fit", ns.tool,
                                 *(["--instance", ns.instance] if ns.instance else []))
        palette = (report or {}).get("palette") or {}
        if palette_swapped(r, palette.get("before"), palette.get("after")):
            return print_report(report, ns.json, print_cartridge)   # palette_swapped said to start the stack anew
        if report is None or report.get("changed", True):
            reload_stack(t, r, "the stack plans with the cartridge it started with")
        else:
            r.say(f"# {ns.tool} is the type the stack started with, at its type's tip: the stack keeps running")
    else:
        report = owner_cartridge(t, r, "status")
    return print_report(report, ns.json, print_cartridge)


def print_report(report: dict | None, as_json: bool, render) -> int:
    """An owner's report (none in a dry run), as JSON or as `render` words it."""
    if report is None:
        return 0
    if as_json:
        print(json.dumps(report, sort_keys=True))
    else:
        render(report)
    return 0


def owner_constellation(t: Target, r: Runner, *args: str) -> dict | None:
    """scripts/lib/tatbot_cli/ros_constellation.py on the ROS owner (its ROS environment reads the overhead)."""
    return owner_report(t, r, "constellation", *args)


def print_constellation(report: dict) -> None:
    action = report["action"]
    if action == "forget":
        print(f"{report['site']}: " + ("forgotten" if report["forgot"] else "nothing was kept"))
        return
    if action in ("watch", "unwatch"):
        print_watch(report)
        return
    if action == "status":
        print_constellation_status(report)
        return
    if action == "patch":
        print(f"bare skin at {report['at_mm'][0]:g},{report['at_mm'][1]:g} mm from the crown, {report['tilt_deg']:g} deg "
              f"down a head of {report['radius_mm']:g} mm radius; its page for `ros compile --constellation`: --json")
        return
    record = report["record"]
    patches = " | ".join(", ".join(map(str, p)) for p in record["patches"])
    if action == "enroll":
        ends = (f"; its ends {record['ends'][0]} and {record['ends'][1]}, {record['span_mm']} mm apart"
                if record.get("ends") else "; one patch: the page goes in the clear skin it surrounds")
        print(f"{report['site']}: enrolled {len(record['stickers'])} stickers over {record['frames']} frames, patches "
              f"{patches}{ends}")
        if record.get("strays"):
            print(f"  left out, apart from the limb: {', '.join(map(str, record['strays']))}")
        if record.get("noise"):
            print(f"  left out, read only in passing: {', '.join(map(str, record['noise']))}")
        print(f"  next: hold the limb still where it will be drawn on, then tatbot ros constellation measure "
              f"--site {report['site']}")
        return
    print_measured(report["site"], record["measured"])


def print_constellation_status(report: dict) -> None:
    print(f"the overhead sees {', '.join(map(str, report['in_view'])) or 'no sticker'} now")
    if report.get("watch"):
        print_watch({"action": "status", "watch": report["watch"]})
    for site, kept in report["sites"].items():
        if kept is None:
            print(f"{site}: nothing kept")
            continue
        patches = " | ".join(", ".join(map(str, p)) for p in kept["patches"] or ())
        print(f"{site}: patches {patches}; enrolled {kept['enrolled_utc']}, "
              + (f"measured {kept['measured_utc']} ({kept.get('clear_mm')} mm clear between the patches)"
                 if kept.get("measured_utc") else "not measured")
              + (f"; lies at {kept['limb_deg']:g} deg on the page" if kept.get("limb_deg") is not None else "")
              + (f"; the body tracker has it lying at {kept['tracked_deg']:g} deg on the page"
                 if kept.get("tracked_deg") is not None else ""))
        for patch in kept["now"]["patches"]:
            shown = ", ".join(map(str, patch["in_view"])) or "none"
            print(f"  patch {', '.join(map(str, patch['stickers']))}: in view now {shown}")


def print_watch(report: dict) -> None:
    if report["action"] == "unwatch":
        print("the limb watch " + ("stopped" if report["stopped"] else "was not running"))
    elif report["action"] == "watch":
        print(f"watching for {report['site']}'s limb (pid {report['pid']}, log {report['log']})"
              + (f"; forgot {', '.join(report['forgot'])}" if report.get("forgot") else ""))
    else:
        w = report["watch"]
        print(f"the limb watch ({'running' if w.get('running') else 'not running'}, {w.get('age_s')} s ago): "
              f"{w.get('site')} {w.get('state')}" + (f": {w['note']}" if w.get("note") else "")
              + (f"; stickers {', '.join(map(str, w['stickers']))}" if w.get("stickers") else ""))


def print_measured(site: str, measured: dict) -> None:
    print(f"{site}: measured {len(measured['spread_mm'])} stickers over {measured['frames']} frames, "
          f"still to {max(measured['spread_mm'].values()):.1f} mm"
          + (f"; {measured['clear_mm']} mm of clear skin between the patches along the limb"
             if measured.get("clear_mm") is not None else ""))
    prior = measured.get("prior") or {}
    if prior.get("surface"):
        rise = prior.get("sticker_rise_mm") or {}
        print(f"  prior: the skin's height field covers {prior['coverage'] * 100:.0f}% of the limb's axis band, moved "
              f"{prior.get('surface_shift_mm', 0.0):+.1f} mm onto the stickers; "
              + (f"they sit {min(rise.values()):+.1f} to {max(rise.values()):+.1f} mm from the skin under them"
                 if rise else "no sticker over a measured cell"))
    if measured.get("unseen"):
        print(f"  turned from the overhead here: {', '.join(map(str, measured['unseen']))} (a set-up needs one of "
              "each patch)")


def constellation(ns, r: Runner) -> int:
    """A limb's fiducial constellation on the ROS owner, from the overhead's readings: enroll (the limb moving),
    measure (still), forget, status. Moves nothing."""
    t = ros_target()
    report = owner_constellation(t, r, ns.action, *(["--site", ns.site] if ns.site else []),
                                 *(["--seconds", f"{ns.seconds:g}"] if ns.seconds is not None else []),
                                 *(["--drop", ns.drop] if ns.drop else []),
                                 *(["--width-mm", f"{ns.width_mm:g}", "--height-mm", f"{ns.height_mm:g}"]
                                   if ns.action == "patch" else []),
                                 *(["--fresh"] if getattr(ns, "fresh", False) else []))
    if report is None:
        return 0
    if ns.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print_constellation(report)
    return 0


def reload_stack(t: Target, r: Runner, why: str) -> None:
    """A running stack reads the fitted cartridge and its tip when it starts: restart it with its own flags
    (stack.env), its arms landed first as `up` lands them."""
    if r.dry:
        r.say(f"# then, if the stack runs: {why}, so it restarts with its own flags, its arms landed first")
        return
    if subprocess.run(t.shell(stack_up(t)), capture_output=True).returncode != 0:
        r.say("# the stack is not running: `tatbot ros up` starts it with these")
        return
    r.say(f"# {why}: restarting it with its own flags")
    faulted = land_before_stop(t, r, argparse.Namespace(hold=False))
    restart(t, r)
    for arm in faulted:
        land_after_fault(t, r, arm)


# A still on the palette camera's node: full resolution, focus fixed at the ball, exposure and gain held for the run
# (the change finder compares its stills). The run's first still meters the room (`meter`): a dark room takes
# STILL_MAX, the 60 ms at gain 8 the finders were tuned on, a brighter one its own auto-exposure, never more light
# than that (2026-10-27: a lit venue's stills under STILL_MAX clipped half of each frame and the park read the pen on
# the ball).
# The lens position (dioptres) that puts the probe's ball in focus on the installed camera, found by a sweep of stills:
# sharpness peaks at 12.25-12.5 and is a tenth of that at 14 and beyond. 15 had been the setting, and its stills were
# soft enough that a tip 2-3 mm over the ball could not be judged from them.
LENS_POSITION = 12.5
METER = (f"timeout 60 rpicam-still -n --mode 4624:3472:10 --autofocus-mode manual --lens-position {LENS_POSITION} "
         "--metadata {path} -o /dev/null >/dev/null 2>&1 && cat {path}")
STILL_MAX = (60000, 8.0)   # shutter (us), analogue gain
METER_TMP = "/tmp/tatbot-sweep-meter.json"


def _meter_lux(value) -> str:
    if type(value) not in (int, float):
        return "?"
    try:
        return f"{value:.0f}" if math.isfinite(value) else "?"
    except OverflowError:
        return "?"


def meter(cam: Target, r: Runner) -> tuple[int, float]:
    """The run's shutter (us) and gain: the palette camera's auto-exposure of the scene now, or STILL_MAX when that
    asks for more light or cannot be read."""
    try:
        _, out = r.step("meter", cam.shell(METER.format(path=METER_TMP)), capture=True)
        meta = json.loads(out)
        if not isinstance(meta, dict):
            raise ValueError("expected a metadata object")
        raw_shutter, raw_gain = meta["ExposureTime"], meta["AnalogueGain"]
        if isinstance(raw_shutter, bool) or isinstance(raw_gain, bool):
            raise ValueError("boolean exposure field")
        shutter, gain = int(raw_shutter), float(raw_gain)
        if shutter <= 0 or not math.isfinite(gain) or gain <= 0:
            raise ValueError(f"non-positive exposure ({shutter}, {gain})")
        metered = (shutter, gain)
        exposure = min(metered, STILL_MAX, key=lambda e: e[0] * e[1])
    except (VerbError, ValueError, KeyError, TypeError, OverflowError) as error:
        r.say(f"# meter: {error}; the stills take {STILL_MAX[0]} us at gain {STILL_MAX[1]:g}")
        return STILL_MAX
    lux_note = _meter_lux(meta.get("Lux"))
    r.say(f"# meter: the camera meters {metered[0]} us at gain {metered[1]:g} ({lux_note} lux); "
          f"the stills take {exposure[0]} us at gain {exposure[1]:g}")
    return exposure


# A sweep's stills come from one camera session for the whole run: `rpicam-still --zsl --signal` keeps the
# full-resolution stream running and writes its newest frame on each SIGUSR1, ~0.5 s a still. A fresh rpicam-still
# per hold took 7.6 s (5 s of it the preview's default timeout), and its two copies by way of this node and three ssh
# connections 1.7 s more: 22 holds spent most of the 8 min sweep of 2026-11-18 on stills (measured 2026-11-20). The
# session reads a line on its stdin for each still and answers with the JPEG's size on a line, then its bytes, or
# "0 <why>"; its camera stops when its stdin closes. A frame is whole once its size holds and it ends in the JPEG EOI.
STILL_SESSION = r"""
set -u
dir=$(mktemp -d /tmp/tatbot-stills.XXXXXX)
rpicam-still -n --zsl --signal -t 0 --mode 4624:3472:10 --autofocus-mode manual --lens-position {lens} \
  --shutter {shutter} --gain {gain} -o "$dir/s-%04d.jpg" > "$dir/log" 2>&1 &
cam=$!
trap 'kill -USR2 $cam 2>/dev/null; sleep 0.5; kill $cam 2>/dev/null; rm -rf "$dir"' EXIT
n=0
while read -r _; do
  f=$(printf '%s/s-%04d.jpg' "$dir" "$n"); n=$((n + 1))
  kill -0 $cam 2>/dev/null || {{ echo "0 the camera stopped: $(tail -1 "$dir/log")"; exit 1; }}
  kill -USR1 $cam
  end=$((SECONDS + 15))
  until [ -s "$f" ] && a=$(stat -c %s "$f") && sleep 0.05 && [ "$a" = "$(stat -c %s "$f")" ] \
      && [ "$(tail -c 2 "$f" | od -An -tx1 | tr -d ' ')" = ffd9 ]; do
    [ $SECONDS -ge $end ] && {{ echo "0 no still within 15 s: $(tail -1 "$dir/log")"; exit 1; }}
    sleep 0.02
  done
  stat -c %s "$f"
  cat "$f"
  rm -f "$f"
done
"""
STILL_START_S = 3.0   # the session's camera running before its first still is asked for


class Stills:
    """One sweep's palette-camera stills (STILL_SESSION on the camera's node, opened at the first still with the
    run's metered exposure), each written into `dest` on the ros node over one kept ssh connection: this node reaches
    the camera's node, the ros node holds no key there."""

    def __init__(self, cam: Target, ros: Target, r: Runner):
        self.cam, self.ros, self.r, self.proc = cam, ros, r, None
        self.control = Path(tempfile.mkdtemp(prefix="tatbot-stills-")) / "ros"

    def take(self, dest: str) -> str:
        """One still into `dest`: "ok", or why not."""
        try:
            if self.proc is None:
                self._open(meter(self.cam, self.r))
            self.proc.stdin.write(b"\n")
            self.proc.stdin.flush()
            head = self.proc.stdout.readline().decode().strip()
            size = int(head.split()[0]) if head[:1].isdigit() else 0
            if size <= 0:
                return f"error: the camera session: {head or 'it closed'}"
            data = self.proc.stdout.read(size)
            if len(data) != size:
                return f"error: the camera session sent {len(data)} of {size} bytes"
            if self.ros.local:
                Path(dest).write_bytes(data)
            else:
                subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ControlMaster=auto", "-o",
                                f"ControlPath={self.control}", "-o", "ControlPersist=60", self.ros.ssh,
                                f"cat > {shlex.quote(dest)}"], input=data, check=True, capture_output=True)
        except (OSError, ValueError, VerbError, subprocess.CalledProcessError) as error:
            return f"error: {error}"
        return "ok"

    def _open(self, exposure: tuple[int, float]) -> None:
        script = STILL_SESSION.format(lens=LENS_POSITION, shutter=exposure[0], gain=f"{exposure[1]:g}")
        argv = ["bash", "-c", script] if self.cam.local else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                                                               self.cam.ssh, script]
        self.r.say(f"[stills] the palette camera's session on {self.cam.node}: rpicam-still --zsl --signal, "
                   f"{exposure[0]} us at gain {exposure[1]:g}")
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        time.sleep(STILL_START_S)

    def close(self) -> None:
        if self.proc is not None:
            try:
                with contextlib.suppress(OSError):
                    self.proc.stdin.close()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.proc.wait(timeout=10)
                if self.proc.poll() is None:
                    self.proc.kill()
                    self.proc.wait()
            finally:
                with contextlib.suppress(OSError):
                    self.proc.stdout.close()
        if not self.ros.local:
            subprocess.run(["ssh", "-o", f"ControlPath={self.control}", "-O", "exit", self.ros.ssh],
                           capture_output=True)
        shutil.rmtree(self.control.parent, ignore_errors=True)


def calib_sweep(ns, r: Runner) -> int:
    """`calib sweep`: the fitted tool's tip, contact-free, from turns of joint 7 and tilts about the installed tip
    observed by the palette camera (tatbot_calib.sweep), after a fresh station fix; the stack must be up with the arm
    and --probe. The ros node holds the arm and asks for each still on its stdout; this node takes it on the palette
    camera's node (role estop-relay), copies it into the run and answers on its stdin."""
    return 0 if sweep_run(ns, r).get("ok", r.dry) else 1


def _calib_station_args(t: Target, ns, r: Runner, *, started: float | None = None, hover: bool = False) -> str:
    """Fresh station fix and rest wake, returning `--station ... --run-started ...`."""
    started = time.time() if started is None else started
    opening = station_fix("", r, hover=True) if hover else station_fix("", r)
    wake(t, r, ns.arm, page=False, rest=True)
    return f"--station {opening}/station.json --run-started {started:.3f}"


def palette_camera_unreachable(r: Runner) -> str:
    """Why this node cannot use the palette camera, or "" when it can, or when no node for it is described (the sweep
    then names that itself): the fitted palette carries none, or its node cannot be reached over ssh. The ssh's own
    words (a refused host key, a timeout) are in the step's output above the line."""
    palette = fitted_palette(r)
    if not palette.relay.camera:
        return f"the fitted palette, {palette.revision}, carries no camera"
    try:
        cam = Target(owner(palette.relay.role))
    except VerbError:
        return ""
    if cam.local:
        return ""
    try:
        r.step("palette camera", cam.host("true"))
    except VerbError as error:
        if error.code != EXIT_UNREACHABLE:
            raise
        return f"the palette camera's node {cam.node} cannot be reached from here"
    return ""


def require_palette_camera(r: Runner) -> None:
    """Refuse a pen's contact-free calibration before the arm wakes when this node cannot use the palette's camera."""
    if why := palette_camera_unreachable(r):
        raise VerbError(EXIT_GATE, f"{why}, and a pen is measured by it: the installed calibration stays")


def sweep_run(ns, r: Runner) -> dict:
    t, cam = ros_target(), Target(owner(palette_fit.carrying(REPO, "camera").relay.role))
    station_args = _calib_station_args(t, ns, r)
    tool = f" --tool {shlex.quote(ns.ee_tool)}" if ns.ee_tool else ""
    yaw = f" --yaw={float(ns.heading_deg):g}" if ns.heading_deg else ""
    height = " --height" if ns.action == "height" else ""
    argv = t.shell(t.in_env(f"exec ros2 run tatbot_calib sweep {station_args}{tool}{yaw}{height}"))
    r.say(f"[sweep] {shlex.join(argv)}")
    if r.dry:
        r.say(f"# at the first hold: {shlex.join(cam.shell(METER.format(path=METER_TMP)))}, then one camera "
              "session (STILL_SESSION: rpicam-still --zsl --signal at the metered exposure) for every still, each "
              "copied into the run's stills/ over one kept connection to the ros node")
        return {}
    t.reachable(r)
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    done, stills = {}, Stills(cam, t, r)
    try:
        for line in proc.stdout:
            r.say(line.rstrip("\n"))
            if line.startswith('{"still"'):
                proc.stdin.write(stills.take(json.loads(line)["still"]) + "\n")
                proc.stdin.flush()
            elif line.startswith('{"ok"'):
                done = json.loads(line)
    finally:
        stills.close()
    if proc.wait() == 3:   # a tool the station cannot calibrate, or a height the overhead fix refutes
        raise VerbError(3, f"calib {ns.action} refused (the line above says why)")
    return done


def calib_wristcam(ns, r: Runner) -> int:
    """`calib wristcam`: where a wrist camera (`--camera`, its vision.toml role; the session's by default) sits on the
    tool mount, from the palette's tag seen at several holds, in the frame the station touch placed the ball in
    (tatbot_calib.wristcam), pinned to the pen's end seen in its colour and depth frames when readable; `--adopt`
    installs the camera's gauge file. A convex lens can use --mount-only to fit the camera optically without
    establishing a station touch or a tip."""
    t = ros_target()
    optical = "--mount-only" if getattr(ns, "mount_only", False) else ""
    if getattr(ns, "ball_reference", False):
        optical = "--ball-reference"
    if optical:
        profile = rig_preflight(ns, r, t)
        if not r.dry and (profile["mode"] != "lens" or ns.camera not in profile["cameras"]):
            raise VerbError(EXIT_GATE, f"{optical} requires a fitted convex lens and a mounted --camera")
    station_args = _calib_station_args(t, ns, r, hover=bool(optical))
    extra = (f" --tool {shlex.quote(ns.ee_tool)}" if ns.ee_tool else "") + \
        (f" --camera {shlex.quote(ns.camera)}" if ns.camera else "") + (" --adopt" if ns.adopt else "")
    if getattr(ns, "rig_only", False):
        extra += " --rig-only"
    if optical:
        extra += " " + optical
    _, out = r.step("wristcam", t.shell(t.in_env(f"exec ros2 run tatbot_calib wristcam {station_args}{extra}")))
    return 0 if _ok_result(out).get("ok", r.dry) else 1


def calib_swap(ns, r: Runner) -> int:
    """`calib swap`: after a cartridge swap (`cartridge fit` first), the tip across its axis and every wrist gauge
    from the pen's end as both wrist cameras see it, one pass of holds over the palette (tatbot_calib.swap); adopted on
    the ROS owner (calib_apply's adoption, the run's gauges with its tip) and the stack restarted once to plan with
    them. The station touch, its height, the cameras' hand-eyes and the palette tag's seat stand. A refusal (exit 3)
    adopts nothing and names the step of the full chain it needs."""
    t = ros_target()
    station_args = _calib_station_args(t, ns, r)
    tool = f" --tool {shlex.quote(ns.ee_tool)}" if ns.ee_tool else ""
    held = " --keep-tcp" if getattr(ns, "keep_tcp", False) else ""
    try:
        _, out = r.step("swap", t.shell(t.in_env(f"exec ros2 run tatbot_calib swap {station_args}{tool}{held}")))
    except VerbError as error:
        raise VerbError(error.code, "calib swap refused, nothing adopted (the lines above say why)"
                        if error.code == 3 else str(error)) from None
    if not r.dry:
        done = _ok_result(out)
        if not done.get("ok"):
            return 1
    run = "<swap-run>" if r.dry else done["run_id"]
    return calib_apply(argparse.Namespace(**{**vars(ns), "run": run, "across_only": True}), r)


def calib_cartridge(ns, r: Runner) -> int:
    """`calib cartridge`: the fitted cartridge (`cartridge fit` first) calibrated at the probe station, contact-free:
    the palette camera's sweep measures its tip across its axis, adopted with the installed length (calib apply
    --across-only: the sweep's length read 2.3 mm long on every cartridge, 2026-11-10), then one pass of holds over the
    palette pins both wrist gauges to the pen's end each camera sees at that tip (`swap --keep-tcp`), each reading
    checked against the palette camera's within 1.5 mm. If `calib swap` refuses (exit 3, e.g. split-half spread or
    moved palette), falls back to deriving both wrist gauges from the adopted sweep tip (`calib apply --derive-gauges`)
    so the sweep work is kept."""
    if not r.dry and hasattr(r, "step"):
        t = ros_target()
        require_palette_camera(r)
        report = owner_cartridge(t, r, "status")
        if report and report.get("contact_model") == "convex_lens":
            raise VerbError(EXIT_GATE, "a lens has no pen sweep. Use calib verify for guarded centre touches")
        if report and (report.get("station") or {}).get("before_fit"):
            r.say("# note: station touch predates this cartridge; if calib swap refuses, gauges will be derived from "
                  "the sweep tip (run `tatbot ros setup --from station` before drawing)")
    done = sweep_run(argparse.Namespace(**{**vars(ns), "action": "sweep"}), r)
    if not r.dry and not done.get("ok"):
        return 1
    run = "<sweep-run>" if r.dry else Path(done["run_dir"]).name
    calib_apply(argparse.Namespace(**{**vars(ns), "run": run, "across_only": True, "derive_gauges": False}), r)
    try:
        return calib_swap(argparse.Namespace(**{**vars(ns), "keep_tcp": True}), r)
    except VerbError as error:
        if error.code != 3 or r.dry:
            raise
        if hasattr(r, "say"):
            r.say(f"# calib swap refused ({error}); deriving wrist gauges from sweep {run} instead")
        return calib_apply(argparse.Namespace(**{**vars(ns), "run": run, "across_only": True,
                                                 "derive_gauges": True}), r)


def calib_gauge(ns, r: Runner, ball_height: bool = False) -> int:
    """`calib gauge` checks the wrist gauge's tip along the pen from known heights over the probe body's top
    (tatbot_calib.gaugecal). It uses at least three accepted holds. A mean correction over 3 mm in magnitude is
    refused. Within that limit, a depth-pinned gauge reports the offset and keeps its tip, and an unpinned gauge
    adopts the valid correction. Needs this registration's station touch and its height by the palette camera
    (`calib run --station-only`, `calib height`). Selecting `calib height --camera ROLE` measures the station touch's
    ball height with that wrist camera's installed gauge. Its measured_with must match the fitted tool."""
    t = ros_target()
    station_args = _calib_station_args(t, ns, r)
    extra = (f" --tool {shlex.quote(ns.ee_tool)}" if ns.ee_tool else "") + \
        (f" --camera {shlex.quote(ns.camera)}" if ns.camera else "")
    force = " --force" if not ball_height and getattr(ns, "force", False) else ""
    _, out = r.step("ball height" if ball_height else "gauge", t.shell(t.in_env(
        f"exec ros2 run tatbot_calib gaugecal {station_args}{extra} "
        + ("--ball-height" if ball_height else f"--adopt{force}"))))
    done = _ok_result(out)
    if not ball_height and not r.dry and done.get("ok") and done.get("adopted") is False:
        r.say("# gauge: not adopted (the installed gauge is depth-pinned; pass --force to override)")
    return 0 if done.get("ok", r.dry) else 1


def calib_overhead(ns, r: Runner) -> int:
    """`calib overhead`: the overhead D555 registered through the wrist D405, not the wrist's cube
    (tatbot_calib.overhead): a D555 frame with the arm at rest, the wrist's holds over the palette's tag and its
    views of the fiducial tile on the holder (`--tile`, default `forearm18`), one fit. `--adopt` installs
    it on the ros node, keeps it here for deploys, and restarts what read the old one at start: constellationd, the EE
    tracker and the stack (its stack.env unchanged). The station touch must be made again after."""
    started = time.time()
    t = ros_target()
    tile = getattr(ns, "tile", "") or "forearm18"
    station_args = _calib_station_args(t, ns, r, started=started)
    tool = f" --tool {shlex.quote(ns.ee_tool)}" if ns.ee_tool else ""
    _, out = r.step("overhead", t.shell(t.in_env(
        f"exec ros2 run tatbot_calib overhead {station_args} --tile {shlex.quote(tile)}{tool}"
        + (" --adopt" if ns.adopt else ""))))
    done = _ok_result(out)
    if ns.adopt and done.get("ok"):
        r.step("restart", t.shell("sudo systemctl restart tatbot-constellationd.service tatbot-trackd.service "
                                  "tatbot-ros.service"))
        r.step("ready", t.shell(ready_wait(t.root, ns.arm, False)))   # a setup's next step wakes it at once
        keep_registration(t, r, ns.arm)
        r.say("# adopted: constellationd, the EE tracker and the stack restarted on it; touch the station again "
              "(tatbot ros calib run --station-only, then tatbot ros calib height)")
    return 0 if done.get("ok", r.dry) else 1


def _calib_step(r: Runner, label: str, argv: list[str]) -> tuple[int, str]:
    try:
        return r.step(label, argv)
    except VerbError as error:
        raise VerbError(error.code, "the tool cannot be calibrated on the station probe (the line above says why)"
                        if error.code == 3 else str(error)) from None


def calib_run(ns, r: Runner) -> int:
    """`calib run`: the arm's fitted tool tip across its axis, from side pairs on the station probe at upright yaws
    after a fresh station fix from the overhead D555."""
    return 0 if calib_run_result(ns, r).get("ok", r.dry) else 1


def calib_run_result(ns, r: Runner) -> dict:
    """`calib run`'s own result line: whether it measured, and its run directory on the ros node."""
    started = time.time()
    t = ros_target()
    tool = f" --tool {shlex.quote(ns.ee_tool)}" if ns.ee_tool else ""
    if getattr(ns, "convex_tilts", False):
        tool += " --convex-tilts"
    if ns.action == "verify":
        tool += " --verify-convex"
    _calib_step(r, "check tool", t.shell(t.in_env(f"exec ros2 run tatbot_calib calib check-tool{tool}")))
    station_args = _calib_station_args(t, ns, r, started=started, hover=True)   # the runner refuses a pen on one
    # flag=value: an attitude list or heading that starts with a minus would read as a flag (2026-09-30)
    extra = tool + "".join(f" {flag}={shlex.quote(str(value))}" for flag, value in
                           (("--attitudes", ns.attitudes), ("--heading-deg", ns.heading_deg))
                           if value is not None and value != "") + (" --station-only" if ns.station_only else "")
    _, out = _calib_step(r, "calibrate", t.shell(t.in_env(f"exec ros2 run tatbot_calib calib run {station_args}{extra}")))
    return _ok_result(out)


def calib_flat_lens(ns, r: Runner) -> int:
    """A linear head's four light touches on the palette's touch probe, then its tip adopted. The touches give the
    length only against the ball both wrist cameras saw in the ten minutes before them; without it they give the
    lean alone, and adopting that would mark an unmeasured tip as measured. So then nothing is adopted (exit 1)."""
    done = calib_run_result(ns, r)
    run = "<calib-run>"
    if not r.dry:
        if not done.get("ok"):
            return 1
        run = Path(done["run_dir"]).name
        _, text = r.step("candidate", ros_target().shell(
            f"cat $HOME/tatbot-logs/ros-calib/{shlex.quote(run)}/candidate.json"), capture=True)
        if json.loads(text)["fit"].get("length_measured") is not True:
            raise VerbError(1, "the touches gave the probe's lean but not its length: both wrist cameras have to see "
                               "the touch probe's ball in the ten minutes before them. The installed tip stays")
    return calib_apply(argparse.Namespace(**{**vars(ns), "run": run, "across_only": False, "derive_gauges": False}), r)


def calib(ns, r: Runner) -> int:
    """`calib run`: the arm's fitted tool tip across its axis, from side pairs on the station probe at upright yaws
    after a fresh station fix from the overhead D555. The stack must be up with the arm and --probe. A tool the
    station cannot probe is refused (exit 3) before anything moves. S1 installs the
    station touch used for dips. A completed tip fit writes candidate.json and report.md. `calib
    apply --run ID` adopts that tip as the fitted cartridge's on the ROS owner when asked (calib_apply). `calib
    sweep` measures it contact-free (calib_sweep)."""
    if getattr(ns, "ball_reference", False) and (ns.action != "wristcam" or not ns.camera):
        raise VerbError(EXIT_USAGE, "--ball-reference requires wristcam --camera ROLE")
    if getattr(ns, "mount_only", False) and (ns.action != "wristcam" or not ns.camera):
        raise VerbError(EXIT_USAGE, "--mount-only requires wristcam --camera ROLE")
    if getattr(ns, "palette_probe", None):
        if ns.action != "apply" or any((ns.run, ns.across_only, ns.derive_gauges, ns.adopt, ns.force, ns.camera,
                                        ns.station_only, ns.attitudes, ns.tile, ns.heading_deg)):
            raise VerbError(EXIT_USAGE, "use calib apply --palette-probe JSON on its own")
        t = ros_target()
        if not r.dry:
            ros_busy(t)
        command = t.in_env(f"python3 -m tatbot_calib.palette_probe {shlex.quote(ns.arm)}")
        r.step("palette probe", t.shell(command), stdin=Path(ns.palette_probe).read_text())
        r.say("# refresh the station guard with tatbot ros station before motion")
        return 0
    if getattr(ns, "convex_tilts", False) and (ns.action != "run" or ns.station_only or ns.attitudes):
        raise VerbError(EXIT_USAGE, "--convex-tilts requires calib run without --station-only or --attitudes")
    if ns.action == "verify" and any((ns.station_only, ns.attitudes, ns.adopt, ns.force, ns.run,
                                       ns.across_only, ns.derive_gauges, ns.tile, ns.camera)):
        raise VerbError(EXIT_USAGE, "calib verify takes only a fitted tool and optional --heading-deg")
    if ns.action == "height" and ns.camera:   # the wrist gauge's reading of the ball, not the palette camera's
        return calib_gauge(ns, r, ball_height=True)
    handlers = {"apply": calib_apply, "sweep": calib_sweep, "height": calib_sweep, "wristcam": calib_wristcam,
                "swap": calib_swap, "cartridge": calib_cartridge, "gauge": calib_gauge, "overhead": calib_overhead,
                "run": calib_run}
    return handlers.get(ns.action, calib_run)(ns, r)


# A setup's registration: holds planned from the rest pose's tags (no earlier layout assumed), 40 of them at four
# heights, as the 2026-10-05 re-layout's 38-of-40 registration took them.
SETUP_HOLDS = 40
SETUP_HEIGHTS = (0.10, 0.14, 0.18, 0.22)


SETUP_STEP = re.compile(r"^# setup: (.+?)(?: (\d+\.\d) min)?$")
SETUP_ACTIVITY = re.compile(r"^(\d\d:\d\d:\d\d |hold \d\d|# fit:|# rest prior)")
DRAW_START = re.compile(r"run_start\s+\S+\s+(\d+) ops")   # the stack pads its event column: `run_start  <id>`
DRAW_END = re.compile(r"\brun_end\s+\S+?:\s+(.*)$")
DRAW_PAUSE = re.compile(r"\[\w+\] pause \S+ (.*)$")
DRAW_WAIT = re.compile(r"\[\w+\] page\s+(the page has been lost .*waiting.*)$")
# `client draw` waiting at a cartridge swap for the keypad's Fn+Enter (after its run_end), and the swap it then hands on
DRAW_SWAP = re.compile(r"\[\w+\] cartridge swap \S+ \(\S+\): fit the (\S+), then press Fn\+Enter")
DRAW_SWAPPED_LINE = '{"swapped": '
# A depth hold waits over its stroke for the station keyboard (Fn+S, Fn+W, then Fn+E) until its depth is taken.
DRAW_DEPTH_HOLD = re.compile(r"\[\w+\] pen_trim \S+ ((?:depth hold|depth sample) .*; Fn\+S .*Fn\+E takes the "
                             r"(?:depth|wet trim))$")
# A limb's setup waits for the overhead to see its other sticker patch (a person turning the limb).
DRAW_PATCH_WAIT = re.compile(r"\[\w+\] page\s+(waiting for the limb's other sticker patch: .*)$")
DRAW_PATCH_SEEN = re.compile(r"\[\w+\] page\s+(?:sticker patches in view|scan overhead=)")
DRAW_DEPTH_TAKEN = re.compile(r"\[\w+\] pen_trim \S+ (?:touch|preview|tactile) (?:taken|sample \d+ of \d+ selected)")
DRAW_STEP = re.compile(r"\[\w+\] \d+/\d+ \S+ (plan|travel|descend|draw|lift)$")
# The verbs that run in their own session, so a caller's end cannot stop them partway, and what they are called.
OWN_SESSION = {"setup": "calibration", "draw": "drawing"}


def _option_value(argv: list[str], flag: str) -> str | None:
    """The value of `--flag VALUE` or `--flag=VALUE` in `argv`, or None."""
    if flag in argv[:-1]:
        return argv[argv.index(flag) + 1]
    prefix = f"{flag}="
    return next((arg[len(prefix):] for arg in argv if arg.startswith(prefix)), None)


def draw_run_id(run: str) -> str:
    """The ros node's drawing run for `run`: itself, or, when it names this node's `tatbot ros draw` (what
    `draw --progress` shows; a station agent resumed with that id, 2026-10-13), the run_start its log carries,
    following a failed resume back to the run it resumed."""
    import tatbot_runlog

    seen = set()
    while run not in seen:   # a resume that failed before its run_start names, in its argv, the run it resumed
        seen.add(run)
        local = tatbot_runlog.log_root() / "ros-cli" / run
        with contextlib.suppress(OSError):
            found = re.search(r"run_start\s+(\S+)", (local / "console.log").read_text(errors="replace"))
            if found:
                return found.group(1)
        argv = []
        with contextlib.suppress(OSError, ValueError):
            argv = json.loads((local / "meta.json").read_text()).get("cmd", {}).get("argv", [])
        resumed = _option_value(argv, "--resume")
        if not resumed:
            break
        run = resumed
    return run


def setup_runs(verb: str = "setup", *, pid: int | None = None, limit: int = 3) -> list[Path]:
    """This node's newest `tatbot ros <verb>` runs (setup or draw), newest first (each its ros-cli run directory).
    The kiosk asks every few seconds and the station keeps tens of thousands of these directories, so a run whose
    record does not hold the verb's name is passed over unparsed."""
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


def _read_run_log(log: Path) -> dict:
    """A setup's or draw's console log: steps finished with their minutes, the step under way, the last activity
    line but a land's, the error it ended on; a draw's op count and ops done, how its run ended on the ros node, and why it is
    held now (a pause, or a lost page it waits for) unless a later stroke step moved on, and why the land after it
    left the arm over the skin (`client land`'s result: no lift off the skin planned, the session holds it)."""
    out = {"done": [], "step": None, "last": None, "error": None, "ops": None, "ops_done": 0, "ended": None,
           "held": None, "not_landed": None}
    with contextlib.suppress(OSError):
        for line in log.read_text(errors="replace").splitlines():
            _read_draw_line(line, out)
            m = SETUP_STEP.match(line)
            if m and m.group(2):
                out["done"].append((m.group(1), float(m.group(2))))
            elif m:
                out["step"], out["last"] = m.group(1), None
            elif SETUP_ACTIVITY.match(line) and "] land: " not in line:   # a land is not why the step before it failed
                out["last"] = line.strip()
            elif line.startswith('{"ok": false') and '"landed"' not in line:
                out["last"] = _said_why(line) or out["last"]
            elif line.startswith(("tatbot ros setup: ", "tatbot ros draw: ")):
                out["error"] = line.split(": ", 1)[1].strip()
    return out


def _said_why(line: str) -> str:
    """Why a program on the ros node failed, from its closing JSON line: its `message`, or its `why` list."""
    with contextlib.suppress(ValueError):
        said = json.loads(line)
        return str(said.get("message") or "; ".join(said.get("why") or []))
    return ""


def _read_draw_line(line: str, out: dict) -> None:
    """One console line's share of a draw's state: op count, ops done, how it ended, why it is held. A cartridge
    swap holds after the run_end of the run it stopped (`client draw` waits for Fn+Enter there) until the swap is
    handed on: `--progress` called that wait "running" (2026-11-21). So did a depth hold, which waits over its
    stroke for Fn+S and Fn+E until its depth is taken (2026-12-16: the kiosk said only "running")."""
    if (started := DRAW_START.search(line)) is not None:
        out["ops"] = int(started.group(1))
    if " op_done " in line:
        out["ops_done"] += 1
    if (end := DRAW_END.search(line)) is not None:
        out["ended"], out["held"] = end.group(1).strip(), None
    elif (held := DRAW_PAUSE.search(line) or DRAW_WAIT.search(line)) is not None:
        out["held"] = held.group(1).strip()
    elif (swap := DRAW_SWAP.search(line)) is not None:
        out["held"] = f"cartridge swap: fit the {swap.group(1)}, then press Fn+Enter on the station keyboard"
    elif (depth := DRAW_DEPTH_HOLD.search(line)) is not None:
        out["held"] = f"{depth.group(1)} on the station keyboard"
    elif (patch := DRAW_PATCH_WAIT.search(line)) is not None:
        out["held"] = patch.group(1)
    elif (DRAW_STEP.search(line) or line.startswith(DRAW_SWAPPED_LINE) or DRAW_DEPTH_TAKEN.search(line)
          or DRAW_PATCH_SEEN.search(line)):
        out["held"] = None
    if line.startswith('{"ok": ') and '"landed": [' in line:   # the land `tatbot ros draw` sends once the draw ends
        with contextlib.suppress(ValueError):
            land = json.loads(line)
            out["not_landed"] = None if land.get("ok") else str(land.get("message", "not landed"))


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


def setup_state(run: Path) -> dict:
    """A setup run read from its log: its status (running only while its process lives), minutes since it
    started, the steps finished with their minutes, the step under way, its last activity line and how it ended."""
    import tatbot_runlog

    meta = json.loads((run / "meta.json").read_text())
    status = meta.get("status") or "unknown"
    if status == "running" and not tatbot_runlog._pid_alive((meta.get("node") or {}).get("pid")):
        status = "stopped: its process was killed partway (a closed terminal or a command timeout), not a robot fault"
    started = dt.datetime.fromisoformat(meta["started_at"].replace("Z", "+00:00"))
    ended, log = meta.get("ended_at"), run / "console.log"
    if ended:
        until = dt.datetime.fromisoformat(ended.replace("Z", "+00:00"))
    elif status == "running" or not log.exists():
        until = dt.datetime.now(dt.timezone.utc)
    else:   # died: its last log line
        until = dt.datetime.fromtimestamp(log.stat().st_mtime, dt.timezone.utc)
    read = _read_run_log(log)
    argv = meta.get("cmd", {}).get("argv") or []
    verb = (argv or ["", "setup"])[1:2][0] if meta.get("cmd") else "setup"
    state = {"run": run.name, "verb": verb, "status": status,
             "minutes": round((until - started).total_seconds() / 60.0, 1), "exit_code": meta.get("exit_code"), **read}
    if verb == "draw":
        state["step"] = None if read["ops"] is None else f"{read['ops_done']} of {read['ops']} strokes done"
        state["program"] = draw_program(argv)
        state["resumes"] = _option_value(argv, "--resume")
        state["rehearse"] = "--rehearse" in argv
    elif verb == "setup":
        state["from"] = _setup_from(argv)
        if "--rig-only" in argv:
            state["rig_only"] = True
        state["short"] = any(flag in argv for flag in SHORT_SETUPS)
    return state


# The setups that do not run every step, so SETUP_MIN's total does not say how long they take.
SHORT_SETUPS = ("--rig-only", "--cartridge-only", "--only")

# A running setup asked about again within this, at the same step, answers in one line: the station's small agent
# called --progress 41 times in the first minutes of one setup (10-13).
PROGRESS_REPEAT_S = 120


def print_setup_state(state: dict, *, repeat: bool = False) -> None:
    """A few short lines a small agent repeats as they stand; a running one's say to stop and wait to be asked."""
    what = OWN_SESSION.get(state.get("verb", "setup"), "run")
    if state["status"] == "running":
        if repeat:
            print(f"unchanged: still {state['step'] or 'starting'} ({state['minutes']:.0f} min). Stop here; check "
                  "again only when the person asks.")
            return
        full_setup = state.get("verb", "setup") == "setup" and not state.get("short")
        typical = f" of about {setup_minutes(state.get('from'))}" if full_setup else ""
        print(f"{what} running, {state['minutes']:.0f}{typical} min, now: {state['step'] or 'starting'}")
        if state.get("held"):
            print(f"  HELD: {state['held'][:200]}")
            print("  The arm waits: tell the person this line. Fn+Enter on the station keyboard continues a pause.")
        print("Tell the person it is running and stop here; check again only when they ask.")
        return
    print(f"{what} {state['run']}: {state['status']}, {state['minutes']:.1f} min"
          + (f", {state['step']}" if state.get("verb") == "draw" and state["step"] else ""))
    if state["done"]:
        print("  took: " + ", ".join(f"{label} {minutes:.1f} min" for label, minutes in state["done"]))
    elif state["step"] and state.get("verb") != "draw":
        print(f"  stopped at: {state['step']}" + (f" -- {state['last'][:110]}" if state["last"] else ""))
    if state.get("ended") and state["ended"] != "complete":
        print(f"  ended on the ros node: {state['ended'][:200]}")
    if state.get("not_landed"):
        print(f"  NOT LANDED, the arm holds over the skin: {state['not_landed'][:300]}")
    if state["error"]:
        print(f"  failed: {state['error'][:160]}")


def print_no_run(ns) -> None:
    if ns.json:
        print(json.dumps({"verb": ns.verb, "run": None, "status": "no_run"}))
    else:
        print(f"no {OWN_SESSION[ns.verb]} has run from this computer")


def setup_progress(ns, r: Runner) -> int:
    """Report the newest local setup or draw. Only an actual text poll records when progress was last asked."""
    runs = setup_runs(ns.verb, limit=1)
    if not runs:
        print_no_run(ns)
        return 0
    state = setup_state(runs[0])
    if ns.json:
        print(json.dumps(state, sort_keys=True))
        return 0
    seen, repeat = runs[0] / "progress-asked.json", False
    with contextlib.suppress(OSError, ValueError):
        last = json.loads(seen.read_text())
        repeat = (last.get("step") == state["step"] and last.get("held") == state["held"]
                  and time.time() - float(last.get("t", 0)) < PROGRESS_REPEAT_S)
    if not repeat and not r.dry:
        with contextlib.suppress(OSError):
            seen.write_text(json.dumps({"step": state["step"], "held": state["held"], "t": time.time()}))
    print_setup_state(state, repeat=repeat)
    return 0


# How long `--wait` waits at most when given no time: under an agent shell's ten-minute tool timeout.
WAIT_S = 540.0


def setup_wait(ns, r: Runner) -> int:
    """Follow the newest local setup or draw until it ends, reaches a new hold, or uses its S seconds.
    Report each new step, shortening the last poll interval to the remaining time. Return the run's exit code
    once it ends, or EXIT_BUSY (6) while it runs on. It reads the run's process and its log's state, never one line's
    words: an agent that waited for a draw's last line in a tail of its log sat ten minutes past the finished draw,
    the tail alive after its reader quit (2026-11-21). A hold the wait starts in is said and then waited out, so a
    wait run again once the person is told returns on what happens next."""
    if not math.isfinite(ns.wait) or ns.wait < 0:
        raise VerbError(EXIT_USAGE, f"--wait must be finite and >= 0, not {ns.wait!r}")
    if r.dry:
        r.say(f"# then wait up to {ns.wait:g} s for the newest {OWN_SESSION[ns.verb]} from this computer to end or to "
              "hold for a person")
        return 0
    runs = setup_runs(ns.verb)
    if not runs:
        print_no_run(ns)
        return 0
    run, deadline, said = runs[0], time.monotonic() + ns.wait, None
    state = setup_state(run)
    waived = state["held"]   # the hold this wait started in
    while state["status"] == "running":
        waived = waived if state["held"] else None
        if (state["step"], state["held"]) != said and not ns.json:
            said = state["step"], state["held"]
            print(f"{time.strftime('%H:%M:%S')} {state['step'] or 'starting'}"
                  + (f"; HELD: {state['held'][:200]}" if state["held"] else ""), flush=True)
        remaining = deadline - time.monotonic()
        if (state["held"] and state["held"] != waived) or remaining <= 0:
            break
        time.sleep(min(1.0, remaining))
        state = setup_state(run)
    print_wait_state(ns, run, state, held_anew=bool(state["held"]) and state["held"] != waived)
    if state["status"] != "running":
        return int(state["exit_code"]) if state["exit_code"] is not None else 1
    return EXIT_BUSY


def print_wait_state(ns, run: Path, state: dict, *, held_anew: bool) -> None:
    """How `--wait` left the run: ended (as `--progress` says it), held for a person, or still running."""
    if ns.json:
        print(json.dumps({**state, "held_anew": held_anew}, sort_keys=True))
    elif state["status"] != "running":
        print_setup_state(state)
    elif held_anew:
        print(f"{OWN_SESSION[ns.verb]} {run.name} HELD: {state['held'][:300]}")
        print("  The arm waits for a person: tell them this line; `--wait` again follows the run on from it.")
    else:
        print(f"{OWN_SESSION[ns.verb]} {run.name} still running after {ns.wait:g} s, now: {state['step'] or 'starting'}"
              + (f"; held since before this wait: {state['held'][:200]}" if state["held"] else "")
              + f". Wait again: tatbot ros {ns.verb} --wait")


def setup_detach(ns, r: Runner) -> int:
    """Start this setup in its own session, so the caller's end cannot stop it partway: on 10-13 the station agent's
    tool timeout (opencode's ten minutes) killed three setups mid-touch, twice after --detach existed, because
    the agent left it out. Then, unless --detach, follow its log here until it ends and return its exit code; a
    caller killed meanwhile stops only the following. `--progress` reads it from anywhere on this node."""
    verb = ns.verb
    if verb == "draw" and not (ns.program and Path(ns.program).expanduser().exists()):
        raise VerbError(EXIT_USAGE, f"draw needs an existing program file, not {ns.program!r}")
    active = next(((run, state) for v in OWN_SESSION for run in setup_runs(v)
                   if (state := setup_state(run))["status"] == "running"), None)
    if active:
        run, state = active
        raise VerbError(6, f"a {state['verb']} is already running ({run.name}): "
                           f"tatbot ros {state['verb']} --progress")
    if r.dry:
        r.say(f"# then refuse (exit 6) while the ros node runs {BUSY_WITH}")
        r.say(f"# then run this {verb} in its own session" + (", and return" if ns.detach else ", following its log"))
        return 0
    ros_busy(ros_target())
    if verb == "setup" and ns.hardware == "real":   # said to whoever asked, before any run starts
        refuse_pressed_stops(ns, ros_target(), r)
        if {"wrist", "tool"} & set(ns.only):   # both look at the palette first; a covered tag stopped them minutes in
            land_before_stop(ros_target(), r, argparse.Namespace(hold=False))   # an arm a stop left hanging can hide it
            station_fix("", r, hover=True, tries=1)
    argv = [sys.executable, str(Path(__file__).resolve()), verb, "--child",
            *[a for a in sys.argv[sys.argv.index(verb) + 1:] if a != "--detach"]]
    before = {run.name for run in setup_runs(verb)}
    child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
    for _ in range(40):
        new = [run for run in setup_runs(verb, pid=child.pid) if run.name not in before]
        if new:
            break
        time.sleep(0.25)
    else:
        raise VerbError(1, f"the {verb} did not start a run log in 10 s")
    if ns.detach:
        full_setup = verb == "setup" and not any(getattr(ns, flag, False) for flag in ("rig_only", "cartridge_only",
                                                                                       "only"))
        minutes = setup_minutes(getattr(ns, "start", None)) if full_setup else None
        return detach_report(new[0], verb, minutes, child=child)
    return setup_follow(new[0], child=child)


# How long `--detach` watches the run it started before returning. A resume handed the station's id failed 20 s in
# while the agent, told "started in the background", said it was drawing (2026-10-14, three times); a draw reaches
# the ros node (run_start) about 15 s in, after the wake.
DETACH_WATCH_S = {"draw": 60.0, "setup": 45.0}
# Each setup step's minutes, in order (2026-10-22, the station agent's runs): a resumed setup takes those from its
# step on (a page alone 2.4 min, told "about 35"). A deploy first, when the stack runs an older build, adds its build.
SETUP_MIN = {"register": 12, "overhead": 10, "station": 6, "height": 2, "gauge": 13, "page": 3}


def setup_minutes(start: str | None) -> int:
    keys = list(SETUP_MIN)
    return sum(SETUP_MIN[k] for k in keys[keys.index(start or "register"):])


def _child_state(run: Path, child: subprocess.Popen | None) -> dict:
    if child is not None:
        child.poll()   # reap an exited child before setup_state checks whether its PID lives
    return setup_state(run)


def detach_report(run: Path, verb: str, minutes: int | None = None, *, child: subprocess.Popen | None = None) -> int:
    """Watch a detached run until it has really started (a draw the ros node took) or ended, or for its verb's
    DETACH_WATCH_S; print that and return its exit code (0 while it runs on)."""
    what, deadline = OWN_SESSION[verb], time.monotonic() + DETACH_WATCH_S[verb]
    while True:
        try:
            state = _child_state(run, child)
        except (OSError, ValueError, KeyError):
            state = None
        if state is not None and state["status"] != "running":
            code = state["exit_code"]
            if not isinstance(code, int) or (code == 0 and state["status"] != "ok"):
                code = 1
            if code:
                print(f"the {what} did NOT start: it ended at once.")
            print_setup_state(state)
            return code
        taken = verb == "draw" and state is not None and state["ops"] is not None
        remaining = deadline - time.monotonic()
        if taken or remaining <= 0:
            break
        time.sleep(min(1.0, remaining))
    if state is None:
        print(f"Could not read the status of {what} run {run.name}. Check `tatbot ros {verb} --progress`.")
        return 1
    now = state["step"] or "starting"
    print(f"{what} started in the background: run {run.name}"
          + (f"; it takes about {minutes} min" if minutes else "")
          + (f"; the ros node took it, {state['ops']} ops" if taken else f"; now: {now}") + ".")
    if verb == "draw" and not taken:
        print("Waiting for the ros node to acknowledge the drawing.")
    if state.get("held"):
        print(f"  HELD: {state['held'][:200]}")
    print(f"Follow it with `tatbot ros {verb} --progress`.")
    return 0


# A calibration step or an arm run in flight on the ros node, whichever node started it: a setup from the workstation
# and one from the station agent ran at once on 10-13, the second restarting the stack under the first's registration.
# ARM_RUNS are the session client's verbs that run the arm. Its others (status, wake, land, decide, cancel) are the
# calls a verb makes around a run, `up`'s and a draw's own among them, and matching one would refuse the verb itself.
ARM_RUNS = ("draw", "touch", "jog", "inspect", "views")
ROS_RUNS = f"install/tatbot_calib/lib/tatbot_calib/|tatbot_session client ({'|'.join(ARM_RUNS)})"
ROS_BUSY = f"pgrep -af '{ROS_RUNS}' | grep -v pgrep | head -1"
BUSY_WITH = f"a calibration step or an arm run ({', '.join(ARM_RUNS)})"


def ros_busy(t: Target, *, stuck: str = "") -> None:
    """Exit 6 when the ros node is running a calibration step or an arm run (ARM_RUNS). `stuck` ends the refusal
    with the caller's way past a run that is stuck."""
    proc = subprocess.run(t.shell(ROS_BUSY), capture_output=True, text=True)
    if proc.returncode == 255:
        raise VerbError(EXIT_UNREACHABLE, f"no answer from {t.node}: {proc.stderr.strip()[-300:]}")
    if proc.stdout.strip():
        what = proc.stdout.split(None, 1)[-1].strip()[:120]
        raise VerbError(6, f"{t.node} is already running a calibration step or an arm run ({what}): wait for it, or "
                           f"`tatbot ros setup --progress` where it was started{stuck}")


# --- the rig turn (tatbot_cli/rig_turn.py) -------------------------------------------------------
# The verbs that deploy to the rig, restart its stack, move its arm or switch what a run reads and drives. The forms
# of them that only read a run or a record are not arm verbs (holds_turn).
TURN_VERBS = ("deploy", "up", "down", "draw", "touch", "jog", "inspect", "views", "station", "register", "setup",
              "calib", "cartridge", "supply", "palette")
TURN_READS = {"cartridge": ("status", "observe"), "supply": ("status", "watch"), "palette": ("status", "load")}
NEVER_RAN = (EXIT_USAGE, EXIT_WRONG_NODE, EXIT_UNREACHABLE, EXIT_BUSY)   # the exits of a verb that never reached the rig


def arm_verb(ns) -> bool:
    """Whether this call is one of TURN_VERBS in a form that acts: not a draw's or a set-up's `--progress` or
    `--wait` (they read a run), not the `status` of a record."""
    if ns.verb not in TURN_VERBS or getattr(ns, "progress", False) or getattr(ns, "wait", None) is not None:
        return False
    if getattr(ns, "due", False):
        return False
    return getattr(ns, "action", None) not in TURN_READS.get(ns.verb, ())


def holds_turn(ns) -> bool:
    """Whether this call runs inside the rig turn: an arm verb on the real rig, not a dry run, not a sim lane's."""
    return arm_verb(ns) and not ns.dry_run and sim_lane(getattr(ns, "hardware", None)) is None


def turn_who(named: str | None = None) -> str | None:
    try:
        return rig_turn.who(named)
    except ValueError as error:
        raise VerbError(EXIT_USAGE, str(error)) from None


def turn_ask(t: Target, request: dict) -> dict:
    """One request to the rig turn. An arm node that does not answer is exit 5, as for any verb."""
    try:
        return rig_turn.ask(t, {**request, "by": fleet.this_node(fleet.load(REPO)) or ""})
    except ConnectionError as error:
        raise VerbError(EXIT_UNREACHABLE, str(error)) from None


def turn_begin(t: Target, me: str | None, verb: str) -> bool:
    """Before an arm verb: exit 6 under another session's turn. A named session's own turn starts or goes on, and
    whether this call started it is returned. The turn is an agreement between sessions, never an interlock: when
    its file cannot be read the verb runs, and says so."""
    try:
        answer = turn_ask(t, {"do": "use", "holder": me, "seconds": rig_turn.GRACE_S, "last": verb})
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as error:
        print(f"tatbot ros {verb}: the rig turn could not be read, going on without it ({error})", file=sys.stderr)
        return False
    if answer["refused"]:
        raise VerbError(EXIT_BUSY, rig_turn.refusal(answer["turn"], answer["now_s"]))
    return bool(answer.get("started"))


def turn_end(t: Target, me: str, verb: str, *, drop: bool) -> None:
    """After a named session's arm verb: its turn runs rig_turn.GRACE_S from now, or, when the verb never reached
    the rig and had started the turn itself, ends. A turn that cannot be written stops nothing."""
    request = {"do": "release", "holder": me} if drop else \
        {"do": "use", "holder": me, "seconds": rig_turn.GRACE_S, "last": verb}
    try:
        answer = turn_ask(t, request)
    except (VerbError, RuntimeError, subprocess.TimeoutExpired, OSError) as error:
        print(f"tatbot ros {verb}: the rig turn was not renewed ({error})", file=sys.stderr)
        return
    if answer["refused"]:
        print(f"tatbot ros {verb}: the rig was taken over while this ran: it is "
              f"{rig_turn.describe(answer['turn'], answer['now_s'])}", file=sys.stderr)


def in_turn(ns, body) -> int:
    """`body`, a verb's own run, inside the rig turn when the verb is an arm verb (holds_turn). Under another
    session's turn it is refused, exit 6, before anything runs. A named session's own turn starts or goes on with
    the verb and lasts rig_turn.GRACE_S past its end, so the seconds between two of its runs are its too. A verb
    that never reached the rig (NEVER_RAN) leaves no turn that it started."""
    if not holds_turn(ns):
        if ns.dry_run and arm_verb(ns) and sim_lane(getattr(ns, "hardware", None)) is None:
            print("# an arm verb: refused (exit 6) under another session's rig turn (tatbot ros turn)")
        return body()
    t, me = ros_target(), turn_who()
    started = turn_begin(t, me, ns.verb)
    if not me:   # on stderr: a verb's stdout may be one JSON document
        print(f"tatbot ros {ns.verb}: this session has no name on the rig ({rig_turn.ENV}=<name>): it holds no turn, "
              "and nothing keeps another session off between its runs", file=sys.stderr)
    code = None
    try:
        code = body()
        return code
    except VerbError as error:
        code = error.code
        raise
    finally:
        if me:
            turn_end(t, me, ns.verb, drop=started and code in NEVER_RAN)


TURN_WAYS = {"take": 'once he has given you the rig, `tatbot ros turn take "<why>" --over` takes it',
             "release": "`tatbot ros turn release --over` ends it"}


def turn_request(ns, me: str | None) -> dict:
    """What a `turn` call asks of the turn's file. A take or a release by a session with no name, a take that does
    not say what for, and minutes out of range are usage errors."""
    if ns.action == "show":
        return {"do": "read"}
    if not me:
        raise VerbError(EXIT_USAGE, f"name the session that {ns.action}s the rig: --as <name> or {rig_turn.ENV}=<name>")
    if ns.action == "release":
        return {"do": "release", "holder": me, "over": ns.over}
    if not ns.why.strip():
        raise VerbError(EXIT_USAGE, 'say what the rig is taken for: tatbot ros turn take "<why>"')
    if not 0 < ns.minutes <= rig_turn.MAX_MINUTES:
        raise VerbError(EXIT_USAGE, f"--minutes is over 0 and at most {rig_turn.MAX_MINUTES:g}, not {ns.minutes:g}")
    return {"do": "take", "holder": me, "why": ns.why.strip(), "seconds": ns.minutes * 60, "over": ns.over}


def turn(ns, r: Runner) -> int:
    """`turn`: whose the rig is. `turn take "<why>"`: this session has it for --minutes, whatever its arm verbs
    do, and --over replaces another session's turn. `turn release`: it ends. Exit 6 when another session holds it."""
    t = ros_target()
    if t.container:
        raise VerbError(EXIT_USAGE, "a sim lane has no rig turn: the lane is its session's own")
    request = turn_request(ns, turn_who(ns.holder))
    if r.dry:
        r.say(f"# the rig turn on {t.node}: {json.dumps(request, sort_keys=True)}")
        return 0
    try:
        answer = turn_ask(t, request)
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as error:
        raise VerbError(1, f"the rig turn could not be read: {error}") from None
    if ns.json:
        print(json.dumps(answer, sort_keys=True))
    stands = "the rig is " + rig_turn.describe(answer["turn"], answer["now_s"])
    if answer["refused"]:
        raise VerbError(EXIT_BUSY, f"{stands}: wait for it, or ask the owner; {TURN_WAYS[ns.action]}")
    if not ns.json:
        r.say(stands + (" (no turn was held)" if ns.action == "release" and not answer.get("was") else ""))
    return 0


def setup_follow(run: Path, *, child: subprocess.Popen | None = None) -> int:
    """Print a setup run's log as it grows until the run ends; its exit code (1 when its process died)."""
    log, seen = run / "console.log", 0
    while True:
        state = _child_state(run, child)
        with contextlib.suppress(OSError):
            text = log.read_text(errors="replace")
            print(text[seen:], end="", flush=True)
            seen = len(text)
        if state["status"] != "running":
            return int(state["exit_code"]) if state["exit_code"] is not None else 1
        time.sleep(1.0)


def setup(ns, r: Runner) -> int:
    """An arm, the D555, the palette and the constellation page measured afresh, as after setting the rig up anywhere: nothing
    from an earlier layout is assumed. The stack restarts with a fixed page and the probe (a stale registration
    put a tracked page at z 195 mm, where the holds' joint fallback refused them all, 2026-10-05), registers the arm
    from the hub and palette, checks reserved views, restarts on the constellation page,
    then touches the station probe (calib run --station-only, its
    opening fix included), measures the ball's height and the wrist gauge, sets the page up from the wrist camera and
    lands the arm. Each step stops the setup when it fails, but for a gauge reading its holds do not agree on, which
    keeps the installed gauge. The arm lands either way. With --cartridge-only it runs `calib cartridge` alone, the
    fitted pen's short step after a swap, and restarts, registers and touches nothing else. With --only it measures
    the named parts alone (setup_only)."""
    if getattr(ns, "only", None):
        return setup_only(ns, r)
    t = ros_target()
    stack = setup_stack(ns, t, r)
    timings = []
    cartridge_only = getattr(ns, "cartridge_only", False)
    if cartridge_only:
        require_palette_camera(r)   # before anything wakes the arm

    timed = _timed_steps(r, timings)
    rig_only = getattr(ns, "rig_only", False)
    if rig_only and not r.dry:
        deploy_if_behind(t, r)
    # A rejected tool/palette pairing must not even issue a landing command.
    profile = rig_preflight(ns, r, t) if rig_only else None
    steps = [] if cartridge_only else setup_steps(ns, r, t, stack, profile)
    try:
        if cartridge_only:
            timed("measure the fitted pen with the palette camera", lambda: calib(
                parser().parse_args(["calib", "cartridge", "--ee-tool", ns.ee_tool or ""], namespace=argparse.Namespace(
                    arm=ns.arm)), r))
        else:
            if not rig_only and not r.dry:
                deploy_if_behind(t, r)
            run_setup_steps(ns, steps, timed)
    finally:
        finish_setup(ns.arm, t, r, timings, profile)
    if profile and not r.dry:
        roles = ", ".join(profile["cameras"])
        r.say(f"# rig: calibrated {roles} with {profile['tool']}. The fitted tip is unchanged.")
        if profile["mode"] == "lens":
            r.say("# lens: camera mounts saved separately. Absolute apex height remains unverified.")
        elif profile["mode"] == "optical":
            r.say("# marker: contact-free. A new tip needs a separate palette-camera sweep.")
    return 0


def _timed_steps(r: Runner, timings: list):
    """Runs one labelled step: said before, timed into `timings`, and a failing exit code raised as the step's."""
    def timed(label, body):
        started = time.monotonic()
        r.say(f"# setup: {label}")
        code = body() or 0
        timings.append((label, time.monotonic() - started))
        if code:
            raise VerbError(code, f"{label} failed (exit {code})")
    return timed


def setup_only(ns, r: Runner) -> int:
    """`setup --only`: the named parts alone (calib_due.PARTS), by only_steps. A tool or palette the ROS owner rejects
    stops it before anything moves, and so does a stack that will not start; after that the arm lands either way."""
    t = ros_target()
    stack = setup_stack(ns, t, r)
    profile = rig_preflight(ns, r, t)
    if "tool" in ns.only and profile["mode"] in ("tube", "optical"):
        require_palette_camera(r)   # before anything wakes the arm
    start, *measures = only_steps(ns, r, t, stack, profile)
    timings = []
    timed = _timed_steps(r, timings)
    timed(*start)
    try:
        for label, body in measures:
            timed(label, body)
    finally:
        finish_setup(ns.arm, t, r, timings, profile)
    if not r.dry:
        r.say(f"# measured {', '.join(part for part in calib_due.PARTS if part in ns.only)} with {profile['tool']}")
    return 0


# What `setup --due` asks the ros node for: the dates of the calibrations in force and what has been seen since.
CALIB_READ = Path(__file__).with_name("calib_read.py")


def read_calibrations(t: Target, r: Runner, arm: str) -> dict:
    """calib_read.py's report on the arm's installed calibrations; sent on stdin, so it waits for no deploy."""
    argv = t.host(f"python3 - {shlex.quote(arm)} {shlex.quote(t.root_arg + '/calib')}")
    _, out = r.step("calibrations", argv, capture=True, stdin=CALIB_READ.read_text())
    return _ok_result(out)


def setup_due(ns, r: Runner) -> int:
    """`setup --due`: each part of the arm's calibration, when it was measured and whether it is due (calib_due).
    It reads files alone."""
    import tool_spec
    import wrist_cameras

    t = ros_target()
    if not r.dry:
        r.say = lambda text: None   # the rows only
    read, cartridge = read_calibrations(t, r, ns.arm), owner_cartridge(t, r, "status")
    if r.dry:
        return 0
    kind = tool_spec.load_tool(cartridge["tool_id"], REPO).kind
    blocked = "" if kind == "ultrasound_probe" else palette_camera_unreachable(r)
    rows = calib_due.overview(read, cartridge, kind, wrist_cameras.mounted_for_arm(REPO, ns.arm), blocked,
                              dt.datetime.now(dt.timezone.utc))
    if ns.json:
        print(json.dumps({"tool_id": cartridge["tool_id"], "parts": rows}))
        return 0
    for row in rows:
        detail = f" ({row['detail']})" if row.get("detail") else ""
        print(f"{row['state']:<8} {row['part']:<9} {row['name']}: {row['why']}{detail}; about {row['minutes']} min")
    due = [row["part"] for row in rows if row["state"] == "due"]
    print(f"run what is due: tatbot ros setup --only {' '.join(due)}" if due else "nothing is due")
    return 0


def finish_setup(arm, t: Target, r: Runner, timings, profile) -> None:
    """Land after any attempted sequence and report the current gauge status for pen setups. An arm that a pressed stop
    holds cannot land; it is left for the next start, which lands it, and the run ends without the landing's wait."""
    try:
        held = not r.dry and held_by_stop(t, r, arm)
    except VerbError:
        held = False   # its state could not be read: try the landing all the same
    if held:
        r.say(f"# {arm} holds where it is: the emergency stop is pressed")
    elif not r.dry:
        try:
            r.step(f"land {arm}", _land_cmd(t))
        except VerbError as error:
            r.say(f"# {arm} did not land ({error}); "
                  "it holds (tatbot ros decide land)")
    for label, seconds in timings:
        r.say(f"# setup: {label} {seconds / 60:.1f} min")
    if not r.dry and (not profile or profile["mode"] == "tube"):
        for line in measured_lines(t, r):
            r.say(f"# measured: {line}")


def setup_stack(ns, t: Target, r: Runner) -> dict:
    """The `up` flags setup's restarts share; inherits running hardware mode when --hardware is omitted."""
    hardware = ns.hardware
    if hardware is None and not r.dry:
        state = _probe_arms(t, r)
        for token in (state.get("effective") or "").split():
            if token.startswith("hardware="):
                val = token.split("=", 1)[1]
                if val in ("mock", "fake", "real"):
                    hardware = val
                    break
    return {"hardware": hardware, "estop": ns.estop, "relay_addr": ns.relay_addr,
            "probe": True,
            "no_touch": False, "rerun": ns.rerun, "hold": False}


def rig_preflight(ns, r: Runner, t: Target) -> dict:
    """Resolve the fitted tool on the ROS owner and bind every subsequent measurement to it."""
    stated = f" --tool {shlex.quote(ns.ee_tool)}" if ns.ee_tool else ""
    _, out = r.step("rig profile", t.shell(t.in_env(f"exec ros2 run tatbot_calib calib check-tool --rig-only{stated}")))
    profile = _ok_result(out)
    if r.dry:
        return {"mode": "preview", "cameras": []}
    if not profile.get("ok") or profile.get("mode") not in ("tube", "lens", "optical") or not profile.get("cameras"):
        raise VerbError(EXIT_GATE, "no supported rig calibration profile from the ROS owner")
    ns.ee_tool = profile["tool"]
    r.say(f"# rig: {ns.ee_tool}, {profile['profile']}, {profile['caps']} ink caps, "
          f"cameras {', '.join(profile['cameras'])}")
    return profile


def preview_rig(r: Runner) -> None:
    r.say("# The ROS owner selects the procedure from its fitted tool and palette at execution time.")
    r.say("# Needle tube: ink-cap palette required, station touches, palette-camera height and gauge checks.")
    r.say("# Convex ultrasound: lens touches and camera mounts. Markers: contact-free views.")
    r.say("# Each mounted wrist camera: fit on the palette, compare to the D555 and adopt. Finally land.")


def rig_measurements(ns, profile: dict, calib_step) -> list:
    """The station and both camera fits form one resumable unit with fresh station observations."""
    mode = profile["mode"]
    steps = []
    if mode in ("tube", "lens"):
        label = "touch the station with the convex lens" if mode == "lens" else "touch the station with the tube"
        steps.append(("station", label, calib_step("run", station_only=True, heading_deg=ns.heading_deg)))
    if mode == "tube":
        steps.append(("station", "measure the ball's height with the palette camera", calib_step("height")))
    for role in profile["cameras"]:
        steps.append(("station", f"fit {role} and check the palette against the D555",
                      calib_step("wristcam", camera=role, adopt=True)))
        if mode == "tube":
            steps.append(("station", f"check {role} against the measured probe height", calib_step("gauge", camera=role)))
    return steps


def only_steps(ns, r: Runner, t: Target, stack: dict, profile: dict) -> list:
    """(label, body) for each step of `setup --only`, its parts in calib_due's order. The first starts the drawing
    software when it is down. No holder, page or sticker takes part."""
    def calib_step(action, **given):
        fields = {"run": "", "arm": ns.arm, "ee_tool": ns.ee_tool, "attitudes": "", "station_only": False, "camera": "",
                  "adopt": False, "force": False, "across_only": False, "derive_gauges": False, "tile": "",
                  "heading_deg": "" if ns.heading_deg is None else f"{ns.heading_deg:g}"}
        return argparse.Namespace(**{**fields, "action": action, **given})

    def started(page):
        return lambda: up(argparse.Namespace(**stack, page=page, if_needed=page != "fixed"), r)

    overhead = "overhead" in ns.only
    steps = [("start the drawing software", started("fixed" if overhead else "constellation"))]
    if r.dry:
        r.say("# The ROS owner names the fitted tool and its wrist cameras at execution time.")
        r.say("# overhead: the installed registration's tour again, planned from its fit, adopted when it passes.")
        r.say("# wrist: each wrist camera's mount from views of the palette's tag, adopted.")
        r.say("# tool: a linear ultrasound head's face on the touch probe, its length adopted; a convex head's installed")
        r.say("#   fit checked; a pen or marker by the palette's camera, contact-free. Finally land.")
        return steps
    if overhead:
        steps += [("calibrate the overhead camera", lambda: register(repeat_registration(t, r, ns), r)),
                  ("restart the drawing software", started("constellation"))]
    if "wrist" in ns.only:
        steps += wrist_steps(ns, r, profile, calib_step)
    return steps + (tool_steps(r, profile, calib_step) if "tool" in ns.only else [])


# The tour's own flags in a registration's command line; the rest of it is how that run was planned and adopted.
TOUR = (("--center", 2), ("--table-z", 1), ("--spread", 1), ("--heights", "+"), ("--max-holds", 1), ("--holds", 1))


def repeat_registration(t: Target, r: Runner, ns) -> argparse.Namespace:
    """`register`'s arguments for the arm's installed registration over again: its own tour, which the arm could reach
    where it stands and whose views passed, planned from its own fit. A plan from the stickers seen at rest needs the
    arm to show them there, which it does not at every layout."""
    installed = read_calibrations(t, r, ns.arm).get("overhead")
    if not installed:
        raise VerbError(EXIT_GATE, "the overhead camera was never calibrated to this arm: tatbot ros setup --rig-only")
    parse = argparse.ArgumentParser(add_help=False)
    for flag, count in TOUR:
        parse.add_argument(flag, nargs=None if count == 1 else count, type=int if "holds" in flag else float)
    tour, _ = parse.parse_known_args(installed["argv"])
    return argparse.Namespace(**vars(tour), arm=ns.arm, ee_tool=ns.ee_tool, prior=installed["run"], adopt=True,
                              plan_only=False, wrist_only=True, cover_tags=False, verify="")


def wrist_steps(ns, r: Runner, profile: dict, calib_step) -> list:
    """Each wrist camera's mount: a lens's from views of the palette's tag alone, another tool's as `--rig-only` does."""
    if profile["mode"] != "lens":
        def rig_step(action, heading_deg=None, **given):   # calib_step has the setup's heading
            return lambda: calib(calib_step(action, rig_only=True, **given), r)
        return [(label, body) for _, label, body in rig_measurements(ns, profile, rig_step)]
    return [(f"calibrate {role.replace('_', ' camera ')}",
             lambda role=role: calib(calib_step("wristcam", camera=role, mount_only=True, adopt=True), r))
            for role in profile["cameras"]]


def tool_steps(r: Runner, profile: dict, calib_step) -> list:
    """The fitted tool alone against the palette. An ultrasound probe: both wrist cameras see the touch probe's ball, then
    the probe's face touches it. A linear head's length is adopted; a convex head's installed fit is checked and stays
    (`calib verify`), since a new one is reviewed by hand (`calib run --convex-tilts`). A pen or a marker: `calib
    cartridge`, by the palette's camera."""
    if profile["mode"] != "lens":
        return [("measure the fitted pen with the palette camera", lambda: calib(calib_step("cartridge"), r))]
    looks = [(f"look at the palette's touch probe with {role.replace('_', ' camera ')}",
              lambda role=role: calib(calib_step("wristcam", camera=role, ball_reference=True, adopt=True), r))
             for role in profile["cameras"]]
    touch = (("touch the palette's touch probe with the ultrasound probe", lambda: calib_flat_lens(calib_step("run"), r))
             if profile["profile"] == "flat-lens" else
             ("check the ultrasound probe on the palette's touch probe", lambda: calib(calib_step("verify"), r)))
    return [*looks, touch]


def setup_steps(ns, r: Runner, t: Target, stack: dict, profile=None) -> list:
    """(--from key or None, label, body) for each setup step, in order: a failed step names its key, so a re-run
    starts there instead of re-registering (three setups re-ran ten minutes of registration for a later step's
    failure, 2026-10-16)."""

    def calib_step(action, station_only=False, adopt=False, heading_deg=None, camera=""):
        return lambda: calib(argparse.Namespace(action=action, run="", arm=ns.arm, ee_tool=ns.ee_tool, attitudes="",
                                                heading_deg="" if heading_deg is None else f"{heading_deg:g}",
                                                station_only=station_only, camera=camera, adopt=adopt,
                                                rig_only=profile is not None), r)

    height_by_gauge: list[str] = []   # the session camera's role once its gauge read the ball's height

    def touch_the_page():
        wake(t, r, ns.arm)
        return run_cancellable(t, "exec ros2 run tatbot_session client touch", r)

    registration = [
        ("register", "restart with a fixed page", lambda: up(argparse.Namespace(**stack, page="fixed"), r)),
        ("register", "register the arm to the D555", lambda: register(argparse.Namespace(
            arm=ns.arm, center=None, table_z=None, spread=None, heights=list(SETUP_HEIGHTS), max_holds=None,
            prior=getattr(ns, "prior", "") or "rest", holds=SETUP_HOLDS, adopt=True, plan_only=False,
            cover_tags=True, ee_tool=ns.ee_tool, verify=getattr(ns, "verify", "")), r)),
        (None, "restart on constellation", lambda: up(argparse.Namespace(**stack,
                                                                         page="constellation", if_needed=True), r)),
    ]
    if profile is not None:
        if r.dry:
            return registration + [("station", "measure the rig with the fitted tool", lambda: preview_rig(r))]
        return registration + rig_measurements(ns, profile, calib_step)
    if getattr(ns, "tile", "") or getattr(ns, "start", None) == "overhead":
        registration.append(("overhead", "register the D555 through the wrist", lambda: calib_overhead(argparse.Namespace(
            arm=ns.arm, ee_tool=ns.ee_tool, tile=getattr(ns, "tile", "") or "forearm18", adopt=True), r)))
    return registration + [
        # the touch's heading is every dip's and rinse's after it: stated, or scored by calib run (reach.choose_heading)
        ("station", "touch the station probe", calib_step("run", station_only=True,
                                                          heading_deg=getattr(ns, "heading_deg", None))),
        # the touch finds the ball across; its height comes from the palette camera (sweep --height): a needle
        # cartridge's touch never measures it, and dips aimed by its guess went too deep (2026-10-13)
        ("height", "measure the ball's height", lambda: setup_height(r, calib_step, height_by_gauge)),
        ("gauge", "measure the wrist gauge on the probe's top",
         lambda: setup_gauge(ns, r, t, calib_step, height_by_gauge)),
        ("page", "set the page up", touch_the_page),
    ]


def setup_height(r: Runner, calib_step, by_gauge: list[str]) -> int:
    """Setup's ball height: the palette camera's (calib height), or, when this node cannot reach the camera's, the
    session camera's wrist gauge (calib height --camera), whose role then goes into `by_gauge`. The palette camera's
    stills come through this node (Stills): from one that could not reach the camera's, the sweep woke the arm and
    stopped at its first still (2026-12-06, no host key for it there). The gauge stands in as `calib height --camera`
    does by hand (2026-11-21)."""
    why = palette_camera_unreachable(r)
    if not why:
        return calib_step("height")()
    role = stack_defaults().get("session_camera", "")
    if not role:
        raise VerbError(EXIT_UNREACHABLE, f"{why}, and the stack names no session camera whose gauge stands in")
    r.say(f"# setup: {why}: the wrist gauge {role} measures the ball's height instead "
          f"(tatbot ros calib height --camera {role})")
    code = calib_step("height", camera=role)()
    if not code:
        by_gauge.append(role)
    return code


def setup_gauge(ns, r: Runner, t: Target, calib_step, by_gauge: list[str]) -> int:
    """Setup's wrist gauge on the probe's top (calib gauge), or the installed gauge kept when `by_gauge` says the
    ball's height is a wrist gauge's own reading: calib gauge fits only against the palette camera's height."""
    if by_gauge:
        r.say(f"# setup: the ball's height is the wrist gauge {by_gauge[0]}'s own reading, which the gauge is never "
              "fitted against: the installed gauge stays")
        return 0
    # A camera's first gauge file is the wrist hand-eye's (calib wristcam --adopt): calib gauge refines a file it
    # reads with, and the xArm's cameras came with none (2026-11-08). The session camera's is named by its role.
    role = stack_defaults().get("session_camera", "")
    _, have = r.step("gauge file", t.shell(f'test -f "$HOME"/tatbot-ros/calib/wrist-gauge-{shlex.quote(ns.arm)}-'
                                            f"{shlex.quote(role)}.json && echo yes || echo no"), capture=True)
    if not r.dry and have.strip() == "no":
        code = calib_step("wristcam", adopt=True)()
        if code:
            return code
    # A reading its holds do not agree on (exit 3) keeps the installed gauge: the probe's top reads 1-4 mm apart
    # within one still hold (the arm moved under 0.25 mm), which no person at the station can fix (2026-10-16 and
    # 10-22 setups stopped here, the page never set up).
    try:
        return calib_step("gauge")()
    except VerbError as error:
        if error.code != 3:
            raise
    r.say("# setup: the gauge's new reading was not adopted (the line above says why); the installed gauge stays")
    return 0


def run_setup_steps(ns, steps: list, timed) -> None:
    """Each step from --from on (the constellation restart always: a resumed setup loads the newest build on the page it
    measures); a failed one says how to resume at it."""
    keys = [key for key, _, _ in steps if key]
    start = keys.index(getattr(ns, "start", None) or "register")
    for key, label, body in steps:
        if key is not None and keys.index(key) < start:
            continue
        try:
            timed(label, body)
        except VerbError as error:
            if key is None:
                raise
            raise VerbError(error.code, f"{error}; once fixed, resume from this step: tatbot ros setup "
                                        f"{shlex.join(resume_flags(ns))} --from {key} --detach") from error


def resume_flags(ns) -> list[str]:
    """The flags a setup was started with, for the line that resumes it."""
    out = []
    for flag, value in (("--hardware", ns.hardware), ("--estop", ns.estop), ("--relay-addr", ns.relay_addr)):
        if value:
            out += [flag, value]
    if getattr(ns, "rig_only", False):
        out.append("--rig-only")
        if getattr(ns, "prior", ""):
            out += ["--prior", ns.prior]
        if ns.ee_tool:
            out += ["--ee-tool", ns.ee_tool]
        if ns.heading_deg is not None:
            out.append(f"--heading-deg={ns.heading_deg:g}")
    if getattr(ns, "verify", ""):
        out += ["--verify", ns.verify]
    return out + (["--rerun"] if ns.rerun else [])


def deploy_if_behind(t: Target, r: Runner) -> None:
    """Deploy this checkout first when the ros node runs an older commit of it: a setup on 2026-10-16 ran on a
    build without the previous night's dip safeguards. A ros node that runs a commit this checkout does not have
    (newer, or deployed from elsewhere) is left alone and named: deploying from here would take it back."""
    here = revision().split()[0]
    _, there = r.step("deployed", t.shell(f"head -1 {t.root}/repo/REVISION 2>/dev/null; true"), capture=True)
    there = there.strip().split()[0] if there.strip() else ""
    if not there or there == here:
        return
    behind = subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", there, here]).returncode == 0
    if behind:
        r.say(f"# the ros node runs {there[:12]}, older than this checkout's {here[:12]}: deploying it first")
        deploy(argparse.Namespace(no_build=False, units=False, clean=False), r)
    else:
        r.say(f"# the ros node runs {there[:12]}, which this checkout ({here[:12]}) does not have: left as it is "
              "(git pull here, or deploy from the newer checkout)")


def measured_lines(t: Target, r: Runner) -> list[str]:
    """What positions the needle, each as measured (when, by what) or not: the fitted cartridge's tip, the ball's
    height (the station touch) and each wrist camera's tip (its gauge file), from the ROS owner's record. A setup
    that passed says nothing about a number it did not measure (2026-10-13: a 3RL tip and gauge stood in for the
    11RL through many passing setups)."""
    import probe_calibration_adopt

    try:
        report = owner_cartridge(t, r, "status")
    except VerbError as error:
        return [f"the fitted cartridge could not be read ({error})"]
    tip, touch = report["tip"], report["tip"].get("touchoff") or {}
    length = "measured" if touch.get("note") == probe_calibration_adopt.LENGTH_NOTE else "NOT measured (the installed one)"
    lines = [f"{report['tool_id']}'s tip across its axis: {tip['state']}, {touch.get('method', '?')} "
             f"({touch.get('session', '?')}); its length {length}"]
    for role, gauge in report["gauges"].items():
        how = f"derived from {gauge['derived']}'s tip, not measured, for" if gauge.get("derived") else "measured with"
        lines.append(f"wrist camera {role}'s tip: " + (f"{how} {gauge['measured_with']} ({gauge['utc']})"
                                                       if gauge["current"] else
                                                       f"NOT measured with this cartridge ({gauge['measured_with']}, "
                                                       f"{gauge['utc']})"))
    # what is still unmeasured, not why a step failed: a setup that stopped at the height step printed this, and it
    # was read as the needle stopping it (2026-12-06)
    lines.append("ball height: " + (report["station_touch"].get("height_source")
                                    or "NOT measured, the station touch's own (a needle's touch never trips on the ball's top): "
                                       "tatbot ros calib height, or calib height --camera ROLE through a wrist gauge"))
    return lines


def decide(ns, r: Runner) -> int:
    return exec_remote(ros_target(), f"exec ros2 run tatbot_session client decide {ns.decision}",
                       r, tty=False)


def logs(ns, r: Runner) -> int:
    if ns.what in ("show", "tail") and not ns.run_id:
        raise VerbError(EXIT_USAGE, f"logs {ns.what} needs a run id")

    def command(tool: str) -> str:
        return {"last": f"{tool} last {ns.workflow}", "list": f"{tool} list {ns.workflow}",
                "show": f"{tool} show {shlex.quote(ns.run_id or '')}",
                "tail": f"{tool} tail -f {shlex.quote(ns.run_id or '')}"}[ns.what]

    if ns.workflow == "ros-cli":  # LOGGED and draw wrapper runs live where they ran: here
        argv = shlex.split(command(shlex.quote(sys.executable) + " " + shlex.quote(str(REPO / "scripts/lib/tatbot_runlog.py"))))
        r.say(f"[local] {shlex.join(argv)}")
        if r.dry:
            return 0
        os.execvp(argv[0], argv)
    t = ros_target()
    return exec_remote(t, f"exec {command(f'python3 {t.root}/repo/scripts/lib/tatbot_runlog.py')}",
                       r, tty=ns.what == "tail", in_env=False)


def replay(ns, r: Runner) -> int:
    """A draw or touch run's bag into Rerun, on the ros node in its own ROS domain (replay_run.py)."""
    t = ros_target()
    args = [ns.run_id, "--rate", str(ns.rate), *(["--no-viewer"] if ns.no_viewer else [])]
    return exec_remote(t, f"exec python3 {t.root}/repo/ros/tatbot_bringup/scripts/replay_run.py {shlex.join(args)}",
                       r, tty=False)


def tool_words() -> dict[str, list[str]]:
    """Each datasheet's kind and short name: "Convex head", "Kasimir Felt-Tip Marker"."""
    import tool_spec

    words = {}
    for tool_id in tool_spec.list_tools(REPO):
        spec = tool_spec.load_tool(tool_id, REPO)
        name = spec.display_name.split(" (")[0].rsplit(", ", 1)[-1]
        words[tool_id] = [spec.kind, name[:1].upper() + name[1:]]
    return words


def history(ns, r: Runner) -> int:
    """What the arm has done, from its own run records. The reader (tatbot_run_history.py) goes down the connection's
    stdin, as the supply's driver does, so it is this checkout's and waits for no deploy."""
    t = ros_target()
    asked = json.dumps({"calib": f"{t.root_arg}/calib", "tools": tool_words(), "kept": ns.kept})
    argv = t.shell(f"nice -n 19 python3 - {shlex.quote(asked)}", tty=False)
    if not r.dry:
        r.say = lambda text: None         # the rows only: the command holds every tool's name
    _, out = r.step("history", argv, capture=True, stdin=(REPO / "scripts" / "lib" / "tatbot_run_history.py").read_text())
    if r.dry:
        return 0
    rows = json.loads(next(line for line in reversed(out.splitlines()) if line.startswith('{"history"')))["history"]
    if ns.type:
        rows = [row for row in rows if row["type"] == ns.type]
    if ns.json:
        print(json.dumps({"history": rows}))
        return 0
    for row in rows:
        codes = " ".join(used["run_id"][-4:] for used in row.get("calibrations") or [] if used["run_id"]) or row.get("state") or "-"
        print(f"{row['run_id']}  {row['type']:<11}  {row.get('site') or '-':<13}  {row['seconds'] or 0:6.0f} s  "
              f"{row['ended']:<11}  {codes:<11}  {row['title'] or '-'}")
    return 0


def scan_report(ns, r: Runner) -> int:
    """A probe run's scan: <run>/scan/ written on the ros node beside its bag (scan_report.py, whose last line names
    it), then copied to <fetch>/<run id>/ at the ros node's capped rate, unless --no-fetch. `--list` prints the
    newest probe runs as JSON instead."""
    t = ros_target()
    script = f"{t.root}/repo/ros/tatbot_bringup/scripts/scan_report.py"
    if ns.list:
        return exec_remote(t, f"exec python3 {script} --list", r, tty=False, in_env=False)
    if not ns.run_id:
        raise VerbError(EXIT_USAGE, "scan-report needs a run id, or --list")
    args = [ns.run_id, *(["--surface-now"] if ns.surface_now else [])]
    rc, out = r.step("report", t.shell(t.in_env(f"python3 {script} {shlex.join(args)}"), tty=False))
    if rc or ns.no_fetch or r.dry:
        return rc
    made = re.search(r"^scan-report: (/\S+/scan) ", out, re.M)
    if not made:
        r.say("scan-report: the report did not name its files")
        return 1
    local = Path(ns.fetch).expanduser() / ns.run_id
    local.mkdir(parents=True, exist_ok=True)
    source = f"{made.group(1) if t.local else f'{t.ssh}:{made.group(1)}'}/"
    cap = [] if t.local else [f"--bwlimit={fleet.ROS_COPY_KIBPS}"]
    code, _ = r.step("fetch", ["rsync", "-rt", *cap, source, f"{local}/"])
    if code == 0:
        r.say(f"scan-report: {local}/report.html")
    return code


def probe_dests() -> list[str]:
    """The probe relay's reader: the ros node's driver, on PROBE_PORT."""
    nmap = fleet.load(REPO)
    name = owner("ros")
    return [f"{nmap[name]['lan']}:{PROBE_PORT}"] if nmap[name].get("lan") else []


def probe_install(ns, r: Runner, palette: palette_fit.Palette) -> None:
    """The station probe's relay on a palette with the probe on a GPIO line: the same script as its own instance,
    directory and unit, so that installing or restarting it never touches the e-stop relay. Frames go to every --dest
    (default probe_dests). A Pico's probe comes with its e-stop, from the one relay `relay-install` installs."""
    gpio = palette.relay.probe
    if gpio == palette_fit.USB:
        raise VerbError(EXIT_USAGE, f"{palette.revision}'s probe is on its Pico with the e-stop: `tatbot ros "
                                    "relay-install` installs the one relay for both")
    dests = ns.dest or probe_dests()
    if not dests:
        raise VerbError(EXIT_USAGE, "no --dest, and the ros node has no `lan` in config/nodes.json")
    args = (f"--probe {gpio} --probe-touched {palette.relay.probe_touched}" + "".join(f" --dest {d}" for d in dests)
            + (f" --bind {ns.bind}" if ns.bind else ""))
    install_instance(r, palette, "probe", args, PROBE_UNIT, "tatbot station probe relay (PRB1 -> UDP)")


def _install_relay_unit(t: Target, r: Runner, sources: tuple[Path, ...], template: str, unit: str, args: str,
                        *, description: str | None = None) -> None:
    """Copy relay files over ssh and install, enable and restart their systemd unit."""
    r.step("dir", t.shell(f"mkdir -p {t.root}"))
    for source in sources:
        r.step(f"copy {source.name}", t.shell(f"cat > {t.root}/{source.name}"), stdin=source.read_text())
    desc = f'-e "s|^Description=.*|Description={description}|" ' if description else ""
    r.step("unit", t.shell(
        f"sed -e \"s|@USER@|$USER|g\" -e \"s|@DIR@|{t.root}|g\" -e \"s|@ARGS@|{args}|g\" "
        f"{desc}{t.root}/{template} "
        f"| sudo tee /etc/systemd/system/{unit} >/dev/null && sudo systemctl daemon-reload "
        f"&& sudo systemctl enable {unit} && sudo systemctl restart {unit} && sleep 1 "
        f"&& systemctl is-active {unit}"))


def install_instance(r: Runner, palette: palette_fit.Palette, name: str, args: str, unit: str,
                     description: str) -> None:
    """The relay script as its own instance, directory and unit on the palette's relay node, so that installing or
    restarting it never touches the e-stop relay."""
    t = Target(owner(palette.relay.role), root=f"~/tatbot-{name}-relay")
    r.say(f"# {name} relay on {t.node}: {t.root_arg}/tatbot_estop_relay.py {args}")
    relay = REPO / "ros/tatbot_estop_relay"
    _install_relay_unit(t, r, (relay / "tatbot_estop_relay.py", relay / f"{RELAY_UNIT}.in"),
                        f"{RELAY_UNIT}.in", unit, args, description=description)


def machine_install(ns, r: Runner) -> None:
    """The tattoo machine's switch, on the palette that carries it: commands from the ros node's `lan` only, the
    e-stop from the e-stop relay over that node's loopback (estop_dests)."""
    d, palette = stack_defaults(), palette_fit.carrying(REPO, "machine")
    gpio, lan = palette.relay.machine, fleet.load(REPO)[owner("ros")].get("lan")
    if not lan:
        raise VerbError(EXIT_USAGE, f"the ros node {owner('ros')} has no `lan` in config/nodes.json to take commands from")
    args = (f"--machine {gpio} --from {lan} --listen {d.get('machine_port', 7642)} "
            f"--estop-port {d.get('machine_estop_port', 7643)} --timeout {d.get('machine_timeout_s', 0.2)}")
    install_instance(r, palette, "machine", args, MACHINE_UNIT, "tatbot tattoo machine switch (MCH1 -> GPIO)")


def keys_install(r: Runner) -> None:
    """The station keyboard's relay on the station node: its drawing keys to the keypad node at the ros node's
    `lan` and stack.yaml keypad.port."""
    lan, port = fleet.load(REPO)[owner("ros")].get("lan"), stack_defaults().get("keypad_port")
    if not lan:
        raise VerbError(EXIT_USAGE, f"the ros node {owner('ros')} has no `lan` in config/nodes.json to send keys to")
    if not port or port == "0":
        raise VerbError(EXIT_USAGE, f"{STACK_YAML} keypad.port is 0: the stack runs no keypad node to send keys to")
    t, args = Target(owner("station"), root="~/tatbot-keys-relay"), f"--dest {lan}:{port}"
    r.say(f"# keys relay on {t.node}: {t.root_arg}/tatbot_keys_relay.py {args}")
    relay = REPO / "ros/tatbot_keys_relay"
    _install_relay_unit(t, r, (relay / "tatbot_keys_relay.py", relay / f"{KEYS_UNIT}.in"),
                        f"{KEYS_UNIT}.in", KEYS_UNIT, args)


def arm_estop_port() -> int | None:
    """The UDP port e-stop nodes use when the profile e-stop is this relay
    (driver.estop_device `udp://[HOST]:PORT?from=...`); None for a serial e-stop or no profile."""
    import tatbot_profile
    try:
        device = str((tatbot_profile.load(REPO).get("driver") or {}).get("estop_device") or "")
    except tatbot_profile.ProfileError:
        return None
    return (urllib.parse.urlsplit(device).port or UDP_PORT) if device.startswith("udp://") else None


def estop_dests(palette: palette_fit.Palette) -> list[str]:
    """Send the heartbeat to the ROS driver, the tattoo machine switch over loopback where the palette carries it,
    and the e-stop nodes when the hardware profile selects UDP."""
    nmap = fleet.load(REPO)
    lan = nmap[owner("ros")].get("lan")
    dests = [f"{lan}:{UDP_PORT}"] if lan else []
    port = arm_estop_port()
    for name in fleet.nodes_with(nmap, "estop") if port else []:
        if not nmap[name].get("lan"):
            raise VerbError(EXIT_USAGE, f"{name} reads the e-stop relay (its profile e-stop is udp) but has no "
                                        "`lan` in config/nodes.json")
        dests.append(f"{nmap[name]['lan']}:{port}")
    if palette.relay.machine:
        dests.append(f"127.0.0.1:{stack_defaults().get('machine_estop_port', 7643)}")
    return list(dict.fromkeys(dests))


def relay_install(ns, r: Runner) -> None:
    ros = owner("ros")
    if ns.bind and not re.fullmatch(r"[0-9.]+", ns.bind):
        raise VerbError(EXIT_USAGE, f"--bind wants the relay node's IPv4 source address, not {ns.bind!r}")
    if ns.keys:
        keys_install(r)
        return
    if ns.machine:
        machine_install(ns, r)
        return
    palette = fitted_palette(r)
    if ns.probe:
        probe_install(ns, r, palette)
        return
    dests = ns.dest or estop_dests(palette)
    if not dests:
        raise VerbError(EXIT_USAGE, f"no --dest and the ros node {ros} has no `lan` in config/nodes.json")
    gpio = "" if palette.relay.estop == palette_fit.USB else palette.relay.estop
    pico_probe = palette.relay.probe == palette_fit.USB   # the Pico's PRB1 lines, to the probe's reader
    args = (f"{f'--gpio {gpio}' if gpio else '--device /dev/tatbot-estop'}" + "".join(f" --dest {d}" for d in dests)
            + ("".join(f" --probe-dest {d}" for d in probe_dests()) + f" --probe-touched {palette.relay.probe_touched}"
               if pico_probe else "")
            + f"{f' --bind {ns.bind}' if ns.bind else ''}")
    t = Target(owner(palette.relay.role), root="~/tatbot-estop-relay")
    r.say(f"# relay on {t.node}: {t.root_arg}/tatbot_estop_relay.py {args} (each reader accepts frames only from "
          f"the relay's address: tatbot ros up --estop udp --relay-addr <it>)")
    r.step("dir", t.shell(f"mkdir -p {t.root}"))
    relay = REPO / "ros/tatbot_estop_relay"
    for source in (relay / "tatbot_estop_relay.py", relay / f"{RELAY_UNIT}.in", REPO / UDEV_RULE):
        # over the ssh pipe: the relay node needs nothing but ssh, python3 and sudo
        r.step(f"copy {source.name}", t.shell(f"cat > {t.root}/{source.name}"), stdin=source.read_text())
    if not gpio:   # a Pico's /dev/tatbot-estop
        r.step("udev", t.shell(install_udev(f"{t.root}/{Path(UDEV_RULE).name}")))
    r.step("unit", t.shell(
        f"sed -e \"s|@USER@|$USER|g\" -e \"s|@DIR@|{t.root}|g\" -e \"s|@ARGS@|{args}|g\" "
        f"{t.root}/{RELAY_UNIT}.in "
        f"| sudo tee /etc/systemd/system/{RELAY_UNIT} >/dev/null && sudo systemctl daemon-reload "
        f"&& sudo systemctl enable {RELAY_UNIT} && sudo systemctl restart {RELAY_UNIT} && sleep 1 "
        f"&& systemctl is-active {RELAY_UNIT}"))


# --- entry --------------------------------------------------------------------------------------
def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tatbot ros", description=__doc__.split("\n\n")[0])
    p.add_argument("--dry-run", action="store_true", help="print every command; run nothing")
    sub = p.add_subparsers(dest="verb", required=True)
    s = sub.add_parser("deploy")
    s.add_argument("--no-build", action="store_true")
    s.add_argument("--units", action="store_true")
    s.add_argument("--clean", action="store_true")
    s = sub.add_parser("up")
    s.add_argument("--hardware", choices=("mock", "fake", "real", "sim"))
    s.add_argument("--config", help="hardware sim: the run's stack.yaml on the ros-sim owner")
    s.add_argument("--estop", choices=("none", "serial", "udp"))
    s.add_argument("--relay-addr")
    s.add_argument("--page", choices=("fixed", "constellation"))
    s.add_argument("--probe", action="store_true")
    s.add_argument("--no-touch", action="store_true")
    s.add_argument("--rerun", action="store_true")
    s.add_argument("--hold", action="store_true", help="restart a running stack without landing its arms first")
    s.add_argument("--no-wait", action="store_true", help="return right after systemctl restart without waiting for client status")
    s = sub.add_parser("down")
    s.add_argument("--router", action="store_true")
    s.add_argument("--hold", action="store_true", help="stop without landing the arms first")
    s = sub.add_parser("status")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("page")
    s.add_argument("--seconds", type=float, default=5.0)
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("compile")
    s.add_argument("design", nargs="+")
    s.add_argument("--ee-tool")
    s.add_argument("--speed")
    s.add_argument("--inks")
    s.add_argument("--max-segment-s")
    s.add_argument("--max-stroke-mm")
    s.add_argument("--min-stroke-mm")
    s.add_argument("--mark-width-mm")
    s.add_argument("--join-mm")
    s.add_argument("-o", "--out")
    s.add_argument("--at")
    s.add_argument("--width")
    s.add_argument("--site")
    s.add_argument("--constellation")
    s.add_argument("--keep-region")
    s.add_argument("--after", action="append")
    s.add_argument("--wiped", action="store_true")
    s.add_argument("--allow-borrowed-dip", action="store_true")
    s = sub.add_parser("draw")
    s.add_argument("program", nargs="?")
    s.add_argument("--detach", action="store_true")
    s.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--progress", action="store_true")
    s.add_argument("--wait", type=float, nargs="?", const=WAIT_S, metavar="S")
    s.add_argument("--json", action="store_true")
    s.add_argument("--at")
    s.add_argument("--width")
    s.add_argument("--site")
    s.add_argument("--constellation")
    s.add_argument("--speed")
    s.add_argument("--ee-tool")
    s.add_argument("--from-op")
    s.add_argument("--resume")
    inspect_group = s.add_mutually_exclusive_group()
    inspect_group.add_argument("--inspect", dest="inspect", action="store_const", const=True, default=None)
    inspect_group.add_argument("--no-inspect", dest="inspect", action="store_const", const=False)
    s.add_argument("--rehearse", action="store_true",
                   help="draw it in the air: the pen held over the page, the machine off, no dips, no inspection")
    s.add_argument("--standoff-mm", dest="standoff_mm", type=float,
                   help="with --rehearse: the pen this far over the measured page (default motion.yaml pen.hover)")
    s.add_argument("--dry-dips", dest="dry_dips", metavar="CAP",
                   help="with --rehearse: keep the program's dips, each to this cap's hover and back (L1 ... S10)")
    s.add_argument("--real-dips", dest="real_dips", action="store_true",
                   help="with --rehearse: keep the program's dips and rinses, each into its own cap, the machine off")
    s.add_argument("--trim-mm", dest="trim_mm", type=float,
                   help="start the run's cartridge at this pen trim, mm (- is deeper): no race for Fn+S before line 1")
    s.add_argument("--depth-hold", dest="depth_hold", action="store_true",
                   help="start the run at a depth hold over its first stroke: Fn+S lowers the pen, Fn+E takes it")
    s.add_argument("--rinse-first", dest="rinse_first", action="store_true",
                   help="rinse the cartridge in the rinse cup before the run's first ink; a new run only")
    s.add_argument("--ends", choices=("stop", "fly"),
                   help="draw this run's stroke ends stopping or moving, over motion.yaml draw.ends; a new run only")
    s.add_argument("--pace", choices=("fast", "balanced", "strict"),
                   help="speed/strictness preset (fast, balanced, strict); a new run only")
    s.add_argument("--works-on", choices=("person", "practice"),
                   help="what the run works on, over the program's substrate; a new run only")
    s.add_argument("--hold", dest="land", action="store_false",
                   help="leave the arm holding at rest after the draw instead of landing it (idle)")
    s.add_argument("--no-wake", dest="wake", action="store_false",
                   help="use the current runtime without automatically restarting a landed arm")
    s = sub.add_parser("station")
    s.add_argument("--against", default="")
    s = sub.add_parser("register")
    s.add_argument("--palette-offsets-mm", type=int, nargs="+")
    s.add_argument("--palette-heights-mm", type=int, nargs="+")
    s.add_argument("--palette-headings", type=int, nargs="+")
    s.add_argument("--inclination-test", nargs="+")
    s.add_argument("--approach-test", choices=("upright", "tilted", "paired-wrist"))
    s.add_argument("--ee-tool", default="")
    s.add_argument("--wrist-only", action="store_true")
    s.add_argument("--verify", default="")
    s.add_argument("--center", type=float, nargs=2)
    s.add_argument("--table-z", dest="table_z", type=float)
    s.add_argument("--spread", type=float)
    s.add_argument("--heights", type=float, nargs="+")
    s.add_argument("--max-holds", dest="max_holds", type=int)
    s.add_argument("--prior", default="")
    s.add_argument("--holds", type=int)
    s.add_argument("--adopt", action="store_true")
    s.add_argument("--plan-only", dest="plan_only", action="store_true")
    s = sub.add_parser("setup")
    s.add_argument("--cartridge-only", dest="cartridge_only", action="store_true")
    s.add_argument("--only", nargs="+", choices=calib_due.PARTS, default=[])
    s.add_argument("--due", action="store_true")
    s.add_argument("--verify", default="")
    s.add_argument("--rig-only", action="store_true")
    s.add_argument("--prior", default="")
    s.add_argument("--ee-tool", dest="ee_tool", default="")
    s.add_argument("--hardware", choices=("mock", "fake", "real"))
    s.add_argument("--estop", choices=("none", "serial", "udp"))
    s.add_argument("--relay-addr")
    s.add_argument("--tile", default="")
    s.add_argument("--rerun", action="store_true")
    s.add_argument("--detach", action="store_true")
    s.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--from", dest="start", choices=("register", "overhead", "station", "height", "gauge", "page"))
    s.add_argument("--heading-deg", dest="heading_deg", type=float)
    s.add_argument("--progress", action="store_true")
    s.add_argument("--wait", type=float, nargs="?", const=WAIT_S, metavar="S")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("chain")
    s.add_argument("runs", nargs="+")
    s = sub.add_parser("calib")
    s.add_argument("action", choices=("cartridge", "verify", "run", "sweep", "height", "wristcam", "gauge", "overhead", "swap",
                                      "apply"))
    s.add_argument("--run", default="")
    s.add_argument("--ee-tool", dest="ee_tool", default="")
    optical = s.add_mutually_exclusive_group()
    optical.add_argument("--mount-only", action="store_true")
    optical.add_argument("--ball-reference", action="store_true")
    s.add_argument("--convex-tilts", action="store_true")
    s.add_argument("--attitudes", default="")
    s.add_argument("--heading-deg", dest="heading_deg", default="")
    s.add_argument("--station-only", dest="station_only", action="store_true")
    s.add_argument("--palette-probe")
    s.add_argument("--across-only", dest="across_only", action="store_true")
    s.add_argument("--derive-gauges", dest="derive_gauges", action="store_true")
    s.add_argument("--tile", default="")
    s.add_argument("--camera", default="")
    s.add_argument("--adopt", action="store_true")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("constellation")
    s.add_argument("action", choices=("enroll", "measure", "forget", "status", "patch", "watch", "unwatch"))
    s.add_argument("--width-mm", type=float, default=0.0)
    s.add_argument("--height-mm", type=float, default=0.0)
    s.add_argument("--site", default="")
    s.add_argument("--seconds", type=float, default=None)
    s.add_argument("--drop", default="")
    s.add_argument("--fresh", action="store_true")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("cartridge")
    s.add_argument("action", choices=("status", "observe", "fit"))
    s.add_argument("tool", nargs="?", default="")
    s.add_argument("--instance", default="")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser('palette')
    s.add_argument('action', choices=('status', 'load', 'fit'))
    s.add_argument('caps', nargs='*')
    s.add_argument('--level-mm', action='append', default=[])
    s = sub.add_parser("touch")
    s.add_argument("--start", type=float, nargs=3)
    s.add_argument("--rpy", type=float, nargs=3)
    s.add_argument("--direction", type=float, nargs=3)
    s.add_argument("--prior", type=float)
    s.add_argument("--probe", action="store_true")
    s.add_argument("--move", action="store_true")
    s.add_argument("--speed", type=float)
    s.add_argument("--max-travel", dest="max_travel", type=float)
    s = sub.add_parser("jog")
    s.add_argument("--joint", type=int, required=True)
    s.add_argument("--delta", type=float, required=True)
    s.add_argument("--speed", type=float)
    s = sub.add_parser("inspect")
    s.add_argument("--photo", default="")
    s.add_argument("--depth-only", action="store_true")
    s.add_argument("--run")
    s.add_argument("--frames", type=positive_count)
    s.add_argument("--poses", type=positive_count)
    closeup_group = s.add_mutually_exclusive_group()
    closeup_group.add_argument("--closeup", dest="closeup", action="store_const", const=True, default=None)
    closeup_group.add_argument("--no-closeup", dest="closeup", action="store_const", const=False)
    s = sub.add_parser("views")
    s.add_argument("--reference-z-mm", type=float)
    s.add_argument("--wrist-profile", choices=("precision", "live"), default="precision")
    s.add_argument("--label", required=True)
    s.add_argument("--points", default="")
    s.add_argument("--run", default="")
    s.add_argument("--frames", type=positive_count)
    s.add_argument("--fetch", default="")
    s.add_argument("--hold", dest="land", action="store_false")
    s.add_argument("--no-wake", dest="wake", action="store_false")
    s.add_argument("--overhead", action="store_true")
    s.add_argument("--no-wrist", dest="wrist", action="store_false")
    s.add_argument("--depth", action="store_true", help="each wrist view's depth too (vNN-role.npz, as a hover's)")
    s.add_argument("--hover-mm", type=float)
    s = sub.add_parser("decide")
    s.add_argument("decision", choices=("continue", "land", "skip", "redraw"))
    sub.add_parser("cancel")
    s = sub.add_parser("turn")
    s.add_argument("action", nargs="?", default="show", choices=("show", "take", "release"))
    s.add_argument("why", nargs="?", default="")
    s.add_argument("--minutes", type=float, default=rig_turn.TAKE_MINUTES)
    s.add_argument("--as", dest="holder")
    s.add_argument("--over", action="store_true")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("logs")
    s.add_argument("what", nargs="?", default="last", choices=("last", "list", "show", "tail"))
    s.add_argument("run_id", nargs="?")
    s.add_argument("--workflow", default="ros-draw", choices=("ros-draw", "ros-touch", "ros-stack", "ros-cli", "ros-station",
                                                                "ros-calib", "ros-register", "ros-chain"))
    s = sub.add_parser("replay")
    s.add_argument("run_id")
    s.add_argument("--rate", type=float, default=1.0)
    s.add_argument("--no-viewer", action="store_true")
    s = sub.add_parser("history")
    s.add_argument("--type", default="")
    s.add_argument("--kept", type=int, default=100)
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("scan-report")
    s.add_argument("run_id", nargs="?")
    s.add_argument("--list", action="store_true")
    s.add_argument("--surface-now", action="store_true")
    s.add_argument("--fetch", default="~/tatbot-reports")
    s.add_argument("--no-fetch", action="store_true")
    s = sub.add_parser("supply")
    s.add_argument("action", choices=("status", "on", "set", "off", "watch", "bench"))
    s.add_argument("--volts")
    s.add_argument("--amps")
    s.add_argument("--hz")
    s.add_argument("--seconds")
    s.add_argument("--dwell")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("relay-install")
    s.add_argument("--dest", action="append")
    s.add_argument("--bind")
    s.add_argument("--probe", action="store_true", help="install the station probe's relay (its own unit)")
    s.add_argument("--machine", action="store_true", help="install the tattoo machine's switch (its own unit)")
    s.add_argument("--keys", action="store_true", help="install the station keyboard's drawing keys (station node)")
    return p


LOGGED = {"deploy": deploy, "up": up, "down": down, "relay-install": relay_install, "station": station,
          "calib": calib, "register": register, "setup": setup, "cartridge": cartridge, "constellation": constellation, "supply": supply}
DIRECT = {"status": status, "page": page, "compile": compile_, "draw": draw, "touch": touch, "jog": jog, "inspect": inspect, "views": views, "decide": decide,
          "cancel": cancel, "logs": logs, "chain": chain, "palette": palette, "turn": turn, "replay": replay,
          "scan-report": scan_report, "history": history}


def _follows_its_child(ns) -> bool:
    """A setup or draw the caller follows here, rather than running as that session's child.
    `--progress` and `--wait` read the newest local run; a dry run that only prints the plan does not."""
    return ns.verb in OWN_SESSION and not ns.child and (ns.progress or ns.wait is not None or not ns.dry_run)


def _writes_run_log(ns) -> bool:
    """A call that keeps a ros-cli run log: a LOGGED verb, a draw's own child, a turn's take or release.
    The draw the caller follows is the child's log; `turn show` and `cartridge status` only read (the kiosk asks for
    the fitted tool all day: 5000 run directories of it a day, 2026-12-27)."""
    if ns.verb == "cartridge":
        return ns.action != "status"
    if ns.verb in LOGGED:
        return True
    if ns.verb == "draw":
        return bool(ns.child)
    if ns.verb == "turn":
        return ns.action != "show"
    return False


def dispatch(ns) -> int:
    """The verb's own run, each arm verb inside the rig turn (in_turn). A logged verb's refusal under another
    session's turn is in its run log like any other."""
    def turned(fn):
        return lambda r: in_turn(ns, lambda: fn(ns, r) or 0)

    if getattr(ns, "due", False):
        return setup_due(ns, Runner(ns.dry_run))
    if _follows_its_child(ns):
        if ns.progress:   # the run is its own child, read from its log
            return setup_progress(ns, Runner(ns.dry_run)) or 0
        if ns.wait is not None:
            return setup_wait(ns, Runner(ns.dry_run))
        return turned(setup_detach)(Runner(ns.dry_run))
    handler = {**LOGGED, **DIRECT, "draw": draw, "turn": turn}[ns.verb]
    if _writes_run_log(ns):   # a draw's child keeps a run log to follow, as a take or a release does
        return with_runlog(ns.verb, ns.dry_run, turned(handler))
    return turned(handler)(Runner(ns.dry_run))


def main(argv: list[str]) -> int:
    ns = parser().parse_args(argv)
    ns.arm = drawing_arm()
    if ns.verb == "setup" and ns.prior and not ns.rig_only:
        print("setup --prior requires --rig-only", file=sys.stderr)
        return EXIT_USAGE
    if ns.verb == "setup" and ns.cartridge_only and (ns.rig_only or ns.start or ns.tile or ns.verify):
        print("setup --cartridge-only runs one step: no --rig-only, --from, --tile or --verify", file=sys.stderr)
        return EXIT_USAGE
    if ns.verb == "setup" and ns.only and (ns.rig_only or ns.cartridge_only or ns.start or ns.tile or ns.verify):
        print("setup --only measures the named parts alone: no --rig-only, --cartridge-only, --from, --tile or "
              "--verify", file=sys.stderr)
        return EXIT_USAGE
    if getattr(ns, "rig_only", False) and (ns.tile or ns.start not in (None, "register", "station")):
        print("rig-only setup takes no --tile and resumes at register or station", file=sys.stderr)
        return EXIT_USAGE
    try:
        return dispatch(ns)
    except VerbError as error:
        print(f"tatbot ros {ns.verb}: {error}", file=sys.stderr)
        return error.code
    except subprocess.CalledProcessError as error:
        print(f"tatbot ros {ns.verb}: {shlex.join(map(str, error.cmd))} failed (exit {error.returncode})", file=sys.stderr)
        return EXIT_UNREACHABLE if error.returncode == 255 else error.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
