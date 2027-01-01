#!/usr/bin/env python3
"""Replay a draw or touch run's bag into Rerun (`tatbot ros replay RUN_ID`), on the ros node, beside a live stack.

    python3 replay_run.py RUN_ID [--rate R] [--no-viewer]

The bags are what a run keeps; Rerun only shows. This plays the run's bag/, and the bag-2/ and on of a run that was
resumed, into the stack's own Rerun bridge
(tatbot_rerun, `replay:=true`, `bus:=off`) and writes what it draws to <run>/replay.rrd, then streams that file
into the fleet viewer as its own recording, `replay-<run id>`, never into the live one. The bridge draws the robot
from the URDF of the ros-stack run the draw ran under (the newest one that started before it), its strokes from the
run's program and ledger, the overhead pictures and the ultrasound picture rebuilt from its raw lines.

Isolated from the live stack: its own ROS domain and its own zenoh router on another loopback port, so nothing it
plays reaches the live graph (no joint state, goal or safety message), and no tatbot bus. It runs at low CPU
priority; still, run it when nobody is drawing.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

WORKFLOWS = ("ros-draw", "ros-touch")
DOMAIN, PORT = 120, 7531            # one replay at a time: a second one finds the port taken and stops
SETTLE_S = 4.0                      # the router and the bridge up before the first message plays


def find_run(log_root: Path, run_id: str) -> Path:
    for workflow in WORKFLOWS:
        run = log_root / workflow / run_id
        if (run / "bag").is_dir():
            return run
    raise SystemExit(f"replay: no ros-draw or ros-touch run {run_id} with a bag/ under {log_root}")


def stack_run(log_root: Path, run_id: str) -> Path:
    """The ros-stack run the draw ran under: the newest that started before it (run ids sort by their start)."""
    stamp = run_id.split("-")[0]
    before = sorted(p for p in (log_root / "ros-stack").glob("*") if p.name.split("-")[0] <= stamp
                    and (p / "stack.yaml").is_file() and (p / "robot_description.urdf").is_file())
    if not before:
        raise SystemExit(f"replay: no ros-stack run with stack.yaml before {run_id}")
    return before[-1]


def isolated_env(root: Path) -> dict:
    """This host's ROS environment on its own domain and router, and the bridge's rerun-sdk ahead of scripts/lib
    (whose tatbot_rerun.py would shadow the bridge's package; as stack.launch.py's _rerun)."""
    env = dict(os.environ)
    router = f"tcp/127.0.0.1:{PORT}"
    sdk = root / "rerun-sdk"
    path = [str(sdk), str(sdk / "rerun_sdk"), *(entry for entry in env.get("PYTHONPATH", "").split(os.pathsep)
                                                 if entry and not (Path(entry) / "tatbot_rerun.py").is_file())]
    env.update(ROS_DOMAIN_ID=str(DOMAIN), TATBOT_ROS_ROUTER=router, PYTHONPATH=os.pathsep.join(path),
               ZENOH_CONFIG_OVERRIDE=f'connect/endpoints=["{router}"];scouting/multicast/enabled=false',
               ZENOH_ROUTER_OVERRIDE=f'listen/endpoints=["{router}"];scouting/multicast/enabled=false')
    return env


def commands(run: Path, stack: Path, rate: float) -> tuple[list[str], list[str], list[list[str]]]:
    """The router, the bridge and the player of each bag, all at low priority."""
    nice = ["nice", "-n", "10"]
    router = [*nice, "ros2", "run", "rmw_zenoh_cpp", "rmw_zenohd"]
    # quoted: a bare `off` or `true` reaches the bridge's string parameters as a YAML boolean
    bridge = [*nice, "ros2", "run", "tatbot_rerun", "rerun_bridge", "--ros-args", "-p", f"config:={stack / 'stack.yaml'}",
              "-p", f"output:={run / 'replay.rrd'}", "-p", "bus:='off'", "-p", "replay:='true'",
              "-p", "use_sim_time:=true"]
    bags = sorted(run.glob("bag*/*.mcap"), key=lambda file: (len(file.parent.name), str(file)))
    plays = [[*nice, "ros2", "bag", "play", "--storage", "mcap", str(bag), "--clock", "100", "--rate", f"{rate:g}",
              "--disable-keyboard-controls"] for bag in bags]
    return router, bridge, plays


def stop(proc: subprocess.Popen, timeout: float = 15.0) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def forward(rrd: Path, run_id: str, repo: Path) -> None:
    """The written replay into the fleet viewer as its own recording (rerun from the stack's own rerun-sdk)."""
    sdk = repo.parent / "rerun-sdk"
    sys.path[:0] = [str(sdk), str(sdk / "rerun_sdk"), str(repo / "scripts" / "lib")]
    import tatbot_rerun
    from tatbot_cli import nodes

    connect = nodes.rerun_proxy(nodes.load(repo))
    tatbot_rerun.forward_file(rrd, connect, f"replay-{run_id}")
    print(f"replay: in the fleet viewer as replay-{run_id} ({connect})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="replay_run.py", description=__doc__.split("\n")[0])
    parser.add_argument("run_id")
    parser.add_argument("--rate", type=float, default=1.0, help="playback speed (1 = as drawn)")
    parser.add_argument("--no-viewer", action="store_true", help="write <run>/replay.rrd only")
    args = parser.parse_args(argv)
    repo = Path(os.environ.get("TATBOT_REPO") or Path(__file__).resolve().parents[3])
    log_root = Path(os.environ.get("TATBOT_LOG_ROOT") or Path.home() / "tatbot-logs")
    run = find_run(log_root, args.run_id)
    stack = stack_run(log_root, args.run_id)
    env = isolated_env(repo.parent)
    router, bridge, plays = commands(run, stack, args.rate)
    print(f"replay: {run.name} under {stack.name}'s stack, at {args.rate:g}x, into {run / 'replay.rrd'}")
    procs = []
    try:
        # the router reads its listen endpoint from ZENOH_CONFIG_OVERRIDE, as the live router unit gives it
        router_env = {**env, "ZENOH_CONFIG_OVERRIDE": env["ZENOH_ROUTER_OVERRIDE"]}
        for argv_, env_ in ((router, router_env), (bridge, env)):
            procs.append(subprocess.Popen(argv_, env=env_, start_new_session=True))
            time.sleep(SETTLE_S / 2)
        codes = [subprocess.run(play, env=env).returncode for play in plays]
        time.sleep(2.0)                            # the bridge's last frames out to the file
    finally:
        for proc in reversed(procs):
            stop(proc)
    if any(codes):
        print(f"replay: ros2 bag play exited {codes}", file=sys.stderr)
        return 1
    if not args.no_viewer:
        forward(run / "replay.rrd", args.run_id, repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
