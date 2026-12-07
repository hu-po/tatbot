"""Post-run wrist replay on the GPU owner, with a bounded transfer from a finished draw."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/lib"))

import gpu_lease  # noqa: E402
import tatbot_runlog as runlog  # noqa: E402
from tatbot_cli import nodes  # noqa: E402
from track_shadow_store import finished, product_summary  # noqa: E402

STORE = REPO / "scripts/lib/track_shadow_store.py"
REPLAY = REPO / "scripts/vision/track_replay.py"
SSH = [arg for arg in runlog.SSH if arg != "-n"]
SSH += ["-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2"]
FETCH = ["/track/", "/track/*.npz", "/track/*.png", "/track.jsonl", "/track-readings.jsonl",
         "/run.jsonl", "/meta.json", "/program.json", "/page.json", "/events.jsonl"]
METHODS = {"skin_dense": "skin", "tattoo_ink_dense": "ink", "skin_sift": "sift"}


class WrongNodeError(ValueError):
    """Raised when track shadow is invoked on a node that may not run it."""


def settings(seed, context, python):
    # Probe installed distribution metadata without loading torch or reserving the GPU on a cache hit.
    packages = """import importlib.metadata as md, json, sys
names = {"numpy", "torch", "kornia", "kornia-rs", "opencv-python-headless", "opencv-python",
         "opencv-contrib-python", "opencv-contrib-python-headless"}
versions = {d.metadata["Name"].lower(): d.version for d in md.distributions() if d.metadata["Name"].lower() in names}
print(json.dumps({"python": sys.version.split()[0], **versions}))
"""
    versions = json.loads(subprocess.check_output([python, "-c", packages], text=True))
    return {"seed": seed, "fallback": context, "versions": versions,
            "replay_sha256": hashlib.sha256(REPLAY.read_bytes()).hexdigest(),
            "catalogue_sha256": hashlib.sha256((REPO / "config/trackers.yaml").read_bytes()).hexdigest()}


def endpoint(nmap, node):
    target = nodes.ssh_target(nmap, node)
    if not target:
        raise ValueError(f"missing SSH target for run or role owner {node!r}")
    return target


def reply(process):
    line = process.stdout.readline()
    if not line:
        raise subprocess.CalledProcessError(process.wait() or 1, "log owner")
    return json.loads(line)


@contextlib.contextmanager
def owner_session(nmap, node, run_id, watch, local_output=False):
    # Send the small stdlib transaction over SSH. The owner needs only its existing run-log helper.
    checkout = nodes.remote_checkout(nmap, node)
    code = STORE.read_text()
    args = ["nice", "-n", "19", "python3", "-c", code, json.dumps([run_id, watch, local_output])]
    command = f'cd "{checkout}" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=scripts/lib ' + shlex.join(args)
    with subprocess.Popen([*SSH, endpoint(nmap, node), command], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as process:
        try:
            if not reply(process).get("ready"):
                raise ValueError("log owner did not open a shadow window")
            yield process
        finally:
            process.stdin.close()


def inspect_run(store, options):
    store.stdin.write(json.dumps(options) + "\n")
    store.stdin.flush()
    return reply(store)


@contextlib.contextmanager
def frame_scratch():
    """Keep cleanup alive if the CLI is killed while the GPU holds private frames."""
    cleanup = """import os, shutil, sys, tempfile, time
directory = tempfile.mkdtemp(prefix="tatbot-track-shadow-")
try:
    print(directory, flush=True)
    sys.stdin.buffer.read()
finally:
    for _ in range(25):
        shutil.rmtree(directory, ignore_errors=True)
        if not os.path.exists(directory):
            break
        time.sleep(0.1)
    if os.path.exists(directory):
        sys.exit(1)
"""
    # Only this process holds the writing end. Even SIGKILL closes it. Transfer
    # and replay children do not inherit it, and the cleaner has its own session.
    directory = ""
    with subprocess.Popen([sys.executable, "-c", cleanup], start_new_session=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as cleaner:
        try:
            directory = cleaner.stdout.readline().rstrip("\n")
            if not directory:
                raise OSError("could not create private replay directory")
            yield Path(directory)
        finally:
            cleaner.stdin.close()
            rc = cleaner.wait()
            if directory and Path(directory).exists():
                shutil.rmtree(directory)
            if rc and directory and Path(directory).exists():
                raise OSError("could not remove private replay directory")


def guards_alive(watchers):
    for watcher in watchers:
        if watcher.poll() is not None:
            raise subprocess.CalledProcessError(watcher.returncode or 1, "shadow guard")


def checked_process(argv, watchers, **kwargs):
    """Stop the whole local transfer or GPU process if the owner withdraws the idle window."""
    guards_alive(watchers)
    with subprocess.Popen(argv, start_new_session=True, **kwargs) as child:
        try:
            while True:
                guards_alive(watchers)
                try:
                    rc = child.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    continue
                if rc:
                    if argv[0] == "rsync" and watchers:
                        deadline = time.monotonic() + 0.5
                        while time.monotonic() < deadline:
                            guards_alive(watchers)
                            time.sleep(0.05)
                    raise subprocess.CalledProcessError(rc, argv[0])
                return
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)


def transfer(nmap, owner, local, remote, *, fetch):
    target = endpoint(nmap, owner)
    cap = nodes.copy_cap(nmap, owner) or [f"--bwlimit={nodes.ROS_COPY_KIBPS}"]
    argv = ["rsync", "-a", *cap, "--no-links", "--no-devices", "--no-specials", "-s", "-e", shlex.join(SSH)]
    address = f"{target}:{remote}/"
    if fetch:
        sender = "nice -n 19 rsync"
        if "ros" in nodes.roles_of(nmap, owner):
            sender = shlex.join(["nice", "-n", "19", "python3", "-c", STORE.read_text(), "send"])
        return [*argv, "--rsync-path=" + sender, *["--include=" + entry for entry in FETCH],
                "--exclude=*", address, str(local) + "/"]
    # If the watcher withdrew the staging directory, a late receiver cannot recreate it.
    receiver = f"cd {shlex.quote(remote)} && exec nice -n 19 rsync"
    return [*argv, "--rsync-path=" + receiver, str(local / "readings.jsonl"), str(local / "summary.json"), f"{target}:./"]


def shadow_methods(modes):
    if modes is None:
        return ["print", "skin", "ink"]
    if not isinstance(modes, dict) or any(modes.get(k) not in {"off", "shadow", "fused"} for k in METHODS):
        raise ValueError("incomplete or invalid recorded tracking_modes")
    return ["print", *(method for key, method in METHODS.items() if modes[key] == "shadow")]


def summarize(out, identity, methods, started):
    summary = json.loads((out / "scoreboard.json").read_text())
    counts, nulls = Counter(), Counter()
    with (out / "readings.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            counts[row["tracker"]] += 1
            nulls[row["tracker"]] += int(row["sigma_m"] is None)
    revision = runlog._run(["git", "-C", str(REPO), "rev-parse", "HEAD"])
    summary.update(identity=identity, revision=revision, methods=methods, reading_counts=counts,
                   null_sigma_counts=nulls, fetch_and_replay_s=round(time.monotonic() - started, 3))
    parts = [identity["run_id"], f"pairs={summary['summary']['pairs']}", f"shadow_rows={summary['readings_written']}"]
    for method in methods:
        if method == "print":
            continue
        cell = summary["summary"]["pairwise_sigma_mm"]["print"][method]
        sigma = cell["sigma_mm"]
        value = "-" if sigma is None else f"{sigma:.2f}"
        parts.append(f"{method}/print {value} mm ({cell['pairs']})")
    summary["scoreboard_line"] = " | ".join(parts)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary["scoreboard_line"]


def score_run(nmap, owner, state, scratch, python, watchers, lease):
    started = time.monotonic()
    identity = state["identity"]
    run = scratch / identity["run_id"]
    out = scratch / "out"
    run.mkdir()
    methods = shadow_methods(identity["tracking_modes"])
    checked_process(transfer(nmap, owner, run, state["source"], fetch=True), watchers)
    if finished(run)["ended_at"] != identity["ended_at"]:
        raise ValueError("run changed while fetching its frames")
    # Bind the worker's output to its cwd. After abrupt client death a surviving
    # worker cannot recreate the absolute scratch path when it finishes a long fit.
    executable = os.path.abspath(shutil.which(python) or python)
    args = [executable, str(REPLAY), run.name, "--out", out.name, "--methods", *methods,
            "--seed", str(identity["seed"]), "--device", "cuda"]
    for field, value in identity["fallback"].items():
        args.extend(["--" + field, value])
    fds = (lease.fileno(),) if lease.held else ()
    checked_process(args, watchers, cwd=scratch, stdout=subprocess.DEVNULL, pass_fds=fds)
    line = summarize(out, identity, methods, started)
    return line


def publish(store, nmap, owner, state, output, product, watchers):
    if state["staging"]:
        checked_process(transfer(nmap, owner, output, state["staging"], fetch=False), watchers)
        store.stdin.write("publish\n")
        store.stdin.flush()
    else:
        product.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".track-shadow-", dir=product.parent) as stage:
            for name in ("readings.jsonl", "summary.json"):
                shutil.copyfile(output / name, Path(stage) / name)
            product_summary(Path(stage), state["identity"])
            store.stdin.write("publish\n")
            store.stdin.flush()
            if not reply(store).get("verified"):
                raise ValueError("owner did not verify the finished run")
            Path(stage).rename(product)
            store.stdin.write("published\n")
            store.stdin.flush()
    if not reply(store).get("published"):
        raise ValueError("shadow publication was not acknowledged")


def shadow(run_id, python, seed, context, out=None):
    nmap = nodes.load(REPO)
    try:
        here, ros = nodes.this_node(nmap), nodes.require_role(nmap, "ros")
        gpu_owner = nodes.require_role(nmap, "ci-general")
    except ValueError as exc:
        raise WrongNodeError(str(exc)) from None
    if here == ros or here != gpu_owner:
        raise WrongNodeError("track shadow must execute on the non-ROS GPU owner of ci-general")
    match = runlog.RUN_ID_RE.fullmatch(run_id)
    if not match or seed < 0:
        raise ValueError("expected an exact run ID and a nonnegative seed")
    if out is not None and out.resolve().is_relative_to(REPO):
        raise ValueError("--out must be outside the checkout")
    owner = match[1]
    endpoint(nmap, owner)
    with contextlib.ExitStack() as stack:
        watchers = []
        if owner != ros:
            guard = stack.enter_context(owner_session(nmap, ros, "", True))
            watchers.append(guard)
        store = stack.enter_context(owner_session(nmap, owner, run_id, owner == ros, out is not None))
        state = inspect_run(store, settings(seed, context, python))
        guards_alive(watchers)
        product = Path(state["product"])
        if out is not None:
            product = out.resolve() / run_id / product.name
            if product.exists():
                state["line"] = product_summary(product, state["identity"])["scoreboard_line"]
                state["cached"] = True
        if state["cached"]:
            print(f"already replayed (no-op): {state['line']}\n{product}")
            return
        watchers.append(store)
        lease = stack.enter_context(gpu_lease.acquire(4096, purpose="track shadow"))
        scratch = stack.enter_context(frame_scratch())
        line = score_run(nmap, owner, state, scratch, python, watchers, lease)
        publish(store, nmap, owner, state, scratch / "out", product, watchers)
        print(f"{line}\n{product}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--out", type=Path, help="store numerical products on this GPU owner")
    parser.add_argument("--python", default="~/.venvs/tatbot-track-replay/bin/python")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--surface", default="unknown")
    parser.add_argument("--site", default="unknown")
    parser.add_argument("--contact", choices=("hover", "ink", "probe"))
    parser.add_argument("--tool", default="unspecified")
    parser.add_argument("--stencil", default="unspecified")
    ns = parser.parse_args()
    context = {k: v for k, v in vars(ns).items() if k not in {"run_id", "python", "seed", "out"} and v is not None}
    try:
        shadow(ns.run_id, os.path.expanduser(ns.python), ns.seed, context, ns.out)
    except WrongNodeError as exc:
        print(f"track shadow: {exc}", file=sys.stderr)
        return 4
    except gpu_lease.MemoryUnreadableError as exc:
        print(f"track shadow: host GPU unavailable: {exc}", file=sys.stderr)
        return 5
    except (BlockingIOError, subprocess.CalledProcessError, OSError, ValueError) as exc:
        print(f"track shadow: {exc}", file=sys.stderr)
        rc = getattr(exc, "returncode", 1)
        if isinstance(exc, BlockingIOError) or rc == 6:
            return 6
        return 5 if rc == 255 else 1
    return 0


if __name__ == "__main__":
    # Unwind the SSH session and erase temporary frames on scheduler cancellation as well as Ctrl-C.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(129))
    sys.exit(main())
