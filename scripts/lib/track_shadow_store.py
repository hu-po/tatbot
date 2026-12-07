"""The log owner's side of post-run shadow. Uses only the standard library."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import select
import subprocess
import sys
import tempfile
from pathlib import Path

_WRAP = r"(?:\S*/)?(?:(?:nice|timeout|env)\s+(?:-\S+\s+|\S+=\S+\s+|\d+(?:\.\d+)?\s+)*)*(?:python3?(?:\.\d+)?\s+)?"
_CLIENT_VERBS = r"(?:draw|touch|views|inspect|jog|wake|land)"
_CALIB_TOOLS = r"(?:calib|register|sweep|wristcam|gaugecal|overhead|swap)"
_ROS_BUSY = re.compile(
    _WRAP + r"(?:\S*/)?(?:"
    rf"ros2\s+run\s+(?:tatbot_session\s+client\s+{_CLIENT_VERBS}|tatbot_calib\s+{_CALIB_TOOLS})"
    rf"|install/tatbot_session/lib/tatbot_session/client\s+{_CLIENT_VERBS}"
    rf"|install/tatbot_calib/lib/tatbot_calib/{_CALIB_TOOLS}"
    r"|ros2\s+bag\s+record"
    r")\b"
)
_RSYNC_SENDER = re.compile(r"(?:\S*/)?rsync --server --sender\b")
_SHADOW_SENDER = re.compile(r"tatbot-shadow-sender --server --sender\b")


def idle(*, allow_own_sender=False):
    """Refuse while the ROS node runs active arm motion, recording, or a competing copy."""
    processes = subprocess.check_output(["ps", "-eo", "args="], text=True).splitlines()
    if any(_ROS_BUSY.match(args) for args in processes):
        raise BlockingIOError("active ROS motion or draw in flight on the ROS node")
    if any(_RSYNC_SENDER.match(args) for args in processes):
        raise BlockingIOError("another copy off the ROS node is in flight")
    if sum(bool(_SHADOW_SENDER.match(args)) for args in processes) > int(allow_own_sender):
        raise BlockingIOError("another shadow copy off the ROS node is in flight")


def send_frames(args):
    """Check immediately before the first byte, and stop the sender locally if a draw starts."""
    idle()
    # The watcher identifies our sender by argv[0] and refuses any other rsync sender.
    with subprocess.Popen(["tatbot-shadow-sender", *args], executable="rsync") as sender:
        try:
            while True:
                try:
                    return sender.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    idle(allow_own_sender=True)
        finally:
            if sender.poll() is None:
                sender.kill()


def request(watch, *, allow_own_sender=False):
    # While the GPU works, also catch a new draw, an overlapping transfer or a lost SSH client.
    while True:
        if watch:
            idle(allow_own_sender=allow_own_sender)
        if select.select([sys.stdin], [], [], 0.25)[0]:
            return sys.stdin.readline().strip()


def finished(run):
    if run.parent.is_symlink() or run.is_symlink() or (run / "meta.json").is_symlink():
        raise ValueError("expected the original run directory and metadata")
    meta = json.loads((run / "meta.json").read_text())
    if (meta.get("run_id"), meta.get("workflow")) != (run.name, "ros-draw"):
        raise ValueError("metadata does not identify the requested ros-draw run")
    if meta.get("status") not in {"ok", "fail", "interrupted", "timeout"} or not meta.get("ended_at"):
        raise ValueError(f"run is unfinished (status {meta.get('status')!r})")
    return meta


@contextlib.contextmanager
def directory_lock(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


def announce(**message):
    print(json.dumps(message), flush=True)


def product_summary(directory, identity):
    files = list(directory.iterdir())
    if (directory.is_symlink() or {p.name for p in files} != {"readings.jsonl", "summary.json"}
            or not all(p.is_file() and not p.is_symlink() for p in files)):
        raise ValueError(f"incomplete shadow product: {directory}")
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("identity") != identity:
        raise ValueError("shadow product has the wrong identity")
    return summary


def transaction(run, settings, watch, local_output=False):
    meta = finished(run)
    before = run.stat()
    identity = {**settings, "run_id": run.name, "ended_at": meta["ended_at"],
                "tracking_modes": meta.get("tracking_modes"), "tracking_context": meta.get("tracking_context")}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    product = run / f"track-shadow-{key}"
    if not local_output and product.exists():
        summary = product_summary(product, identity)
        announce(cached=True, product=str(product), line=summary["scoreboard_line"])
        return

    # Stage beside the run. An interrupted transfer or a run that resumes never receives half a result.
    stage = contextlib.nullcontext(None) if local_output else tempfile.TemporaryDirectory(prefix=".track-shadow-", dir=run.parent)
    with stage as staging:
        announce(cached=False, source=str(run), staging=staging, product=str(product), identity=identity)
        if request(watch, allow_own_sender=True) != "publish":
            return
        if staging:
            product_summary(Path(staging), identity)
        # RunLog._locked_meta locks this inode when resuming or finalizing a draw.
        with directory_lock(run) as fd:
            locked = os.fstat(fd)
            if finished(run) != meta or not os.path.samestat(locked, before) or not os.path.samestat(locked, run.stat()):
                raise ValueError("run changed during shadow replay")
            if watch:
                idle()
            if local_output:
                # The GPU owner renames its own stage while this snapshot is still locked.
                announce(verified=True)
                if request(watch) != "published":
                    return
            else:
                os.rename(staging, product.name, dst_dir_fd=fd)
        announce(published=True)


def serve(directory, run_id, watch, local_output=False):
    # All shadow clients share one nonblocking lock on the watching node, across run IDs.
    lock = directory_lock(Path.home()) if watch else contextlib.nullcontext()
    with lock:
        if watch:
            idle()
        from tatbot_runlog import RUN_ID_RE
        if run_id and not RUN_ID_RE.fullmatch(run_id):
            raise ValueError("invalid run ID")
        announce(ready=True)
        options = request(watch)
        if run_id and options:
            transaction(Path(directory).absolute() / "ros-draw" / run_id, json.loads(options), watch, local_output)



if __name__ == "__main__":
    try:
        if sys.argv[1] == "send":
            sys.exit(send_frames(sys.argv[2:]))
        from tatbot_runlog import log_root

        serve(log_root(), *json.loads(sys.argv[1]))
    except BlockingIOError as exc:
        print(f"track shadow: busy: {exc}", file=sys.stderr)
        sys.exit(6)
    except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"track shadow: {exc}", file=sys.stderr)
        sys.exit(1)
