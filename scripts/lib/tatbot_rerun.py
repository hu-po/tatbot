"""The one Rerun contract for every Python producer (docs/vision.md).

Every tatbot workflow streams into ONE persistent viewer (`tatbot viewer`) under
ONE application id, and a recording id joins the producers of a session. A
producer never spawns a viewer of its own: it connects to the proxy it was given
(or writes an .rrd), states its rate cap, and stamps the shared wall-clock timeline.

    import tatbot_rerun as tr
    ap = argparse.ArgumentParser(); tr.add_sink_args(ap)
    rr = tr.start("vision_capture", args, calibration=..., urdf=...)
    tr.set_capture_time(t_ns)
    rr.log("surface/status", rr.TextLog("..."))

Import it with `scripts/lib` on sys.path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

APP_ID = "tatbot"
"""One application id for the whole project. Rerun keys blueprints by application
id, so one id means one display-owned blueprint per viewer."""

TIMELINE = "capture_time"
"""Wall-clock nanoseconds since the epoch, on every producer on every node, so
multi-node data lines up (only as well as their NTP does)."""

STANDING_RECORDING = "live-cameras"
"""The standing recording on the rerun-server node: the fixed blueprint is sent
into it at every server start (`rerun_viewer::STANDING_RECORDING`)."""

_STAMP = re.compile(r"(?:^|(?<=-))(\d{8})[T_-](\d{2})(\d{2})\d{2}Z?(?=-|$)")
"""The `YYYYMMDD[T_-]HHMMSS[Z]` stamp every minted recording id carries: run ids
lead with it, workflow ids follow a prefix. Same rule as `rerun_viewer::recording_stamp`."""

PORT = 9876
"""The gRPC proxy port of the persistent viewer (scripts/vision/rerun_session.sh)."""


# --- addressing ---------------------------------------------------------------------


def lan_ip() -> str | None:
    """This host's address on the rig subnet (config/nodes.json `__rig__`), or
    TATBOT_RERUN_LAN_IP; None without one. One implementation, in
    tatbot_cli.nodes, so producers and the CLI publish the same address."""
    from tatbot_cli import nodes  # scripts/lib is on sys.path wherever this module is importable
    return nodes.lan_ip(Path(__file__).resolve().parents[2])


def proxy_url(host: str | None = None, port: int = PORT) -> str:
    """The gRPC proxy URL of the persistent viewer on `host` (default: this host on the LAN)."""
    return f"rerun+http://{host or lan_ip() or '127.0.0.1'}:{port}/proxy"


def default_connect() -> str | None:
    """Where a producer streams when the launcher did not say: TATBOT_RERUN_CONNECT."""
    return os.environ.get("TATBOT_RERUN_CONNECT") or None


def recording_id(prefix: str) -> str:
    """A session recording id: <prefix>-<utc stamp>; every producer of one session shares it.

    The stamp is UTC like a run id's, so the name the viewer shows for it
    reads on the same clock as its time panel.
    """
    return f"{prefix}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"


def recording_name(recording_id: str | None) -> str | None:
    """What the viewer's source list shows for a recording, from its id alone.

    Every producer joining an id sends the same value, so the static name never
    flips between them (`rerun_viewer::recording_name` is the Rust twin; the
    tests hold both to one vector). A bare run id names nothing here: the
    session that owns it sends the session's name. Without this Rerun shows
    `<unknown>`, because `rr.init(recording_id=...)` sends no default properties.
    """
    if not recording_id:
        return None
    if recording_id == STANDING_RECORDING:
        return "Rig preview"
    stamp = _STAMP.search(recording_id)
    if stamp and stamp.start() == 0:
        return None
    prefix = recording_id[:stamp.start() - 1] if stamp else recording_id
    words = prefix.replace("-", " ").strip()
    if not words:
        return None
    words = words[0].upper() + words[1:]
    return f"{words} {stamp.group(2)}:{stamp.group(3)}" if stamp else words


# --- argparse -----------------------------------------------------------------------


def add_sink_args(parser: argparse.ArgumentParser, *, require: bool = False) -> None:
    """--connect URL | --output FILE, plus --recording-id. `require`: one sink must be stated."""
    group = parser.add_mutually_exclusive_group(required=require)
    group.add_argument("--connect", metavar="URL",
                       help=f"stream to the persistent viewer's proxy (rerun+http://HOST:{PORT}/proxy); "
                            "default TATBOT_RERUN_CONNECT")
    group.add_argument("--output", metavar="RRD", help="write an .rrd instead of streaming")
    parser.add_argument("--recording-id", metavar="ID",
                        help="join this session's shared recording (other producers use the same id)")


# --- provenance -----------------------------------------------------------------


def source_commit(repo_root: Path = REPO_ROOT) -> str:
    explicit = os.environ.get("TATBOT_SOURCE_COMMIT")
    if explicit:
        return explicit
    manifest = repo_root / ".tatbot-deploy.json"
    if manifest.is_file():
        try:
            value = json.loads(manifest.read_text()).get("source_commit")
            if value:
                return str(value)
        except (OSError, ValueError):
            pass
    try:
        return subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _calibration_id(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return json.loads(Path(path).expanduser().read_text()).get("bundle_id")
    except (OSError, ValueError):
        return None


def _file_hash(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest()
    except OSError:
        return None


def producer_metadata(workflow: str, recording_id: str | None, calibration: Path | None = None,
                      urdf: Path | None = None) -> dict:
    return {
        "schema_version": 1,
        "workflow": workflow,
        "recording_id": recording_id,
        "application_id": APP_ID,
        "producer_host": socket.gethostname(),
        "producer_pid": os.getpid(),
        "started_unix_ns": time.time_ns(),
        "source_commit": source_commit(),
        "urdf_path": str(Path(urdf).expanduser()) if urdf else None,
        "urdf_sha256": _file_hash(urdf),
        "calibration_id": _calibration_id(calibration),
    }


def log_producer_metadata(rerun_module, workflow: str, recording_id: str | None,
                          calibration: Path | None = None, urdf: Path | None = None) -> dict:
    """Static TextLog at session/producers/<workflow>: host, pid, commit, URDF hash, calibration id."""
    metadata = producer_metadata(workflow, recording_id, calibration, urdf)
    entity = re.sub(r"[^A-Za-z0-9_.-]+", "_", workflow)
    rerun_module.log(f"session/producers/{entity}", rerun_module.TextLog(json.dumps(metadata, sort_keys=True)),
                     static=True)
    return metadata


# --- the stream ----------------------------------------------------------------------


class SinkError(RuntimeError):
    """No sink: neither --connect/--output nor TATBOT_RERUN_CONNECT. A producer never spawns a viewer."""


def start(workflow: str, args: argparse.Namespace | None = None, *, connect: str | None = None,
          output: str | os.PathLike | None = None, recording_id: str | None = None,
          calibration: Path | None = None, urdf: Path | None = None, view_coordinates: bool = True):
    """Init the shared recording, attach the sink(s), log provenance; returns the `rerun` module.

    Sinks: `connect` (--connect) streams to the persistent viewer, `output` (--output) writes an
    .rrd; passing both to `start()` writes and streams (`set_sinks`), though `add_sink_args` makes
    the CLI flags mutually exclusive. Nothing here ever spawns a viewer.
    """
    import rerun as rr

    if args is not None:
        connect = connect or getattr(args, "connect", None)
        output = output or getattr(args, "output", None)
        recording_id = recording_id or getattr(args, "recording_id", None)
    connect = connect or (default_connect() if not output else None)
    if not connect and not output:
        raise SinkError(f"{workflow}: no Rerun sink — pass --connect rerun+http://HOST:{PORT}/proxy "
                        "(the persistent viewer; `tatbot viewer status`) or --output FILE.rrd")

    rr.init(APP_ID, recording_id=recording_id)
    if connect and output:
        rr.set_sinks(rr.GrpcSink(url=connect), rr.FileSink(path=str(output)))
    elif connect:
        rr.connect_grpc(connect)
    else:
        rr.save(str(output))
    # An explicit recording id switches the SDK's default properties off, so
    # the shared name goes explicitly. A fresh id, or a file no other producer
    # joins, is named after this producer; a run id streamed to the fleet is
    # left to the session that owns it.
    name = recording_name(recording_id)
    if name is None and (not recording_id or not connect):
        name = workflow
    if name:
        rr.send_recording_name(name)
    log_producer_metadata(rr, workflow, recording_id, calibration, urdf)
    if view_coordinates:
        try:
            # Which way is up for the 3D view. Some rerun/numpy ABI pairs reject
            # this one batch type; nothing else depends on it.
            rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        except Exception as error:
            print(f"  (view-coordinates hint skipped: {error})")
    return rr


class NeverWaits:
    """The `rerun` module for a producer whose other work must go on while the viewer hub takes nothing.

    `rerun.log` waits for as long as the hub does not read, and one slow window is enough to stop the hub (2026-12-29:
    the ROS stack's bridge stood still in it, and the kiosk, which reads the ultrasound probe through that bridge, said
    that nothing read it). Here a thread of its own logs the rows, in order and each at the time it was given, and once
    `limit` of them wait the next are dropped. Static rows are sent once, so they are never dropped. Only for a live
    hub: a file, or a replay, has to hold every row."""

    def __init__(self, rerun_module, say=print, *, limit: int = 256):
        import threading
        from collections import deque

        self._rr, self._say, self._limit = rerun_module, say, limit
        self._rows, self._wake, self._busy = deque(), threading.Condition(), False
        self._at, self._stalled, self._failed = threading.local(), False, False
        self.dropped = 0
        threading.Thread(target=self._send, name="rerun-rows", daemon=True).start()

    def __getattr__(self, name):   # the archetypes and the rest
        return getattr(self._rr, name)

    def set_time(self, timeline: str, **when) -> None:
        self._at.time = (timeline, when)

    def log(self, entity, *components, static: bool = False, **options) -> None:
        with self._wake:
            if not static and len(self._rows) >= self._limit:
                self.dropped += 1
                first, self._stalled = not self._stalled, True
            else:
                first = False
                self._rows.append((getattr(self._at, "time", None), entity, components, static, options))
                self._wake.notify_all()
        if first:
            self._say("rerun: the viewer hub takes no rows; dropping them until it does (display only)")

    def get_global_data_recording(self) -> NeverWaits:
        return self

    def flush(self, *, timeout_sec: float) -> None:
        """As a recording's: RuntimeError when the rows have not reached the hub in that time."""
        until = time.monotonic() + timeout_sec
        with self._wake:
            if not self._wake.wait_for(lambda: not self._rows and not self._busy, timeout_sec):
                raise RuntimeError("rows still wait for the viewer hub")
        self._rr.get_global_data_recording().flush(timeout_sec=max(until - time.monotonic(), 0.1))

    def _send(self) -> None:
        while True:
            with self._wake:
                self._busy = False
                self._wake.notify_all()
                self._wake.wait_for(lambda: self._rows)
                (at, entity, components, static, options), self._busy = self._rows.popleft(), True
                caught_up = self._stalled and len(self._rows) < self._limit // 2
                if caught_up:
                    self._stalled = False
            if caught_up:
                self._say(f"rerun: the viewer hub takes rows again ({self.dropped} dropped so far)")
            try:
                if at is None:
                    self._rr.reset_time()
                else:
                    self._rr.set_time(at[0], **at[1])
                self._rr.log(entity, *components, static=static, **options)
            except Exception as error:
                if not self._failed:
                    self._failed = True
                    self._say(f"rerun: {entity}: {error!r} (logged once; display only)")


_never_waits: NeverWaits | None = None   # what `never_wait` made: set_capture_time stamps its rows


def never_wait(rerun_module, say=print) -> NeverWaits:
    """`start`'s module as one that never waits for the hub, for this process's rows and capture times alike."""
    global _never_waits
    _never_waits = NeverWaits(rerun_module, say)
    return _never_waits


def forward_file(path: str | os.PathLike, connect: str, recording_id: str) -> None:
    """Stream a recorded .rrd into the fleet viewer as `recording_id`, data only: no
    producer rows of its own, nothing but the file and the recording's shared name."""
    import rerun as rr

    rr.init(APP_ID, recording_id=recording_id)
    rr.connect_grpc(connect)
    rr.send_recording_name(recording_name(recording_id))
    rr.log_file_from_path(str(path))
    rr.disconnect()


def watch_sink(say=print, *, exit_code: int = 0, period_s: float = 5.0, recording=None):
    """For a supervised producer: once its gRPC sink is gone for good, `say` why and exit, so the supervisor starts it
    over (a fresh connect, its static rows again). A daemon thread flushes every period_s.

    Rerun 0.36's gRPC client never redials. A hub restart, a hub that came up after the connect, or a flush that timed
    out before the connection opened leaves the sink disconnected, and every later log is dropped without an error;
    only a flush says so ('... disconnected', '... severed'). A flush that times out on a slow or absent hub is not a
    loss. `exit_code`: 0 for a ROS launch respawn, non-zero for a unit that restarts only on failure."""
    import threading

    if recording is None:
        import rerun as rr

        recording = rr.get_global_data_recording()

    def watch():
        while True:
            time.sleep(period_s)
            try:
                recording.flush(timeout_sec=10.0)
            except RuntimeError as error:
                if "disconnected" in str(error) or "severed" in str(error):
                    say(f"rerun: the viewer hub's connection is gone ({error}); exiting to be started over")
                    os._exit(exit_code)
                    return

    thread = threading.Thread(target=watch, name="rerun-sink-watch", daemon=True)
    thread.start()
    return thread


def hub_instance(connect: str | None) -> str | None:
    """Which hub process answers at `connect`, as `<boot id>:<pid>:<its start>`, or None: no hub, one on another
    host, or one whose process this user cannot see. A hub that restarted (empty) is another instance."""
    from urllib.parse import urlparse

    url = urlparse((connect or "").removeprefix("rerun+"))
    try:
        with socket.socket() as probe:   # an address binds only on the host that has it
            probe.bind((url.hostname or "", 0))
        listeners = subprocess.run(["ss", "-H", "-ltnp", f"sport = :{url.port or PORT}"], check=True,
                                   capture_output=True, text=True, timeout=2).stdout
        pid = re.search(r"pid=(\d+)", listeners).group(1)
        start = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19]
        return f"{Path('/proc/sys/kernel/random/boot_id').read_text().strip()}:{pid}:{start}"
    except (OSError, subprocess.SubprocessError, AttributeError, IndexError, ValueError):
        return None


class HubStatics:
    """What this host's producers have already logged static into the hub that is running, so one that restarts does
    not log it again.

    Rerun 0.36's hub never deduplicates: it keeps every static message it is sent, and past its memory limit it drops
    everything else first, then its oldest statics. A producer that logs megabytes of meshes at each start so fills
    the buffer with copies, and a window that joins gets seconds of camera history and loses the earliest statics.
    `path` records, per name, the hub instance, the content's digest and when it was sent. Sent again: to another
    instance, on another digest, after `max_age_s` (the hub may have dropped it), or whenever the instance cannot be
    told (a hub elsewhere, a file sink)."""

    def __init__(self, path: Path, connect: str | None, *, max_age_s: float = 86400.0):
        self.path, self.connect, self.max_age_s = Path(path), connect, max_age_s

    def _rows(self) -> dict:
        try:
            rows = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return rows if isinstance(rows, dict) else {}

    def holds(self, name: str, digest: str) -> bool:
        row, hub = self._rows().get(name), hub_instance(self.connect)
        return (hub is not None and isinstance(row, dict) and row.get("hub") == hub and row.get("digest") == digest
                and 0 <= time.time() - row.get("t", 0) < self.max_age_s)

    def note(self, name: str, digest: str, recording) -> None:
        """`name` is in the hub: recorded once the stream confirms it (a flush that fails leaves it to be sent again)."""
        hub = hub_instance(self.connect)
        if hub is None:
            return
        try:
            recording.flush(timeout_sec=5.0)
            rows = {k: v for k, v in self._rows().items() if isinstance(v, dict) and v.get("hub") == hub}
            rows[name] = {"hub": hub, "digest": digest, "t": time.time()}
            tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(rows, sort_keys=True))
            tmp.replace(self.path)
        except (OSError, RuntimeError):
            return


def set_capture_time(t_ns: int) -> None:
    """Stamp the shared wall-clock timeline (nanoseconds since the epoch)."""
    import numpy as np

    if (rr := _never_waits) is None:
        import rerun as rr

    rr.set_time(TIMELINE, timestamp=np.datetime64(int(t_ns), "ns"))


class RateLimiter:
    """`ready()` is true at most `fps` times a second; 0 means never (the pane stays idle)."""

    def __init__(self, fps: float):
        self.interval = 1.0 / fps if fps > 0 else None
        self._last = 0.0

    def ready(self) -> bool:
        if self.interval is None:
            return False
        now = time.monotonic()
        if now - self._last >= self.interval:
            self._last = now
            return True
        return False
