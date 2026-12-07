"""The wrist D405s read from their owner's stream instead of opened here (stack.yaml `wrist_source.mode: owner`).

visiond owns both wrist D405s on the ros node and writes every set of aligned colour and depth to its Unix socket
(`wrist_source.socket`) from stack start to stack stop. One reader thread per process drains the socket. The owner drops
a client that stalls a set's write for 20 ms, so the thread decodes nothing: it keeps each camera's newest pairs
(`wrist_source.keep`), and a camera decodes only the frames a reading takes. Nothing here opens a device, claims the
wrist cameras or waits for auto exposure (ros/README.md, beside the wrist tap).

`OwnerWristCamera` has the surface the executor, tracker, gauge and calib read of `inspect.WristCamera`: `grab_both`
with `fresh` meaning exposed after the call, by the owner's exposure stamps (`visiond_wire.exposure_ns`), not merely
received after it.
"""
from __future__ import annotations

import collections
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from tatbot_description import repo_root

sys.path.insert(0, str(repo_root(None) / "scripts/vision"))
import visiond_wire  # noqa: E402

SOCKET = "/tmp/tatbot-d405-frames.sock"   # visiond's D405 owner socket (rust/visiond/src/main.rs)
KEEP = 30         # frames kept per camera: 2 s at 15 fps, 6 s at 5
WAIT_S = 5.0      # how long a reading waits for a frame before it fails like a pipeline that stalled


@dataclass(frozen=True)
class Frame:
    """One camera's aligned colour and depth from one owner set, still encoded."""

    serial: str
    number: int                   # the device's frame number
    exposed_ns: tuple[int, int]   # the exposure's start and end, host unix ns
    received_ns: int              # the owner's host stamp for the frame
    arrived_s: float              # time.monotonic() when this process read the set
    color: tuple                  # (metadata, payload descriptor, bytes)
    depth: tuple
    seq: int = 0                  # monotonic per-serial stream counter (survives owner restart)


def frames_of(header: dict, payloads: list[bytes], arrived_s: float) -> dict[str, Frame]:
    """Each camera's aligned pair in one owner set, by serial: a depth frame `aligned_to` a colour frame of the same
    sequence. A camera whose pair is incomplete or straddles two sequences is left out of this set."""
    entries = {}
    for wire, data in zip(header["frames"], payloads, strict=True):
        variant, descriptor = visiond_wire.payload_descriptor(wire["payload"])
        entries[(wire["metadata"]["sensor_name"], variant)] = (wire["metadata"], descriptor, data)
    out = {}
    for (_, variant), depth in entries.items():
        attributes = depth[0].get("attributes") or {}
        if variant != "depth" or (color := entries.get((attributes.get("aligned_to"), "video"))) is None:
            continue
        if color[0].get("sequence") != depth[0].get("sequence"):
            continue
        serial, stamps = str(attributes.get("device_serial", "")), depth[0]["timestamps"]
        window = visiond_wire.exposure_ns(depth[0]) or (int(stamps["host_unix_ns"]),) * 2
        out[serial] = Frame(serial, int(attributes["frame_number"]), window, int(stamps["host_unix_ns"]), arrived_s,
                            color, depth)
    return out


class OwnerStream:
    """The owner's socket drained by one daemon thread, each camera's newest frames kept for the readings that take
    them. Shared by every camera of the process on the same socket (`acquire`, `release`)."""

    def __init__(self, path: str, keep: int = KEEP, connect=None):
        self.path, self.keep, self.users = Path(path), int(keep), 0
        self.error: str | None = None
        self._connect = connect or self._unix
        self._frames: dict[str, collections.deque] = {}
        self._seq: dict[str, int] = {}
        self._changed = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="wrist-owner-stream", daemon=True)
        self._thread.start()

    def _unix(self):
        return visiond_wire.UnixWireReader(self.path, connect_timeout_s=WAIT_S, stop_event=self._stop)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                reader = self._connect()
            except Exception as error:   # no owner yet: the readings wait and say why
                self._failed(f"{type(error).__name__}: {error}")
                self._stop.wait(0.5)
                continue
            try:
                while not self._stop.is_set():
                    header, payloads = reader.receive_raw()
                    self._add(frames_of(header, payloads, time.monotonic()))
            except Exception as error:   # the owner restarted or the socket broke: connect again
                self._failed(f"{type(error).__name__}: {error}")
            finally:
                reader.close()

    def _failed(self, error: str) -> None:
        with self._changed:
            self.error = error

    def _add(self, frames: dict[str, Frame]) -> None:
        with self._changed:
            self.error = None
            for serial, frame in frames.items():
                seq = self._seq.get(serial, 0) + 1
                self._seq[serial] = seq
                self._frames.setdefault(serial, collections.deque(maxlen=self.keep)).append(replace(frame, seq=seq))
            self._changed.notify_all()

    def newest(self, serial: str) -> Frame | None:
        with self._changed:
            kept = self._frames.get(serial)
            return kept[-1] if kept else None

    def next_frame(self, serial: str, after: int, exposed_after_ns: int | None = None,
                   timeout_s: float = WAIT_S) -> Frame:
        """The oldest kept frame of `serial` sequenced past `after` (and, with `exposed_after_ns`, exposed from then),
        waiting for one. RuntimeError past `timeout_s`, as from a pipeline that stalled: the reading fails and
        says why."""
        deadline = time.monotonic() + timeout_s
        with self._changed:
            while True:
                for frame in self._frames.get(serial, ()):
                    if frame.seq > after and (exposed_after_ns is None or frame.exposed_ns[0] >= exposed_after_ns):
                        return frame
                if (remaining := deadline - time.monotonic()) <= 0:
                    raise RuntimeError(f"wrist D405 {serial}: no frame from its owner ({self.path}) in {timeout_s:g} s"
                                       + (f" ({self.error})" if self.error else ""))
                self._changed.wait(remaining)

    def close(self) -> None:
        self._stop.set()


_STREAMS: dict[str, OwnerStream] = {}
_STREAMS_LOCK = threading.Lock()


def acquire(path: str | Path, keep: int = KEEP) -> OwnerStream:
    """The process's stream on `path`, started at its first user."""
    key = str(Path(path))
    with _STREAMS_LOCK:
        stream = _STREAMS.get(key)
        if stream is None:
            stream = _STREAMS[key] = OwnerStream(key, keep)
        stream.users += 1
        return stream


def release(stream: OwnerStream) -> None:
    """One user fewer; the last one stops the thread."""
    with _STREAMS_LOCK:
        stream.users -= 1
        if stream.users <= 0 and _STREAMS.get(str(stream.path)) is stream:
            del _STREAMS[str(stream.path)]
            stream.close()


def decode(frame: Frame) -> tuple[np.ndarray, np.ndarray, float]:
    """(BGR colour, raw z16 depth, its metres per unit) of one kept frame."""
    _, color_descriptor, color = frame.color
    depth_meta, depth_descriptor, depth = frame.depth
    return (visiond_wire.decode_video(color, color_descriptor), visiond_wire.decode_depth(depth, depth_descriptor),
            float(depth_meta["attributes"]["depth_units_m"]))


class OwnerWristCamera:
    """A wrist D405 read from its owner's stream: inspect.WristCamera's surface, with nothing opened here. With no
    `serial`, the one stack.yaml names by role (inspect.configured_serial). The size and rate are the owner's, so
    `width`, `height` and `fps` are taken for WristCamera's signature and ignored. Its depth is always aligned to
    its colour (the owner aligns it), so `aligned` is True whatever is asked, and `claim` is moot: no reading here
    competes for the device."""

    pipe = None   # no pipeline: wrist_tap polls newest() instead

    def __init__(self, serial: str = "", width: int = 1280, height: int = 720, fps: int = 30, depth: bool = False,
                 aligned: bool = False, tap=None, preview=None, claim: bool = True, *, socket: str = SOCKET,
                 keep: int = KEEP, wait_s: float = WAIT_S, stream: OwnerStream | None = None):
        from tatbot_bridge import capture

        from tatbot_session.inspect import configured_serial

        self.serial = serial or configured_serial()
        self.wait_s, self.depth, self.aligned, self.align = float(wait_s), depth, True, None
        self.stream = stream if stream is not None else acquire(socket, keep)
        self._shared, self.lock, self.stamp_ns, self.last = stream is None, threading.Lock(), None, -1
        self.capture_timestamps, self.raw_depth = [], []
        self.tap = self.preview = None
        try:
            first = self.stream.next_frame(self.serial, -1, timeout_s=self.wait_s)
            color_meta, depth_meta = first.color[0], first.depth[0]
            intrinsics = capture.intrinsics_of(color_meta)
            self.k, self.dist = capture.k_dist(intrinsics)
            self.model = str(intrinsics.get("model", "brown_conrady"))
            profile = color_meta.get("profile") or {}
            self.fps = int(round(float(profile.get("fps_num", 0)) / max(float(profile.get("fps_den", 1)), 1.0)))
            self.k_depth, self.depth_scale = self.k, float(depth_meta["attributes"]["depth_units_m"])
            optics = {"fx": float(self.k[0, 0]), "fy": float(self.k[1, 1]), "ppx": float(self.k[0, 2]),
                      "ppy": float(self.k[1, 2]), "model": self.model, "coeffs": self.dist.tolist()}
            self.depth_metadata = {"serial": self.serial, "aligned_to_color": True, "depth_units_m": self.depth_scale,
                                   "width": int(intrinsics["width"]), "height": int(intrinsics["height"]),
                                   "color_intrinsics": {"k": self.k.tolist(), "coeffs": self.dist.tolist(),
                                                        "model": self.model},
                                   "color_from_depth": {"rotation": [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0],
                                                        "translation_m": [0.0, 0.0, 0.0],
                                                        "rotation_layout": "column_major"},
                                   "intrinsics": optics, "source": "owner", "capture_epoch":
                                       depth_meta["attributes"].get("capture_epoch")}
            self.tap = tap(self) if tap else None
            self.preview = preview() if preview else None
        except BaseException:
            self.close()
            raise

    def grab(self, n: int) -> list[np.ndarray]:
        return self.grab_both(n)[0]

    def grab_both(self, n: int, observe=None, fresh: bool = False) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """n colour frames, and n depth frames in metres (empty without depth), consecutive in the owner's stream:
        `fresh`, the first exposed from this call on (a camera kept while the arm moved reads where it stands now);
        else from the newest kept one. Each frame's capture_timestamps entry carries its exposure."""
        colors, depths = [], []
        with self.lock:
            self.capture_timestamps, self.raw_depth = [], []
            exposed_after = time.time_ns() if fresh else None
            if not fresh and (newest := self.stream.newest(self.serial)) is not None:
                self.last = max(self.last, newest.seq - 1)
            for _ in range(n):
                frame = self.stream.next_frame(self.serial, self.last, exposed_after, self.wait_s)
                self.last, exposed_after = frame.seq, None
                color, raw, units = decode(frame)
                colors.append(color)
                if self.depth:
                    self.raw_depth.append(raw)
                    depths.append(raw.astype(np.float32) * units)
                    self.capture_timestamps.append(self._stamps(frame, observe))
            self.stamp_ns = frame.exposed_ns[1] if n else time.time_ns()
            last_depth = self.raw_depth[-1] if self.depth and self.raw_depth else None
            stamp_ns = self.stamp_ns
        if self.tap is not None and colors:   # references only; the tap thread encodes and publishes
            self.tap.put(colors[-1], last_depth, stamp_ns)
        return colors, depths

    @staticmethod
    def _stamps(frame: Frame, observe) -> dict:
        """WristCamera's capture_timestamps keys, from the owner's stamps, and the exposure it adds."""
        color_meta, depth_meta = frame.color[0], frame.depth[0]

        def source(meta):
            stamps = meta["timestamps"]
            value = stamps.get("normalized_unix_ns", stamps["host_unix_ns"])
            return int(value) / 1e6, str(stamps.get("source_domain", "host_unix"))

        (color_ms, color_domain), (depth_ms, depth_domain) = source(color_meta), source(depth_meta)
        return {"received_at_ns": frame.received_ns, "received_monotonic_s": frame.arrived_s,
                "color_ms": color_ms, "color_domain": color_domain, "depth_ms": depth_ms, "depth_domain": depth_domain,
                "color_frame_number": frame.number, "depth_frame_number": frame.number,
                "exposure_start_ns": frame.exposed_ns[0], "exposure_end_ns": frame.exposed_ns[1],
                "joints": None if observe is None else observe(), "source": "owner"}

    def newest(self):
        """(BGR colour, raw depth or None, its exposure's end) of the newest kept frame, or None: the tap's poll."""
        if (frame := self.stream.newest(self.serial)) is None:
            return None
        color, raw, _ = decode(frame)
        return color, raw if self.depth else None, frame.exposed_ns[1]

    def close(self) -> None:
        """The previews close, the tap is told to stop, and the stream loses a user (the last stops its thread)."""
        for part in (getattr(self, "preview", None), getattr(self, "tap", None)):
            if part is not None:
                part.close()
        if self._shared and self.stream is not None:
            release(self.stream)
        self.stream = None
