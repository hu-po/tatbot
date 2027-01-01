"""The wrist D405s, read from the socket of visiond, the one program that has them open.

visiond writes every set of colour and depth, the depth laid onto the colour's pixels, from stack start to stack stop.
One reader thread per process drains the socket. visiond drops a client that stalls a set's write for 20 ms, so the
thread decodes nothing: it keeps each camera's newest pairs, and a camera decodes only the frames a reading takes.

A reading's frames were all exposed after it was asked for, by visiond's own exposure stamps (`visiond_wire.exposure_ns`), not
merely received after that.
"""
from __future__ import annotations

import collections
import json
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from tatbot_description import repo_root

sys.path.insert(0, str(repo_root(None) / "scripts/lib"))
sys.path.insert(0, str(repo_root(None) / "scripts/vision"))
import visiond_wire
from rgbd_geometry import RS_DISTORTION_MODELS, alignment_transform, camera_rays, color_depth_m

SOCKET = "/tmp/tatbot-d405-frames.sock"   # visiond's wrist socket (rust/visiond/src/main.rs)
KEEP = 30         # frames kept per camera: 6 s at 5 fps
# How long a reading waits for a frame before it fails: a camera has sent nothing for 6.2 s and gone on by itself (the drawing
# session's wrist::patience_s, in wrist_feed.hpp, is the same).
WAIT_S = 10.0


def called(serial: str) -> str:
    """What a person knows this camera by."""
    import wrist_cameras

    role = next((c["role"] for c in wrist_cameras.registry(repo_root(None)) if c["serial"] == serial), "of no arm")
    return f"wrist camera {role} (serial {serial})"


@dataclass(frozen=True)
class Frame:
    """One camera's colour and depth from one set, still encoded."""

    serial: str
    number: int                   # the device's frame number
    exposed_ns: tuple[int, int]   # the exposure's start and end, host unix ns
    received_ns: int              # visiond's host stamp for the frame
    arrived_s: float              # time.monotonic() when this process read the set
    color: tuple                  # (metadata, payload descriptor, bytes)
    depth: tuple
    seq: int = 0                  # monotonic per-serial stream counter (survives a restart of visiond)


def frames_of(header: dict, payloads: list[bytes], arrived_s: float) -> dict[str, Frame]:
    """Each camera's aligned pair in one set, by serial: a depth frame `aligned_to` a colour frame of the same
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
    """visiond's wrist socket drained by one daemon thread, each camera's newest frames kept for the readings that take
    them. Shared by every camera of the process on the same socket (`acquire`, `release`)."""

    def __init__(self, path: str, keep: int = KEEP):
        self.path, self.keep, self.users = Path(path), int(keep), 0
        self.error: str | None = None
        self._frames: dict[str, collections.deque] = {}
        self._seq: dict[str, int] = {}
        self._changed = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="wrist-owner-stream", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                reader = visiond_wire.UnixWireReader(self.path, connect_timeout_s=WAIT_S, stop_event=self._stop)
            except Exception as error:   # visiond is not up: the readings wait and say why
                self._failed(f"{type(error).__name__}: {error}")
                self._stop.wait(0.5)
                continue
            try:
                while not self._stop.is_set():
                    header, payloads = reader.receive_raw()
                    self._add(frames_of(header, payloads, time.monotonic()))
            except Exception as error:   # visiond restarted or the socket broke: connect again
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
                    raise RuntimeError(f"{called(serial)}: no picture in {timeout_s:g} s. " + (
                        f"visiond on {self.path} said: {self.error}" if self.error else
                        "See that its USB cable sits tight at both ends, or unplug it and plug it in again. "
                        "`tatbot rig check` says how it is linked"))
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
    """One wrist D405. With no `serial`, the one stack.yaml names by role (inspect.configured_serial). `size`, `k`,
    `dist` and `model` are its colour picture's; the depth has the same pixels, so `k_depth` is `k`."""

    def __init__(self, serial: str = "", *, depth: bool = False, socket: str = SOCKET, keep: int = KEEP,
                 wait_s: float = WAIT_S):
        from tatbot_bridge import capture

        from tatbot_calib.inspect import configured_serial

        self.serial, self.depth, self.wait_s = serial or configured_serial(), depth, float(wait_s)
        self.lock, self.stamp_ns, self.last = threading.Lock(), None, -1
        self.capture_timestamps, self.raw_depth = [], []
        self.stream = acquire(socket, keep)
        try:
            first = self.stream.next_frame(self.serial, -1, timeout_s=self.wait_s)
            color_meta, depth_meta = first.color[0], first.depth[0]
            intrinsics = capture.intrinsics_of(color_meta)
            self.k, self.dist = capture.k_dist(intrinsics)
            # the SDK's names for the lens models, as every saved wrist frame has them
            self.model = {ours: sdk for sdk, ours in RS_DISTORTION_MODELS.items()}[intrinsics["distortion_model"]]
            self.size = (int(intrinsics["width"]), int(intrinsics["height"]))
            profile = color_meta.get("profile") or {}
            self.fps = int(round(float(profile.get("fps_num", 0)) / max(float(profile.get("fps_den", 1)), 1.0)))
            self.k_depth, self.depth_scale = self.k, float(depth_meta["attributes"]["depth_units_m"])
            # the depth lies on the colour's pixels but is measured along the depth camera's axis (gauge.colour_points)
            laid = depth_meta["attributes"].get("alignment_calibration")
            self.laid = None if laid is None else (camera_rays(json.dumps(intrinsics)), laid, intrinsics)
            rotation, translation = (np.eye(3), np.zeros(3)) if laid is None else alignment_transform(laid, intrinsics)
            optics = {"fx": float(self.k[0, 0]), "fy": float(self.k[1, 1]), "ppx": float(self.k[0, 2]),
                      "ppy": float(self.k[1, 2]), "model": self.model, "coeffs": self.dist.tolist()}
            self.depth_metadata = {"serial": self.serial, "aligned_to_color": True, "depth_units_m": self.depth_scale,
                                   "width": self.size[0], "height": self.size[1],
                                   "color_intrinsics": {"k": self.k.tolist(), "coeffs": self.dist.tolist(),
                                                        "model": self.model},
                                   "color_from_depth": {"rotation": rotation.ravel(order="F").tolist(),
                                                        "translation_m": translation.tolist(),
                                                        "rotation_layout": "column_major"},
                                   "intrinsics": optics, "source": "owner"}
        except BaseException:
            self.close()
            raise

    def grab_both(self, n: int, observe=None) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """n colour frames, and n depth frames in metres along the colour camera's axis (empty without depth), one after
        the other, the first exposed from this call on: the arm has moved. The raw depth, the stamps and the last
        exposure's end stay on the camera."""
        colors, depths, raw_depth, timestamps = [], [], [], []
        with self.lock:
            exposed_after, stamp_ns = time.time_ns(), None
            for _ in range(n):
                frame = self.stream.next_frame(self.serial, self.last, exposed_after, self.wait_s)
                self.last, exposed_after, stamp_ns = frame.seq, None, frame.exposed_ns[1]
                color, raw, units = decode(frame)
                colors.append(color)
                timestamps.append(self._stamps(frame, observe))
                if self.depth:
                    raw_depth.append(raw)
                    metres = raw.astype(np.float32) * units
                    depths.append(metres if self.laid is None else color_depth_m(metres, *self.laid).astype(np.float32))
        self.raw_depth, self.capture_timestamps, self.stamp_ns = raw_depth, timestamps, stamp_ns
        return colors, depths

    @staticmethod
    def _stamps(frame: Frame, observe) -> dict:
        """A frame's stamps, its exposure, and the joints `observe` reads as it is taken."""
        def source(meta):   # visiond has every device's clock on the host's
            stamps = meta["timestamps"]
            return int(stamps.get("normalized_unix_ns") or stamps["host_unix_ns"]) / 1e6, "timestamp_domain.system_time"

        (color_ms, color_domain), (depth_ms, depth_domain) = source(frame.color[0]), source(frame.depth[0])
        return {"received_at_ns": frame.received_ns, "received_monotonic_s": frame.arrived_s,
                "color_ms": color_ms, "color_domain": color_domain, "depth_ms": depth_ms, "depth_domain": depth_domain,
                "color_frame_number": frame.number, "depth_frame_number": frame.number,
                "exposure_start_ns": frame.exposed_ns[0], "exposure_end_ns": frame.exposed_ns[1],
                "joints": None if observe is None else observe()}

    def close(self) -> None:
        """The stream loses a user; the last one stops its thread."""
        if self.stream is not None:
            release(self.stream)
        self.stream = None
