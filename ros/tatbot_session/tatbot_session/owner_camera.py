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
import json
import math
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from tatbot_description import repo_root

sys.path.insert(0, str(repo_root(None) / "scripts/vision"))
import visiond_wire

from tatbot_session.inspect import WristFrames, _camera_role, _valid_roi_px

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


_WIRE_EXPOSURE_FIELDS = (
    ("actual_exposure_us", "actual_exposure"),
    ("gain_level", "gain_level"),
    ("exposure_roi_left", "exposure_roi_left"),
    ("exposure_roi_right", "exposure_roi_right"),
    ("exposure_roi_top", "exposure_roi_top"),
    ("exposure_roi_bottom", "exposure_roi_bottom"),
)


def _parse_wire_number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(out):
        return None
    return int(out) if out.is_integer() else out


def _wire_exposure_settings(meta: dict) -> dict:
    """Translate visiond wire frame exposure attributes into inspect.exposure_sample's keys and units."""
    attrs = meta.get("attributes") if isinstance(meta, dict) else None
    if not isinstance(attrs, dict):
        return {}
    out = {}
    for wire_key, dst_key in _WIRE_EXPOSURE_FIELDS:
        if (val := _parse_wire_number(attrs.get(wire_key))) is not None:
            out[dst_key] = val
    return out


def _parse_effective_options(raw) -> dict | None:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _select_owner_sensor_options(parsed: dict) -> dict:
    sensors = parsed.get("sensors")
    if not isinstance(sensors, list):
        return {}
    sensor = next((s for s in sensors if isinstance(s, dict) and s.get("depth")), None)
    if sensor is None:
        sensor = next((s for s in sensors if isinstance(s, dict)), None)
    options = sensor.get("options") if isinstance(sensor, dict) else None
    return options if isinstance(options, dict) else {}


_LIMIT_FAIL_STATUSES = frozenset({"error", "failed", "unsupported", "partial"})


def _norm_status(value) -> str | None:
    return value.strip().lower() if isinstance(value, str) and value.strip() else None


def _nonempty_str(mapping, key: str) -> str | None:
    if isinstance(mapping, dict) and isinstance(mapping.get(key), str) and mapping[key].strip():
        return mapping[key].strip()
    return None


def _record_limit_issue(out: dict, stage_key: str, err_key: str, stage: str, err: str | None) -> None:
    out[stage_key] = stage
    if err:
        out[err_key] = err


def _extract_one_owner_limit(options: dict, out: dict, opt_key: str, toggle_key: str,
                             stage_key: str, err_key: str) -> None:
    opt = options.get(opt_key)
    if not isinstance(opt, dict):
        return
    req, eff = _parse_wire_number(opt.get("requested")), _parse_wire_number(opt.get("effective"))
    opt_status = _norm_status(opt.get("prestart_status"))
    tog = options.get(toggle_key)
    tog_eff = _parse_wire_number(tog.get("effective")) if isinstance(tog, dict) else None
    tog_status = _norm_status(tog.get("prestart_status")) if isinstance(tog, dict) else None
    err = _nonempty_str(opt, "prestart_error") or _nonempty_str(tog, "prestart_error")
    if req is None and opt_status is None and tog_eff != 1:
        return
    if opt_status in _LIMIT_FAIL_STATUSES or tog_status in _LIMIT_FAIL_STATUSES:
        _record_limit_issue(out, stage_key, err_key, "failed", err)
        return
    if opt_status == "skipped" or tog_status == "skipped":
        _record_limit_issue(out, stage_key, err_key, "skipped", err)
        return
    if tog_eff == 0 and req is not None:
        _record_limit_issue(out, stage_key, err_key, "failed", err)
        return
    # A status-only toggle can confirm application. Older writers used explicit null for an unsupported toggle.
    confirmed = tog_eff == 1 or (tog_eff is None and opt_status == "applied" and tog_status == "applied"
                                 and _parse_wire_number(tog.get("prestart_applied", 1)) == 1)
    if eff is not None and confirmed:
        out[opt_key] = float(eff)
        if opt_status == "applied":
            out[stage_key] = "pre_start"
    elif req is not None:
        if eff is not None:
            out[opt_key] = float(eff)
        out[stage_key] = "unconfirmed"


def _extract_owner_limits(options: dict, out: dict) -> None:
    for opt_key, toggle_key, stage_key, err_key in (
        ("auto_gain_limit", "auto_gain_limit_toggle", "gain_limit_stage", "gain_limit_error"),
        ("auto_exposure_limit_us", "auto_exposure_limit_toggle", "exposure_limit_stage", "exposure_limit_error"),
    ):
        _extract_one_owner_limit(options, out, opt_key, toggle_key, stage_key, err_key)


def _extract_owner_roi(options: dict, out: dict) -> None:
    roi_opt = options.get("auto_exposure_roi")
    if not isinstance(roi_opt, dict):
        return
    if (req_roi := _valid_roi_px(roi_opt.get("requested"))) is not None:
        out["roi_requested_px"] = req_roi
    status = _norm_status(roi_opt.get("status"))
    err = _nonempty_str(roi_opt, "error")
    confirmed_ok = err is None and status in (None, "applied", "ok")
    eff_roi = _valid_roi_px(roi_opt.get("effective")) if confirmed_ok else None
    if eff_roi is not None:
        out["roi_readback_px"] = eff_roi
        out["roi_confirmed"] = True
    elif "roi_requested_px" in out or status is not None or err is not None:
        out["roi_readback_px"] = None
        out["roi_confirmed"] = False
        if err:
            out["roi_readback_error"] = err


def _owner_exposure_metadata(depth_attrs: dict, color_attrs: dict, serial: str) -> dict:
    """Extract applied exposure controls from visiond's effective_sensor_options attribute."""
    raw = depth_attrs.get("effective_sensor_options") or color_attrs.get("effective_sensor_options")
    parsed = _parse_effective_options(raw)
    out: dict = {}
    role = ""
    if parsed is not None:
        req_cfg = parsed.get("requested") if isinstance(parsed.get("requested"), dict) else {}
        if isinstance(req_cfg.get("role"), str):
            role = req_cfg["role"].strip()
        options = _select_owner_sensor_options(parsed)
        _extract_owner_limits(options, out)
        _extract_owner_roi(options, out)
    if role := role or _camera_role(serial):
        out["role"] = role
    return out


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
            depth_attrs = depth_meta.get("attributes") or {}
            color_attrs = color_meta.get("attributes") or {}
            self._last_effective_options_raw = (
                depth_attrs.get("effective_sensor_options") or color_attrs.get("effective_sensor_options")
            )
            self.depth_metadata = {"serial": self.serial, "aligned_to_color": True, "depth_units_m": self.depth_scale,
                                   "width": int(intrinsics["width"]), "height": int(intrinsics["height"]),
                                   "color_intrinsics": {"k": self.k.tolist(), "coeffs": self.dist.tolist(),
                                                        "model": self.model},
                                   "color_from_depth": {"rotation": [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0],
                                                        "translation_m": [0.0, 0.0, 0.0],
                                                        "rotation_layout": "column_major"},
                                   "intrinsics": optics, "source": "owner",
                                   "capture_epoch": depth_attrs.get("capture_epoch")}
            if exposure := _owner_exposure_metadata(depth_attrs, color_attrs, self.serial):
                self.depth_metadata["exposure"] = exposure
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
        frames = self.grab_frames(n, observe=observe, fresh=fresh, keep=True)
        return frames.colors, frames.depths

    def _observe_frame_options(self, frame: Frame) -> tuple[object, dict]:
        """Publish each change under the grab lock, even if a later frame in the batch times out."""
        d_attrs = frame.depth[0].get("attributes") or {}
        c_attrs = frame.color[0].get("attributes") or {}
        raw_opts = d_attrs.get("effective_sensor_options") or c_attrs.get("effective_sensor_options")
        epoch = d_attrs.get("capture_epoch")
        meta = self.depth_metadata
        if raw_opts != self._last_effective_options_raw or epoch != meta["capture_epoch"]:
            meta = {**meta, "capture_epoch": epoch}
            if exposure := _owner_exposure_metadata(d_attrs, c_attrs, self.serial):
                meta["exposure"] = exposure
            else:
                meta.pop("exposure", None)
            self.depth_metadata = meta
            self._last_effective_options_raw = raw_opts
        return raw_opts, meta.get("exposure", {})

    def _finalize_batch_meta(self, batch_exposures: list[tuple[object, dict]], timestamps: list[dict]) -> dict:
        meta = self.depth_metadata
        distinct_opts: list[dict] = []
        last_raw = object()
        for raw_opts, exp in batch_exposures:
            if not distinct_opts or raw_opts != last_raw:
                last_raw = raw_opts
                distinct_opts.append(dict(exp))
        if len(distinct_opts) > 1:
            if timestamps:
                for stamp, (_, exp) in zip(timestamps, batch_exposures, strict=True):
                    stamp["exposure"] = dict(exp)
            meta = dict(meta)
            meta["exposure_epochs"] = distinct_opts
        return meta

    def grab_frames(self, n: int, observe=None, fresh: bool = False, *, keep: bool = False) -> WristFrames:
        """Capture a batch under the device lock. Only legacy grab_both callers publish last-capture attributes."""
        colors, depths, raw_depth, timestamps, batch_exposures = [], [], [], [], []
        with self.lock:
            exposed_after = time.time_ns() if fresh else None
            if not fresh and (newest := self.stream.newest(self.serial)) is not None:
                self.last = max(self.last, newest.seq - 1)
            last_frame = None
            for _ in range(n):
                frame = self.stream.next_frame(self.serial, self.last, exposed_after, self.wait_s)
                last_frame = frame
                self.last, exposed_after = frame.seq, None
                batch_exposures.append(self._observe_frame_options(frame))
                color, raw, units = decode(frame)
                colors.append(color)
                if self.depth:
                    raw_depth.append(raw)
                    depths.append(raw.astype(np.float32) * units)
                    timestamps.append(self._stamps(frame, observe))
            batch_meta = self._finalize_batch_meta(batch_exposures, timestamps)
            stamp_ns = last_frame.exposed_ns[1] if last_frame is not None else time.time_ns()
            last_depth = raw_depth[-1] if self.depth and raw_depth else None
            frames = WristFrames(colors, depths, raw_depth, batch_meta, timestamps, stamp_ns)
            if keep:
                self.raw_depth, self.capture_timestamps, self.stamp_ns = raw_depth, timestamps, stamp_ns
        if self.tap is not None and colors:   # references only; the tap thread encodes and publishes
            self.tap.put(colors[-1], last_depth, stamp_ns)
        return frames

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
                "depth_settings": _wire_exposure_settings(depth_meta),
                "color_settings": _wire_exposure_settings(color_meta),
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
