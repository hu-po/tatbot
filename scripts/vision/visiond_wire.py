"""Python client for visiond's bounded synchronized-frame Unix transport.

The Rust producer owns the wire contract in ``rust/visiond/src/transport.rs``.
Keep the small decoder here so every Python vision consumer gets identical
validation without copying socket code.
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from pathlib import Path

import cv2
import numpy as np

WIRE_MAGIC = "tatbot-vision-frame-set"
WIRE_VERSION = 1
MAX_HEADER_BYTES = 4 * 1024 * 1024
MAX_PAYLOAD_BYTES = 128 * 1024 * 1024


def payload_descriptor(payload: dict) -> tuple[str, dict]:
    if len(payload) != 1:
        raise ValueError("wire payload descriptor must have one variant")
    variant, fields = next(iter(payload.items()))
    return variant.lower(), fields


def exposure_ns(metadata: dict) -> tuple[int, int] | None:
    """A frame's exposure as (start, end) in host unix ns: the owner's normalized source stamp ends it and the
    frame's `actual_exposure_us` attribute is its length (0 when the owner reports none). None when the source
    clock is not normalized to unix time. ValueError for a malformed stamp or an exposure outside 0-200 ms, the time
    between two frames at 5 fps: a D405 over something dark exposes for up to 165 ms."""
    end = metadata["timestamps"].get("normalized_unix_ns")
    if end is None:
        return None
    length = float((metadata.get("attributes") or {}).get("actual_exposure_us", 0)) * 1000
    if type(end) is not int or not np.isfinite(length) or not 0 <= length <= 200_000_000:
        raise ValueError("invalid owner exposure timing")
    return end - int(length), end


def decode_video(data: bytes, descriptor: dict) -> np.ndarray:
    width, height = int(descriptor["width"]), int(descriptor["height"])
    pixel_format = descriptor["format"].lower()
    if width <= 0 or height <= 0:
        raise ValueError("video descriptor has empty geometry")
    if pixel_format == "jpeg":
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != (height, width):
            raise ValueError("invalid JPEG payload geometry")
        return frame
    if pixel_format == "yuyv":
        if width % 2 or len(data) != width * height * 2:
            raise ValueError("invalid YUYV payload geometry")
        packed = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 2)
        return cv2.cvtColor(packed, cv2.COLOR_YUV2BGR_YUY2)
    if pixel_format == "y8":
        if len(data) != width * height:
            raise ValueError("invalid Y8 payload length")
        gray = np.frombuffer(data, dtype=np.uint8).reshape(height, width)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if pixel_format not in ("bgr8", "rgb8"):
        raise ValueError(f"vision consumer needs decoded BGR/RGB pixels, got {pixel_format}")
    expected = width * height * 3
    if len(data) != expected:
        raise ValueError(f"video payload is {len(data)} bytes, expected {expected}")
    frame = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if pixel_format == "rgb8" else frame


def decode_depth(data: bytes, descriptor: dict) -> np.ndarray:
    """Z16 depth as a (height, width) uint16 array in the sensor's raw units.

    The D405 reports 0.1 mm per unit (`depth_units_m` in the frame metadata
    attributes); most other D4xx report 1 mm. Readers scale by that attribute,
    never by an assumed constant.
    """
    width, height = int(descriptor["width"]), int(descriptor["height"])
    if width <= 0 or height <= 0:
        raise ValueError(f"depth descriptor has an empty geometry {width}x{height}")
    expected = width * height * 2
    if len(data) != expected:
        raise ValueError(f"depth payload is {len(data)} bytes, expected {expected}")
    return np.frombuffer(data, dtype="<u2").reshape(height, width)


class UnixWireReader:
    def __init__(self, path: Path, connect_timeout_s: float = 10.0, *, stop_event: threading.Event | None = None):
        deadline = time.monotonic() + connect_timeout_s
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            while stop_event is None or not stop_event.is_set():
                try:
                    self.socket.connect(str(path))
                    return
                except (FileNotFoundError, ConnectionRefusedError) as error:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"visiond socket did not appear at {path}") from error
                    if stop_event is None:
                        time.sleep(0.1)
                    else:
                        stop_event.wait(0.1)
            raise RuntimeError("visiond subscription cancelled during connection")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.socket.close()

    def _read_exact(self, count: int) -> bytes:
        chunks = []
        remaining = count
        while remaining:
            chunk = self.socket.recv(remaining)
            if not chunk:
                raise EOFError("visiond socket closed")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def receive_raw(self) -> tuple[dict, list[bytes]]:
        """One set's validated header and its payload bytes, nothing decoded.

        The owner writes each set to every client with a 20 ms timeout and drops
        a client that stalls it; a multi-camera set runs to tens of MB, so a
        reader that converts each frame between payload reads stalls that long
        whenever OpenCV is cold or the node is loaded (measured 5 of 6 readers
        dropped under a running tracker). Nothing here touches a pixel.
        """
        header_length = struct.unpack(">I", self._read_exact(4))[0]
        if not 0 < header_length <= MAX_HEADER_BYTES:
            raise ValueError(f"invalid wire header length {header_length}")
        header = json.loads(self._read_exact(header_length))
        if header.get("magic") != WIRE_MAGIC or header.get("version") != WIRE_VERSION:
            raise ValueError("unsupported visiond frame-set wire format")
        payloads = []
        for wire_frame in header["frames"]:
            variant, descriptor = payload_descriptor(wire_frame["payload"])
            if variant not in ("video", "depth"):
                raise ValueError(f"vision consumer needs decoded video or depth, got {variant}")
            count = int(descriptor["bytes"])
            if not 0 <= count <= MAX_PAYLOAD_BYTES:
                raise ValueError(f"invalid payload length {count}")
            payloads.append(self._read_exact(count))
        return header, payloads

    def receive(self) -> dict:
        """The next decoded set; the whole set is drained before decoding starts."""
        return decode_frame_set(*self.receive_raw())


def decode_frame_set(header: dict, payloads: list[bytes]) -> dict:
    """Decode one raw set (from ``receive_raw``) into images and depth arrays."""
    frames = {}
    for wire_frame, payload in zip(header["frames"], payloads, strict=True):
        variant, descriptor = payload_descriptor(wire_frame["payload"])
        metadata = wire_frame["metadata"]
        # One sensor may deliver both a colour and a depth frame in a set
        # (the D405 pair); keep both under the sensor rather than letting
        # the second overwrite the first.
        entry = frames.setdefault(metadata["sensor_name"], {"metadata": metadata})
        if variant == "video":
            entry["image"] = decode_video(payload, descriptor)
            entry["image_metadata"] = metadata
        elif variant == "depth":
            entry["depth"] = decode_depth(payload, descriptor)
            entry["depth_metadata"] = metadata
            units = (metadata.get("attributes") or {}).get("depth_units_m")
            entry["depth_units_m"] = float(units) if units is not None else None
        else:
            raise ValueError(f"vision consumer needs decoded video or depth, got {variant}")
    return {
        "sequence": int(header["sequence"]),
        "timestamp_basis": header.get("timestamp_basis", "unknown"),
        "timestamp_ns": int(header["timestamp_ns"]),
        "maximum_skew_ns": int(header["maximum_skew_ns"]),
        "frames": frames,
    }
