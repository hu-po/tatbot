"""Shared overhead owner capture and optics; no ROS or arm driver is opened."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

OVERHEAD_TOPIC = "tatbot/vision/overhead-depth/capture"
COLOR, DEPTH = "overhead_depth_color", "overhead_depth_depth"
WORLD_FRAME = "overhead_depth_color_optical"
MAX_WINDOW_AGE_NS = 3_000_000_000  # visiond's select_capture limit on the start of a request


def _lib(repo: Path) -> None:
    for sub in ("scripts/lib", "scripts/vision"):
        path = str(repo / sub)
        if path not in sys.path:
            sys.path.insert(0, path)



def _depths_m(frame) -> tuple[np.ndarray | None, np.ndarray | None]:
    """A capture's aligned depth in metres: (along the colour lens's axis, as visiond sends it). visiond lays the depth
    on the colour's pixels, but each value is still measured along the depth lens's axis: read as the colour's, a point
    is millimetres off. The two are the same for an owner that does not say how its lenses stand."""
    if not frame:
        return None, None
    from rgbd_geometry import camera_rays, color_depth_m
    from visiond_wire import decode_depth

    metadata, _, data = frame
    attributes = metadata["attributes"]
    sent = decode_depth(data, metadata["profile"]).astype(np.float32) * float(attributes["depth_units_m"])
    if (laid := attributes.get("alignment_calibration")) is None:
        return sent, sent
    optics = attributes["intrinsics"]   # the colour's, whose pixels it has
    return color_depth_m(sent, camera_rays(optics), laid, json.loads(optics)).astype(np.float32), sent



def _decode(frame) -> np.ndarray:
    """A capture's colour payload as BGR, whatever encoding the owner published."""
    from visiond_wire import decode_video

    metadata, descriptor, data = frame
    profile = metadata["profile"]
    kind = str(descriptor.get("format", profile.get("format", ""))).lower()
    fmt = "jpeg" if kind in ("jpg", "mjpeg") else kind
    return np.ascontiguousarray(decode_video(data, {**profile, "format": fmt}))



class Camera:
    """The D555 owner's capture queryable over the tatbot bus."""

    def __init__(self, repo: Path):
        _lib(repo)
        from tatbot_cli import nodes

        from tatbot_bridge.stack import open_bus

        mapping = nodes.load(repo)
        owners = nodes.nodes_with(mapping, "overhead-depth")
        if len(owners) != 1:
            raise RuntimeError(f"expected exactly one overhead-depth node in config/nodes.json, found {owners}")
        self.owner = owners[0]
        self.session = open_bus(nodes.bus_endpoint(mapping, address="lan"))

    def close(self) -> None:
        self.session.close()

    def capture(self, after_ns: int, timeout_s: float = 4.0) -> dict:
        """A colour/depth set exposed at or after `after_ns`, as {image, metadata, stamp_ns, depth_profile,
        depth_metadata, depth_m, depth_sent_m}. Points come from `depth_m`; `depth_sent_m` is what `depth_metadata`
        describes, for a file that keeps the two together (rgbd_geometry.rgbd_frame reads it)."""
        from frame_set_wire import unpack

        deadline = time.monotonic() + timeout_s
        last = "no reply"
        while (remaining := deadline - time.monotonic()) > 0:
            now_ns = time.time_ns()
            if now_ns - after_ns >= MAX_WINDOW_AGE_NS:
                # Keep recent exposures eligible and leave time for the request to reach the owner.
                after_ns = now_ns - MAX_WINDOW_AGE_NS // 2
            window = {"after_ns": int(after_ns), "before_ns": now_ns - 30_000_000}
            if window["before_ns"] <= window["after_ns"]:
                time.sleep(min(0.05, remaining))
                continue
            replies = list(self.session.get(OVERHEAD_TOPIC, payload=json.dumps(window), timeout=min(2.0, remaining)))
            if not replies:
                last = "no reply"
            elif replies[0].err is not None:
                last = replies[0].err.payload.to_bytes().decode(errors="replace")
            else:
                header, frames = unpack(replies[0].ok.payload.to_bytes(), max_bytes=64 * 2**20)
                capture = self._decode_capture(header, frames, after_ns)
                if capture is not None:
                    return capture
                last = "only older exposures"
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
        raise RuntimeError(f"{OVERHEAD_TOPIC}: no capture exposed after the hold within {timeout_s:g} s ({last})")

    def _decode_capture(self, header: dict, frames: dict, after_ns: int) -> dict | None:
        """Validate the frame set and decode its pixels. Return None for an older exposure."""
        producer = ((header.get("envelope") or {}).get("producer") or {}).get("node")
        if producer != self.owner:
            raise RuntimeError(f"{OVERHEAD_TOPIC}: captured by {producer!r}, not the owner {self.owner!r}")
        if COLOR not in frames:
            raise RuntimeError(f"{OVERHEAD_TOPIC}: the capture carries no {COLOR}")
        color = frames[COLOR]
        metadata = color[0]
        depth = frames.get(DEPTH)
        depth_metadata = depth[0] if depth is not None else None
        if depth_metadata is not None and depth_metadata["attributes"].get("aligned_to") != COLOR:
            raise RuntimeError(f"{DEPTH}: capture depth is not aligned to {COLOR}")
        stamp = int(metadata["timestamps"]["normalized_unix_ns"])
        if stamp < after_ns:
            return None
        depth_m, depth_sent_m = _depths_m(depth)
        return {
            "image": _decode(color),
            "metadata": metadata,
            "stamp_ns": stamp,
            "depth_profile": depth_metadata.get("profile") if depth_metadata is not None else None,
            "depth_metadata": depth_metadata,
            "depth_m": depth_m,
            "depth_sent_m": depth_sent_m,
        }


def intrinsics_of(metadata: dict) -> dict:
    """The active colour optics the owner published with the frame (`tatbot.camera-intrinsics/1`)."""
    intrinsics = json.loads(metadata["attributes"]["intrinsics"])
    if intrinsics.get("schema") != "tatbot.camera-intrinsics/1":
        raise ValueError(f"{COLOR}: frame optics are {intrinsics.get('schema')!r}, not tatbot.camera-intrinsics/1")
    return intrinsics



def k_dist(intrinsics: dict) -> tuple[np.ndarray, np.ndarray]:
    k = np.array([[intrinsics["fx"], 0.0, intrinsics["ppx"]], [0.0, intrinsics["fy"], intrinsics["ppy"]],
                  [0.0, 0.0, 1.0]])
    return k, np.array((list(intrinsics.get("distortion_coefficients") or []) + [0.0] * 5)[:5], float)
