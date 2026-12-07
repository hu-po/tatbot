#!/usr/bin/env python3
"""Capture one passive JPEG snapshot from the fleet Zenoh vision bus.

Never opens USB devices or moves the arm:
- ``overhead`` queries the running overhead D555 owner (`tatbot/vision/overhead-depth/capture`).
- ``wrist_1`` / ``wrist_2`` subscribe briefly to the wrist D405 bus tap (`tatbot/vision/d405/<sensor>`).

When invoked from a node other than the `overhead-depth` owner, runs the bus capture
worker over SSH inside `~/tatbot-ros/env.sh` using role resolution from `config/nodes.json`.
"""

from __future__ import annotations

import argparse
import base64
import json
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "lib"))

from tatbot_cli import nodes  # noqa: E402
from wrist_cameras import registry as wrist_registry  # noqa: E402

WORKER_SCRIPT = r"""
import base64, json, os, sys, threading, time
from pathlib import Path
import cv2
import numpy as np

repo_hint = os.environ.get("TATBOT_REPO")
candidates = [Path(repo_hint)] if repo_hint else []
candidates.append(Path.home() / "tatbot-ros" / "repo")
for candidate in candidates:
    for sub in ("scripts/lib", "scripts/vision"):
        p = candidate / sub
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

from frame_set_wire import unpack
from tatbot_bridge.capture import COLOR, MAX_WINDOW_AGE_NS, OVERHEAD_TOPIC, _decode
from tatbot_bridge.stack import open_bus

endpoint, owner, camera, sensor_name, max_w, quality, timeout_s = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
)

def encode_bgr(bgr: np.ndarray, max_width: int, jpeg_q: int) -> tuple[bytes, int, int]:
    h, w = bgr.shape[:2]
    if max_width > 0 and w > max_width:
        nh = max(1, int(round(h * (max_width / w))))
        bgr = cv2.resize(bgr, (max_width, nh), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    if not ok:
        raise RuntimeError("cv2.imencode(.jpg) failed")
    return buf.tobytes(), w, h

def grab_overhead(bus) -> tuple[np.ndarray, int, str]:
    deadline = time.monotonic() + timeout_s
    after_ns = time.time_ns() - 500_000_000
    last = "no reply"
    while (remaining := deadline - time.monotonic()) > 0:
        now_ns = time.time_ns()
        if now_ns - after_ns >= MAX_WINDOW_AGE_NS:
            after_ns = now_ns - MAX_WINDOW_AGE_NS // 2
        window = {"after_ns": int(after_ns), "before_ns": now_ns - 30_000_000}
        if window["before_ns"] <= window["after_ns"]:
            time.sleep(0.05)
            continue
        replies = list(bus.get(OVERHEAD_TOPIC, payload=json.dumps(window), timeout=min(2.0, remaining)))
        if not replies:
            last = "no reply"
        elif replies[0].err is not None:
            last = replies[0].err.payload.to_bytes().decode(errors="replace")
        else:
            header, frames = unpack(replies[0].ok.payload.to_bytes(), max_bytes=64 * 2**20)
            producer = ((header.get("envelope") or {}).get("producer") or {}).get("node")
            if owner and producer and producer != owner:
                raise RuntimeError(f"unexpected producer {producer!r}")
            color = frames.get(COLOR)
            if color is not None:
                stamp = int(color[0]["timestamps"]["normalized_unix_ns"])
                return _decode(color), stamp, COLOR
            last = "no color frame in reply"
        time.sleep(0.1)
    raise RuntimeError(f"overhead capture timed out ({last})")

def grab_wrist(bus) -> tuple[np.ndarray, int, str]:
    topic = f"tatbot/vision/d405/{sensor_name}"
    done = threading.Event()
    result: dict = {}
    def cb(sample):
        if done.is_set() or str(sample.key_expr).endswith("/markers"):
            return
        try:
            _header, frames = unpack(sample.payload.to_bytes(), max_bytes=32 * 2**20)
            for name, frame in frames.items():
                if name.endswith("_color"):
                    result["bgr"] = _decode(frame)
                    result["stamp"] = int(frame[0]["timestamps"]["normalized_unix_ns"])
                    result["sensor"] = name
                    done.set()
                    return
        except Exception as exc:
            result["err"] = str(exc)
    sub = bus.declare_subscriber(topic, cb)
    try:
        if not done.wait(timeout_s):
            raise RuntimeError(f"no live wrist frame on {topic} within {timeout_s:g}s (idle feed or run may be inactive)")
        if "bgr" not in result:
            raise RuntimeError(result.get("err") or f"failed decoding {topic}")
        return result["bgr"], result["stamp"], result["sensor"]
    finally:
        sub.undeclare()

bus = open_bus(endpoint)
try:
    bgr, stamp_ns, actual_sensor = grab_overhead(bus) if camera == "overhead" else grab_wrist(bus)
    jpg, width, height = encode_bgr(bgr, max_w, quality)
    print(json.dumps({
        "ok": True,
        "camera": camera,
        "sensor": actual_sensor,
        "width": width,
        "height": height,
        "mime_type": "image/jpeg",
        "stamp_ns": stamp_ns,
        "bytes": len(jpg),
        "source": "zenoh_bus",
        "data_base64": base64.b64encode(jpg).decode("ascii"),
    }))
finally:
    bus.close()
"""


def _resolve_sensor_name(camera: str) -> str:
    if camera == "overhead":
        return "overhead_depth_color"
    for entry in wrist_registry(REPO):
        if entry.get("role") == camera:
            return str(entry["name"])
    raise ValueError(f"unknown wrist camera role {camera!r} in vision registry")


def _worker_argv(endpoint: str, owner: str, ns: argparse.Namespace, sensor_name: str) -> list[str]:
    return [
        endpoint,
        owner,
        ns.camera,
        sensor_name,
        str(max(160, min(1920, ns.max_width))),
        str(max(30, min(95, ns.quality))),
        str(max(0.5, min(15.0, ns.timeout))),
    ]


def _run_capture(ns: argparse.Namespace) -> dict:
    mapping = nodes.load(REPO)
    owners = nodes.nodes_with(mapping, "overhead-depth") if mapping else []
    owner = owners[0] if len(owners) == 1 else ""
    endpoint = nodes.bus_endpoint(mapping, address="lan") if mapping else "tcp/127.0.0.1:7447"
    sensor_name = _resolve_sensor_name(ns.camera)
    args = _worker_argv(endpoint, owner, ns, sensor_name)
    this = nodes.this_node(mapping) if mapping else ""
    if owner and this != owner:
        target = nodes.ssh_target(mapping, owner)
        quoted = " ".join(shlex.quote(a) for a in args)
        remote = f"source $HOME/tatbot-ros/env.sh && python3 - {quoted}"
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", target, remote]
    else:
        cmd = [sys.executable, "-", *args]
    proc = subprocess.run(cmd, input=WORKER_SCRIPT, capture_output=True, text=True, timeout=ns.timeout + 12.0, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}").splitlines()[-1]
        raise RuntimeError(detail)
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError("snapshot worker returned no JSON payload")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture one passive JPEG snapshot from the fleet vision bus.")
    parser.add_argument("--camera", choices=("overhead", "wrist_1", "wrist_2"), default="overhead")
    parser.add_argument("--max-width", type=int, default=768)
    parser.add_argument("--quality", type=int, default=80)
    parser.add_argument("--timeout", type=float, default=4.0)
    parser.add_argument("--out", help="Optional path to write the JPEG file")
    parser.add_argument("--json", action="store_true", help="Emit JSON metadata including data_base64")
    ns = parser.parse_args(argv)
    try:
        payload = _run_capture(ns)
    except Exception as exc:
        err = {"ok": False, "camera": ns.camera, "error": str(exc)}
        if ns.json:
            print(json.dumps(err))
        else:
            print(f"vision snapshot failed: {exc}", file=sys.stderr)
        return 5
    if ns.out:
        out_path = Path(ns.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(base64.b64decode(payload["data_base64"]))
    if ns.json:
        print(json.dumps(payload))
    else:
        saved = f" -> {ns.out}" if ns.out else ""
        print(f"{payload['camera']} ({payload['sensor']}): {payload['width']}x{payload['height']} JPEG, {payload['bytes']} B{saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
