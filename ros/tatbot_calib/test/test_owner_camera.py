"""The wrist D405s read from visiond's socket (owner_camera): sets in visiond's
Unix wire shape (rust/visiond/src/transport.rs), a fake reader for the stream's logic and a real socket for the wire."""
from __future__ import annotations

import json
import os
import shutil
import socket
import tempfile
import threading
import time

import numpy as np
from tatbot_calib import owner_camera as oc

W, H = 8, 6
SESSION, OTHER = "d405-session", "d405-other"


def camera_frames(name: str, serial: str, number: int, end_ns: int, *, exposure_us: int = 2000, value: int = 100,
                  depth_sequence: int | None = None):
    """One D405's colour and aligned depth wire frames as visiond writes them, and their payloads."""
    stamps = {"host_unix_ns": end_ns + 3_000_000, "normalized_unix_ns": end_ns, "source_domain": "RealSenseGlobal"}
    intrinsics = {"schema": "tatbot.camera-intrinsics/1", "fx": 400.0, "fy": 401.0, "ppx": 4.0, "ppy": 3.0,
                  "width": W, "height": H, "distortion_model": "BrownConradyInverse", "distortion_coefficients": [0.1, 0, 0, 0, 0]}
    attributes = {"device_serial": serial, "frame_number": str(number), "intrinsics": json.dumps(intrinsics),
                  "actual_exposure_us": str(exposure_us), "capture_epoch": "epoch-1"}
    color = {"metadata": {"sensor_name": f"{name}_color", "sequence": number, "timestamps": stamps,
                          "attributes": attributes,
                          "profile": {"width": W, "height": H, "fps_num": 15, "fps_den": 1, "format": "Bgr8"}},
             "payload": {"Video": {"format": "Bgr8", "width": W, "height": H, "bytes": W * H * 3}}}
    depth = {"metadata": {"sensor_name": f"{name}_depth",
                          "sequence": number if depth_sequence is None else depth_sequence, "timestamps": stamps,
                          "attributes": {**attributes, "aligned_to": f"{name}_color", "depth_units_m": "0.0001"},
                          "profile": {"width": W, "height": H, "fps_num": 15, "fps_den": 1, "format": "Z16"}},
             "payload": {"Depth": {"width": W, "height": H, "bytes": W * H * 2}}}
    return [color, depth], [np.full((H, W, 3), value, np.uint8).tobytes(), np.full((H, W), 1000 + number, "<u2").tobytes()]


def frame_set(sequence: int, *cameras):
    """A set's header and payloads from camera_frames results."""
    frames = [f for headers, _ in cameras for f in headers]
    payloads = [p for _, bodies in cameras for p in bodies]
    return {"magic": "tatbot-vision-frame-set", "version": 1, "sequence": sequence,
            "timestamp_basis": "normalized_unix_ns", "timestamp_ns": time.time_ns(), "maximum_skew_ns": 0,
            "frames": frames}, payloads


def test_frames_written_on_a_real_owner_socket_reach_a_grab():
    # a short directory: pytest's tmp_path under a colcon build passes AF_UNIX's 108-byte path limit
    short = tempfile.mkdtemp(prefix="owner-", dir="/tmp")
    path = os.path.join(short, "d405.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(1)
    stop = threading.Event()

    def serve():
        conn, _ = server.accept()
        with conn:
            number = 0
            while not stop.is_set():
                number += 1
                header, payloads = frame_set(number, camera_frames("realsense2", SESSION, number, time.time_ns()))
                raw = json.dumps(header).encode()
                try:
                    conn.sendall(len(raw).to_bytes(4, "big") + raw + b"".join(payloads))
                except OSError:
                    return
                time.sleep(0.02)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    cam = oc.OwnerWristCamera(SESSION, depth=True, socket=path, wait_s=3.0)
    try:
        colors, depths = cam.grab_both(3)
        numbers = [s["color_frame_number"] for s in cam.capture_timestamps]
        assert len(colors) == len(depths) == 3 and numbers == sorted(set(numbers))
    finally:
        cam.close()
        stop.set()
        server.close()
        shutil.rmtree(short, ignore_errors=True)
