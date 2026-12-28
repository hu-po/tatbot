"""The wrist D405s read from their owner's stream (owner_camera, stack.yaml wrist_source.mode owner): sets in visiond's
Unix wire shape (rust/visiond/src/transport.rs), a fake reader for the stream's logic and a real socket for the wire."""
from __future__ import annotations

import json
import os
import queue
import shutil
import socket
import tempfile
import threading
import time

import numpy as np
import pytest
from tatbot_session import inspect as ins
from tatbot_session import owner_camera as oc

W, H = 8, 6
SESSION, OTHER = "d405-session", "d405-other"


def camera_frames(name: str, serial: str, number: int, end_ns: int, *, exposure_us: int = 2000, value: int = 100,
                  depth_sequence: int | None = None):
    """One D405's colour and aligned depth wire frames as visiond writes them, and their payloads."""
    stamps = {"host_unix_ns": end_ns + 3_000_000, "normalized_unix_ns": end_ns, "source_domain": "RealSenseGlobal"}
    intrinsics = {"schema": "tatbot.camera-intrinsics/1", "fx": 400.0, "fy": 401.0, "ppx": 4.0, "ppy": 3.0,
                  "width": W, "height": H, "model": "brown_conrady", "distortion_coefficients": [0.1, 0, 0, 0, 0]}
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


class FakeReader:
    """A reader whose sets a test puts in, and which an EOFError put in ends."""

    def __init__(self):
        self.sets, self.closed = queue.Queue(), False

    def receive_raw(self):
        item = self.sets.get(timeout=5)
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self.closed = True


def stream_of(*readers):
    readers = list(readers)
    return oc.OwnerStream("/nowhere.sock", keep=8, connect=lambda: readers.pop(0) if readers else FakeReader())


def test_a_set_keeps_each_camera_s_aligned_pair_and_leaves_out_a_straddled_one():
    now = time.time_ns()
    header, payloads = frame_set(1, camera_frames("realsense2", SESSION, 7, now),
                                 camera_frames("realsense1", OTHER, 9, now, depth_sequence=8))
    frames = oc.frames_of(header, payloads, 1.0)
    assert list(frames) == [SESSION]
    assert frames[SESSION].number == 7
    assert frames[SESSION].exposed_ns == (now - 2_000_000, now)


def test_the_camera_reads_its_optics_and_units_from_the_owner_and_its_depth_in_metres():
    reader, now = FakeReader(), time.time_ns()
    stream = stream_of(reader)
    reader.sets.put(frame_set(1, camera_frames("realsense2", SESSION, 1, now)))
    cam = oc.OwnerWristCamera(SESSION, depth=True, stream=stream, wait_s=2.0)
    try:
        assert cam.k[0, 0] == 400.0 and cam.k[1, 2] == 3.0 and cam.dist[0] == 0.1
        assert cam.depth_metadata["aligned_to_color"] and cam.depth_scale == pytest.approx(1e-4)
        assert cam.aligned and cam.fps == 15
        colors, depths = cam.grab_both(1)
        assert colors[0].shape == (H, W, 3) and colors[0][0, 0, 0] == 100
        assert depths[0][0, 0] == pytest.approx((1000 + 1) * 1e-4)
        assert cam.raw_depth[0].dtype == np.uint16
        stamp = cam.capture_timestamps[0]
        assert (stamp["exposure_start_ns"], stamp["exposure_end_ns"]) == (now - 2_000_000, now)
        assert stamp["source"] == "owner" and stamp["color_frame_number"] == 1
    finally:
        cam.close()
        stream.close()


def test_a_fresh_grab_takes_only_frames_exposed_after_it():
    reader = FakeReader()
    stream = stream_of(reader)
    reader.sets.put(frame_set(1, camera_frames("realsense2", SESSION, 1, time.time_ns())))
    cam = oc.OwnerWristCamera(SESSION, depth=True, stream=stream, wait_s=2.0)
    try:
        result = {}
        grab = threading.Thread(target=lambda: result.update(zip(("colors", "depths"), cam.grab_both(2, fresh=True), strict=True)))
        before = time.time_ns()
        grab.start()
        time.sleep(0.05)
        # exposed before the call, though it arrives after it: not taken
        reader.sets.put(frame_set(2, camera_frames("realsense2", SESSION, 2, before + 1_000_000, exposure_us=5000)))
        time.sleep(0.05)
        later = time.time_ns()
        reader.sets.put(frame_set(3, camera_frames("realsense2", SESSION, 3, later + 3_000_000, value=30)))
        reader.sets.put(frame_set(4, camera_frames("realsense2", SESSION, 4, later + 70_000_000, value=40)))
        grab.join(5)
        assert [c[0, 0, 0] for c in result["colors"]] == [30, 40]
        assert [s["color_frame_number"] for s in cam.capture_timestamps] == [3, 4]
        assert cam.stamp_ns == later + 70_000_000
    finally:
        cam.close()
        stream.close()


def test_a_reading_with_no_frame_fails_and_says_the_owner_s_error():
    stream = oc.OwnerStream("/nowhere.sock", connect=lambda: (_ for _ in ()).throw(TimeoutError("no socket")))
    try:
        with pytest.raises(RuntimeError, match="no frame from its owner.*no socket"):
            stream.next_frame(SESSION, -1, timeout_s=0.7)
    finally:
        stream.close()


def test_the_stream_connects_again_after_the_owner_drops_it():
    first, second = FakeReader(), FakeReader()
    stream = stream_of(first, second)
    first.sets.put(frame_set(1, camera_frames("realsense2", SESSION, 1, time.time_ns())))
    first.sets.put(EOFError("visiond socket closed"))
    second.sets.put(frame_set(2, camera_frames("realsense2", SESSION, 2, time.time_ns())))
    try:
        assert stream.next_frame(SESSION, 1, timeout_s=3.0).number == 2
        assert first.closed
    finally:
        stream.close()


def test_the_tap_s_poll_reads_the_owner_s_newest_frame():
    reader = FakeReader()
    stream = stream_of(reader)
    reader.sets.put(frame_set(1, camera_frames("realsense2", SESSION, 1, time.time_ns(), value=55)))
    cam = oc.OwnerWristCamera(SESSION, depth=True, stream=stream, wait_s=2.0)
    try:
        color, depth, stamp = cam.newest()
        assert color[0, 0, 0] == 55 and depth.dtype == np.uint16 and stamp > 0
    finally:
        cam.close()
        stream.close()


def test_open_wrist_camera_follows_wrist_source(monkeypatch):
    opened = []
    monkeypatch.setattr(ins, "WristCamera", lambda serial, **kw: opened.append(("device", serial, kw)) or "device")
    monkeypatch.setattr(oc, "OwnerWristCamera", lambda serial, **kw: opened.append(("owner", serial, kw)) or "owner")
    assert ins.open_wrist_camera("s1", stack={}, depth=True) == "device"
    assert ins.open_wrist_camera("s2", stack={"wrist_source": {"mode": "owner", "socket": "/x.sock"}}) == "owner"
    assert opened[0] == ("device", "s1", {"depth": True, "width": 1280, "height": 720, "fps": 5,
                                           "strict_rate": True})
    assert opened[1][:2] == ("owner", "s2") and opened[1][2]["socket"] == "/x.sock"
    with pytest.raises(ValueError, match="device or owner"):
        ins.open_wrist_camera(stack={"wrist_source": {"mode": "both"}})


def test_the_stack_opens_the_wrist_cameras_itself_until_the_owner_is_chosen():
    from tatbot_description import load_stack

    assert ins.wrist_source(load_stack())["mode"] == "device"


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
        colors, depths = cam.grab_both(3, fresh=True)
        numbers = [s["color_frame_number"] for s in cam.capture_timestamps]
        assert len(colors) == len(depths) == 3 and numbers == sorted(set(numbers))
    finally:
        cam.close()
        stop.set()
        server.close()
        shutil.rmtree(short, ignore_errors=True)


def test_owner_restart_resetting_frame_numbers_does_not_stall_the_camera():
    """After visiond restarts and resets device frame_number to 1, OwnerWristCamera keeps delivering frames."""
    first, second = FakeReader(), FakeReader()
    stream = stream_of(first, second)
    first.sets.put(frame_set(500, camera_frames("realsense2", SESSION, 500, time.time_ns(), value=50)))
    cam = oc.OwnerWristCamera(SESSION, depth=True, stream=stream, wait_s=1.0)
    try:
        colors, _ = cam.grab_both(1)
        assert colors[0][0, 0, 0] == 50
        first.sets.put(EOFError("visiond restarted"))
        second.sets.put(frame_set(1, camera_frames("realsense2", SESSION, 1, time.time_ns(), value=11)))
        colors, _ = cam.grab_both(1, fresh=False)
        assert colors[0][0, 0, 0] == 11
        assert cam.capture_timestamps[0]["color_frame_number"] == 1
        second.sets.put(frame_set(2, camera_frames("realsense2", SESSION, 2, time.time_ns() + 50_000_000, value=22)))
        colors, _ = cam.grab_both(1, fresh=True)
        assert colors[0][0, 0, 0] == 22
        assert cam.capture_timestamps[0]["color_frame_number"] == 2
    finally:
        cam.close()
        stream.close()


def test_retry_after_interrupted_batch_keeps_restarted_owner_settings():
    from test_session_inspect import _wire_exposure_packet

    first, restarted = FakeReader(), FakeReader()
    stream = stream_of(first, restarted)
    first.sets.put(_wire_exposure_packet(SESSION, 500, 31, 48, [1, 1, 4, 4], "epoch-1"))
    cam = oc.OwnerWristCamera(SESSION, depth=True, stream=stream, wait_s=2)
    try:
        old = cam.grab_frames(1)
        first.sets.put(EOFError("owner restarted"))
        restarted.sets.put(_wire_exposure_packet(SESSION, 1, 20, 32, [2, 2, 5, 5], "epoch-2"))
        stream.next_frame(SESSION, cam.last, timeout_s=2)
        cam.wait_s = 0  # the first frame is buffered, the second wait times out immediately
        with pytest.raises(RuntimeError, match="no frame from its owner"):
            cam.grab_frames(2)

        restarted.sets.put(_wire_exposure_packet(SESSION, 2, 21, 32, [2, 2, 5, 5], "epoch-2"))
        cam.wait_s = 2
        retry = cam.grab_frames(1)
        assert old.meta is not retry.meta
        for frames, epoch, roi, cap in ((old, "epoch-1", [1, 1, 4, 4], 48), (retry, "epoch-2", [2, 2, 5, 5], 32)):
            assert frames.meta["capture_epoch"] == epoch
            assert frames.meta["exposure"]["roi_readback_px"] == roi
            assert frames.meta["exposure"]["auto_gain_limit"] == cap
        sample = ins.exposure_sample(retry.meta, retry.timestamps)
        assert "roi=[2,2,5,5] gain_limit=32 gain=21" in ins.exposure_summary([sample])
    finally:
        cam.close()
        stream.close()
        restarted.sets.put(EOFError("done"))


def _run_grab(cam, errors, observe=None):
    try:
        cam.grab_both(1, observe=observe)
    except BaseException as exc:
        errors.append(exc)


def test_concurrent_grab_both_keeps_depth_for_tap_under_lock():
    """A concurrent grab_both must not clear raw_depth before acquiring lock and break the holder's tap publish."""
    from types import SimpleNamespace

    reader = FakeReader()
    stream = stream_of(reader)
    reader.sets.put(frame_set(1, camera_frames("realsense2", SESSION, 1, time.time_ns(), value=10)))
    published, errors = [], []
    tap = SimpleNamespace(put=lambda c, d, s: published.append((int(c[0, 0, 0]), int(d[0, 0]), s)), close=lambda: None)
    cam = oc.OwnerWristCamera(SESSION, depth=True, tap=lambda _: tap, stream=stream, wait_s=2.0)
    in_lock, release_lock = threading.Event(), threading.Event()

    def observe():
        in_lock.set()
        release_lock.wait(2.0)
        return [0.0]

    try:
        t1 = threading.Thread(target=_run_grab, args=(cam, errors, observe))
        t1.start()
        assert in_lock.wait(2.0)
        reader.sets.put(frame_set(2, camera_frames("realsense2", SESSION, 2, time.time_ns(), value=20)))
        t2 = threading.Thread(target=_run_grab, args=(cam, errors))
        t2.start()
        time.sleep(0.05)
        release_lock.set()
        t1.join(3.0)
        t2.join(3.0)
        assert errors == []
        assert len(published) == 2
        assert {depth for _, depth, _ in published} == {1001, 1002}
    finally:
        cam.close()
        stream.close()


def test_acquire_normalizes_socket_path_so_release_closes_and_removes_stream(monkeypatch):
    """acquire with a Path or unnormalized string must share the same _STREAMS key that release looks up."""
    from pathlib import Path

    monkeypatch.setattr(oc, "_STREAMS", {})
    created = []

    class StubStream:
        def __init__(self, path, keep):
            self.path, self.keep, self.users, self.closed = Path(path), keep, 0, False

        def close(self):
            self.closed = True

    monkeypatch.setattr(oc, "OwnerStream", lambda path, keep: created.append(StubStream(path, keep)) or created[-1])
    s1 = oc.acquire("/tmp//owner-norm.sock")
    s2 = oc.acquire(Path("/tmp/owner-norm.sock"))
    assert s1 is s2 and len(created) == 1 and s1.users == 2
    oc.release(s1)
    assert not s1.closed and str(s1.path) in oc._STREAMS
    oc.release(s2)
    assert s1.closed and oc._STREAMS == {}


def test_owner_wrist_camera_init_releases_stream_and_tap_if_setup_fails(monkeypatch):
    """If tap or preview setup fails after first frame arrives, OwnerWristCamera.__init__ must clean up via close()."""
    from types import SimpleNamespace

    reader = FakeReader()
    stream = stream_of(reader)
    reader.sets.put(frame_set(1, camera_frames("realsense2", SESSION, 1, time.time_ns())))
    released, tap_closed = [], []
    monkeypatch.setattr(oc, "acquire", lambda path, keep: stream)
    monkeypatch.setattr(oc, "release", lambda s: released.append(s))
    tap = SimpleNamespace(close=lambda: tap_closed.append(True))
    try:
        with pytest.raises(RuntimeError, match="preview boom"):
            oc.OwnerWristCamera(
                SESSION, depth=True, socket="/fake.sock", wait_s=2.0,
                tap=lambda _: tap,
                preview=lambda: (_ for _ in ()).throw(RuntimeError("preview boom")),
            )
        assert released == [stream]
        assert tap_closed == [True]
    finally:
        stream.close()
