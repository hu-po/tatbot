"""Tests for Python Rerun producer provenance."""

from __future__ import annotations

import hashlib
import json
import sys

from tatbot_rerun import log_producer_metadata  # noqa: E402


class FakeRerun:
    class TextLog:
        def __init__(self, text):
            self.text = text

    def __init__(self):
        self.logged = []

    def log(self, entity, value, *, static=False):
        self.logged.append((entity, value.text, static))


def test_metadata_records_calibration_urdf_and_source_identity(tmp_path, monkeypatch):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"bundle_id": "bundle-123"}))
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("<robot/>")
    monkeypatch.setenv("TATBOT_SOURCE_COMMIT", "abc123")
    rerun = FakeRerun()

    metadata = log_producer_metadata(
        rerun, "live surface", "recording-1", calibration, urdf
    )

    assert metadata["source_commit"] == "abc123"
    assert metadata["calibration_id"] == "bundle-123"
    assert metadata["urdf_sha256"] == hashlib.sha256(b"<robot/>").hexdigest()
    assert rerun.logged[0][0] == "session/producers/live_surface"
    assert rerun.logged[0][2] is True


def test_watch_sink_exits_once_the_sink_is_gone_and_waits_through_a_timeout(monkeypatch):
    """Rerun 0.36 never redials: a flush naming a disconnected sink exits the producer for its supervisor; a timed-out
    flush (a hub still starting) does not."""
    import threading

    import tatbot_rerun

    errors = iter([RuntimeError("Flush timed out - not all log messages were sent"),
                   RuntimeError("gRPC connection gracefully disconnected, uri: rerun+http://hub:9876/proxy")])

    class Recording:
        def flush(self, *, timeout_sec):
            raise next(errors)

    exited, said = threading.Event(), []
    monkeypatch.setattr(tatbot_rerun.os, "_exit", lambda code: (said.append(code), exited.set()))
    tatbot_rerun.watch_sink(said.append, exit_code=1, period_s=0.01, recording=Recording())
    assert exited.wait(5.0) and said[-1] == 1 and "disconnected" in said[0]


class _Flushed:
    def __init__(self, error=None):
        self.error = error

    def flush(self, *, timeout_sec):
        if self.error:
            raise self.error


def test_hub_statics_are_sent_once_per_hub_instance_content_and_day(tmp_path, monkeypatch):
    """The hub keeps every copy of a static message: 123 bridge starts put 515 MB of one robot's meshes in its 512 MB
    buffer, and a window that joined got seconds of camera history. A producer sends its meshes again only to another
    hub, on other content, or once a day."""
    import tatbot_rerun

    hub = ["boot:10:100"]
    monkeypatch.setattr(tatbot_rerun, "hub_instance", lambda connect: hub[0])
    statics = tatbot_rerun.HubStatics(tmp_path / "statics.json", "rerun+http://127.0.0.1:9876/proxy")
    assert not statics.holds("robot", "a")
    statics.note("robot", "a", _Flushed())
    statics.note("palette", "p", _Flushed())
    assert statics.holds("robot", "a") and statics.holds("palette", "p")
    assert not statics.holds("robot", "b")                              # another robot
    statics.note("robot", "b", _Flushed())
    assert statics.holds("robot", "b") and not statics.holds("robot", "a")   # the hub's newest static is b's
    hub[0] = "boot:11:200"                                              # the hub restarted empty
    assert not statics.holds("robot", "b") and not statics.holds("palette", "p")
    statics.note("robot", "b", _Flushed())
    assert set(json.loads((tmp_path / "statics.json").read_text())) == {"robot"}   # the old hub's rows go
    old = tatbot_rerun.HubStatics(statics.path, statics.connect, max_age_s=0.0)
    assert not old.holds("robot", "b")                                  # the hub may have dropped it since


def test_hub_statics_send_again_when_unsure(tmp_path, monkeypatch):
    import tatbot_rerun

    monkeypatch.setattr(tatbot_rerun, "hub_instance", lambda connect: None)   # a hub on another host, or a file sink
    elsewhere = tatbot_rerun.HubStatics(tmp_path / "statics.json", None)
    elsewhere.note("robot", "a", _Flushed())
    assert not elsewhere.holds("robot", "a") and not elsewhere.path.exists()

    monkeypatch.setattr(tatbot_rerun, "hub_instance", lambda connect: "boot:10:100")
    statics = tatbot_rerun.HubStatics(tmp_path / "statics.json", "rerun+http://127.0.0.1:9876/proxy")
    statics.note("robot", "a", _Flushed(RuntimeError("Flush timed out")))   # it may not have reached the hub
    assert not statics.holds("robot", "a")
    statics.path.write_text("not json")
    assert not statics.holds("robot", "a")


def test_a_hub_instance_is_the_listening_process_and_none_off_this_host(tmp_path, monkeypatch):
    import shutil
    import socket

    import tatbot_rerun

    if not shutil.which("ss"):   # a container without iproute2: ss's line for this process, while the port is taken
        (tmp_path / "ss").write_text(f"""#!{sys.executable}
import socket, sys
with socket.socket() as probe:
    if probe.connect_ex(("127.0.0.1", int(sys.argv[-1].rpartition(":")[2]))) == 0:
        print('LISTEN 0 128 127.0.0.1:9 0.0.0.0:* users:(("python",pid={tatbot_rerun.os.getpid()},fd=3))')
""")
        (tmp_path / "ss").chmod(0o755)
        monkeypatch.setenv("PATH", f"{tmp_path}:{tatbot_rerun.os.environ['PATH']}")
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        instance = tatbot_rerun.hub_instance(f"rerun+http://127.0.0.1:{port}/proxy")
        assert instance and instance.split(":")[-2] == str(tatbot_rerun.os.getpid())
        assert instance == tatbot_rerun.hub_instance(f"rerun+http://127.0.0.1:{port}/proxy")
    assert tatbot_rerun.hub_instance(f"rerun+http://127.0.0.1:{port}/proxy") is None   # nobody listens
    assert tatbot_rerun.hub_instance("rerun+http://192.0.2.1:9876/proxy") is None      # another host
    assert tatbot_rerun.hub_instance(None) is None
