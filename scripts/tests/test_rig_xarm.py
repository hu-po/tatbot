"""Exercise the script shipped over ssh, with a local stand-in for the ros node."""

import glob
import io
import os
import shlex
import socket
import subprocess
import sys
import time
from contextlib import redirect_stdout
from unittest.mock import Mock

import pytest
import rig_check as driver
from tatbot_cli import rig_check

ADDRESS = "192.0.2.27"
NODES = {"arm-host": {"roles": ["ros"], "off": True}, "display": {"roles": ["station"], "off": True}}


class ReportSocket(io.BytesIO):
    """TCP may split the length header as well as the payload. No send method."""

    def settimeout(self, timeout):
        assert 0 < timeout <= 1

    def recv(self, count):
        return self.read(min(count, 3))


def frame(size, fields):
    data = bytearray(size)
    data[:4] = size.to_bytes(4, "big")
    for offset, value in fields.items():
        data[offset] = value
    return bytes(data)


@pytest.fixture
def probe(tmp_path, monkeypatch):
    monkeypatch.setattr(rig_check, "_drawing_arm", lambda repo: {"id": "xarm", "address": ADDRESS})
    monkeypatch.setattr(rig_check.stack, "stack_defaults", lambda repo: {})
    expectations = rig_check.expectations(tmp_path, NODES)
    monkeypatch.setattr(glob, "glob", lambda pattern: [])
    monkeypatch.setattr(os, "listdir", lambda path: [])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 0, ""))
    remote = Mock()
    remote.reachable.return_value = True

    def run(command, *, timeout, stdin):
        monkeypatch.setattr(sys, "argv", shlex.split(command)[1:])
        output = io.StringIO()
        with redirect_stdout(output):
            exec(stdin, {})
        return subprocess.CompletedProcess(command, 0, output.getvalue())

    remote.run.side_effect = run

    def sample(streams, host="arm-host"):
        def connect(endpoint, timeout):
            ip, port = endpoint
            assert ip == ADDRESS and 0 < timeout <= 1
            stream = streams.pop(port)
            if isinstance(stream, Exception):
                raise stream
            return stream

        monkeypatch.setattr(socket, "create_connection", connect)
        exp = expectations[host]
        facts, error, at = driver.probe(remote, exp)
        assert error is None and not streams
        rows = rig_check.judge(host, exp, facts, local_unix=at)
        return [row for row in rows if "report on TCP" in row["what"]]

    return sample


@pytest.mark.parametrize("length", [pytest.param(784, id="fw-2.7.0"), pytest.param(804, id="fw-2.8.2")])
@pytest.mark.parametrize(("error", "warning", "status"), [(0, 0, "ok"), (0, 9, "warn"), (31, 0, "fail"), (31, 9, "fail")])
def test_controller_reports(probe, length, error, warning, status):
    realtime = ReportSocket(frame(length, {12: 0x14, 89: 8, 90: 7}))
    normal = ReportSocket(frame(145, {4: 0x02, 87: 255, 88: 255, 89: error, 90: warning}))
    rows = probe({30000: realtime, 30001: normal})
    assert [(row["status"], row["what"]) for row in rows] == [
        ("ok", f"xArm real-time report on TCP 30000: {length} bytes, mode 1, state 4"),
        (status, f"xArm normal report on TCP 30001: 145 bytes, error {error}, warning {warning}"),
    ]
    assert rig_check.verdicts(rows)["pink drawing"]["ready"] == (error == 0)
    assert realtime.closed and normal.closed


def test_recorded_backend_frames(probe):
    fixtures = driver.REPO / "ros/tatbot_hardware/test"
    streams = {port: ReportSocket((fixtures / f"xarm_report_{port}.bin").read_bytes()) for port in (30000, 30001)}
    rt, normal = probe(streams)
    assert rt["status"] == "ok" and "784 bytes, mode 0, state 4" in rt["what"]
    assert normal["status"] == "ok" and "145 bytes, error 0, warning 0" in normal["what"]


@pytest.mark.parametrize(("reply", "message"), [
    (ConnectionRefusedError("refused"), "connect failed: refused"),
    (TimeoutError("timed out"), "connect failed: timed out"),
    (b"\x00\x00", "stream closed"),
    ((804).to_bytes(4, "big") + bytes(780), "stream closed"),
    ((255).to_bytes(4, "big"), "frame length 255"),
    (b"\xff\xff\xff\xff", "frame length 4294967295"),
])
def test_failed_realtime_sample_still_reports_controller_error(probe, reply, message):
    stream = ReportSocket(reply) if isinstance(reply, bytes) else reply
    rt, normal = probe({30000: stream, 30001: ReportSocket(frame(145, {89: 31}))})
    assert rt["status"] == "fail" and message in rt["what"]
    assert normal["status"] == "fail" and "error 31" in normal["what"]


def test_slow_partial_frame_expires_and_other_port_is_sampled(probe, monkeypatch):
    # The read deadline runs from connect and does not restart after each fragment.
    ticks = iter([10, 10.1, 10.7, 11.01])
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks, 12))
    rt, normal = probe({30000: ReportSocket(frame(804, {})), 30001: ReportSocket(frame(145, {}))})
    assert rt["status"] == "fail" and "read failed: report deadline expired" in rt["what"]
    assert normal["status"] == "ok"


def test_missing_normal_report_fails_even_when_realtime_and_ping_work(probe):
    rt, normal = probe({30000: ReportSocket(frame(784, {})), 30001: ConnectionRefusedError("refused")})
    assert rt["status"] == "ok"
    assert normal["status"] == "fail" and "TCP 30001: connect failed: refused" in normal["what"]


def test_only_ros_opens_controller_sockets(probe):
    assert probe({}, host="display") == []
