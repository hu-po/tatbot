"""Whether an emergency stop is pushed in: the arm's own, the red button on its control box, and with RELAY PORT also
the palette's button.

Sent to the ros node on stdin (`python3 - ADDRESS [RELAY PORT | --reported]`), so it uses the standard library alone. The palette's
button is heard from its relay (ros/tatbot_estop_relay), as the driver hears it. The arm's controller reports
the stop as an error while the button is in and goes on reporting it once it is out, until something clears it.
Clearing it tells the two apart: with the button in it is back in the next reports. A clear moves nothing (the motors
stay off and the brakes on), and is the first thing the driver's own wake does. It is sent only while no driver
holds the arm.
"""

import fcntl
import json
import os
import socket
import sys
import time

STOPS = (1, 2)   # the controller's error codes for the control box's button and for its emergency stop input
REPORT_PORT, COMMAND_PORT = 30001, 502
DRIVER_LOCK = "/tmp/tatbot-arm-driver.lock"   # tatbot_hardware runtime.hpp DriverLock
CLEAR_ERROR = 16
WATCH_S = 1.5   # some seven reports after the clear


def _exactly(sock, count):
    data = b""
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            raise EOFError("the controller closed the connection")
        data += chunk
    return data


def _error_code(reports):
    """The next report's error code; its layout is tatbot_hardware xarm_report.cpp's."""
    size = int.from_bytes(_exactly(reports, 4), "big")
    if not 132 <= size <= 4096:
        raise ValueError(f"a report of {size} bytes")
    return _exactly(reports, size - 4)[89 - 4]


def _clear(address):
    """The controller's clear-error command, in its private Modbus TCP framing."""
    with socket.create_connection((address, COMMAND_PORT), timeout=2.0) as sock:
        sock.sendall(b"\x00\x01\x00\x02\x00\x01" + bytes([CLEAR_ERROR]))
        header = _exactly(sock, 6)
        _exactly(sock, int.from_bytes(header[4:6], "big"))


def check(address, lock=DRIVER_LOCK):
    """"clear": no stop reported. "pressed": it came back after a clear. "released": it was left over, and is
    cleared now. "driven": reported, and a running driver holds the arm, so nothing was sent."""
    with socket.create_connection((address, REPORT_PORT), timeout=2.0) as reports:
        if _error_code(reports) not in STOPS:
            return "clear"
        with open(os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "r+") as held:
            try:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return "driven"
            _clear(address)
            code, end = 0, time.monotonic() + WATCH_S
            while time.monotonic() < end:
                code = _error_code(reports)
            return "pressed" if code in STOPS else "released"


def reported(address):
    """Whether the controller reports a stop, pushed in or left over: a running driver's error told apart from any other,
    sending nothing."""
    with socket.create_connection((address, REPORT_PORT), timeout=2.0) as reports:
        return _error_code(reports) in STOPS


def button(relay, port, wait_s=0.5):
    """The palette's button: "pressed" or "released" once three frames in a row agree, as the driver counts them (its
    relay sends 100 a second), "silent" when they never do. "driven": a running driver holds the port and reads it."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.bind(("", port))
        except OSError:
            return "driven"
        states, end = [], time.monotonic() + wait_s
        while (left := end - time.monotonic()) > 0:
            sock.settimeout(left)
            try:
                frame, (sender, _) = sock.recvfrom(64)
            except TimeoutError:
                break
            fields = frame.split()
            if sender != relay or len(fields) != 3 or fields[0] != b"EST1":
                continue
            states = [*states, fields[2]][-3:]
            if states in ([b"0"] * 3, [b"1"] * 3):
                return "released" if states[0] == b"1" else "pressed"
    return "silent"


if __name__ == "__main__":
    said = {}
    only_reported = sys.argv[2:] == ["--reported"]
    try:
        said["stop"] = reported(sys.argv[1]) if only_reported else check(sys.argv[1])
    except (OSError, EOFError, ValueError) as error:
        said.update(stop="unknown", why=str(error))
    if len(sys.argv) > 2 and not only_reported:
        said["button"] = button(sys.argv[2], int(sys.argv[3]))
    print(json.dumps(said))
