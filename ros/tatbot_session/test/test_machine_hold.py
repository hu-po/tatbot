"""Exercise the installed bench hold with a loopback MCS1 peer, no rig services."""
import contextlib
import select
import socket
import subprocess
import threading
from pathlib import Path

import pytest


def _executable():
    from ament_index_python.packages import get_package_prefix

    return Path(get_package_prefix("tatbot_session")) / "lib/tatbot_session/machine_hold"


@contextlib.contextmanager
def _hold(mode):
    seen = []
    stop = threading.Event()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
        peer.bind(("127.0.0.1", 0))
        peer.settimeout(.1)

        def emulator():
            while not stop.is_set():
                try:
                    data, address = peer.recvfrom(128)
                except TimeoutError:
                    continue
                kind, seq, on = data.decode().split()
                assert kind == "MCH1"
                seen.append(int(on))
                pressed = mode == "pressed" or mode == "stopped" and sum(seen) > 4
                if mode == "silent" and sum(seen) > 4:
                    continue
                result = f"MCS1 {seq} {on} {int(on == '1' and not pressed)} {int(not pressed)}\n"
                peer.sendto(result.encode(), address)

        worker = threading.Thread(target=emulator)
        worker.start()
        try:
            command = [str(_executable()), "--addr", "127.0.0.1", "--port", str(peer.getsockname()[1]),
                       "--confirm", "1.2", "--seconds", ".4" if mode == "limit" else "4"]
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
                try:
                    assert select.select([child.stdout], [], [], 4)[0]
                    yield child, seen
                finally:
                    child.stdin.close()
                    child.wait(6)
        finally:
            stop.set()
            worker.join()


@pytest.mark.parametrize("mode", ["eof", "limit", "signal", "pressed", "stopped", "silent"])
def test_hold_ends_with_off_on_every_exit(mode):
    with _hold(mode) as (child, seen):
        first = child.stdout.readline().strip()
        if mode == "pressed":
            assert first.startswith("refused: ")
        else:
            assert first == "powered"
        if mode == "eof":
            child.stdin.close()
        if mode == "signal":
            child.terminate()
        assert child.wait(4) == (0 if mode in {"limit", "eof"} else 3)
        rest = child.stdout.read().splitlines()
        if mode in {"stopped", "silent"}:
            assert rest[0].startswith("stopped: ")
        assert rest[-1] == "off"
    assert 1 in seen and seen[-1] == 0
