"""A node's end: its cleanup runs whole however many stop signals arrive, and a hung one can still be ended."""
import signal
import subprocess
import sys
import threading

import pytest

pytest.importorskip("rclpy")

NODE = """
import sys, time
import rclpy
from tatbot_description.lifecycle import run_until_stopped
rclpy.init()
node = rclpy.create_node("ends")
def slow():
    print("closing", flush=True)
    time.sleep(float(sys.argv[1]))
    print("closed", flush=True)
def spin():
    print("up", flush=True)
    rclpy.spin(node)
run_until_stopped(spin, lambda: 1 / 0, slow, node.destroy_node)
print("done", flush=True)
"""


def _start(seconds: float) -> subprocess.Popen:
    """A node stopped into its cleanup, by a signal repeated until it is there, as the unit and the launch repeat it."""
    proc = subprocess.Popen([sys.executable, "-c", NODE, str(seconds)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    _read_to(proc, "up\n")
    closing = threading.Event()

    def stop():
        while not closing.wait(0.2):
            proc.send_signal(signal.SIGINT)

    stopping = threading.Thread(target=stop)
    stopping.start()
    try:
        _read_to(proc, "closing\n")
    finally:
        closing.set()
        stopping.join()
    return proc


def _read_to(proc: subprocess.Popen, wanted: str) -> None:
    for line in proc.stdout:              # the middleware may print its own lines first
        if line == wanted:
            return
    raise AssertionError(f"the node ended before {wanted!r}: {proc.stderr.read()[-800:]}")


def test_a_second_stop_signal_does_not_cut_the_cleanup_short():
    proc = _start(0.5)
    proc.send_signal(signal.SIGINT)
    out, err = proc.communicate(timeout=20)
    assert proc.returncode == 0 and out == "closed\ndone\n"
    assert "ZeroDivisionError" in err and "KeyboardInterrupt" not in err and "RCLError" not in err


def test_a_cleanup_that_hangs_ends_on_sigterm():
    proc = _start(60)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=5) == -signal.SIGTERM
