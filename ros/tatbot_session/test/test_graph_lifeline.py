"""A session graph ends with the test process that owns it, also when that process is killed: a check that was
cancelled left its graph running, and the graph's session went on recording."""
from __future__ import annotations

import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import session_graph as sg

pytestmark = pytest.mark.skipif(not sg.ZENOHD.exists(), reason="needs ROS 2 Jazzy with rmw_zenoh_cpp")

# tatbot_session with a run open: its recorder is a child in a session of its own (node.Bag).
SESSION = "import subprocess, time; subprocess.Popen(['sleep', '600'], start_new_session=True); time.sleep(600)"
# A test process with a graph up: the router, and the stand-in session through Graph.start.
OWNER = """
import sys, time
from pathlib import Path
sys.path.insert(0, {test!r})
import session_graph as sg
graph = sg.Graph(Path({tmp!r}))
graph.start([sys.executable, "-c", {session!r}], "session")
print(graph.lifeline.token, flush=True)
time.sleep(600)
"""


def _until(done, timeout_s: float = 20.0):
    deadline = time.monotonic() + timeout_s
    while not (value := done()) and time.monotonic() < deadline:
        time.sleep(0.05)
    return value


@pytest.mark.parametrize("ending", [signal.SIGKILL, signal.SIGTERM])   # SIGTERM: what the check sends its tests
def test_a_killed_test_process_leaves_no_graph(tmp_path, ending):
    import tatbot_description  # noqa: F401 - it puts scripts/lib, lifeline's home, on the path
    from lifeline import carriers

    script = OWNER.format(test=str(Path(__file__).parent), tmp=str(tmp_path), session=SESSION)
    owner = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    try:
        token = owner.stdout.readline().strip()
        assert token, "the graph did not come up"
        assert _until(lambda: len(carriers(token)) == 3), "expected the router, the session and its recorder"
        owner.send_signal(ending)
        owner.wait(timeout=10)
        assert _until(lambda: not carriers(token)), carriers(token)
    finally:
        owner.kill()


def test_stopping_a_graph_ends_the_recorder_its_session_left(tmp_path):
    graph = sg.Graph(tmp_path)
    graph.start([sys.executable, "-c", SESSION], "session")
    assert _until(lambda: len(graph.lifeline.carriers()) == 3), "expected the router, the session and its recorder"
    graph.stop()
    assert graph.lifeline.carriers() == []
