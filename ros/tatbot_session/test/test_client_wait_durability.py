"""The installed client against a mock draw server whose acceptance reply is lost, over an isolated rmw_zenohd: it says
the acceptance is unknown and never sends the draw again."""
from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import session_graph as sg


def _run_mock_draw_server(mode: str, ready_file: Path, log_file: Path) -> None:
    import rclpy
    from action_msgs.msg import GoalStatus, GoalStatusArray
    from action_msgs.srv import CancelGoal
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from tatbot_interfaces.action import Draw
    from tatbot_interfaces.msg import Event

    rclpy.init()
    node = Node("mock_draw_wait_server")
    events_pub = node.create_publisher(Event, "/tatbot/events", 10)
    status_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                            durability=DurabilityPolicy.TRANSIENT_LOCAL)
    _status_pub = node.create_publisher(GoalStatusArray, "/tatbot/draw/_action/status", status_qos)
    _fb_pub = node.create_publisher(Draw.Impl.FeedbackMessage, "/tatbot/draw/_action/feedback", 10)
    hold = threading.Event()
    state = {"send_goal": 0, "get_result": 0, "cancel_goal": 0, "events": []}
    lock = threading.Lock()

    def record(name: str, **extra) -> None:
        with lock:
            state[name] += 1
            state["events"].append({"event": name, **extra})
            log_file.write_text(json.dumps(state))

    def emit_run_start(run_id: str, text: str) -> None:
        ev = Event()
        ev.kind = Event.KIND_RUN_START
        ev.run_id = run_id
        ev.text = text
        events_pub.publish(ev)

    def on_send_goal(req, resp):
        record("send_goal", run_id=req.goal.run_id)
        if mode == "drop_accept_matching_run_start":
            emit_run_start(req.goal.run_id, f"{req.goal.run_id} 2 ops")
        elif mode == "drop_accept_unrelated_run_start":
            emit_run_start("unrelated-other-run", "unrelated-other-run 2 ops")
        hold.wait(timeout=30.0)
        resp.accepted = False
        return resp

    def on_get_result(req, resp):
        record("get_result")
        hold.wait(timeout=30.0)
        resp.status = GoalStatus.STATUS_ABORTED
        return resp

    def on_cancel_goal(req, resp):
        record("cancel_goal")
        resp.return_code = CancelGoal.Response.ERROR_NONE
        resp.goals_canceling = []
        return resp

    group = ReentrantCallbackGroup()
    node.create_service(Draw.Impl.SendGoalService, "/tatbot/draw/_action/send_goal", on_send_goal, callback_group=group)
    node.create_service(Draw.Impl.GetResultService, "/tatbot/draw/_action/get_result", on_get_result, callback_group=group)
    node.create_service(CancelGoal, "/tatbot/draw/_action/cancel_goal", on_cancel_goal, callback_group=group)
    node.create_service(CancelGoal, "/tatbot/touch/_action/cancel_goal", on_cancel_goal, callback_group=group)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    ready_file.write_text("ready\n")
    try:
        executor.spin()
    finally:
        hold.set()
        node.destroy_node()
        rclpy.shutdown()


def _run_client_case(tmp_path: Path, mode: str, *, run_id: str = "") -> tuple[subprocess.CompletedProcess, dict]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    graph = sg.Graph(tmp_path)
    ready = tmp_path / "server.ready"
    slog = tmp_path / "server.json"
    prog = tmp_path / "program.json"
    prog.write_text(json.dumps({"arm": "xarm", "ops": []}))
    try:
        srv = graph.start([sys.executable, str(Path(__file__).resolve()), "--server", mode, str(ready), str(slog)],
                          "mock_server")
        deadline = time.monotonic() + 15.0
        while not ready.exists() and srv.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.exists(), (tmp_path / "mock_server.log").read_text()

        argv = [sg.executable("tatbot_session", "client"), "draw", str(prog)]
        if run_id:
            argv.extend(["--run-id", run_id])
        proc = subprocess.Popen(argv, env=graph.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = proc.communicate(timeout=25.0)
        stats = json.loads(slog.read_text()) if slog.exists() else {}
        return subprocess.CompletedProcess(proc.args, proc.returncode, out, err), stats
    finally:
        graph.stop()


@pytest.mark.skipif(not sg.ZENOHD.exists(), reason="needs ROS 2 Jazzy with rmw_zenoh_cpp")
def test_client_accept_timeout_disambiguates_and_never_resends(tmp_path):
    """Run all three acceptance-timeout scenarios in parallel isolated graphs using real 10 s production defaults."""
    cases = [
        ("drop_accept_quiet", "", "acceptance not confirmed"),
        ("drop_accept_unrelated_run_start", "run-target", "acceptance not confirmed"),
        ("drop_accept_matching_run_start", "run-target", "matching run_start observed on /tatbot/events"),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cases)) as pool:
        futures = {
            mode: (expected, pool.submit(_run_client_case, tmp_path / mode, mode, run_id=run_id))
            for mode, run_id, expected in cases
        }
        for mode, (expected, fut) in futures.items():
            result, stats = fut.result()
            assert result.returncode == 1, (mode, result.stdout, result.stderr)
            assert "acceptance unknown: no goal acceptance reply within 10 s" in result.stderr, (mode, result.stderr)
            assert expected in result.stderr, (mode, result.stderr)
            if mode == "drop_accept_unrelated_run_start":
                assert "matching run_start observed" not in result.stderr, result.stderr
            assert stats.get("send_goal") == 1, (mode, stats)


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--server":
        _run_mock_draw_server(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
