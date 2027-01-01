"""Verify the installed startup client against private, remapped controller services."""
import os
import subprocess
import time
from pathlib import Path

import pytest

needs_ros = pytest.mark.skipif(not os.environ.get("AMENT_PREFIX_PATH"), reason="needs a sourced ROS 2 workspace")


class Manager:
    """The controller manager's services on private names: `lose` names calls it makes and answers too late, `refuse`
    controllers it does not start, `stuck` controllers whose lost configure was never made."""

    def __init__(self, known=(), lose=(), refuse=(), stuck=()):
        self.states, self.calls = dict.fromkeys(known, "unconfigured"), []
        self.lose, self.refuse, self.stuck = set(lose), set(refuse), set(stuck)

    def answer(self, request, response):
        from controller_manager_msgs.msg import ControllerState
        from controller_manager_msgs.srv import ListControllers, LoadController, SwitchController

        if isinstance(request, ListControllers.Request):
            response.controller = [ControllerState(name=n, state=s) for n, s in self.states.items()]
            return response
        if isinstance(request, SwitchController.Request):
            assert request.strictness == request.STRICT
            if request.deactivate_controllers:
                assert not request.activate_controllers and request.timeout.sec == 1
                verb, reached, (name,) = "stop", "inactive", request.deactivate_controllers
            else:
                assert request.activate_asap and request.timeout.sec == 5
                verb, reached, (name,) = "start", "active", request.activate_controllers
        else:
            verb, reached = ("load", "unconfigured") if isinstance(request, LoadController.Request) else ("configure", "inactive")
            name = request.name
        self.calls.append((verb, name))
        response.ok = not (verb in ("start", "stop") and name in self.refuse)
        if response.ok and not (verb == "configure" and name in self.stuck):
            self.states[name] = reached
        if (verb, name) in self.lose:
            time.sleep(2 * REPLY_S)
        return response


REPLY_S = 1.0


@pytest.fixture
def activation_transport(monkeypatch, tmp_path):
    # Select the same middleware for the test manager and its subprocess before
    # importing rclpy, which can load the middleware on import.
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    monkeypatch.setenv("ROS_DOMAIN_ID", str(100 + os.getpid() % 60))
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path))


@pytest.fixture
def activate(activation_transport):
    """Run the installed client for these controllers against a `Manager`: its exit code and what it said."""
    import rclpy
    from ament_index_python.packages import get_package_prefix
    from controller_manager_msgs.srv import (
        ConfigureController,
        ListControllers,
        LoadController,
        SwitchController,
    )
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor

    binary = Path(get_package_prefix("tatbot_bringup")) / "lib/tatbot_bringup/activate_controllers"
    rpc = {"list_controllers": ListControllers, "load_controller": LoadController,
           "configure_controller": ConfigureController, "switch_controller": SwitchController}

    def run(manager, *names):
        argv = [str(binary), *names, "--ros-args", "-p", f"reply_s:={REPLY_S}"]
        context = rclpy.context.Context()
        rclpy.init(args=[], context=context)
        node = rclpy.create_node("activation_test", context=context)
        executor = MultiThreadedExecutor(num_threads=4, context=context)
        executor.add_node(node)
        try:
            for verb, service in rpc.items():
                path = f"/activation_test_{os.getpid()}/{verb}"
                node.create_service(service, path, manager.answer, callback_group=ReentrantCallbackGroup())
                argv.extend(["-r", f"/controller_manager/{verb}:={path}"])
            proc = subprocess.Popen(argv, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic() + 20
                while proc.poll() is None and time.monotonic() < deadline:
                    executor.spin_once(timeout_sec=.1)
                return proc.poll(), proc.communicate(timeout=1)[1]
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        finally:
            executor.shutdown()
            node.destroy_node()
            context.shutdown()

    return run


@needs_ros
def test_activation_stops_at_first_refusal(activate):
    manager = Manager(known=["existing"], refuse=["new"])
    code, said = activate(manager, "existing", "new", "never")
    assert code == 1 and "could not activate new" in said
    assert manager.calls == [("configure", "existing"), ("start", "existing"),
                             ("load", "new"), ("configure", "new"), ("start", "new")]


@needs_ros
def test_lost_replies_on_different_controllers_resume_in_order(activate):
    manager = Manager(lose=[("configure", "one"), ("start", "two")])
    names = ("one", "two", "three")
    code, said = activate(manager, *names)
    assert code == 0, said
    assert said.count("did not reply") == 2, said
    assert manager.calls == [(verb, name) for name in names for verb in ("load", "configure", "start")]
    assert manager.states == dict.fromkeys(names, "active")
