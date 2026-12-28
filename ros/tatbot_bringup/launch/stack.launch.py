"""The whole arm-node stack: robot_state_publisher, controller_manager at 400 Hz with one TatbotArm
(or mock) system per arm, the controllers, tatbot_bridge, tatbot_session and optionally tatbot_keypad,
tatbot_rerun, tatbot_arm_state and a stack-wide MCAP.

Empty configuration overrides keep the values loaded from stack.yaml. `tatbot ros up` writes
the operator's overrides into ~/tatbot-ros/stack.env for the systemd unit. The launch
opens a `ros-stack` run (tatbot_runlog) and writes into it:
  stack.yaml              the effective configuration (arguments applied); every tatbot node reads it through
                          its `stack` (or `config`) parameter
  robot_description.urdf  what robot_state_publisher and controller_manager got
  ros/                    ROS_LOG_DIR of every node
  flight rings            the driver's `flight_path` is the run directory; the next stack compresses them to
                          .bin.zst (scripts/lib/flight_pack.py)
  bag/                    the stack-wide MCAP when `record` is set
tatbot_session publishes its runtime identity outside the run, to `runtime_record`: by default
runtime.json in the workspace root holding the repo (~/tatbot-ros/runtime.json), which `tatbot ros
evidence` reads. A test harness points it into its own tmp dir, never at a live stack's.
"""
import contextlib
import importlib.machinery
import os
import signal
import sys
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    Shutdown,
)
from launch.event_handlers import OnProcessExit, OnProcessStart, OnShutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from tatbot_description import (
    STACK_YAML,
    controllers,
    load_stack,
    names,
    registrations,
    repo_root,
    robot_description,
)
from tatbot_session.runtime import (
    configuration_digest,
    record_controller,
    workspace_description,
    workspace_record,
)

SHARE = Path(__file__).resolve().parents[1]  # share/tatbot_bringup (or the source package)

ARGUMENTS = {
    "config": ("", "stack.yaml path; '' = <repo>/ros/tatbot_bringup/config/stack.yaml"),
    "repo": ("", "repo checkout holding config/ and urdf/; '' = $TATBOT_REPO"),
    "runtime_record": ("", "where tatbot_session publishes its runtime identity; '' = <repo>/../runtime.json"),
    "hardware": ("", "mock | fake | real | sim; '' = stack.yaml hardware"),
    "profile": ("", "config/profiles/<profile>.json for arm addresses; '' = stack.yaml profile"),
    "estop_source": ("", "none | serial | udp; '' = stack.yaml estop.source"),
    "estop_device": ("", "serial device; '' = stack.yaml estop.serial_device"),
    "estop_udp_port": ("", "UDP bind port; '' = stack.yaml estop.udp_port"),
    "estop_relay_addr": ("", "the relay's source address (udp); '' = stack.yaml estop.relay_addr"),
    "probe": ("", "true | false: read the station probe (PRB1); '' = stack.yaml probe.enabled"),
    "probe_relay_addr": ("", "the probe relay's source address; '' = stack.yaml probe.relay_addr"),
    "machine_addr": ("", "the machine relay's address; '' = stack.yaml machine.addr"),
    "keypad_from": ("", "the only address the keypad takes keys from; '' = stack.yaml keypad.from_addr"),
    "page_source": ("", "fixed | constellation; '' = stack.yaml page.source"),
    "touch": ("", "true | false: page touches at run start; '' = stack.yaml touch.enabled"),
    "rerun": ("", "true | false: start tatbot_rerun; '' = stack.yaml rerun.enabled"),
    "record": ("", "true | false: stack-wide MCAP in the ros-stack run; '' = stack.yaml record"),
    "sim_endpoint": ("", "hardware sim: the sim server, tcp://host:port; '' = stack.yaml sim.endpoint"),
}


# 0, and death by SIGINT or SIGTERM as a signal or as the shell's 128 + signal.
CLEAN_EXITS = {0, -signal.SIGINT, -signal.SIGTERM, 128 + signal.SIGINT, 128 + signal.SIGTERM}


def _bool(text: str) -> bool:
    if text.lower() not in ("true", "false", "1", "0"):
        raise ValueError(f"expected true or false, got {text!r}")
    return text.lower() in ("true", "1")


# launch argument -> (stack.yaml key path, parser)
OVERRIDES = {
    "hardware": (("hardware",), str),
    "profile": (("profile",), str),
    "estop_source": (("estop", "source"), str),
    "estop_device": (("estop", "serial_device"), str),
    "estop_udp_port": (("estop", "udp_port"), int),
    "estop_relay_addr": (("estop", "relay_addr"), str),
    "probe": (("probe", "enabled"), _bool),
    "probe_relay_addr": (("probe", "relay_addr"), str),
    "machine_addr": (("machine", "addr"), str),
    "keypad_from": (("keypad", "from_addr"), str),
    "page_source": (("page", "source"), str),
    "touch": (("touch", "enabled"), _bool),
    "rerun": (("rerun", "enabled"), _bool),
    "record": (("record",), _bool),
    "sim_endpoint": (("sim", "endpoint"), str),
}


def effective_stack(args: dict) -> dict:
    """stack.yaml (`config`, else the checkout's, the file the CLI and robot_description() read) with
    every non-empty launch argument applied, `config_path`: that file, from which tatbot_session
    re-reads page.trim at every goal, and `runtime_record`: where tatbot_session publishes its runtime
    identity, the argument, else the workspace root's."""
    stack = load_stack(args.get("repo") or None, args.get("config") or None)
    stack["config_path"] = str(Path(args["config"]).expanduser() if args.get("config")
                               else repo_root(args.get("repo") or None) / STACK_YAML)
    stack["runtime_record"] = str(Path(args["runtime_record"]).expanduser() if args.get("runtime_record")
                                  else workspace_record(repo_root(args.get("repo") or None)))
    for name, (path, parse) in OVERRIDES.items():
        if args.get(name):
            node = stack
            for key in path[:-1]:
                node = node.setdefault(key, {})
            node[path[-1]] = parse(args[name])
    if stack.get("hardware") == "real":
        resolve_machine(stack, repo_root(args.get("repo") or None))
    return stack


def resolve_machine(stack: dict, repo: Path) -> None:
    """Resolve the default Pi switch before starting the driver. Preserve explicit relay addresses."""
    machine = stack.get("machine") or {}
    if machine.get("switch") != "pi" or machine.get("addr"):
        return

    import palette_fit
    import tool_spec

    palette = palette_fit.spec(repo)
    if palette.relay.machine is not None:
        raise ValueError("the fitted palette needs machine.addr (tatbot ros up resolves it)")
    tool = tool_spec.load_active_tool(repo)
    if tool.kind not in palette.serves or tool.stroke_m is not None or tool.kind == "rotary_pen":
        raise ValueError(f"{palette.revision} has no machine switch for {tool.tool_id}")
    machine["switch"] = "none"


def check_arms(stack: dict) -> tuple:
    """Validate the configured ROS arm namespace."""
    arms = tuple(stack["arms"])
    if arms != names.ARMS:
        raise ValueError("stack arms must be [xarm]")
    return arms


def check_placement(stack: dict, placed: dict) -> None:
    """A real arm drawing on a camera-tracked constellation needs its adopted registration: without it the
    base would hang at the nominal URDF mount while the page arrives in the camera's world."""
    missing = [arm for arm in stack["arms"] if arm not in placed]
    if stack["hardware"] == "real" and stack["page"]["source"] == "constellation" and missing:
        raise RuntimeError("no adopted registration for " + ", ".join(
            f"{arm} ({(stack.get('registration') or {}).get(arm) or 'registration.' + arm + ' unset'})"
            for arm in missing) + ": run `tatbot ros deploy`, or use page_source fixed")


def _open_run(repo: Path, stack: dict):
    sys.path.insert(0, str(repo / "scripts" / "lib"))
    import tatbot_runlog

    meta = {"hardware": stack["hardware"], "arms": stack["arms"], "estop_source": stack["estop"]["source"],
            "page_source": stack["page"]["source"]}
    revision = repo / "REVISION"
    if revision.is_file():  # `tatbot ros deploy`: the sha, then dirty=0|1
        lines = revision.read_text().split()
        meta["revision"] = {"sha": lines[0] if lines else "", "dirty": "dirty=1" in lines}
    run = tatbot_runlog.init(names.RUN_WORKFLOW_STACK, meta=meta, attach_logging=False)
    # Here and not as a draw or touch opens, where a person may already be waiting.
    for workflow in (names.RUN_WORKFLOW_DRAW, names.RUN_WORKFLOW_TOUCH):
        with contextlib.suppress(Exception):
            tatbot_runlog.prune(workflow, dry_run=False)
    with contextlib.suppress(Exception):   # the stacks before this one: their flight logs to .zst, idle priority
        import flight_pack

        flight_pack.start(run.dir.parent, run.dir)
    return run


def generate(context, *args, **kwargs):
    values = {name: LaunchConfiguration(name).perform(context) for name in ARGUMENTS}
    repo = repo_root(values["repo"] or None)
    stack = effective_stack(values)
    arms = check_arms(stack)
    placed = registrations(stack)
    check_placement(stack, placed)
    run = _open_run(repo, stack)
    try:
        return _actions(run, repo, stack, arms, placed)
    except BaseException:
        run.finalize(1)
        raise


def _optional_nodes(stack: dict, node_params: list, repo: Path) -> list:
    """The operator's drawing keys (stack.yaml keypad), the Rerun bridge, the arm state publisher and the overhead
    picture's low-rate log, when configured: all but the keys respawn (they describe the stack, nothing in it waits
    on them), the Rerun bridge only where it finds the Rerun SDK, the overhead log only on real hardware (a mock or
    sim stack elsewhere must not pull the rig's frames into its bags)."""
    keypad = stack.get("keypad") or {}
    env = _rerun(stack, repo)
    return ([Node(package="tatbot_session", executable="keypad", name=names.KEYPAD_NODE, output="both",
                  parameters=node_params)] if keypad.get("port") else []) + (
        [Node(package="tatbot_rerun", executable="rerun_bridge", name=names.RERUN_NODE, output="both",
              parameters=node_params, respawn=True, respawn_delay=5.0, additional_env=env)] if env else []) + (
        [Node(package="tatbot_bridge", executable="arm_state", name=names.ARM_STATE_NODE, output="both",
              parameters=node_params, respawn=True, respawn_delay=5.0)]
        if (stack.get("arm_state") or {}).get("enabled") else []) + (
        [Node(package="tatbot_bridge", executable="overhead_log", name=names.OVERHEAD_LOG_NODE, output="both",
              parameters=node_params, respawn=True, respawn_delay=5.0)]
        if stack["hardware"] == "real" and float((stack.get("overhead_log") or {}).get("hz", 0)) > 0 else []) + _ultrasound(stack, node_params, repo)


def _ultrasound(stack: dict, node_params: list, repo: Path) -> list:
    """The ultrasound probe's node when stack.yaml enables it and this install has the package, which is not
    public: a stack without it starts as it always did. `fitted` starts it while the arm's fitted tool is an
    ultrasound probe (its datasheet's `ultrasound` block), so fitting the probe brings its pictures with the
    restart the fit makes. Display and recording only; it respawns."""
    section = stack.get("ultrasound") or {}
    enabled = section.get("enabled", False)
    if enabled not in (True, False, "fitted"):
        raise ValueError(f"stack.yaml ultrasound.enabled is true, false or fitted, not {enabled!r}")
    if not enabled:
        return []
    try:
        get_package_share_directory("tatbot_ultrasound")
    except LookupError:
        if enabled is True:   # `fitted` without the package is every public install: nothing to say
            print("stack: ultrasound.enabled, but tatbot_ultrasound is not installed: not started", file=sys.stderr)
        return []
    if enabled == "fitted":
        from tatbot_ultrasound_node import fitted

        arm = section.get("arm") or names.ARMS[0]
        try:
            probe = fitted.fitted_ultrasound(repo, arm)
        except Exception as error:   # an unreadable record must not stop the stack: the node is display only
            print(f"stack: ultrasound not started, {arm}'s fitted tool is unreadable ({error!r})", file=sys.stderr)
            return []
        if probe is None:
            return []
        print(f"stack: ultrasound for {probe['tool_id']} on {arm}", file=sys.stderr)
    return [Node(package="tatbot_ultrasound", executable="ultrasound", name=names.ULTRASOUND_NODE, output="both",
                 parameters=node_params, respawn=True, respawn_delay=5.0)]


def _rerun(stack: dict, repo: Path) -> dict | None:
    """The bridge's own PYTHONPATH: rerun-sdk from <stack root>/rerun-sdk, the isolated --no-deps install `tatbot ros
    deploy` makes (never the user or system site, where its numpy 2 would shadow the apt numpy 1.26 that ROS
    typesupport and scipy are built against), then the stack's own without scripts/lib, whose tatbot_rerun.py would
    shadow this package (the bridge loads that helper by path); None (not started) when rerun is off or found nowhere."""
    if not stack["rerun"]["enabled"]:
        return None
    sdk = repo.parent / "rerun-sdk"
    path = [str(sdk), str(sdk / "rerun_sdk"), *(entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep)
                                                 if entry and not (Path(entry) / "tatbot_rerun.py").is_file())]
    if importlib.machinery.PathFinder.find_spec("rerun", path + sys.path) is None:
        print(f"stack: rerun.enabled, but no rerun-sdk in {sdk} (`tatbot ros deploy` installs it): tatbot_rerun "
              "not started", file=sys.stderr)
        return None
    return {"PYTHONPATH": os.pathsep.join(path)}


def _actions(run, repo: Path, stack: dict, arms: tuple, placed: dict) -> list:
    stack["flight_path"] = str(run.dir)
    stack['controller_process_file'] = str(run.dir / 'controller-process.json')
    stack_path = run.dir / "stack.yaml"
    description, stack['runtime_workspace_sha256'] = workspace_description(repo, lambda: robot_description(
        repo, arms=arms, hardware=stack["hardware"], registrations=placed, ros2_control=stack))
    (run.dir / "robot_description.urdf").write_text(description)
    controller_bytes = controllers.render_text(SHARE / 'config' / 'controllers.yaml', arms).encode()
    controller_file = run.dir / 'controllers.yaml'
    controller_file.write_bytes(controller_bytes)
    stack['runtime_configuration_sha256'] = configuration_digest(stack, description, controller_bytes)
    stack_path.write_text(yaml.safe_dump(stack, sort_keys=False))
    rt = stack["rt"]
    cm_params = {"thread_priority": int(rt["priority"])}
    if rt.get("cpus"):
        cm_params["cpu_affinity"] = [int(cpu) for cpu in rt["cpus"]]
    # hardware sim: the sim server owns time, which the driver republishes on /clock; every node runs on it.
    sim_time = {"use_sim_time": True} if stack["hardware"] == "sim" else {}
    cm_params.update(sim_time)
    # `stack` (tatbot_session) and `config` (tatbot_bridge, tatbot_rerun) name the same file.
    node_params = [{"stack": str(stack_path), "config": str(stack_path), **sim_time}]
    spawned = [names.JOINT_STATE_BROADCASTER]
    for arm in arms:
        spawned += [names.arm_controller(arm), names.safety_controller(arm)]

    controller_manager = Node(package="controller_manager", executable="ros2_control_node", output="both",
                              parameters=[str(controller_file), cm_params],
                              remappings=[("~/robot_description", names.ROBOT_DESCRIPTION_TOPIC)])
    processes = [
        Node(package="robot_state_publisher", executable="robot_state_publisher", output="both",
             parameters=[{"robot_description": description, **sim_time}]),
        controller_manager,
        Node(package="controller_manager", executable="spawner", output="both",
             arguments=[*spawned, "--param-file", str(controller_file), "--controller-manager-timeout", "60"]),
        Node(package="tatbot_bridge", executable="bridge", name=names.BRIDGE_NODE, output="both",
             parameters=node_params),
        Node(package="tatbot_session", executable="session", name=names.SESSION_NODE, output="both",
             parameters=node_params),
    ]
    processes += _optional_nodes(stack, node_params, repo)
    if stack["hardware"] == "real" and placed and float((stack.get("overhead_log") or {}).get("hz", 0)) > 0:
        # Passive observer. The calibration command entry points denote exclusive arm operations.
        processes.append(ExecuteProcess(cmd=[sys.executable, "-m", "tatbot_calib.registration_watch", str(stack_path)],
                                        output="both", respawn=True, respawn_delay=5.0))
    if stack.get("record"):
        processes.append(ExecuteProcess(output="both", cmd=[
            "ros2", "bag", "record", "--storage", "mcap", *names.BAG_STORAGE, "--include-hidden-topics",
            "--output", str(run.dir / "bag"), "--topics", *names.bag_topics(arms)]))

    # The run's exit status: 1 when any process failed before shutdown began. A clean or stop-signal
    # exit is not a failure: systemd's stop signals every process of the unit, which can reach a node
    # before the launch sees its own SIGINT. The Rerun bridge's crash is a display's (`display_failed`;
    # it respawns), never the stack's. controller_manager leaving, for any reason, takes the whole
    # launch (and tatbot-ros.service) down with it.
    state = {"stopping": False, "failed": []}

    def exited(event, context):
        if state["stopping"]:
            return None
        if event.returncode not in CLEAN_EXITS:
            display = event.process_name.startswith("rerun_bridge")
            state["failed"] += [] if display else [f"{event.process_name} exit {event.returncode}"]
            run.event("display_failed" if display else "process_failed", process=event.process_name,
                      returncode=event.returncode)
        if event.action is controller_manager:
            return [Shutdown(reason=f"controller_manager exited ({event.returncode})")]
        return None

    def shutdown(event, context):
        state["stopping"] = True
        run.finalize(1 if state["failed"] else 0)

    return [
        SetEnvironmentVariable("TATBOT_REPO", str(repo)),
        SetEnvironmentVariable("ROS_LOG_DIR", str(run.dir / "ros")),
        LogInfo(msg=f"ros-stack run {run.run_id}: hardware {stack['hardware']}, arms {','.join(arms)}, "
                    f"estop {stack['estop']['source']}, page {stack['page']['source']}"),
        LogInfo(msg="page geometry from {0}: {1:g} x {2:g} mm, clear centre {3:g} x {4:g} mm".format(
            stack["page"].get("geometry", "stack.yaml"),
            *(round(v * 1000, 3) for v in (*stack["page"]["size_m"], *stack["page"]["clear_m"])))),
        *(LogInfo(msg=f"{arm}: no adopted registration; base at the nominal urdf mount")
          for arm in arms if arm not in placed),
        *(RegisterEventHandler(OnProcessExit(target_action=process, on_exit=exited)) for process in processes),
        RegisterEventHandler(OnProcessStart(target_action=controller_manager,
                                           on_start=lambda event, context: record_controller(stack['controller_process_file'], event.pid))),
        RegisterEventHandler(OnShutdown(on_shutdown=shutdown)),
        *processes,
    ]


# reached through the ROS 2 launch system as the launch file entry point; not called directly
def generate_launch_description():
    return LaunchDescription([
        *(DeclareLaunchArgument(name, default_value=default, description=text)
          for name, (default, text) in ARGUMENTS.items()),
        OpaqueFunction(function=generate),
    ])
