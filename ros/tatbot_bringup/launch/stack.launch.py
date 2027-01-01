"""The whole arm-node stack: robot_state_publisher, controller_manager at 400 Hz with one TatbotArm
(or mock) system per arm, the controllers, tatbot_bridge, tatbot_session and optionally tatbot_keypad,
tatbot_rerun, tatbot_arm_state and a stack-wide MCAP.

Empty configuration overrides keep the values loaded from stack.yaml. `tatbot ros up` writes
the operator's overrides into ~/tatbot-ros/stack.env for the systemd unit. The launch
opens a `ros-stack` run (tatbot_runlog) and writes into it:
  stack.yaml              the effective configuration (arguments applied); every tatbot node reads it through
                          its `stack` (or `config`) parameter
  robot_description.urdf  what robot_state_publisher and controller_manager got; the session reads the arm from it,
                          beside its stack.yaml. Its motion.yaml is tatbot_motion's installed one
  controllers.yaml        controller_manager's parameters for the arms
  ros/                    ROS_LOG_DIR of every node
  flight rings            the driver's `flight_path` is the run directory; the next stack compresses them to
                          .bin.zst (scripts/lib/flight_pack.py)
  bag/                    the stack-wide MCAP when `record` is set
"""
import contextlib
import importlib.machinery
import os
import signal
import sys
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from tatbot_contracts.ros_runtime import workspace_description
from tatbot_description import (
    STACK_YAML,
    controllers,
    load_stack,
    names,
    registration,
    registrations,
    repo_root,
    robot_description,
)

SHARE = Path(__file__).resolve().parents[1]  # share/tatbot_bringup (or the source package)

ARGUMENTS = {
    "config": ("", "stack.yaml path; '' = <repo>/ros/tatbot_bringup/config/stack.yaml"),
    "repo": ("", "repo checkout holding config/ and urdf/; '' = $TATBOT_REPO"),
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


# controller_manager says every second that it waits for the robot description. Silent for this long, it is stuck.
MANAGER_SILENT_S = 3.0

# 0, and death by SIGINT or SIGTERM as a signal or as the shell's 128 + signal.
CLEAN_EXITS = {0, -signal.SIGINT, -signal.SIGTERM, 128 + signal.SIGINT, 128 + signal.SIGTERM}


def _bool(text: str) -> bool:
    if text.lower() not in ("true", "false", "1", "0"):
        raise ValueError(f"expected true or false, got {text!r}")
    return text.lower() in ("true", "1")


# launch argument -> (parser, its key in stack.yaml)
OVERRIDES = {
    "hardware": (str, "hardware"),
    "profile": (str, "profile"),
    "estop_source": (str, "estop", "source"),
    "estop_device": (str, "estop", "serial_device"),
    "estop_udp_port": (int, "estop", "udp_port"),
    "estop_relay_addr": (str, "estop", "relay_addr"),
    "probe": (_bool, "probe", "enabled"),
    "probe_relay_addr": (str, "probe", "relay_addr"),
    "machine_addr": (str, "machine", "addr"),
    "keypad_from": (str, "keypad", "from_addr"),
    "page_source": (str, "page", "source"),
    "touch": (_bool, "touch", "enabled"),
    "rerun": (_bool, "rerun", "enabled"),
    "record": (_bool, "record"),
    "sim_endpoint": (str, "sim", "endpoint"),
}


def effective_stack(args: dict) -> dict:
    """stack.yaml (`config`, else the checkout's, the file the CLI and robot_description() read) with
    `on_rig` laid over it on hardware real, then every non-empty launch argument applied; `config_path`:
    that file, from which tatbot_session re-reads page.trim at every goal."""
    stack = load_stack(args.get("repo") or None, args.get("config") or None)
    stack["config_path"] = str(Path(args["config"]).expanduser() if args.get("config")
                               else repo_root(args.get("repo") or None) / STACK_YAML)
    if (args.get("hardware") or stack.get("hardware")) == "real":
        lay_over(stack, stack.get("on_rig") or {})
    for name, (parse, *path) in OVERRIDES.items():
        if args.get(name):
            node = stack
            for key in path[:-1]:
                node = node.setdefault(key, {})
            node[path[-1]] = parse(args[name])
    if stack.get("hardware") == "real":
        resolve_machine(stack, repo_root(args.get("repo") or None))
    return stack


def lay_over(stack: dict, rig: dict, where: str = "on_rig") -> None:
    """Lay stack.yaml's `on_rig` values over the same keys of the stack. A key the stack lacks is a typo, which
    would leave the arm on the value it meant to replace: ValueError. `keepouts` alone has no default to replace."""
    for key, value in rig.items():
        if key not in stack and (where, key) != ("on_rig", "keepouts"):
            raise ValueError(f"stack.yaml {where}.{key} replaces nothing: the stack has no such key")
        if isinstance(stack.get(key), dict) and isinstance(value, dict):
            lay_over(stack[key], value, f"{where}.{key}")
        else:
            stack[key] = value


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


def _stack_identity(repo: Path, stack: dict):
    meta = {"hardware": stack["hardware"], "arms": stack["arms"], "estop_source": stack["estop"]["source"],
            "page_source": stack["page"]["source"]}
    revision = repo / "REVISION"
    if revision.is_file():  # `tatbot ros deploy`: the sha, then dirty=0|1
        lines = revision.read_text().split()
        meta["revision"] = {"sha": lines[0] if lines else "", "dirty": "dirty=1" in lines}
    return meta


def _open_run(repo: Path, stack: dict):
    sys.path.insert(0, str(repo / "scripts" / "lib"))
    import tatbot_runlog

    run = tatbot_runlog.init(names.RUN_WORKFLOW_STACK, meta=_stack_identity(repo, stack), attach_logging=False)
    meta = run.read_meta()   # the session logs its runs beside this one and is told where, on which node and what build
    stack["runs"] = {"root": str(run.dir.parents[1]), "node": meta["node"]["hostname"], "revision": meta.get("revision")}
    # Here and not as a draw or touch opens, where a person may already be waiting.
    for workflow in (names.RUN_WORKFLOW_DRAW, names.RUN_WORKFLOW_TOUCH):
        with contextlib.suppress(Exception):
            tatbot_runlog.prune(workflow, dry_run=False)
    with contextlib.suppress(Exception):   # the stacks before this one: their flight logs to .zst, idle priority
        import flight_pack

        flight_pack.start(run.dir.parent, run.dir)
    return run


def generate(context, *args, **kwargs):
    from launch.substitutions import LaunchConfiguration

    values = {name: LaunchConfiguration(name).perform(context) for name in ARGUMENTS}
    repo = repo_root(values["repo"] or None)
    stack = effective_stack(values)
    arms = check_arms(stack)
    placed = registrations(stack)
    check_placement(stack, placed)
    check_eyes(stack)
    run = _open_run(repo, stack)
    try:
        return _actions(run, repo, stack, arms, placed)
    except BaseException:
        run.finalize(1)
        raise


def _optional_node_specs(stack: dict, node_params: list, repo: Path) -> list:
    """The operator's drawing keys (stack.yaml keypad), the Rerun bridge, the arm state publisher and the overhead
    picture's low-rate log, when configured, and the palette's locator: all but the keys respawn, the Rerun bridge
    only where it finds the Rerun SDK, the overhead log and the locator only on real hardware (a mock or sim stack
    elsewhere must not pull in the rig's frames, nor its palette)."""
    keypad = stack.get("keypad") or {}
    env = _rerun(stack, repo)
    common = {"output": "both", "parameters": node_params}
    observer = {**common, "respawn": True, "respawn_delay": 5.0}
    specs = []
    if keypad.get("port"):
        specs.append({"package": "tatbot_session", "executable": "keypad", "name": names.KEYPAD_NODE, **common})
    if env:
        specs.append({"package": "tatbot_rerun", "executable": "rerun_bridge", "name": names.RERUN_NODE,
                      "additional_env": env, **observer})
    if (stack.get("arm_state") or {}).get("enabled"):
        specs.append({"package": "tatbot_bridge", "executable": "arm_state", "name": names.ARM_STATE_NODE, **observer})
    if stack["hardware"] == "real" and float((stack.get("overhead_log") or {}).get("hz", 0)) > 0:
        specs.append({"package": "tatbot_bridge", "executable": "overhead_log", "name": names.OVERHEAD_LOG_NODE,
                      **observer})
    if stack["hardware"] == "real":
        specs.append({"package": "tatbot_bridge", "executable": "locate_palette", "name": names.LOCATE_PALETTE_NODE,
                      **observer})
    return specs + _ultrasound(stack, node_params, repo)


def _ultrasound(stack: dict, node_params: list, repo: Path) -> list:
    """The ultrasound probe's node when stack.yaml enables it and this install has the package, which is not
    public: a stack without it starts as it always did. `fitted` starts it while the arm's fitted tool is an
    ultrasound probe (its datasheet's `ultrasound` block), so fitting the probe brings its pictures with the
    restart the fit makes. Display and recording only; it respawns."""
    if _senses(stack):   # the simulator tells what its probe hears too
        return []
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
    return [{"package": "tatbot_ultrasound", "executable": "ultrasound", "name": names.ULTRASOUND_NODE,
             "output": "both", "parameters": node_params, "respawn": True, "respawn_delay": 5.0}]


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


def _senses(stack: dict) -> str | None:
    """The socket of a simulator that plays the cameras and the probe, on hardware sim."""
    return stack["hardware"] == "sim" and (stack.get("sim") or {}).get("senses") or None


def check_eyes(stack: dict) -> None:
    """The bridge listens to the rig's own cameras wherever it runs. A simulated arm that finds its page by them would
    draw on what lies on the rig, so that simulator has to play them."""
    if stack["hardware"] == "sim" and stack["page"]["source"] == "constellation" and not _senses(stack):
        raise ValueError("hardware sim with page.source constellation needs a simulator that plays the cameras "
                         "(sim.senses): run it with `tatbot sim2 run`, or use page_source fixed")


def list_boom(directory: Path, repo: Path, stack: dict, placed: dict) -> None:
    """Where a boom holds the overhead camera, its parts follow from where the camera stands. The session keeps off
    what a room lists, so it is given one that lists them too. Any other room it reads as it is."""
    import numpy as np
    from tatbot_contracts.overhead import read_scene, resolve_scene
    from tatbot_motion.collision import keepouts_spec

    path = keepouts_spec(stack)
    room = read_scene(repo, path) if path else {}
    if room.get("overhead_mount") != "boom":
        return
    base = np.eye(4)
    for arm in placed:
        base = np.asarray(registration(placed[arm]), float)
    camera = None if np.allclose(base, np.eye(4)) else np.linalg.inv(base)   # no registration: where the studio scene has it
    listed = {**room, "overhead_mount": "listed", "obstacles": resolve_scene(repo, room, camera)}
    (directory / "room.yaml").write_text(yaml.safe_dump(listed, sort_keys=False))
    stack["keepouts"] = str(directory / "room.yaml")


def _prepare(directory: Path, repo: Path, stack: dict, arms: tuple, placed: dict):
    """Write what the nodes read into the run: the arm's description, the controllers and the effective stack."""
    stack["flight_path"] = str(directory)
    stack["registration"] = placed   # whole paths of the files that are there: the session opens what this names
    list_boom(directory, repo, stack, placed)

    def render():
        return robot_description(repo, arms=arms, hardware=stack["hardware"], registrations=placed, ros2_control=stack)

    description, _ = workspace_description(repo, render)   # refused when a cartridge was fitted while it rendered
    (directory / "robot_description.urdf").write_text(description)
    (directory / "controllers.yaml").write_text(controllers.render_text(SHARE / "config" / "controllers.yaml", arms))
    (directory / "stack.yaml").write_text(yaml.safe_dump(stack, sort_keys=False))
    return description, controllers.activation_order(arms)


def _launch_parameters(run, stack, description, spawned):
    controller_file = run.dir / "controllers.yaml"
    stack_path = run.dir / "stack.yaml"
    rt = stack["rt"]
    cm_params = {"thread_priority": int(rt["priority"])}
    if rt.get("cpus"):
        cm_params["cpu_affinity"] = [int(cpu) for cpu in rt["cpus"]]
    # hardware sim: the sim server owns time, which the driver republishes on /clock; every node runs on it.
    sim_time = {"use_sim_time": True} if stack["hardware"] == "sim" else {}
    cm_params.update(sim_time)
    # `stack` (tatbot_session) and `config` (tatbot_bridge, tatbot_rerun) name the same file.
    node_params = [{"stack": str(stack_path), "config": str(stack_path), **sim_time}]
    for controller in spawned[1:]:  # The broadcaster has no parameter section.
        cm_params[f"{controller}.params_file"] = [str(controller_file)]
    return cm_params, {"robot_description": description, **sim_time}, node_params


def watch_manager(manager, stuck):
    """The handler that calls `stuck` once, for its actions, when controller_manager has not taken the robot description
    and no longer says that it waits for it. rmw_zenoh before 0.2.11 can lose the last wakeup of its executor
    (ros2/rmw_zenoh#1032): the manager then sleeps for good beside a description that has arrived, and nothing from
    outside wakes it. It loads the driver only with the description, so a stuck one has not touched the arm."""
    from launch.actions import OpaqueFunction, RegisterEventHandler, TimerAction
    from launch.event_handlers import OnProcessIO

    waits = {"said": 0}   # how often it said so; None: it has the description

    def silent(context, said):
        if waits["said"] != said:
            return None
        waits["said"] = None
        return stuck()

    def heard(event):
        text = event.text.decode(errors="replace")
        if "Received robot description" in text:
            waits["said"] = None
        elif waits["said"] is not None and "robot_description'" in text:
            waits["said"] += 1
            return [TimerAction(period=MANAGER_SILENT_S, actions=[OpaqueFunction(function=silent, args=[waits["said"]])])]
        return None

    return RegisterEventHandler(OnProcessIO(target_action=manager, on_stdout=heard, on_stderr=heard))


def _actions(run, repo: Path, stack: dict, arms: tuple, placed: dict) -> list:
    from launch.actions import (
        EmitEvent,
        ExecuteProcess,
        LogInfo,
        RegisterEventHandler,
        SetEnvironmentVariable,
        Shutdown,
    )
    from launch.event_handlers import OnProcessExit, OnShutdown
    from launch.events import matches_action
    from launch.events.process import ShutdownProcess
    from launch_ros.actions import Node

    description, spawned = _prepare(run.dir, repo, stack, arms, placed)
    cm_params, rsp_params, node_params = _launch_parameters(run, stack, description, spawned)
    controller_file = run.dir / "controllers.yaml"
    stack_path = run.dir / "stack.yaml"
    # The second one starts only in the place of a stuck first one, once that has ended (watch_manager).
    controller_manager, fresh_manager = (
        Node(package="controller_manager", executable="ros2_control_node", output="both",
             parameters=[str(controller_file), cm_params],
             remappings=[("~/robot_description", names.ROBOT_DESCRIPTION_TOPIC)]) for _ in range(2))
    activator = Node(package="tatbot_bringup", executable="activate_controllers", output="both", arguments=spawned)
    session = Node(package="tatbot_session", executable="session", name=names.SESSION_NODE, output="both",
                   parameters=node_params)
    # sim_bridge is two nodes and names them itself
    bridge = {"executable": "sim_bridge"} if _senses(stack) else {"executable": "bridge", "name": names.BRIDGE_NODE}
    processes = [
        Node(package="robot_state_publisher", executable="robot_state_publisher", output="both",
             parameters=[rsp_params]),
        controller_manager,
        activator,
        Node(package="tatbot_bridge", output="both", parameters=node_params, **bridge),
    ]
    processes.extend(Node(**spec) for spec in _optional_node_specs(stack, node_params, repo))
    if stack["hardware"] == "real" and placed and float((stack.get("overhead_log") or {}).get("hz", 0)) > 0:
        # Passive observer. The calibration command entry points denote exclusive arm operations.
        processes.append(ExecuteProcess(cmd=[sys.executable, "-m", "tatbot_calib.registration_watch", str(stack_path)],
                                        output="both", respawn=True, respawn_delay=5.0))
    if stack.get("record"):
        processes.append(Node(package="tatbot_session", executable="recorder", output="both", parameters=[{
            "storage.uri": str(run.dir / "bag"), "storage.storage_id": "mcap",
            "storage.storage_preset_profile": "zstd_fast", "record.disable_keyboard_controls": True,
            "record.include_hidden_topics": True, "record.topics": list(names.bag_topics(arms))}]))

    # The run's exit status: 1 when any process failed before shutdown began. A clean or stop-signal
    # exit is not a failure: systemd's stop signals every process of the unit, which can reach a node
    # before the launch sees its own SIGINT. The Rerun bridge's crash is a display's (`display_failed`;
    # it respawns), never the stack's. controller_manager leaving, for any reason, takes the whole
    # launch (and tatbot-ros.service) down with it, but for the one start in the place of a stuck one.
    state = {"stopping": False, "failed": [], "stuck": False}

    def stuck():
        if state["stopping"]:
            return None
        state["stuck"] = True
        run.event("manager_stuck", silent_s=MANAGER_SILENT_S)
        return [LogInfo(msg="controller_manager is stuck: it never took the robot description and fell silent (a lost "
                            "wakeup, rmw_zenoh before 0.2.11). The driver is not loaded. Starting it afresh, once"),
                EmitEvent(event=ShutdownProcess(process_matcher=matches_action(controller_manager)))]

    def exited(event, context):
        if state["stopping"]:
            return None
        if event.action is controller_manager and state["stuck"]:
            return [fresh_manager]
        if event.returncode not in CLEAN_EXITS:
            display = event.process_name.startswith("rerun_bridge")
            state["failed"] += [] if display else [f"{event.process_name} exit {event.returncode}"]
            run.event("display_failed" if display else "process_failed", process=event.process_name,
                      returncode=event.returncode)
        if event.action is activator:
            # The action server can already be visible during a configure retry.
            if event.returncode == 0:
                return [session]
            if event.returncode not in CLEAN_EXITS:
                # Shutdown alone makes ros2 launch report a successful startup.
                raise RuntimeError(f"controller activation failed ({event.returncode})")
            return [Shutdown(reason=f"controller activation exited ({event.returncode})")]
        if event.action in (controller_manager, fresh_manager):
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
        *(RegisterEventHandler(OnProcessExit(target_action=process, on_exit=exited))
          for process in [*processes, fresh_manager, session]),
        RegisterEventHandler(OnShutdown(on_shutdown=shutdown)),
        watch_manager(controller_manager, stuck),
        *processes,
    ]


# reached through the ROS 2 launch system as the launch file entry point; not called directly
def generate_launch_description():
    from launch import LaunchDescription
    from launch.actions import DeclareLaunchArgument, OpaqueFunction

    return LaunchDescription([
        *(DeclareLaunchArgument(name, default_value=default, description=text)
          for name, (default, text) in ARGUMENTS.items()),
        OpaqueFunction(function=generate),
    ])
