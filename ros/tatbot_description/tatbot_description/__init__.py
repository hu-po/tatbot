"""The robot description the whole stack uses, generated from the repo's own geometry.

`robot_description()` is importable without ROS: the kinematic part (arm subtrees of
urdf/xarm7.urdf, `<arm>/tcp` from config/workspace.yaml as the ROS owner fits it
(scripts/lib/cartridge_fit.py: its cartridge and tip over git's, the tool block rendered from them), and the
fixed `world -> <arm>/base_link` joints from the adopted registrations) is plain ElementTree. Only
the `<ros2_control>` blocks (hardware != None) use xacro, on urdf/ros2_control.xacro. tatbot_motion calls it with hardware=None; stack.launch.py with a hardware.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from tatbot_description import names

XACRO = Path("ros") / "tatbot_description" / "urdf" / "ros2_control.xacro"  # both read in the checkout
STACK_YAML = Path("ros") / "tatbot_bringup" / "config" / "stack.yaml"


def repo_root(repo: str | Path | None = None) -> Path:
    """The repo checkout the stack reads config from: the argument, else $TATBOT_REPO, else this file's tree."""
    if repo:
        return Path(repo).expanduser().resolve()
    if os.environ.get("TATBOT_REPO"):
        return Path(os.environ["TATBOT_REPO"]).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "urdf" / "xarm7.urdf").is_file() and (parent / "config" / "workspace.yaml").is_file():
            return parent
    raise FileNotFoundError("no repo: pass repo= or set TATBOT_REPO (the checkout holding urdf/ and config/)")


def _scripts_lib() -> None:
    """The repo's scripts/lib, importable: the stdlib modules the stack shares with the scripts (arm_model,
    kinematic_calibration, tool_spec). The stack's env.sh and `scripts/check ros` put it on PYTHONPATH; a process
    without it (sim2, an evidence replay, the Rerun bridge) gets this checkout's, appended so it shadows nothing."""
    if importlib.util.find_spec("arm_model") is None:
        sys.path.append(str(repo_root() / "scripts" / "lib"))


_scripts_lib()
import arm_model  # noqa: E402 - config/arm-models' reader, from scripts/lib (above)
import kinematic_calibration  # noqa: E402 - the encoder-zero correction, shared with the wrist observer
import tool_spec  # noqa: E402 - config/workspace.yaml as the ROS owner fits it (its cartridge_fit record over git's)
import tool_urdf  # noqa: E402 - the fitted tool's block, rendered from that workspace


def tcp_offset(repo: Path, arm: str) -> tuple[str, tuple[float, float, float]]:
    """(parent frame, xyz metres) of the fitted tool's working point (tool_spec.read_workspace)."""
    section = tool_spec.read_workspace(repo)[arm]
    xyz = tuple(float(section[f"pen_tip_offset_{axis}"]) for axis in "xyz")
    return section.get("tip_frame") or names.tool_mount_frame(arm), xyz


def registration_path(stack: dict, arm: str) -> Path | None:
    """An arm's registration, relative to the source stack.yaml when its path is supplied."""
    value = (stack.get("registration") or {}).get(arm)
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute() and stack.get("config_path"):
        path = Path(stack["config_path"]).expanduser().resolve().parent / path
    return path


def registrations(stack: dict) -> dict:
    """Existing registration files for the arms driven by this stack."""
    found = {}
    for arm in stack.get("arms") or ():
        path = registration_path(stack, arm)
        if path is not None and path.is_file():
            found[arm] = str(path)
    return found


def registration(path: str | Path) -> list[list[float]]:
    """world_from_arm_base (4x4) from a `tatbot.arm-registration/1` record."""
    return json.loads(Path(path).expanduser().read_text())["world_from_arm_base"]


def _rpy(matrix) -> tuple[float, float, float]:
    """URDF roll-pitch-yaw (R = Rz(yaw) Ry(pitch) Rx(roll)) of a 3x3 rotation."""
    r = matrix
    cos_pitch = math.hypot(r[0][0], r[1][0])
    pitch = math.atan2(-r[2][0], cos_pitch)
    yaw = math.atan2(r[1][0], r[0][0]) if cos_pitch > 4 * math.ulp(1.0) else 0.0
    # Undo this yaw. Row 1 of Ry(pitch) Rx(roll) is [0, cos(roll), -sin(roll)]
    # even at a pole, so recovering roll never divides out a tiny cos(pitch).
    sy, cy = math.sin(yaw), math.cos(yaw)
    roll = math.atan2(sy * r[0][2] - cy * r[1][2], cy * r[1][1] - sy * r[0][1])
    return roll, pitch, yaw


def _fmt(values) -> str:
    return " ".join(repr(float(v)) for v in values)


def _arm_subtree(robot: ET.Element, arm: str, repo: Path) -> tuple[list[ET.Element], ET.Element]:
    links = {e.get("name"): e for e in robot.findall("link")}
    joints = robot.findall("joint")
    section = tool_spec.read_workspace(repo)[arm]
    model = arm_model.for_arm(arm, repo)
    kinematic_calibration.apply_origins(joints, arm, section.get(kinematic_calibration.KEY), model)
    children: dict[str, list[ET.Element]] = {}
    for joint in joints:
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    mount = next(j for j in joints if j.find("child").get("link") == names.base_frame(arm))
    keep, stack = [], [names.base_frame(arm)]
    while stack:
        link = stack.pop()
        keep.append(links[link])
        for joint in children.get(link, []):
            keep.append(joint)
            stack.append(joint.find("child").get("link"))
    for mesh in (m for e in keep for m in e.iter("mesh")):
        filename = mesh.get("filename", "")
        if filename and "://" not in filename:
            mesh.set("filename", "file://" + str(repo / "urdf" / filename))
    return keep, mount


def robot_description(repo: str | Path | None = None, *, arms, hardware: str | None = None,
                      registrations: dict | None = None, ros2_control: dict | None = None) -> str:
    """URDF XML text rooted at `world`, one arm subtree per entry of `arms`, each from its model's description
    (config/arm-models `urdf`: urdf/xarm7.urdf).

    registrations: {arm: path to arm-registration-<arm>-current.json, or a 4x4 world_from_arm_base}.
        An arm without one hangs at its nominal URDF mount (world = the URDF root); the
        launch allows that only when the page is not camera-tracked constellation (or the arm not real).
    hardware: None (kinematics only) | "mock" | "fake" | "real" | "sim" -> <ros2_control> per arm via xacro.
    ros2_control: the effective stack.yaml dict (launch overrides applied, plus "flight_path") that
        hardware_params() reads; None = the checkout's stack.yaml.
    """
    root = repo_root(repo)
    out = ET.Element("robot", {"name": "tatbot"})
    sources: dict[Path, ET.Element] = {}   # each arm model's description (its urdf), parsed once
    ET.SubElement(out, "link", {"name": names.WORLD})
    for arm in arms:
        path = root / arm_model.for_arm(arm, root).urdf
        if path not in sources:   # with the tool fitted here: the committed block, or the ROS owner's cartridge's
            sources[path] = ET.fromstring(tool_urdf.rendered(root, path))
            known = {m.get("name") for m in out.findall("material")}
            for material in sources[path].findall("material"):   # the arm links reference the file's materials
                if material.get("name") not in known:
                    out.insert(len(out.findall("material")), material)
        elements, mount = _arm_subtree(sources[path], arm, root)
        value = (registrations or {}).get(arm)
        if value is not None:
            matrix = registration(value) if isinstance(value, (str, Path)) else value
            xyz, rpy = [row[3] for row in matrix[:3]], _rpy([row[:3] for row in matrix[:3]])
        else:
            origin = mount.find("origin")
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
        joint = ET.SubElement(out, "joint", {"name": f"{arm}/world_joint", "type": "fixed"})
        ET.SubElement(joint, "origin", {"xyz": _fmt(xyz), "rpy": _fmt(rpy)})
        ET.SubElement(joint, "parent", {"link": names.WORLD})
        ET.SubElement(joint, "child", {"link": names.base_frame(arm)})
        out.extend(elements)
        parent, tip = tcp_offset(root, arm)
        ET.SubElement(out, "link", {"name": names.tcp_frame(arm)})
        joint = ET.SubElement(out, "joint", {"name": f"{arm}/tcp_joint", "type": "fixed"})
        ET.SubElement(joint, "origin", {"xyz": _fmt(tip), "rpy": "0 0 0"})
        ET.SubElement(joint, "parent", {"link": parent})
        ET.SubElement(joint, "child", {"link": names.tcp_frame(arm)})
    text = ET.tostring(out, encoding="unicode")
    if hardware is None:
        return text
    return _with_ros2_control(text, root, arms, hardware, ros2_control)


def load_stack(repo: str | Path | None = None, path: str | Path | None = None) -> dict:
    """stack.yaml as a dict: `path`, else the checkout's ros/tatbot_bringup/config/stack.yaml."""
    import yaml

    path = Path(path).expanduser() if path else repo_root(repo) / STACK_YAML
    return yaml.safe_load(path.read_text())


def drawing_arm(repo: str | Path | None = None) -> str:
    """The arm that draws, which a command that names no arm drives: the first of stack.yaml `arms`."""
    return load_stack(repo)["arms"][0]


def _flatten(tree: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{prefix}{key}_"))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def _param_text(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return ",".join(_param_text(v) for v in value)
    if isinstance(value, float):
        return repr(value)
    return "" if value is None else str(value)


def same_machine(root: str | Path | None, tool_a: str | None, tool_b: str | None) -> bool:
    """Two tools are one machine body (config/tools/<id>.yaml `body`): cartridges swapped in one mount, which share
    its palm and its station touch."""
    import yaml

    if tool_a == tool_b:
        return bool(tool_a)
    bodies = []
    for tool in (tool_a, tool_b):
        path = repo_root(root) / "config" / "tools" / f"{tool}.yaml"
        bodies.append((yaml.safe_load(path.read_text()) or {}).get("body") if tool and path.is_file() else None)
    return bool(bodies[0]) and bodies[0] == bodies[1]


def hardware_params(repo: str | Path | None, arm: str, stack: dict, hardware: str) -> dict[str, str]:
    """The `<param>`s of one arm's `<ros2_control>` system (README "ros2_control"). mock takes none.

    The xArm address comes from the selected profile, the payload from the fitted workspace,
    and rest pose, command delay and collision sensitivity from the arm model.
    """
    if hardware == "mock":
        return {}
    if hardware not in ("fake", "real", "sim"):
        raise ValueError(f"hardware {hardware!r}: mock | fake | real | sim")
    sim = stack.get("sim") or {}
    if hardware == "sim" and not sim.get("endpoint"):
        raise ValueError("hardware sim needs the sim server's address: stack.yaml sim.endpoint (tcp://host:port)")
    root = repo_root(repo)
    arm_cfg = json.loads((root / "config" / "arms.json").read_text())["arms"][arm]
    model = arm_model.for_arm(arm, root)
    ip = _arm_address(root, arm, arm_cfg, stack) if hardware == "real" else ""   # fake and sim are handed none
    joints = model.joint_names(arm)
    estop, rt, probe = stack["estop"], stack["rt"], stack.get("probe") or {}
    params = {
        "arm": arm,
        "sdk": hardware,
        "ip": ip,
        "estop_source": estop["source"],
        "estop_device": estop["serial_device"],
        "estop_timeout_s": estop["udp_timeout_s" if estop["source"] == "udp" else "serial_timeout_s"],
        "estop_udp_port": estop["udp_port"],
        "estop_relay_addr": estop["relay_addr"],
        "estop_debounce_frames": estop["debounce_frames"],
        "probe_enabled": bool(probe.get("enabled", False)),
        "probe_udp_port": probe.get("udp_port", 7641),
        "probe_timeout_s": probe.get("timeout_s", 0.2),
        "probe_relay_addr": probe.get("relay_addr", ""),
        "rt_priority": rt["priority"],
        "rt_cpus": rt["cpus"],
        "base_frame": names.base_frame(arm),
        "tcp_frame": names.tcp_frame(arm),
        "joints": " ".join(joints),
        "command_delay_s": model.command_delay_s,
        **_flatten(stack["safety"]),
        **_xarm_params(root, arm_cfg, model),
        "flight_path": stack.get("flight_path", ""),
    }
    if hardware == "fake" and model.fake_plant is not None:   # the arm model's fake response (the xArm's delay)
        params.update(fake_delay_s=model.fake_plant.delay_s, fake_lag_s=model.fake_plant.lag_s)
    fake = stack.get("fake") or {}
    if hardware == "fake" and fake.get("page"):   # the fake paper where page.source fixed puts this arm's page
        params["fake_page_z"] = float(stack["page"]["fixed"][arm]["xyz"][2])
        if fake.get("page_stiffness_n_m"):
            params["fake_page_stiffness_n_m"] = float(fake["page_stiffness_n_m"])
        if fake.get("page_sinks_m_s"):   # a job's: from this unix time on
            params.update(fake_page_sinks_m_s=float(fake["page_sinks_m_s"]), fake_page_sinks_from=float(fake["page_sinks_from"]))
        if "friction_nm" in fake:   # another arm's than the xArm's own (tatbot_hardware backend.hpp): 0 for none
            params.update(fake_friction_nm=float(fake["friction_nm"]), fake_friction_rad_s=float(fake.get("friction_rad_s", 0.0)))
    if hardware == "sim":
        params.update(sim_endpoint=str(sim["endpoint"]), sim_keepalive_s=float(sim.get("keepalive_s", 0.1)),
                      sim_reply_timeout_s=float(sim.get("reply_timeout_s", 30.0)))
    text = {key: _param_text(value) for key, value in params.items()}
    bad = [f"{k}={v}" for k, v in text.items() if ";" in v or "=" in v]
    if bad:
        raise ValueError(f"hardware parameter values may not hold ';' or '=': {bad}")
    return text


def _arm_address(root: Path, arm: str, arm_cfg: dict, stack: dict) -> str:
    """A real arm's controller address, from config/profiles/<profile>.json `driver.<arms.json profile_ip_field>`."""
    profile = root / "config" / "profiles" / f"{stack['profile']}.json"
    ip = json.loads(profile.read_text())["driver"].get(arm_cfg["profile_ip_field"], "") if profile.is_file() else ""
    if not ip:
        raise ValueError(f"no address for the {arm} arm: {profile} driver.{arm_cfg['profile_ip_field']}")
    return ip


def tool_payload(root: Path, tool_id: str | None) -> dict:
    """A tool's own `payload:` ({mass_kg, com_m}: the whole load on the flange with it fitted), or {} when its
    datasheet declares none. The Lutin's cartridges declare none and share the arm section's; a tool in another
    mount (the removal wand in its clamshell) is another load."""
    if not tool_id:
        return {}
    payload = tool_spec.load_tool(tool_id, root).raw.get("payload") or {}
    if not payload:
        return {}
    com = payload.get("com_m")
    if not (isinstance(payload.get("mass_kg"), (int, float)) and 0.0 < payload["mass_kg"] < 5.0
            and isinstance(com, list) and len(com) == 3 and all(isinstance(v, (int, float)) for v in com)):
        raise ValueError(f"config/tools/{tool_id}.yaml: payload needs mass_kg (0-5 kg) and com_m as three metres")
    return payload


TOOL_KIND_COLLISION_SENSITIVITY = {
    "ultrasound_probe": 1,   # firm skin press + RCM fanning without false C31 trips (1 = least sensitive active level)
    "marker": 2,             # firmer than tattooing, closer to tattooing (3) than ultrasound (1)
}


def tool_collision_sensitivity(root: Path, tool_id: str | None, default: int | None) -> int | None:
    """Resolve xArm collision sensitivity (1-5, never 0): datasheet override -> tool kind -> arm model default."""
    if not tool_id:
        return default
    spec = tool_spec.load_tool(tool_id, root)
    override = spec.raw.get("collision_sensitivity")
    if override is not None:
        if isinstance(override, bool) or not isinstance(override, int) or not 1 <= override <= 5:
            raise ValueError(f"config/tools/{tool_id}.yaml: collision_sensitivity must be an integer in 1..5")
        return override
    if spec.kind in TOOL_KIND_COLLISION_SENSITIVITY:
        return TOOL_KIND_COLLISION_SENSITIVITY[spec.kind]
    return default


def _xarm_params(root: Path, arm_cfg: dict, model) -> dict:
    """An xArm's own parameters: its model's rest as the staged pose, the load on its flange (the fitted tool's own
    `payload:`, else config/workspace.yaml `<arm>.payload`: the end effector and tool; empty keeps the controller's)
    and its collision sensitivity (tool override/kind, else the arm model's)."""
    side = tool_spec.read_workspace(root).get(arm_cfg["workspace_section"]) or {}
    tool_id = side.get("tool_id")
    payload = tool_payload(root, tool_id) or side.get("payload") or {}
    sensitivity = tool_collision_sensitivity(root, tool_id, model.collision_sensitivity)
    return {
        "staged_positions": list(model.rest),
        "payload_mass_kg": float(payload["mass_kg"]) if payload else "",
        "payload_com_m": [float(v) for v in payload["com_m"]] if payload else "",
        "collision_sensitivity": "" if sensitivity is None else sensitivity,
    }


def rest_positions(repo: str | Path | None, arm: str) -> list[float]:
    """The arm model’s rest pose, in controller order."""
    return list(arm_model.for_arm(arm, repo_root(repo)).rest)


def ros2_control_xml(repo: str | Path | None, arm: str, hardware: str, stack: dict) -> str:
    """One arm's `<ros2_control>` element, rendered from urdf/ros2_control.xacro by the xacro module."""
    import xacro

    initial = rest_positions(repo, arm) if hardware == "mock" else ()   # GenericSystem starts where the real arm rests
    mappings = {
        "arm": arm,
        "hardware": hardware,
        "joints": " ".join(names.joint_names(arm)),
        "initial": " ".join(repr(float(v)) for v in initial),
        "safety_states": " ".join(names.SAFETY_STATE_INTERFACES),
        "safety_commands": " ".join(names.SAFETY_COMMAND_INTERFACES),
        "params": ";".join(f"{k}={v}" for k, v in hardware_params(repo, arm, stack, hardware).items()),
    }
    doc = xacro.process_file(str(repo_root(repo) / XACRO), mappings=mappings)
    return doc.getElementsByTagName("ros2_control")[0].toxml()


def _with_ros2_control(urdf: str, repo, arms, hardware: str, stack: dict | None) -> str:
    """Append one <ros2_control> system per arm."""
    stack = stack if stack is not None else load_stack(repo)
    robot = ET.fromstring(urdf)
    for arm in arms:
        robot.append(ET.fromstring(ros2_control_xml(repo, arm, hardware, stack)))
    return ET.tostring(robot, encoding="unicode")
