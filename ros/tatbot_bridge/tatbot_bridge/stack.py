"""stack.yaml, the tatbot bus endpoint and the adopted registrations, for the bridge and the Rerun
bridge. No ROS import: `ament_index_python` is used only when it is importable."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import yaml
from tatbot_description import registration_path as registration_path
from tatbot_description import repo_root


def stack_path(config: str = "", *, repo=None, fallback=True) -> Path:
    """The stack.yaml to read: the argument, else the installed share copy, else the checkout's."""
    if config:
        return Path(config).expanduser()
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("tatbot_bringup")) / "config" / "stack.yaml"
    except (ImportError, LookupError, ValueError):
        if not fallback:
            raise
        return repo_root(repo) / "ros" / "tatbot_bringup" / "config" / "stack.yaml"


def load(config: str = "", **location) -> dict:
    path = stack_path(config, **location)
    stack = yaml.safe_load(path.read_text())
    stack.setdefault("config_path", str(path.resolve()))
    return stack


def arms(value, stack: dict) -> list[str]:
    """A comma list or a list; '' or empty = stack.yaml arms."""
    if isinstance(value, str):
        value = [a.strip() for a in value.split(",") if a.strip()]
    return list(value or stack["arms"])


def _scripts_lib() -> None:
    lib = str(repo_root() / "scripts" / "lib")
    if lib not in sys.path:
        sys.path.insert(0, lib)


def fleet():
    """tatbot_cli.nodes from $TATBOT_REPO/scripts/lib (config/nodes.json is the only place addresses live)."""
    _scripts_lib()
    from tatbot_cli import nodes
    return nodes


def log_root() -> Path:
    """The run logs' root, as the session's (tatbot_runlog from $TATBOT_REPO/scripts/lib)."""
    _scripts_lib()
    import tatbot_runlog
    return Path(tatbot_runlog.log_root(tatbot_runlog.load_config()))


def bus_endpoint() -> str:
    """The tatbot bus router's rig-LAN endpoint, tcp/<lan>:7447."""
    nodes = fleet()
    return nodes.bus_endpoint(nodes.load(repo_root()), address="lan")


def string_parameters(node, keys) -> dict:
    """Declare dynamically typed ROS parameters and return their values as strings.

    Unset values become '' and lists or tuples become comma-separated strings. Callers choose the defaults.
    """
    from rcl_interfaces.msg import ParameterDescriptor

    out = {}
    for key in keys:
        value = node.declare_parameter(key, "", ParameterDescriptor(dynamic_typing=True)).value
        out[key] = ",".join(map(str, value)) if isinstance(value, (list, tuple)) else ("" if value is None else str(value))
    return out


def world_from_arm_base(stack: dict, arm: str):
    """The adopted registration's world_from_arm_base, or None when the file is absent."""
    import numpy as np
    from tatbot_description import registration

    path = registration_path(stack, arm)
    if path is None or not path.is_file():
        return None
    return np.asarray(registration(path), float)


def rigid(value) -> np.ndarray:
    """A finite rigid 4x4 matrix, or ValueError."""
    m = np.asarray(value, float)
    if (m.shape != (4, 4) or not np.isfinite(m).all() or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(m[:3, :3]), 1.0, atol=1e-6)):
        raise ValueError("pose is not a finite rigid 4x4 matrix")
    return m


def covariance(translation_sigma_m: float, rotation_sigma_rad: float) -> list[float]:
    """Row-major 6x6 (x y z rx ry rz): the sigmas squared on the diagonal; -1 when unknown."""
    cov = [0.0] * 36
    if not (math.isfinite(translation_sigma_m) and math.isfinite(rotation_sigma_rad)):
        cov[0] = -1.0
        return cov
    for i in range(3):
        cov[7 * i] = translation_sigma_m ** 2
        cov[7 * (i + 3)] = rotation_sigma_rad ** 2
    return cov


def open_bus(endpoint: str):
    """A zenoh client session on the tatbot bus; the bridge only reads it."""
    import json

    import zenoh
    config = zenoh.Config()
    settings = [("mode", "client"), ("connect/endpoints", [endpoint]), ("scouting/multicast/enabled", False),
                ("connect/timeout_ms", 3000), ("connect/exit_on_failure", False)]
    credentials = fleet().bus_credentials()   # the router admits only it once its node holds one
    if credentials:
        settings += [("transport/auth/usrpwd/user", credentials[0]), ("transport/auth/usrpwd/password", credentials[1])]
    for key, value in settings:
        config.insert_json5(key, json.dumps(value))
    return zenoh.open(config)


def body_mode(stack: dict) -> str:
    """stack.yaml page.body.mode: "log" carries the body observer's turns on the page message for the session's log,
    "shorten" also lets it end a run's wait for a still sheet (tatbot_session.body), "off" (or none)
    subscribes to nothing."""
    mode = str(((stack.get("page") or {}).get("body") or {}).get("mode", "off"))
    if mode not in ("off", "log", "shorten"):
        raise ValueError(f"page.body.mode {mode!r}: off, log or shorten")
    return mode

