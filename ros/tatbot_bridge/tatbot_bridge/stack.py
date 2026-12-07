"""stack.yaml, the tatbot bus endpoint and the adopted registrations, for the bridge and the Rerun
bridge. No ROS import: `ament_index_python` is used only when it is importable."""
from __future__ import annotations

import sys
from pathlib import Path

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


def page_chooser(stack: dict, registrations: dict, pattern_id: str = ""):
    """Start at this print's newest touch or sheet choice across the registered arms."""
    from tatbot_bridge import page

    pattern_id = pattern_id or stack["page"].get("pattern_id", "")
    files = [(arm, matrix, live, chosen) for arm, matrix in registrations.items() if matrix is not None
             for live, chosen in ((touched_path(arm), False), (chosen_path(arm), True))]
    other_print, found = False, []
    for arm, matrix, live, chosen in files:
        own = print_path(live, pattern_id)
        for path in (live, own) if own else (live,):
            record = page.read_place(path)
            if record is None or record.arm not in ("", arm):
                continue
            if pattern_id and record.pattern_id != pattern_id:
                other_print = other_print or path == live   # a record of no known print counts as another's
            elif (place := record.place(matrix)) is not None:
                found.append(((record.mtime_ns, chosen, path != live), place))
    if pattern_id and not found:
        other_print = other_print or any(_keeps_another_print(live, arm, pattern_id) for arm, _, live, _ in files)
    (_, chosen, _), place = max(found, key=lambda item: item[0], default=((0, False, False), None))
    return page.PageChooser(stack["page"]["copies"], place=place, chosen=chosen, other_print=other_print)


def _keeps_another_print(live, arm: str, pattern_id: str) -> bool:
    from tatbot_bridge.page import read_place

    for path in live.parent.glob(f"{live.stem}-*{live.suffix}"):
        record = read_place(path)
        if record and record.arm in ("", arm) and record.pattern_id != pattern_id \
                and path == print_path(live, record.pattern_id):
            return True
    return False


def keep_places(arms) -> list[str]:
    """Keep whole touch and choice records under their print IDs. Return any write failures."""
    import os

    from tatbot_bridge.page import read_place

    failed = []
    for path in (p for arm in arms for p in (touched_path(arm), chosen_path(arm))):
        record = read_place(path)
        kept = print_path(path, record.pattern_id) if record else None
        if kept is None:
            continue
        part = kept.with_name(kept.name + ".part")
        try:
            previous = read_place(kept)
            if previous and previous.pattern_id == record.pattern_id and previous.mtime_ns >= record.mtime_ns:
                continue
            part.write_bytes(record.data)
            os.utime(part, ns=(record.mtime_ns, record.mtime_ns))
            os.replace(part, kept)
        except OSError as error:
            failed.append(f"{path.name}: {error}")
    return failed


def print_path(path, pattern_id: str):
    """One print's own copy of a record of the page's place (keep_places); None for an id no file can be named by."""
    import re

    return path.with_name(f"{path.stem}-{pattern_id}{path.suffix}") if re.fullmatch(r"[A-Za-z0-9_-]+", pattern_id) else None


def touched_path(arm: str):
    """The session's record of where the last accepted touches found the page in <arm>'s base."""
    return log_root() / f"page-touched-{arm}.json"


def chosen_path(arm: str):
    """The bridge's record of the sheet last chosen as the page in <arm>'s base."""
    return log_root() / f"page-chosen-{arm}.json"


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

