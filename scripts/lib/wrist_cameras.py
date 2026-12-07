"""Resolve physical wrist cameras from the vision registry without opening devices."""
from __future__ import annotations

import re
from pathlib import Path

import tomllib
from tatbot_cli import arms as arm_registry
from tatbot_cli import nodes

REPO = Path(__file__).resolve().parents[2]


def capture_roles(repo: Path, config: Path | None = None) -> dict[str, tuple[str, ...]]:
    """Configured wrist roles, including arms with no mounted wrist view."""
    result = {arm: [] for arm in arm_registry.load(repo)}
    for camera in registry(repo, config):
        if camera.get('arm') is not None:
            result[camera['arm']].append(camera['role'])
    return {arm: tuple(roles) for arm, roles in result.items()}


def capture_arm(roles, *, repo: Path = REPO, config: Path | None = None) -> str:
    """The one physical arm a capture's declared roles belong to."""
    roles = list(roles)
    owners = {role: arm for arm, views in capture_roles(repo, config).items() for role in views}
    if not roles or len(set(roles)) != len(roles) or any(role not in owners for role in roles):
        raise ValueError('invalid capture camera roles')
    mounted = {owners[role] for role in roles}
    if len(mounted) != 1:
        raise ValueError("invalid capture camera roles: one arm's wrist cameras only")
    return mounted.pop()


def arm_urdf(repo: Path, arm: str) -> Path:
    """The URDF that carries the arm's chain and its cameras: its model's (config/arm-models)."""
    import arm_model

    return Path(repo) / arm_model.for_arm(arm, repo).urdf


def wrist_joint(repo: Path, arm: str) -> str:
    """The model’s last revolute joint, which carries the fixed camera chain."""
    import arm_model

    model = arm_model.for_arm(arm, repo)
    return f'{arm_registry.load(repo)[arm].urdf_prefix}/{model.joints[model.arm[-1]].name}'


def registry_path(repo: Path) -> Path:
    """The deployment's vision registry, or the checked-in example when the
    checkout has none: vision.toml is the rig's profile and stays out of the
    public export, whose copy of this module must still resolve the stock
    wrist cameras.
    The example names no real device (serial 000000000000), so nothing that
    opens a camera can mistake it for the rig."""
    path = repo / "rust/visiond/config/vision.toml"
    return path if path.is_file() else repo / "rust/visiond/config/vision.example.toml"


def registry(repo: Path, config: Path | None = None) -> list[dict]:
    path = config or registry_path(repo)
    cameras = tomllib.loads(path.read_text()).get("cameras", {}).get("realsense", [])
    selected = [c for c in cameras if c.get("group") == "d405"]
    configured = arm_registry.load(repo)
    for field in ("name", "serial", "role"):
        values = [c.get(field) for c in selected]
        if (any(not isinstance(v, str) or not v for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"D405 registry requires distinct nonempty {field} values")
    for camera in selected:
        for field in ("name", "role", "owner_role"):
            value = camera.get(field)
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
                raise ValueError(f"{camera['name']}: missing or invalid {field}")
        if camera.get("arm") is not None and camera["arm"] not in configured:
            raise ValueError(f"{camera['name']}: camera arm is not configured")
    return selected


def mounted_for_arm(repo: Path, arm: str, config: Path | None = None) -> list[dict]:
    """The selected configured arm's physical wrist cameras, possibly none.

    A missing mount is an acquisition capability deficit for a caller that
    needs wrist depth; it does not make the arm ID itself invalid.
    """
    if arm not in arm_registry.load(repo):
        raise ValueError(f"physical camera arm {arm!r} is not configured")
    cameras = registry(repo, config)
    if any(camera.get('arm') is None for camera in cameras):
        raise ValueError('D405 physical-arm assignment is incomplete; identify the moved camera before recording')
    return [camera for camera in cameras if camera['arm'] == arm]


def owner(camera: dict, mapping: dict) -> str:
    owners = nodes.nodes_with(mapping, camera["owner_role"])
    if len(owners) != 1:
        raise ValueError(f"{camera['name']}: capture role {camera['owner_role']} needs exactly one owner")
    return owners[0]


def owned_names(repo: Path, node: str, config: Path | None = None) -> list[str]:
    """Select only this capture host's devices; no first-node or first-camera fallback."""
    mapping = nodes.load(repo)
    selected = [c["name"] for c in registry(repo, config) if owner(c, mapping) == node]
    if not selected:
        raise ValueError("this node owns no manifested D405 cameras")
    return selected


def for_arm(repo: Path, arm: str, node: str, config: Path | None = None) -> list[dict]:
    selected = mounted_for_arm(repo, arm, config)
    if not selected:
        raise ValueError(f"no D405 camera is assigned to the {arm} arm")
    mapping = nodes.load(repo)
    for camera in selected:
        if owner(camera, mapping) != node:
            raise ValueError(f"{camera['name']}: {arm} wrist camera belongs to another capture host; "
                             "local capture cannot open it")
    return selected


def optical_frames(repo: Path, *, arm: str, stream: str, config: Path | None = None,
                   urdf: Path | None = None) -> dict[str, str]:
    """Bind each installed wrist view to its configured fixed optical frame.

    A camera on a different arm cannot be registered with this arm's joint
    readings. The original bracket supplies nominal CAD geometry; observed
    agreement, joint timing and robot-world registration remain separate.
    """
    import xml.etree.ElementTree as ET

    configured = arm_registry.load(repo)
    if arm not in configured or stream not in ('color', 'depth'):
        raise ValueError('wrist optical frame requires an explicit arm and color/depth stream')
    selected = [c for c in registry(repo, config) if c.get('arm') == arm]
    prefix = configured[arm].urdf_prefix
    key = 'optical_frame' if stream == 'color' else 'depth_optical_frame'
    if len(selected) > 1 and any(key not in c for c in selected):
        raise ValueError(f'{arm}: multiple cameras require explicit optical frames')
    tree = ET.parse(urdf or arm_urdf(repo, arm)).getroot()
    parents = {j.find('child').get('link'): j for j in tree.findall('joint')}
    wrist = wrist_joint(repo, arm)
    result = {}
    for camera in selected:
        frame = camera.get(key, f'{prefix}/realsense_{stream}_optical_frame')
        if not isinstance(frame, str) or not frame.startswith(f'{prefix}/'):
            raise ValueError(f'{camera["role"]}: optical frame belongs to another arm')
        cursor, seen = frame, set()
        while cursor in parents and parents[cursor].get('type') == 'fixed' and cursor not in seen:
            seen.add(cursor)
            cursor = parents[cursor].find('parent').get('link')
        if cursor not in parents or parents[cursor].get('name') != wrist:
            raise ValueError(f'{frame}: a wrist camera must ride its own arm behind {wrist}, on fixed joints alone')
        result[camera['role']] = frame
    if len(set(result.values())) != len(result):
        raise ValueError(f'{arm}: wrist cameras require distinct optical frames')
    return result


# Existing callers use this as a view of this checkout's registry. Operations
# that load another fixture/installation use capture_roles(repo) directly.
CAPTURE_ROLES = capture_roles(REPO)
