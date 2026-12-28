"""The xArm's four-port end-effector hub (cad/xarm-ee-hub-v1): what each port carries and where a module's parts sit.

The hub and the modules that stay on it (a camera module per wrist D405, the light module) are the arm's
(scripts/gen_arm_urdf.py builds them into `xarm/end_effector`). The tool port carries the fitted tool's own module,
which its datasheet names (`hub_module:`): the V8 marker flexure for the markers, the ultrasound probe module for the
probe. That module goes into the tool's block (scripts/lib/tool_urdf.py), so a `tatbot ros cartridge fit` swaps it
with the tool and no commit does.

Each part's mesh is built on one port (urdf/meshes/ee/xarm-ee-hub-v1/provenance.json) in R7's CAD frame, in mm:
CAD X, Y, Z are link 7's X, -Z, Y about the flange centre. A part goes onto another port turned about the tool axis
by the ports' link 7 azimuths apart.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HUB = Path("meshes") / "ee" / "xarm-ee-hub-v1"   # relative to urdf/
LINK7_FROM_CAD = ((1, 0, 0), (0, 0, 1), (0, -1, 0))   # rows: CAD X, Y, Z -> link 7 X, -Z, Y about the flange centre
PORT_AZIMUTH_DEG = {"+x": 0.0, "+y": 90.0, "-x": 180.0, "-y": 270.0}   # each port about the tool, from +x toward +y
# What each port carries, as the owner fitted it: a camera module per wrist D405 (by its vision.toml name, its frames'
# prefix) and the light module since 2026-12-18, and the fitted tool's module on +x. The wrist cameras place the
# probe module there (2026-12-19): wrist_1 on +y sees its plate, wrist_2 on -y the probe's back face, a half turn
# from the -x port it was drawn on. Moving a module is an edit here, then a regeneration and its camera's and tags'
# measurements again.
FITTED = {"+x": "tool", "+y": "realsense1", "-x": "light", "-y": "realsense2"}
TOOL_PORT = next(port for port, fitted in FITTED.items() if fitted == "tool")
MODULE_PARTS = {"marker": ("v8-frame", "v8-jaw"), "probe": ("probe-module", "probe-jaw"),
                "light": ("light-module", "rgb62", "rgb62-face"), "camera": ("camera-module",)}
TOOL_MODULES = ("marker", "probe")   # the modules a datasheet's `hub_module:` may name
# The stickers on a module (its target in config/fiducials.json): tag id -> its centre (mm), the way its face looks and
# the way its pattern's top points, in link 7 with the module on the port it was built on. The centres and faces are
# the CAD's (cad/xarm-ultrasound-mount-v2, "The tags"); which tag sits where and which way up is how the wrist and
# overhead cameras read the fitted module (2026-12-22). The marker holder's one tag has no measured place.
MODULE_TAGS = {"probe": {
    253: ((-65.28, 0.0, 28.10), (-0.90631, 0.0, -0.42262), (0.0, -1.0, 0.0)),    # the wedge by the hub
    252: ((-65.28, 0.0, 128.01), (-0.90631, 0.0, -0.42262), (0.0, -1.0, 0.0)),   # the wedge by the skin
    267: ((-49.27, -20.0, 128.38), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),           # the plate, by the skin
    268: ((20.54, -20.0, 105.62), (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0)),           # the plate, by the hub
}}
# How far a sticker's visual stands out of its tag frame, which is where the cameras measured it: up to 0.5 mm inside
# the part it is stuck on. This clears every one.
TAG_LIFT_M = 0.0008
MESH_SCALE = "0.001 0.001 0.001"
PRINT_RGBA = "0.2 0.2 0.22 1"       # the hub and its modules, printed in black PETG-CF
LAMP_RGBA = "0.08 0.08 0.09 1"      # the RGB62 chassis
LAMP_FACE_RGBA = "0.96 0.97 0.99 1" # the RGB62 light-emitting diffuser face


def built(repo: Path = REPO) -> dict:
    """The hub's parts as built (urdf/meshes/ee/xarm-ee-hub-v1/provenance.json)."""
    return json.loads((Path(repo) / "urdf" / HUB / "provenance.json").read_text())


def turn_deg(part: dict, port: str) -> float:
    """How far about the tool axis a part built on its port turns to sit on `port`, in degrees of link 7 azimuth."""
    return PORT_AZIMUTH_DEG[port] - PORT_AZIMUTH_DEG[part["built_on"]]


def tool_module_parts(module: str, repo: Path = REPO) -> list[tuple[str, Path, tuple[float, float, float]]]:
    """(name, mesh relative to urdf/, its URDF rpy in link 7) for each part of a tool's module on the tool port. A
    part's frame is LINK7_FROM_CAD (a quarter turn about x) and then its turn about link 7's z, at the flange centre."""
    if module not in TOOL_MODULES:
        raise ValueError(f"hub_module {module!r} is none of the tool port's modules {', '.join(TOOL_MODULES)}")
    parts = built(repo)["parts"]
    return [(f"{name}{TOOL_PORT}", HUB / parts[name]["file"],
             (-math.pi / 2, 0.0, math.radians(turn_deg(parts[name], TOOL_PORT))))
            for name in MODULE_PARTS[module]]


def tool_port_turn_deg(repo: Path = REPO) -> float:
    """How far about the tool axis the tool port stands from the port its modules were built on (R7's pen port)."""
    return turn_deg(built(repo)["parts"][MODULE_PARTS["probe"][0]], TOOL_PORT)


def module_tags(module: str, repo: Path = REPO) -> list[tuple[int, str, tuple[float, float, float],
                                                              tuple[float, float, float]]]:
    """(tag id, its quad's mesh relative to urdf/, xyz in metres, rpy) in link 7 for each sticker on a tool's module
    on the tool port, TAG_LIFT_M out of its face. None for a module whose tags have no measured place."""
    tags = MODULE_TAGS.get(module, {})
    if not tags:
        return []
    fiducials = Path(repo) / "config" / "fiducials.json"
    if not fiducials.is_file():
        return []
    edge_mm = json.loads(fiducials.read_text())["targets"][module]["edge_m"] * 1000
    turn = math.radians(tool_port_turn_deg(repo))
    out = []
    for tag, (centre, z, y) in tags.items():
        x = (y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0])
        pitch = math.asin(max(-1.0, min(1.0, -x[2])))
        if abs(x[2]) < 1 - 1e-9:
            roll, yaw = math.atan2(y[2], z[2]), math.atan2(x[1], x[0])
        else:   # the pattern's x along the tool: roll and yaw are one turn
            roll, yaw = 0.0, math.atan2(-y[0], y[1])
        px, py, pz = (c / 1000 + TAG_LIFT_M * n for c, n in zip(centre, z, strict=True))
        xyz = (px * math.cos(turn) - py * math.sin(turn), px * math.sin(turn) + py * math.cos(turn), pz)
        out.append((tag, f"meshes/tags/36h11_{tag:03d}_{edge_mm:g}mm/tag.glb", xyz, (roll, pitch, yaw + turn)))
    return out
