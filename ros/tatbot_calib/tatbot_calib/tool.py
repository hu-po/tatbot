"""Check the fitted tool's contact model (`calib run` checks it before the opening station fix and wake).

The tool is the arm's fitted tool (`tatbot ros cartridge fit`, over config/workspace.yaml's `<arm>.tool_id`), whose
tip the stack's tcp is built from.
It is never a default. A stated tool must be that one: the stack plans every touch through the fitted tool's tip,
so calibrating another tool against it would plan with the wrong tip, tens of millimetres off between two tools.
Its datasheet must declare the contact model the touches are planned for (`calibration.face_kind`): a tool
without one is refused (exit 3) before anything moves.
"""
from __future__ import annotations

import sys
from pathlib import Path

from tatbot_calib import convex_lens, flat_lens, halo


class ToolRefusedError(RuntimeError):
    """The calibration must not start with this tool: a gate refusal (the CLI's exit 3)."""


def fitted_tool(repo: Path, arm: str, stated: str | None = None):
    """(the fitted tool's datasheet, its contact model: Halo, ConvexLens or FlatLens) for `arm`, or ToolRefusedError."""
    from tatbot_description import repo_root

    lib = str(repo_root(None) / "scripts" / "lib")
    if lib not in sys.path:
        sys.path.insert(0, lib)
    import tool_spec

    tool_id = tool_spec.active_tool_id(repo, arm)
    if not tool_id:
        raise ToolRefusedError(f"no tool is fitted on the {arm} arm: `tatbot ros cartridge fit <tool>`")
    if stated and stated != tool_id:
        raise ToolRefusedError(f"{stated!r} is stated, but {tool_id!r} is fitted on the {arm} arm and the stack plans "
                               "every touch through that tool's tip. For another cartridge: `tatbot ros cartridge fit "
                               f"{stated}`, then calibrate again")
    tool = tool_spec.load_tool(tool_id, repo)
    cal = tool.raw.get("calibration") or {}
    try:
        if cal.get("face_kind") == "convex_lens":
            return tool, convex_lens.ConvexLens.from_datasheet(cal, tool.profile)
        if cal.get("face_kind") == "flat_lens":
            return tool, flat_lens.FlatLens.from_datasheet(cal, tool.profile)
        return tool, halo.Halo.from_datasheet(cal, tool.profile)
    except ValueError as error:
        raise ToolRefusedError(f"{tool_id}: {error}: its datasheet declares no contact model for the station "
                               "probe, so no touch can be planned for it") from None


def rig_profile(repo: Path, arm: str, tool) -> dict:
    """Resolve the contact path on the executor, before registration can move the arm."""
    import xml.etree.ElementTree as ET

    import wrist_cameras
    from tatbot_motion import station

    urdf, palette = station.palette_files(repo)
    links = {link.get("name") for link in ET.parse(urdf).getroot().iter("link")}
    station.palette_from_tag(urdf, require_confirmed=True)
    station.ball_in_palette(urdf)
    caps = station.inkcap_rims(urdf, palette)
    if {link for link in links if link.startswith("inkcap_")} != {name for name, _, _ in caps}:
        raise ToolRefusedError("palette ink-cap frames and configured slots disagree")
    profile = tool.raw["calibration"]["accuracy_profile"]
    modes = {("rotary_pen", "needle-tube"): "tube", ("ultrasound_probe", "convex-lens"): "lens",
             ("ultrasound_probe", "flat-lens"): "lens",
             ("marker", "felt-marker"): "optical", ("marker", "paint-stick"): "optical"}
    mode = modes.get((tool.kind, profile))
    if not mode:
        raise ToolRefusedError(f"{tool.tool_id}: unsupported rig calibration profile {profile}")
    if mode == "tube" and (not caps or "palette_camera" not in links):
        raise ToolRefusedError(f"{tool.tool_id} requires the ink-cap palette with its camera")
    cameras = [c["role"] for c in wrist_cameras.mounted_for_arm(repo, arm)]
    if not cameras:
        raise ToolRefusedError(f"no wrist cameras mounted on {arm}")
    return {"tool": tool.tool_id, "mode": mode, "profile": profile, "caps": len(caps), "cameras": cameras}
