"""What calibration reads of the stack: the effective stack.yaml, the fitted tool and its datasheet. Pure Python
(pyyaml); the share-dir lookup is the only ROS touch."""
from __future__ import annotations

from pathlib import Path

import yaml

from tatbot_bridge import capture, stack


def stack_path(path: str | None = None) -> Path:
    return stack.stack_path(path, fallback=False)


def load_stack(path: str | None = None) -> dict:
    """The effective stack.yaml: the path stack.launch.py wrote into the ros-stack run (launch
    arguments applied), or the installed default."""
    return yaml.safe_load(stack_path(path).read_text())


def workspace_arm(repo: Path, arm: str) -> dict:
    """One arm's config/workspace.yaml section as the ROS owner fits it: its fitted cartridge and that cartridge's tip
    (scripts/lib/cartridge_fit.py) over git's. Read, never written."""
    capture._lib(Path(repo))
    import tool_spec

    return tool_spec.read_workspace(repo)[arm]


def fitted_tool(repo: Path, arm: str) -> str:
    return str(workspace_arm(repo, arm).get("tool_id") or "")


def tool_datasheet(repo: Path, tool_id: str, arm: str | None = None):
    """config/tools/<tool_id>.yaml as scripts/lib/tool_spec loads and validates it (a ToolSpec), overlaid with
    any optically measured `needle_reach_mm` in cartridge-<arm>.json."""
    capture._lib(Path(repo))
    import cartridge_fit
    import tool_spec

    spec = tool_spec.load_tool(tool_id, repo)
    measured = cartridge_fit.measured_needle_reach_mm(repo, arm or "xarm", tool_id)
    if measured is not None and isinstance(spec.raw, dict):
        spec.raw["needle_reach_mm"] = measured
        spec.raw["_measured_needle_reach_mm"] = measured
    return spec
