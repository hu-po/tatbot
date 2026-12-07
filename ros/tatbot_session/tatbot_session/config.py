"""The stack configuration the orchestrator reads: the effective stack.yaml, the page of the print it
names, the fitted tool and its datasheet, and the run-log module. Pure Python (pyyaml); the share-dir
lookup is the only ROS touch.
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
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


_MAGNUM_ID_RE = re.compile(r"(?:^|[-_])\d+(?:m\d*|cm|rm|f)(?:[-_]|$)")
_MAGNUM_CARTRIDGE_RE = re.compile(r"\b\d+(?:m\d*|cm|rm|f)\b")
_ROUND_ID_RE = re.compile(r"(?:^|[-_])\d+r[ls](?:[-_]|$)")
_ROUND_CARTRIDGE_RE = re.compile(r"\b\d+r[ls]\b")
_ROUND_NON_NEEDLE_KINDS = frozenset({"laser", "ballpoint", "marker"})


def _sim2_tool_grouping(repo: Path, tool_id: str) -> str | None:
    """The needle `grouping` (`round`, `magnum`, ...) that `config/sim2/tools/<tool_id>.yaml` declares.

    None when the tool has no sim2 file or the file names no grouping. The file is read with
    `tool_spec.parse_simple_yaml`, as the simulator reads it; PyYAML rejects these files. A file
    that exists but cannot be read or parsed returns "unreadable", which no caller treats as round."""
    path = Path(repo) / "config" / "sim2" / "tools" / f"{tool_id}.yaml"
    if not path.is_file():
        return None
    capture._lib(Path(repo))
    from tool_spec import parse_simple_yaml

    try:
        doc = parse_simple_yaml(path.read_text())
    except (OSError, ValueError):
        return "unreadable"
    if doc.get("grouping") is None:
        return None
    return str(doc["grouping"]).strip().lower()


def is_round_tool(repo: Path, tool_id: str | None) -> bool:
    """True only when `tool_id` names a rotationally symmetric ("round") tool about its axis.

    Fails closed (False) when `tool_id` is empty/unknown, when `config/sim2/tools/<tool_id>.yaml`
    declares a non-round grouping (e.g. `magnum`) or cannot be parsed, when the datasheet kind is
    non-round (e.g. `ipl_handpiece`, `ultrasound_probe`), or when a `rotary_pen` cartridge is a
    magnum / flat row or lacks positive round-grouping evidence."""
    tid = str(tool_id or "").strip()
    if not tid:
        return False
    grouping = _sim2_tool_grouping(Path(repo), tid)
    if grouping is not None and grouping != "round":
        return False
    try:
        spec = tool_datasheet(Path(repo), tid)
    except (OSError, KeyError, ValueError):
        return False
    raw = getattr(spec, "raw", None)
    raw = raw if isinstance(raw, dict) else {}
    if raw.get("round_about_axis") is not None:
        return bool(raw["round_about_axis"])
    kind = str(getattr(spec, "kind", None) or raw.get("kind") or "").strip().lower()
    if kind in _ROUND_NON_NEEDLE_KINDS:
        return True
    if kind != "rotary_pen":
        return False
    tid_l = tid.lower()
    cart = str(raw.get("cartridge") or "").strip().lower()
    if ("magnum" in cart or "flat" in cart or "chisel" in cart
            or _MAGNUM_ID_RE.search(tid_l) or _MAGNUM_CARTRIDGE_RE.search(cart)):
        return False
    return (grouping == "round" or "round" in cart
            or bool(_ROUND_ID_RE.search(tid_l)) or bool(_ROUND_CARTRIDGE_RE.search(cart)))


def file_sha256(path) -> str | None:
    try:
        return hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest()
    except OSError:
        return None


def revision(repo: Path) -> dict | None:
    """The deployed build: $TATBOT_REPO/REVISION (`tatbot ros deploy`: the sha, then `dirty=0|1`)."""
    try:
        lines = (Path(repo) / "REVISION").read_text().split()
    except OSError:
        return None
    return {"sha": lines[0] if lines else "", "dirty": "dirty=1" in lines}


def print_page(repo: Path, page: dict, root=None) -> dict:
    """stack.yaml's `page` with the geometry of the print it names: size_m and clear_m from the reference installed
    for page.pattern_id (scripts/lib/stencil_reference.installed_page), so a print of any size is drawn on as it
    was generated. Without one, stack.yaml's size_m and clear_m stand (the nominal page of a mock or a fixed bench
    page). `geometry` says which."""
    if page.get("source") == "constellation" or not page.get("pattern_id"):
        return {**page, "geometry": "stack.yaml"}
    capture._lib(Path(repo))
    import stencil_reference

    found = stencil_reference.installed_page(str(page.get("pattern_id") or ""), root)
    if found is None:
        return {**page, "geometry": "stack.yaml"}
    return {**page, "size_m": found["size_m"], "clear_m": found["clear_m"], "geometry": f"print {found['pattern_id']}"}


def page_trim(path: str | None) -> dict | None:
    """page.trim from the stack.yaml the launch was given (`config_path` in the effective one), read again
    at every goal so a trim stored there and deployed applies without a restart. None when unreadable."""
    if not path:
        return None
    try:
        return dict((yaml.safe_load(Path(path).expanduser().read_text()).get("page") or {}).get("trim") or {})
    except (OSError, AttributeError, yaml.YAMLError):
        return None


def runlog(repo: Path):
    """$TATBOT_REPO/scripts/lib/tatbot_runlog.py, imported by path (stdlib only by design)."""
    path = Path(repo) / "scripts" / "lib" / "tatbot_runlog.py"
    spec = importlib.util.spec_from_file_location("tatbot_runlog", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
