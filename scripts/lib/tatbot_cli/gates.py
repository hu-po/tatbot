"""CLI checks for e-stop overrides and fitted-tool selection."""

from __future__ import annotations

import os
from pathlib import Path

# Mirror of the case patterns in scripts/lib/estop_guard.sh; test_cli.py
# parses that file and asserts the two lists agree.
ESTOP_OVERRIDES = {"--no-estop", "--estop"}


def estop_overrides(args: list[str]) -> list[str]:
    return [arg for arg in args if arg.split("=", 1)[0] in ESTOP_OVERRIDES]


def known_tools(repo: Path) -> list[str]:
    d = repo / "config" / "tools"
    return sorted(p.stem for p in d.glob("*.yaml")) if d.is_dir() else []


# Where a resolved tool identity came from, most explicit first. Rendered in
# startup notices, plans and diagnostics so a default is never mistaken for a
# statement about what is physically in the mount.
TOOL_SOURCES = {"flag": "--ee-tool", "environment": "TATBOT_EE_TOOL",
                "configured": "the configured fitted tool"}
FLAG_HINT = "state it with --ee-tool <id>; `tatbot tool list` names them"


def configured_tool(repo: Path) -> tuple[str | None, str | None]:
    """(tool_id, problem) — the fitted-tool pointer, read through tool_spec.

    Reads config/workspace.yaml (overlaid on a ROS owner by its fitted-cartridge
    record). This never copies it, and reading it is not evidence that the
    physical tool was inspected.
    """
    try:
        import tool_spec
    except ImportError as exc:  # a checkout without the datasheet library
        return None, f"cannot read the fitted-tool pointer ({exc})"
    try:
        return tool_spec.active_tool_id(repo), None
    except (OSError, ValueError) as exc:
        return None, f"the fitted-tool pointer is unreadable ({exc})"


def resolve_tool(repo: Path, stated: str | None) -> tuple[str | None, str, str | None]:
    """(tool_id, source, error) for the tool in the mount.

    Precedence, most explicit first: the ``--ee-tool`` flag, then an
    invocation's ``TATBOT_EE_TOOL``, then the execution owner's configured
    fitted tool. An explicit value that is wrong is a refusal, never a silent
    fall back to the default — the whole point of stating a tool is that a swap
    becomes visible. Resolving a default changes nothing on disk and does not
    establish that the tool was inspected; on the ROS 2 drawing stack, the
    session and calibration commands still check the program or stated tool
    against the ROS owner's fitted-cartridge record.
    """
    known = known_tools(repo)
    listing = ", ".join(known) or "none"
    for value, source in ((stated, "flag"), (os.environ.get("TATBOT_EE_TOOL"), "environment")):
        if value:
            if value not in known:
                return None, source, f"unknown tool '{value}' from {TOOL_SOURCES[source]} (known: {listing})"
            return value, source, None
    configured, problem = configured_tool(repo)
    if problem:
        return None, "configured", f"{problem}; {FLAG_HINT}"
    if not configured:
        return None, "configured", ("no tool stated and no fitted tool is configured; "
                                    f"{FLAG_HINT} (known: {listing})")
    if configured not in known:
        return None, "configured", (f"the configured fitted tool '{configured}' has no datasheet in "
                                    f"config/tools/ (known: {listing}); {FLAG_HINT}")
    return configured, "configured", None
