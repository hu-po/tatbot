"""Plan builders shared by the verb modules. Each returns the argv a verb execs."""

from __future__ import annotations

from tatbot_cli.registry import Ctx, Plan


def sh(ctx: Ctx, rel: str, *args: str, **kw) -> Plan:
    """Exec a repo script by path — exactly what the docs tell a human to type."""
    return Plan(argv=[ctx.path(rel), *args], **kw)


def py(ctx: Ctx, rel: str, *args: str, **kw) -> Plan:
    """System python3 on a repo script (stdlib / system-numpy tools)."""
    return Plan(argv=["python3", ctx.path(rel), *args], **kw)


def py_json(ctx: Ctx, rel: str, *args: str) -> Plan:
    """Forward the CLI's JSON flag to a Python script that parses it before its arguments."""
    return py(ctx, rel, *(["--json"] if ctx.json else []), *args)


def tool_flag(ctx: Ctx, flag: str = "--ee-tool") -> list[str]:
    """`--ee-tool X` when a tool was stated (every tool accepts it; `--tool-id` is the legacy alias)."""
    return [flag, ctx.ee_tool] if ctx.ee_tool else []
