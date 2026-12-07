"""estop · profile · tool — the bench-level hardware verbs (ink has its own module)."""

from __future__ import annotations

import json
import sys

from tatbot_cli import EXIT_OK, EXIT_USAGE
from tatbot_cli.registry import MUTATES_CONFIG, OFFLINE, SENSOR, verb
from tatbot_cli.verbs._common import py, tool_flag

# --- profile ---------------------------------------------------------------------


def _profile_args(p):
    p.add_argument("name", nargs="?", help="profile to inspect (default: the resolved one)")


@verb(effects=('read_files',), visibility="public", native=True, output="json", noun="profile", verb="show", tier=OFFLINE, summary="the resolved hardware profile: backend, xArm controller, e-stop, provenance",
      wraps=("scripts/lib/tatbot_profile.py",), args=_profile_args, example=(), doc="docs/robot.md")
def profile_show(ctx, ns, rest):
    import tatbot_profile
    try:
        p = tatbot_profile.load(ctx.repo, ns.name)
    except tatbot_profile.ProfileError as e:
        print(f"profile: {e}", file=sys.stderr)
        return EXIT_USAGE
    if ctx.json:
        print(json.dumps(p, indent=2))
        return EXIT_OK
    errs = tatbot_profile.hardware_errors(ctx.repo, p)
    print(f"profile   {p['name']}  ({p['_path']})")
    driver = p.get("driver") or {}
    print(f"  backend {driver.get('backend') or '-'}")
    try:
        controller = driver.get(tatbot_profile.drawing_controller_field(ctx.repo))
    except tatbot_profile.ProfileError:
        controller = None
    print(f"  xArm    {controller or '(not stated)'}")
    print(f"  e-stop  {driver.get('estop_device') or '(not stated)'}")
    arm = p.get("arm") or {}
    print(f"  arm     {arm.get('model', '-')} {arm.get('dof', '')}dof  "
          f"limits={(arm.get('limits') or {}).get('source', '-')}")
    print(f"  provenance {arm.get('provenance', '-')}")
    print("  hardware: " + ("YES — this profile may drive an arm" if not errs
                            else "NO — " + "; ".join(errs)))
    return EXIT_OK


@verb(effects=('read_files',), visibility="public", native=True, output="json", noun="profile", verb="list", tier=OFFLINE, summary="the profiles this checkout carries",
      wraps=("scripts/lib/tatbot_profile.py",), example=(), doc="docs/robot.md")
def profile_list(ctx, ns, rest):
    import tatbot_profile
    profiles = []
    for name in tatbot_profile.available(ctx.repo):
        try:
            p = tatbot_profile.load(ctx.repo, name)
            mark = "hardware" if not tatbot_profile.hardware_errors(ctx.repo, p) else "synthetic/incomplete"
        except tatbot_profile.ProfileError as e:
            mark = f"INVALID: {e}"
        profiles.append({"name": name, "status": mark})
    if ctx.json:
        print(json.dumps({"schema": "tatbot.profiles/1", "profiles": profiles}))
    else:
        for p in profiles:
            print(f"{p['name']:<16} {p['status']}")
    return EXIT_OK


@verb(effects=('read_files',), visibility="public", native=True, output="json", noun="profile", verb="check", tier=OFFLINE, summary="can the resolved profile drive hardware? (exit 3 if not)",
      wraps=("scripts/lib/tatbot_profile.py",), args=_profile_args, example=(), doc="docs/robot.md",
      invariants=("The same validation the motion gate runs, without starting anything.",))
def profile_check(ctx, ns, rest):
    import tatbot_profile

    from tatbot_cli import EXIT_GATE_REFUSED
    try:
        p = tatbot_profile.load(ctx.repo, ns.name)
    except tatbot_profile.ProfileError as e:
        print(f"profile: {e}", file=sys.stderr)
        return EXIT_GATE_REFUSED
    errs = tatbot_profile.hardware_errors(ctx.repo, p)
    if errs:
        print(f"profile '{p['name']}' cannot drive hardware: " + "; ".join(errs), file=sys.stderr)
        return EXIT_GATE_REFUSED
    if ctx.json:
        print(json.dumps({"schema": "tatbot.profile-check/1", "name": p["name"], "complete": True,
                          "env": tatbot_profile.env_exports(p)}))
    else:
        print(f"profile '{p['name']}' is complete: " +
              ", ".join(f"{k}={v}" for k, v in tatbot_profile.env_exports(p).items()))
    return EXIT_OK


# --- estop ---------------------------------------------------------------------


@verb(effects=('sensor_read',), noun="estop", verb="check", tier=SENSOR, summary="bench-check the Pico e-stop",
      role="estop", wraps=("scripts/estop_check.py",), passthrough="estop_check.py", example=(), doc="docs/estop.md",
      invariants=("Heartbeat silence = STOP; the box freezes every connected arm and never cuts power.",))
def estop_check(ctx, ns, rest):
    return py(ctx, "scripts/estop_check.py", *rest)


# --- tool ----------------------------------------------------------------------


@verb(effects=('read_files',), native=True, output="json", noun="tool", verb="list", tier=OFFLINE, summary="the tool datasheets in config/tools/",
      wraps=("scripts/lib/tool_spec.py",), example=(), doc="docs/tools.md")
def tool_list(ctx, ns, rest):
    from tatbot_cli import gates
    tools = list(gates.known_tools(ctx.repo))
    if ctx.json:
        print(json.dumps({"schema": "tatbot.tools/1", "tools": tools}))
    else:
        for t in tools:
            print(t)
    return EXIT_OK


def _tool_show_args(p):
    p.add_argument("tool_id", nargs="*")


@verb(effects=('read_files',), noun="tool", verb="show", tier=OFFLINE, summary="print a datasheet as the code sees it",
      wraps=("scripts/lib/tool_spec.py",), args=_tool_show_args, example=("lutin-3rl-bugpin",), doc="docs/tools.md")
def tool_show(ctx, ns, rest):
    return py(ctx, "scripts/lib/tool_spec.py", *ns.tool_id, *rest)


@verb(effects=('read_files',), noun="tool", verb="sync", tier=OFFLINE, summary="datasheet ↔ code agreement (measured tip)",
      wraps=("scripts/check_tool_sync.py",), passthrough="check_tool_sync.py", example=(), doc="docs/tools.md")
def tool_sync(ctx, ns, rest):
    return py(ctx, "scripts/check_tool_sync.py", *tool_flag(ctx), *rest)


@verb(effects=('read_files', 'write_config'), noun="tool", verb="urdf", tier=MUTATES_CONFIG, summary="put each drawing arm's fitted tool into its model's URDF so FK sees it",
      wraps=("scripts/gen_tool_urdf.py",), passthrough="gen_tool_urdf.py", example=("--", "--check"), doc="docs/tools.md")
def tool_urdf(ctx, ns, rest):
    return py(ctx, "scripts/gen_tool_urdf.py", *rest)
