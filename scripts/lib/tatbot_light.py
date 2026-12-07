#!/usr/bin/env python3
"""`tatbot light status|on|off` — the rig's lights (config/lights.json), each driven where it is attached.

    tatbot_light.py [--json] status [LIGHT ...]
    tatbot_light.py [--json] on [LIGHT ...] [--brightness PCT] [--kelvin K | --hue DEG [--sat PCT]]
    tatbot_light.py [--json] off [LIGHT ...]

No light named means every light. A light is driven on the node holding its role: tatbot_light_driver.py
goes down an ssh connection's stdin there and runs under the system interpreter, so that node needs no
checkout and always runs this checkout's driver. `on` with no brightness or colour sets the light's
`white` from config/lights.json, so the cameras see the same light every time. Lights are driven at once.
Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/lib"))
from tatbot_paths import bootstrap  # noqa: E402

bootstrap()
import tatbot_light_driver as driver  # noqa: E402
from tatbot_cli import EXIT_TOOL_FAILED, EXIT_USAGE, EXIT_WRONG_NODE, nodes  # noqa: E402

CONFIG = REPO / "config/lights.json"
DRIVER = REPO / "scripts/lib/tatbot_light_driver.py"
# The system interpreter: python3-dbus, which the Bluetooth half needs, is a system package.
PYTHON = "/usr/bin/python3"
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10")
DRIVE_TIMEOUT_S = 60


class UnknownLightError(LookupError):
    """A light named that config/lights.json does not list."""


def load(path: Path = CONFIG) -> dict[str, dict]:
    return {name: light for name, light in json.loads(path.read_text()).items() if not name.startswith("//")}


def pick(lights: dict[str, dict], names: list[str]) -> dict[str, dict]:
    unknown = [n for n in names if n not in lights]
    if unknown:
        raise UnknownLightError(f"no light {', '.join(unknown)} in config/lights.json (it lists {', '.join(lights)})")
    return {n: lights[n] for n in (names or lights)}


def settings(light: dict, ns: argparse.Namespace) -> dict:
    """What `on` sets: the stated brightness and colour, the light's configured white for the rest."""
    white = light.get("white", {})
    colour = ns.hue is not None or ns.sat is not None
    return {"brightness": ns.brightness if ns.brightness is not None else white.get("brightness"),
            "kelvin": None if colour else ns.kelvin if ns.kelvin is not None else white.get("kelvin"),
            "hue": ns.hue, "sat": ns.sat}


def driver_args(light: dict, action: str, chosen: dict | None = None) -> list[str]:
    args = [light["model"], *(["--ble-name", light["ble_name"]] if light.get("ble_name") else []), action]
    for key, value in (chosen or {}).items():
        if value is not None:
            args += [f"--{key}", str(value)]
    return args


def command(nmap: dict, here: str, light: dict, args: list[str]) -> tuple[list[str], str | None]:
    """The argv that drives `light`, and the driver's source when it goes over ssh's stdin."""
    owner = nodes.require_role(nmap, light["role"])
    if owner == here:
        return [PYTHON, str(DRIVER), *args], None
    target = nodes.ssh_target(nmap, owner)
    if not target:
        raise ValueError(f"the {light['role']} node has no ssh target in config/nodes.json")
    return [*SSH, target, shlex.join([PYTHON, "-", *args])], DRIVER.read_text()


def drive(argv: list[str], stdin: str | None) -> tuple[int, dict]:
    try:
        proc = subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=DRIVE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return EXIT_TOOL_FAILED, {"error": f"no answer within {DRIVE_TIMEOUT_S} s"}
    lines = proc.stdout.strip().splitlines()
    try:
        return proc.returncode, json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError):
        reason = (proc.stderr.strip().splitlines() or ["no output"])[-1]
        return proc.returncode or EXIT_TOOL_FAILED, {"error": reason}


def describe(name: str, light: dict, result: dict) -> str:
    if "error" in result:
        return f"{name:8} {light['model']:13} {result['error']}"
    if "lumens" in result:
        state = "on" if result["on"] else "off"
        return (f"{name:8} {light['model']:13} {state}, {result['brightness']}% ({result['lumens']} lm), "
                f"{result['kelvin']} K")
    sent = f", sent {len(result['sent'])} frame(s)" if "sent" in result else ""
    seen = "connected, held by another link" if result.get("held") else f"advertising at {result['rssi']} dBm"
    return f"{name:8} {light['model']:13} {seen}{sent}"


def run(ns: argparse.Namespace) -> int:
    chosen = pick(load(), ns.lights)
    nmap, jobs = nodes.load(REPO), {}
    here = nodes.this_node(nmap)
    for name, light in chosen.items():
        values = settings(light, ns) if ns.action == "on" else None
        if values:
            driver.check_settings(light["model"], **values)
        jobs[name] = command(nmap, here, light, driver_args(light, ns.action, values))
    with ThreadPoolExecutor(max_workers=max(len(jobs), 1)) as pool:
        done = dict(zip(jobs, pool.map(lambda job: drive(*job), jobs.values()), strict=True))
    if ns.json:
        print(json.dumps({name: {"exit": code, **result} for name, (code, result) in done.items()}, indent=2))
    else:
        for name, (_, result) in done.items():
            print(describe(name, chosen[name], result))
    return next((code for code, _ in done.values() if code), 0)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tatbot light", description=__doc__.split("\n\n")[0])
    p.add_argument("--json", action="store_true")
    sub = p.add_subparsers(dest="action", required=True)
    for action, text in (("status", "what each light reads back, or whether it advertises"),
                         ("off", "dark; a Bluetooth light keeps its radio up for the next on")):
        sub.add_parser(action, help=text).add_argument("lights", nargs="*", help="by id (default: all)")
    on = sub.add_parser("on", help="on at its configured white, or at what is stated")
    on.add_argument("lights", nargs="*", help="by id (default: all)")
    on.add_argument("--brightness", type=int, help="percent, 1-100")
    on.add_argument("--kelvin", type=int, help="white, in kelvin")
    on.add_argument("--hue", type=int, help="colour lights: hue in degrees, 0-360")
    on.add_argument("--sat", type=int, help="colour lights: saturation in percent (default 100)")
    return p


def main(argv: list[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    for name in ("brightness", "kelvin", "hue", "sat"):
        setattr(ns, name, getattr(ns, name, None))
    try:
        return run(ns)
    except (UnknownLightError, driver.BadSettingError) as e:
        print(f"tatbot light: {e}", file=sys.stderr)
        return EXIT_USAGE
    except ValueError as e:     # no single node holds the light's role, or it has no ssh target
        print(f"tatbot light: {e}", file=sys.stderr)
        return EXIT_WRONG_NODE


if __name__ == "__main__":
    sys.exit(main())
