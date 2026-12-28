#!/usr/bin/env python3
"""`tatbot light` — the rig's lamps (config/lights.json), each driven where it is attached.

    tatbot_light.py [--json] status [LAMP ...]
    tatbot_light.py [--json] on [LAMP ...] [--brightness PCT] [--kelvin K | --hue DEG [--sat PCT]] [--for 10m]
    tatbot_light.py [--json] off [LAMP ...] [--for 10m]
    tatbot_light.py [--json] show LOOK [LAMP ...] [--for 10m]
    tatbot_light.py [--json] auto [LAMP ...]
    tatbot_light.py [--json] looks
    tatbot_light.py [--json] explain [LAMP ...] [--fact K=V]... [--hour H]

No lamp named means every lamp. A lamp is driven on the node holding its role: tatbot_light_driver.py
goes down an ssh connection's stdin there and runs under the system interpreter, so that node needs no
checkout and always runs this checkout's driver. `on` with no brightness or colour sets the lamp's
`white` from config/lights.json, so the cameras see the same light every time. Lamps are driven at once.

A lamp with rules is the light service's on its node (tatbot_light_service.py): the driver hands it the
request. `status` is then the service's account: the look, the rule that chose it, the link, what the lamp
last said of its own switch, and any claim.
`on`, `off` and `show` claim a look, which sits where the lamp's rules place a claim (a reading still gets
its white) until `auto` releases it, `--for` runs out or the service restarts. Where no service answers, and
for a lamp without rules, `on`, `off` and `show` of a one-tone look write to the lamp directly, and a look of
more than one tone is refused.

`looks` lists the looks, and `explain` says which of a ruled lamp's rules wins for the facts stated and what
the lamp is sent as that look begins. Both read only this checkout (tatbot_light_looks.py,
tatbot_light_rules.py). Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import math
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
import tatbot_light_looks as looks_  # noqa: E402
import tatbot_light_rules as rules  # noqa: E402
from tatbot_cli import EXIT_TOOL_FAILED, EXIT_USAGE, EXIT_WRONG_NODE, nodes  # noqa: E402

DRIVER = REPO / "scripts/lib/tatbot_light_driver.py"
# The system interpreter: python3-dbus, which the Bluetooth half needs, is a system package.
PYTHON = "/usr/bin/python3"
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10")
DRIVE_TIMEOUT_S = 60
UNITS_S = {"s": 1, "m": 60, "h": 3600}


class UnknownLightError(LookupError):
    """A lamp or a look named that config/lights.json does not list, or a lamp asked what it cannot do."""


def pick(lamps: dict[str, dict], names: list[str]) -> dict[str, dict]:
    unknown = [n for n in names if n not in lamps]
    if unknown:
        raise UnknownLightError(f"no lamp {', '.join(unknown)} in config/lights.json (it lists {', '.join(lamps)})")
    return {n: lamps[n] for n in (names or lamps)}


def pick_ruled(config: rules.Config, names: list[str]) -> dict[str, dict]:
    """The named lamps, which must all have rules; none named means every lamp that has."""
    ruled = config.ruled()
    unruled = [n for n in names if n in config.lamps and n not in ruled]
    if unruled:
        raise UnknownLightError(f"{', '.join(unruled)} has no rules in config/lights.json: it shows what it was last set to")
    return pick(ruled, names)


def seconds(stated: str) -> float:
    """`90`, `90s`, `10m` or `2h`, in seconds."""
    number, unit = (stated[:-1], stated[-1]) if stated[-1:] in UNITS_S else (stated, "s")
    try:
        value = float(number) * UNITS_S[unit]
    except ValueError:
        value = 0.0
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"{stated!r} is not a time such as 90, 90s, 10m or 2h")
    return value


def settings(lamp: dict, ns: argparse.Namespace) -> dict:
    """What `on` sets: the stated brightness and colour, the lamp's configured white for the rest."""
    white = lamp.get("white", {})
    colour = ns.hue is not None or ns.sat is not None
    return {"brightness": ns.brightness if ns.brightness is not None else white.get("brightness"),
            "kelvin": None if colour else ns.kelvin if ns.kelvin is not None else white.get("kelvin"),
            "hue": ns.hue, "sat": ns.sat}


def flags(values: dict) -> list[str]:
    return [part for key, value in values.items() if value is not None for part in (f"--{key}", str(value))]


def look_args(config: rules.Config, lamp: dict, name: str) -> list[str]:
    """The driver's action for `show`: a one-tone look as the tone itself, which a lamp with no service can
    still be set to, and any other as the look, standing alone, for the service to play."""
    if name not in config.looks:
        raise UnknownLightError(f"no look {name} in config/lights.json (it lists {', '.join(config.looks)})")
    look = config.looks[name]
    rules.check_look_for(name, look, lamp)
    if looks_.patterned(look):
        return ["on", "--look", json.dumps(look), "--name", name]
    tone = looks_.tone(look, lamp["white"])
    return ["off", "--name", name] if tone.get("off") else ["on", *flags(tone), "--name", name]


def driver_args(config: rules.Config, name: str, lamp: dict, ns: argparse.Namespace) -> list[str]:
    """What the driver is asked for one lamp. A setting or a look the lamp cannot take is refused here, before
    anything is sent."""
    head = [lamp["model"], *flags({"ble-name": lamp.get("ble_name")})]
    if "rules" in lamp:
        head += ["--service", str(config.port), "--lamp", name]
    if ns.action in ("status", "auto"):
        return [*head, ns.action]
    if ns.action == "show":
        action = look_args(config, lamp, ns.look)
    elif ns.action == "on":
        values = settings(lamp, ns)
        driver.check_settings(lamp["model"], **values)
        action = ["on", *flags(values)]
    else:
        action = ["off"]
    return [*head, *action, *flags({"for-s": ns.for_s})]


def command(nmap: dict, here: str, lamp: dict, args: list[str]) -> tuple[list[str], str | None]:
    """The argv that drives `lamp`, and the driver's source when it goes over ssh's stdin."""
    owner = nodes.require_role(nmap, lamp["role"])
    if owner == here:
        return [PYTHON, str(DRIVER), *args], None
    target = nodes.ssh_target(nmap, owner)
    if not target:
        raise ValueError(f"the {lamp['role']} node has no ssh target in config/nodes.json")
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


def account(name: str, code: int, result: dict) -> tuple[int, dict]:
    """One lamp's result: its own part of a light service's answer, or what the driver read from the lamp."""
    if result.get("schema") != driver.SCHEMA:
        return code, result
    about = {"service": result.get("service")}
    if not result.get("ok"):
        return code or EXIT_TOOL_FAILED, {**about, "error": result.get("error", "the light service refused")}
    if name not in result.get("lamps", {}):
        return EXIT_TOOL_FAILED, {**about, "error": "the light service on its node does not drive it"}
    return code, {**result["lamps"][name], **about, "facts": result.get("facts", {})}


def describe_served(result: dict) -> str:
    """The light service's account of a lamp, in a line."""
    why = f"rule {result['rule']} ({result['layer']}): {result['when']}" if result["rule"] else result["when"]
    link = f"link {result['link']}" + (f" ({result['link_error']})" if result.get("link_error") else "")
    link += f", lamp says {result['reads']}" if result.get("reads") else ""
    claim = result.get("claim")
    if claim is None:
        return f"{result['look']}, {why}; {link}"
    ends = "until released" if claim["ends_in_s"] is None else f"for {claim['ends_in_s']:.0f} s more"
    return f"{result['look']}, {why}; {link}; claimed: {claim['look']} {ends}"


def describe(name: str, lamp: dict, result: dict) -> str:
    head = f"{name:8} {lamp['model']:13} "
    if "error" in result:
        return head + result["error"]
    if "look" in result:
        return head + describe_served(result)
    if "note" in result:
        return head + result["note"]
    unserved = "; no light service answers on its node" if "service" in result else ""
    if "lumens" in result:
        state = "on" if result["on"] else "off"
        return head + f"{state}, {result['brightness']}% ({result['lumens']} lm), {result['kelvin']} K{unserved}"
    sent = f", sent {len(result['sent'])} frame(s)" if "sent" in result else ""
    seen = "connected, held by another link" if result.get("held") else f"advertising at {result['rssi']} dBm"
    return head + f"{seen}{sent}{unserved}"


def fact(stated: str) -> tuple[str, object]:
    """`K=V` as a fact: V read as JSON (true, 8, 41.5) and otherwise as the word it is; `K` alone is true."""
    name, equals, raw = stated.partition("=")
    if not equals:
        return name, True
    try:
        return name, json.loads(raw)
    except ValueError:
        return name, raw


def explained(name: str, lamp: dict, config: rules.Config, facts: rules.Facts) -> dict:
    """The rule that wins for `lamp` under `facts`, and what it is sent in the look's first seconds."""
    choice = rules.choose(lamp["rules"], config.looks, facts, 0.0)
    if choice is None:
        return {"lamp": name, "rule": None, "look": "dark"}
    frames, shown = [], None
    effects = driver.RANGES[lamp["model"]]["effects"]
    for at, tone in looks_.frames(choice.look, facts.values(0.0), lamp["white"], effects):
        wire = [frame.hex(" ") for frame in driver.tone_frames(lamp["model"], tone, shown)]
        frames.append({"t": at, "tone": tone, "shows": looks_.text(tone), "wire": wire})
        shown = tone
    return {"lamp": name, "rule": choice.rule, "layer": choice.layer, "when": choice.when, "look": choice.name,
            "frames": frames}


def explain(config: rules.Config, ns: argparse.Namespace) -> int:
    lamps = pick_ruled(config, ns.lamps)
    stated = {"hour": rules.local_hour(config.timezone), **dict(map(fact, ns.fact))}
    if ns.hour is not None:
        stated["hour"] = ns.hour
    facts = rules.Facts()
    facts.put("explain", stated, 0.0)
    found = [explained(name, lamp, config, facts) for name, lamp in lamps.items()]
    if ns.json:
        print(json.dumps({"facts": facts.values(0.0), "lamps": {entry.pop("lamp"): entry for entry in found}}, indent=2))
        return 0
    for entry in found:
        if entry["rule"] is None:
            print(f"{entry['lamp']:8} no rule holds: dark")
            continue
        print(f"{entry['lamp']:8} rule {entry['rule']}, layer {entry['layer']}: {entry['when']}; shows {entry['look']}")
        for frame in entry["frames"]:
            print(f"{'':8} {frame['t']:5.1f} s  {frame['shows']:28} {'  '.join(frame['wire'])}".rstrip())
    return 0


def list_looks(config: rules.Config, ns: argparse.Namespace) -> int:
    if ns.json:
        print(json.dumps(config.looks, indent=2))
        return 0
    width = max(map(len, config.looks), default=0)
    for name, look in config.looks.items():
        print(f"{name:{width}}  {looks_.describe(look)}")
    return 0


# The verbs that read only this checkout: nothing is sent to a lamp or a node.
LOCAL = {"looks": list_looks, "explain": explain}


def run(ns: argparse.Namespace) -> int:
    config = rules.load()
    if ns.action in LOCAL:
        return LOCAL[ns.action](config, ns)
    chosen = pick_ruled(config, ns.lamps) if ns.action == "auto" else pick(config.lamps, ns.lamps)
    asked = {name: driver_args(config, name, lamp, ns) for name, lamp in chosen.items()}
    nmap = nodes.load(REPO)
    here = nodes.this_node(nmap)
    jobs = {name: command(nmap, here, chosen[name], args) for name, args in asked.items()}
    with ThreadPoolExecutor(max_workers=max(len(jobs), 1)) as pool:
        drove = zip(jobs, pool.map(lambda job: drive(*job), jobs.values()), strict=True)
        done = {name: account(name, code, result) for name, (code, result) in drove}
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

    def verb(name: str, text: str, lamps: str = "by id (default: all)") -> argparse.ArgumentParser:
        parser = sub.add_parser(name, help=text)
        if name == "show":
            parser.add_argument("look", metavar="LOOK", help="a look by its name in config/lights.json")
        parser.add_argument("lamps", nargs="*", metavar="LAMP", help=lamps)
        if name in ("on", "off", "show"):
            parser.add_argument("--for", dest="for_s", type=seconds, metavar="TIME",
                                help="a lamp with rules: the claim ends itself after 90, 90s, 10m or 2h")
        return parser

    verb("status", "each lamp's look, rule, link and claim, or what a lamp without rules reads back")
    on = verb("on", "on at its configured white, or at what is stated")
    on.add_argument("--brightness", type=int, help="percent, 1-100")
    on.add_argument("--kelvin", type=int, help="white, in kelvin")
    on.add_argument("--hue", type=int, help="colour lamps: hue in degrees, 0-360")
    on.add_argument("--sat", type=int, help="colour lamps: saturation in percent (default 100)")
    verb("off", "dark; a Bluetooth lamp keeps its radio up for the next on")
    verb("show", "a named look")
    verb("auto", "release the claims: each lamp shows what its rules choose", "by id (default: every lamp with rules)")
    sub.add_parser("looks", help="the looks in config/lights.json, one line each")
    why = verb("explain", "which rule wins for a lamp with rules, and what it is sent first",
               "by id (default: every lamp with rules)")
    why.add_argument("--fact", action="append", default=[], metavar="K=V",
                     help="a fact as it would be reported: goal=true, latch_reason=8, stopped=stall (repeatable)")
    why.add_argument("--hour", type=float, help="the hour of the day, 0-24 (default: now)")
    return p


def main(argv: list[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    for name in ("brightness", "kelvin", "hue", "sat", "for_s"):
        setattr(ns, name, getattr(ns, name, None))
    try:
        return run(ns)
    except (UnknownLightError, driver.BadSettingError, rules.ConfigError) as e:
        print(f"tatbot light: {e}", file=sys.stderr)
        return EXIT_USAGE
    except ValueError as e:     # no single node holds the lamp's role, or it has no ssh target
        print(f"tatbot light: {e}", file=sys.stderr)
        return EXIT_WRONG_NODE


if __name__ == "__main__":
    sys.exit(main())
