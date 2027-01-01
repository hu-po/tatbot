"""Read the same checkout-local declarations Cargo embeds in the Rust CLI."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from tatbot_cli.arguments import nonblank, positive_count

CATALOG = Path(__file__).resolve().parents[3] / "rust/tatbot-cli/src"


def _load():
    data = json.loads((CATALOG / "commands.json").read_text())
    extra = CATALOG / "private_commands.json"
    if extra.is_file():
        private = json.loads(extra.read_text())
        for key in ("nouns", "commands"):
            data[key].extend(private[key])
    nouns = {n["noun"]: (n["group"], n["summary"]) for n in sorted(data["nouns"], key=lambda n: n["order"])}
    commands = {row["name"]: row for row in data["commands"]}
    if len(commands) != len(data["commands"]):
        raise ValueError("duplicate command declaration")
    return nouns, commands


NOUNS, COMMANDS = _load()


def _timeout(value):
    seconds = float(value)
    if not math.isfinite(seconds) or not 0 < seconds <= 300:
        raise argparse.ArgumentTypeError("timeout must be finite and between 0 (exclusive) and 300 seconds")
    return seconds


_timeout.value_type = float
_timeout.bounds = (0.0, 300.0)
_timeout.exclusive_bounds = (True, False)


def _host(value):
    from tatbot_cli import nodes

    if value == "DEFAULT_HOST":
        return nodes.example_node()
    if value == "VIEWER_HOST":
        return nodes.example_node("rerun-server")
    return value


def _choices(values, deploy_targets):
    for value in values:
        if value == "DEPLOY_HOSTS":
            if deploy_targets is None:
                from fleet_deploy import DEPLOY_TARGETS
                deploy_targets = DEPLOY_TARGETS
            yield from deploy_targets
        else:
            yield _host(value)


def install(parser, name, *, overrides=None, deploy_targets=None):
    """Adapt the shared option vocabulary for argparse or its schema recorder."""
    from tatbot_cli.vision_snapshot import _timeout as snapshot_timeout

    types = {"int": int, "float": float, "positive_count": positive_count, "nonblank": nonblank,
             "status_timeout": _timeout, "snapshot_timeout": snapshot_timeout}
    row = COMMANDS[name]
    groups = [parser.add_mutually_exclusive_group(**g) for g in row.get("conflict_groups", ())]
    for field in row.get("arguments", ()):
        names = field["names"]
        opts = {k: v for k, v in field.items() if k not in ("names", "group")}
        if "type" in opts:
            opts["type"] = types[opts["type"]]
        if "choices" in opts:
            opts["choices"] = tuple(_choices(opts["choices"], deploy_targets))
        if isinstance(opts.get("metavar"), list):
            opts["metavar"] = tuple(opts["metavar"])
        if overrides:
            opts.update(overrides.get(names[0], {}))
        owner = groups[field["group"]] if "group" in field else parser
        owner.add_argument(*names, **opts)
    if "description" in row:
        parser.description = (parser.description or "") + row["description"]
