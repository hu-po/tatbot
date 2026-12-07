"""Contract test: every `tatbot <noun> <verb> --flag` constructed in `station/` must exist in the CLI."""
from __future__ import annotations

import argparse
import re

from cli_runner import REPO
from tatbot_cli import cli, registry, verbs  # noqa: F401

PLUGIN = REPO / "station" / ".opencode" / "plugins" / "tatbot-robot.ts"
GLOBAL_FLAGS = set(cli.BARE_GLOBALS) | set(cli.VALUED_GLOBALS) | set(cli.SWITCH_GLOBALS)


def _verb_flags(noun: str, verb_name: str) -> set[str]:
    v = registry.find(noun, verb_name)
    assert v is not None, f"station/ invokes unknown tatbot verb: {noun} {verb_name}"
    p = argparse.ArgumentParser(add_help=False)
    if v.args:
        v.args(p)
    return {opt for a in p._actions for opt in a.option_strings} | GLOBAL_FLAGS


def _extract_array_body(text: str, start: int) -> str:
    depth, i = 0, start
    while i < len(text):
        ch = text[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
        i += 1
    raise AssertionError("unterminated array literal")


def test_station_plugin_tatbot_commands_match_cli_registry():
    """Every `run(["tatbot", noun, verb, ...])` and `liveStackFlags()` flag in tatbot-robot.ts must be accepted."""
    src = PLUGIN.read_text()
    calls = list(re.finditer(r'run\(\[\s*"tatbot"\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"', src))
    assert calls, f"no tatbot calls found in {PLUGIN}"

    live_match = re.search(r"async function liveStackFlags\b.*?^  \}", src, re.M | re.S)
    assert live_match, "liveStackFlags() not found in tatbot-robot.ts"
    live_flags = {m.split("=")[0] for m in re.findall(r'"(--[a-z0-9-]+(?:=[^"]*)?)"', live_match.group(0))}

    for match in calls:
        noun, verb_name = match.group(1), match.group(2)
        body = _extract_array_body(src, src.index("[", match.start()))
        used = {m.split("=")[0] for m in re.findall(r'"(--[a-z0-9-]+(?:=[^"]*)?)"', body)}
        if "liveStackFlags()" in body:
            used |= live_flags
        allowed = _verb_flags(noun, verb_name)
        unknown = sorted(used - allowed)
        assert not unknown, f"station/ passes unknown flag(s) {unknown} to `tatbot {noun} {verb_name}`"
