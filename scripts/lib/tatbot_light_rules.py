"""Which look each lamp shows (config/lights.json, docs/lights.md): facts, the conditions over them, and each
ruled lamp's ordered rules.

Facts are named values, each from a source and with an expiry. A source sends its whole set every time, so
what it stops naming is gone, and a source that stops sending loses its facts as they expire. When a fact was
last true outlives that, for `within_s`, until its source says goodbye.

A condition is one of

    {"fact": F}                         F is true: set, and not false, zero or empty
    {"fact": F, "is": V}                F equals V
    {"fact": F, "in": [V, ...]}         F is one of them
    {"fact": F, "above": X, "below": Y} F is a number past X, short of Y (either or both)
    {"fact": F, "within_s": S}          F is true now, or was true less than S seconds ago
    {"hours": [START, END]}             the fact `hour` is in that part of the day; START after END spans midnight
    {"all": [...]}  {"any": [...]}  {"not": {...}}

A lamp's rules are tried in order and the first whose `when` holds wins; a rule with no `when` always holds,
and when none does the lamp is dark. `layer` is a label for status and explain. One rule, `{"claims": true}`,
marks where a look claimed from the CLI sits among them.

Pure: nothing here reads a clock or a lamp but `local_hour` and `load`. Stdlib only.
"""

from __future__ import annotations

import json
import math
import time
import zoneinfo
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import tatbot_light_driver as driver
import tatbot_light_looks as looks_

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "config/lights.json"
LAMP_KEYS = {"model", "role", "ble_name", "white", "where", "rules"}
FACT_TESTS = ("is", "in", "above", "below", "within_s")


class ConfigError(ValueError):
    """config/lights.json states something no lamp or rule can be."""


class Facts:
    """The facts as their sources last sent them."""

    def __init__(self):
        self._held: dict[str, tuple[object, str, float]] = {}    # name -> (value, source, when it expires)
        self._true_at: dict[str, tuple[float, str]] = {}          # name -> (when it was last true, source)

    def put(self, source: str, values: dict, now: float, ttl_s: float = math.inf) -> None:
        """`source`'s whole set as of `now`, good for `ttl_s`."""
        self._held = {name: held for name, held in self._held.items() if held[1] != source}
        for name, value in values.items():
            self._held[name] = (value, source, now + ttl_s)
            if value:
                self._true_at[name] = (now, source)

    def bye(self, source: str) -> None:
        """`source` is gone on purpose: its facts go at once, and with them when they were last true."""
        self._held = {name: held for name, held in self._held.items() if held[1] != source}
        self._true_at = {name: seen for name, seen in self._true_at.items() if seen[1] != source}

    def value(self, name: str, now: float):
        held = self._held.get(name)
        return held[0] if held is not None and now < held[2] else None

    def values(self, now: float) -> dict:
        """Every fact that has not expired."""
        return {name: held[0] for name, held in sorted(self._held.items()) if now < held[2]}

    def since_true(self, name: str, now: float) -> float | None:
        """Seconds since `name` was last true: 0 while it is, None when it never was."""
        if self.value(name, now):
            return 0.0
        seen = self._true_at.get(name)
        return None if seen is None else now - seen[0]


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _in_hours(hour, start: float, end: float) -> bool:
    if not _is_number(hour):
        return False
    return start <= hour < end if start <= end else hour >= start or hour < end


def _fact_holds(when: dict, facts: Facts, now: float) -> bool:
    value = facts.value(when["fact"], now)
    if "within_s" in when:
        since = facts.since_true(when["fact"], now)
        return since is not None and since < when["within_s"]
    if "is" in when:
        return value == when["is"]
    if "in" in when:
        return value in when["in"]
    if "above" in when or "below" in when:
        return _is_number(value) and when.get("above", -math.inf) < value < when.get("below", math.inf)
    return bool(value)


def holds(when: dict, facts: Facts, now: float) -> bool:
    """Whether a rule's condition holds at `now`."""
    if "all" in when:
        return all(holds(part, facts, now) for part in when["all"])
    if "any" in when:
        return any(holds(part, facts, now) for part in when["any"])
    if "not" in when:
        return not holds(when["not"], facts, now)
    if "hours" in when:
        return _in_hours(facts.value("hour", now), *when["hours"])
    return _fact_holds(when, facts, now)


def _clock(hour: float) -> str:
    """HH:MM. A minute that rounds up is the next hour, never :60; 24:00 stays the end of the day."""
    minutes = round(hour * 60)
    if minutes >= 24 * 60:
        return "24:00"
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def phrase(when: dict | None) -> str:
    """A condition in words, for status and explain."""
    if when is None:
        return "always"
    for word in ("all", "any"):
        if word in when:
            return (" and " if word == "all" else " or ").join(
                f"({phrase(part)})" if "any" in part or "all" in part else phrase(part) for part in when[word])
    if "not" in when:
        return f"not ({phrase(when['not'])})"
    if "hours" in when:
        return f"{_clock(when['hours'][0])} to {_clock(when['hours'][1])}"
    name = when["fact"]
    if "within_s" in when:
        return f"{name} within {when['within_s']:g} s"
    if "is" in when:
        return f"{name} is {when['is']}"
    if "in" in when:
        return f"{name} is one of {', '.join(map(str, when['in']))}"
    bounds = [f"{word} {when[word]:g}" for word in ("above", "below") if word in when]
    return f"{name} {' and '.join(bounds)}" if bounds else name


@dataclass(frozen=True)
class Claim:
    """A look claimed for a lamp from the CLI: it holds until `until`, or with none until it is released."""
    name: str
    look: dict
    until: float | None = None


@dataclass(frozen=True)
class Choice:
    """The rule that won for a lamp, and the look it shows."""
    rule: int       # its place in the lamp's rules, from 1
    layer: str
    name: str       # the look's
    look: dict
    when: str       # its condition in words


def choose(rules: list[dict], looks: dict[str, dict], facts: Facts, now: float,
           claim: Claim | None = None) -> Choice | None:
    """The first rule that holds, or None: dark."""
    for place, rule in enumerate(rules, 1):
        if rule.get("claims"):
            if claim is not None:
                return Choice(place, rule["layer"], claim.name, claim.look, "claimed")
        elif "when" not in rule or holds(rule["when"], facts, now):
            return Choice(place, rule["layer"], rule["show"], looks[rule["show"]], phrase(rule.get("when")))
    return None


def local_hour(timezone: str | None, at: float | None = None) -> float:
    """The hour of the day as a float, in `timezone` or, with none, in this node's own zone."""
    at = time.time() if at is None else at
    if timezone:
        moment = datetime.fromtimestamp(at, zoneinfo.ZoneInfo(timezone))
        return moment.hour + moment.minute / 60 + moment.second / 3600
    local = time.localtime(at)
    return local.tm_hour + local.tm_min / 60 + local.tm_sec / 3600


def _check_fact_test(when: dict) -> None:
    tests = [word for word in FACT_TESTS if word in when]
    if set(when) - {"fact", *FACT_TESTS} or not isinstance(when["fact"], str):
        raise ConfigError(f"{when}: a fact is named, and tested by one of {', '.join(FACT_TESTS)}")
    if len(tests) > 1 and set(tests) != {"above", "below"}:
        raise ConfigError(f"{when}: one test to a condition (above and below may go together)")
    for word in ("above", "below", "within_s"):
        if word in when and not _is_number(when[word]):
            raise ConfigError(f"{when}: {word} is a number")
    if "in" in when and not isinstance(when["in"], list):
        raise ConfigError(f"{when}: in is a list")


def check_when(when) -> None:
    """Refuse a condition `holds` could not read."""
    if not isinstance(when, dict) or len([word for word in ("all", "any", "not", "hours", "fact") if word in when]) != 1:
        raise ConfigError(f"{when}: a condition is one of fact, hours, all, any or not")
    if "fact" in when:
        _check_fact_test(when)
    elif len(when) != 1:
        raise ConfigError(f"{when}: one condition at a time; join them with all or any")
    elif "not" in when:
        check_when(when["not"])
    elif "hours" in when:
        hours = when["hours"]
        if not isinstance(hours, list) or len(hours) != 2 or not all(_is_number(h) and 0 <= h <= 24 for h in hours):
            raise ConfigError(f"{when}: hours are [start, end], each 0-24")
    else:
        parts = when.get("all", when.get("any"))
        if not isinstance(parts, list) or not parts:
            raise ConfigError(f"{when}: all and any take a list of conditions")
        for part in parts:
            check_when(part)


def check_look_for(name: str, look: dict, lamp: dict) -> None:
    """Refuse a look whose tones the lamp's model cannot take."""
    for shown in looks_.tones(look, lamp["white"]):
        if shown.get("off"):
            continue
        try:
            driver.check_settings(lamp["model"], shown["brightness"], shown.get("kelvin"), shown.get("hue"),
                                  shown.get("sat"))
        except driver.BadSettingError as error:
            raise ConfigError(f"look {name}: {error}") from None


def _check_rules(lamp: dict, looks: dict[str, dict]) -> None:
    rules = lamp["rules"]
    if not isinstance(rules, list) or not all(isinstance(rule, dict) for rule in rules):
        raise ConfigError("rules are a list of rules")
    if len([rule for rule in rules if "claims" in rule]) > 1:
        raise ConfigError("one `claims` rule at most: a claim sits in one place")
    for place, rule in enumerate(rules, 1):
        if not isinstance(rule.get("layer"), str) or set(rule) - {"layer", "when", "show", "claims"}:
            raise ConfigError(f"rule {place}: a rule has a layer, and when, show or claims")
        if rule.get("claims") is True and "show" not in rule and "when" not in rule:
            continue
        if "claims" in rule or rule.get("show") not in looks:
            raise ConfigError(f"rule {place}: it shows one of the listed looks, or is the one `claims` rule")
        try:
            if "when" in rule:
                check_when(rule["when"])
            check_look_for(rule["show"], looks[rule["show"]], lamp)
        except ConfigError as error:
            raise ConfigError(f"rule {place}: {error}") from None


def _check_lamp(lamp: dict, looks: dict[str, dict]) -> None:
    stray = {key for key in lamp if not key.startswith("//")} - LAMP_KEYS
    if stray:
        raise ConfigError(f"{', '.join(sorted(stray))} is not a field of a lamp")
    if lamp.get("model") not in driver.MODELS:
        raise ConfigError(f"model {lamp.get('model')!r} is not one of {', '.join(driver.MODELS)}")
    if not lamp.get("role"):
        raise ConfigError("it names no role: the node that drives it")
    white = lamp.get("white") or {}
    try:
        driver.check_settings(lamp["model"], white.get("brightness"), white.get("kelvin"), None, None)
    except driver.BadSettingError as error:
        raise ConfigError(f"white: {error}") from None
    if None in (white.get("brightness"), white.get("kelvin")):
        raise ConfigError("white needs a brightness and a kelvin")
    if lamp["model"] == "neewer-rgb62" and not lamp.get("ble_name"):
        raise ConfigError("a Bluetooth lamp needs the ble_name it advertises")
    if "rules" in lamp:
        _check_rules(lamp, looks)


@dataclass(frozen=True)
class Config:
    """config/lights.json, checked: the lamps, the looks each standing alone, and the service's settings."""
    lamps: dict[str, dict]
    looks: dict[str, dict]
    port: int
    timezone: str | None

    def ruled(self, roles=None) -> dict[str, dict]:
        """The lamps a light service drives: all of them, or those whose role is among `roles`."""
        return {name: lamp for name, lamp in self.lamps.items()
                if "rules" in lamp and (roles is None or lamp["role"] in roles)}


def parse(raw: dict) -> Config:
    """`raw`, the file's JSON, checked."""
    stray = {key for key in raw if not key.startswith("//")} - {"lamps", "looks", "service", "timezone"}
    if stray:
        raise ConfigError(f"{', '.join(sorted(stray))} is not a section (lamps, looks, service, timezone)")
    try:
        looks = looks_.resolve(raw.get("looks") or {})
    except looks_.LookError as error:
        raise ConfigError(f"looks: {error}") from None
    lamps = {name: lamp for name, lamp in (raw.get("lamps") or {}).items() if not name.startswith("//")}
    if not lamps:
        raise ConfigError("it lists no lamp")
    for name, lamp in lamps.items():
        try:
            _check_lamp(lamp, looks)
        except ConfigError as error:
            raise ConfigError(f"lamp {name}: {error}") from None
    port = (raw.get("service") or {}).get("port")
    if not isinstance(port, int) or not 0 < port < 65536:
        raise ConfigError(f"service.port {port!r} is not a port")
    timezone = raw.get("timezone")
    if timezone is not None:
        try:
            zoneinfo.ZoneInfo(timezone)
        except (zoneinfo.ZoneInfoNotFoundError, ValueError, TypeError):
            raise ConfigError(f"timezone {timezone!r} is not a zone this node knows") from None
    return Config(lamps, looks, port, timezone)


def load(path: Path = CONFIG) -> Config:
    try:
        return parse(json.loads(path.read_text()))
    except ConfigError as error:
        raise ConfigError(f"config/lights.json: {error}") from None
