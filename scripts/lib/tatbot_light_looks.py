"""What a lamp shows, and how that changes over time (config/lights.json `looks`, docs/lights.md).

A tone is what a lamp shows at one instant: its own white (`"white": true`, at another `brightness` if one is
stated), a white (`kelvin`, `brightness`), a colour (`hue`, `sat`, `brightness`) or dark (`"off": true`).
Brightness and saturation are percent, hue degrees. A look is a tone and the pattern that plays it:

    solid (default)                                          the tone
    blink     period_s, duty                                 the tone and dark in turn
    breathe   period_s, low                                  brightness swinging between `low` and the tone's
    count     count_from, flash_s, gap_s, pause_s, digits    N flashes, a pause, again: N is the fact `count_from`;
                                                             with `digits`, its tens are long flashes and its units short
    ramp      from, stops                                    a tone interpolated over the fact `from`; `stops` are
                                                             [value, tone] pairs, all white or all colour
    cycle     tones, step_s                                  each tone in turn

`"effect"` names one of the lamp's own effects, at a `brightness` and a `speed` (1-10) if stated, and needs a
`fallback` look for a lamp that lacks it. `"like"` copies another look before the look's own fields.

`tone_at` is a pure function of the seconds since the look began and the facts, so every pattern is tested
without a lamp. Stdlib only.
"""

from __future__ import annotations

import math

DARK = {"off": True}
TONE_KEYS = ("white", "kelvin", "hue", "sat", "brightness", "off")
# Each pattern's own fields: the ones it needs, then the ones it may state.
PATTERNS = {"solid": ((), ()),
            "blink": (("period_s",), ("duty",)),
            "breathe": (("period_s", "low"), ()),
            "count": (("count_from", "flash_s", "gap_s", "pause_s"), ("digits",)),
            "ramp": (("from", "stops"), ()),
            "cycle": (("tones", "step_s"), ())}
TONELESS = ("ramp", "cycle")     # these take their tones from their own fields, the others from the look's
EFFECT_KEYS = ("brightness", "speed")    # what a look may state of a lamp's own effect
LONG_FLASHES = 3                 # a count's long flash (a ten, with `digits`) is this many short ones
EDGE_S = 1e-6                    # a time this close under a pattern's edge is on it: 1.0 s into a 0.8 s blink is
                                 # 0.2 s into its second period, which floats make 0.19999999999999996
FRAMES_S, FRAME_STEP_S = 6.0, 0.1


class LookError(ValueError):
    """A look that cannot be shown as it is written."""


def _number(value) -> float | None:
    """A fact as a number, or None: a truth value and a missing fact count nothing."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _percent(what: str, value, low: int = 0) -> None:
    if _number(value) is None or not low <= value <= 100:
        raise LookError(f"{what} {value!r}: {low}-100 percent")


def _tone_kind(entry) -> str:
    """Which of the four a tone is: white, kelvin, hue or off."""
    if not isinstance(entry, dict):
        raise LookError(f"a tone is an object, not {entry!r}")
    kinds = [key for key in ("white", "kelvin", "hue", "off") if key in entry]
    if len(kinds) != 1:
        raise LookError('a tone is one of "white": true, kelvin, hue or "off": true, and this states '
                        f"{', '.join(kinds) or 'none'}")
    if kinds[0] in ("white", "off") and entry[kinds[0]] is not True:
        raise LookError(f'"{kinds[0]}" is true or left out')
    return kinds[0]


def check_tone(entry: dict) -> None:
    """Refuse a tone no lamp could show. What one model takes is its driver's to check (tones)."""
    kind = _tone_kind(entry)
    if kind == "off" and len([key for key in TONE_KEYS if key in entry]) > 1:
        raise LookError("dark has no brightness or colour")
    if "sat" in entry and kind != "hue":
        raise LookError("sat belongs to a colour: state its hue")
    if kind in ("kelvin", "hue") and "brightness" not in entry:
        raise LookError(f"a {'white' if kind == 'kelvin' else 'colour'} needs a brightness")
    if "brightness" in entry:
        _percent("brightness", entry["brightness"], low=1)
    if kind == "kelvin" and (_number(entry["kelvin"]) is None or entry["kelvin"] <= 0):
        raise LookError(f"kelvin {entry['kelvin']!r} is not a temperature")
    if kind == "hue":
        if _number(entry["hue"]) is None or not 0 <= entry["hue"] <= 360:
            raise LookError(f"hue {entry['hue']!r}: 0-360 degrees")
        _percent("sat", entry.get("sat", 100))


def tone(entry: dict, white: dict) -> dict:
    """The tone `entry` states, with the lamp's own `white` filled in."""
    if entry.get("off"):
        return DARK
    if entry.get("white"):
        return {"kelvin": white["kelvin"], "brightness": entry.get("brightness", white["brightness"])}
    if "hue" in entry:
        return {"hue": entry["hue"], "sat": entry.get("sat", 100), "brightness": entry["brightness"]}
    return {"kelvin": entry["kelvin"], "brightness": entry["brightness"]}


def _positive(name: str, look: dict, *fields: str) -> None:
    for field in fields:
        if _number(look[field]) is None or look[field] <= 0:
            raise LookError(f"{name}: {field} {look[field]!r} is not a time in seconds")


def _check_stops(name: str, stops) -> None:
    if not isinstance(stops, list) or len(stops) < 2:
        raise LookError(f"{name}: a ramp needs two stops or more, each [value, tone]")
    values, colours = [], set()
    for stop in stops:
        if not isinstance(stop, list) or len(stop) != 2 or _number(stop[0]) is None or not isinstance(stop[1], dict):
            raise LookError(f"{name}: a stop is [value, tone], not {stop!r}")
        check_tone(stop[1])
        if stop[1].get("off"):
            raise LookError(f"{name}: a ramp cannot pass through dark")
        values.append(stop[0])
        colours.add("hue" in stop[1])
    if values != sorted(set(values)):
        raise LookError(f"{name}: its stops' values must rise ({values})")
    if len(colours) > 1:
        raise LookError(f"{name}: a ramp's stops are all white or all colour")


def _check_blink(name: str, look: dict) -> None:
    _positive(name, look, "period_s")
    if _number(look.get("duty", 0.5)) is None or not 0 < look.get("duty", 0.5) < 1:
        raise LookError(f"{name}: duty {look['duty']!r} is the lit share of a period, between 0 and 1")


def _check_breathe(name: str, look: dict) -> None:
    _positive(name, look, "period_s")
    _percent(f"{name}: low", look["low"], low=1)


def _check_count(name: str, look: dict) -> None:
    _positive(name, look, "flash_s", "gap_s", "pause_s")
    if not isinstance(look["count_from"], str) or not isinstance(look.get("digits", False), bool):
        raise LookError(f"{name}: count_from names a fact, and digits is true or false")


def _check_ramp(name: str, look: dict) -> None:
    if not isinstance(look["from"], str):
        raise LookError(f"{name}: from names a fact")
    _check_stops(name, look["stops"])


def _check_cycle(name: str, look: dict) -> None:
    _positive(name, look, "step_s")
    if not isinstance(look["tones"], list) or len(look["tones"]) < 2:
        raise LookError(f"{name}: a cycle needs two tones or more")
    for entry in look["tones"]:
        check_tone(entry)


PATTERN_CHECKS = {"blink": _check_blink, "breathe": _check_breathe, "count": _check_count, "ramp": _check_ramp,
                  "cycle": _check_cycle}


def _check_effect(name: str, look: dict) -> set:
    """Refuse an effect look that cannot be shown; the fields it has no use for."""
    if not isinstance(look["effect"], str) or not isinstance(look.get("fallback"), dict):
        raise LookError(f"{name}: an effect is named, and needs a fallback look for a lamp that lacks it")
    if "brightness" in look:
        _percent(f"{name}: brightness", look["brightness"], low=1)
    if "speed" in look and (_number(look["speed"]) is None or not 1 <= look["speed"] <= 10):
        raise LookError(f"{name}: speed {look['speed']!r}: 1-10")
    check(f"{name}'s fallback", look["fallback"])
    return set(look) - {"effect", "fallback", *EFFECT_KEYS}


def check(name: str, look: dict) -> None:
    """Refuse a look, standing alone (resolve), that cannot be shown as written."""
    if "effect" in look:
        stray = _check_effect(name, look)
    else:
        pattern = look.get("pattern", "solid")
        if pattern not in PATTERNS:
            raise LookError(f"{name}: no pattern {pattern!r} (it is one of {', '.join(PATTERNS)})")
        needed, optional = PATTERNS[pattern]
        missing = [field for field in needed if field not in look]
        if missing:
            raise LookError(f"{name}: {pattern} needs {', '.join(missing)}")
        own_tone = () if pattern in TONELESS else TONE_KEYS
        stray = set(look) - {"pattern", *needed, *optional, *own_tone}
        try:
            if own_tone:
                check_tone(look)
                if pattern in ("breathe", "count") and look.get("off"):
                    raise LookError(f"a {pattern} plays a lit tone")
            if pattern in PATTERN_CHECKS:
                PATTERN_CHECKS[pattern](name, look)
        except LookError as error:
            raise LookError(str(error) if str(error).startswith(name) else f"{name}: {error}") from None
    if stray:
        raise LookError(f"{name}: {', '.join(sorted(stray))} is not a field of this look")


def resolve(looks: dict[str, dict]) -> dict[str, dict]:
    """Every look standing alone and checked: `like` copied in, and `fallback` replaced by the look it names."""
    done: dict[str, dict] = {}

    def one(name: str, chain: tuple[str, ...]) -> dict:
        if name in done:
            return done[name]
        if name in chain:
            raise LookError(f"{' -> '.join((*chain, name))}: these looks copy each other")
        if name not in looks:
            raise LookError(f"{chain[-1]} names a look {name!r} that is not listed" if chain else f"no look {name!r}")
        look = {key: value for key, value in looks[name].items() if not key.startswith("//")}
        if "like" in look:
            look = {**one(look.pop("like"), (*chain, name)), **look}
        if isinstance(look.get("fallback"), str):
            look["fallback"] = one(look["fallback"], (*chain, name))
        check(name, look)
        done[name] = look
        return look

    for name in looks:
        if not name.startswith("//"):
            one(name, ())
    return done


def patterned(look: dict) -> bool:
    """Whether `look` is more than one tone: something has to keep playing it."""
    return "effect" in look or look.get("pattern", "solid") != "solid"


def tones(look: dict, white: dict) -> list[dict]:
    """Every tone `look` can show, its fallback's among them: what a lamp's model must be able to take."""
    if "effect" in look:
        return tones(look["fallback"], white)
    pattern = look.get("pattern", "solid")
    if pattern == "ramp":
        return [tone(entry, white) for _, entry in look["stops"]]
    if pattern == "cycle":
        return [tone(entry, white) for entry in look["tones"]]
    base = tone(look, white)
    return [base, {**base, "brightness": look["low"]}] if pattern == "breathe" else [base]


def _flashes(look: dict, count: float | None) -> list[float]:
    """How long each flash of a count is lit, in order."""
    n = int(count) if count is not None and count >= 1 else 0
    short = look["flash_s"]
    if not look.get("digits"):
        return [short] * n
    return [short * LONG_FLASHES] * (n // 10) + [short] * (n % 10)


def _count_lit(look: dict, count: float | None, t: float) -> bool:
    flashes = _flashes(look, count)
    if not flashes:
        return True     # nothing to count: the tone, unbroken, never a look that reads as dark
    gap = look["gap_s"]
    at = (t + EDGE_S) % (sum(flashes) + gap * (len(flashes) - 1) + look["pause_s"])
    for lit_s in flashes:
        if at < lit_s:
            return True
        at -= lit_s + gap
        if at < 0:
            return False
    return False


def _ramp(look: dict, value: float | None, white: dict) -> dict:
    """The stops' tones interpolated at `value`, each number on its own: a hue runs through the degrees
    between its two stops, so 120 to 0 passes yellow and 240 to 360 passes magenta. Below the first stop,
    above the last, and with no reading, the nearest end."""
    stops = [(at, tone(entry, white)) for at, entry in look["stops"]]
    if value is None or value <= stops[0][0]:
        return stops[0][1]
    for (low_at, low), (high_at, high) in zip(stops, stops[1:], strict=False):
        if value <= high_at:
            share = (value - low_at) / (high_at - low_at)
            return {key: round(low[key] + (high[key] - low[key]) * share) for key in low}
    return stops[-1][1]


def tone_at(look: dict, t: float, facts: dict, white: dict, effects=()) -> dict:
    """What `look` shows `t` seconds after it began: a tone, or the effect it names (with the brightness and
    speed it states) on a lamp with that effect among its own `effects`. `facts` are the values now, by name;
    `white` is the lamp's own."""
    if "effect" in look:
        if look["effect"] in effects:
            return {key: look[key] for key in ("effect", *EFFECT_KEYS) if key in look}
        return tone_at(look["fallback"], t, facts, white, effects)
    pattern = look.get("pattern", "solid")
    if pattern == "ramp":
        return _ramp(look, _number(facts.get(look["from"])), white)
    if pattern == "cycle":
        return tone(look["tones"][int((t + EDGE_S) // look["step_s"]) % len(look["tones"])], white)
    base = tone(look, white)
    if pattern == "blink":
        return base if (t + EDGE_S) % look["period_s"] < look.get("duty", 0.5) * look["period_s"] else DARK
    if pattern == "breathe":
        low, high = look["low"], base["brightness"]
        swing = (1 + math.cos(2 * math.pi * t / look["period_s"])) / 2    # 1 as the look begins, 0 half a period on
        return {**base, "brightness": round(low + (high - low) * swing)}
    if pattern == "count":
        return base if _count_lit(look, _number(facts.get(look["count_from"])), t) else DARK
    return base


def frames(look: dict, facts: dict, white: dict, effects=(), seconds: float = FRAMES_S,
           step_s: float = FRAME_STEP_S) -> list[tuple[float, dict]]:
    """The look's first changes: (seconds since it began, tone) for each tone it turns to in `seconds`,
    sampled every `step_s` as a service would play it."""
    shown: list[tuple[float, dict]] = []
    for step in range(round(seconds / step_s) + 1):
        t = round(step * step_s, 6)
        now = tone_at(look, t, facts, white, effects)
        if not shown or now != shown[-1][1]:
            shown.append((t, now))
    return shown


def text(shown: dict) -> str:
    """A tone in words."""
    if shown.get("off"):
        return "dark"
    if "effect" in shown:
        return f"the lamp's {shown['effect']} effect"
    if "hue" in shown:
        return f"hue {shown['hue']} sat {shown['sat']} at {shown['brightness']}%"
    return f"white {shown['kelvin']} K at {shown['brightness']}%"


def _tone_words(entry: dict) -> str:
    """A tone as config states it, in words: the lamp's white has no number until a lamp is named."""
    if entry.get("white"):
        return "the lamp's white" + (f" at {entry['brightness']}%" if "brightness" in entry else "")
    return text(tone(entry, {}))


def describe(look: dict) -> str:
    """A look in one line, for `tatbot light looks`."""
    if "effect" in look:
        return f"the lamp's {look['effect']} effect, or: {describe(look['fallback'])}"
    pattern = look.get("pattern", "solid")
    if pattern == "ramp":
        ends = look["stops"][0], look["stops"][-1]
        return (f"ramp over {look['from']}: {_tone_words(ends[0][1])} at {ends[0][0]:g} to "
                f"{_tone_words(ends[1][1])} at {ends[1][0]:g}")
    if pattern == "cycle":
        return f"cycle of {len(look['tones'])} tones, {look['step_s']:g} s each"
    words = _tone_words(look)
    if pattern == "blink":
        return f"{words}, blinking: {look.get('duty', 0.5) * look['period_s']:g} s of every {look['period_s']:g} s"
    if pattern == "breathe":
        return f"{words}, breathing down to {look['low']}% every {look['period_s']:g} s"
    if pattern == "count":
        how = "tens long and units short" if look.get("digits") else "one flash each"
        return f"{words}, counting {look['count_from']} ({how}), {look['pause_s']:g} s between counts"
    return words
