"""Looks (scripts/lib/tatbot_light_looks.py): what each pattern shows over time, how `like` and `fallback` make
a look stand alone, and which looks are refused. No lamp."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/lib"))
import tatbot_light_looks as looks  # noqa: E402

WHITE = {"brightness": 50, "kelvin": 5600}
LAMP_WHITE = {"kelvin": 5600, "brightness": 50}
RED = {"hue": 0, "sat": 100, "brightness": 40}


def shown(look: dict, t: float, facts: dict | None = None, effects=()) -> dict:
    return looks.tone_at(look, t, facts or {}, WHITE, effects)


def test_a_solid_look_is_its_tone_whenever_it_is_asked():
    assert shown({"white": True}, 0.0) == shown({"white": True}, 99.0) == LAMP_WHITE
    assert shown({"white": True, "brightness": 10}, 0.0) == {"kelvin": 5600, "brightness": 10}
    assert shown({"hue": 38, "brightness": 25}, 0.0) == {"hue": 38, "sat": 100, "brightness": 25}
    assert shown({"off": True}, 0.0) == looks.DARK


def test_a_blink_is_the_tone_then_dark():
    blink = {"white": True, "pattern": "blink", "period_s": 2, "duty": 0.25}
    assert [shown(blink, t) == LAMP_WHITE for t in (0.0, 0.49, 0.5, 1.99, 2.0, 2.4, 2.5)] == [
        True, True, False, False, True, True, False]


def test_a_patterns_edges_fall_on_the_tick_they_are_written_for():
    """A tenth of a second is no binary fraction: without care 1.0 s into a 0.8 s blink reads as just under its
    0.2 s edge, and a 0.4 s step's third multiple as just under 3."""
    flash = {**RED, "pattern": "blink", "period_s": 0.8, "duty": 0.25}
    seen = "".join("#" if shown(flash, round(i * 0.1, 6)) != looks.DARK else "." for i in range(32))
    assert seen == "##......" * 4
    cycle = {"pattern": "cycle", "step_s": 0.4, "tones": [{"hue": hue, "brightness": 40} for hue in (0, 60, 120, 180)]}
    assert [shown(cycle, round(i * 0.4, 6))["hue"] for i in range(8)] == [0, 60, 120, 180, 0, 60, 120, 180]


def test_breathing_swings_between_the_tone_and_its_low():
    breathe = {**RED, "pattern": "breathe", "period_s": 4, "low": 10}
    assert [shown(breathe, t)["brightness"] for t in (0, 1, 2, 3, 4)] == [40, 25, 10, 25, 40]
    assert shown(breathe, 1)["hue"] == 0


def lit(look: dict, n, step_s: float = 0.25, seconds: float = 12.0) -> str:
    """The count as a strip, one character each `step_s`: # lit, . dark."""
    return "".join("#" if shown(look, i * step_s, {"n": n}) != looks.DARK else "." for i in range(round(seconds / step_s)))


def test_a_count_flashes_the_number_then_pauses():
    count = {**RED, "pattern": "count", "count_from": "n", "flash_s": 0.5, "gap_s": 0.5, "pause_s": 2}
    assert lit(count, 3, seconds=9.0) == "##..##..##........" * 2
    assert lit(count, 1, seconds=5.0) == "##........" * 2


def test_a_count_in_digits_flashes_tens_long_and_units_short():
    count = {**RED, "pattern": "count", "count_from": "n", "flash_s": 0.5, "gap_s": 0.5, "pause_s": 2, "digits": True}
    assert lit(count, 21, seconds=6.5) == "######..######..##........"       # long, long, short, then the pause
    assert lit(count, 10, seconds=3.5) == "######........"


@pytest.mark.parametrize("nothing", [0, None, True, "eight", -2])
def test_nothing_to_count_is_the_tone_unbroken(nothing):
    count = {**RED, "pattern": "count", "count_from": "n", "flash_s": 0.5, "gap_s": 0.5, "pause_s": 2}
    assert set(lit(count, nothing)) == {"#"}


def test_a_ramp_interpolates_each_number_between_its_stops():
    ramp = {"pattern": "ramp", "from": "temp", "stops": [[40, {"hue": 120, "sat": 100, "brightness": 20}],
                                                           [60, {"hue": 0, "sat": 100, "brightness": 40}]]}
    assert shown(ramp, 0, {"temp": 50}) == {"hue": 60, "sat": 100, "brightness": 30}       # through yellow
    assert shown(ramp, 0, {"temp": 30}) == shown(ramp, 0, {}) == {"hue": 120, "sat": 100, "brightness": 20}
    assert shown(ramp, 0, {"temp": 75}) == {"hue": 0, "sat": 100, "brightness": 40}


def test_a_white_ramp_runs_from_the_lamps_own_white():
    ramp = {"pattern": "ramp", "from": "hour", "stops": [[17, {"white": True}], [21, {"kelvin": 3200, "brightness": 20}]]}
    assert shown(ramp, 0, {"hour": 19}) == {"kelvin": 4400, "brightness": 35}


def test_a_cycle_shows_each_tone_in_turn():
    cycle = {"pattern": "cycle", "step_s": 0.5, "tones": [RED, {"hue": 120, "brightness": 40}, {"off": True}]}
    assert [shown(cycle, t).get("hue") for t in (0.0, 0.5, 1.0, 1.5, 3.4)] == [0, 120, None, 0, 0]


def test_an_effect_is_the_lamps_own_or_else_its_fallback():
    party = {"effect": "party", "fallback": {**RED, "pattern": "blink", "period_s": 1}}
    assert shown(party, 0.6, effects=("party",)) == {"effect": "party"}
    assert shown(party, 0.6) == looks.DARK and shown(party, 0.1) == RED
    loud = {**party, "brightness": 60, "speed": 9}
    looks.check("loud", loud)
    assert shown(loud, 0.0, effects=("party",)) == {"effect": "party", "brightness": 60, "speed": 9}


def test_like_copies_a_look_before_its_own_fields():
    resolved = looks.resolve({
        "stopped": RED,
        "latch": {"like": "stopped", "pattern": "count", "count_from": "n", "flash_s": 0.3, "gap_s": 0.3, "pause_s": 2},
        "loud": {"like": "latch", "brightness": 90},
        "party": {"effect": "party", "fallback": "loud"},
        "// a note": {"ignored": True}})
    assert resolved["latch"] == {**RED, "pattern": "count", "count_from": "n", "flash_s": 0.3, "gap_s": 0.3, "pause_s": 2}
    assert resolved["loud"]["brightness"] == 90 and resolved["loud"]["pattern"] == "count"
    assert resolved["party"]["fallback"] == resolved["loud"]
    assert list(resolved) == ["stopped", "latch", "loud", "party"]


@pytest.mark.parametrize(("listed", "why"), [
    ({"a": {"like": "b"}, "b": {"like": "a"}}, "copy each other"),
    ({"a": {"like": "gone"}}, "'gone' that is not listed"),
    ({"a": {"white": True, "hue": 3, "brightness": 5}}, "one of"),
    ({"a": {}}, "states none"),
    ({"a": {"hue": 400, "brightness": 5}}, "0-360"),
    ({"a": {"kelvin": 5600}}, "needs a brightness"),
    ({"a": {"kelvin": 5600, "brightness": 0}}, "1-100"),
    ({"a": {"off": True, "brightness": 5}}, "dark has no brightness"),
    ({"a": {"white": True, "sat": 50}}, "sat belongs to a colour"),
    ({"a": {"white": True, "pattern": "strobe"}}, "no pattern 'strobe'"),
    ({"a": {"white": True, "pattern": "blink"}}, "blink needs period_s"),
    ({"a": {"white": True, "pattern": "blink", "period_s": 2, "duty": 1}}, "between 0 and 1"),
    ({"a": {"white": True, "period_s": 2}}, "period_s is not a field"),
    ({"a": {"off": True, "pattern": "breathe", "period_s": 2, "low": 5}}, "plays a lit tone"),
    ({"a": {"white": True, "pattern": "ramp", "from": "t", "stops": [[1, RED], [2, RED]]}}, "white is not a field"),
    ({"a": {"pattern": "ramp", "from": "t", "stops": [[1, RED]]}}, "two stops or more"),
    ({"a": {"pattern": "ramp", "from": "t", "stops": [[2, RED], [1, RED]]}}, "must rise"),
    ({"a": {"pattern": "ramp", "from": "t", "stops": [[1, RED], [2, {"white": True}]]}}, "all white or all colour"),
    ({"a": {"pattern": "ramp", "from": "t", "stops": [[1, RED], [2, {"off": True}]]}}, "through dark"),
    ({"a": {"pattern": "cycle", "step_s": 1, "tones": [RED]}}, "two tones or more"),
    ({"a": {"effect": "party"}}, "needs a fallback"),
    ({"a": {"effect": "party", "fallback": "b", "speed": 11}, "b": RED}, "speed 11: 1-10"),
    ({"a": {"effect": "party", "fallback": "b", "brightness": 0}, "b": RED}, "brightness 0: 1-100"),
    ({"a": {"effect": "party", "fallback": "b", "hue": 3}, "b": RED}, "hue is not a field"),
    ({"a": {"effect": "party", "fallback": "a"}}, "copy each other"),
])
def test_a_look_that_cannot_be_shown_is_refused(listed, why):
    with pytest.raises(looks.LookError, match=why):
        looks.resolve(listed)


def test_a_refusal_names_the_look():
    with pytest.raises(looks.LookError, match="^dim: brightness 0"):
        looks.resolve({"dim": {"hue": 1, "brightness": 0}})


def test_the_first_frames_are_the_looks_changes():
    blink = {"white": True, "pattern": "blink", "period_s": 2}
    assert looks.frames(blink, {}, WHITE, seconds=2.5) == [(0.0, LAMP_WHITE), (1.0, looks.DARK), (2.0, LAMP_WHITE)]
    assert looks.frames({"white": True}, {}, WHITE) == [(0.0, LAMP_WHITE)]


def test_every_tone_a_look_can_show_is_listed_for_the_models_check():
    cycle = {"pattern": "cycle", "step_s": 1, "tones": [RED, {"white": True}]}
    assert looks.tones(cycle, WHITE) == [RED, LAMP_WHITE]
    assert looks.tones({"effect": "party", "fallback": cycle}, WHITE) == [RED, LAMP_WHITE]
    assert looks.tones({**RED, "pattern": "breathe", "period_s": 2, "low": 5}, WHITE) == [RED, {**RED, "brightness": 5}]


def test_only_a_solid_look_is_one_tone():
    assert not looks.patterned(RED) and not looks.patterned({"off": True})
    assert looks.patterned({**RED, "pattern": "blink", "period_s": 1})
    assert looks.patterned({"effect": "party", "fallback": RED})


def test_a_look_reads_as_one_line():
    assert looks.describe({"white": True}) == "the lamp's white"
    assert looks.describe({**RED, "pattern": "blink", "period_s": 2}) == "hue 0 sat 100 at 40%, blinking: 1 s of every 2 s"
    assert "the lamp's party effect, or: hue 0" in looks.describe({"effect": "party", "fallback": RED})
    assert looks.text(looks.DARK) == "dark" and looks.text(LAMP_WHITE) == "white 5600 K at 50%"
