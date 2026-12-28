"""Rules (scripts/lib/tatbot_light_rules.py): facts and their expiry, conditions, which rule wins, what the
config refuses, and that the shipped rules for the end-effector lamp show what the drawing session's own light
code showed. No lamp."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/lib"))
import tatbot_light as light  # noqa: E402
import tatbot_light_looks as looks  # noqa: E402
import tatbot_light_rules as rules  # noqa: E402

CONFIG = rules.load()
EE = CONFIG.lamps["ee"]
NOW = 1000.0
STATES = {"white": {"kelvin": 5600, "brightness": 50}, "evening": {"hue": 38, "sat": 85, "brightness": 25},
          "stopped": {"hue": 0, "sat": 100, "brightness": 40}, "waiting": {"hue": 35, "sat": 100, "brightness": 40},
          "off": looks.DARK}
HUES = {38: "evening", 0: "stopped", 35: "waiting"}


def place(layer: str, show: str | None = None) -> int:
    """Where the shipped rule of that layer and look sits in the end-effector lamp's list, from 1."""
    return next(i for i, rule in enumerate(EE["rules"], 1) if rule["layer"] == layer and rule.get("show") == show)


def rule(layer: str, show: str) -> dict:
    return EE["rules"][place(layer, show) - 1]


def chosen(hour: float = 12.0, **facts) -> rules.Choice | None:
    """The rule that wins when the session reports `facts` during a goal."""
    told = rules.Facts()
    told.put("session", {"goal": True, **facts}, NOW, ttl_s=2.0)
    told.put("service", {"hour": hour, **{k: v for k, v in facts.items() if "." in k}}, NOW)
    return rules.choose(EE["rules"], CONFIG.looks, told, NOW)


def strip(look: dict, facts: dict, seconds: float) -> str:
    """The look as the service plays it, a character each tenth of a second: # lit, . dark."""
    steps = round(seconds / 0.1)
    return "".join("." if looks.tone_at(look, round(i * 0.1, 6), facts, EE["white"]) == looks.DARK else "#"
                   for i in range(steps))


def session_facts(goal: bool, stopped: bool, waiting: bool, idle_s: float, sheet_away: bool, hour: float) -> rules.Facts:
    """The facts as the session and the service would have sent them, the last goal `idle_s` ago."""
    facts = rules.Facts()
    if not goal and math.isfinite(idle_s):
        facts.put("session", {"goal": True}, NOW - idle_s, ttl_s=0.0)
    facts.put("session", {"goal": goal, "stopped": "estop" if stopped else None,
                          "waiting": "uncertain" if waiting else None, "sheet_away": sheet_away}, NOW, ttl_s=2.0)
    facts.put("service", {"hour": hour}, NOW)
    return facts


def state(goal, stopped, waiting, idle_s, *, sheet_away=False, blink_on=True, evening=False) -> str:
    """What the shipped rules show, as the name the session's own `wanted()` gave that state: its colour, whatever
    the pattern that now plays it (the waiting amber breathes)."""
    facts = session_facts(goal, stopped, waiting, idle_s, sheet_away, hour=19.0 if evening else 12.0)
    choice = rules.choose(EE["rules"], CONFIG.looks, facts, NOW)
    if choice is None:
        return "off"
    shown = looks.tone_at(choice.look, 0.5 if blink_on else 1.5, facts.values(NOW), EE["white"])
    if shown == looks.DARK:
        return "off"
    return HUES[shown["hue"]] if "hue" in shown else "white"


# Every row of the session's test_wanted as it stood before the rules replaced wanted(): (a goal runs, an arm
# is stopped, an executor waits on a decision, seconds since the last goal, the state).
@pytest.mark.parametrize(("goal", "stopped", "waiting", "idle_s", "wanted"), [
    (True, False, False, 0.0, "white"),
    (False, False, False, 59.0, "white"),        # lingers between back-to-back goals
    (False, False, False, 60.0, "off"),
    (True, True, True, 0.0, "stopped"),          # a latched wait is a stop, not a question
    (True, False, True, 0.0, "waiting"),
    (False, True, False, 600.0, "off"),          # an e-stop pressed overnight does not keep it lit
])
def test_the_shipped_rules_show_what_wanted_showed(goal, stopped, waiting, idle_s, wanted):
    assert state(goal, stopped, waiting, idle_s) == wanted


@pytest.mark.parametrize(("goal", "stopped", "waiting", "idle_s", "wanted"), [
    (True, False, False, 0.0, "evening"),
    (False, False, False, 59.0, "evening"),
    (False, False, False, 60.0, "off"),
    (True, True, False, 0.0, "stopped"),
    (True, False, True, 0.0, "waiting"),
])
def test_in_the_evening_the_work_light_is_the_evening_tone(goal, stopped, waiting, idle_s, wanted):
    assert state(goal, stopped, waiting, idle_s, evening=True) == wanted


@pytest.mark.parametrize(("evening", "blink_on", "wanted"), [
    (False, True, "white"), (False, False, "off"), (True, True, "evening"), (True, False, "off")])
def test_a_sheet_that_is_away_blinks_the_work_light(evening, blink_on, wanted):
    assert state(True, False, False, 0.0, sheet_away=True, blink_on=blink_on, evening=evening) == wanted


def test_a_stop_or_a_question_outranks_the_blink():
    assert state(True, True, False, 0.0, sheet_away=True, blink_on=False) == "stopped"
    assert state(True, False, True, 0.0, sheet_away=True, blink_on=False) == "waiting"


def test_a_reading_is_white_whatever_else_holds():
    facts = session_facts(True, True, True, 0.0, True, hour=19.0)
    facts.put("service", {"hour": 19.0, "reading": True}, NOW)
    choice = rules.choose(EE["rules"], CONFIG.looks, facts, NOW)
    assert (choice.layer, choice.name, choice.rule) == ("reading", "white", 1)


def test_a_latch_flashes_its_reasons_number_tens_long_and_units_short():
    stall = chosen(stopped="stall", latch_reason=4)
    assert (stall.layer, stall.name, stall.rule) == ("fault", "latch", place("fault", "latch"))
    assert strip(stall.look, {"latch_reason": 4}, 3.6) == "###...###...###...###..............."      # four, then the pause
    assert strip(stall.look, {"latch_reason": 11}, 3.0) == "#########...###..............."            # a ten and a one
    assert strip(stall.look, {"latch_reason": 1}, 1.8) == "###..............."
    assert looks.tone_at(stall.look, 0.0, {"latch_reason": 4}, EE["white"]) == STATES["stopped"]


def test_a_controller_error_has_its_own_flash_latched_or_not():
    for latch_reason in (8, 0):
        halted = chosen(stopped="controller_error", latch_reason=latch_reason)
        assert (halted.layer, halted.name) == ("fault", "controller")
    assert strip(halted.look, {}, 1.6) == "##......##......"


def test_any_other_stop_is_the_steady_red():
    for why in ("estop", "latched"):
        halted = chosen(stopped=why, latch_reason=0)
        assert (halted.layer, halted.name) == ("fault", "stopped") and not looks.patterned(halted.look)


def test_no_fault_flash_is_faster_than_three_a_second():
    for name in ("latch", "controller"):
        look = CONFIG.looks[name]
        period = look["period_s"] if look["pattern"] == "blink" else look["flash_s"] + look["gap_s"]
        assert 1 / period < 3, name


def test_a_hot_arm_takes_the_work_light_from_amber_to_red():
    assert chosen(**{"robot.temp_c": 39.0}).name == "white"          # the warmest two weeks of flight logs read
    assert chosen(**{"robot.temp_c": 40.0}).name == "white"
    hot = chosen(**{"robot.temp_c": 47.5})
    assert (hot.layer, hot.name) == ("work", "hot")
    assert looks.tone_at(hot.look, 0.0, {"robot.temp_c": 47.5}, EE["white"]) == {"hue": 22, "sat": 100, "brightness": 40}
    assert looks.tone_at(hot.look, 0.0, {"robot.temp_c": 80.0}, EE["white"]) == {"hue": 0, "sat": 100, "brightness": 45}
    assert chosen(hour=19.0, **{"robot.temp_c": 47.5}).name == "hot"     # in the evening too
    told = rules.Facts()
    told.put("session", {"goal": True}, NOW)
    told.put("service", {"hour": 12.0, "robot.temp_c": 47.5, "reading": True}, NOW)
    assert rules.choose(EE["rules"], CONFIG.looks, told, NOW).name == "white"       # a reading stays white


def test_waiting_breathes_in_amber():
    waiting = chosen(waiting="pause")
    assert (waiting.layer, waiting.name) == ("ask", "waiting")
    breath = [looks.tone_at(waiting.look, t, {}, EE["white"]) for t in (0.0, 0.75, 1.5, 2.25, 3.0)]
    assert [tone["brightness"] for tone in breath] == [40, 25, 10, 25, 40] and {tone["hue"] for tone in breath} == {35}


def test_party_is_the_lamps_own_effect_and_a_cycle_of_hues_without_it():
    party = CONFIG.looks["party"]
    assert looks.tone_at(party, 0.0, {}, EE["white"], effects=("party",)) == {"effect": "party"}
    hues = [looks.tone_at(party, round(i * 0.4, 6), {}, EE["white"])["hue"] for i in range(7)]
    assert hues == [0, 60, 120, 180, 240, 300, 0]
    assert "party" in light.driver.RANGES[EE["model"]]["effects"]
    with pytest.raises(rules.ConfigError, match="white only"):
        rules.check_look_for("party", party, CONFIG.lamps["station"])


def test_every_shipped_look_is_one_the_end_effector_lamp_can_take():
    for name, look in CONFIG.looks.items():
        rules.check_look_for(name, look, EE)


def test_a_claim_sits_under_reading_fault_and_ask_and_over_work():
    claim = rules.Claim("party", {"hue": 300, "brightness": 60})
    idle = rules.Facts()
    assert rules.choose(EE["rules"], CONFIG.looks, idle, NOW) is None
    chosen = rules.choose(EE["rules"], CONFIG.looks, idle, NOW, claim)
    assert (chosen.layer, chosen.name, chosen.look, chosen.when) == ("manual", "party", claim.look, "claimed")
    working = session_facts(True, False, False, 0.0, False, hour=12.0)
    assert rules.choose(EE["rules"], CONFIG.looks, working, NOW, claim).layer == "manual"
    for stopped, waiting, layer in ((True, False, "fault"), (False, True, "ask")):
        facts = session_facts(True, stopped, waiting, 0.0, False, hour=12.0)
        assert rules.choose(EE["rules"], CONFIG.looks, facts, NOW, claim).layer == layer


def test_a_source_sends_its_whole_set_and_loses_it_when_it_stops():
    facts = rules.Facts()
    facts.put("session", {"goal": True, "run_id": "r1"}, 0.0, ttl_s=2.0)
    facts.put("service", {"hour": 9.5}, 0.0)
    assert facts.values(1.9) == {"goal": True, "hour": 9.5, "run_id": "r1"}
    assert facts.values(2.0) == {"hour": 9.5}                   # the session stopped sending: its facts expired
    facts.put("session", {"goal": False}, 3.0, ttl_s=2.0)
    assert facts.value("run_id", 3.0) is None                   # and what it no longer names is gone at once


def test_when_a_fact_was_last_true_outlives_its_source_until_a_goodbye():
    facts = rules.Facts()
    facts.put("session", {"goal": True}, 0.0, ttl_s=2.0)
    lit = {"fact": "goal", "within_s": 60}
    assert facts.since_true("goal", 1.0) == 0.0
    assert rules.holds(lit, facts, 59.9) and not rules.holds(lit, facts, 60.0)      # a session that died: the linger
    assert facts.since_true("never", 5.0) is None and not rules.holds({"fact": "never", "within_s": 9}, facts, 5.0)
    facts.bye("session")
    assert not rules.holds(lit, facts, 3.0)                     # one that said goodbye: dark at once


@pytest.mark.parametrize(("when", "holds"), [
    ({"fact": "goal"}, True),
    ({"fact": "waiting"}, False),                 # reported as None
    ({"fact": "absent"}, False),
    ({"fact": "stopped", "is": "stall"}, True),
    ({"fact": "stopped", "is": "estop"}, False),
    ({"fact": "stopped", "in": ["estop", "stall"]}, True),
    ({"fact": "temp", "above": 40}, True),
    ({"fact": "temp", "above": 41.5}, False),
    ({"fact": "temp", "below": 50, "above": 40}, True),
    ({"fact": "temp", "below": 41}, False),
    ({"fact": "stopped", "above": 1}, False),     # a word is no number
    ({"fact": "goal", "above": 0}, False),        # nor is a truth value
    ({"hours": [17, 7]}, True),
    ({"hours": [7, 17]}, False),
    ({"hours": [22, 23]}, False),
    ({"all": [{"fact": "goal"}, {"hours": [17, 7]}]}, True),
    ({"all": [{"fact": "goal"}, {"fact": "waiting"}]}, False),
    ({"any": [{"fact": "waiting"}, {"fact": "goal"}]}, True),
    ({"not": {"fact": "waiting"}}, True),
])
def test_conditions(when, holds):
    facts = rules.Facts()
    facts.put("test", {"goal": True, "waiting": None, "stopped": "stall", "temp": 41.5, "hour": 21.0}, NOW)
    rules.check_when(when)
    assert rules.holds(when, facts, NOW) is holds


@pytest.mark.parametrize(("hour", "evening"), [(16.99, False), (17.0, True), (23.5, True), (0.0, True), (6.99, True),
                                               (7.0, False), (12.0, False)])
def test_hours_that_span_midnight(hour, evening):
    facts = rules.Facts()
    facts.put("service", {"hour": hour}, NOW)
    assert rules.holds({"hours": [17, 7]}, facts, NOW) is evening


def test_a_condition_reads_as_words():
    assert rules.phrase(rule("fault", "stopped")["when"]) == "stopped and goal within 60 s"
    assert rules.phrase(rule("work", "evening")["when"]) == "goal within 60 s and 17:00 to 07:00"
    assert rules.phrase(rule("fault", "controller")["when"]) == "stopped is controller_error and goal within 60 s"
    assert rules.phrase({"any": [{"fact": "temp", "above": 40, "below": 60}, {"not": {"fact": "stopped", "is": "stall"}}]}) \
        == "temp above 40 and below 60 or not (stopped is stall)"
    assert rules.phrase({"all": [{"any": [{"fact": "a"}, {"fact": "b"}]}, {"hours": [6.5, 9]}]}) == "(a or b) and 06:30 to 09:00"
    assert rules.phrase(None) == "always"


def test_an_hour_a_minute_short_of_the_next_does_not_read_as_sixty_minutes():
    """8.995 is nine o'clock, not 08:60, and the end of the day stays 24:00."""
    assert rules.phrase({"hours": [8.995, 9.5]}) == "09:00 to 09:30"
    assert rules.phrase({"hours": [23.995, 24]}) == "24:00 to 24:00"


def test_a_rule_with_no_condition_always_holds():
    always = [{"layer": "idle", "show": "evening"}]
    chosen = rules.choose(always, CONFIG.looks, rules.Facts(), NOW)
    assert (chosen.name, chosen.when) == ("evening", "always")


def raw(**changes) -> dict:
    listed = json.loads(rules.CONFIG.read_text())
    listed["lamps"]["ee"].update(changes.pop("ee", {}))
    listed["lamps"]["station"].update(changes.pop("station", {}))
    return {**listed, **changes}


@pytest.mark.parametrize(("changes", "why"), [
    ({"ee": {"rules": [{"layer": "work", "show": "gone"}]}}, "lamp ee: rule 1: it shows one of the listed looks"),
    ({"ee": {"rules": [{"layer": "a", "claims": True}, {"layer": "b", "claims": True}]}}, "one `claims` rule at most"),
    ({"ee": {"rules": [{"layer": "a", "claims": True, "show": "white"}]}}, "rule 1: it shows one of"),
    ({"ee": {"rules": [{"show": "white"}]}}, "rule 1: a rule has a layer"),
    ({"ee": {"rules": [{"layer": "a", "show": "white", "when": {"fact": "goal", "is": 1, "in": [1]}}]}}, "one test to a condition"),
    ({"ee": {"rules": [{"layer": "a", "show": "white", "when": {"hours": [17]}}]}}, "hours are"),
    ({"ee": {"rules": [{"layer": "a", "show": "white", "when": {"fact": "goal", "hours": [1, 2]}}]}}, "is one of fact, hours"),
    ({"ee": {"rules": [{"layer": "a", "show": "white", "when": {"all": []}}]}}, "take a list"),
    ({"ee": {"rules": [{"layer": "a", "show": "white", "when": {"fact": "t", "above": "hot"}}]}}, "above is a number"),
    ({"station": {"rules": [{"layer": "a", "show": "stopped"}]}}, "lamp station: rule 1: look stopped: litra-glow is white only"),
    ({"ee": {"model": "torch"}}, "lamp ee: model 'torch'"),
    ({"ee": {"white": {"brightness": 50}}}, "white needs a brightness and a kelvin"),
    ({"ee": {"white": {"brightness": 50, "kelvin": 900}}}, "white: neewer-rgb62: 900 K"),
    ({"ee": {"ble_name": ""}}, "needs the ble_name"),
    ({"ee": {"rule": []}}, "rule is not a field of a lamp"),
    ({"looks": {"white": {"white": True, "pattern": "strobe"}}}, "looks: white: no pattern"),
    ({"service": {"port": "7646"}}, "is not a port"),
    ({"timezone": "Mars/Olympus"}, "is not a zone"),
    ({"lamps": {}}, "lists no lamp"),
    ({"lights": {}}, "lights is not a section"),
])
def test_a_config_that_cannot_be_is_refused(changes, why):
    with pytest.raises(rules.ConfigError, match=why):
        rules.parse(raw(**changes))


def test_the_shipped_config_loads_with_a_zone_or_without():
    # The fleet's nodes keep different clocks, so the shipped config states the rig's zone.
    assert CONFIG.timezone and CONFIG.port == 7646
    assert list(CONFIG.ruled()) == ["ee"] and list(CONFIG.ruled(roles=["station"])) == []
    assert rules.parse(raw(timezone="Asia/Tokyo")).timezone == "Asia/Tokyo"
    assert rules.parse({key: value for key, value in raw().items() if key != "timezone"}).timezone is None


def test_the_hour_is_read_in_the_stated_zone():
    noon_utc = 1_700_000_000 - 1_700_000_000 % 86400 + 12 * 3600
    assert rules.local_hour("UTC", noon_utc) == 12.0
    assert rules.local_hour("Asia/Tokyo", noon_utc + 1800) == 21.5
    assert rules.local_hour("America/Chicago", noon_utc) == 6.0
    assert rules.local_hour("America/Chicago", noon_utc + 200 * 86400) == 7.0  # under daylight saving


def explain(capsys, *args) -> dict:
    assert light.main(["--json", "explain", *args]) == 0
    return json.loads(capsys.readouterr().out)


def test_explain_names_the_winning_rule_and_what_the_lamp_is_sent(capsys):
    work = explain(capsys, "ee", "--fact", "goal=true", "--hour", "19")["lamps"]["ee"]
    assert (work["layer"], work["look"], work["rule"], work["when"]) == (
        "work", "evening", place("work", "evening"), "goal within 60 s and 17:00 to 07:00")
    assert work["frames"] == [{"t": 0.0, "tone": STATES["evening"], "shows": "hue 38 sat 85 at 25%",
                               "wire": ["78 81 01 01 fb", "78 86 04 26 00 55 19 96"]}]
    reading = explain(capsys, "ee", "--fact", "goal=true", "--fact", "reading=true", "--hour", "19")["lamps"]["ee"]
    assert (reading["layer"], reading["look"]) == ("reading", "white")
    assert reading["frames"][0]["wire"] == ["78 81 01 01 fb", "78 87 05 0a 38 32 00 00 78"]


def test_explain_reads_facts_as_they_are_reported(capsys):
    said = explain(capsys, "--fact", "goal", "--fact", "stopped=stall", "--fact", "latch_reason=4", "--fact", "hour=3.5")
    assert said["facts"] == {"goal": True, "hour": 3.5, "latch_reason": 4, "stopped": "stall"}
    assert said["lamps"]["ee"]["layer"] == "fault"
    assert explain(capsys, "ee", "--hour", "12")["lamps"]["ee"] == {"rule": None, "look": "dark"}


def test_explain_shows_a_blink_as_the_frames_it_sends(capsys):
    assert light.main(["explain", "ee", "--fact", "goal", "--fact", "sheet_away", "--hour", "12"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"ee       rule {place('ask', 'white-blink')}, layer ask: sheet_away; shows white-blink"
    assert [line.split()[:3] for line in lines[1:4]] == [["0.0", "s", "white"], ["1.0", "s", "dark"], ["2.0", "s", "white"]]
    assert lines[2].endswith("78 81 01 02 fc") and lines[3].endswith("78 81 01 01 fb  78 87 05 0a 38 32 00 00 78")


def test_explain_refuses_a_lamp_without_rules(capsys):
    assert light.main(["explain", "station"]) == 2
    assert "station has no rules" in capsys.readouterr().err


def test_looks_lists_every_look(capsys):
    assert light.main(["looks"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in listed] == list(CONFIG.looks)
    assert "white-blink    the lamp's white, blinking: 1 s of every 2 s" in listed
