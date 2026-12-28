"""tatbot light: the lights' wire formats, the settings each takes, and where each is driven
(scripts/lib/tatbot_light.py, scripts/lib/tatbot_light_driver.py)."""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/lib"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / f"scripts/lib/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = _load("tatbot_light_driver")
light = _load("tatbot_light")

NODES = {"armnode": {"ssh": "arm@arm-host", "roles": ["ros"]},
         "screen": {"ssh": "me@screen-host", "roles": ["station"]}}


# The Neewer frames below are the bytes an RGB62 obeyed, read on the overhead camera.
@pytest.mark.parametrize(("frames", "wire"), [
    (driver.neewer_frames(True), ["78 81 01 01 fb"]),
    (driver.neewer_frames(False), ["78 81 01 02 fc"]),
    (driver.neewer_frames(True, 100, 5600), ["78 81 01 01 fb", "78 87 05 64 38 32 00 00 d2"]),
    (driver.neewer_frames(True, 20, 3200), ["78 81 01 01 fb", "78 87 05 14 20 32 00 00 6a"]),
    (driver.neewer_frames(True, 100, hue=0, sat=100), ["78 81 01 01 fb", "78 86 04 00 00 64 64 ca"]),
    (driver.neewer_frames(True, 100, hue=240, sat=100), ["78 81 01 01 fb", "78 86 04 f0 00 64 64 ba"]),
])
def test_neewer_frames_match_what_the_light_obeyed(frames, wire):
    assert [f.hex(" ") for f in frames] == wire


def test_neewer_hue_past_255_is_little_endian():
    assert driver.neewer_frames(True, 50, hue=300, sat=80)[1].hex(" ") == "78 86 04 2c 01 50 32 b1"


def test_litra_requests_are_padded_reports():
    assert driver.litra_request(0x1C, 1) == bytes.fromhex("11ff041c01") + bytes(15)
    assert len(driver.litra_request(0x01)) == 20


def test_litra_brightness_spans_its_lumens():
    assert (driver.litra_lumens(1), driver.litra_lumens(100)) == (22, 250)
    assert driver.litra_percent(driver.litra_lumens(40)) == 40


@pytest.mark.parametrize(("model", "values", "why"), [
    ("litra-glow", {"brightness": 0}, "1-100"),
    ("litra-glow", {"kelvin": 8000}, "2700-6500"),
    ("litra-glow", {"hue": 120}, "white only"),
    ("neewer-rgb62", {"kelvin": 2000}, "2500-8500"),
    ("neewer-rgb62", {"sat": 50}, "needs --hue"),
    ("neewer-rgb62", {"hue": 400}, "0-360"),
    ("neewer-rgb62", {"hue": 120, "kelvin": 5600}, "give one"),
])
def test_settings_a_model_cannot_take_are_refused(model, values, why):
    chosen = {"brightness": None, "kelvin": None, "hue": None, "sat": None, **values}
    with pytest.raises(driver.BadSettingError, match=why):
        driver.check_settings(model, **chosen)


def test_the_inventory_names_known_models_and_roles():
    lamps = light.rules.load().lamps
    assert lamps, "config/lights.json lists no lamp"
    for name, entry in lamps.items():
        assert entry["model"] in driver.MODELS, name
        assert entry["role"], name
        white = entry["white"]
        driver.check_settings(entry["model"], white["brightness"], white["kelvin"], None, None)
        if entry["model"] == "neewer-rgb62":
            assert entry["ble_name"], name


def config(lamps: dict):
    return light.rules.Config(lamps, {}, 7646, None)


WHITE = {"kelvin": 5600, "brightness": 50}
RED = {"hue": 0, "sat": 100, "brightness": 40}
DARK = {"off": True}


def wire(model: str, tone: dict, shown: dict | None = None) -> list[str]:
    return [frame.hex(" ") for frame in driver.tone_frames(model, tone, shown)]


def test_a_neewer_is_sent_only_what_changes_and_the_switch_only_when_leaving_dark():
    on, off = "78 81 01 01 fb", "78 81 01 02 fc"
    white, red = "78 87 05 32 38 32 00 00 a0", "78 86 04 00 00 64 28 8e"
    assert wire("neewer-rgb62", WHITE) == [on, white]             # its state is not known: the switch goes first
    assert wire("neewer-rgb62", WHITE, DARK) == [on, white]
    assert wire("neewer-rgb62", RED, WHITE) == [red]
    assert wire("neewer-rgb62", RED, RED) == wire("neewer-rgb62", DARK, DARK) == []
    assert wire("neewer-rgb62", DARK, RED) == wire("neewer-rgb62", DARK) == [off]


def test_a_litra_is_sent_only_what_changes():
    def report(*head: int) -> str:
        return driver.litra_request(*head).hex(" ")

    lumens, kelvin = driver.litra_lumens(50).to_bytes(2, "big"), (5600).to_bytes(2, "big")
    assert wire("litra-glow", WHITE) == [report(0x4C, *lumens), report(0x9C, *kelvin), report(0x1C, 1)]
    assert wire("litra-glow", {**WHITE, "brightness": 20}, WHITE) == [report(0x4C, *driver.litra_lumens(20).to_bytes(2, "big"))]
    assert wire("litra-glow", DARK, WHITE) == [report(0x1C, 0)]
    assert wire("litra-glow", WHITE, WHITE) == []


def _on(**stated):
    return SimpleNamespace(**{"action": "on", "brightness": None, "kelvin": None, "hue": None, "sat": None,
                              "for_s": None, **stated})


def test_on_fills_in_the_configured_white():
    entry = {"white": {"brightness": 50, "kelvin": 5600}}
    assert light.settings(entry, _on()) == {"brightness": 50, "kelvin": 5600, "hue": None, "sat": None}
    assert light.settings(entry, _on(brightness=80))["kelvin"] == 5600
    assert light.settings(entry, _on(hue=240)) == {"brightness": 50, "kelvin": None, "hue": 240, "sat": None}


LAMPS = light.rules.load()
EE, STATION = LAMPS.lamps["ee"], LAMPS.lamps["station"]
SERVED = ["neewer-rgb62", "--ble-name", "NEEWER-RGB62", "--service", "7646", "--lamp", "ee"]


def asked(lamp_name: str, **stated) -> list[str]:
    return light.driver_args(LAMPS, lamp_name, LAMPS.lamps[lamp_name], _on(**stated))


def test_driver_args_carry_the_bluetooth_name_and_stated_values():
    unruled = {"model": "neewer-rgb62", "ble_name": "NEEWER-RGB62", "white": EE["white"]}
    assert light.driver_args(LAMPS, "spare", unruled, _on(brightness=60)) == [
        "neewer-rgb62", "--ble-name", "NEEWER-RGB62", "on", "--brightness", "60", "--kelvin", "5600"]
    assert asked("station", action="off") == ["litra-glow", "off"]
    assert asked("station", action="status") == ["litra-glow", "status"]


def test_a_lamp_with_rules_is_asked_through_its_nodes_service():
    assert asked("ee", action="status") == [*SERVED, "status"]
    assert asked("ee", action="auto") == [*SERVED, "auto"]
    assert asked("ee", action="off", for_s=600.0) == [*SERVED, "off", "--for-s", "600.0"]
    assert asked("ee", hue=240) == [*SERVED, "on", "--brightness", "10", "--hue", "240"]


def test_show_hands_over_a_tone_or_the_look_itself():
    assert asked("ee", action="show", look="stopped", for_s=90.0) == [
        *SERVED, "on", "--hue", "0", "--sat", "100", "--brightness", "40", "--name", "stopped", "--for-s", "90.0"]
    assert asked("ee", action="show", look="white") == [
        *SERVED, "on", "--kelvin", "5600", "--brightness", "10", "--name", "white"]
    blink = asked("ee", action="show", look="white-blink")
    assert blink[:-3] == [*SERVED, "on", "--look"] and blink[-2:] == ["--name", "white-blink"]
    assert json.loads(blink[-3]) == LAMPS.looks["white-blink"]            # standing alone: the service needs no config
    assert asked("station", action="show", look="white") == [
        "litra-glow", "on", "--kelvin", "5600", "--brightness", "40", "--name", "white"]


@pytest.mark.parametrize(("stated", "why"), [
    ({"action": "show", "look": "sunrise"}, "no look sunrise"),
    ({"hue": 400}, "0-360"),
])
def test_what_a_lamp_cannot_show_is_refused_before_anything_is_sent(stated, why):
    with pytest.raises((light.UnknownLightError, light.driver.BadSettingError), match=why):
        asked("ee", **stated)


def test_a_colour_look_is_refused_for_a_white_lamp():
    with pytest.raises(light.rules.ConfigError, match="look stopped: litra-glow is white only"):
        asked("station", action="show", look="stopped")


@pytest.mark.parametrize(("stated", "is_s"), [("90", 90.0), ("90s", 90.0), ("10m", 600.0), ("2h", 7200.0), ("0.5m", 30.0)])
def test_a_claims_length_is_read_in_seconds_minutes_or_hours(stated, is_s):
    assert light.seconds(stated) == is_s


@pytest.mark.parametrize("stated", ["soon", "", "-5", "0", "m", "nan", "inf"])
def test_a_claims_length_that_is_no_time_is_refused(stated):
    with pytest.raises(light.argparse.ArgumentTypeError, match="not a time"):
        light.seconds(stated)


def test_auto_takes_only_lamps_with_rules():
    assert list(light.pick_ruled(LAMPS, [])) == ["ee"]
    with pytest.raises(light.UnknownLightError, match="station has no rules"):
        light.pick_ruled(LAMPS, ["station"])


SERVICE = {"revision": "abc123"}
SERVED_EE = {"model": "neewer-rgb62", "look": "white", "layer": "work", "rule": 8, "when": "goal within 60 s",
             "since": "2026-12-11T00:00:00Z", "shows": "white 5600 K at 50%", "link": "sound", "link_error": None,
             "claim": None}


def test_a_services_answer_becomes_the_lamps_own_account():
    reply = {"schema": "tatbot.light/1", "ok": True, "service": SERVICE, "lamps": {"ee": SERVED_EE}, "facts": {"goal": True}}
    assert light.account("ee", 0, reply) == (0, {**SERVED_EE, "service": SERVICE, "facts": {"goal": True}})
    assert light.account("spare", 0, reply) == (1, {"service": SERVICE, "error": "the light service on its node does not drive it"})
    refused = {"schema": "tatbot.light/1", "ok": False, "service": SERVICE, "error": "900 K is outside 2500-8500 K"}
    assert light.account("ee", 1, refused) == (1, {"service": SERVICE, "error": "900 K is outside 2500-8500 K"})
    assert light.account("ee", 5, {"model": "neewer-rgb62", "error": "not advertising"}) == (
        5, {"model": "neewer-rgb62", "error": "not advertising"})


@pytest.mark.parametrize(("result", "line"), [
    (SERVED_EE, "white, rule 8 (work): goal within 60 s; link sound"),
    ({**SERVED_EE, "look": "dark", "rule": None, "layer": None, "when": "no rule holds", "link": "lost",
      "link_error": "NEEWER-RGB62 is not advertising"}, "dark, no rule holds; link lost (NEEWER-RGB62 is not advertising)"),
    ({**SERVED_EE, "look": "stopped", "layer": "manual", "rule": 6, "when": "claimed",
      "claim": {"look": "stopped", "ends_in_s": 541.2}}, "stopped, rule 6 (manual): claimed; link sound; claimed: stopped for 541 s more"),
    ({"model": "neewer-rgb62", "rssi": -60, "held": False, "service": None}, "advertising at -60 dBm; no light service answers on its node"),
    ({"model": "neewer-rgb62", "rssi": None, "held": True, "sent": ["78"]}, "connected, held by another link, sent 1 frame(s)"),
    ({"model": "neewer-rgb62", "service": None, "note": "no light service answers on this node: nothing holds a claim"},
     "no light service answers on this node: nothing holds a claim"),
])
def test_each_result_reads_as_one_line(result, line):
    assert light.describe("ee", EE, result) == "ee       neewer-rgb62  " + line


def driver_main(capsys, *argv: str) -> tuple[int, dict]:
    code = driver.main(list(argv))
    return code, json.loads(capsys.readouterr().out)


def test_with_no_service_the_driver_refuses_what_only_a_service_can_play(capsys, monkeypatch):
    monkeypatch.setattr(driver, "ask_service", lambda port, request: None)
    code, said = driver_main(capsys, "neewer-rgb62", "--ble-name", "N", "--service", "7646", "--lamp", "ee",
                             "on", "--look", '{"white": true, "pattern": "blink", "period_s": 2}', "--name", "white-blink")
    assert code == 2 and "needs the light service" in said["error"]
    code, said = driver_main(capsys, "neewer-rgb62", "--ble-name", "N", "--service", "7646", "--lamp", "ee", "auto")
    assert code == 0 and said["service"] is None and "nothing holds a claim" in said["note"]
    code, said = driver_main(capsys, "neewer-rgb62", "--ble-name", "N", "--service", "7646", "status")
    assert code == 2 and said["error"] == "--service needs --lamp"


def test_the_driver_asks_the_service_for_what_its_arguments_say(capsys, monkeypatch):
    asked_for = []
    monkeypatch.setattr(driver, "ask_service", lambda port, request: asked_for.append((port, request)) or {"ok": True})
    head = ("neewer-rgb62", "--ble-name", "N", "--service", "7646", "--lamp", "ee")
    assert driver_main(capsys, *head, "status") == (0, {"ok": True})
    driver_main(capsys, *head, "auto")
    driver_main(capsys, *head, "off", "--for-s", "30")
    driver_main(capsys, *head, "on", "--brightness", "40", "--hue", "0", "--name", "stopped")
    driver_main(capsys, *head, "on", "--brightness", "80", "--kelvin", "5600")
    driver_main(capsys, *head, "on", "--look", '{"effect": "party", "fallback": {"off": true}}', "--name", "party", "--for-s", "600")
    assert asked_for == [
        (7646, {"op": "status", "lamp": "ee"}),
        (7646, {"op": "release", "lamp": "ee"}),
        (7646, {"op": "claim", "lamp": "ee", "name": "off", "look": {"off": True}, "for_s": 30.0}),
        (7646, {"op": "claim", "lamp": "ee", "name": "stopped", "look": {"hue": 0, "sat": 100, "brightness": 40}, "for_s": None}),
        (7646, {"op": "claim", "lamp": "ee", "name": "on", "look": {"kelvin": 5600, "brightness": 80}, "for_s": None}),
        (7646, {"op": "claim", "lamp": "ee", "name": "party", "look": {"effect": "party", "fallback": {"off": True}}, "for_s": 600.0})]
    monkeypatch.setattr(driver, "ask_service", lambda port, request: {"ok": False, "error": "no"})
    assert driver_main(capsys, *head, "status")[0] == 1                  # a service that refuses is the answer
    code, said = driver_main(capsys, *head, "on")
    assert code == 2 and "a claim is of a tone" in said["error"]


def test_no_listener_is_no_service():
    with driver.socket.socket(driver.socket.AF_INET, driver.socket.SOCK_DGRAM) as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    assert driver.ask_service(port, {"op": "status"}, timeout_s=0.2) is None


class FakeLitra:
    def __init__(self):
        self.written, self.fail = [], False

    def exchange(self, request):
        if self.fail:
            raise OSError("No such device")
        self.written.append(bytes(request).hex(" ")[:17])
        return request

    def close(self):
        pass


def test_a_litra_lamp_is_written_only_what_changes():
    litra = FakeLitra()
    lamp = driver.LitraLamp(litra=litra)
    lamp.show({"kelvin": 5600, "brightness": 50})
    lamp.show({"kelvin": 5600, "brightness": 50})
    lamp.show({"kelvin": 5600, "brightness": 20})
    lamp.show({"off": True})
    assert [frame[:11] for frame in litra.written] == ["11 ff 04 4c", "11 ff 04 9c", "11 ff 04 1c", "11 ff 04 4c", "11 ff 04 1c"]
    litra.fail = True
    with pytest.raises(driver.UnreachableError, match="went away"):
        lamp.show({"kelvin": 5600, "brightness": 50})
    assert lamp.shown is None


def test_a_neewer_lamp_is_written_only_what_changes_and_knows_a_dropped_link(quick):
    bluez = FakeBluez()
    lamp = driver.NeewerLamp({"ble_name": "N"}, driver.NeewerLink("N", bluez))
    assert not lamp.linked()                                             # nothing sent yet: no link
    lamp.show({"kelvin": 5600, "brightness": 50})
    lamp.show({"kelvin": 5600, "brightness": 50})
    lamp.show({"hue": 0, "sat": 100, "brightness": 40})
    assert bluez.written == ["78 81 01 01 fb", "78 87 05 32 38 32 00 00 a0", "78 86 04 00 00 64 28 8e"]
    assert lamp.linked() and bluez.connects == 1
    bluez.is_connected = False                                           # switched off at its button
    assert not lamp.linked() and lamp.shown is None
    lamp.show({"hue": 0, "sat": 100, "brightness": 40})
    assert bluez.connects == 2 and bluez.written[-2:] == ["78 81 01 01 fb", "78 86 04 00 00 64 28 8e"]
    bluez.aborts = 99
    with pytest.raises(driver.LightError):
        lamp.show({"off": True})
    assert lamp.shown is None


def test_the_lamp_is_asked_whether_it_is_on_over_its_notifications(quick):
    bluez = FakeBluez()
    link = driver.NeewerLink("N", bluez)
    assert link.power() is None and bluez.acquired == 0                 # nothing sent yet: no connection to ask over
    link.send(driver.neewer_frames(True, 50, 5600))
    bluez.answer = bytes.fromhex("780201017c")
    assert link.power() is True
    bluez.answer = bytes.fromhex("780201027d")
    assert link.power() is False and bluez.acquired == 1                # its notifications are taken once a connection
    assert bluez.written[-1] == "78 85 00 fd"
    bluez.lamp_end.send(bytes.fromhex("780201017c"))                    # an answer left from before is not this one's
    assert link.power() is False
    bluez.answer = bytes.fromhex("780507c7fb901ef1c7f09c")              # its address, which it sends unasked at times
    assert link.power(wait_s=0.05) is None
    bluez.answer = None
    began = time.monotonic()
    assert link.power(wait_s=5.0, cancelled=lambda: True) is None and time.monotonic() - began < 1.0
    link.close()
    assert link._heard is None


def test_notifications_another_process_holds_are_no_answer(quick):
    bluez = FakeBluez()
    link = driver.NeewerLink("N", bluez)
    link.send(driver.neewer_frames(False))
    bluez.notify_taken = True
    assert link.power() is None


@pytest.mark.parametrize(("packet", "says"), [
    ("780201017c", True), ("780201027d", False), ("780201037e", None), ("780201017d", None),
    ("780507c7fb901ef1c7f09c", None), ("", None)])
def test_only_an_answer_to_the_power_query_says_whether_the_lamp_is_on(packet, says):
    assert driver.neewer_power(bytes.fromhex(packet)) is says


def test_an_effect_is_one_frame_and_the_next_tone_ends_it():
    party, white = {"effect": "party"}, {"kelvin": 5600, "brightness": 50}
    assert wire("neewer-rgb62", party) == ["78 81 01 01 fb", "78 8b 04 11 1e 01 05 3c"]      # as the lamp obeyed it
    assert wire("neewer-rgb62", party, white) == ["78 8b 04 11 1e 01 05 3c"]
    assert wire("neewer-rgb62", {"effect": "cop-car"}, white) == ["78 8b 04 0a 1e 02 05 36"]
    assert wire("neewer-rgb62", {"effect": "party", "brightness": 50, "speed": 8}, white) == ["78 8b 04 11 32 01 08 53"]
    assert wire("neewer-rgb62", white, party) == ["78 87 05 32 38 32 00 00 a0"]
    assert wire("neewer-rgb62", DARK, party) == ["78 81 01 02 fc"]
    assert wire("neewer-rgb62", party, party) == []
    assert driver.RANGES["neewer-rgb62"]["effects"] == ("party", "cop-car") and driver.RANGES["litra-glow"]["effects"] == ()


def test_a_link_gives_its_last_frame_time_to_go_out_before_it_lets_go(monkeypatch):
    monkeypatch.setattr(driver, "NEEWER_GAP_S", 0.0)
    monkeypatch.setattr(driver, "NEEWER_FLUSH_S", 0.2)
    bluez = FakeBluez()
    link = driver.NeewerLink("N", bluez)
    link.send(driver.neewer_frames(False))
    began = time.monotonic()
    link.close()
    assert 0.15 < time.monotonic() - began < 1.0 and bluez.disconnects == 1
    held = driver.NeewerLink("N", FakeBluez(connected=True))                # someone else's connection: nothing to wait for
    held.send(driver.neewer_frames(False))
    began = time.monotonic()
    held.close()
    assert time.monotonic() - began < 0.1


def test_each_model_has_its_lamp():
    assert isinstance(driver.lamp({"model": "litra-glow"}), driver.LitraLamp)
    assert isinstance(driver.lamp({"model": "neewer-rgb62", "ble_name": "N"}), driver.NeewerLamp)
    assert set(driver.LAMPS) == set(driver.MODELS) == set(driver.RANGES)


def test_a_light_on_another_node_gets_the_driver_over_ssh_stdin():
    argv, stdin = light.command(NODES, "elsewhere", {"role": "ros"}, ["neewer-rgb62", "status"])
    assert argv[:2] == ["ssh", "-o"] and "arm@arm-host" in argv
    assert argv[-1] == "/usr/bin/python3 - neewer-rgb62 status"
    assert stdin == (REPO / "scripts/lib/tatbot_light_driver.py").read_text()


def test_a_light_on_this_node_runs_the_driver_in_place():
    argv, stdin = light.command(NODES, "screen", {"role": "station"}, ["litra-glow", "status"])
    assert argv == ["/usr/bin/python3", str(REPO / "scripts/lib/tatbot_light_driver.py"), "litra-glow", "status"]
    assert stdin is None


def test_an_unknown_light_is_named(monkeypatch):
    with pytest.raises(light.UnknownLightError, match="no lamp porch"):
        light.pick({"ee": {}, "station": {}}, ["porch"])


def test_the_first_failing_light_sets_the_exit(monkeypatch, capsys):
    monkeypatch.setattr(light.rules, "load", lambda: config({"ee": {"model": "neewer-rgb62", "role": "ros", "ble_name": "N"},
                                                             "station": {"model": "litra-glow", "role": "station"}}))
    monkeypatch.setattr(light.nodes, "load", lambda repo: NODES)
    monkeypatch.setattr(light.nodes, "this_node", lambda nmap: "elsewhere")
    answers = {"ros": (5, {"model": "neewer-rgb62", "error": "N is not advertising"}),
               "station": (0, {"model": "litra-glow", "on": True, "brightness": 40, "lumens": 112, "kelvin": 5600})}
    monkeypatch.setattr(light, "drive", lambda argv, stdin: answers["ros" if "arm@arm-host" in argv else "station"])
    assert light.main(["--json", "status"]) == 5
    out = json.loads(capsys.readouterr().out)
    assert out["ee"]["exit"] == 5 and out["station"]["lumens"] == 112


def test_a_bad_setting_sends_nothing(monkeypatch, capsys):
    monkeypatch.setattr(light.rules, "load", lambda: config({"station": {"model": "litra-glow", "role": "station"}}))
    monkeypatch.setattr(light, "drive", lambda *a: pytest.fail("nothing may be sent"))
    assert light.main(["on", "station", "--hue", "120"]) == 2
    assert "white only" in capsys.readouterr().err


class FakeDBusError(Exception):
    def get_dbus_message(self):
        return "le-connection-abort-by-local"

    def get_dbus_name(self):
        return "org.bluez.Error.Failed"


class FakeBluez:
    """BlueZ as NeewerLink uses it: one light, its connection, and writes that can be made to abort."""

    def __init__(self, connected=False):
        self.dbus = SimpleNamespace(DBusException=FakeDBusError, Array=lambda frame, signature: bytes(frame))
        self.is_connected, self.connects, self.disconnects, self.scans = connected, 0, 0, 0
        self.written, self.aborts = [], 0
        self.answer, self.lamp_end, self.acquired, self.notify_taken = None, None, 0, False

    def scan(self, name):
        self.scans += 1
        return "/org/bluez/hci0/dev_X", "X", -60

    def connected(self, device):
        return self.is_connected

    def held(self, name):
        return [("/org/bluez/hci0/dev_X", "X")] if self.is_connected else []

    def characteristic(self, device, uuid):
        return device + "/char"

    def iface(self, path, name):
        bluez = self

        class Proxy:
            def Connect(self, timeout):  # noqa: N802 - D-Bus method name
                bluez.connects += 1
                bluez.is_connected = True

            def Disconnect(self):  # noqa: N802 - D-Bus method name
                bluez.disconnects += 1
                bluez.is_connected = False

            def WriteValue(self, value, options):  # noqa: N802 - D-Bus method name
                if bluez.aborts:
                    bluez.aborts -= 1
                    raise FakeDBusError()
                bluez.written.append(bytes(value).hex(" "))
                if bytes(value) == bytes.fromhex("788500fd") and bluez.answer is not None:
                    bluez.lamp_end.send(bluez.answer)

            def AcquireNotify(self, options):  # noqa: N802 - D-Bus method name
                if bluez.notify_taken:
                    raise FakeDBusError()
                bluez.acquired += 1
                ours, bluez.lamp_end = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                return SimpleNamespace(take=ours.detach), 23

        return Proxy()


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(driver, "NEEWER_GAP_S", 0.0)
    monkeypatch.setattr(driver, "NEEWER_RETRY_S", 0.0)


def test_a_held_link_connects_once_for_many_sends(quick):
    bluez = FakeBluez()
    link = driver.NeewerLink("N", bluez)
    assert link.send(driver.neewer_frames(True)) == 1
    assert link.send(driver.neewer_frames(False)) == 1
    assert (bluez.scans, bluez.connects, bluez.written) == (1, 1, ["78 81 01 01 fb", "78 81 01 02 fc"])
    link.close()
    assert bluez.disconnects == 1


def test_an_aborted_write_is_sent_again_on_a_new_connection(quick):
    bluez = FakeBluez()
    bluez.aborts = 2
    link = driver.NeewerLink("N", bluez)
    assert link.send(driver.neewer_frames(False)) == 3
    assert bluez.written == ["78 81 01 02 fc"] and bluez.connects == 3 and bluez.scans == 2


def test_a_link_that_never_gets_through_says_so(quick):
    bluez = FakeBluez()
    bluez.aborts = 99
    with pytest.raises(driver.LightError, match="failed 4 times: le-connection-abort-by-local"):
        driver.NeewerLink("N", bluez).send(driver.neewer_frames(False))


def test_a_connection_someone_else_holds_is_left_up(quick):
    bluez = FakeBluez(connected=True)
    link = driver.NeewerLink("N", bluez)
    link.find()
    assert link.rssi is None and bluez.scans == 0        # held: no advertisement to scan for
    link.send(driver.neewer_frames(True))
    link.close()
    assert bluez.connects == 0 and bluez.disconnects == 0
