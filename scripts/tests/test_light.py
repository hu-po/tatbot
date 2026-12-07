"""tatbot light: the lights' wire formats, the settings each takes, and where each is driven
(scripts/lib/tatbot_light.py, scripts/lib/tatbot_light_driver.py)."""

from __future__ import annotations

import importlib.util
import json
import sys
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
    lights = light.load()
    assert lights, "config/lights.json lists no light"
    for name, entry in lights.items():
        assert entry["model"] in driver.MODELS, name
        assert entry["role"], name
        white = entry["white"]
        driver.check_settings(entry["model"], white["brightness"], white["kelvin"], None, None)
        if entry["model"] == "neewer-rgb62":
            assert entry["ble_name"], name


def _on(**stated):
    return SimpleNamespace(**{"brightness": None, "kelvin": None, "hue": None, "sat": None, **stated})


def test_on_fills_in_the_configured_white():
    entry = {"white": {"brightness": 50, "kelvin": 5600}}
    assert light.settings(entry, _on()) == {"brightness": 50, "kelvin": 5600, "hue": None, "sat": None}
    assert light.settings(entry, _on(brightness=80))["kelvin"] == 5600
    assert light.settings(entry, _on(hue=240)) == {"brightness": 50, "kelvin": None, "hue": 240, "sat": None}


def test_driver_args_carry_the_bluetooth_name_and_stated_values():
    entry = {"model": "neewer-rgb62", "ble_name": "NEEWER-RGB62"}
    assert light.driver_args(entry, "on", {"brightness": 60, "kelvin": 5600, "hue": None}) == [
        "neewer-rgb62", "--ble-name", "NEEWER-RGB62", "on", "--brightness", "60", "--kelvin", "5600"]
    assert light.driver_args({"model": "litra-glow"}, "off") == ["litra-glow", "off"]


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
    with pytest.raises(light.UnknownLightError, match="no light porch"):
        light.pick({"ee": {}, "station": {}}, ["porch"])


def test_the_first_failing_light_sets_the_exit(monkeypatch, capsys):
    monkeypatch.setattr(light, "load", lambda: {"ee": {"model": "neewer-rgb62", "role": "ros", "ble_name": "N"},
                                                "station": {"model": "litra-glow", "role": "station"}})
    monkeypatch.setattr(light.nodes, "load", lambda repo: NODES)
    monkeypatch.setattr(light.nodes, "this_node", lambda nmap: "elsewhere")
    answers = {"ros": (5, {"model": "neewer-rgb62", "error": "N is not advertising"}),
               "station": (0, {"model": "litra-glow", "on": True, "brightness": 40, "lumens": 112, "kelvin": 5600})}
    monkeypatch.setattr(light, "drive", lambda argv, stdin: answers["ros" if "arm@arm-host" in argv else "station"])
    assert light.main(["--json", "status"]) == 5
    out = json.loads(capsys.readouterr().out)
    assert out["ee"]["exit"] == 5 and out["station"]["lumens"] == 112


def test_a_bad_setting_sends_nothing(monkeypatch, capsys):
    monkeypatch.setattr(light, "load", lambda: {"station": {"model": "litra-glow", "role": "station"}})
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
