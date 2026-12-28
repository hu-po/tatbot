#!/usr/bin/env python3
"""One lamp, driven on the node it is attached to: a Logitech Litra Glow over USB HID, or a Neewer
RGB62 over Bluetooth LE.

    tatbot_light_driver.py litra-glow status
    tatbot_light_driver.py litra-glow on --brightness 40 --kelvin 5600
    tatbot_light_driver.py neewer-rgb62 --ble-name NEEWER-RGB62 on --brightness 60 --kelvin 5600
    tatbot_light_driver.py neewer-rgb62 --ble-name NEEWER-RGB62 on --brightness 60 --hue 240 --sat 100
    tatbot_light_driver.py <model> off
    tatbot_light_driver.py <model> --service 7646 --lamp ee on --look '<a look, as JSON>' --name party --for-s 600
    tatbot_light_driver.py <model> --service 7646 --lamp ee auto

Prints one JSON object: what the lamp reads back, for the Neewer what the radio saw, or the light service's
answer. Exit 5 when the lamp is not there, 1 when it or the service refused or did not answer, 2 for a setting
it cannot take.

scripts/lib/tatbot_light.py (`tatbot light`) sends this file down an ssh connection's stdin, so the node a
lamp is attached to needs no checkout. The Litra half is stdlib only; the Neewer half needs BlueZ and
python3-dbus, which Ubuntu ships, so it runs under the system interpreter.

With `--service` (a lamp that has rules), the request goes to the light service on this node
(tatbot_light_service.py, one `tatbot.light/1` JSON datagram to its port on 127.0.0.1): status is the service's,
`on` and `off` claim a look, and `auto` releases the claim. Where no service answers, status, `on` and `off`
drive the lamp directly as for a lamp without rules. A look that is more than one tone (`--look`) has nothing
to play it then, and is refused.

A service drives its lamps through `lamp()`: one object a model that is shown tone after tone and writes only
what changes.

Litra Glow (USB 046d:c900). A request is one 20-byte HID output report, `11 ff 04 <cmd> <args>` zero
padded, and the light answers each with an input report that repeats those first four bytes:

    1c 01|00         on | off                    01   read: on is byte 4
    4c <u16 BE>      brightness, 20-250 lumen    31   read: bytes 4-5
    9c <u16 BE>      temperature, 2700-6500 K    81   read: bytes 4-5

The three sets and the reads 01 and 31 were checked on a Glow against the overhead camera; the
temperature read follows the open-source litra-rs driver and has not yet been read on one.

Its hidraw node is root's until config/udev/99-tatbot-litra.rules is installed. It is rated 0.97 A at 5 V,
more than a Raspberry Pi 5 gives all its USB ports together (600 mA) on a supply that negotiates no USB-PD:
there, high brightness trips their over-current protection and drops every device on them.

Neewer RGB62 (NeewerLite's light type 40). Its USB-C port only charges it. It is driven by a GATT write
without response to 69400002-b5a3-f393-e0a9-e50e24dcca99, one frame a command:

    78 <tag> <n> <n payload bytes> <sum of every byte before it, mod 256>
    tag 81   01 on, 02 off
    tag 87   brightness 0-100, kelvin/100 25-85, green-magenta 50 (neutral), 00, 00      white
    tag 86   hue 0-360 as u16 LE, saturation 0-100, brightness 0-100                       colour
    tag 8B   effect id, brightness, the effect's own bytes, speed 1-10                      one of its effects
    tag 85   (no payload) the power query: it answers `78 02 01 <01 on | 02 off> <sum>` as a notification
             on 69400003-b5a3-f393-e0a9-e50e24dcca99

What one of these lamps did on 2026-12-11, the overhead camera its witness:

- A frame sent 5 ms after another was shown, 100 times of 100 at each of six gaps, and so was a tone 5 ms after
  the power frame, 50 of 50. Two hundred tones at 100 ms were each seen; faster than its 30 frames a second the
  camera cannot count. NEEWER_GAP_S is twice what NeewerLite leaves.
- Brightness 0 is not dark: the lamp still glows. Dark is the power frame, and a lamp it darkened ignores a tone
  frame until the power frame switches it on, when it shows its last tone at once.
- Light follows a write by about a tenth of a second.
- It obeyed 15 of the 17 effects NeewerLite lists (the other two too faintly to tell). EFFECTS holds the ones a
  look may name.
- It answers the power query lit, at brightness 0 and dark alike, so `power()` reads its switch back. Switched
  off at its button it leaves the radio, which reads as a lost link.

It advertises while switched on at its button and no connection holds it; a held lamp (the light service keeps
one) is used through BlueZ's existing connection. `off` here keeps its radio up, so `on` brings it back.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import select
import socket
import sys
import time

EXIT_FAILED, EXIT_USAGE, EXIT_UNREACHABLE = 1, 2, 5
SCHEMA = "tatbot.light/1"       # the light service's datagrams (tatbot_light_service.py)
SERVICE_REPLY_S = 2.0
MODELS = ("litra-glow", "neewer-rgb62")
# A Neewer's own effects that a look may name: its id, then the bytes between brightness and speed as an RGB62
# was seen to obey them (party in its colour mode, the cop car in red and blue).
EFFECTS = {"party": (0x11, (1,)), "cop-car": (0x0A, (2,))}
EFFECT_BRIGHTNESS, EFFECT_SPEED = 30, 5
# What each model can be set to: brightness in percent, white in kelvin, whether it takes a colour, and the
# effects of its own it was seen to obey (a look's `effect` plays only on a model that lists it).
RANGES = {"litra-glow": {"kelvin": (2700, 6500), "colour": False, "effects": ()},
          "neewer-rgb62": {"kelvin": (2500, 8500), "colour": True, "effects": tuple(EFFECTS)}}


class LightError(RuntimeError):
    """The light refused or did not answer."""
    code = EXIT_FAILED


class UnreachableError(LightError):
    """The light is not attached, not powered, or out of radio range."""
    code = EXIT_UNREACHABLE


class BadSettingError(LightError):
    """A setting outside what the model takes."""
    code = EXIT_USAGE


def check_settings(model: str, brightness: int | None, kelvin: int | None, hue: int | None,
                   sat: int | None) -> None:
    """Refuse what `model` cannot take, before anything is sent. Shared with tatbot_light.py."""
    limits = RANGES[model]
    if brightness is not None and not 1 <= brightness <= 100:
        raise BadSettingError(f"brightness {brightness}: 1-100 percent (use off for dark)")
    if kelvin is not None and not limits["kelvin"][0] <= kelvin <= limits["kelvin"][1]:
        raise BadSettingError(f"{model}: {kelvin} K is outside {limits['kelvin'][0]}-{limits['kelvin'][1]} K")
    if hue is not None or sat is not None:
        if not limits["colour"]:
            raise BadSettingError(f"{model} is white only: it takes --kelvin, not --hue or --sat")
        if hue is None or not 0 <= hue <= 360:
            raise BadSettingError("a colour needs --hue 0-360")
        if sat is not None and not 0 <= sat <= 100:
            raise BadSettingError(f"saturation {sat}: 0-100 percent")
        if kelvin is not None:
            raise BadSettingError("--kelvin sets white and --hue a colour: give one")


# --- Logitech Litra Glow ------------------------------------------------------------------------
LITRA_HID_ID = "HID_ID=0003:0000046D:0000C900"   # bus, vendor, product as the kernel writes a hidraw's uevent
LITRA_LUMENS = (20, 250)
LITRA_REPORT = 20
LITRA_HEAD = bytes((0x11, 0xFF, 0x04))
LITRA_REPLY_S = 0.5


def litra_lumens(percent: int) -> int:
    low, high = LITRA_LUMENS
    return round(low + (high - low) * percent / 100)


def litra_percent(lumens: int) -> int:
    low, high = LITRA_LUMENS
    return round(100 * (lumens - low) / (high - low))


def litra_request(cmd: int, *args: int) -> bytes:
    return (LITRA_HEAD + bytes((cmd, *args))).ljust(LITRA_REPORT, b"\0")


def litra_tone_frames(tone: dict, shown: dict | None = None) -> list[bytes]:
    """The requests that take a Litra from the tone it shows to `tone`, in order: only what differs, and the
    switch only when it goes dark or leaves it. `shown` None is a lamp whose state is not known."""
    if tone == shown:
        return []
    if tone.get("off"):
        return [litra_request(0x1C, 0)]
    was = shown or {}
    frames = []
    if tone["brightness"] != was.get("brightness"):
        frames.append(litra_request(0x4C, *litra_lumens(tone["brightness"]).to_bytes(2, "big")))
    if tone["kelvin"] != was.get("kelvin"):
        frames.append(litra_request(0x9C, *tone["kelvin"].to_bytes(2, "big")))
    if shown is None or shown.get("off"):
        frames.append(litra_request(0x1C, 1))
    return frames


def litra_node() -> str:
    """The Litra's hidraw node, found by USB id. Node numbers move when devices re-enumerate."""
    for uevent in sorted(glob.glob("/sys/class/hidraw/hidraw*/device/uevent")):
        with open(uevent) as f:
            if LITRA_HID_ID in f.read().splitlines():
                return "/dev/" + uevent.split("/")[4]
    raise UnreachableError("no Litra Glow on this node's USB")


class Litra:
    def __init__(self, path: str):
        try:
            self.fd = os.open(path, os.O_RDWR)
        except PermissionError:
            raise LightError(f"{path} is root's: install config/udev/99-tatbot-litra.rules and replug") from None

    def close(self) -> None:
        os.close(self.fd)

    def exchange(self, request: bytes) -> bytes:
        """Send one request and return the light's answer to it; earlier unread answers are skipped."""
        while select.select([self.fd], [], [], 0)[0]:
            os.read(self.fd, 64)
        os.write(self.fd, request)
        deadline = time.monotonic() + LITRA_REPLY_S
        while (left := deadline - time.monotonic()) > 0 and select.select([self.fd], [], [], left)[0]:
            reply = os.read(self.fd, 64)
            if reply[:4] == request[:4]:
                return reply
        raise LightError(f"the Litra did not answer request {request[3]:#04x}")

    def ask(self, cmd: int, *args: int) -> bytes:
        return self.exchange(litra_request(cmd, *args))

    def status(self) -> dict:
        lumens = int.from_bytes(self.ask(0x31)[4:6], "big")
        return {"model": "litra-glow", "on": self.ask(0x01)[4] == 1, "brightness": litra_percent(lumens),
                "lumens": lumens, "kelvin": int.from_bytes(self.ask(0x81)[4:6], "big")}

    def switch(self, on: bool, brightness: int | None = None, kelvin: int | None = None) -> dict:
        if brightness is not None:
            self.ask(0x4C, *litra_lumens(brightness).to_bytes(2, "big"))
        if kelvin is not None:
            self.ask(0x9C, *kelvin.to_bytes(2, "big"))
        self.ask(0x1C, 1 if on else 0)
        return self.status()


class LitraLamp:
    """A Litra shown one tone after another: found on first use and kept open, and sent only what changes
    (litra_tone_frames). `shown` is the tone it shows, None while that is not known."""
    model = "litra-glow"

    def __init__(self, entry: dict | None = None, litra: Litra | None = None):
        self.litra, self.shown = litra, None

    def show(self, tone: dict) -> list[bytes]:
        """Take the lamp to `tone` and return what was written: nothing when it shows it already. A lamp that
        does not answer raises LightError, and is sent the whole tone next time."""
        frames = litra_tone_frames(tone, self.shown)
        if frames:
            self.shown = None
            try:
                self.litra = self.litra or Litra(litra_node())
                for frame in frames:
                    self.litra.exchange(frame)
            except OSError as error:        # unplugged between two requests
                raise UnreachableError(f"the Litra went away: {error}") from None
        self.shown = tone
        return frames

    def linked(self) -> bool:
        """Whether the lamp is still on this node's USB; one that left is let go and found again at the next tone."""
        with contextlib.suppress(LightError):
            litra_node()
            return True
        self.close()
        return False

    def power(self, cancelled=lambda: False) -> bool | None:
        """Whether the lamp reads back as on; None before it was first written to, or when it does not answer."""
        if self.litra is None:
            return None
        try:
            return self.litra.ask(0x01)[4] == 1
        except (LightError, OSError):
            return None

    def close(self) -> None:
        if self.litra is not None:
            with contextlib.suppress(OSError):
                self.litra.close()
        self.litra, self.shown = None, None


def drive_litra(args: argparse.Namespace) -> dict:
    litra = Litra(litra_node())
    try:
        if args.action == "status":
            return litra.status()
        return litra.switch(args.action == "on", args.brightness, args.kelvin)
    finally:
        litra.close()


# --- Neewer RGB62 over BlueZ ---------------------------------------------------------------------
NEEWER_WRITE = "69400002-b5a3-f393-e0a9-e50e24dcca99"
NEEWER_NOTIFY = "69400003-b5a3-f393-e0a9-e50e24dcca99"
NEEWER_SCAN_S = 10.0
NEEWER_RESOLVE_S = 10.0
NEEWER_GAP_S = 0.03         # between frames (the module docstring has the measurement)
NEEWER_FLUSH_S = 0.1        # before letting go of a connection, so a write without response goes out
NEEWER_REPLY_S = 0.8        # how long the lamp is given to answer the power query
# BlueZ now and then aborts an LE connection to the light (le-connection-abort-by-local); a later
# attempt, given longer each time, gets through.
NEEWER_CONNECT_TRIES = 4
NEEWER_RETRY_S = 1.0
BLUEZ = "org.bluez"


def neewer_frame(tag: int, *payload: int) -> bytes:
    body = bytes((0x78, tag, len(payload), *payload))
    return body + bytes((sum(body) & 0xFF,))


def neewer_effect_frame(tone: dict) -> bytes:
    """The frame that starts the effect `tone` names, at its brightness and speed or the ones it was seen at."""
    effect, between = EFFECTS[tone["effect"]]
    return neewer_frame(0x8B, effect, tone.get("brightness", EFFECT_BRIGHTNESS), *between,
                        tone.get("speed", EFFECT_SPEED))


def neewer_power(packet: bytes) -> bool | None:
    """What a notification says of the lamp's switch: True on, False off, None when it is not an answer to the
    power query."""
    if len(packet) != 5 or packet[:3] != bytes((0x78, 0x02, 0x01)) or packet[4] != sum(packet[:4]) & 0xFF:
        return None
    return {0x01: True, 0x02: False}.get(packet[3])


def neewer_tone_frames(tone: dict, shown: dict | None = None) -> list[bytes]:
    """The frames that take a Neewer from the tone it shows to `tone`, in order: nothing when they are the
    same, the switch alone to go dark, and the switch on before a tone only when leaving dark. `shown` None is
    a lamp whose state is not known. An effect is one frame, and the next tone's frame ends it."""
    if tone == shown:
        return []
    if tone.get("off"):
        return [neewer_frame(0x81, 0x02)]
    frames = [neewer_frame(0x81, 0x01)] if shown is None or shown.get("off") else []
    if "effect" in tone:
        return [*frames, neewer_effect_frame(tone)]
    if "hue" in tone:
        hue = tone["hue"]
        return [*frames, neewer_frame(0x86, hue & 0xFF, hue >> 8, tone["sat"], tone["brightness"])]
    return [*frames, neewer_frame(0x87, tone["brightness"], tone["kelvin"] // 100, 50, 0, 0)]


def neewer_frames(on: bool, brightness: int | None = None, kelvin: int | None = None, hue: int | None = None,
                  sat: int | None = None) -> list[bytes]:
    """What one command sends, in order: the switch, then white or a colour when a brightness is given."""
    if not on:
        return neewer_tone_frames({"off": True})
    if brightness is not None and hue is not None:
        return neewer_tone_frames({"hue": hue, "sat": 100 if sat is None else sat, "brightness": brightness})
    if brightness is not None and kelvin is not None:
        return neewer_tone_frames({"kelvin": kelvin, "brightness": brightness})
    return [neewer_frame(0x81, 0x01)]


def tone_frames(model: str, tone: dict, shown: dict | None = None) -> list[bytes]:
    """The frames that take a `model` lamp from the tone it shows to `tone` (a tone as
    tatbot_light_looks.tone_at gives it: dark, a white or a colour)."""
    return litra_tone_frames(tone, shown) if model == "litra-glow" else neewer_tone_frames(tone, shown)


class Bluez:
    """BlueZ over the system D-Bus, polled rather than driven by a main loop."""

    def __init__(self):
        try:
            import dbus
        except ImportError:
            raise LightError("python3-dbus is missing (apt install python3-dbus)") from None
        self.dbus = dbus
        try:
            self.bus = dbus.SystemBus()
            self.objects()
        except dbus.DBusException as e:
            raise UnreachableError(f"BlueZ does not answer ({e.get_dbus_name()}): is bluetooth.service running?") from None

    def iface(self, path: str, name: str):
        return self.dbus.Interface(self.bus.get_object(BLUEZ, path), name)

    def objects(self) -> dict:
        return self.iface("/", "org.freedesktop.DBus.ObjectManager").GetManagedObjects()

    def adapter(self) -> str:
        for path, ifaces in self.objects().items():
            if "org.bluez.Adapter1" in ifaces and ifaces["org.bluez.Adapter1"].get("Powered"):
                return path
        raise UnreachableError("no powered Bluetooth adapter on this node")

    def advertising(self, name: str) -> list[tuple[str, str, int]]:
        """(path, address, rssi) of every device of that name heard during the current discovery."""
        return [(path, str(dev["Address"]), int(dev["RSSI"])) for path, ifaces in self.objects().items()
                if (dev := ifaces.get("org.bluez.Device1")) and str(dev.get("Name", "")) == name and "RSSI" in dev]

    def held(self, name: str) -> list[tuple[str, str]]:
        """(path, address) of every device of that name already connected: the light stops advertising while a
        connection holds it, the drawing session's for one."""
        return [(path, str(dev["Address"])) for path, ifaces in self.objects().items()
                if (dev := ifaces.get("org.bluez.Device1")) and str(dev.get("Name", "")) == name
                and dev.get("Connected")]

    def scan(self, name: str, seconds: float = NEEWER_SCAN_S) -> tuple[str, str, int]:
        """The one device advertising `name`, listened for until it is heard or `seconds` pass."""
        adapter = self.iface(self.adapter(), "org.bluez.Adapter1")
        adapter.SetDiscoveryFilter({"Transport": "le"})
        adapter.StartDiscovery()
        try:
            deadline = time.monotonic() + seconds
            while not (heard := self.advertising(name)) and time.monotonic() < deadline:
                time.sleep(0.25)
        finally:
            with contextlib.suppress(self.dbus.DBusException):
                adapter.StopDiscovery()
        if not heard:
            raise UnreachableError(f"{name} is not advertising: switched off at its button, flat, or out of range")
        if len(heard) > 1:
            raise LightError(f"{len(heard)} lights advertise as {name} ({', '.join(a for _, a, _ in heard)})")
        return heard[0]

    def characteristic(self, device: str, uuid: str) -> str:
        deadline = time.monotonic() + NEEWER_RESOLVE_S
        while time.monotonic() < deadline:
            for path, ifaces in self.objects().items():
                char = ifaces.get("org.bluez.GattCharacteristic1")
                if char and path.startswith(device + "/") and str(char["UUID"]).lower() == uuid:
                    return path
            time.sleep(0.2)
        raise LightError(f"connected, but no characteristic {uuid} appeared")

    def connected(self, device: str) -> bool:
        props = self.iface(device, "org.freedesktop.DBus.Properties")
        return bool(props.Get("org.bluez.Device1", "Connected"))


class NeewerLink:
    """One Neewer by its advertised name: found and connected on first use, then kept connected for each send,
    so a caller that changes it often (the drawing session, ros/tatbot_session/tatbot_session/light.py) reaches it
    in about a tenth of a second. A dropped or aborted connection is made again, the light looked for again from
    the second attempt in case BlueZ forgot it. Every frame sets a state, so a frame sent twice is harmless.
    A connection someone else made (another link to the same light) is used and left up."""

    def __init__(self, name: str, bluez: Bluez | None = None):
        self.name, self.bluez = name, bluez
        self.device = self.address = self.rssi = None
        self.char = None
        self.ours = False
        self.wrote_at = 0.0             # when the last frame was written (time.monotonic)
        self._heard: int | None = None  # the notify characteristic's file descriptor, once power() has asked

    def find(self) -> None:
        """The light: one already connected (it does not advertise then), else the one advertising its name."""
        self.bluez = self.bluez or Bluez()
        held = self.bluez.held(self.name)
        if len(held) > 1:
            raise LightError(f"{len(held)} connected lights are named {self.name}")
        if held:
            (self.device, self.address), self.rssi = held[0], None
            return
        self.device, self.address, self.rssi = self.bluez.scan(self.name)

    def _open(self) -> None:
        if self.device is None:
            self.find()
        if not self.bluez.connected(self.device):
            self.ours = True
            self.bluez.iface(self.device, "org.bluez.Device1").Connect(timeout=20)
        self.char = self.bluez.iface(self.bluez.characteristic(self.device, NEEWER_WRITE),
                                     "org.bluez.GattCharacteristic1")

    def send(self, frames: list[bytes], tries: int = NEEWER_CONNECT_TRIES) -> int:
        """Write `frames` in order; how many connections it took."""
        self.bluez = self.bluez or Bluez()      # before the retries: a node with no BlueZ is refused once, as a LightError
        for attempt in range(1, tries + 1):
            step = "connect" if self.char is None else "write"
            try:
                if self.char is None:
                    self._open()
                    step = "write"
                for frame in frames:
                    self.char.WriteValue(self.bluez.dbus.Array(frame, signature="y"), {"type": "command"})
                    self.wrote_at = time.monotonic()
                    time.sleep(NEEWER_GAP_S)
                return attempt
            except self.bluez.dbus.DBusException as e:
                self.close()
                self.device = None if attempt >= 2 else self.device
                if attempt == tries:
                    reason = e.get_dbus_message() or e.get_dbus_name()
                    raise LightError(f"Bluetooth {step} failed {attempt} times: {reason}") from None
            time.sleep(NEEWER_RETRY_S * attempt)
        raise AssertionError("unreachable: the last attempt returns or raises")

    def up(self) -> bool:
        """Whether the connection this link writes through still stands."""
        if self.char is None:
            return False
        try:
            return self.bluez.connected(self.device)
        except self.bluez.dbus.DBusException:
            return False

    def power(self, wait_s: float = NEEWER_REPLY_S, cancelled=lambda: False) -> bool | None:
        """Ask the lamp whether it is on, over the connection a send made: True, False, or None when it does not
        answer in `wait_s`, another process has its notifications, or `cancelled()` turns true (a caller with
        something to write does not wait for an answer)."""
        if self.char is None:
            return None
        try:
            if self._heard is None:
                notify = self.bluez.iface(self.bluez.characteristic(self.device, NEEWER_NOTIFY),
                                          "org.bluez.GattCharacteristic1")
                self._heard = notify.AcquireNotify({})[0].take()
            while select.select([self._heard], [], [], 0)[0]:       # what it said before this question
                os.read(self._heard, 512)
            self.char.WriteValue(self.bluez.dbus.Array(neewer_frame(0x85), signature="y"), {"type": "command"})
            self.wrote_at = time.monotonic()
            deadline = time.monotonic() + wait_s
            while (left := deadline - time.monotonic()) > 0 and not cancelled():
                if select.select([self._heard], [], [], min(left, 0.02))[0]:
                    said = neewer_power(os.read(self._heard, 512))
                    if said is not None:
                        return said
        except (self.bluez.dbus.DBusException, LightError, OSError, ValueError):
            pass        # no notifications to be had (another process holds them, the link fell): no answer
        return None

    def close(self) -> None:
        """Let go of the connection, dropping it only when this link made it, and then only once the last
        frame has had NEEWER_FLUSH_S to go out."""
        if self._heard is not None:
            with contextlib.suppress(OSError):
                os.close(self._heard)
            self._heard = None
        if self.ours and self.device is not None:
            time.sleep(max(0.0, NEEWER_FLUSH_S - (time.monotonic() - self.wrote_at)))
            with contextlib.suppress(self.bluez.dbus.DBusException):
                self.bluez.iface(self.device, "org.bluez.Device1").Disconnect()
        self.char, self.ours = None, False


class NeewerLamp:
    """A Neewer shown one tone after another over one held link: sent only what changes, the switch only when
    leaving dark (neewer_tone_frames). `shown` is the tone it shows, None while that is not known."""
    model = "neewer-rgb62"

    def __init__(self, entry: dict, link: NeewerLink | None = None):
        self.link, self.shown = link or NeewerLink(entry["ble_name"]), None

    def show(self, tone: dict) -> list[bytes]:
        """Take the lamp to `tone` and return what was written: nothing when it shows it already. A link that
        fails raises LightError, and the lamp is sent the whole tone next time."""
        frames = neewer_tone_frames(tone, self.shown)
        if frames:
            self.shown = None
            self.link.send(frames)
        self.shown = tone
        return frames

    def linked(self) -> bool:
        """Whether the link stands; one that dropped is let go and made again at the next tone."""
        if self.link.up():
            return True
        self.close()
        return False

    def power(self, cancelled=lambda: False) -> bool | None:
        """Whether the lamp says it is on (NeewerLink.power)."""
        return self.link.power(cancelled=cancelled)

    def close(self) -> None:
        self.link.close()
        self.shown = None


class RecordingLamp:
    """A lamp that is not there: the frames a `model` lamp would be sent, kept in order instead of written.
    What a dry-run service drives, and a test. `fail` makes it a lamp that cannot be reached."""

    def __init__(self, model: str, record=None):
        self.model, self.record = model, record
        self.shown, self.frames, self.fail = None, [], False
        self.reads: bool | None = None

    def show(self, tone: dict) -> list[bytes]:
        if self.fail:
            self.shown = None
            raise UnreachableError("the recording lamp is set to fail")
        frames = tone_frames(self.model, tone, self.shown)
        self.frames += frames
        if frames and self.record is not None:
            self.record(tone, frames)
        self.shown = tone
        return frames

    def linked(self) -> bool:
        if self.fail:
            self.shown = None
        return not self.fail

    def power(self, cancelled=lambda: False) -> bool | None:
        """The switch as the frames left it, or as `reads` says a lamp that was not obeyed would answer."""
        if self.reads is not None:
            return self.reads
        return None if self.shown is None else not self.shown.get("off")

    def close(self) -> None:
        self.shown = None


LAMPS = {"litra-glow": LitraLamp, "neewer-rgb62": NeewerLamp}


def lamp(entry: dict):
    """The lamp config/lights.json describes in `entry`, ready to be shown tones."""
    return LAMPS[entry["model"]](entry)


def drive_neewer(args: argparse.Namespace) -> dict:
    link = NeewerLink(args.ble_name)
    link.find()
    result = {"model": "neewer-rgb62", "name": args.ble_name, "address": link.address, "rssi": link.rssi,
              "held": link.rssi is None}
    if args.action == "status":
        return result
    frames = neewer_frames(args.action == "on", args.brightness, args.kelvin, args.hue, args.sat)
    try:
        attempts = link.send(frames)
    finally:
        link.close()
    return {**result, "sent": [f.hex(" ") for f in frames], "connect_attempts": attempts}


# --- the light service on this node --------------------------------------------------------------
def ask_service(port: int, request: dict, timeout_s: float = SERVICE_REPLY_S) -> dict | None:
    """The answer of the light service on this node to `request`, or None: none listens, or it did not answer."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(timeout_s)
        try:
            sock.connect(("127.0.0.1", port))
            sock.send(json.dumps({"schema": SCHEMA, **request}).encode())
            reply = json.loads(sock.recv(65535))
        except (OSError, ValueError):
            return None
    return reply if isinstance(reply, dict) else None


def claimed_look(args: argparse.Namespace) -> dict:
    """The look `on` or `off` claims: dark, the look handed over, or the tone the flags state."""
    if args.action == "off":
        return {"off": True}
    if args.look:
        return json.loads(args.look)
    if args.brightness is not None and args.hue is not None:
        return {"hue": args.hue, "sat": 100 if args.sat is None else args.sat, "brightness": args.brightness}
    if args.brightness is not None and args.kelvin is not None:
        return {"kelvin": args.kelvin, "brightness": args.brightness}
    raise BadSettingError("a claim is of a tone: state a brightness with a kelvin or a hue")


def service_request(args: argparse.Namespace) -> dict:
    """What `args` asks of the light service."""
    if args.action == "status":
        return {"op": "status", "lamp": args.lamp}
    if args.action == "auto":
        return {"op": "release", "lamp": args.lamp}
    return {"op": "claim", "lamp": args.lamp, "name": args.name or args.action, "look": claimed_look(args),
            "for_s": args.for_s}


def drive(args: argparse.Namespace) -> tuple[int, dict]:
    """(exit code, what to print): the light service's answer where one drives this lamp, else the lamp's own."""
    if args.service:
        reply = ask_service(args.service, service_request(args))
        if reply is not None:
            return (0 if reply.get("ok") else EXIT_FAILED), reply
    unserved = {"service": None} if args.service else {}
    if args.action == "auto":
        return 0, {"model": args.model, **unserved, "note": "no light service answers on this node: nothing holds a claim"}
    if args.look:
        raise BadSettingError("a look of more than one tone needs the light service, and none answers on this node")
    return 0, {**(drive_litra(args) if args.model == "litra-glow" else drive_neewer(args)), **unserved}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model", choices=MODELS)
    p.add_argument("--ble-name", help="neewer-rgb62: the name it advertises")
    p.add_argument("--service", type=int, metavar="PORT", help="a lamp with rules: the light service's port on this node")
    p.add_argument("--lamp", help="with --service: the lamp's id in config/lights.json")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("status", help="what the lamp reads back, whether it advertises, or the service's account of it")
    sub.add_parser("auto", help="with --service: release the claim")
    off = sub.add_parser("off", help="dark; a Bluetooth lamp keeps its radio up")
    on = sub.add_parser("on", help="switch on, at a white or a colour when a brightness is given")
    on.add_argument("--brightness", type=int, help="percent, 1-100")
    on.add_argument("--kelvin", type=int, help="white, in kelvin")
    on.add_argument("--hue", type=int, help="colour lamps: hue in degrees, 0-360")
    on.add_argument("--sat", type=int, help="colour lamps: saturation in percent (default 100)")
    on.add_argument("--look", help="with --service: a look of more than one tone, standing alone, as JSON")
    for claim in (on, off):
        claim.add_argument("--name", help="with --service: what status calls the claimed look (default: on, off)")
        claim.add_argument("--for-s", type=float, help="with --service: the claim ends itself after this long")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name in ("brightness", "kelvin", "hue", "sat", "look", "name", "for_s"):
        setattr(args, name, getattr(args, name, None))
    try:
        check_settings(args.model, args.brightness, args.kelvin, args.hue, args.sat)
        if args.model == "neewer-rgb62" and not args.ble_name:
            raise BadSettingError("neewer-rgb62 needs --ble-name")
        if args.service and not args.lamp:
            raise BadSettingError("--service needs --lamp")
        code, result = drive(args)
    except LightError as e:
        print(json.dumps({"model": args.model, "error": str(e)}))
        return e.code
    print(json.dumps(result))
    return code


if __name__ == "__main__":
    sys.exit(main())
