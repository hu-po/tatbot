#!/usr/bin/env python3
"""One light, driven on the node it is attached to: a Logitech Litra Glow over USB HID, or a Neewer
RGB62 over Bluetooth LE.

    tatbot_light_driver.py litra-glow status
    tatbot_light_driver.py litra-glow on --brightness 40 --kelvin 5600
    tatbot_light_driver.py neewer-rgb62 --ble-name NEEWER-RGB62 on --brightness 60 --kelvin 5600
    tatbot_light_driver.py neewer-rgb62 --ble-name NEEWER-RGB62 on --brightness 60 --hue 240 --sat 100
    tatbot_light_driver.py <model> off

Prints one JSON object: what the light reads back, or for the Neewer what the radio saw. Exit 5 when the
light is not there, 1 when it refused or did not answer, 2 for a setting it cannot take.

scripts/lib/tatbot_light.py (`tatbot light`) sends this file down an ssh connection's stdin, so the node a
light is attached to needs no checkout. The Litra half is stdlib only; the Neewer half needs BlueZ and
python3-dbus, which Ubuntu ships, so it runs under the system interpreter.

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

It answers nothing this driver has verified, so its status is only whether it advertises and how strongly,
or that a connection already holds it: it advertises while switched on at its button and no connection holds it,
and a held light (the drawing session keeps one) is used through BlueZ's existing connection. `off` here keeps
its radio up, so `on` brings it back.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import select
import sys
import time

EXIT_FAILED, EXIT_USAGE, EXIT_UNREACHABLE = 1, 2, 5
MODELS = ("litra-glow", "neewer-rgb62")
# What each model can be set to: brightness in percent, white in kelvin, and whether it takes a colour.
RANGES = {"litra-glow": {"kelvin": (2700, 6500), "colour": False},
          "neewer-rgb62": {"kelvin": (2500, 8500), "colour": True}}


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

    def ask(self, cmd: int, *args: int) -> bytes:
        """Send one request and return the light's answer to it; earlier unread answers are skipped."""
        while select.select([self.fd], [], [], 0)[0]:
            os.read(self.fd, 64)
        os.write(self.fd, litra_request(cmd, *args))
        deadline = time.monotonic() + LITRA_REPLY_S
        while (left := deadline - time.monotonic()) > 0 and select.select([self.fd], [], [], left)[0]:
            reply = os.read(self.fd, 64)
            if reply[:4] == LITRA_HEAD + bytes((cmd,)):
                return reply
        raise LightError(f"the Litra did not answer request {cmd:#04x}")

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
NEEWER_SCAN_S = 10.0
NEEWER_RESOLVE_S = 10.0
NEEWER_GAP_S = 0.1          # between frames, and before letting go, so a write without response goes out
# BlueZ now and then aborts an LE connection to the light (le-connection-abort-by-local); a later
# attempt, given longer each time, gets through.
NEEWER_CONNECT_TRIES = 4
NEEWER_RETRY_S = 1.0
BLUEZ = "org.bluez"


def neewer_frame(tag: int, *payload: int) -> bytes:
    body = bytes((0x78, tag, len(payload), *payload))
    return body + bytes((sum(body) & 0xFF,))


def neewer_frames(on: bool, brightness: int | None = None, kelvin: int | None = None, hue: int | None = None,
                  sat: int | None = None) -> list[bytes]:
    """What to send, in order: the switch, then white or a colour when a brightness is given."""
    if not on:
        return [neewer_frame(0x81, 0x02)]
    frames = [neewer_frame(0x81, 0x01)]
    if brightness is not None and hue is not None:
        frames.append(neewer_frame(0x86, hue & 0xFF, hue >> 8, 100 if sat is None else sat, brightness))
    elif brightness is not None and kelvin is not None:
        frames.append(neewer_frame(0x87, brightness, kelvin // 100, 50, 0, 0))
    return frames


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
        for attempt in range(1, tries + 1):
            step = "connect" if self.char is None else "write"
            try:
                if self.char is None:
                    self._open()
                    step = "write"
                for frame in frames:
                    self.char.WriteValue(self.bluez.dbus.Array(frame, signature="y"), {"type": "command"})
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

    def close(self) -> None:
        """Let go of the connection, dropping it only when this link made it."""
        if self.ours and self.device is not None:
            with contextlib.suppress(self.bluez.dbus.DBusException):
                self.bluez.iface(self.device, "org.bluez.Device1").Disconnect()
        self.char, self.ours = None, False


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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model", choices=MODELS)
    p.add_argument("--ble-name", help="neewer-rgb62: the name it advertises")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("status", help="what the light reads back, or whether it advertises")
    sub.add_parser("off", help="dark; a Bluetooth light keeps its radio up")
    on = sub.add_parser("on", help="switch on, at a white or a colour when a brightness is given")
    on.add_argument("--brightness", type=int, help="percent, 1-100")
    on.add_argument("--kelvin", type=int, help="white, in kelvin")
    on.add_argument("--hue", type=int, help="colour lights: hue in degrees, 0-360")
    on.add_argument("--sat", type=int, help="colour lights: saturation in percent (default 100)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name in ("brightness", "kelvin", "hue", "sat"):
        setattr(args, name, getattr(args, name, None))
    try:
        check_settings(args.model, args.brightness, args.kelvin, args.hue, args.sat)
        if args.model == "neewer-rgb62" and not args.ble_name:
            raise BadSettingError("neewer-rgb62 needs --ble-name")
        result = drive_litra(args) if args.model == "litra-glow" else drive_neewer(args)
    except LightError as e:
        print(json.dumps({"model": args.model, "error": str(e)}))
        return e.code
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
