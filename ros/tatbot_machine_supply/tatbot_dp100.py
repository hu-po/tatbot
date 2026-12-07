#!/usr/bin/env python3
"""The tattoo machine's supply, an ALIENTEK DP100, driven over USB: set its voltage and current limit,
switch its output, read back what it delivers.

    tatbot_dp100.py status [--json]
    tatbot_dp100.py on --volts 6.0 [--amps 1.5]
    tatbot_dp100.py set --volts 7.5
    tatbot_dp100.py off
    tatbot_dp100.py watch [--hz 50] [--seconds 10]      # one JSON line a reading
    tatbot_dp100.py sweep --volts 5,6,7,8 [--dwell 3]   # each voltage held, one JSON summary a step

Stdlib only, no ROS, so it runs on the node the supply is plugged into with nothing installed. That
node needs config/udev/99-tatbot-dp100.rules, and the supply needs:

- its front USB-A port on a USB-A to USB-A cable (the USB-C port is its power input and carries no
  data);
- USB device mode, "USBD" on its screen: a double press of its left button switches it;
- an input over the voltage asked of it. It only steps down, so a 5 V port gives 5 V at most.

The maker publishes no protocol. This follows three independent descriptions that each tested on
hardware. It has met one unit (hardware 1.4, firmware 1.5), with nothing on the output: on a 5 V
input, on at 3 V, set to 2 V and off settled as asked; on a 20 V input, 5 to 9 V did. A loaded
output and the trips have not been tried. What the firmware does that a driver must allow for:

- A request is one 64-byte HID report and so is its reply; nothing arrives unasked. The bytes after a
  reply's checksum are left over from earlier replies, so only the declared length is read.
- A write to the output replaces every field, so each one is read first and sent back. A partial
  write drops the output to 0 V.
- The supply acknowledges a write before it applies it, and a settings read arriving within about
  20 ms cancels the write while the supply goes on reporting the new value. Nothing but a
  measurement is asked for 100 ms after a write, and every write is checked against the measured
  output, sent once more if the output has not followed, and reported if it still has not.
- The settings' own on/off byte can be wrong. Whether the output is on is read from the measurement.
- Just after switching on, a measurement can read cc at 0 V and 0 A, then cc at the current limit while the
  output charges (that unit, 2.58 V of 3 V with a 0.1 A limit). `apply` takes neither as settled: cc counts
  only with current near the limit, held for 0.3 s without the voltage rising.
- The over-voltage and over-current trips cannot be changed by this write; they pass through as read.
- While a computer talks to it the supply's buttons are locked. They work again when it stops.

The firmware-update requests (0x11 to 0x15) are never sent.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import select
import struct
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

USB_ID = "0003:00002E3C:0000AF01"       # bus, vendor, product as the kernel writes a hidraw's HID_ID
REPORT = 64
HOST, DEVICE = 0xFB, 0xFA
OP_INFO, OP_MEASURE, OP_SETTINGS, OP_SYSTEM = 0x10, 0x30, 0x35, 0x40
READ_LIVE, APPLY_LIVE = 0x80, 0x20      # OP_SETTINGS' first byte: read the output's settings, write them
APP_RUNNING = 0xAA
MODE_CC, MODE_CV, MODE_OFF = 0, 1, 2
FAULTS = {0: "none", 1: "over-voltage", 2: "over-current", 5: "reverse polarity", 6: "under-voltage"}
WRITE_GUARD_S = 0.1                     # five times the window in which a settings read cancels a write
REPLY_TIMEOUT_S = 0.25
SETTLE_S = 2.0
LIMIT_HOLD_S = 0.3                      # how long a limited reading must hold to be a load and not a rising output
LIMIT_RISE_MV = 20.0
EXIT_FAILED, EXIT_UNREACHABLE = 1, 5


class SupplyError(RuntimeError):
    """The supply refused, did not answer, or did not do what it acknowledged."""


class NoSupplyError(SupplyError):
    """No DP100 is on this node's USB."""


def crc16(data: bytes) -> int:
    """CRC-16/MODBUS."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def frame(op: int, seq: int, data: bytes = b"") -> bytes:
    """A request as the 64 bytes of one report."""
    body = bytes([HOST, op, seq, len(data)]) + data
    return (body + struct.pack("<H", crc16(body))).ljust(REPORT, b"\0")


def parse(report: bytes) -> tuple[int, int, bytes] | None:
    """A reply's (op, seq, data), or None for anything that is not a whole reply from the supply."""
    if len(report) < 6 or report[0] != DEVICE or report[3] > REPORT - 6:
        return None
    end = 4 + report[3]
    if struct.unpack_from("<H", report, end)[0] != crc16(report[:end]):
        return None
    return report[1], report[2], report[4:end]


@dataclass(frozen=True)
class Info:
    model: str
    hardware: str
    firmware: str
    serial: str
    app_running: bool


@dataclass(frozen=True)
class Reading:
    """What the supply measures, in volts and amps."""
    volts_in: float
    volts: float
    amps: float
    volts_max: float        # the most this input lets it deliver
    celsius: float
    mode: str               # cv | cc | off
    on: bool
    fault: str


@dataclass(frozen=True)
class Settings:
    """The output's settings in the supply's own units: millivolts and milliamps."""
    preset: int
    volts_mv: int
    amps_ma: int
    ovp_mv: int
    ocp_ma: int


def decode_info(data: bytes) -> Info:
    model, hw, fw, _boot, area, serial = struct.unpack_from("<16sHHHH12s", data)
    name = model.split(b"\0")[0].rstrip(b"\xff").decode("ascii", "replace")
    return Info(name, f"{hw / 10:.1f}", f"{fw / 10:.1f}", serial.hex(), area == APP_RUNNING)


def decode_reading(data: bytes) -> Reading:
    vin, vout, iout, vmax, temp, _temp2, _rail, mode, fault = struct.unpack_from("<HHHHHhHBB", data)
    state = mode & 0x7F     # the top bit marks an input too low to regulate from
    names = {MODE_CC: "cc", MODE_CV: "cv", MODE_OFF: "off"}
    return Reading(vin / 1e3, vout / 1e3, iout / 1e3, vmax / 1e3, temp / 10, names.get(state, f"mode {mode}"),
                   state in (MODE_CC, MODE_CV), FAULTS.get(fault, f"fault {fault}"))


def decode_settings(data: bytes) -> Settings:
    index, _state, volts, amps, ovp, ocp = struct.unpack_from("<BBHHHH", data)
    return Settings(index & 0x0F, volts, amps, ovp, ocp)


def find_hidraw(sys_root: Path = Path("/sys/class/hidraw"), dev_root: Path = Path("/dev")) -> Path:
    """The supply's hidraw device node."""
    for node in sorted(sys_root.glob("hidraw*")):
        try:
            uevent = (node / "device" / "uevent").read_text()
        except OSError:
            continue
        if f"HID_ID={USB_ID}" in uevent.upper().split():
            return dev_root / node.name
    raise NoSupplyError("no DP100 on USB: use its front USB-A port and put it in USB device mode "
                   "(a double press of its left button; the screen shows USBD)")


class Hidraw:
    """One hidraw device node: 64-byte reports out and in."""

    def __init__(self, path: Path):
        try:
            self.fd = os.open(path, os.O_RDWR)
        except PermissionError as e:
            raise NoSupplyError(f"{path}: no permission; install config/udev/99-tatbot-dp100.rules") from e
        except OSError as e:
            raise NoSupplyError(f"{path}: {e.strerror}") from e

    def write(self, report: bytes) -> None:
        os.write(self.fd, b"\0" + report)       # hidraw wants the report number first; this device has none

    def read(self, timeout: float) -> bytes | None:
        ready, _, _ = select.select([self.fd], [], [], max(timeout, 0.0))
        return os.read(self.fd, REPORT) if ready else None

    def close(self) -> None:
        os.close(self.fd)


class DP100:
    """The supply behind a link with `write(report)` and `read(timeout) -> report | None`.

    `max_volts` is the most this driver will ask for: the machine's own top, not the supply's 30 V.
    """

    def __init__(self, link, *, max_volts: float = 12.0, clock=time.monotonic, sleep=time.sleep):
        self.link, self.max_volts, self.clock, self.sleep = link, max_volts, clock, sleep
        self.seq = 0
        self.guard_until = 0.0

    @classmethod
    def open(cls, path: Path | None = None, **kwargs) -> DP100:
        supply = cls(Hidraw(path or find_hidraw()), **kwargs)
        info = supply.info()
        if not info.app_running:
            raise SupplyError("the supply is in its firmware loader, not running; power-cycle it")
        return supply

    def request(self, op: int, data: bytes = b"") -> bytes:
        """Send one request and return its reply's data."""
        if op != OP_MEASURE:
            self.sleep(max(0.0, self.guard_until - self.clock()))
        while self.link.read(0.0) is not None:      # a reply that came after its request gave up
            pass
        self.seq = self.seq % 255 + 1
        try:
            self.link.write(frame(op, self.seq, data))
        except OSError as e:
            raise NoSupplyError(f"the supply left USB: {e.strerror}") from e
        deadline = self.clock() + REPLY_TIMEOUT_S
        while (left := deadline - self.clock()) > 0:
            reply = parse(self.link.read(left) or b"")
            if reply and reply[:2] == (op, self.seq):
                return reply[2]
        raise SupplyError(f"no reply to request 0x{op:02x} in {REPLY_TIMEOUT_S} s")

    def _read(self, op: int, size: int, data: bytes = b"") -> bytes:
        reply = self.request(op, data)
        if len(reply) < size:
            raise SupplyError(f"request 0x{op:02x} was refused (a {len(reply)}-byte reply, {size} expected)")
        return reply

    def info(self) -> Info:
        return decode_info(self._read(OP_INFO, 40))

    def measure(self) -> Reading:
        return decode_reading(self._read(OP_MEASURE, 16))

    def settings(self) -> Settings:
        return decode_settings(self._read(OP_SETTINGS, 10, bytes([READ_LIVE])))

    def auto_on(self) -> bool:
        """Whether the supply switches its output on by itself when it gets power."""
        return bool(self._read(OP_SYSTEM, 8)[7])

    def apply(self, *, volts: float | None = None, amps: float | None = None, on: bool | None = None) -> Reading:
        """Change any of the voltage, the current limit and the output switch; return the settled reading."""
        now, before = self.settings(), self.measure()
        target_mv = now.volts_mv if volts is None else round(volts * 1e3)
        limit_ma = now.amps_ma if amps is None else round(amps * 1e3)
        want_on = before.on if on is None else on
        self._refuse_out_of_range(target_mv, limit_ma, now, before)
        payload = struct.pack("<BBHHHH", APPLY_LIVE | now.preset, want_on, target_mv, limit_ma,
                              now.ovp_mv, now.ocp_ma)
        for _attempt in range(2):
            self._write(payload)
            reading = self._settle(want_on, target_mv, limit_ma)
            if self._followed(reading, want_on, target_mv) or (want_on and self._limited(reading, limit_ma)):
                return reading
        state = f"on at {target_mv / 1e3:g} V" if want_on else "off"
        raise SupplyError(f"the supply acknowledged {state} twice but reads {reading.mode}, {reading.volts:g} V")

    def _refuse_out_of_range(self, target_mv: int, limit_ma: int, now: Settings, before: Reading) -> None:
        if not 0 < target_mv <= round(self.max_volts * 1e3):
            raise SupplyError(f"{target_mv / 1e3:g} V is outside this machine's 0 to {self.max_volts:g} V")
        if target_mv > round(before.volts_max * 1e3):
            raise SupplyError(f"{target_mv / 1e3:g} V is more than the supply's {before.volts_in:g} V input "
                              f"allows ({before.volts_max:g} V)")
        if not 0 < limit_ma <= now.ocp_ma:
            raise SupplyError(f"{limit_ma / 1e3:g} A is outside 0 to the supply's {now.ocp_ma / 1e3:g} A trip")

    def _write(self, payload: bytes) -> None:
        ack = self.request(OP_SETTINGS, payload)
        self.guard_until = self.clock() + WRITE_GUARD_S
        if ack != b"\x01":
            raise SupplyError("the supply refused the settings")

    def _settle(self, want_on: bool, target_mv: int, limit_ma: int) -> Reading:
        deadline = self.clock() + SETTLE_S
        held_from: tuple[float, float] | None = None    # when a limited reading began to hold, at what voltage
        while True:
            reading = self.measure()
            now = self.clock()
            if self._followed(reading, want_on, target_mv) or now >= deadline:
                return reading
            if not (want_on and self._limited(reading, limit_ma)):
                held_from = None
            elif held_from is None or reading.volts * 1e3 > held_from[1] + LIMIT_RISE_MV:
                held_from = (now, reading.volts * 1e3)
            elif now - held_from[0] >= LIMIT_HOLD_S:
                return reading
            self.sleep(0.02)

    @staticmethod
    def _followed(reading: Reading, want_on: bool, target_mv: int) -> bool:
        """Whether the measured output is what was asked: off, or on and regulating the voltage."""
        if not want_on or not reading.on:
            return reading.on == want_on
        return reading.mode == "cv" and abs(reading.volts * 1e3 - target_mv) <= max(150.0, 0.02 * target_mv)

    @staticmethod
    def _limited(reading: Reading, limit_ma: int) -> bool:
        """Whether the output is held down by its current limit, as a load does.

        cc alone is not enough: a supply that has just switched on reads cc with no current, and one charging
        its own output reads cc at the limit while its voltage rises (`_settle` waits that out).
        """
        amps_ma = reading.amps * 1e3
        return reading.mode == "cc" and amps_ma > 0 and amps_ma >= limit_ma - max(10.0, 0.05 * limit_ma)


def status(supply: DP100) -> dict:
    now = supply.settings()
    return {"info": asdict(supply.info()), "reading": asdict(supply.measure()),
            "set_volts": now.volts_mv / 1e3, "limit_amps": now.amps_ma / 1e3,
            "trip_volts": now.ovp_mv / 1e3, "trip_amps": now.ocp_ma / 1e3,
            "preset": now.preset, "on_at_power_up": supply.auto_on()}


def print_status(s: dict) -> None:
    info, reading = s["info"], s["reading"]
    print(f"{info['model']}  hardware {info['hardware']}  firmware {info['firmware']}  serial {info['serial']}")
    print(f"output  {reading['mode']}  {reading['volts']:.3f} V  {reading['amps']:.3f} A  "
          f"(set {s['set_volts']:.2f} V, limit {s['limit_amps']:.2f} A)")
    print(f"input   {reading['volts_in']:.2f} V, which allows up to {reading['volts_max']:.2f} V out")
    print(f"fault   {reading['fault']}   {reading['celsius']:.1f} C   "
          f"on at power-up: {'yes' if s['on_at_power_up'] else 'no'}")


def readings(supply: DP100, hz: float, seconds: float | None):
    """(seconds since the first, reading) at `hz` for `seconds`, or until stopped."""
    start = supply.clock()
    while seconds is None or supply.clock() - start < seconds:
        tick = supply.clock()
        yield tick - start, supply.measure()
        supply.sleep(max(0.0, 1.0 / hz - (supply.clock() - tick)))


def watch(supply: DP100, hz: float, seconds: float | None) -> None:
    for t, reading in readings(supply, hz, seconds):
        print(json.dumps({"t": round(t, 4), "volts": reading.volts, "amps": reading.amps, "mode": reading.mode}),
              flush=True)


RIPPLE_HZ = (20.0, 0.5)     # the lowest frequency looked for in the current, and the step between candidates


def ripple(times: list[float], amps: list[float]) -> dict | None:
    """The strongest periodic line in the current, {hz, amps, over_median}: a candidate for the needle's rate, since
    each stroke loads the motor once. `over_median` is its strength over the spectrum's median; near 1 is no line.

    It is only as good as the supply's own sampling, which is not published: a rate above half of how often the
    supply really measures folds down to a lower line. Unproven against a known rate. None with too few readings.
    """
    n = len(amps)
    if n < 64 or times[-1] <= times[0]:
        return None
    mean = sum(amps) / n
    top = 0.5 * (n - 1) / (times[-1] - times[0])        # half the rate the readings came at
    found = []
    for k in range(int((top - RIPPLE_HZ[0]) / RIPPLE_HZ[1])):
        hz = RIPPLE_HZ[0] + k * RIPPLE_HZ[1]
        w = 2.0 * math.pi * hz
        re = sum((a - mean) * math.cos(w * t) for t, a in zip(times, amps, strict=True))
        im = sum((a - mean) * math.sin(w * t) for t, a in zip(times, amps, strict=True))
        found.append((2.0 * math.hypot(re, im) / n, hz))
    if not found:
        return None
    strength, hz = max(found)
    median = sorted(f[0] for f in found)[len(found) // 2]
    return {"hz": hz, "amps": round(strength, 5), "over_median": round(strength / median, 1) if median > 0 else None}


def summary(set_volts: float, times: list[float], held: list[Reading]) -> dict:
    """One held voltage as its readings: what the output delivered, how far it sagged, and the current's ripple."""
    volts, amps = [r.volts for r in held], [r.amps for r in held]
    return {"set_volts": set_volts, "readings": len(held),
            "volts_mean": round(sum(volts) / len(volts), 4), "volts_min": min(volts),
            "amps_mean": round(sum(amps) / len(amps), 4), "amps_max": max(amps),
            "limited": sum(r.mode == "cc" for r in held), "fault": next((r.fault for r in held if r.fault != "none"), "none"),
            "ripple": ripple(times, amps)}


def sweep(supply: DP100, volts: list[float], dwell_s: float, hz: float, each: bool) -> None:
    """Hold the output at each of `volts` for `dwell_s`, a JSON summary a step (and a line a reading with `each`),
    then put the voltage and the switch back as they were found, whatever happened.

    The readings are the supply's own, as fast as `hz` asks up to about 500 a second. A voltage the supply's input
    cannot reach is left out before anything runs, in a `skipped` line: fed 12 V the supply gives 11.7, and a sweep
    to 12 that fails at its last step has run the machine for nothing (2026-11-28).
    """
    before, found = supply.settings(), supply.measure()
    beyond = [v for v in volts if found.volts_max < v <= supply.max_volts]
    if beyond:
        print(json.dumps({"skipped": {"volts": beyond, "volts_in": found.volts_in, "volts_max": found.volts_max}}),
              flush=True)
        volts = [v for v in volts if v not in beyond]
        if not volts:
            raise SupplyError(f"none of the sweep's voltages is within what the supply's {found.volts_in:g} V input "
                              f"allows ({found.volts_max:g} V)")
    try:
        for target in volts:
            supply.apply(volts=target, on=True)
            times, held = [], []
            for t, reading in readings(supply, hz, dwell_s):
                times.append(t)
                held.append(reading)
                if each:
                    print(json.dumps({"set_volts": target, "t": round(t, 4), "volts": reading.volts,
                                      "amps": reading.amps, "mode": reading.mode}), flush=True)
            print(json.dumps({"step": summary(target, times, held)}), flush=True)
    finally:
        supply.apply(volts=before.volts_mv / 1e3, on=found.on)


def volts_list(text: str) -> list[float]:
    """`5,6.5,8` as its voltages."""
    try:
        values = [float(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: voltages separated by commas, as 5,6.5,8") from None
    if not values:
        raise argparse.ArgumentTypeError("at least one voltage")
    return values


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--device", type=Path, help="the hidraw node (default: found by USB id)")
    p.add_argument("--max-volts", type=float, default=12.0, help="the most this will ask for (default 12)")
    sub = p.add_subparsers(dest="verb", required=True)
    sub.add_parser("status", help="what the supply is and delivers").add_argument("--json", action="store_true")
    for verb, text in (("on", "switch the output on"), ("set", "change the voltage or the current limit")):
        s = sub.add_parser(verb, help=text)
        s.add_argument("--volts", type=float)
        s.add_argument("--amps", type=float)
    sub.add_parser("off", help="switch the output off")
    w = sub.add_parser("watch", help="print one JSON reading a line")
    w.add_argument("--hz", type=float, default=50.0)
    w.add_argument("--seconds", type=float)
    b = sub.add_parser("sweep", help="hold each of several voltages and summarise what the output delivered")
    b.add_argument("--volts", type=volts_list, required=True, help="the voltages in order, as 5,6,7,8")
    b.add_argument("--dwell", type=float, default=3.0, help="seconds at each (default 3)")
    b.add_argument("--hz", type=float, default=500.0, help="readings a second (default 500, about its most)")
    b.add_argument("--readings", action="store_true", help="also a JSON line for every reading")
    return p


def run(args: argparse.Namespace, supply: DP100) -> None:
    if args.verb == "status":
        s = status(supply)
        print(json.dumps(s, indent=2)) if args.json else print_status(s)
    elif args.verb == "watch":
        watch(supply, args.hz, args.seconds)
    elif args.verb == "sweep":
        sweep(supply, args.volts, args.dwell, args.hz, args.readings)
    else:
        switch = {"on": True, "off": False, "set": None}[args.verb]
        reading = supply.apply(volts=getattr(args, "volts", None), amps=getattr(args, "amps", None), on=switch)
        print(f"{reading.mode}  {reading.volts:.3f} V  {reading.amps:.3f} A")


def main(argv: list[str] | None = None, open_supply=DP100.open) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args, open_supply(args.device, max_volts=args.max_volts))
    except NoSupplyError as e:
        print(f"tatbot_dp100: {e}", file=sys.stderr)
        return EXIT_UNREACHABLE
    except SupplyError as e:
        print(f"tatbot_dp100: {e}", file=sys.stderr)
        return EXIT_FAILED
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
