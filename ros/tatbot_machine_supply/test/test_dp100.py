"""The DP100 driver against an emulated supply that keeps the firmware's habits: stale bytes after a
reply's checksum, a write that a prompt settings read cancels, an on/off byte that can lie. Stdlib +
pytest, no ROS, no hardware:

    python3 -m pytest -q ros/tatbot_machine_supply/test
"""
import importlib.util
import json
import struct
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tatbot_dp100.py"
spec = importlib.util.spec_from_file_location("tatbot_dp100", SCRIPT)
dp = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = dp
spec.loader.exec_module(dp)


class Clock:
    def __init__(self):
        self.t = 100.0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


class FakeSupply:
    """A DP100 on a 20 V input with nothing connected, as the protocol descriptions report it."""

    APPLY_DELAY_S = 0.02

    def __init__(self, clock: Clock):
        self.clock = clock
        self.replies: list[bytes] = []
        self.requests: list[tuple[int, bytes]] = []
        self.live = {"preset": 0, "state": 1, "mv": 5000, "ma": 500, "ovp": 30500, "ocp": 5050}
        self.out_on, self.out_mv = False, 0
        self.pending: tuple[float, bool, int] | None = None
        self.area = dp.APP_RUNNING
        self.ignore_writes = 0          # acknowledge this many writes without applying them
        self.startup_cc = 0             # this many measurements after switching on read cc at 0 V, 0 A
        self.load: tuple[int, int] | None = None        # a load held at the limit: (mV, mA) it reads
        self.charging: list[tuple[int, int]] = []       # (mV, mA) of cc readings while the output charges
        self.silent = False
        self.input = (20168, 19550)     # the input's mV and the most it allows out
        self.late: bytes | None = None  # a reply to an earlier request, delivered before the next one's

    def write(self, report: bytes) -> None:
        assert len(report) == dp.REPORT and report[0] == dp.HOST
        op, seq, size = report[1], report[2], report[3]
        data = report[4:4 + size]
        assert struct.unpack_from("<H", report, 4 + size)[0] == dp.crc16(report[:4 + size])
        self.requests.append((op, data))
        if self.silent:
            return
        if self.late:
            self.replies.append(self.late)
            self.late = None
        self.replies.append(self._reply(op, seq, self._answer(op, data)))

    def read(self, timeout: float) -> bytes | None:
        if self.replies:
            return self.replies.pop(0)
        self.clock.sleep(timeout)
        return None

    def _reply(self, op: int, seq: int, data: bytes) -> bytes:
        body = bytes([dp.DEVICE, op, seq, len(data)]) + data
        return (body + struct.pack("<H", dp.crc16(body))).ljust(dp.REPORT, b"\xee")    # stale bytes, not zeros

    def _advance(self) -> None:
        if self.pending and self.clock.now() >= self.pending[0]:
            _, self.out_on, self.out_mv = self.pending
            self.pending = None

    def _output(self) -> tuple[int, int, int]:
        """What a measurement reads: mode, millivolts and milliamps."""
        if not self.out_on:
            return dp.MODE_OFF, 0, 0
        if self.startup_cc:
            self.startup_cc -= 1
            return dp.MODE_CC, 0, 0
        if self.charging:
            return dp.MODE_CC, *self.charging.pop(0)
        if self.load:
            return dp.MODE_CC, *self.load
        return dp.MODE_CV, self.out_mv, 0

    def _answer(self, op: int, data: bytes) -> bytes:
        self._advance()
        if op == dp.OP_INFO:
            return struct.pack("<16sHHHH12sHBB", b"ATK-DP100\0" + b"\xff" * 6, 14, 15, 11, self.area,
                               bytes(range(12)), 2026, 9, 28)
        if op == dp.OP_MEASURE:
            mode, mv, ma = self._output()
            return struct.pack("<HHHHHhHBB", self.input[0], mv, ma, self.input[1], 284, 282, 5083, mode, 0)
        if op == dp.OP_SYSTEM:
            return struct.pack("<HHBBBB", 80, 1050, 2, 2, 1, 0)
        assert op == dp.OP_SETTINGS
        if len(data) == 1:
            self.pending = None         # the firmware's race: a settings read cancels a write not yet applied
            live = self.live
            return struct.pack("<BBHHHH", live["preset"], live["state"], live["mv"], live["ma"], live["ovp"],
                               live["ocp"])
        index, state, mv, ma, _ovp, _ocp = struct.unpack("<BBHHHH", data)
        assert index == dp.APPLY_LIVE | self.live["preset"]
        self.live.update(state=state, mv=mv, ma=ma)        # the trips are acknowledged and ignored
        if self.ignore_writes:
            self.ignore_writes -= 1
        else:
            self.pending = (self.clock.now() + self.APPLY_DELAY_S, bool(state), mv)
        return b"\x01"


@pytest.fixture
def rig():
    clock = Clock()
    fake = FakeSupply(clock)
    return fake, dp.DP100(fake, clock=clock.now, sleep=clock.sleep), clock


def writes(fake: FakeSupply) -> list[bytes]:
    return [data for op, data in fake.requests if op == dp.OP_SETTINGS and len(data) == 10]


def test_crc_and_request_frames_match_frames_seen_on_the_wire():
    assert dp.crc16(b"123456789") == 0x4B37
    assert dp.frame(dp.OP_INFO, 0)[:6] == bytes.fromhex("fb10000030c5")
    assert dp.frame(dp.OP_MEASURE, 0)[:6] == bytes.fromhex("fb300000310f")
    assert dp.frame(dp.OP_SETTINGS, 0, b"\x80")[:7] == bytes.fromhex("fb35000180ce28")
    assert len(dp.frame(dp.OP_SETTINGS, 0, b"\x80")) == 64


def test_parse_reads_the_declared_length_and_rejects_anything_else():
    ack = bytes.fromhex("fa350001013388")
    assert dp.parse(ack + b"\xee" * 57) == (dp.OP_SETTINGS, 0, b"\x01")
    assert dp.parse(bytes.fromhex("fa350001013389").ljust(64, b"\0")) is None      # checksum
    assert dp.parse(bytes.fromhex("fb350001013388").ljust(64, b"\0")) is None      # a request, not a reply
    assert dp.parse(bytes([dp.DEVICE, 0x30, 0, 60]).ljust(64, b"\0")) is None      # longer than a report
    assert dp.parse(b"") is None


def test_status_decodes_identity_reading_and_settings(rig):
    fake, supply, _ = rig
    s = dp.status(supply)
    assert s["info"] == {"model": "ATK-DP100", "hardware": "1.4", "firmware": "1.5",
                         "serial": bytes(range(12)).hex(), "app_running": True}
    assert s["reading"]["volts_in"] == pytest.approx(20.168) and s["reading"]["volts_max"] == pytest.approx(19.55)
    assert s["reading"]["mode"] == "off" and s["reading"]["on"] is False and s["reading"]["fault"] == "none"
    assert (s["set_volts"], s["limit_amps"], s["trip_volts"], s["trip_amps"]) == (5.0, 0.5, 30.5, 5.05)
    assert s["on_at_power_up"] is False


def test_on_writes_every_field_and_returns_the_settled_reading(rig):
    fake, supply, _ = rig
    reading = supply.apply(volts=6.0, amps=1.5, on=True)
    assert reading.on and reading.mode == "cv" and reading.volts == pytest.approx(6.0)
    assert writes(fake) == [struct.pack("<BBHHHH", 0x20, 1, 6000, 1500, 30500, 5050)]


def test_a_voltage_change_keeps_the_measured_switch_state_not_the_settings_byte(rig):
    fake, supply, _ = rig
    assert fake.live["state"] == 1 and not fake.out_on      # the settings say on; the output is off
    reading = supply.apply(volts=7.5)
    assert not reading.on
    assert writes(fake) == [struct.pack("<BBHHHH", 0x20, 0, 7500, 500, 30500, 5050)]


def test_a_settings_read_straight_after_a_write_does_not_cancel_it(rig):
    fake, supply, clock = rig
    supply.apply(volts=6.0, on=True)
    supply.apply(volts=9.0)
    wrote_at = clock.now()
    supply.guard_until = wrote_at + dp.WRITE_GUARD_S
    fake.pending = (wrote_at + fake.APPLY_DELAY_S, True, 11000)     # a write the supply has not applied yet
    supply.settings()
    assert clock.now() >= wrote_at + dp.WRITE_GUARD_S
    assert supply.measure().volts == pytest.approx(11.0)


def test_a_write_the_output_did_not_follow_is_sent_once_more(rig):
    fake, supply, _ = rig
    fake.ignore_writes = 1
    assert supply.apply(volts=6.0, on=True).volts == pytest.approx(6.0)
    assert len(writes(fake)) == 2


def test_an_output_that_never_follows_is_an_error(rig):
    fake, supply, _ = rig
    supply.apply(volts=6.0, on=True)
    fake.ignore_writes = 2
    with pytest.raises(dp.SupplyError, match="acknowledged off twice but reads cv, 6 V"):
        supply.apply(on=False)


def test_a_cc_reading_at_no_current_is_waited_out(rig):
    fake, supply, _ = rig
    fake.startup_cc = 3         # a real unit read cc, 0 V, 0 A first, then cv at the set voltage
    reading = supply.apply(volts=3.0, amps=0.1, on=True)
    assert (reading.mode, reading.volts) == ("cv", pytest.approx(3.0))
    assert len(writes(fake)) == 1


def test_an_output_stuck_in_cc_at_no_current_is_an_error(rig):
    fake, supply, _ = rig
    fake.startup_cc = 10**6
    with pytest.raises(dp.SupplyError, match="acknowledged on at 3 V twice but reads cc, 0 V"):
        supply.apply(volts=3.0, amps=0.1, on=True)


def test_a_rising_output_at_the_current_limit_is_waited_out(rig):
    fake, supply, _ = rig
    fake.charging = [(mv, 91) for mv in range(200, 2600, 200)]      # as that unit charged its output to 3 V
    reading = supply.apply(volts=3.0, amps=0.1, on=True)
    assert (reading.mode, reading.volts) == ("cv", pytest.approx(3.0))
    assert len(writes(fake)) == 1


@pytest.mark.parametrize("ma", [1500, 1440])
def test_a_load_at_the_current_limit_is_followed(rig, ma):
    fake, supply, _ = rig
    fake.load = (2100, ma)      # a load drawing the limit holds the voltage down
    reading = supply.apply(volts=6.0, amps=1.5, on=True)
    assert (reading.mode, reading.amps) == ("cc", pytest.approx(ma / 1e3))
    assert len(writes(fake)) == 1


def test_refuses_more_than_the_machine_or_the_input_allows(rig):
    fake, supply, _ = rig
    with pytest.raises(dp.SupplyError, match="outside this machine's 0 to 12 V"):
        supply.apply(volts=12.5)
    with pytest.raises(dp.SupplyError, match="outside 0 to the supply's 5.05 A trip"):
        supply.apply(amps=6.0)
    bench = dp.DP100(fake, max_volts=30.0, clock=supply.clock, sleep=supply.sleep)
    with pytest.raises(dp.SupplyError, match=r"more than the supply's 20.168 V input allows \(19.55 V\)"):
        bench.apply(volts=24.0)
    assert writes(fake) == []


def test_a_late_reply_to_an_earlier_request_is_not_taken_for_this_one(rig):
    fake, supply, _ = rig
    fake.late = fake._reply(dp.OP_MEASURE, 200, struct.pack("<HHHHHhHBB", 0, 9999, 0, 0, 0, 0, 0, 1, 0))
    assert supply.measure().volts == 0.0


def test_silence_is_an_error_and_a_refused_read_is_named(rig):
    fake, supply, _ = rig
    fake.silent = True
    with pytest.raises(dp.SupplyError, match="no reply to request 0x30"):
        supply.measure()
    fake.silent = False
    fake._answer = lambda op, data: b"\x00"
    with pytest.raises(dp.SupplyError, match="request 0x30 was refused"):
        supply.measure()


def test_find_hidraw_matches_the_usb_id(tmp_path):
    for name, hid_id in (("hidraw0", "0003:0000046D:0000C52B"), ("hidraw3", "0003:00002E3C:0000AF01")):
        (tmp_path / name / "device").mkdir(parents=True)
        (tmp_path / name / "device" / "uevent").write_text(f"DRIVER=hid-generic\nHID_ID={hid_id}\nHID_NAME=x y\n")
    assert dp.find_hidraw(tmp_path, Path("/dev")) == Path("/dev/hidraw3")
    (tmp_path / "hidraw3" / "device" / "uevent").write_text("HID_ID=0003:00000000:00000000\n")
    with pytest.raises(dp.NoSupplyError, match="USB device mode"):
        dp.find_hidraw(tmp_path, Path("/dev"))


def test_cli_prints_status_and_maps_errors_to_exit_codes(rig, capsys):
    fake, supply, _ = rig

    def opened(device, max_volts):
        assert device is None and max_volts == 12.0
        return supply

    assert dp.main(["status", "--json"], opened) == 0
    assert json.loads(capsys.readouterr().out)["info"]["model"] == "ATK-DP100"
    assert dp.main(["on", "--volts", "6"], opened) == 0
    assert capsys.readouterr().out.startswith("cv  6.000 V")
    assert dp.main(["set", "--volts", "13"], opened) == dp.EXIT_FAILED
    assert "outside this machine's" in capsys.readouterr().err

    def absent(device, max_volts):
        raise dp.NoSupplyError("no DP100 on USB")

    assert dp.main(["off"], absent) == dp.EXIT_UNREACHABLE


def test_a_sweep_holds_each_voltage_and_puts_the_output_back_as_found(rig, capsys):
    fake, supply, _ = rig
    supply.apply(volts=6.0, on=True)
    dp.sweep(supply, [5.0, 8.0], dwell_s=0.1, hz=50.0, each=False)
    steps = [json.loads(line)["step"] for line in capsys.readouterr().out.splitlines()]
    assert [(s["set_volts"], s["volts_mean"], s["limited"]) for s in steps] == [(5.0, 5.0, 0), (8.0, 8.0, 0)]
    assert all(s["readings"] >= 5 and s["fault"] == "none" for s in steps)
    assert (fake.out_on, fake.out_mv) == (True, 6000)


def test_ripple_finds_a_periodic_load_and_says_how_far_it_stands_out():
    import math
    times = [k / 500.0 for k in range(1000)]
    found = dp.ripple(times, [0.4 + 0.05 * math.sin(2 * math.pi * 87.0 * t) for t in times])
    assert found["hz"] == 87.0 and found["amps"] == pytest.approx(0.05, abs=0.002) and found["over_median"] > 20
    assert dp.ripple(times[:10], [0.4] * 10) is None
    assert dp.ripple(times, [0.4] * 1000)["over_median"] is None


def test_a_sweep_leaves_out_what_the_input_cannot_reach_before_anything_runs(rig, capsys):
    fake, supply, _ = rig
    fake.input = (12080, 11740)
    supply.apply(volts=6.0, on=False)
    dp.sweep(supply, [11.0, 12.0], dwell_s=0.04, hz=50.0, each=False)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0]["skipped"]["volts"] == [12.0] and lines[0]["skipped"]["volts_max"] == pytest.approx(11.74)
    assert [line["step"]["set_volts"] for line in lines[1:]] == [11.0]
    assert (fake.out_on, fake.out_mv) == (False, 6000)
    with pytest.raises(dp.SupplyError, match="none of the sweep's voltages"):
        dp.sweep(supply, [12.0], dwell_s=0.04, hz=50.0, each=False)
    assert fake.out_on is False


def test_a_sweep_that_fails_still_puts_the_output_back(rig, capsys):
    fake, supply, _ = rig                                   # found off, set to 5 V
    with pytest.raises(dp.SupplyError, match="outside this machine's"):
        dp.sweep(supply, [7.0, 13.0], dwell_s=0.04, hz=50.0, each=True)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0]["set_volts"] == 7.0 and lines[-1]["step"]["set_volts"] == 7.0
    assert (fake.out_on, fake.live["mv"]) == (False, 5000)


def test_the_sweep_verb_reads_its_voltages(rig, capsys):
    _, supply, _ = rig
    assert dp.main(["sweep", "--volts", "5,6", "--dwell", "0.04"], lambda device, max_volts: supply) == 0
    assert len(capsys.readouterr().out.splitlines()) == 2
    with pytest.raises(SystemExit):
        dp.main(["sweep", "--volts", "5;6"], lambda device, max_volts: supply)


def test_open_refuses_a_supply_in_its_firmware_loader(rig, monkeypatch):
    fake, _, clock = rig
    fake.area = 0x55
    monkeypatch.setattr(dp, "Hidraw", lambda path: fake)
    with pytest.raises(dp.SupplyError, match="firmware loader"):
        dp.DP100.open(Path("/dev/hidraw9"), clock=clock.now, sleep=clock.sleep)
