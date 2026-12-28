# tatbot e-stop — CircuitPython code.py for Raspberry Pi Pico (RP2040).
#
# Use the existing button's NC (normally closed), voltage-free contact
# between GP2 (physical pin 4) and GND (physical pin 3). For a COM/NC/NO
# switch, use COM and NC; leave NO unused. GP2 uses the internal pull-up:
#
#   button released  -> NC contact closed -> GP2 reads LOW  -> state 1 (OK)
#   button pressed   -> NC contact open   -> GP2 reads HIGH -> state 0 (STOP)
#   any broken wire  -> circuit open      -> GP2 reads HIGH -> state 0 (STOP)
#
# Frames go out the CDC data channel, newline-terminated ASCII:
#
#   EST1 <seq> <state>\n      at 100 Hz, e.g. "EST1 4711 1\n" (1=released, 0=STOP)
#   PRB1 <pseq> <touched>\n   on every GP3 edge and at 50 Hz, e.g. "PRB1 12 0\n"
#                             (PGFUN TP05C NO NPN on GP3 through Schottky diode +
#                             pull-up: LOW = touched -> 1, HIGH = rest/broken -> 0)
#
# The stream itself is the heartbeat: the host e-stops when no
# valid EST1 frame arrives for its timeout, so unplugging the cable, killing this
# firmware, or wedging the Pico all read as STOP. seq is a monotonically
# increasing frame counter so the host can spot a rebooted or wedged sender.
#
# The onboard LED mirrors the state for at-a-glance confidence:
#   solid on    = contact closed (not proof the host receives heartbeats)
#   fast blink  = pressed / circuit open

import time

import board
import digitalio
import supervisor
import usb_cdc

# The host may write FAT metadata while inspecting CIRCUITPY. A safety sensor
# must not restart (or reset its sequence) because of host filesystem traffic.
# Intentional firmware updates require an explicit board reset while unowned.
supervisor.runtime.autoreload = False

FRAME_PERIOD_NS = 10_000_000  # 100 Hz
PROBE_POLL_NS = 1_000_000     # 1 kHz probe edge poll between 100 Hz e-stop ticks
LED_HALF_PERIOD_NS = 50_000_000  # 10 Hz blink, independent of USB progress

nc_pin = digitalio.DigitalInOut(board.GP2)
nc_pin.direction = digitalio.Direction.INPUT
nc_pin.pull = digitalio.Pull.UP

probe_pin = None
if hasattr(board, "GP3"):
    probe_pin = digitalio.DigitalInOut(board.GP3)
    probe_pin.direction = digitalio.Direction.INPUT
    probe_pin.pull = digitalio.Pull.UP

led = digitalio.DigitalInOut(board.LED)
led.direction = digitalio.Direction.OUTPUT

serial = usb_cdc.data
serial.write_timeout = 0  # never let a disconnected/full host stall the loop
seq = 0
pseq = 0
pending = b""
last_touched = (not probe_pin.value) if probe_pin is not None else False
# CircuitPython floats lose sub-frame precision with uptime. At sufficiently
# large values adding 0.010 rounds back to the same timestamp and floods USB.
# Keep absolute deadlines in integer nanoseconds; convert only the small sleep.
next_frame_ns = time.monotonic_ns()


def _flush(buf):
    if not buf:
        return b""
    try:  # CircuitPython has no contextlib
        written = serial.write(buf)
        if written:
            return buf[written:]
    except Exception:
        pass
    return buf


while True:
    # NC to GND: LOW = circuit closed = released/OK.
    released = not nc_pin.value
    state = 1 if released else 0

    # Host may not be reading yet (or ever); never block on a full buffer.
    # A nonblocking CDC write may accept only part of a frame, so retain the
    # unsent suffix and finish it before starting another frame. Otherwise two
    # writes can merge into malformed input such as "EST1 12EST1 13 0\n".
    if not pending:
        pending = b"EST1 %d %d\n" % (seq, state)
        if probe_pin is not None and seq % 2 == 0:
            touched = not probe_pin.value
            last_touched = touched
            pending += b"PRB1 %d %d\n" % (pseq, 1 if touched else 0)
            pseq += 1
        seq += 1
    pending = _flush(pending)

    led.value = released or (time.monotonic_ns() // LED_HALF_PERIOD_NS % 2 == 0)

    next_frame_ns += FRAME_PERIOD_NS
    now_ns = time.monotonic_ns()
    if now_ns >= next_frame_ns:
        next_frame_ns = now_ns  # fell behind; don't burst to catch up
        continue
    if probe_pin is None:
        time.sleep((next_frame_ns - now_ns) / 1_000_000_000)
        continue
    # Poll GP3 at ~1 kHz between e-stop ticks so probe edges go out within ~1 ms.
    while now_ns < next_frame_ns:
        touched = not probe_pin.value
        if touched != last_touched:
            last_touched = touched
            if len(pending) < 128:
                pending += b"PRB1 %d %d\n" % (pseq, 1 if touched else 0)
                pseq += 1
            pending = _flush(pending)
        step_ns = next_frame_ns - now_ns
        if step_ns > PROBE_POLL_NS:
            step_ns = PROBE_POLL_NS
        time.sleep(step_ns / 1_000_000_000)
        now_ns = time.monotonic_ns()
