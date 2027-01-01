---
summary: Public safety scope for the hardware e-stop interface
tags: [safety, hardware]
updated: 2026-12-30
audience: [dev, contributor]
---

# E-stop

The e-stop is a fail-safe input shared by motion-capable components. The
drawing driver reads the heartbeat over serial or UDP.

## Public contract

- The driver requires a fresh heartbeat with a stable released state for motion.
- On a stable press or heartbeat timeout, the driver latches a hold at the
  arm's measured joint positions. Releasing the button never goes on with
  a drawing. One that it stopped lifts its pen and lands at the release
  (`session.estop_release: land` in `stack.yaml`). An arm that was not drawing
  holds until `tatbot ros decide`.
- Recovery must re-seed command state from measured state before resuming.
- The e-stop is a motion stop, not a guarantee that power is removed.

The firmware and consumer implementations are in
`firmware/estop_pico/`, the drawing
driver's reader (`ros/tatbot_hardware/src/estop.cpp`) and the network
relay (`ros/tatbot_estop_relay/`, `rust/tatbot-relay/`). Their protocol and
timeout tests are `ros/tatbot_hardware/test/test_hw_estop.cpp`,
`test_hw_relay.cpp`, `rust/tatbot-relay/tests/` and
`scripts/tests/test_estop_firmware.py`. Change them together with the code.

On the `ros` node, `tatbot status` builds its `estop_heartbeat` row from the
drawing arm's `SafetyState` through the same local client `tatbot ros status`
uses, without opening the serial device or UDP port a second time. It reports
`ok` only when the stack runs a live e-stop reader (`serial` or `udp`), a valid
heartbeat has been heard and is fresh (`estop_ok` true, `estop_age_s >= 0`),
and the drawing arm is not latched. A stopped or silent e-stop (`estop_ok`
false) or a latched drawing arm is reported as `failed`, even with
`estop=none`. With `estop=none`, an unlatched arm reporting `estop_ok` true
is `unknown`. A missing stack or drawing-arm `SafetyState` also gives
`unknown`. On nodes without the `ros` role,
`estop_heartbeat` is `not_applicable`. This row is observability only and is
never an input to the motion safety path.

## One button through the network relay

A single button can stop more than one arm. The palette Raspberry Pi reads the
button's normally-closed contact and sends the same `EST1 <seq> <state>` frame,
one per UDP datagram at 100 Hz, to every reader, including the ROS 2 drawing
driver. The driver accepts well-formed frames from the relay's address. While
the stream is fresh, it accepts increasing sequence numbers, including gaps.
It changes the button state after three agreeing accepted frames. A lost,
malformed or reordered datagram leaves the freshness timer running from the
last accepted frame. Once that frame is more than 0.15 s old, the driver
reports a stop. After a timeout it accepts a new sequence and needs three
agreeing frames to establish the button state again.

The tattoo machine's power switch on the same Pi is a reader too, over the
Pi's loopback. The e-stop freezes the arms but never cuts power, and a machine
left running over a frozen arm would strike one spot, so the switch powers the
machine only while the newest frame reads released and is at most 0.15 s old,
and while the drawing session's own commands keep coming and ask for it. Once
the e-stop reads pressed or silent, releasing it does not restart the machine:
the session must ask for it off and then on again.

## Testing boundary

Run parser, timeout, reconnect, and launcher tests with no arm connected. A
motion entry point validates its live heartbeat; this document adds no separate
per-command operator confirmation. The remaining physical-test boundaries are
in [Safety scope](safety.md).
