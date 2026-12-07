---
summary: Public safety scope for the hardware e-stop interface
tags: [safety, hardware]
updated: 2026-11-19
audience: [dev, contributor]
---

# E-stop

The e-stop is a fail-safe input shared by motion-capable components. A valid
heartbeat is required before a production motion entry point may command an
arm; a pressed, disconnected, malformed, or timed-out signal must stop motion.

## Public contract

- The stop path fails closed: loss of signal is treated as a stop.
- Motion consumers must hold or safely retract according to their local
  hardware contract; they must not continue stale targets.
- Recovery must re-seed command state from measured state before resuming.
- The e-stop is a motion stop, not a guarantee that power is removed.

The firmware and consumer implementations are in
`firmware/estop_pico/`, the drawing
driver's reader (`ros/tatbot_hardware/src/estop.cpp`) and the network
relay (`ros/tatbot_estop_relay/`). Keep their protocol and timeout tests
together with code changes.

On the `ros` node, `tatbot status` builds its `estop_heartbeat` row from the
drawing arm's `SafetyState` through the same local client `tatbot ros status`
uses, without opening the serial device or UDP port a second time. It reports
`ok` only when the stack runs a live e-stop reader (`serial` or `udp`), a valid
heartbeat has been heard and is fresh (`estop_ok` true, `estop_age_s >= 0`),
and the drawing arm is not latched. A stopped or silent e-stop (`estop_ok`
false) or a latched drawing arm is reported as `failed`. When the stack is
down, publishes no `SafetyState` for the drawing arm, or runs with
`estop=none`, the row is reported as `unknown` (`no stack: e-stop unknown` when
the stack is down), never `ok`. On nodes without the `ros` role,
`estop_heartbeat` is `not_applicable`. This row is observability only and is
never an input to the motion safety path.

## One button through the network relay

A single button can stop more than one arm. The palette Raspberry Pi reads the
button's normally-closed contact and sends the same `EST1 <seq> <state>` frame,
one per UDP datagram at 100 Hz, to every reader, including the ROS 2 drawing
driver. Each reader:

- accepts datagrams only from the relay's address; anything else is silence,
  never a release;
- drops a reordered or replayed frame while the stream is fresh, and re-seeds
  the sequence after silence;
- decides on three agreeing frames, like the serial path;
- treats silence longer than the relay path's budget (0.15 s) as a stop.

A datagram lost on the way to a reader stops that reader's arm.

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
