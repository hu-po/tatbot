---
summary: Public safety and responsible-testing boundary
tags: [safety, responsible-use]
updated: 2026-12-28
audience: [all]
---

# Safety

Tatbot is an experimental robot arm for ultrasound, tattooing, and drawing on
skin. The ROS 2 stack operates on silicone practice parts and human skin with
needle cartridges, markers, and wireless ultrasound probes. Nothing in this
repository is a medical device.

## Interlocks

These stop or bound motion on every substrate:

- The [e-stop](estop.md): heartbeat silence freezes every connected arm.
- The arm controllers' limits.
- The xArm controller’s collision trip, the plan-time depth bound, and the session’s guarded retract after a trip.
- The snag guard on a riding needle, and guarded contact touches for ultrasound probes (a probe that loses contact re-touches rather than pressing deeper, and a contact scan lifts off if probe frames stop).
- Exclusive driver ownership: one process drives an arm at a time.

## Advisory path selection

- Body-observer clearance checks prefer transit paths that keep clear of an observed person during human sessions; they are advisory path selection, never a blocking interlock.

## Development practice

- Simulation, replay and no-arm tests are the quickest way to check software.
- Keep an operator at the physical stop whenever motion is enabled.
- Treat an unknown calibration, tool, model, or dataset as untrusted input.
- Record the exact revision and test conditions for physical observations.

## Claims and evidence

Separate measured results, simulations, hypotheses, and release notes. A
simulated or unit-tested result is not a physical measurement.
