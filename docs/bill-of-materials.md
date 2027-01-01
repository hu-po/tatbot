---
summary: Sanitized bill of materials for the Tatbot demo stack
tags: [hardware, bom, reference]
updated: 2026-12-28
audience: [dev, artist, contributor]
---

# Bill of materials

This page describes the hardware class of the current Tatbot demo stack without
publishing private asset identities, network topology, calibration, live state,
or safety-acceptance evidence.

## Demo stack hardware

The project demos and develops against the demo stack:

| Group | What it covers |
| --- | --- |
| Robot arm | One UFACTORY xArm 7 with its control box and power supply |
| Control computer (`ros` node) | NVIDIA Jetson Thor driving the ROS 2 execution stack, the fleet bus router, the viewer hub and the trackers |
| Wrist sensing | Two [Intel RealSense D405](https://www.digikey.com/en/product-highlight/i/intel-realsense/d405-depth-camera) depth cameras on camera modules on the xArm's four-port wrist hub |
| Overhead sensing | One Intel RealSense D555 PoE RGB-D camera |
| Palette station | Raspberry Pi 5 carrying the latching hardware e-stop button, the palette touch probe and the palette camera |
| Ultrasound tooling | Dual-head wireless ultrasound probe (linear and convex heads) carried on the wrist hub's probe module |
| Tattoo and marker tooling | [Ambition Lutin](https://www.ambition-tattoo.com/collections/ambition-rotary-tattoo-pen-series) rotary machine, needle cartridges, inks, caps, press-mode markers, and practice-skin forms |
| Networking and PoE | Travel router, unmanaged gigabit switch, and a PoE+ switch (TP-Link TL-SG1210MP: eight gigabit PoE+ ports, 123 W power budget, two gigabit uplinks, 16 KB jumbo-frame support; [manufacturer specifications](https://www.tp-link.com/us/business-networking/soho-switch-poe/tl-sg1210mp/v1/)) |
| Operator station | DGX Spark-class computer with a cordless Android tablet for the kiosk (screen, microphone and speaker), a keyboard, and a direct 10 GbE cable to the `ros` node |
| Power distribution | Portable power station and cell leads |

Shared lab networking, storage, control-plane services, operator/development
computers, fabrication tools, and facilities remain outside this list.
Consumable quantities depend on the experiment plan.

Prices change, so collect dated quotes before buying. Hardware presence does
not authorize powered use; follow the repository's safety contracts and
operator gates.
