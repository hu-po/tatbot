---
summary: Cameras, calibration, live Rerun viewer, tracker replay, and overhead observers
tags: [vision, cameras, rerun, tracking]
updated: 2026-12-30
audience: [dev, contributor]
---

# Vision

Tatbot's vision stack combines a fixed overhead Intel RealSense D555 (Ethernet DDS) with two wrist-mounted Intel RealSense D405 cameras, `wrist_1` and `wrist_2`. One of the two may link at USB 2, and one may lose pictures on its way here: `tatbot rig check` says which, and how many. Rust `visiond` is the only program that opens any of them, one process for the overhead and one for the wrist; everything else reads its sockets or the bus. Camera assignments live in `rust/visiond/config/vision.toml` and fiducial inventory in `config/fiducials.json` (`docs/fiducials.md`).

## Frame contract

`visiond` emits synchronized RGB-D frames behind one `FrameRecord` contract (`rust/visiond/`) with explicit profiles, global-time timestamps, and SHA-256 recorded payloads. Coordinates follow right-handed Z-up conventions; the overhead D555 color optical frame defines `world` for arm registration.

## Wrist cameras

`visiond` streams both D405s all the time at 1280×720, 5 frames a second, whether or not the drawing stack runs. Each camera sends sets of its own, colour with depth aligned to it, and the colour frame carries the AprilTags found in it (`tags`).

Exposure is measured on the skin beside a pen's tip (`auto_exposure_roi` in `vision.toml`). A tool that fills that region, like the ultrasound probe, names its own in its datasheet (`wrist_exposure_roi`, `config/tools/`). `visiond` reads the fitted tool from the record `tatbot ros cartridge fit` writes on the arm's node and moves the region when it changes, without stopping the cameras. The unit's run log names the tool and the region, and each frame carries the region the camera says it used (`exposure_roi_left` and so on).

## Calibration

- **Camera bundles:** Versioned, content-addressed intrinsics/extrinsics validated against the active sensor profile (`visiond validate-calibration` / `finalize-calibration`).
- **Arm & wrist calibration:** `tatbot ros register` registers the xArm base in `world`; `tatbot ros calib wristcam` and `gauge` calibrate the wrist D405 hand-eye and depth-pinned wrist gauge (`ros/README.md` §7).

## Live viewer

Tatbot runs **one fleet Rerun viewer**, a headless server on the `rerun-server` node with one shared Demo tab blueprint (`scripts/lib/tatbot_rerun.py`, `tatbot viewer`). Never spawn a local viewer or call `rr.init` directly.

- Use `tatbot viewer view <file>` to inspect `.rrd` recordings under the configured memory cap.
- `tatbot_rerun` (ROS bridge) and `tatbot-cockpit` (camera re-encoder) stream display-only data (Scene, Design, wrist cameras, D555, host temps) and never gate or stop motion.
- Use `tatbot viewer reset` to restore the default Demo tab layout and bounds.

## Tracker catalog

`config/trackers.yaml` catalogs all skin/page tracking methods, their measured errors, failure modes, and evidence provenance (`rig`, `replay`, or `sim`); `config/tracking-profiles.yaml` selects per-tracker modes (`off`, `shadow`, `fused`) by context (`surface`, `site`, `stencil`, `tool`, `contact`). Only `rig` or `replay` evidence may fuse on physical hardware. See [tracking](tracking.md) and `tatbot track status`.

### Tracker reading rows

The replay tools write each tracker's readings as validated `tatbot.track-reading/1` rows (`scripts/lib/track_reading.py`), so all trackers are scored alike.

### Tracker replay

`tatbot track replay` (`scripts/vision/track_replay.py`) runs dense/feature matchers (LoFTR, SIFT) over wrist D405 frames stored in a run copy, against its logged tag fits, writing `tatbot.track-reading/1` rows and printing a scoreboard. A drawing stores no such frames. Optional torch/kornia dependencies stay isolated in `scripts/vision/requirements-track-replay.txt`.

## Fixed overhead depth camera & observers

The D555 sits inverted below the LED panel on a two-link I-XTECH Hero MI01
arm clamped to the lower table. The Rerun Demo view shows the assembly in
the arm base frame. Registration locates the optical center. The bracket,
clamp and panel are estimated from photographs. Repositioning the arm
changes the camera pose even if its stream settings stay the same.

- **`visiond` (D555):** Streams aligned overhead RGB-D over a local Unix socket and Zenoh bus; handles capture recovery automatically.
- **`constellationd` (`rust/trackd`, `scripts/vision/constellation_observer.py`):** Lifts AprilTag 36h11 sticker corners onto aligned overhead depth to publish where the stickers are (`/tatbot/constellation_overhead` via `tatbot_bridge`). Integer corner windows that fail the primary 15×15 mirrored trimmed-mean depth estimator retry once on the central 7×7 (requiring `>= 15` mirrored pixels strictly within `10 mm` of the 7×7 median and strictly inside `0.05–3.0 m`), preserving successful 15×15 estimates, bilinear four-window interpolation, arm exclusion, edge bounds, and the `1.0 mm` four-corner plane cutoff. A sticker those windows do not lift (no depth, or not a sticker's shape), as at the edge of a limb or a block, is read once more from its own pixels within `6 px` of each corner and held to the same shape checks. A sticker kept lately that a turn's passes miss is looked for once more in a `72 px` square where it was, and only that sticker is taken there.
- **`posed` / `headd` (`scripts/vision/pose_observer.py`, `head_observer.py`):** Publish the person's SOMA skeleton (`tatbot.body-pose/2`, `motion_authority: false`) and a rigid 6-DoF head pose (`/tatbot/head`), for observation and for a run's bag.

## Body observer

`posed` places the whole person in the overhead view, whoever that is. A run says what it works on: `tatbot ros draw --works-on person` or `practice` (a silicone limb or head, an ultrasound block), else its program's substrate, and human skin is a person.

- **On a person** a way with the pen up that would come nearer than 50 mm to their body goes over the top instead, when that leaves at least 10 mm more room. The joints the depth did not confirm are the model's guesses, used only where no measured one is at hand. Nothing is refused because of the skeleton.
- **On a practice part** the session does not read it: the person it sees is standing behind the bench.

## Motion authority

Perception observers and the viewer are advisory only; only the ROS 2 stack's implemented interlocks (`ros/README.md` §8) block or command arm motion.
