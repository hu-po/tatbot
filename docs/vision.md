---
summary: Cameras, calibration, live Rerun viewer, tracker replay, and overhead observers
tags: [vision, cameras, rerun, tracking]
updated: 2026-12-10
audience: [dev, contributor]
---

# Vision

Tatbot's vision stack combines a fixed overhead Intel RealSense D555 (owned by Rust `visiond` over Ethernet DDS) with two wrist-mounted Intel RealSense D405 cameras (`wrist_1` USB 3, `wrist_2` USB 2.1, owned by the ROS 2 drawing stack). Camera assignments live in `rust/visiond/config/vision.toml` and fiducial inventory in `config/fiducials.json` (`docs/fiducials.md`).

## Frame contract

`visiond` emits synchronized RGB-D frames behind one `FrameRecord` contract (`rust/visiond/`) with explicit profiles, global-time timestamps, and SHA-256 recorded payloads. Coordinates follow right-handed Z-up conventions; the overhead D555 colour optical frame defines `world` for arm registration.

## Calibration

- **Camera bundles:** Versioned, content-addressed intrinsics/extrinsics validated against the active sensor profile (`visiond validate-calibration` / `finalize-calibration`).
- **Arm & wrist calibration:** `tatbot ros register` registers the xArm base in `world`; `tatbot ros calib wristcam` and `gauge` calibrate the wrist D405 hand-eye and depth-pinned wrist gauge (`ros/README.md` §7).

## Live viewer

Tatbot runs **one fleet Rerun viewer**, a headless server on the `rerun-server` node with one shared Demo tab blueprint (`scripts/lib/tatbot_rerun.py`, `tatbot viewer`). Never spawn a local viewer or call `rr.init` directly; `scripts/check rerun-caps` enforces this.

- Use `tatbot viewer view <file>` to inspect `.rrd` recordings under the configured memory cap.
- `tatbot_rerun` (ROS bridge) and `tatbot-cockpit` (camera re-encoder) stream display-only data (Scene, Design, wrist cameras, D555, host temps) and never gate or stop motion.
- Use `tatbot viewer reset` to restore the default Demo tab layout and bounds.

## Tracker catalogue

`config/trackers.yaml` catalogues all skin/page tracking methods, their measured errors, failure modes, and evidence provenance (`rig`, `replay`, or `sim`); `config/tracking-profiles.yaml` selects per-tracker modes (`off`, `shadow`, `fused`) by context (`surface`, `site`, `stencil`, `tool`, `contact`). Only `rig` or `replay` evidence may fuse on physical hardware. See [tracking](tracking.md) and `tatbot track status`.

### Tracker reading rows

Every tracker emits validated `tatbot.track-reading/1` rows (`scripts/lib/track_reading.py`, `<run>/track-readings.jsonl`) so all trackers are scored uniformly against truth or each other.

### Tracker replay

`tatbot track replay` (`scripts/vision/track_replay.py`) replays stored wrist D405 frames through dense/feature matchers (LoFTR, SIFT) against logged tag fits, writing `tatbot.track-reading/1` rows and printing a scoreboard. Optional torch/kornia dependencies stay isolated in `scripts/vision/requirements-track-replay.txt`.

### Page-filter replay

`tatbot track filter-replay` (`scripts/vision/track_filter_replay.py`) replays a draw run through `PageFilter` (`internal/evidence/page_replay.py`), substituting a relative tracker's motions from each camera's first post-setup anchor (`--tip prefix` held out by default) and scoring each stop at its exact capture cutoff.

### Post-run shadow

`tatbot track shadow <run-id>` fetches a finished draw run's stored wrist frames to a GPU node (leaving the original run read-only), runs profile-configured shadow trackers, writes reading rows and a summary, and prints the scoreboard line. It is idempotent and never invoked by `tatbot ros draw`.

## Fixed overhead depth camera & observers

The D555 sits inverted below the LED panel on a two-link I-XTECH Hero MI01
arm clamped to the lower table. The Rerun Demo view shows the assembly in
the arm base frame. Registration locates the optical centre. The bracket,
clamp and panel are estimated from photographs. Repositioning the arm
changes the camera pose even if its stream settings stay the same.

- **`visiond` (D555):** Streams aligned overhead RGB-D over a local Unix socket and Zenoh bus; handles capture recovery automatically.
- **`constellationd` (`rust/trackd`, `scripts/vision/constellation_observer.py`):** Lifts AprilTag 36h11 sticker corners onto aligned overhead depth to publish page poses (`/tatbot/page` via `tatbot_bridge`). Integer corner windows that fail the primary 15×15 mirrored trimmed-mean depth estimator retry once on the central 7×7 (requiring `>= 15` mirrored pixels strictly within `10 mm` of the 7×7 median and strictly inside `0.05–3.0 m`), preserving successful 15×15 estimates, bilinear four-window interpolation, arm exclusion, edge bounds, and the `1.0 mm` four-corner plane cutoff.
- **`posed` / `headd` (`scripts/vision/pose_observer.py`, `head_observer.py`):** Publish SOMA skeleton (`tatbot.body-pose/2`, `motion_authority: false`) and rigid 6-DoF head poses for observation and away-wait shortening. The constellation tracker also uses the head pose as a coarse prior. An arm occluding the face can bias that reading enough to make a still sticker appear peeled. When three or more non-collinear stickers fix the pose, the tracker rejects a head reading that differs by more than five of its own sigmas in rotation or position at the sticker centroid. A reading rejected on that frame stays out of the peel re-solve and its tilt check, even if the remaining stickers leave the tilt uncertain.

## Body observer

`posed` places the whole person in the overhead view, whoever that is. A run says what it works on: `tatbot ros draw --works-on person` or `practice` (a silicone limb or head, an ultrasound block), else its program's substrate, and human skin is a person.

- **On a person** the arm picks, of the moves and pen headings it could take, those that keep farther from their body; their arm held still can end a wait; and a neck, whose stickers have no direction, lies the way the skeleton says. The joints the depth did not confirm are the model's guesses. Nothing is refused because of the skeleton.
- **On a practice part** none of it is read, nor is the head pose: the person it sees is standing behind the bench.

The kiosk has the same switch under **View**, **Site**, and says it with every drawing and scan.

## Motion authority

Perception observers and the viewer are advisory only; only the ROS 2 stack's implemented interlocks (`ros/README.md` §8) block or command arm motion.
