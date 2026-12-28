---
summary: Tracker catalogue, context profiles, reading records, and PageFilter fusion
tags: [tracking, vision, ros, filters]
updated: 2026-12-26
audience: [dev, contributor]
---

# Tracking

Tatbot separates **what** a tracking method measures from **when** it is allowed to steer the arm. Each tracker is catalogued with its measured error per context, assigned a mode (`off`, `shadow`, or `fused`) by context-matched profiles, and logged in a single reading schema so live sessions, recorded replays, and simulator runs can be scored by the same report.

## Catalogue and evidence rules

`config/trackers.yaml` lists every tracking method (`constellation`, `wrist_tags`, `overhead_tags`, `skin_dense`, `tattoo_ink_dense`, `skin_sift`, `body_pose`, `head_pose`), what it measures (`print_pose`, `print_motion`, `skin_motion`, `limb_pose`), its reference frame, its failure modes (`wrong_when`) and gates, and the contexts where its error was measured (`measured_on`).

Each `measured_on` entry names an `evidence` kind:

- `rig`: measured in live sessions on the arm.
- `replay`: measured on recorded rig frames.
- `sim`: measured in the simulator only.

`scripts/lib/tracker_catalogue.py` `Tracker.sigma_m` returns `None` when that context was never measured, when the method records a median and no sigma, or when the reading's count is under the count the number holds from. It does not raise. On the physical rig, resolving a profile refuses to fuse a tracker with no measurement for that exact context, or whose evidence there is only `sim`. A tracker whose catalogue status is already `fused` may still fuse when one admissible measurement shares the surface and one shares the contact; admissible evidence excludes `sim` unless the profiles were loaded for the simulator (`simulator=True`), which is also what lets `sim` evidence authorize `fused`.

## Context profiles and modes

`config/tracking-profiles.yaml` maps a run's context (`surface`, `site`, `stencil`, `tool`, `contact`) to per-tracker modes using first-match ordered rules:

- `off`: disabled; neither feeds the estimator nor writes reading rows, and skips unnecessary work.
- `shadow`: runs and writes `tatbot.track-reading/1` rows, but never steers motion or stops strokes.
- `fused`: feeds the session's estimator (`PageFilter` or constellation tracker).

On the ROS 2 session stack (`ros/tatbot_session/tatbot_session/track.py`), `Tracker._resolve_modes()` resolves the active profile from the run's context and applies any explicit `page.track.trackers` overrides from `ros/tatbot_bringup/config/stack.yaml`. When `wrist_tags` is `shadow` or `off`, the executor keeps hover tracking active for shadow logging and any other fused trackers instead of falling back to skin-only mode.

Inspect the active workspace's resolved context, profile rule, modes, and evidence provenance with:

```bash
tatbot track status
tatbot track status --json
```

## Reading record (`tatbot.track-reading/1`)

Live sessions write `<run>/track-readings.jsonl` via `ros/tatbot_session/tatbot_session/reading_log.py` using the `tatbot.track-reading/1` schema (`config/schemas.json`, `scripts/lib/track_reading.py`). Each row records the timestamp, tracker name, active mode, measurement and reference kind, value, stated uncertainty (`sigma_m`, `sigma_rad`), feature count, and context.

## Estimator (`PageFilter`)

At startup the tracker reads the setup's saved gauge frames by default. The balanced and fast pace presets enable `page.track.skip_gauge_seed` on the tracker. With a constellation reference, this skips the gauge-frame decode and lets a fused constellation seed the filter from its marker positions. Pages without a constellation still use the gauge frames.

During a constellation setup's ready move, the executor can open the real wrist camera in the background. Tracker handoff and goal cleanup wait for a scheduled open so the same camera can be transferred or closed.

Wrist constellation tracking tries native AprilTag 3 first when available. Its OpenCV fallback reuses a detector for the same ArUco backend, minimum marker perimeter, quad refinement setting and allowed marker IDs.

`ros/tatbot_session/tatbot_session/page_filter.py` maintains one Kalman filter over the sheet's in-plane slide and turn, the arm's local affine error, the overhead camera's decaying bias, and (when multiple wrist cameras are configured) the shared stop error and per-camera offsets:

- `add()` incorporates absolute wrist residual fits with Mahalanobis gating, two-view confirmation (`_confirm_held`), multi-frame pull detection (`_pulls`), and optional yaw updates (`turn()`).
- `overhead()` incorporates overhead marker motions with bias decay and multi-frame move confirmation.
- `anchor(t)`, `drop_anchor(t)`, and `between(t0, t1, move, cov)` provide stochastic-cloning relative SE(2) motion updates with bounded anchor windowing (`max_anchors`), monotonic timestamp checks, covariance validation, and NIS outlier gating (`between_gate`). Anchors are cleared automatically on `rebased()` and `retracked()`.

## Two readers of one sticker

The overhead camera's stickers are read twice. The tag detector finds a flat square's corners. The curved-sticker model (`scripts/vision/curved_overhead.py`; its weights and training code are not public) also reads a sticker bent round a limb or turned away. It takes about a tenth of a second a sticker, so it runs on a thread of its own and its readings follow a turn or two behind, each stamped with its own picture's time and carried for 1.5 s at most.

Both readings go into every constellation solve. `page.track.curved_weight` (`ros/tatbot_bringup/config/stack.yaml`) is the model's weight against the detector's: 1 weighs them alike, 0 only logs the model's. Below 1, a sticker the model alone read adds to where the skin is, but does not count towards the stickers a tilt or a peel is decided by. Such stickers alone do not make a solve. A page set-up counts a sticker either one read, since the wrist cameras then look at each from close by. A reading more than 8 mm from where the last solve put its sticker is left out. Set-up measures its reference with the detector alone. The model also reports each sticker's bend, which is on the bus and used by nothing yet.

`tatbot track sources <run-copy>` solves a finished draw's logged solves again without one sticker at a time and reports how far each reader stood from the prediction, and the most weight that can earn the model: both read one picture and its depth, so their errors are partly the same. Raise the weight on that evidence.

The model file is not in the repository. Install it on the overhead camera's node at `~/.local/share/tatbot/models/curved-sticker-v3/curved_sticker.onnx`; `config/pose-models/curved-sticker-v3.json` holds its sha256, and other bytes are refused. Without it the detector goes on alone.

## Replay and simulator scoring

- `tatbot track replay` (`scripts/vision/track_replay.py`) replays stored wrist frames through dense/feature matchers and emits `tatbot.track-reading/1` rows and a scoreboard.
- `tatbot track sources` (`scripts/vision/track_sources.py`) compares the overhead's two sticker readers on finished draws.
- `tatbot track filter-replay` (`scripts/vision/track_filter_replay.py`) replays recorded runs through `PageFilter` with substituted relative wrist motions.
- `tatbot track shadow <run-id>` runs shadow replay trackers over a finished draw's stored frames without modifying the live draw path.
- `tatbot sim2 report trackers <campaign>` (`python/tatbot_sim2/src/tatbot_sim2/reports/trackers.py`) scores `track-readings.jsonl` against simulator ground truth, reporting error quantiles and uncertainty calibration (MSE over stated variance).

See [Vision](vision.md) for camera ingestion, synchronization, calibration, and coordinate conventions, and [Fiducials](fiducials.md) for marker families and inventory.
