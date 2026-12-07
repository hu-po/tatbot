"""Probe-station calibration.

For `calib run`, `sweep`, `wristcam`, `gaugecal` (when measuring, without `--from-run`), `overhead` and `swap`,
`--station` gives the path to the opening fix and `--run-started` gives the run's start time in epoch seconds.
An optional `--tool` names the fitted cartridge. The sweep and wrist-camera calibration runners import the run
logger from the selected checkout before reading the fix. They start its run record after freshness and kinematics checks.

- station: re-exports the station fix, geometry, freshness checks and movement comparison from `tatbot_motion.station`.
- cli: `ros2 run tatbot_calib station fix` (driven by `tatbot ros station`), which measures the palette tag with
  the overhead D555; `--against` compares that fix with an earlier one.
- tool: checks the stated tool against the fitted cartridge and validates its probe contact model (`calib run` runs it
  via `calib check-tool` before the opening station fix and wake; each calibration executable also checks at startup).
- halo, solve, reach, program: the probe touches, tip fit, heading/clearance checks and
  `ros2 run tatbot_calib calib check-tool|run`.
- register, chain: an arm's wrist-tag registration to the overhead D555 (`ros2 run tatbot_calib register`) and
  registration residual modelling (`ros2 run tatbot_calib chain`).
- sweep: contact-free tip measurement from joint-7 turns and tilts under the palette camera (`ros2 run tatbot_calib sweep`).
- wristcam, seen, gaugecal: wrist camera hand-eye (`wristcam`), seen pen-end pinning (`seen`) and probe-top height
  checks/ball-height measurement (`gaugecal`).
- overhead: overhead D555 registration through the wrist D405 (`ros2 run tatbot_calib overhead`).
  Between the station and holder views it uses `ros2 run tatbot_session client wake` to wake the landed arm.
- swap: cartridge-swap tip and wrist-gauge calibration from both wrist cameras (`ros2 run tatbot_calib swap`).
"""
