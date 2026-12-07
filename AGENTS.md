# Tatbot

Tatbot uses independent build roots with no root Python package.

- `ros/`: the ROS 2 Jazzy drawing stack (colcon), the only drawing path; its
  design is `ros/README.md`.
- `rust/visiond/`: camera ingestion, sync, recording, replay. Cargo. Sensors
  are described in a registry file — see `rust/visiond/config/vision.example.toml`.
- `python/tatbot_surface/`: torch-free body-surface, chart and placement readers
  (numpy and scipy).
- `web/inkmap/`, `web/inkgen/`: tattoo mapping and design generation.
- `firmware/estop_pico/`: hardware e-stop heartbeat firmware.
- `scripts/tatbot`: the CLI. `scripts/check` runs every check this tree can.

Hardware requires a complete profile in `config/profiles/` — see
`xarm.json` (fill in your arm's address) and `example.json`
(synthetic, cannot drive hardware). Example configuration lives under
`config/examples/`; copy and adapt, never guess measured values.

Safety: this code can move a robot arm holding a sharp tool. Keep the e-stop
required, keep the workspace clear, and validate on your own hardware before
any use near a person. Nothing here is a medical device.
