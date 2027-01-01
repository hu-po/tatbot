# Tatbot

Tatbot uses independent build roots with no root Python package.

- `ros/`: the ROS 2 Jazzy stack (colcon) for ultrasound, tattooing and drawing on skin; its design is `ros/README.md`.
- `rust/visiond/`, `rust/trackd/`, `rust/tatbot-bus/`, `rust/fleetctl/`: camera ingestion, sync, fiducial tracking, fleet bus, recording and replay. Cargo. Sensors are described in a registry file (see `rust/visiond/config/vision.example.toml`).
- `python/tatbot_surface/`, `python/tatbot_contracts/`: torch-free body-surface, chart, placement and shared schema readers (numpy and scipy).
- `python/tatbot_art/`, `python/tatbot_mcp/`: artwork separation and the MCP server for agent-driven control.
- `web/inkmap/`, `web/inkgen/`: tattoo mapping and design generation.
- `firmware/estop_pico/`, `config/`, `urdf/`, `docs/`: hardware e-stop heartbeat firmware, configuration, robot models and Sphinx documentation.
- `scripts/tatbot`: the CLI. `scripts/check` runs the fast tier; `scripts/check --full` runs every check this tree can.

Hardware requires a complete profile in `config/profiles/`: see
`xarm.json` (fill in your arm's address) and `example.json`
(synthetic, cannot drive hardware). Example configuration lives under
`config/examples/`; copy and adapt, never guess measured values.

Safety: this code can move a robot arm holding a sharp tool or an ultrasound
probe. Keep the e-stop required, keep the workspace clear, and validate on your
own hardware before any use near a person. Nothing here is a medical device.
