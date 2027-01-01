---
summary: Public setup and developer workflows
tags: [setup, development]
updated: 2026-12-07
audience: [dev, contributor]
---

# Development

Tatbot is a collection of independently buildable components. You can work
on the web app, replay tools or the mock arm without access to robot hardware.

## Prerequisites

- Git
- Python 3.12 and `uv`
- Rust and Cargo for the `tatbot` command, which builds itself on first use, and the vision services
- Node.js 22.12 or later for Inkmap

Clone the repository, then choose the component you need. There is no required
root-level install.

## Component builds

| Component | Directory | Check from that directory |
| --- | --- | --- |
| ROS 2 drawing stack | `ros/` | `../scripts/check ros` |
| Vision & tracking services | `rust/` | `cargo build --release` |
| Body-surface & contracts | `python/tatbot_surface/`, `python/tatbot_contracts/` | `../../scripts/check tests` |
| Art studio & MCP server | `python/tatbot_art/`, `python/tatbot_mcp/` | `../../scripts/check tests`; `uv run --project python/tatbot_mcp --extra dev pytest python/tatbot_mcp/tests` |
| Inkmap & Inkgen | `web/inkmap/`, `web/inkgen/` | `npm ci && npm run check` |
| E-stop firmware | `firmware/estop_pico/` | see the component README |

## Repository checks

```bash
scripts/check
```

The bare command is the fast tier and finishes in minutes. `scripts/check
--full` runs every job this machine can, `scripts/check rust` runs one by
name, and `scripts/check --list` shows them all. A toolchain the machine lacks
is reported as `SKIP`; a `FAIL` is an actionable defect. `scripts/check
--help` documents the remaining options.

Passing these checks establishes build and offline-test coverage, not camera or
robot qualification.
