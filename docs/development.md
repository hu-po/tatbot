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
- Rust and Cargo for the vision service
- Node.js 22.12 or later for Inkmap

Clone the repository, then choose the component you need. There is no required
root-level install.

## Component builds

| Component | Directory | Check from that directory |
| --- | --- | --- |
| Vision service | `rust/visiond/` | `cargo build --release` |
| Body-surface readers | `python/tatbot_surface/` | `../../scripts/check surface` |
| Inkmap | `web/inkmap/` | `npm ci && npm run check` |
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

A passing test that takes longer than 60 s fails its job: mark it
`@pytest.mark.slow` or make it cheaper.

Passing these checks establishes build and offline-test coverage, not camera or
robot qualification.
