---
summary: Public Tatbot software architecture
tags: [architecture, components]
updated: 2026-11-22
audience: [dev, contributor]
---

# Architecture

Tatbot is intentionally split into small build roots so a contributor can
develop one surface without installing the entire robotics stack.

```text
operator or test
      │
      ├── ROS 2 stack (ros/) ── drawing
      ├── Rust visiond ── camera capture
      └── Web Inkmap ── placement JSON

placement text ── InkLang intent + body atlas ── rest-surface anchor
motif/style text ── Inkgen ── source PNG ── DrawingBot V3 ── artwork

TattooProgram ── SurfacePlacement ── InkProgram
 body-free art      target address     tool intent

acquired artwork + tool bindings + nominal or generated stencil dimensions
      └── tatbot ros compile ── program.json (paths in page coordinates)
                                      │
measured stencil pose at draw time ───┴── tatbot ros draw
body placement ── measured address mapping still required (refused)
```

## Boundaries

- `ros/` owns autonomous drawing: the ROS 2 Jazzy stack that compiles acquired
  artwork, registers the page, touches it and draws (`ros/README.md`).
- `rust/visiond/` owns camera capture, synchronization, and replay data.
- `python/tatbot_surface/` owns the torch-free readers of the reference body
  surface, its pose rig and the placements on it.
- `web/inkmap/src/core/inklang/` owns the single placement-text to
  rest-surface-anchor implementation. Its JSON contracts are language-neutral.
- `web/inkmap/` owns browser-side placement confirmation, editing, and preview;
  Python consumers read canonical InkLang output rather than resolving a
  second semantic location.
- `web/inkgen/` owns artwork generation, never anatomy grounding.
- `firmware/estop_pico/` owns the e-stop heartbeat endpoint.
- `config/` and `urdf/` are shared interfaces; consumers must record their
  revision in a run manifest.

The human-representation contracts preserve two different geometry
authorities. A digest-bound SOMA mid surface may provide a nominal semantic,
pose, and preview prior. A measured local `tatbot.surface/1` remains the only
metric surface an execution program may bind. Nominal geometry cannot fill a
missing observed cell.

`TattooProgram`, `SurfacePlacement`, and `InkProgram` carry artwork,
target addresses, and ordered tool intent. The robot draws acquired path
artwork on the printed fiducial page it measures on the skin or the curved
silicone skin mount: `tatbot_ink` compiles it into the ROS 2 stack's
`program.json`; that does not supply a body mapping.

The old `ExecutionProgram/1` schema and synthetic fixtures remain readable
for historical inspection, but its standalone compiler has been retired.
Research and learned modules cannot write samples or import motion authority.

The pinned [MHR-through-SOMA model spec](../config/body-models/mhr-soma-v1.json)
has an explicit offline cache bootstrap and hash-only audit. It is the sole
nominal-body provider and Inkmap default: a numeric `BodyIdentity/1` is
transferred through SOMA's fixed mid topology, and named poses preserve those
face addresses. The drawing stack does not read the body model. A nominal body
cannot supply a missing physical measurement.

See [InkLang](inklang.md) for the prompt-to-location contract and
[Inkmap](inkmap.md) for its browser consumer. Pose, support, world transforms,
and reach are never part of a PlacementFile.

The private deployment graph, node roles, credentials, and acceptance evidence
are deliberately not part of this page.

## Body cache verification

`tatbot body bootstrap --spec SPEC --source-dir SOURCE --cache-dir CACHE`
copies an explicit, pre-downloaded allowlist into an immutable cache.
If you omit `--source-dir`, bootstrap reads `TATBOT_BODY_SOURCE_DIR`.
Source files may be writable. Bootstrap verifies the copies and marks them read-only.

`tatbot body audit --spec SPEC --cache-dir CACHE` verifies the cache by hash without
deserializing model assets or using the network. Both commands accept the global
`--json` flag for machine output and reject extra arguments, including those
after `--`. With `--output DIR`, audit writes a read-only `DIR/audit.json`
outside the cache and repository. It refuses to overwrite an existing report.

The canonical JSON and body-cache validators in `tatbot-contracts` use only
the Python standard library.
The CLI uses the reviewed spec digest and verifies assets again at its input
boundary. Audit rejects missing, changed, writable, symlinked,
or unlisted cache assets. Hash verification is not model execution or
hardware qualification.

## Change guide

Start with the smallest component README, add or update a focused test, then
run `scripts/check --light`. If an interface crosses components, document the
schema and compatibility rule before changing both sides.
