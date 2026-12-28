---
summary: Public fiducial configuration concepts
tags: [vision, fiducials, calibration]
updated: 2026-11-21
audience: [dev, contributor]
---

# Fiducials

Fiducials provide repeatable reference points for camera and end-effector pose
estimation. The machine-readable inventory lives in `config/fiducials.json`;
the Rust and Python consumers must read that inventory rather than duplicate
IDs or sizes.

## Configuration rules

- Give every marker family, id, and physical size an explicit record.
- Keep units and frame names beside the value.
- Version calibration outputs and record the exact input profile.

Schema 2 requires an explicit `targets.<name>.family` for every target. Both
`apriltag_16h5` and `apriltag_36h11` are supported in the same inventory; schema
1 retains its single-family interpretation. Detections retain both family and numeric ID. Calibration captures store
family-scoped corner maps, so the same numeric ID in different families
cannot enter the wrong target solve. Legacy numeric-only records omit IDs
that are ambiguous in their frozen inventory.
Same-family duplicates require an explicit ambiguity group and phase separation.

Fiducial holders and calibration layouts (used by `tatbot ros calib overhead`)
are configured with `holder_tile.PRESETS` and `tile.json` records.
Calibration targets and tag placements for the rig live in `config/fiducials.json`.
Constellation tracking uses individual `apriltag_36h11` markers anchored on the
skin or mount (`ros/README.md`).

The small palette (ultrasound palette v1) uses `palette` and the capped palette
(merged palette v9) uses `inkcap_palette`. Each world anchor has its own ID.
Each palette's URDF supplies the full `palette_tag_joint` transform, including
the measured seat orientation. See [palette](palette.md) for the sticker
assignments.

The rinse target is a second world anchor: one 36h11 tag on the freestanding
rinse holder. Each station fix reads it in the same frames as the palette's
tag and records how the two stand from each other, which changes only when the
holder, the camera or its registration moved.

Run calibration against a static fixture. Private geometry,
identifiers, and acceptance measurements do not belong in a public page.

## Calibration

The inventory is the source for tracking and station tags; see
[Vision](vision.md) for what the retained registrations feed.

Given a wrist solve, `scripts/vision/export_wrist_tags.py` previews the layout
JSON and the URDF block that carries its SHA-256 digest. With `--write`, it
writes the displayed layout and block, then checks that the files agree.

## Removable tool modules

The outside sticker on the V8 paint marker holder is the `marker` target.
A `tool_module` target takes its name from the tool datasheet's `hub_module`
and belongs to the removable `xarm/hub_module` link. Its ID is reserved
from the skin sticker pool and stays out of the fixed hub pose solve.
Leave a sticker that carries a reserved ID off the skin: the trackers
ignore it.

Use `tatbot ros cartridge observe` for a fresh overhead reading. The JSON
output includes the exposure timestamp and tag corners in image pixels.
Rerun labels the module on the overhead image while its tag is visible.
A loose module can also be in view, and an attached one can be hidden.
Both the felt marker and UV paint stick use this holder. The observation
leaves the fitted cartridge, tip calibration and wrist pose unchanged.

The ultrasound probe's holder carries four 15 mm tags, the `probe` target.
The robot model and the simulator draw them where `MODULE_TAGS` in
`scripts/lib/hub_layout.py` places them. Every tag on the arm is drawn
0.8 mm out of its measured pose, so it stands clear of the print under it.
