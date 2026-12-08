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

Fiducial holders and calibration layouts (used by `tatbot ros calib overhead` and
`tatbot lab`) are configured with `holder_tile.PRESETS` and `tile.json` records.
Calibration targets and tag placements for the rig live in `config/fiducials.json`.
Constellation tracking uses individual `apriltag_36h11` markers anchored on the
skin or mount (`ros/README.md`).

The palette target is a world anchor, not an end-effector layout: one 36h11 tag
on a flat seat on the palette's base top, turned 1.48° on that seat against
the palette body. The `palette_tag_joint` in `urdf/palette.urdf` carries that
measured turn, and the palette pose solve crosses it rather than assuming the
tag is aligned with the body. See [palette](palette.md).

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
