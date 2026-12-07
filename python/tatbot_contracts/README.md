# Tatbot shared contracts

This Python 3.10+ package uses the standard library for strict JSON
parsing, canonical UTF-8 bytes, the MHR/SOMA model-spec contract, immutable cache
verification, and bootstrap/evidence file operations and digests. It also holds
the shared artwork envelope and the ordered metric path programs that drawing
preparation reads (`artwork.py`, `paths.py`), the ROS executable-program boundary
(`ros_program.py`), its ledger readers (`ros_progress.py`), a dipping tool's
replenishment profile (`dip.py`) and the one-pen fitted resource (`ros_fitted.py`,
which never infers pigment from artwork RGB). It contains no model assets,
network client, model deserializer, or robot control code.

An Inkmap brief requires a nonempty name, an art object and 1 to 100 placements. Each placement
must carry the fields in `config/inkmap/brief.schema.json`, including a
positive height, numeric `rotation_rad`, a boolean `mirror`, and a `site`
field that may be null.
Each side of a source image must be 8 to 16,384 pixels. Robot renders
(`tatbot.inkmap-render/1`) require a PNG image with sides of 1 to 16,384
pixels, positive `width_mm` and `height_mm`, a boolean `mirror`,
nonnegative timing and dip/rinse counts, valid `lost_inks` ids, and a nonempty
`weakest_source`. The art pipeline checks brief fields before writing the
source image for separation.

Execution validation (`ros_program.validate_for_execution`) requires finite
positive 2D stencil `size_m` and `clear_m` extents (with `clear_m` inside
`size_m`), a finite positive `generation_width_m` per stroke, and a finite
positive `line_width_m` whenever a resource's tool declares one. Rehearsal
validates the source program before changing its resources and validates the
resulting hover program. A dry dip stops at the selected cap's hover even when
the source is a saved real-dip rehearsal, and omitting `height_m` clears any
saved resource `hover_height_m` so the default hover height applies. Dry
rehearsals remove the initial rinse and use the first ink for each tool.
A stroke's `ink` field follows its resource in both dry modes, so readers of
the saved rehearsal see the same ink in both records.

`ros_scene` and `ros_fidelity` require NumPy at import time. Scene helpers
that read YAML also use PyYAML. The fidelity scorer uses OpenCV and
`tatbot_session.inspect` to register each view with its full 2D border rotation
and select the clear area on the same pixel grid. Each resource's distance map
is zero on its aligned footprint.
The scorer reports per-resource metrics when the entire footprint can be assigned
to that resource alone. The Rerun scene reads the palette and rinse holder's
print colour from the robot URDF's `xarm/Black` material. Marking a cap or the
rinse cup absent leaves a ring where its seated rim would be. On the first replay
tick at or after a finalized run's `meta.json` end time (including milliseconds),
the bridge clears the design map and stroke layers. Between draws it uses the
page frame named by `/tatbot/page`. For closed strokes, the scene and the station
preview include the return edge exactly once. The scene cuts the stored planned
polyline at the reported arc length to show the current stroke.
Each loaded or highlighted cap gets its own palette label. The viewer groups
the remaining caps by the text after their slot alias and lists the aliases in
slot order.
A layout with only grouped labels can omit `end_px` and `stub_px`, which size
the leaders on individual labels.
For a program with `rinse_first`, the scene highlights the rinse cup during
the initial tool change, then the ink cap for the following dip. A later
resource change that keeps the same tool and ink skips the rinse highlight.
The viewer selects the latest eligible recorded station fix for the palette.
It skips station directories without a fix or a valid UTC stamp and compares
full directory names to break ties between runs or fixes with the same UTC
stamp.

The wrist-camera display projects each retained depth pixel along its source
pinhole ray and samples the tap's colour at the corresponding image position,
including when the viewer reduces the display width.

`ros_runtime.software_digest` hashes the source and configuration digests,
Python and NumPy versions, and each controller file's path and hash in path
order. Older runtime records keep their digest because the OpenCV version
enters the hash only when recorded.

`ros_timing.summarize` reads `run.jsonl` and lists draw attempts in start order.
Its total sums their measured durations, excluding idle time between attempts.
A missing or unfinished attempt leaves the total unknown.

The offline timing report (`ros_pipeline.py`) checks coverage across the initial
run and every resume recorded in `run.jsonl`. If an attempt lacks timing records,
the report marks coverage incomplete and retains the measured intervals.
At draw feedback, the newest source age uses the most recent available frame
receipt. For the oldest camera age, every measurement named by the snapshot
must supply a usable latest-frame receipt. The oldest input age independently
requires each measurement's oldest-frame receipt. A missing measurement leaves
both oldest ages unknown.

The report counts a controller rejection in goal coverage. A rejected goal
contributes no strokes or planned phase time and does not cut short the interval
attributed to an earlier goal. A replacement goal's phase times refer to the
original scheduled start. The report counts those phases from the later of its
send time and that scheduled start.
A replacement that starts while a scheduled goal is pending ends the previous
interval at the replacement's start. Wall-time totals accumulate across attempts
in attempt-ID order and across goals in reverse send order. The report rounds
each total to tenths of a second after accumulation.
Repeated shutdown calls can finish a
timed-out writer and publish its final status once, preserving the timeout in
the report.

The CLI initializes the source path once in `scripts/lib/tatbot_cli/__init__.py`, including
when invoked through `scripts/lib/tatbot_cli/__main__.py`. Bare-clone help, schema, and planning work
without an install. The tatbot_surface and tatbot_site packages declare
`tatbot-contracts==0.1.0` and use the sibling
source through their uv configuration during development; a wheel built from
one of them records that versioned dependency, with no checkout or relative
file URL, so install both wheels together when distributing offline. The shared
package has no `TATBOT_REPO` import requirement. Public publication is a separate review.

For offline builds of these wheels, include `setuptools>=77.0.3` in the
build wheelhouse. Setuptools reads the SPDX license expression and builds the wheel.

`canonical_bytes` uses browser-compatible number spellings for digests. For
example, `1e-6` is written as `0.000001`, and `1e21` as `1e+21`.
`indented_bytes` writes both lists and tuples as JSON arrays in evidence files.
It reports the array index of a non-finite value or a lone Unicode surrogate.

`load_spec`/`validate_spec` verify structure and the declared hash.
The `body bootstrap` and `body audit` CLI commands also require the spec digest
to match the reviewed pin. The simulator's SOMA bake subprocess calls
`load_spec` and `verify_cache` on the spec and cache named in its job.
It checks the installed versions of `py-soma-x`, `torch` and `warp-lang`
before constructing SOMA. The simulator reads the baked body data. Synthetic tests
exercise spec and cache validation with small assets.
Bootstrap expects exactly the listed asset files in the source directory. A
bootstrapped cache also contains `.tatbot-body-cache.json`. Each inventory rejects
symlinks in the root's ancestry and checks each entry up to and including that root.
It reports unlisted files before missing files and lists their paths in sorted order.
`verify_cache` revalidates the spec and hashes every allowlisted asset on each call.

`tatbot body audit --spec SPEC --cache-dir CACHE --output DIR`
publishes a read-only `DIR/audit.json` once
the evidence bytes have been written and synced. A write or sync failure leaves
the name available for a retry. Concurrent audits preserve the first published report.

The body CLI reports the original error as `cause_code` in JSON. Its `code`
groups known internal causes by public refusal and passes other codes through.
Distribution filenames must be relative,
geometry identities must match the reviewed pins, and cache paths must have no
symlink ancestors or Git repository ancestors. Cache files must be regular,
read-only, listed, correctly sized and hashed, and accompanied by canonical
metadata. Assets must remain protected from concurrent mutation after the
point-in-time check; verification does not replace filesystem ownership.
