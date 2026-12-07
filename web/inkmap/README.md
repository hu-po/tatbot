# Inkmap

Inkmap is a static browser app for placing tattoo art on a 3D body preview.
A design is its source image (PNG or JPEG), sized freely; the finished
placement exports as a tattoo brief that the art pipeline separates into robot
strokes at the chosen width. Inkmap never commands a robot.

Inkmap consumes [InkLang](../../docs/inklang.md), the one system that turns a
placement description plus a named body into a face+barycentric anchor on that
body's canonical rest surface. Placement-only phrases are preferred. Missing
sides and other interactive ambiguities produce candidate buttons and block
placement until someone chooses; legacy full tattoo sentences remain
compatible. For example, “a 1.5 inch rose 2.5 cm below the left elbow”
requests a 38.1 mm design width and a 25 mm offset.

## Local development

Run these commands from `web/inkmap` with Node.js 22.12 or later for Vite 7.

```bash
npm ci
npm run check
npm run dev
```

Open `http://127.0.0.1:4180/?showcase=1` for the pose gallery.
It places stock art from the tracked `public/showcase/manifest.json`
on five named poses with the editor's own renderer, rig and decals. It
establishes no reach or physical qualification.

The app must run against local fixtures. Service endpoints and deployment
credentials are supplied by the deployment environment and are not committed.

`npm run check` runs typecheck, unit tests, the build, and the browser suite
twice (dev and production). Run `INKMAP_E2E_EVIDENCE="$HOME/inkmap-evidence" npm run check`
to save screenshots and `inkmap-browser-report.json` under the evidence directory's
`development/` and `production/` subdirectories.

The browser runner finishes each mode's configured scripts and lists failures
by mode and script. If development fails and a production build exists in
`dist/`, the runner also tests that build before exiting nonzero. This gives
`npm run check` both sets of results on a development failure. To run both
modes directly, use `npm run build && npm run test:e2e -- --both`.

Each mode's `editor/report.json` records the measured input-to-preview p95 and
the budget used, including on a latency failure. The 24 rotation samples cover
the synchronous edit and two animation frames. The report gives each
interval's p95 separately. Frame intervals include deferred rendering and
scheduling time. The assertion uses the p95 of the full samples.

The source-art, placement and brief schemas live in `config/inkmap/`; see the
public [design format](../../docs/design-format.md) for the artist-facing
contract.

**File → Advanced → Load placement file** accepts up to 100 placements. Each
needs a nonempty, unique placement ID. Multiple placements can use the same
design ID. Inkmap checks these limits before replacing the current placements.

The short picker shows the newest imports first, then stock in manifest order.
**Browse all** opens the full library when there are more than six designs.
The three flash designs in `public/designs/` each come with the inks used for
separation. Use **Import art** for PNG and JPEG files
from Inkgen or another source. Include the matching `tatbot.art-generation/1`
sidecar to keep the generation details. If each colour covers less than 1% of
the art rectangle, the import suggests the ink matching the most pixels. Inkmap
holds no strokes: `tatbot art separate --brief` makes them from the brief and
gives back a picture of the predicted ink, which **Load render** shows on the
body.

The selected tattoo's ruler follows its posed tangent and width. Rotating or
resizing it updates the line's transform while reusing its geometry and shader.

The body preview uses the shared SOMA rig and named tattoo-session poses. See [Inkmap documentation](../../docs/inkmap.md#named-body-poses) for
the source-of-truth files and numerical gates.

## Inspect a simulated body stroke

In **View → Inspect simulated stroke**, open the scenario folder containing `inputs/`
and `batch/episode.json`. Records with `episode.json` beside `inputs/` also work.
The inspector reads a staged-program batch episode on the reference SOMA body,
including `forearm-wrist-transition`. Select a stroke, then a strike. Drag to
orbit the recorded pose. For a small synthetic example, open
`tests/fixtures/stroke-episode` from the same picker.

The dark line follows the intended stroke through the cyan faces. Dots mark
individual deposit addresses. Magenta
marks faces with positive-volume deposits. A magenta inset on cyan shows
both roles on one face. Gold edges mark fallback support. The table gives
each face’s local backing class and effective unloaded depth. An invalid or
low-confidence ray uses the site’s anchor fallback, unbounded when the record
has no finite fallback. Tissue is **prior_only**. The simulator sampled support
on the lowered stroke. The local prior shown at a deposited face describes
where ink landed.

Inkmap walks the saved program’s metric points from the scenario anchor with
the canonical SOMA chart. The deposition store’s event sidecar supplies the
landed face and barycentric weights. The episode event sidecar supplies strike
times, needle numbers, loaded strike boundaries and stroke dispatch intervals. The enclosing tool tick’s
arc locates the intended sample. Sub-tick predictor addresses are unavailable.
The distance is the three-dimensional straight-line separation between material
addresses on the reference body in the episode pose, in millimeters.

For each strike the inspector first looks for ink from the same needle during
the same crank revolution and dispatched stroke. It evaluates the crank phase
at the strike and deposit timestamps. If several deposits qualify, it displays
the closest. A separate value gives the distance to the nearest ink from that
needle anywhere on the stroke, with its timestamp. A strike can have no
same-cycle deposit. In that case only the second measurement has a distance.

The folder is read locally. The program and NPZ sidecars are checked against
their recorded hashes. For an older anatomy payload, place the matching
`mhr-soma-v1.anatomy.bin` beside `episode.json` in a working copy of the
scenario folder. Older records without per-face support metadata display
“Unavailable”.

The test fixture keeps the seven strike events, one earlier group of seven
deposits, and the intervening recorded tool ticks from a simulated finger
episode. The headers retain the fields used by the inspector. Its anatomy
digest points to the bundled field, whose rows for the fixture’s faces match
the recording byte for byte.
