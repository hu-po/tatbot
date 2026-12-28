# Inkmap

Inkmap is a static browser app (`ChatStudio` at `/`, pose gallery at `/?showcase=1`, body-pose replay at `/?replay=1`) for placing tattoo art on a 3D MHR/SOMA body preview and exporting a tattoo brief for `tatbot art separate --brief`. Inkmap never commands a robot.

Inkmap consumes [InkLang](../../docs/inklang.md) to turn placement descriptions into canonical rest-surface face+barycentric anchors on the shared SOMA rig. See [docs/inkmap.md](../../docs/inkmap.md) and [docs/design-format.md](../../docs/design-format.md) for the full contracts, named poses, and release gates.

## Local development

Run from `web/inkmap` with Node.js 22.12+ (Vite 7):

```bash
npm ci
npm run check   # typecheck + unit tests + build + dev & prod browser suites
npm run dev
```

- `http://127.0.0.1:4180/` — Chat Studio (3D studio environment, InkLang placement, Rig QA overlay, Setup Guide, brief/card export).
- `http://127.0.0.1:4180/?showcase=1` — procedural pose gallery (`public/showcase/manifest.json`).
- `http://127.0.0.1:4180/?replay=1` — local body-pose replay viewer.

The development and production browser suites switch between all three Surface
task modes, send each preview to a loopback Node HTTP fixture, and check the
server receipt. CI runs these tests offline with Playwright and Chrome.

To save the stroke episode screenshots:

```bash
INKMAP_E2E_EVIDENCE="$HOME/inkmap-evidence" npm run check
```

## Surface task preview

The stage readout opens with a 32 × 40 mm sample on the inner right forearm. Choose **Tattoo line** or **Tattoo fill** for a point needle, or **Ultrasound 20×5** for a linear probe. With artwork on the body, the readout follows the selected placement (or the most recent placement after **Done**).

The grade and score come from the shared SurfaceTask evaluator. Compare the tool's effective width and height with the site's clear zone. A negative margin indicates how far that axis exceeds the zone. Ultrasound also shows the predicted rim gap and tilt with the probe aligned along the limb, the gap saved by alignment, and the estimated passes and swath. Rotation and the displayed pose travel with the task; the shared estimator uses nominal site axes for fit.
