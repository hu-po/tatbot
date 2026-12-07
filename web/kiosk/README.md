# Tatbot Operator Kiosk UI

Portrait touchscreen interface served by `tatbot mcp ui` (`python/tatbot_mcp/src/tatbot_mcp/ui/app.py`):

- **Top ~2/3**: Interactive 3D skin-patch viewport (orbitable & pinch-zoomable) showing the active curved skin surface, subsurface anatomical cross-section (`prior_only`, backed by `web/inkmap/public/bodies/anatomy/mhr-soma-v1.anatomy.bin`), optional SOMA limb context, border AprilTag fiducial markers, upcoming/active/completed EE trajectory, and gated live draw-adjustment controls (`Fn+...` replacement).
- **Bottom ~1/3**: Terminal-style chat connected to the local agent controlling Tatbot via `tatbot-mcp`, with streaming tool progress, inline design previews & camera snapshots, and operator confirmation modals.

## Local development

```bash
# Terminal 1: launch tatbot-mcp-ui in mock mode (with synthetic 3D scene stream)
scripts/tatbot mcp ui --backend mock --model mock --port 8780

# Terminal 2: install and start Vite HMR dev server (proxies /api -> :8780)
cd web/kiosk
npm install
npm run dev
```

Or build once so `tatbot mcp ui` serves `web/kiosk/dist/` directly on `http://127.0.0.1:8780`:

```bash
cd web/kiosk
npm run check
```
