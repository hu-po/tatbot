"""Starlette ASGI kiosk app serving the 3D skin-patch + terminal MCP operator UI."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from tatbot_mcp.ui.live_scene import LiveSceneBridge
from tatbot_mcp.ui.scene import DRAWING_KEYS, DrawingKey, MockSceneEngine, send_udp_key
from tatbot_mcp.ui.session import KioskSession

FALLBACK_INDEX_HTML = Path(__file__).with_name("index.html")


def _default_repo_root() -> Path | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "web" / "inkmap" / "public" / "bodies").is_dir():
            return parent
    return None


def _safe_subpath(root: Path | None, rel: str) -> Path | None:
    if root is None or not rel or "\\" in rel:
        return None
    try:
        base = root.resolve()
        candidate = (base / rel.lstrip("/")).resolve()
        if candidate == base or not candidate.is_relative_to(base):
            return None
        return candidate if candidate.is_file() else None
    except OSError:
        return None


@dataclass
class _UIHandlers:
    session: KioskSession
    station_dir: Path | None = None
    repo_root: Path | None = None
    backend_kind: str = "mock"
    scene: MockSceneEngine | LiveSceneBridge | None = None
    _dist_dir: Path | None = field(default=None, init=False)
    _bodies_dir: Path | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        root = self.repo_root or _default_repo_root()
        self.repo_root = root
        if self.scene is None:
            if self.backend_kind == "real":
                self.scene = LiveSceneBridge(repo_root=root)
            else:
                self.scene = MockSceneEngine()
        if root is not None:
            dist = root / "web" / "kiosk" / "dist"
            if (dist / "index.html").is_file():
                self._dist_dir = dist
            bodies = root / "web" / "inkmap" / "public" / "bodies"
            if bodies.is_dir():
                self._bodies_dir = bodies

    def startup(self) -> None:
        if isinstance(self.scene, LiveSceneBridge):
            self.scene.start()

    def shutdown(self) -> None:
        if isinstance(self.scene, LiveSceneBridge):
            self.scene.close()

    async def index(self, _request: Request) -> Response:
        if self._dist_dir and (self._dist_dir / "index.html").is_file():
            return FileResponse(self._dist_dir / "index.html", media_type="text/html")
        return HTMLResponse(FALLBACK_INDEX_HTML.read_text(encoding="utf-8"))

    async def get_asset(self, request: Request) -> Response:
        rel = request.path_params["asset_path"]
        dist_root = (self._dist_dir / "assets") if self._dist_dir else None
        path = _safe_subpath(dist_root, rel)
        if path is None:
            return JSONResponse({"error": "asset not found"}, status_code=404)
        return FileResponse(path)

    async def get_body_asset(self, request: Request) -> Response:
        rel = request.path_params["body_path"]
        path = _safe_subpath(self._bodies_dir, rel)
        if path is None:
            return JSONResponse({"error": "body asset not found"}, status_code=404)
        return FileResponse(path)

    async def get_state(self, _request: Request) -> JSONResponse:
        try:
            data = await self.session.fetch_state()
            live = data.get("live")
            if isinstance(live, dict) and live.get("backend"):
                new_kind = str(live["backend"])
                if new_kind == "real" and not isinstance(self.scene, LiveSceneBridge):
                    self.scene = LiveSceneBridge(repo_root=self.repo_root)
                    self.scene.start()
                self.backend_kind = new_kind
            if self.scene is not None:
                self.scene.sync_live(live)
            return JSONResponse(data)
        except Exception as exc:
            return JSONResponse(
                {
                    "error": str(exc),
                    "pending_approvals": await self.session.fetch_pending_approvals(),
                    "model": self.session.model,
                },
                status_code=503,
            )

    async def get_scene_plan(self, _request: Request) -> JSONResponse:
        assert self.scene is not None
        return JSONResponse(self.scene.plan_payload())

    async def get_scene_stream(self, request: Request) -> StreamingResponse:
        raw_max = request.query_params.get("max_frames")
        max_frames = int(raw_max) if raw_max and raw_max.isdigit() else None

        async def _events() -> AsyncIterator[str]:
            sent_plan_version = -1
            emitted = 0
            while max_frames is None or emitted < max_frames:
                if await request.is_disconnected():
                    break
                scene = self.scene
                assert scene is not None
                if scene.plan_version != sent_plan_version:
                    plan = scene.plan_payload()
                    sent_plan_version = int(plan["version"])
                    yield f"event: plan\ndata: {json.dumps(plan, separators=(',', ':'))}\n\n"
                frame = scene.step()
                yield f"event: frame\ndata: {json.dumps(frame, separators=(',', ':'))}\n\n"
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break
                await asyncio.sleep(scene.stream_interval_s)

        return StreamingResponse(
            _events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def post_scene_site(self, request: Request) -> JSONResponse:
        """Display-only selection of the anatomical prior overlay (safe on mock and real hardware)."""
        body = await request.json()
        site_id = str(body.get("site_id") or "").strip()
        if not site_id:
            return JSONResponse({"ok": False, "error": "site_id is required"}, status_code=400)
        assert self.scene is not None
        if isinstance(self.scene, LiveSceneBridge):
            res = self.scene.set_site(site_id)
            return JSONResponse(res, status_code=200 if res.get("ok") else 400)
        res = self.scene.set_demo(site_id=site_id)
        return JSONResponse(res)

    async def post_scene_reacquire(self, _request: Request) -> JSONResponse:
        """Display-only reset of cached constellation memory & epoch so moved tags re-acquire immediately."""
        assert self.scene is not None
        if isinstance(self.scene, LiveSceneBridge):
            return JSONResponse(self.scene.reacquire())
        return JSONResponse({"ok": True, "epoch": 1})

    async def post_scene_demo(self, request: Request) -> JSONResponse:
        if self.backend_kind != "mock" or not isinstance(self.scene, MockSceneEngine):
            return JSONResponse({"ok": False, "error": "Demo scene controls are disabled on the real hardware backend."}, status_code=403)
        body = await request.json()
        res = self.scene.set_demo(
            site_id=str(body["site_id"]) if body.get("site_id") else None,
            sim_mode=str(body["sim_mode"]) if body.get("sim_mode") else None,
        )
        return JSONResponse(res)

    async def post_key(self, request: Request) -> JSONResponse:
        body = await request.json()
        raw_key = str(body.get("key") or "").strip()
        if raw_key not in DRAWING_KEYS:
            return JSONResponse({"ok": False, "error": f"invalid key {raw_key!r}"}, status_code=400)
        key: DrawingKey = raw_key  # type: ignore[assignment]
        if self.backend_kind == "mock" and isinstance(self.scene, MockSceneEngine):
            res = self.scene.apply_key(key)
            return JSONResponse(res, status_code=200 if res["ok"] else 409)
        if not (self._scene_controls_active() or await self._real_draw_active()):
            return JSONResponse({"ok": False, "key": key, "message": "Controls are inactive while idle."}, status_code=409)
        res = send_udp_key(self.repo_root, key)
        return JSONResponse(res, status_code=200 if res["ok"] else 502)

    def _scene_controls_active(self) -> bool:
        if not isinstance(self.scene, LiveSceneBridge):
            return False
        return bool((self.scene.step().get("controls") or {}).get("active"))

    async def _real_draw_active(self) -> bool:
        try:
            data = await self.session.fetch_state()
            draw = (data.get("live") or {}).get("active_draw") or {}
            return draw.get("status") in ("running", "held")
        except Exception:
            return False

    async def get_approvals(self, _request: Request) -> JSONResponse:
        return JSONResponse({"pending": await self.session.fetch_pending_approvals()})

    async def post_approval(self, request: Request) -> JSONResponse:
        approval_id = request.path_params["approval_id"]
        body = await request.json()
        approve = bool(body.get("approve", False))
        note = str(body.get("note") or "")
        ok = await self.session.resolve_approval_async(approval_id, approve=approve, note=note)
        return JSONResponse({"ok": ok, "id": approval_id, "approved": approve}, status_code=200 if ok else 404)

    async def post_chat(self, request: Request) -> JSONResponse:
        body = await request.json()
        message = str(body.get("message") or "").strip()
        if not message:
            return JSONResponse({"error": "message is required"}, status_code=400)
        try:
            result = await self.session.send_message(message)
            if self.scene is not None:
                self.scene.sync_live(result.get("live"))
            return JSONResponse(result)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)

    async def post_chat_stream(self, request: Request) -> Response:
        body = await request.json()
        message = str(body.get("message") or "").strip()
        if not message:
            return JSONResponse({"error": "message is required"}, status_code=400)

        async def _ndjson() -> AsyncIterator[str]:
            try:
                async for event in self.session.stream_message(message):
                    if event.get("type") == "reply" and self.scene is not None:
                        self.scene.sync_live(event.get("live"))
                    yield json.dumps(event, separators=(",", ":")) + "\n"
            except Exception as exc:
                yield json.dumps({"type": "error", "error": str(exc)}, separators=(",", ":")) + "\n"

        return StreamingResponse(
            _ndjson(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def post_reset(self, _request: Request) -> JSONResponse:
        self.session.reset_chat()
        return JSONResponse({"ok": True})

    async def post_stop(self, _request: Request) -> JSONResponse:
        try:
            result = await self.session.stop_now()
            if isinstance(self.scene, MockSceneEngine) and result.get("ok"):
                self.scene.set_demo(sim_mode="idle")
            return JSONResponse(result)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)

    async def get_preview(self, request: Request) -> Response:
        name = request.path_params["design"]
        path = _find_preview_file(self.station_dir, name)
        if path is None:
            return JSONResponse({"error": "preview not found"}, status_code=404)
        return FileResponse(path)

    async def get_snapshot(self, request: Request) -> Response:
        snap_id = request.path_params["snap_id"]
        item = self.session.get_snapshot(snap_id)
        if item is None:
            return JSONResponse({"error": "snapshot not found"}, status_code=404)
        mime, raw = item
        return Response(content=raw, media_type=mime)


def create_ui_app(
    session: KioskSession,
    *,
    station_dir: Path | None = None,
    repo_root: Path | None = None,
    backend_kind: str = "mock",
    scene_engine: MockSceneEngine | LiveSceneBridge | None = None,
) -> Starlette:
    """Build the kiosk web application backed by ``KioskSession`` and scene telemetry."""
    h = _UIHandlers(
        session=session,
        station_dir=station_dir,
        repo_root=repo_root,
        backend_kind=backend_kind,
        scene=scene_engine,
    )
    @asynccontextmanager
    async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
        h.startup()
        try:
            yield
        finally:
            h.shutdown()

    return Starlette(
        routes=[
            Route("/", h.index, methods=["GET"]),
            Route("/assets/{asset_path:path}", h.get_asset, methods=["GET"]),
            Route("/bodies/{body_path:path}", h.get_body_asset, methods=["GET"]),
            Route("/api/state", h.get_state, methods=["GET"]),
            Route("/api/scene/plan", h.get_scene_plan, methods=["GET"]),
            Route("/api/scene/stream", h.get_scene_stream, methods=["GET"]),
            Route("/api/scene/site", h.post_scene_site, methods=["POST"]),
            Route("/api/scene/reacquire", h.post_scene_reacquire, methods=["POST"]),
            Route("/api/scene/demo", h.post_scene_demo, methods=["POST"]),
            Route("/api/key", h.post_key, methods=["POST"]),
            Route("/api/approvals", h.get_approvals, methods=["GET"]),
            Route("/api/approvals/{approval_id}", h.post_approval, methods=["POST"]),
            Route("/api/chat", h.post_chat, methods=["POST"]),
            Route("/api/chat/stream", h.post_chat_stream, methods=["POST"]),
            Route("/api/reset", h.post_reset, methods=["POST"]),
            Route("/api/stop", h.post_stop, methods=["POST"]),
            Route("/api/preview/{design}", h.get_preview, methods=["GET"]),
            Route("/api/snapshot/{snap_id}", h.get_snapshot, methods=["GET"]),
        ],
        lifespan=_lifespan,
    )


def _find_preview_file(station_dir: Path | None, name: str) -> Path | None:
    if station_dir is None or "/" in name or "\\" in name or ".." in name:
        return None
    for root_name in ("designs", "demo"):
        base = station_dir / root_name / name
        if not base.is_dir():
            continue
        for rel in (
            "prepared/preview.svg",
            "input/source.png",
            "acq/preview.svg",
            "source.png",
            "preview.png",
            "preview.svg",
        ):
            candidate = base / rel
            if candidate.is_file():
                return candidate
    return None
