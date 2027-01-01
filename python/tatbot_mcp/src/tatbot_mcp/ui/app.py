"""Starlette ASGI kiosk app serving the 3D skin-patch + terminal MCP operator UI."""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from tatbot_mcp.backend import probe_words
from tatbot_mcp.demo_loop import PassiveDemo, SessionRobot
from tatbot_mcp.placement import FOREARM_LAYOUT_FILE, read_layout_file, save_limb_layout
from tatbot_mcp.scan_sites import is_limb
from tatbot_mcp.spots import SPOT_FILE, Limb, frame_moved, limb_point_mm, on_page, read_spots
from tatbot_mcp.ui.history import HistoryShelf, ScanError
from tatbot_mcp.ui.live_scene import LiveSceneBridge
from tatbot_mcp.ui.places import body_site, stands_for, works_on
from tatbot_mcp.ui.scene import (
    DRAWING_KEYS,
    SITE_STATE_FILE,
    VISITOR_STATE_FILE,
    DrawingKey,
    MockSceneEngine,
    save_visitor_reset,
    send_udp_key,
)
from tatbot_mcp.ui.session import KioskSession, root_cause
from tatbot_mcp.ui.stop_words import says_it_hurts, says_stop
from tatbot_mcp.ui.ultrasound import normalize_flow_mode
from tatbot_mcp.ui.voice import MAX_AUDIO_BYTES, Synthesizer, Transcriber, is_wav, prepare_speech_text

FALLBACK_INDEX_HTML = Path(__file__).with_name("index.html")
SCREEN_FIELDS = ("width", "height", "dpr", "fullscreen", "awake", "microphone")
PROBE_STATE_S = 5.0   # the arm's software reports the probe once a second; an older report is no report
LIES_STEP_DEG = 2.0   # a limb turned by less lies as it was: the stickers' own jitter
SPOT_UNPLACED = "The camera must see the stickers at both ends of the arm to choose a spot."
STOP_NOT_SENT = "Use the e-stop if the arm keeps moving."
STOP_NOT_CONFIRMED = f"the arm has not confirmed the stop yet, and may still be stopping. {STOP_NOT_SENT}"
DEMO_ONLY = ("demo",)   # the station's own demo designs, for the passive demo's showcase


def _run_logged(argv: list[str], timeout_s: float) -> None:
    """Run a command to its end, saying in the kiosk's log when it failed."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"kiosk: {' '.join(argv[1:4])} failed: {exc}", file=sys.stderr, flush=True)
        return
    if done.returncode != 0:
        print(f"kiosk: {' '.join(argv[1:4])} exited {done.returncode}: {(done.stdout + done.stderr).strip()[-400:]}",
              file=sys.stderr, flush=True)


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
    transcriber: Transcriber | None = None
    synthesizer: Synthesizer | None = None
    limb_watch: bool = False
    history: HistoryShelf | None = None
    demo: PassiveDemo | None = None
    _background: set[asyncio.Task[object]] = field(default_factory=set, init=False)
    _watch_site: str | None = field(default=None, init=False)
    _shown_scan: str | None = field(default=None, init=False)   # the scan whose site the screen last went to
    _kept_layout: tuple | None = field(default=None, init=False)     # the limb the draw check reads (_limb_key)
    _wrist: tuple[int, ...] = field(default=(), init=False)          # the stickers at the end the page shows as the wrist
    _spot_sent: tuple | None = field(default=None, init=False)       # the spot as the pages have it, and from what
    _cleared_layout: dict | None = field(default=None, init=False)   # the last visitor's, until the watch lets it go
    _kiosk: str = field(default_factory=lambda: secrets.token_hex(4), init=False)   # this start of the kiosk
    _screen: dict | None = field(default=None, init=False)     # the visitor's touch screen, as its page last said
    _screen_at: float = field(default=0.0, init=False)
    _touched_at: float = field(default_factory=time.monotonic, init=False)   # its last touch, or this start
    _dist_dir: Path | None = field(default=None, init=False)
    _bodies_dir: Path | None = field(default=None, init=False)
    _studio_dir: Path | None = field(default=None, init=False)
    _active_surface_eval: dict[str, object] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        root = self.repo_root or _default_repo_root()
        self.repo_root = root
        site_state = (self.station_dir / SITE_STATE_FILE) if self.station_dir is not None else None
        if self.station_dir is not None:   # the kiosk starts on an empty chat, a new conversation as a clear begins one
            save_visitor_reset(self.station_dir / VISITOR_STATE_FILE)
            (self.station_dir / FOREARM_LAYOUT_FILE).unlink(missing_ok=True)
            (self.station_dir / SPOT_FILE).unlink(missing_ok=True)
        if self.scene is None:
            if self.backend_kind == "real":
                self.scene = LiveSceneBridge(repo_root=root, state_path=site_state)
            else:
                self.scene = MockSceneEngine()
        self.session.on_practice = lambda: works_on(getattr(self.scene, "place_id", None)) == "practice"
        self.session.on_place = self._show_place
        self.session.on_scan = self._show_part
        if self.limb_watch:
            self.session.state_extras = self._state_for_model
            self._start_limb_watch(fresh=True)
        if self.history is None:
            real = self.backend_kind == "real" and root is not None
            self.history = HistoryShelf(root / "scripts" / "tatbot" if real else None)
        if self.demo is None:   # idle until an operator starts it: never at the kiosk's start
            self.demo = PassiveDemo(SessionRobot(self.session, show=self._show_place, pictures=self._demo_pictures,
                                                 place=lambda: getattr(self.scene, "place_id", None)))
        if root is not None:
            dist = root / "web" / "kiosk" / "dist"
            if (dist / "index.html").is_file():
                self._dist_dir = dist
            bodies = root / "web" / "inkmap" / "public" / "bodies"
            if bodies.is_dir():
                self._bodies_dir = bodies
            studio = root / "web" / "inkmap" / "public" / "studio"
            if studio.is_dir():
                self._studio_dir = studio

    def startup(self) -> None:
        if isinstance(self.scene, LiveSceneBridge):
            self.scene.start()

    def shutdown(self) -> None:
        if isinstance(self.scene, LiveSceneBridge):
            self.scene.close()

    async def index(self, _request: Request) -> Response:
        # The page names its hashed assets: a browser that reopens a stored copy keeps showing the last build.
        fresh = {"Cache-Control": "no-cache"}
        if self._dist_dir and (self._dist_dir / "index.html").is_file():
            return FileResponse(self._dist_dir / "index.html", media_type="text/html", headers=fresh)
        return HTMLResponse(FALLBACK_INDEX_HTML.read_text(encoding="utf-8"), headers=fresh)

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

    async def get_studio_asset(self, request: Request) -> Response:
        rel = request.path_params["studio_path"]
        path = _safe_subpath(self._studio_dir, rel)
        if path is None:
            return JSONResponse({"error": "studio asset not found"}, status_code=404)
        return FileResponse(path)

    def _start_limb_watch(self, *, fresh: bool) -> None:
        """Keep the ROS owner's limb watch learning the visitor's limb with nobody asking
        (`tatbot ros constellation watch`): started fresh for a new conversation (the kiosk's start, a clear), again
        for the kiosk's site when it changes. In the background: the command waits on the arm node."""
        site = getattr(self.scene, "site_id", None)
        if not self.limb_watch or self.repo_root is None or not site or (not fresh and site == self._watch_site):
            return
        self._watch_site = site
        argv = [str(self.repo_root / "scripts" / "tatbot"), "ros", "constellation", "watch", "--site", site,
                *(["--fresh"] if fresh else []), "--json"]
        threading.Thread(target=_run_logged, args=(argv, 90.0), name="limb-watch", daemon=True).start()

    def _probe_state(self, live: dict) -> dict:
        """`probe`, whether a fitted ultrasound probe is on, in plain words: from its state on the bus, which the arm's
        software reports, else from the arm computer's Wi-Fi."""
        if live.get("fitted_tool_kind") != "ultrasound_probe" or self.scene is None:
            return {}
        said = self.scene.ultrasound.status_snapshot()[1] or {}
        link = said.get("link") if time.time() - float(said.get("stamp_s") or 0) <= PROBE_STATE_S else None
        return {"probe": probe_words(link, live.get("probe_wifi"), stack_up=(live.get("arm") or {}).get("stack_up") is True)}

    def _state_for_model(self, live: dict) -> dict:
        """What the model's robot state adds from the kiosk: the place on its screen, the body site it is drawn as where
        it has one, whether the probe is on, and what the limb watch has learned of the visitor's limb."""
        place, shown = getattr(self.scene, "place_id", None), getattr(self.scene, "site_id", None)
        site = {"place": place, "body_site": place and body_site(place, shown), "works_on": works_on(place),
                **self._probe_state(live)}
        limb = self.scene.limb_status() if isinstance(self.scene, LiveSceneBridge) else None
        if not limb:
            return {**site, "limb": {"state": "unknown", "note": "the limb watch is not reporting"}}
        # The arm hides stickers as it works: told to turn the limb then, a visitor would spoil the drawing (2026-12-29).
        working = any((live.get(run) or {}).get("status") in ("running", "held") for run in ("active_draw", "active_scan"))
        note = "the arm is working, so nobody moves until it is done" if working else limb.get("note") or ""
        return {**site, "limb": {"state": limb.get("state"), "note": note, "stickers": len(limb.get("stickers") or ()),
                         "both_ends": len(limb.get("patches") or ()) == 2, "learned": limb.get("state") == "ready"}}

    def _keep_limb_layout(self) -> None:
        """Give the robot's daemon the visitor's stickers as the limb watch learned them, for its check that a design
        fits between them and for the spot it goes at. A clear drops them, and the watch may still report the last
        visitor's for a moment."""
        limb = self.scene.limb_status() if self.scene is not None else None
        if self.station_dir is None or not limb:
            return
        layout, key = limb.get("layout") or None, self._limb_key(limb)
        if key == self._kept_layout or (layout is not None and layout == self._cleared_layout):
            return
        if layout is None:
            (self.station_dir / FOREARM_LAYOUT_FILE).unlink(missing_ok=True)
        else:
            save_limb_layout(self.station_dir / FOREARM_LAYOUT_FILE, limb, self._wrist_of(limb))
        self._kept_layout = key

    def _limb_key(self, limb: dict) -> tuple | None:
        """What of the limb the daemon is told anew: its stickers, its wrist's end, and its turn, once it has turned by
        more than LIES_STEP_DEG since it was told."""
        if not limb.get("layout"):
            return None
        lies, kept = limb.get("lies_deg"), self._kept_layout[2] if self._kept_layout else None
        if lies is not None and kept is not None and abs((lies - kept + 180.0) % 360.0 - 180.0) <= LIES_STEP_DEG:
            lies = kept
        return limb["layout"], self._wrist_of(limb), lies

    def _wrist_of(self, limb: dict) -> tuple[int, ...]:
        """The stickers at the wrist: as the page shows it, which somebody may have turned round, else as measured."""
        return self._wrist or tuple(sorted(int(m) for m in limb.get("narrow_end") or ()))

    def _drop_limb_layout(self) -> None:
        if self.station_dir is not None:
            (self.station_dir / FOREARM_LAYOUT_FILE).unlink(missing_ok=True)
            (self.station_dir / SPOT_FILE).unlink(missing_ok=True)
        limb = self.scene.limb_status() if self.scene is not None else None
        kept = self._kept_layout[0] if self._kept_layout else None
        self._kept_layout, self._wrist = None, ()
        if isinstance(self.scene, LiveSceneBridge):   # the practice scene has the one limb, always
            self._cleared_layout = (limb or {}).get("layout") or kept

    def _spot_on_page(self) -> dict | None:
        """Where the next drawing or scan goes, and what is drawn already, in the 3D view's page frame (`event: spot`):
        None where no spot can be chosen, because the limb is not measured or this is no limb."""
        path = self.station_dir / FOREARM_LAYOUT_FILE if self.station_dir is not None else None
        site = body_site(self.scene.place_id) if self.scene is not None else None   # None for a block, or a belly
        on_limb = site is not None and self.repo_root is not None and is_limb(site, self.repo_root)
        page_from_limb = self.scene.page_from_limb() if self.scene is not None and on_limb else None
        if path is None or page_from_limb is None or self._kept_layout is None:
            self._spot_sent = None
            return None
        kept = read_spots(path.with_name(SPOT_FILE))
        since = (self._kept_layout, kept.get("updated_unix_s"))
        if self._spot_sent is not None and self._spot_sent[0] == since and not frame_moved(self._spot_sent[1], page_from_limb):
            return self._spot_sent[2]
        limb = Limb.of(read_layout_file(path, getattr(self.scene, "site_id", None)))
        said = on_page(kept, limb, page_from_limb) if limb is not None else None
        self._spot_sent = since, page_from_limb, None if said is None else {**said, "wrist": list(limb.wrist)}
        return self._spot_sent[2]

    async def post_scene_spot(self, request: Request) -> JSONResponse:
        """A tap on the 3D limb: `at_m`, a point of the page the view is drawn in. `middle` goes back to the middle.
        `wrist`, the stickers at the end the page shows as the wrist, for "closer to the wrist". Nothing moves."""
        body = await request.json()
        if isinstance(wrist := body.get("wrist"), list):
            self._wrist = tuple(sorted(int(m) for m in wrist))
            self._keep_limb_layout()
            return JSONResponse({"ok": True})
        at_mm = None
        if not body.get("middle"):
            page_from_limb = self.scene.page_from_limb() if self.scene is not None else None
            at = body.get("at_m")
            if page_from_limb is None or not isinstance(at, list) or len(at) < 2:
                return JSONResponse({"ok": False, "message": SPOT_UNPLACED}, status_code=409)
            at_mm = limb_point_mm(page_from_limb, float(at[0]), float(at[1]))
        return JSONResponse(await self.session.choose_spot(at_mm))

    async def get_state(self, _request: Request) -> JSONResponse:
        self._start_limb_watch(fresh=False)   # the site changed: watch for its limb
        self._keep_limb_layout()
        try:
            data = await self.session.fetch_state()
            live = data.get("live")
            if isinstance(live, dict) and live.get("backend"):
                new_kind = str(live["backend"])
                if new_kind == "real" and not isinstance(self.scene, LiveSceneBridge):
                    site_state = (self.station_dir / SITE_STATE_FILE) if self.station_dir is not None else None
                    self.scene = LiveSceneBridge(repo_root=self.repo_root, state_path=site_state)
                    self.scene.start()
                self.backend_kind = new_kind
            if self.scene is not None:
                self.scene.sync_live(live)
                self._show_scan_site(live)
                if isinstance(live, dict):
                    data = {**data, "live": {**live, **self._probe_state(live)}}
            return JSONResponse({**data, "voice": self.transcriber is not None, "tts": self.synthesizer is not None})
        except Exception as exc:
            return JSONResponse(
                {
                    "error": str(exc),
                    "pending_approvals": await self.session.fetch_pending_approvals(),
                    "model": self.session.model,
                    "voice": self.transcriber is not None,
                    "tts": self.synthesizer is not None,
                },
                status_code=503,
            )

    def _show_scan_site(self, live: object) -> None:
        """A scan asked for by voice names its own place: choose that one, once, so the screen is the part being scanned."""
        scan = (live.get("active_scan") if isinstance(live, dict) else None) or {}
        if scan.get("status") != "running" or scan.get("task_id") == self._shown_scan:
            return
        self._shown_scan = scan.get("task_id")
        if site := scan.get("design"):
            self._show_part(site)

    def _show_part(self, site: str) -> None:
        """Go to this part of the body, unless the screen shows it or its silicone copy already."""
        if not stands_for(self.scene.place_id, site):
            self._show_place(site)

    def _show_place(self, place: str) -> None:
        """Make this the place chosen, the way a tap on its name does."""
        if isinstance(self.scene, LiveSceneBridge):
            self.scene.set_site(place)
        else:
            self.scene.set_demo(site_id=place)

    def _demo_pictures(self) -> list[str]:
        """The station's demo designs that have a picture, for the showcase; never a visitor's own design."""
        base = self.station_dir / "demo" if self.station_dir is not None else None
        if base is None or not base.is_dir():
            return []
        return sorted(p.name for p in base.iterdir()
                      if p.is_dir() and _find_preview_file(self.station_dir, p.name, DEMO_ONLY) is not None)

    async def get_demo(self, _request: Request) -> JSONResponse:
        assert self.demo is not None
        with contextlib.suppress(Exception):   # the robot's state unread: the showcase stays paused
            await self.demo.come_back()
        return JSONResponse(self.demo.status(), headers={"Cache-Control": "no-store"})

    async def post_demo(self, request: Request) -> JSONResponse:
        """The passive demo's controls: `start` (with `preset`), `pause`, `resume`, `stop`. A pause with
        `"visitor": true` is a visitor's tap on the demo screen."""
        assert self.demo is not None
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "expected a JSON object with action"}, status_code=400)
        action = str(body.get("action") or "")
        if action == "start":
            res = await self.demo.start(str(body.get("preset") or ""))
        elif action == "pause":
            res = await self.demo.pause("visitor" if body.get("visitor") else "operator")
        elif action == "resume":
            res = await self.demo.resume()
        elif action == "stop":
            res = await self.demo.stop()
        else:
            return JSONResponse({"ok": False, "error": "action must be start, pause, resume or stop"}, status_code=400)
        return JSONResponse(res, status_code=200 if res.get("ok") or action == "pause" else 409)

    async def get_scene_plan(self, _request: Request) -> JSONResponse:
        assert self.scene is not None
        return JSONResponse(self.scene.plan_payload())

    async def post_tag_snapshot(self, _request: Request) -> JSONResponse:
        if not isinstance(self.scene, LiveSceneBridge):
            return JSONResponse({"error": "No live camera"}, status_code=409)
        try:
            stamp, photo = await asyncio.wait_for(self.session.overhead_snapshot(), timeout=12.0)
        except Exception:
            return JSONResponse({"error": "Overhead camera unavailable"}, status_code=502)
        # The detector publishes after capture. Give it one observation interval to catch up.
        await asyncio.sleep(0.25)
        overlay = self.scene.snapshot_overlay(stamp)
        return JSONResponse({**photo, "overlay": overlay}, headers={"Cache-Control": "no-store"})

    async def get_scene_splats(self, _request: Request) -> Response:
        assert self.scene is not None
        ver, blob = self.scene.splats.snapshot()
        if blob is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store", "X-Splat-Version": str(ver)})
        return Response(
            content=blob,
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store", "X-Splat-Version": str(ver)},
        )

    async def get_runs(self, request: Request) -> JSONResponse:
        """The arm's runs; `?saved=1` gives the last answer at once, without asking the ros node."""
        saved = request.query_params.get("saved") == "1"
        return JSONResponse(await asyncio.to_thread(self.history.runs, saved), headers={"Cache-Control": "no-store"})

    async def post_scan(self, request: Request) -> JSONResponse:
        """Have the scan ready to show; its first opening builds it on the ros node, which takes a while."""
        try:
            await asyncio.to_thread(self.history.prepare, request.path_params["run_id"])
        except ScanError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return JSONResponse({"ok": True})

    async def get_scan(self, request: Request) -> Response:
        page = await asyncio.to_thread(self.history.page, request.path_params["run_id"])
        return HTMLResponse(page) if page else HTMLResponse("No such scan.", status_code=404)

    async def get_scene_stream(self, request: Request) -> StreamingResponse:
        raw_max = request.query_params.get("max_frames")
        max_frames = int(raw_max) if raw_max and raw_max.isdigit() else None

        async def _events() -> AsyncIterator[str]:
            sent_plan_version = -1
            sent_picture = sent_volume = sent_status = sent_splats = 0
            sent_spot: dict | None = {}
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
                frame = {**scene.step(), "visit": self.session.visit()}
                yield f"event: frame\ndata: {json.dumps(frame, separators=(',', ':'))}\n\n"
                if (spot := self._spot_on_page()) != sent_spot:
                    sent_spot = spot
                    yield f"event: spot\ndata: {json.dumps(spot, separators=(',', ':'))}\n\n"
                picture_version, picture, volume_version, volume = scene.ultrasound.snapshot()
                if picture is not None and picture_version != sent_picture:
                    sent_picture = picture_version
                    yield f"event: ultrasound\ndata: {json.dumps(picture, separators=(',', ':'))}\n\n"
                if volume is not None and volume_version != sent_volume:
                    sent_volume = volume_version
                    yield f"event: ultrasound_volume\ndata: {json.dumps(volume, separators=(',', ':'))}\n\n"
                status_version, status = scene.ultrasound.status_snapshot()
                if status is not None and status_version != sent_status:
                    sent_status = status_version
                    yield f"event: ultrasound_status\ndata: {json.dumps(status, separators=(',', ':'))}\n\n"
                splat_version = scene.splats.version()
                if splat_version > 0 and splat_version != sent_splats:
                    sent_splats = splat_version
                    yield f"event: splats\ndata: {json.dumps({'v': splat_version}, separators=(',', ':'))}\n\n"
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
        """The place to work on, or "auto" for the part the camera sees: a part of a person or a practice part. The next
        drawing and the scan button take it; it moves nothing."""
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

    async def post_scene_splats_clear(self, _request: Request) -> JSONResponse:
        assert self.scene is not None
        return JSONResponse(self.scene.clear_splats())

    async def post_scene_reacquire(self, _request: Request) -> JSONResponse:
        """Display-only reset of cached constellation memory and epoch so moved tags re-acquire immediately. On the live bridge this also clears the splat cloud."""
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
        if key == "enter" and isinstance(self.scene, LiveSceneBridge):   # a page may still show the button of the wait before
            self.scene.sync_live((await self.session.fetch_state()).get("live"))
            if self.scene.waits_for_camera():
                return JSONResponse({"ok": False, "key": key, "message": "The overhead camera has moved, so this cannot go on. "
                                     "Press STOP, then ask me to calibrate the overhead camera."}, status_code=409)
        res = send_udp_key(self.repo_root, key)
        return JSONResponse(res, status_code=200 if res["ok"] else 502)

    def _scene_controls_active(self) -> bool:
        if not isinstance(self.scene, LiveSceneBridge):
            return False
        return bool((self.scene.step().get("controls") or {}).get("active"))

    async def _real_draw_active(self) -> bool:
        try:
            data = await self.session.fetch_state()
            live = data.get("live") or {}
            return any((live.get(run) or {}).get("status") in ("running", "held") for run in ("active_draw", "active_scan"))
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
        assert self.demo is not None
        await self.demo.heard()
        try:
            result = await self.session.send_message(message)
            if self.scene is not None:
                self.scene.sync_live(result.get("live"))
            return JSONResponse(result)
        except Exception as exc:
            return JSONResponse({"error": str(root_cause(exc))}, status_code=502)

    async def post_chat_stream(self, request: Request) -> Response:
        body = await request.json()
        message = str(body.get("message") or "").strip()
        if not message:
            return JSONResponse({"error": "message is required"}, status_code=400)
        assert self.demo is not None
        await self.demo.heard()   # the visitor has the arm: the demo's own scan or drawing stops first

        async def _ndjson() -> AsyncIterator[str]:
            try:
                async for event in self.session.stream_message(message):
                    if event.get("type") == "reply" and self.scene is not None:
                        self.scene.sync_live(event.get("live"))
                    yield json.dumps(event, separators=(",", ":")) + "\n"
            except Exception as exc:
                yield json.dumps({"type": "error", "error": str(root_cause(exc))}, separators=(",", ":")) + "\n"

        return StreamingResponse(
            _ndjson(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def get_health(self, _request: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "voice": self.transcriber is not None, "tts": self.synthesizer is not None})

    async def post_screen(self, request: Request) -> JSONResponse:
        """The page on the visitor's touch screen says every few seconds that it is showing, and what it sees. The
        answer names this start of the kiosk, so a page that outlived a restart loads itself again."""
        try:
            screen = await request.json()
            idle_s = max(0.0, float(screen["idle_s"]))
        except (ValueError, TypeError, KeyError):
            return JSONResponse({"error": "expected a JSON object with idle_s"}, status_code=400)
        self._screen, self._screen_at = {k: screen.get(k) for k in SCREEN_FIELDS}, time.monotonic()
        self._touched_at = max(self._touched_at, self._screen_at - idle_s)
        if self.demo is not None:
            self.demo.touched(self._touched_at)
        return JSONResponse({"ok": True, "kiosk": self._kiosk})

    async def get_screen(self, _request: Request) -> JSONResponse:
        """That screen, `seen_s` since its page last reported (null: never) and `touch_s` since it was touched."""
        now = time.monotonic()
        return JSONResponse({"seen_s": round(now - self._screen_at, 1) if self._screen else None,
                             "touch_s": round(now - self._touched_at, 1), "screen": self._screen})

    async def post_transcribe(self, request: Request) -> JSONResponse:
        """The words in a visitor's recording from the talk button (a 16 kHz mono WAV), for the input box."""
        if self.transcriber is None:
            return JSONResponse({"error": "voice input is off: the kiosk was started without --stt-url"}, status_code=404)
        audio = await request.body()
        if len(audio) > MAX_AUDIO_BYTES:
            return JSONResponse({"error": "the recording is too long"}, status_code=413)
        if not is_wav(audio):
            return JSONResponse({"error": "expected a WAV recording"}, status_code=400)
        assert self.demo is not None
        await self.demo.heard()
        try:
            text = await self.transcriber.transcribe(audio)
            # Words that stop the robot do not wait in the input box while something runs.
            return JSONResponse({"text": text, "stop": says_stop(text) or says_it_hurts(text)})
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)

    async def post_speak(self, request: Request) -> Response:
        """Speakable prose as an in-memory WAV; the browser owns playback, interruption and mute."""
        if self.synthesizer is None:
            return JSONResponse({"error": "speech output is off: the kiosk was started without --tts-url"}, status_code=404)
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "expected a JSON object with text"}, status_code=400)
        if not isinstance(body, dict) or not isinstance(body.get("text"), str):
            return JSONResponse({"error": "text is required"}, status_code=400)
        text = prepare_speech_text(body["text"])
        if not text:
            return JSONResponse({"error": "there is no speakable text"}, status_code=400)
        try:
            audio = await self.synthesizer.synthesize(text)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)
        return Response(content=audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    async def post_reset(self, _request: Request) -> JSONResponse:
        self.session.reset_chat()
        if self.station_dir is not None:   # the last visitor's ended tasks leave the robot state with the chat
            save_visitor_reset(self.station_dir / VISITOR_STATE_FILE)
        self._drop_limb_layout()
        if isinstance(self.scene, LiveSceneBridge):
            self.scene.forget_scan()
        self._start_limb_watch(fresh=True)   # and their limb: the watch learns the next one's
        return JSONResponse({"ok": True})

    async def post_page_error(self, request: Request) -> JSONResponse:
        """An error the kiosk's page met (a chat stream that broke, an uncaught exception), written to the kiosk's log:
        until now the screen was the only place it could be read."""
        try:
            body = await request.json()
        except ValueError:
            body = {}
        what = " ".join(str(body.get("what") or "page").split())[:80]
        detail = " ".join(str(body.get("detail") or "").split())[:800]
        print(f"kiosk page error: {what}: {detail}", file=sys.stderr, flush=True)
        return JSONResponse({"ok": True})

    async def get_history(self, _request: Request) -> JSONResponse:
        """The conversation so far, for debugging the kiosk on the station itself (it serves 127.0.0.1 only): each
        visitor message with the robot state it carried, the model's replies and tool calls, every tool's result,
        and the tokens the model server counted. It lives in this process only, as the conversation does, and a
        reset or a relaunch clears it."""
        return JSONResponse({
            "model": self.session.model,
            "messages": [m for m in self.session.messages if m.get("role") != "system"],
            "prompt_tokens": self.session.prompt_tokens,
            "completion_tokens": self.session.completion_tokens,
        })

    async def post_ultrasound_mode(self, request: Request) -> JSONResponse:
        """Same-origin mock switch among B-mode, colour flow and power. Live mode fails closed."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "expected a JSON object with mode"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "expected a JSON object with mode"}, status_code=400)
        raw = body.get("mode")
        try:
            mode = normalize_flow_mode(str(raw) if raw is not None else "")
        except ValueError:
            return JSONResponse({"ok": False, "error": "mode must be b, colour, or power"}, status_code=400)
        if isinstance(self.scene, LiveSceneBridge):
            return JSONResponse(
                {"ok": False, "error": "Switching flow mode from the kiosk needs the live ultrasound node."},
                status_code=501,
            )
        if not isinstance(self.scene, MockSceneEngine):
            return JSONResponse(
                {"ok": False, "error": "Switching flow mode from the kiosk needs the live ultrasound node."},
                status_code=501,
            )
        self.scene.set_ultrasound_mode(mode)
        return JSONResponse({"ok": True, "mode": mode, "source": "mock"})

    async def post_ultrasound_scan(self, request: Request) -> JSONResponse:
        """Same-origin start/status/stop for the kiosk's scan button."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(_plain_scan_error("expected a JSON object with action"), status_code=400)
        if not isinstance(body, dict):
            return JSONResponse(_plain_scan_error("expected a JSON object with action"), status_code=400)
        action = str(body.get("action") or "").strip()
        if action not in ("start", "status", "stop"):
            return JSONResponse(_plain_scan_error("action must be start, status, or stop"), status_code=400)
        raw_site = body.get("site_id")
        site_id = str(raw_site).strip() if isinstance(raw_site, str) and raw_site.strip() else None
        try:
            result = await self.session.ultrasound_scan(action, site_id)
        except Exception:
            result = _plain_scan_error("The kiosk could not run the scan.")
        return JSONResponse(result)

    async def post_stop(self, request: Request) -> JSONResponse:
        assert self.demo is not None
        # At once, beside the stop, and the answer waits for neither: the stop has stopped the demo's scan or drawing.
        paused = asyncio.create_task(self.demo.pause("stop"))
        self._background.add(paused)
        paused.add_done_callback(self._background.discard)
        return await self._stop(request)

    async def _stop(self, request: Request) -> JSONResponse:
        try:
            result = await self.session.stop_now(land=request.query_params.get("land") == "1")
            if isinstance(self.scene, MockSceneEngine) and result.get("ok"):
                self.scene.set_demo(sim_mode="idle")
            return JSONResponse(result)
        except TimeoutError:   # its text is empty; the daemon goes on stopping
            return JSONResponse({"ok": False, "error": STOP_NOT_CONFIRMED}, status_code=504)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": f"{exc}. {STOP_NOT_SENT}"}, status_code=502)

    async def get_preview(self, request: Request) -> Response:
        name = request.path_params["design"]
        # The demo's showcase asks for the station's own designs alone: a visitor's of the same name is not shown.
        roots = DEMO_ONLY if request.query_params.get("from") == "demo" else ("designs", "demo")
        path = _find_preview_file(self.station_dir, name, roots)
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

    def _evaluate_surface_payload(self, payload: dict[str, object]) -> dict[str, object]:
        import sys

        root = self.repo_root or _default_repo_root()
        if root is None:
            raise FileNotFoundError("cannot locate repository root for surface_task evaluation")
        src = str(root / "python" / "tatbot_contracts" / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from tatbot_contracts import surface_task  # type: ignore[import-not-found]

        return dict(surface_task.evaluate_surface_task(payload, repo=root))

    async def get_surface_task(self, _request: Request) -> JSONResponse:
        return JSONResponse({"active": self._active_surface_eval})

    async def post_surface_task_evaluate(self, request: Request) -> JSONResponse:
        try:
            body = await request.json()
            result = self._evaluate_surface_payload(body)
            return JSONResponse(result)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    async def post_surface_task_load(self, request: Request) -> JSONResponse:
        try:
            body = await request.json()
            result = self._evaluate_surface_payload(body)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        self._active_surface_eval = result
        if isinstance(self.scene, MockSceneEngine):
            self.scene.ultrasound_on = (result.get("task") or {}).get("task_mode") == "ultrasound_scan"
        target_site = str(result.get("kiosk_site_id") or result.get("site_id") or "").strip()
        if target_site and self.scene is not None:
            if isinstance(self.scene, LiveSceneBridge):
                self.scene.set_site(target_site)
            else:
                self.scene.set_demo(site_id=target_site)
        return JSONResponse({"ok": True, "active": result})


class _SurfaceTaskCORS(CORSMiddleware):
    """Permit browser handoffs without exposing other operator routes cross-origin."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] in {
            "/api/surface-task", "/api/surface-task/load", "/api/surface-task/evaluate",
        }:
            await super().__call__(scope, receive, send)
        else:
            await self.app(scope, receive, send)


def create_ui_app(
    session: KioskSession,
    *,
    station_dir: Path | None = None,
    repo_root: Path | None = None,
    backend_kind: str = "mock",
    scene_engine: MockSceneEngine | LiveSceneBridge | None = None,
    transcriber: Transcriber | None = None,
    synthesizer: Synthesizer | None = None,
    limb_watch: bool = False,
    history: HistoryShelf | None = None,
) -> Starlette:
    """Build the kiosk web application backed by ``KioskSession`` and scene telemetry.

    With a ``transcriber`` the page shows a talk button and ``/api/transcribe`` turns its recordings into text. A
    ``synthesizer`` exposes ``/api/voice/speak`` for browser playback. With ``limb_watch`` (the station's kiosk on the
    rig) it keeps the ROS owner's limb watch learning the visitor's limb.
    """
    h = _UIHandlers(
        session=session,
        station_dir=station_dir,
        repo_root=repo_root,
        backend_kind=backend_kind,
        scene=scene_engine,
        transcriber=transcriber,
        synthesizer=synthesizer,
        limb_watch=limb_watch,
        history=history,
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
            Route("/studio/{studio_path:path}", h.get_studio_asset, methods=["GET"]),
            Route("/api/state", h.get_state, methods=["GET"]),
            Route("/api/health", h.get_health, methods=["GET"]),
            Route("/api/scene/tag-snapshot", h.post_tag_snapshot, methods=["POST"]),
            Route("/api/scene/plan", h.get_scene_plan, methods=["GET"]),
            Route("/api/scene/splats", h.get_scene_splats, methods=["GET"]),
            Route("/api/scene/splats/clear", h.post_scene_splats_clear, methods=["POST"]),
            Route("/api/runs", h.get_runs, methods=["GET"]),
            Route("/api/scans/{run_id}", h.get_scan, methods=["GET"]),
            Route("/api/scans/{run_id}", h.post_scan, methods=["POST"]),
            Route("/api/scene/stream", h.get_scene_stream, methods=["GET"]),
            Route("/api/scene/site", h.post_scene_site, methods=["POST"]),
            Route("/api/scene/spot", h.post_scene_spot, methods=["POST"]),
            Route("/api/scene/reacquire", h.post_scene_reacquire, methods=["POST"]),
            Route("/api/scene/demo", h.post_scene_demo, methods=["POST"]),
            Route("/api/key", h.post_key, methods=["POST"]),
            Route("/api/approvals", h.get_approvals, methods=["GET"]),
            Route("/api/approvals/{approval_id}", h.post_approval, methods=["POST"]),
            Route("/api/chat", h.post_chat, methods=["POST"]),
            Route("/api/chat/stream", h.post_chat_stream, methods=["POST"]),
            Route("/api/screen", h.get_screen, methods=["GET"]),
            Route("/api/screen", h.post_screen, methods=["POST"]),
            Route("/api/transcribe", h.post_transcribe, methods=["POST"]),
            Route("/api/voice/speak", h.post_speak, methods=["POST"]),
            Route("/api/reset", h.post_reset, methods=["POST"]),
            Route("/api/history", h.get_history, methods=["GET"]),
            Route("/api/page-error", h.post_page_error, methods=["POST"]),
            Route("/api/ultrasound/scan", h.post_ultrasound_scan, methods=["POST"]),
            Route("/api/ultrasound/mode", h.post_ultrasound_mode, methods=["POST"]),
            Route("/api/stop", h.post_stop, methods=["POST"]),
            Route("/api/demo", h.get_demo, methods=["GET"]),
            Route("/api/demo", h.post_demo, methods=["POST"]),
            Route("/api/preview/{design}", h.get_preview, methods=["GET"]),
            Route("/api/snapshot/{snap_id}", h.get_snapshot, methods=["GET"]),
            Route("/api/surface-task", h.get_surface_task, methods=["GET"]),
            Route("/api/surface-task/evaluate", h.post_surface_task_evaluate, methods=["POST"]),
            Route("/api/surface-task/load", h.post_surface_task_load, methods=["POST"]),
        ],
        middleware=[
            Middleware(
                _SurfaceTaskCORS,
                allow_origin_regex=r"https?://(?:localhost|127\.0\.0\.1)(?::[0-9]+)?",
                allow_methods=["GET", "POST"],
                allow_headers=["Content-Type"],
            ),
        ],
        lifespan=_lifespan,
    )


def _plain_scan_error(words: str) -> dict[str, object]:
    return {
        "ok": False, "status": "failed", "error": words, "spoken": words,
        "narration": words, "message": words, "active": False,
    }


def _find_preview_file(station_dir: Path | None, name: str, roots: tuple[str, ...] = ("designs", "demo")) -> Path | None:
    """A design's picture from the first of ``roots`` that holds it, never one a link leads out of that root to."""
    if station_dir is None or name in ("", ".") or "/" in name or "\\" in name or ".." in name:
        return None
    for root_name in roots:
        root = station_dir / root_name
        base = root / name
        if not base.is_dir():
            continue
        for rel in (
            "acq/preview.svg",   # the strokes alone; the prepared preview is a whole page, the design a speck on it
            "prepared/preview.svg",
            "input/source.png",
            "source.png",
            "preview.png",
            "preview.svg",
        ):
            candidate = base / rel
            try:
                inside = candidate.resolve().is_relative_to(root.resolve())
            except OSError:
                inside = False
            if inside and candidate.is_file():
                return candidate
    return None
