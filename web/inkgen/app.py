"""inkgen — tattoo artwork from a few words, as source images for DrawingBot V3.

One process, three homes: a Hugging Face ZeroGPU Space (Gradio SDK, `python
app.py`), a GPU node in the fleet (`tatbot inkgen serve`), or any machine with
a CPU and patience. HTTP callers only need the base URL.

    POST /api/generate  {"subject": "...", "seed": 123?, "style": "..."?, "turnstile": "..."?}
                        -> {"png_base64", "seed", "prompt", "seconds", "model", "model_revision",
                            "settings", "request_sha256", "png_sha256", ...}
    GET  /api/health    -> JSON

This file is the *public serving adapter*: quotas, Turnstile, CORS, the Gradio
page and the ZeroGPU lifecycle. What a request means and how an image is drawn
live in `contracts.py` and `engine.py`; who is admitted and how many draw at
once live in `serving.py`. None of them know about any of this, so the batch
worker and this Space cannot drift apart in what they ask for.

Both public entries — the HTTP API and the page — pass through the same
admission policy and the same inference gate: one render at a time, a bounded
line of callers waiting for it, and health probes answered while it draws.
The HTTP handler hands the render to a worker thread with its context copied,
which is what keeps the ZeroGPU scheduler's request context intact.

Off the Hub the process stops itself after INKGEN_IDLE_STOP_S (900) with no
generation, so a caller can start one on demand (`tatbot inkgen ctl -- start`)
and forget it.
`INKGEN_FAKE_ENGINE=1` serves the whole thing without weights (see
`fake_engine.py`), for adapter tests and for driving the page on a laptop.

The default look is fixed in the prompt builder; an optional `style` phrase
replaces the look descriptors.
Model: Z-Image-Turbo (Apache-2.0), 6B, 8 steps, no guidance.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import gradio as gr
import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response

try:  # effect-free outside ZeroGPU Spaces (the decorator becomes a no-op)
    import spaces
except ImportError:  # pragma: no cover - local runs
    class _Spaces:
        @staticmethod
        def gpu(*_a, **_k):
            return (lambda f: f) if not _a or not callable(_a[0]) else _a[0]

        GPU = gpu  # the real package spells it this way
    spaces = _Spaces()  # type: ignore[assignment]

# Model-free at import, so all of these are testable without a GPU or this module.
import providers  # noqa: E402
from configuration import default_provider, provider_key, server_environment  # noqa: E402
from contracts import (  # noqa: E402
    PRODUCER_VERSION,
    GenerationRequest,
    GenerationSettings,
    RequestError,
    normalize_request,
)
from engine import Engine, EngineError, png_result, zero_gpu_active  # noqa: E402
from idle import IdleStop, idle_stop_seconds  # noqa: E402
from provider_http import ProviderError  # noqa: E402
from serving import AdmissionPolicy, InferenceGate, RefusalError  # noqa: E402

CONFIG = server_environment(__file__)
DEFAULT_PROVIDER = default_provider(CONFIG)
SETTINGS = GenerationSettings.from_env(CONFIG)
GPU_SECONDS_PER_CALL = int((CONFIG.get("INKGEN_GPU_SECONDS") or "").strip() or "12")
# Hosting on a Space and ZeroGPU activation are separate: the Hub owns the
# lifecycle (no idle watchdog) and visitor quotas on every Space, while ZeroGPU
# device emulation follows the pinned `spaces` SDK (`SPACES_ZERO_GPU`).
PUBLIC_SERVICE = bool(os.environ.get("SPACE_ID"))
ZERO_GPU = zero_gpu_active()
FAKE_ENGINE = (CONFIG.get("INKGEN_FAKE_ENGINE") or "").strip().lower() not in ("", "0", "false", "no", "off")
TURNSTILE_SECRET = os.environ.get("TURNSTILE_SECRET", "")
EXAMPLE_SUBJECTS = ["a swallow carrying a rose", "a dagger through a heart", "a lunar moth"]


def _build_id() -> str:
    """Which payload this is, so a deploy can tell a new revision from the old.

    The stamp is written into the payload at upload time and travels with it;
    the Hub's own SPACE_COMMIT_SHA names the Space repo, not the source, and an
    unstamped local run says so rather than guessing.
    """
    stamp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build.json")
    try:
        with open(stamp) as handle:
            return str(json.load(handle)["build"])
    except (OSError, ValueError, KeyError):
        return os.environ.get("INKGEN_BUILD") or os.environ.get("SPACE_COMMIT_SHA") or "unstamped"


BUILD = _build_id()
BOOT = time.time()

IDLE = IdleStop(idle_stop_seconds(CONFIG, hosted=PUBLIC_SERVICE))
# Visitor quotas exist to protect the owner's shared ZeroGPU allowance from
# strangers. They are a property of *how this process is served*, not of the
# request: a private worker a batch was pointed at owns its own job limits and
# must not inherit a six-per-minute public cap, or a 24-image job dies at
# image seven with HTTP 429. Off the Hub the caps default to off; any deploy
# that wants them states the numbers explicitly.
ADMISSION = AdmissionPolicy.from_env(public=PUBLIC_SERVICE, env=CONFIG)
GATE = InferenceGate.from_env(CONFIG)


def _engine():
    if FAKE_ENGINE:
        from fake_engine import FakeEngine

        return FakeEngine(SETTINGS, delay_s=float(CONFIG.get("INKGEN_FAKE_DELAY_S") or 0))
    return Engine(SETTINGS, device="cuda" if ZERO_GPU else None)


ENGINE = _engine()
# The revision is resolved before the weights are, so the reply can say which
# commit drew the image even on the first request. A Hub outage leaves it null
# rather than failing the service: the public page is not a reproducible batch.
if DEFAULT_PROVIDER == "inkgen" or ZERO_GPU:
    ENGINE.pin()
DEVICE = ENGINE.device

# ---- model (placed on cuda at import: ZeroGPU emulates CUDA here and optimises
# the later transfer, so this stays an import-time load and not a lazy one).
if DEFAULT_PROVIDER == "inkgen" or ZERO_GPU:
    ENGINE.load()


@spaces.GPU(duration=GPU_SECONDS_PER_CALL)
def render(request):
    return ENGINE.render(request)


def _check_local_request(request: GenerationRequest) -> None:
    if ENGINE.loaded or ENGINE.settings.model_revision is not None or request.settings.model != ENGINE.settings.model:
        ENGINE.check_request(request)


def serve(request: GenerationRequest, ip: str) -> tuple[bytes, dict]:
    """One admitted render, the same for every public entry.

    The line is joined before the quota is charged, so a caller refused for
    quota never touches the GPU and one refused for a full line is never
    charged. Work in flight holds the idle timer open.
    """
    _check_local_request(request)
    t0 = time.time()
    with GATE.acquire():
        if not ENGINE.loaded:
            ENGINE.pin()
        ENGINE.check_request(request)
        if request.settings.model_revision is None and ENGINE.settings.model_revision:
            request = request.pinned(ENGINE.settings.model_revision)
        ADMISSION.admit(ip, float(GPU_SECONDS_PER_CALL if DEVICE == "cuda" else 0))
        with IDLE.hold():  # a render slower than the idle timeout is never cut in half
            image = render(request)
    return png_result(image, request, started=t0, device=DEVICE)


def prepare_request(payload: dict, supplied_key: str | None = None):
    """Validate and resolve credentials before admitting or charging any work."""
    provider = payload.get("provider", DEFAULT_PROVIDER)
    if provider == "inkgen":
        local = {name: value for name, value in payload.items() if name != "provider"}
        request = normalize_request(local, defaults=ENGINE.settings)
        _check_local_request(request)
        return request, ""
    request = providers.normalize_remote({**payload, "provider": provider})
    key = provider_key(provider, supplied_key, public=PUBLIC_SERVICE, env=CONFIG)
    return request, key


def serve_requested(request, key: str, ip: str):
    if isinstance(request, GenerationRequest):
        png, meta = serve(request, ip)
        return png, meta, png
    with GATE.acquire():
        ADMISSION.admit(ip, 0)
        with IDLE.hold():
            result = providers.generate(request, key)
    return result.png, result.metadata, result.original


def _visitor_ip(request: Request | gr.Request | None, default: str = "?") -> str:
    """Visitor address from a FastAPI or Gradio request, so both share one quota."""
    headers = getattr(request, "headers", None)
    forwarded = headers.get("x-forwarded-for", "") if hasattr(headers, "get") else ""
    first = forwarded.split(",")[0].strip() if forwarded else ""
    client = getattr(request, "client", None)
    return first or getattr(client, "host", None) or default


async def _verify_turnstile(token: object, ip: str) -> None:
    if not TURNSTILE_SECRET:
        return
    if not isinstance(token, str) or not token.strip():
        raise HTTPException(400, "missing turnstile token")
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.post("https://challenges.cloudflare.com/turnstile/v0/siteverify",
                             data={"secret": TURNSTILE_SECRET, "response": token, "remoteip": ip})
            r.raise_for_status()
            body = r.json()
    except (httpx.HTTPError, ValueError):
        raise HTTPException(503, "turnstile verification unavailable") from None
    if not isinstance(body, dict) or not isinstance(body.get("success"), bool):
        raise HTTPException(503, "turnstile verification unavailable")
    if not body["success"]:
        raise HTTPException(403, "turnstile verification failed")


# ---- HTTP API. Routes are prepended to Gradio's own FastAPI app after launch()
# (ZeroGPU only detects @spaces.GPU functions through Gradio's launch), so CORS is
# done by hand here rather than by middleware, and errors are returned, not raised.
router = APIRouter()
CORS = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, X-Provider-Key", "Access-Control-Max-Age": "86400"}


def _json(data, status: int = 200, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(data, status_code=status, headers={**CORS, **(headers or {})})


def _refused(exc: RefusalError) -> JSONResponse:
    body: dict = {"error": exc.detail}
    headers: dict[str, str] = {}
    if exc.retry_after_s is not None:
        body["retry_after_s"] = exc.retry_after_s
        headers["Retry-After"] = str(exc.retry_after_s)
    return _json(body, exc.status, headers)


@router.options("/api/{rest:path}")
def preflight(rest: str):
    return Response(status_code=204, headers=CORS)


def health_document() -> dict:
    # A health probe is not use: it reports the idle countdown, never extends it.
    # Build and model identity are here so a deployment can be verified against
    # the revision that was uploaded; no private topology or credential is.
    return {"ok": True, "model": ENGINE.settings.model, "device": DEVICE, "zero_gpu": ZERO_GPU,
            "steps": ENGINE.settings.steps, "size": ENGINE.settings.width,
            "default_provider": DEFAULT_PROVIDER, "providers": ["inkgen", *providers.MODELS],
            "turnstile": bool(TURNSTILE_SECRET), "public_service": PUBLIC_SERVICE, "fake_engine": FAKE_ENGINE,
            **ADMISSION.describe(), **GATE.state(),
            "uptime_s": round(time.time() - BOOT), "build": BUILD, "api_version": PRODUCER_VERSION,
            "model_revision": ENGINE.settings.model_revision, "settings": ENGINE.settings.as_json(),
            "loaded": ENGINE.loaded, **IDLE.state()}


@router.get("/api/health")
def health():
    return _json(health_document())


@router.post("/api/generate")
async def generate(req: Request):
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise RequestError("request must be a JSON object")
        request, key = prepare_request(body, req.headers.get("x-provider-key"))
        ip = _visitor_ip(req)
        await _verify_turnstile(body.get("turnstile"), ip)
    except HTTPException as exc:
        return _json({"error": exc.detail}, exc.status_code)
    except RequestError as exc:
        return _json({"error": str(exc)}, 400)
    except (ValueError, TypeError):
        return _json({"error": "bad request"}, 400)
    t0 = time.time()
    try:
        # A worker thread, with this task's context copied into it: the event
        # loop keeps answering health while the engine draws, and the ZeroGPU
        # wrapper still finds the Gradio request it schedules against.
        png, meta, original = await asyncio.to_thread(serve_requested, request, key, ip)
    except RefusalError as exc:
        return _refused(exc)
    except (EngineError, RequestError) as exc:
        return _json({"error": str(exc)}, 500 if isinstance(exc, EngineError) else 400)
    except ProviderError as exc:
        return _json({"error": str(exc)}, exc.status)
    source = {"source_base64": base64.b64encode(original).decode("ascii")} if isinstance(request, providers.RemoteRequest) else {}
    return _json({"png_base64": base64.b64encode(png).decode("ascii"), **meta,
                  **source, "seconds": round(time.time() - t0, 1)})


# ---- Gradio page: the standalone product, and a manual bench for the Space.
DOWNLOADS = Path(tempfile.mkdtemp(prefix="inkgen-"))
_downloads_lock = threading.Lock()
_downloads: list[Path] = []


def _keep_download(name: str, data: bytes, keep: int = 24) -> str:
    """Write one downloadable file; the oldest are released past `keep`."""
    path = DOWNLOADS / name
    with _downloads_lock:
        path.write_bytes(data)
        with contextlib.suppress(ValueError):
            _downloads.remove(path)
        _downloads.append(path)
        while len(_downloads) > keep:
            old = _downloads.pop(0)
            with contextlib.suppress(OSError):
                old.unlink()
    return str(path)


def _status_text() -> str:
    """One line a person can act on, from evidence the service actually has."""
    doc = health_document()
    where = "a stand-in engine (no model)" if doc["fake_engine"] else f"{doc['model']} on {doc['device']}"
    parts = [f"Ready — {where}" if doc["loaded"] else "Ready for cloud requests · Inkgen weights unloaded"]
    if doc["budget_s"]:
        parts.append(f"daily GPU budget {doc['budget_spent_s']:.0f}/{doc['budget_s']} s")
    if doc["inference_in_flight"]:
        parts.append(f"drawing now ({doc['inference_waiting']} waiting)")
    if doc["idle_stop_in_s"] is not None:
        parts.append(f"stops after {doc['idle_stop_s']} s idle ({doc['idle_stop_in_s']:.0f} s left; a generation resets it)")
    return " · ".join(parts)


def page_generate(subject: str, random_seed: bool, seed: float | None, request: gr.Request | None = None,
                  provider: str = "inkgen", model: str | None = None, api_key: str = ""):
    """The page's one action; the same admission and gate as the API."""
    try:
        payload = {"subject": subject or "", "provider": provider}
        if model:
            payload["model"] = model
        if provider in ("inkgen", "fal"):
            payload["seed"] = None if random_seed else seed
        normalized, key = prepare_request(payload, api_key)
        png, meta, original = serve_requested(normalized, key, _visitor_ip(request, "page"))
    except RefusalError as exc:
        wait = f" Try again in about {exc.retry_after_s} s." if exc.retry_after_s else ""
        raise gr.Error(f"{exc.detail}.{wait}") from None
    except (RequestError, EngineError, ProviderError) as exc:
        raise gr.Error(str(exc)) from None
    return page_result(png, meta, original)


def page_result(png: bytes, meta: dict, original: bytes):
    stem = f"inkgen-{meta['seed']}-{meta['png_sha256'][:8]}"
    png_path = _keep_download(f"{stem}.png", png)
    meta_path = _keep_download(f"{stem}.json", json.dumps(meta, indent=2, sort_keys=True).encode())
    revision = f"@ {meta['model_revision'][:12]}" if meta["model_revision"] else "(revision unresolved)"
    seed_text = f"seed {meta['seed']}" if meta["seed"] is not None else "seed unavailable"
    caption = (f"{seed_text} · {meta['seconds']:.1f} s · {meta['model']} {revision}"
               + (" · stand-in engine" if FAKE_ENGINE and not meta.get("provider") else ""))
    extension = {"image/jpeg": "jpg", "image/webp": "webp"}.get(meta.get("source_media_type"), "png")
    original_path = _keep_download(f"{stem}-original.{extension}", original)
    return (png_path, caption, meta, gr.DownloadButton(value=png_path, visible=True),
            gr.DownloadButton(value=meta_path, visible=True), gr.Button(visible=True), _status_text(),
            gr.DownloadButton(value=original_path, visible=bool(meta.get("provider"))))


def page_variation(subject: str, request: gr.Request | None = None,
                   provider: str = "inkgen", model: str | None = None, api_key: str = ""):
    """Submit the current subject again, with a random seed for Inkgen or fal."""
    return page_generate(subject, True, None, request, provider, model, api_key)


def provider_controls(provider: str):
    models = [ENGINE.settings.model] if provider == "inkgen" else list(providers.MODELS[provider])
    paid = provider != "inkgen"
    return (gr.update(choices=models, value=models[0], interactive=paid),
            gr.update(value="", visible=paid), gr.update(visible=paid),
            gr.update(visible=provider in ("inkgen", "fal")))


with gr.Blocks(title="Inkgen — tattoo artwork") as demo:
    gr.Markdown(
        "# Inkgen\n"
        "**Inkgen draws tattoo artwork from a few words.** Type a subject and get black tattoo-flash "
        "linework on white.")
    with gr.Row():
        provider = gr.Dropdown(label="Provider", choices=[(label, name) for name, label in providers.LABELS.items()],
                               value=DEFAULT_PROVIDER)
        initial_models = [ENGINE.settings.model] if DEFAULT_PROVIDER == "inkgen" else list(providers.MODELS[DEFAULT_PROVIDER])
        model = gr.Dropdown(label="Model", choices=initial_models, value=initial_models[0],
                           interactive=DEFAULT_PROVIDER != "inkgen")
    with gr.Row():
        api_key = gr.Textbox(label="Your provider API key", type="password", value="", max_length=512,
                            visible=DEFAULT_PROVIDER != "inkgen", html_attributes={"autocomplete": "off"},
                            info="Sent to this generator backend and the selected provider. Never saved to projects or downloads. "
                                 "Cleared when you switch provider, refresh, or every 15 minutes."
                                 + (" On this Space, enter your own key." if PUBLIC_SERVICE else
                                    " A blank field uses the operator's key if configured and can bill their account."))
        clear_key = gr.Button("Clear key", visible=DEFAULT_PROVIDER != "inkgen", scale=0)
    clear_key.click(lambda: "", outputs=[api_key], queue=False, api_visibility="private")
    key_timer = gr.Timer(900)
    key_timer.tick(lambda: "", outputs=[api_key], queue=False, api_visibility="private")
    with gr.Row():
        subject = gr.Textbox(label="Subject", placeholder=EXAMPLE_SUBJECTS[0], max_lines=1, scale=4,
                             value=EXAMPLE_SUBJECTS[0])
        generate_button = gr.Button("Generate artwork", variant="primary", scale=1)
    gr.Examples(examples=[[example] for example in EXAMPLE_SUBJECTS], inputs=[subject], label="Example subjects")
    with gr.Row(visible=DEFAULT_PROVIDER in ("inkgen", "fal")) as seed_controls:
        random_seed = gr.Checkbox(label="Random seed (default)", value=True, scale=1)
        seed = gr.Number(label="Seed", value=0, precision=0, minimum=0, visible=False, scale=1,
                         info="Zero is valid. The result shows the seed when available.")
    random_seed.change(lambda random: gr.Number(visible=not random), inputs=[random_seed], outputs=[seed])
    provider.change(provider_controls, inputs=[provider], outputs=[model, api_key, clear_key, seed_controls],
                    queue=False, api_visibility="private")
    result = gr.Image(label="Artwork", type="filepath", height=512, interactive=False)
    caption = gr.Markdown("")
    with gr.Row():
        variation_button = gr.Button("New variation", visible=False)
        png_download = gr.DownloadButton("Download PNG", visible=False)
        meta_download = gr.DownloadButton("Download generation metadata", visible=False)
        original_download = gr.DownloadButton("Download original source", visible=False)
    gr.Markdown("New variation generates another image of the same subject. Inkgen supports repeatable seeds on "
                "this runtime; cloud services may change their models. Paid requests are never retried automatically.")
    with gr.Row():
        status = gr.Markdown(_status_text())
        check_button = gr.Button("Check service", size="sm", scale=0)
    check_button.click(_status_text, outputs=[status])
    with gr.Accordion("Details of the last generation", open=False):
        details = gr.JSON(label="Generation metadata", value=None)
    with gr.Accordion("API", open=False):
        gr.Markdown("```\nPOST /api/generate   {\"provider\": \"inkgen\", \"subject\": \"a swallow carrying a rose\", \"seed\": 42}   "
                    "→ {png_base64, seed, prompt, model, model_revision, settings, request_sha256, png_sha256, seconds}\n"
                    "GET  /api/health\n```\n"
                    "Past the per-address and daily limits the service answers 429/503 with `retry_after_s` "
                    "rather than spending anything. Inkgen returns 400 if the requested model or revision differs "
                    "from the loaded weights.")
        gr.Markdown("For cloud generation, set `provider` to `fal`, `gemini` or `openai` and optionally set `model`. "
                    "Omit `seed` for Gemini and OpenAI. "
                    "Send your key in the `X-Provider-Key` header. Cloud results use `tatbot.inkgen-result/2` "
                    "and include original source bytes as `source_base64`. On the Space, cloud requests require your own key.")
    outputs = [result, caption, details, png_download, meta_download, variation_button, status, original_download]
    inputs = [subject, random_seed, seed, provider, model, api_key]
    generate_button.click(page_generate, inputs=inputs, outputs=outputs, api_visibility="private")
    subject.submit(page_generate, inputs=inputs, outputs=outputs, api_visibility="private")
    variation_button.click(page_variation, inputs=[subject, provider, model, api_key], outputs=outputs,
                           api_visibility="private")


if __name__ == "__main__":
    # One launch path everywhere. Gradio's launch() is what registers @spaces.GPU functions
    # with ZeroGPU on the Hub; locally it is just a server. Our API routes go in FRONT of
    # Gradio's routes so its catch-all does not swallow /api/*.
    port = int(CONFIG.get("INKGEN_PORT") or os.environ.get("GRADIO_SERVER_PORT") or "7860")
    # Bind localhost by default (no unexpected network listener); a Space must
    # serve its container interface, and a deploy that wants LAN exposure
    # states INKGEN_HOST explicitly.
    host = CONFIG.get("INKGEN_HOST") or (
        "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1")
    # The page takes no file, so cap Gradio's generic upload route at 1 KB.
    gradio_app, _local, _share = demo.launch(server_name=host, server_port=port,
                                             prevent_thread_lock=True, ssr_mode=False,
                                             run_history=False, enable_monitoring=False,
                                             allowed_paths=[str(DOWNLOADS)], max_file_size="1kb")
    for route in reversed(router.routes):
        gradio_app.router.routes.insert(0, route)
    IDLE.start()
    idle_note = f"idle stop {IDLE.timeout_s} s" if IDLE.enabled else "no idle stop"
    print(f"inkgen: API on http://{host}:{port}/api/generate (model={ENGINE.settings.model}, device={DEVICE}, "
          f"zero_gpu={ZERO_GPU}, fake_engine={FAKE_ENGINE}, {idle_note})", flush=True)
    demo.block_thread()


__all__ = ["ENGINE", "demo", "router", "serve"]
