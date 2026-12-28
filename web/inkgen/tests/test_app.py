"""The serving adapter, driven with a stand-in engine: no weights, no GPU.

Skipped where gradio/fastapi/httpx are not installed (the stdlib policy tests
in `test_serving.py` still run there); run the full model-free suite with
`uvx --with pytest --with-requirements web/inkgen/requirements.txt.api pytest -q web/inkgen/tests/`.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("gradio")
pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

os.environ.update({"INKGEN_FAKE_ENGINE": "1", "INKGEN_PER_IP_PER_MIN": "2", "INKGEN_PER_IP_PER_DAY": "0",
                   "INKGEN_DAILY_BUDGET_S": "0", "INKGEN_MAX_WAITING": "2", "INKGEN_QUEUE_WAIT_S": "5",
                   "INKGEN_IDLE_STOP_S": "0", "INKGEN_MODEL_REVISION": "c" * 40})
os.environ.pop("SPACE_ID", None)

import app  # noqa: E402
import gradio as gr  # noqa: E402
import klein  # noqa: E402
import providers  # noqa: E402
from contracts import RequestError  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from provider_http import ProviderError  # noqa: E402


def api() -> FastAPI:
    application = FastAPI()
    application.include_router(app.router)
    return application


def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=api()), base_url="http://inkgen.test")


def page_request(ip: str) -> SimpleNamespace:
    return SimpleNamespace(headers={"x-forwarded-for": ip}, client=SimpleNamespace(host="127.0.0.1"))


def run(coroutine):
    return asyncio.run(coroutine)


def test_health_answers_while_a_render_is_in_flight():
    """The render runs off the event loop; the loop keeps serving probes."""
    inside, release = threading.Event(), threading.Event()
    app.ENGINE.render_hook = lambda _r: (inside.set(), release.wait(10))

    async def scenario():
        async with client() as c:
            pending = asyncio.ensure_future(c.post("/api/generate", json={"subject": "a swallow", "seed": 3},
                                                   headers={"x-forwarded-for": "198.51.100.1"}))
            assert await asyncio.to_thread(inside.wait, 10)
            probe = await asyncio.wait_for(c.get("/api/health"), 5)
            document = probe.json()
            assert document["inference_in_flight"] == 1
            assert document["requests_in_flight"] == 1, "the idle timer must be held while drawing"
            assert document["loaded"] is True and document["fake_engine"] is True
            release.set()
            reply = await pending
            assert reply.status_code == 200
            body = reply.json()
            assert base64.b64decode(body["png_base64"]).startswith(b"\x89PNG")
            assert body["seed"] == 3 and body["seed_requested"] is True
            assert body["model_revision"] == "c" * 40 and body["request_sha256"] and body["png_sha256"]
            assert body["settings"]["model"] == body["model"]
            after = (await c.get("/api/health")).json()
            assert after["inference_in_flight"] == 0 and after["requests_in_flight"] == 0
    try:
        run(scenario())
    finally:
        app.ENGINE.render_hook = None


def test_api_and_page_share_one_admission_policy():
    """Two per minute per address, whichever door the visitor uses."""
    async def scenario():
        async with client() as c:
            first = await c.post("/api/generate", json={"subject": "a swallow", "seed": 1},
                                 headers={"x-forwarded-for": "198.51.100.2"})
            assert first.status_code == 200
            # The page's generation is the quota's second of two.
            outputs = app.page_generate("a swallow", False, 5, page_request("198.51.100.2"))
            assert outputs[2]["seed"] == 5
            third = await c.post("/api/generate", json={"subject": "a swallow", "seed": 1},
                                 headers={"x-forwarded-for": "198.51.100.2"})
            assert third.status_code == 429
            assert third.json()["retry_after_s"] >= 1
            assert third.headers["retry-after"] == str(third.json()["retry_after_s"])
            with pytest.raises(gr.Error, match="slow down"):
                app.page_generate("a swallow", True, None, page_request("198.51.100.2"))
            other = await c.post("/api/generate", json={"subject": "a swallow", "seed": 1},
                                 headers={"x-forwarded-for": "198.51.100.3"})
            assert other.status_code == 200
    run(scenario())


def test_a_model_or_revision_these_weights_are_not_is_refused():
    calls = len(app.ENGINE.calls)

    async def scenario():
        async with client() as c:
            reply = await c.post("/api/generate", json={"subject": "a swallow", "seed": 1, "model": "x/y"},
                                 headers={"x-forwarded-for": "198.51.100.4"})
            assert reply.status_code == 400
            assert "serves" in reply.json()["error"] and "x/y" in reply.json()["error"]
            reply = await c.post("/api/generate", json={"subject": "a swallow", "seed": 1, "model_revision": "d" * 40},
                                 headers={"x-forwarded-for": "198.51.100.4"})
            assert reply.status_code == 400
            assert "revision" in reply.json()["error"]
    run(scenario())
    assert len(app.ENGINE.calls) == calls, "a refused identity must not draw"
    assert app.ADMISSION.describe()["budget_spent_s"] == 0


def test_page_seed_zero_random_seed_and_variation():
    zero = app.page_generate("a moth", False, 0, page_request("198.51.100.5"))
    assert zero[2]["seed"] == 0 and zero[2]["seed_requested"] is True
    assert "seed 0 ·" in zero[1]
    assert Path(zero[0]).read_bytes().startswith(b"\x89PNG")
    chosen = app.page_generate("a moth", True, 0, page_request("198.51.100.6"))
    assert chosen[2]["seed_requested"] is False  # random even though the hidden field says 0
    variation = app.page_variation("a moth", page_request("198.51.100.7"))
    assert variation[2]["seed_requested"] is False
    assert variation[2]["png_sha256"] != zero[2]["png_sha256"] or variation[2]["seed"] == 0
    assert variation[2]["model_revision"] == "c" * 40


def test_renders_are_serialised_across_concurrent_api_calls():
    app.ENGINE.delay_s = 0.05
    app.ENGINE.max_concurrent = 0

    async def scenario():
        async with client() as c:
            replies = await asyncio.gather(*(
                c.post("/api/generate", json={"subject": "a swallow", "seed": n}, headers={"x-forwarded-for": f"203.0.113.{n}"})
                for n in range(3)))
            return [r.status_code for r in replies]
    try:
        started = time.monotonic()
        codes = run(scenario())
    finally:
        app.ENGINE.delay_s = 0
    assert codes == [200, 200, 200]
    assert app.ENGINE.max_concurrent == 1
    assert time.monotonic() - started >= 0.15


def test_a_full_line_is_refused_busy_not_parked():
    inside, release = threading.Event(), threading.Event()
    app.ENGINE.render_hook = lambda _r: (inside.set(), release.wait(10))

    async def scenario():
        async with client() as c:
            post = lambda n: c.post("/api/generate", json={"subject": "a swallow", "seed": n},  # noqa: E731
                                    headers={"x-forwarded-for": f"203.0.113.1{n}"})
            running = asyncio.ensure_future(post(1))
            assert await asyncio.to_thread(inside.wait, 10)
            waiting = [asyncio.ensure_future(post(2)), asyncio.ensure_future(post(3))]
            for _ in range(200):
                if (await c.get("/api/health")).json()["inference_waiting"] == 2:
                    break
                await asyncio.sleep(0.01)
            refused = await post(4)
            assert refused.status_code == 503 and "busy" in refused.json()["error"]
            assert refused.headers["retry-after"]
            release.set()
            assert (await running).status_code == 200
            assert [r.status_code for r in await asyncio.gather(*waiting)] == [200, 200]
    try:
        run(scenario())
    finally:
        app.ENGINE.render_hook = None


def test_hosted_cloud_requires_visitor_key_even_with_operator_secret(monkeypatch):
    monkeypatch.setattr(app, "PUBLIC_SERVICE", True)
    monkeypatch.setitem(app.CONFIG, "OPENAI_API_KEY", "dummy-operator-key")
    monkeypatch.setattr(providers, "generate", lambda *args: pytest.fail("missing visitor key must not spend"))

    async def scenario():
        async with client() as c:
            reply = await c.post("/api/generate", json={"provider": "openai", "subject": "a moth"})
            assert reply.status_code == 400 and "enter your openai API key" in reply.json()["error"]
            assert "dummy-operator-key" not in reply.text
    run(scenario())


def test_concurrent_visitor_keys_are_isolated_and_never_exported(monkeypatch):
    monkeypatch.setattr(app, "PUBLIC_SERVICE", True)
    environment = dict(os.environ)
    seen = []
    png = app.ENGINE.render(app.normalize_request({"subject": "a moth"}, defaults=app.ENGINE.settings)).data

    def generate(request, key):
        seen.append((request.provider, key))
        metadata = {"provider": request.provider, "model": request.model, "seed": None, "model_revision": None,
                    "seconds": 0, "png_sha256": "a" * 64, "source_media_type": "image/png"}
        return providers.RemoteResult(png, png, metadata)

    monkeypatch.setattr(providers, "generate", generate)

    async def scenario():
        async with client() as c:
            replies = await asyncio.gather(*[
                c.post("/api/generate", json={"provider": "openai", "subject": "a moth"},
                       headers={"X-Provider-Key": f"dummy-visitor-{n}", "X-Forwarded-For": f"198.51.100.2{n}"})
                for n in range(2)])
            assert all(reply.status_code == 200 for reply in replies)
            assert all("dummy-visitor" not in reply.text for reply in replies)
            assert all(reply.json()["seed"] is None and reply.json()["source_base64"] for reply in replies)
    run(scenario())
    assert sorted(seen) == [("openai", "dummy-visitor-0"), ("openai", "dummy-visitor-1")]
    page = app.page_generate("a moth", True, None, page_request("198.51.100.23"),
                             "openai", providers.MODELS["openai"][0], "dummy-page-key")
    assert "dummy-page-key" not in json.dumps(page[2])
    assert "dummy-page-key" not in Path(page[4].value["path"]).read_text()
    assert Path(page[7].value["path"]).read_bytes() == png
    assert dict(os.environ) == environment


@pytest.mark.parametrize("status", [401, 402])
def test_provider_failure_is_returned_without_fallback_or_local_draw(monkeypatch, status):
    calls = len(app.ENGINE.calls)

    def fail(request, key):
        raise ProviderError("provider requires account access or credits", status)

    monkeypatch.setattr(providers, "generate", fail)

    async def scenario():
        async with client() as c:
            reply = await c.post("/api/generate", json={"provider": "fal", "subject": "a moth"},
                                 headers={"X-Provider-Key": "dummy-invalid-key", "X-Forwarded-For": "198.51.100.24"})
            assert reply.status_code == status and "dummy-invalid-key" not in reply.text
    run(scenario())
    assert len(app.ENGINE.calls) == calls


def test_provider_change_clears_the_password_and_preserves_its_type():
    update = app.provider_controls("openai")
    assert update[1]["value"] == "" and update[1]["visible"] is True
    assert "type" not in update[1], "a partial update must not change password into a text field"
    assert app.api_key.type == "password" and app.api_key.value == ""
    assert app.key_timer.value == 900


def test_api_only_startup_does_not_load_local_weights():
    env = dict(os.environ, INKGEN_PROVIDER="openai", GRADIO_ANALYTICS_ENABLED="False")
    env.pop("INKGEN_FAKE_ENGINE", None)
    env.pop("SPACE_ID", None)
    command = ("import app; assert app.DEFAULT_PROVIDER == 'openai'; "
               "assert not app.ENGINE.loaded; assert not app.FAKE_ENGINE; print('api-only startup passed')")
    result = subprocess.run([sys.executable, "-c", command], cwd=Path(app.__file__).parent,
                            env=env, capture_output=True, text=True, timeout=15, check=True)
    assert "api-only startup passed" in result.stdout


@pytest.mark.parametrize(
    ("case_id", "space_id", "spaces_zero_gpu", "install_spaces", "idle_env",
     "want_public", "want_zero_gpu", "want_idle_s", "want_device"),
    [
        ("ordinary-hosted-no-spaces", "example/inkgen", None, False, None, True, False, 0, "cpu"),
        ("ordinary-hosted-with-spaces", "example/inkgen", None, True, "120", True, False, 0, "cpu"),
        ("ordinary-hosted-zero-flag", "example/inkgen", "0", True, None, True, False, 0, "cpu"),
        ("zerogpu-hosted", "example/inkgen", "true", True, None, True, True, 0, "cuda"),
        ("zerogpu-flag-without-spaces", "example/inkgen", "true", False, None, True, False, 0, "cpu"),
        ("local", None, "true", True, None, False, False, 900, "cpu"),
    ],
)
def test_hosted_lifecycle_and_zero_gpu_detection(
        tmp_path, case_id, space_id, spaces_zero_gpu, install_spaces, idle_env,
        want_public, want_zero_gpu, want_idle_s, want_device):
    env = dict(os.environ, INKGEN_FAKE_ENGINE="1", GRADIO_ANALYTICS_ENABLED="False")
    for key in ("SPACE_ID", "SPACES_ZERO_GPU", "ZEROGPU", "INKGEN_IDLE_STOP_S", "PYTHONPATH"):
        env.pop(key, None)
    if space_id is not None:
        env["SPACE_ID"] = space_id
    if spaces_zero_gpu is not None:
        env["SPACES_ZERO_GPU"] = spaces_zero_gpu
    if idle_env is not None:
        env["INKGEN_IDLE_STOP_S"] = idle_env
    if install_spaces:
        (tmp_path / "spaces.py").write_text("def GPU(*_a, **_k):\n    return (lambda f: f)\n")
        env["PYTHONPATH"] = str(tmp_path)
    prelude = "import sys; sys.modules['torch'] = None; "
    if not install_spaces:
        prelude += "sys.modules['spaces'] = None; "
    probe = (
        f"{prelude}"
        "import app, engine; "
        f"assert app.PUBLIC_SERVICE is {want_public!r}, app.PUBLIC_SERVICE; "
        f"assert app.ZERO_GPU is {want_zero_gpu!r}, app.ZERO_GPU; "
        f"assert app.IDLE.timeout_s == {want_idle_s!r}, app.IDLE.timeout_s; "
        f"assert app.IDLE.enabled is {want_idle_s > 0!r}, app.IDLE.enabled; "
        "doc = app.health_document(); "
        f"assert doc['zero_gpu'] is {want_zero_gpu!r}, doc['zero_gpu']; "
        f"assert doc['idle_stop_s'] == {want_idle_s or None!r}, doc['idle_stop_s']; "
        f"assert engine.default_device() == {want_device!r}, engine.default_device(); "
        f"assert engine.Engine(app.SETTINGS, device='cuda' if app.ZERO_GPU else None).device == {want_device!r}; "
        f"assert engine.zero_gpu_active() is {want_zero_gpu!r}, engine.zero_gpu_active()"
    )
    result = subprocess.run([sys.executable, "-c", probe], cwd=Path(app.__file__).parent,
                            env=env, capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, f"{case_id}: {result.stderr}"


def test_fake_engine_zero_disables_stand_in_engine():
    env = dict(os.environ, INKGEN_PROVIDER="openai", INKGEN_FAKE_ENGINE="0", INKGEN_GPU_SECONDS="12",
               GRADIO_ANALYTICS_ENABLED="False")
    env.pop("SPACE_ID", None)
    result = subprocess.run([sys.executable, "-c", "import app; assert app.FAKE_ENGINE is False"],
                            cwd=Path(app.__file__).parent, env=env, capture_output=True, text=True,
                            timeout=15, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("raw", ["", "   "])
def test_blank_gpu_seconds_defaults_to_twelve(raw):
    env = dict(os.environ, INKGEN_PROVIDER="openai", INKGEN_FAKE_ENGINE="1", INKGEN_GPU_SECONDS=raw,
               GRADIO_ANALYTICS_ENABLED="False")
    env.pop("SPACE_ID", None)
    result = subprocess.run([sys.executable, "-c", "import app; assert app.GPU_SECONDS_PER_CALL == 12"],
                            cwd=Path(app.__file__).parent, env=env, capture_output=True, text=True,
                            timeout=15, check=False)
    assert result.returncode == 0, result.stderr


def test_keep_download_does_not_unlink_a_reused_filename(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "DOWNLOADS", tmp_path)
    monkeypatch.setattr(app, "_downloads", [])
    app._keep_download("same.png", b"first", keep=2)
    app._keep_download("other.png", b"second", keep=2)
    reused = Path(app._keep_download("same.png", b"third", keep=2))
    assert reused.is_file() and reused.read_bytes() == b"third"


def test_serve_pins_unpinned_request_to_loaded_revision():
    _png, meta = app.serve(app.normalize_request({"subject": "a moth", "seed": 9}), "198.51.100.30")
    assert meta["model_revision"] == "c" * 40


def test_lazy_engine_resolves_revision_before_checking_pinned_request(monkeypatch):
    """An API-only startup leaves Inkgen unloaded and unpinned until selected."""
    from contracts import GenerationSettings
    from fake_engine import FakeEngine

    resolved = "e" * 40

    class LazyFakeEngine(FakeEngine):
        def pin(self) -> str | None:
            self.settings = self.settings.pinned(resolved)
            return resolved

    lazy = LazyFakeEngine(GenerationSettings(model=app.ENGINE.settings.model, model_revision=None))
    monkeypatch.setattr(app, "ENGINE", lazy)
    monkeypatch.setattr(app, "DEFAULT_PROVIDER", "openai")

    async def scenario():
        async with client() as c:
            ok = await c.post("/api/generate", json={"provider": "inkgen", "subject": "a moth", "seed": 4,
                                                     "model_revision": resolved},
                              headers={"x-forwarded-for": "198.51.100.31"})
            assert ok.status_code == 200, ok.text
            assert ok.json()["model_revision"] == resolved
            bad = await c.post("/api/generate", json={"provider": "inkgen", "subject": "a moth", "seed": 4,
                                                      "model_revision": "f" * 40},
                               headers={"x-forwarded-for": "198.51.100.32"})
            assert bad.status_code == 400 and resolved in bad.json()["error"]

    run(scenario())
    assert len(lazy.calls) == 1


def test_lazy_engine_refuses_mismatched_pinned_request_after_pinning_without_rendering(monkeypatch):
    from contracts import GenerationSettings
    from fake_engine import FakeEngine

    resolved = "e" * 40

    class LazyFakeEngine(FakeEngine):
        def pin(self) -> str | None:
            self.settings = self.settings.pinned(resolved)
            return resolved

    lazy = LazyFakeEngine(GenerationSettings(model=app.ENGINE.settings.model, model_revision=None))
    monkeypatch.setattr(app, "ENGINE", lazy)
    monkeypatch.setattr(app, "DEFAULT_PROVIDER", "openai")

    async def scenario():
        async with client() as c:
            bad = await c.post("/api/generate", json={"provider": "inkgen", "subject": "a moth", "seed": 4,
                                                      "model_revision": "f" * 40},
                               headers={"x-forwarded-for": "198.51.100.33"})
            assert bad.status_code == 400 and resolved in bad.json()["error"]

    run(scenario())
    assert lazy.calls == []


@pytest.mark.parametrize(("token", "upstream", "expected"), [
    pytest.param(["tok"], None, 400, id="non-text-token"),
    pytest.param("  ", None, 400, id="blank-token"),
    pytest.param("tok", httpx.ConnectTimeout("timed out"), 503, id="timeout"),
    pytest.param("tok", httpx.Response(502, json={"success": False}), 503, id="upstream-error"),
    pytest.param("tok", httpx.Response(200, content=b"unavailable"), 503, id="non-json"),
    pytest.param("tok", httpx.Response(200, json=[]), 503, id="non-object"),
    pytest.param("tok", httpx.Response(200, json={}), 503, id="missing-verdict"),
    pytest.param("tok", httpx.Response(200, json={"success": "false"}), 503, id="non-boolean-verdict"),
    pytest.param("tok", httpx.Response(200, json={"success": False}), 403, id="denied"),
    pytest.param("tok", httpx.Response(200, json={"success": True}), 200, id="verified"),
])
def test_turnstile_generate_response(monkeypatch, token, upstream, expected):
    monkeypatch.setattr(app, "TURNSTILE_SECRET", "dummy-secret")

    def verify(request):
        assert upstream is not None, "an invalid token reached Siteverify"
        if isinstance(upstream, Exception):
            raise upstream
        return upstream

    async def scenario():
        async with client() as c:
            client_type = httpx.AsyncClient
            monkeypatch.setattr(app.httpx, "AsyncClient", lambda **kw: client_type(
                transport=httpx.MockTransport(verify), **kw))
            reply = await c.post("/api/generate", json={"subject": "a moth", "turnstile": token},
                                 headers={"x-forwarded-for": "198.51.100.40"})
            assert reply.status_code == expected
            assert reply.headers["access-control-allow-origin"] == "*"
            if expected != 200:
                assert reply.json()["error"]

    run(scenario())


def test_huge_integer_guidance_returns_400_instead_of_overflow_500():
    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api(), raise_app_exceptions=False),
            base_url="http://inkgen.test",
        ) as c:
            body = ('{"subject": "a moth", "guidance": ' + "9" * 400 + "}").encode()
            reply = await c.post("/api/generate", content=body, headers={"Content-Type": "application/json"})
            assert reply.status_code == 400
            assert "guidance" in reply.json()["error"]

    run(scenario())


def test_the_server_offers_klein_where_it_is_set_up_and_draws_with_it(klein_install, monkeypatch):
    assert "klein" not in app.health_document()["providers"]
    with pytest.raises(RequestError, match="not set up"):
        app.prepare_request({"provider": "klein", "subject": "a fox"})
    setup, _ = klein_install()
    monkeypatch.setattr(app, "KLEIN", setup)
    assert app.health_document()["providers"][:2] == ["inkgen", "klein"]
    assert app.provider_controls("klein")[1]["visible"] is False  # no key field

    async def scenario():
        async with client() as c:
            reply = await c.post("/api/generate", json={"provider": "klein", "subject": "a fox", "seed": 3})
            assert reply.status_code == 200, reply.text
            body = reply.json()
            assert body["provider"] == "klein" and body["seed"] == 3 and "source_base64" not in body
            assert base64.b64decode(body["png_base64"]).startswith(b"\x89PNG")

    run(scenario())
    (setup.models / klein.WEIGHTS["vae"]).unlink()
    with pytest.raises(RequestError, match="missing .*flux2-vae.safetensors"):
        app.prepare_request({"provider": "klein", "subject": "a fox"})


def _white_png_base64() -> str:
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_a_klein_edit_redraws_the_picture_on_this_machine(klein_install, monkeypatch):
    setup, record = klein_install()
    monkeypatch.setattr(app, "KLEIN", setup)

    async def scenario():
        async with client() as c:
            reply = await c.post("/api/edit", json={"provider": "klein", "image_base64": _white_png_base64(),
                                                    "instruction": "add a crown"})
            assert reply.status_code == 200, reply.text
            body = reply.json()
            assert body["provider"] == "klein" and body["edit_instruction"] == "add a crown"
            assert body["parent_png_sha256"] == json.loads(record.read_text())["reference_sha256"]
            assert "source_base64" not in body

    run(scenario())


@pytest.mark.parametrize("route, call, payload, ip", [
    ("/api/edit", "edit", {"provider": "gemini", "instruction": "add a crown"}, "198.51.100.71"),
    ("/api/decompose", "decompose", {"provider": "gemini", "inks": [{"id": "black", "role": "outline"}, {"id": "red"}]},
     "198.51.100.72"),
    ("/api/preview-skin", "preview_skin", {"provider": "gemini"}, "198.51.100.73"),
])
def test_edit_decompose_and_skin_preview_reach_their_provider(monkeypatch, route, call, payload, ip):
    """Each used to call admission methods that never existed and answered 500 before reaching Gemini."""
    png = base64.b64decode(_white_png_base64())
    meta = {"schema": "tatbot.inkgen-result/2", "provider": "gemini"}
    result = (providers.DecomposeResult(layers=(("black", png),), metadata=meta) if call == "decompose"
              else providers.RemoteResult(png, png, meta))
    calls = []
    monkeypatch.setattr(providers, call, lambda request, key: calls.append(key) or result)
    image_field = "design_image_base64" if call == "preview_skin" else "image_base64"

    async def scenario():
        async with client() as c:
            reply = await c.post(route, json={**payload, image_field: _white_png_base64()},
                                 headers={"x-provider-key": "test-key", "x-forwarded-for": ip})
            assert reply.status_code == 200, reply.text
            assert reply.json()["provider"] == "gemini"

    run(scenario())
    assert calls == ["test-key"]
