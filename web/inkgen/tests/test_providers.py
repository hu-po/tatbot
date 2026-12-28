"""Exercise provider wire formats, result bytes and error redaction without paid calls."""
import base64
import http.client
import io
import json
import urllib.error

import provider_http
import providers
import pytest
from contracts import RequestError
from fake_engine import png_bytes

PNG = png_bytes(16, 16, lambda x, y: x == y)
ENCODED = base64.b64encode(PNG).decode()
KEY = "dummy-visitor-credential"


def encoded(document):
    return json.dumps(document).encode()


@pytest.mark.parametrize("provider", ["gemini", "openai"])
def test_cloud_request_has_no_invented_seed_or_diffusion_settings(provider):
    request = providers.normalize_remote({"provider": provider, "subject": "a moth"})
    assert request.seed is None and not request.seed_requested
    assert "steps" not in request.parameters() and "guidance" not in request.parameters()
    with pytest.raises(RequestError, match="does not support"):
        providers.normalize_remote({"provider": provider, "subject": "a moth", "seed": 0})


def test_flux_pro_uses_its_own_supported_parameter_set():
    request = providers.normalize_remote({"provider": "fal", "model": "fal-ai/flux-2-pro", "subject": "a moth"})
    assert "num_images" not in request.parameters()
    assert request.parameters()["output_format"] == "png"


@pytest.mark.parametrize("extra", [{"model": "unreviewed/model"}, {"api_key": KEY}, {"guidance": 9}])
def test_unknown_models_and_unsupported_settings_are_refused(extra):
    with pytest.raises(RequestError) as error:
        providers.normalize_remote({"provider": "fal", "subject": "a moth", **extra})
    assert KEY not in str(error.value)


def test_openai_wire_format_original_bytes_and_metadata():
    pytest.importorskip("PIL")
    calls = []

    def send(method, url, headers, payload=None, **kwargs):
        calls.append((method, url, headers, payload))
        return encoded({"data": [{"b64_json": ENCODED}], "usage": {"input_tokens": 4, "output_tokens": 8, "extra": KEY}})

    request = providers.normalize_remote({"provider": "openai", "subject": "a moth"})
    result = providers.generate(request, KEY, send=send)
    method, url, headers, payload = calls[0]
    assert method == "POST" and url == "https://api.openai.com/v1/images/generations"
    assert headers == {"Authorization": f"Bearer {KEY}"}
    assert payload["model"] == "gpt-image-2.5-flare" and payload["n"] == 1
    assert payload["quality"] == "medium" and "seed" not in payload
    assert result.png == result.original == PNG
    assert result.metadata["seed"] is None and result.metadata["model_revision"] is None
    assert result.metadata["schema"] == "tatbot.inkgen-result/2"
    assert result.metadata["usage"] == {"input_tokens": 4, "output_tokens": 8}
    assert KEY not in json.dumps(result.metadata)
    assert result.metadata["settings"]["width"] == 16


def test_gemini_interactions_wire_format_and_image_extraction():
    pytest.importorskip("PIL")

    def send(method, url, headers, payload=None, **kwargs):
        assert method == "POST" and url.endswith("/v1beta/interactions")
        assert headers == {"x-goog-api-key": KEY, "Api-Revision": "2026-05-20"}
        assert payload["store"] is False
        assert payload["response_format"]["mime_type"] == "image/jpeg"
        assert payload["input"][0]["type"] == "text"
        return encoded({"steps": [{"type": "model_output", "content": [
            {"type": "text", "text": "Image"}, {"type": "image", "mime_type": "image/png", "data": ENCODED}]}]})

    result = providers.generate(providers.normalize_remote({"provider": "gemini", "subject": "a rose"}), KEY, send=send)
    assert result.png == PNG and result.metadata["model"] == "gemini-3.1-flash-image"


def test_gemini_nano_banana_3_uses_interactions_wire_format():
    pytest.importorskip("PIL")
    seen = []

    def send(method, url, headers, payload=None, **kwargs):
        seen.append(payload)
        return encoded({"steps": [{"type": "model_output", "content": [
            {"type": "image", "mime_type": "image/png", "data": ENCODED}]}]})

    request = providers.normalize_remote({"provider": "gemini", "model": "gemini-nano-banana-3", "subject": "a rose"})
    result = providers.generate(request, KEY, send=send)
    assert seen[0]["model"] == "gemini-nano-banana-3"
    assert result.png == PNG and result.metadata["model"] == "gemini-nano-banana-3"


def test_gemini_nano_banana_3_transparent_wire_format_and_gating():
    pytest.importorskip("PIL")
    seen = []

    def send(method, url, headers, payload=None, **kwargs):
        seen.append(payload)
        return encoded({"steps": [{"type": "model_output", "content": [
            {"type": "image", "mime_type": "image/png", "data": ENCODED}]}]})

    request = providers.normalize_remote({
        "provider": "gemini", "model": "gemini-nano-banana-3", "subject": "a rose", "transparent": True,
    })
    assert request.transparent is True
    assert "fully transparent background" in request.prompt
    assert "plain white background" not in request.prompt
    providers.generate(request, KEY, send=send)
    assert seen[0]["response_format"] == {
        "type": "image", "mime_type": "image/png", "background": "transparent",
        "aspect_ratio": "1:1", "image_size": "1K",
    }
    with pytest.raises(RequestError, match="gemini-nano-banana-3"):
        providers.normalize_remote({"provider": "gemini", "model": "gemini-3.1-flash-image", "subject": "a rose", "transparent": True})
    with pytest.raises(RequestError, match="transparent must be true or false"):
        providers.normalize_remote({"provider": "gemini", "model": "gemini-nano-banana-3", "subject": "a rose", "transparent": "yes"})
    req_ar = providers.normalize_remote({
        "provider": "gemini", "model": "gemini-nano-banana-3", "subject": "a rose", "aspect_ratio": "3:4",
    })
    assert req_ar.parameters()["response_format"]["aspect_ratio"] == "3:4"
    with pytest.raises(RequestError, match="only supported on provider gemini"):
        providers.normalize_remote({"provider": "openai", "subject": "a rose", "aspect_ratio": "3:4"})


def test_gemini_nano_banana_3_edit_wire_format_and_validation():
    pytest.importorskip("PIL")
    seen = []

    def send(method, url, headers, payload=None, **kwargs):
        seen.append(payload)
        return encoded({"steps": [{"type": "model_output", "content": [
            {"type": "image", "mime_type": "image/png", "data": ENCODED}]}]})

    request = providers.normalize_edit({
        "image_base64": ENCODED, "instruction": "swap the rose for a lightning bolt", "transparent": True,
    })
    result = providers.edit(request, KEY, send=send)
    assert seen[0]["model"] == "gemini-nano-banana-3"
    assert seen[0]["input"][0]["type"] == "image"
    assert seen[0]["input"][1] == {"type": "text", "text": "swap the rose for a lightning bolt"}
    assert seen[0]["response_format"]["background"] == "transparent"
    assert result.metadata["parent_png_sha256"] == request.parent_sha256
    assert result.metadata["edit_instruction"] == "swap the rose for a lightning bolt"
    with pytest.raises(RequestError, match="gemini-nano-banana-3"):
        providers.normalize_edit({"image_base64": ENCODED, "instruction": "tweak", "model": "gemini-3.1-flash-image"})
    with pytest.raises(RequestError, match="instruction"):
        providers.normalize_edit({"image_base64": ENCODED, "instruction": "   "})
    with pytest.raises(RequestError, match="valid image"):
        providers.normalize_edit({"image_base64": "not-base64!!!", "instruction": "tweak"})


def test_gemini_nano_banana_3_decompose_wire_format_and_validation():
    pytest.importorskip("PIL")
    seen = []

    def send(method, url, headers, payload=None, **kwargs):
        seen.append(payload)
        return encoded({"steps": [{"type": "model_output", "content": [
            {"type": "image", "mime_type": "image/png", "data": ENCODED},
            {"type": "image", "mime_type": "image/png", "data": ENCODED},
        ]}]})

    request = providers.normalize_decompose({
        "image_base64": ENCODED,
        "inks": [
            {"id": "dynamic_black", "hex": "#0C0C0E", "role": "outline"},
            {"id": "dynamic_fire_red", "hex": "#E02620", "role": "fill"},
        ],
    })
    result = providers.decompose(request, KEY, send=send)
    assert seen[0]["model"] == "gemini-nano-banana-3"
    assert "response_format" not in seen[0]
    assert "#0C0C0E" in seen[0]["input"][1]["text"]
    assert "#E02620" in seen[0]["input"][1]["text"]
    assert [ink_id for ink_id, _ in result.layers] == ["dynamic_black", "dynamic_fire_red"]
    assert result.metadata["schema"] == "tatbot.inkgen-decompose/1"
    with pytest.raises(RequestError, match="2 to 5"):
        providers.normalize_decompose({"image_base64": ENCODED, "inks": [{"id": "dynamic_black"}]})


def test_gemini_nano_banana_3_preview_skin_wire_format():
    pytest.importorskip("PIL")
    seen = []

    def send(method, url, headers, payload=None, **kwargs):
        seen.append(payload)
        return encoded({"steps": [{"type": "model_output", "content": [
            {"type": "image", "mime_type": "image/png", "data": ENCODED}]}]})

    req1 = providers.normalize_skin_preview({"design_image_base64": ENCODED, "width_mm": 50})
    res1 = providers.preview_skin(req1, KEY, send=send)
    assert len(seen[0]["input"]) == 2 and res1.metadata["advisory_only"] is True
    assert res1.metadata["skin_png_sha256"] is None

    req2 = providers.normalize_skin_preview({
        "design_image_base64": ENCODED, "skin_image_base64": ENCODED,
        "width_mm": 60, "placement": "outer shoulder", "image_size": "2K",
    })
    res2 = providers.preview_skin(req2, KEY, send=send)
    assert len(seen[1]["input"]) == 3
    assert seen[1]["response_format"]["image_size"] == "2K"
    assert res2.metadata["skin_png_sha256"] == req2.skin_sha256
    with pytest.raises(RequestError, match="1K or 2K"):
        providers.normalize_skin_preview({"design_image_base64": ENCODED, "image_size": "8K"})
    req3 = providers.normalize_skin_preview({
        "design_image_base64": ENCODED, "skin_image_base64": ENCODED,
        "pose_context": "site Forearm Inner (R), resting pose 'seated upright arm table'",
        "soma_render": True,
    })
    assert "3D mannequin/SOMA" in req3.prompt()
    assert "seated upright arm table" in req3.prompt()
    with pytest.raises(RequestError, match="requires skin_image_base64"):
        providers.normalize_skin_preview({"design_image_base64": ENCODED, "soma_render": True})
    blank = providers.normalize_skin_preview({
        "design_image_base64": ENCODED, "skin_image_base64": ENCODED, "placement": "   ",
    })
    assert blank.placement == "center of the inner forearm"
    assert "onto the center of the inner forearm in the first image" in blank.prompt()
    for bad in ({"placement": ["inner forearm"]}, {"pose_context": {"pose": "seated"}}):
        with pytest.raises(RequestError):
            providers.normalize_skin_preview({"design_image_base64": ENCODED, **bad})
    with pytest.raises(RequestError, match="placement"):
        providers.normalize_skin_preview({"design_image_base64": ENCODED, "placement": "x" * 121})
    with pytest.raises(RequestError, match="pose_context"):
        providers.normalize_skin_preview({"design_image_base64": ENCODED, "pose_context": "y" * 241})


def test_fal_queue_and_download_never_forward_credentials_to_image_host(monkeypatch):
    pytest.importorskip("PIL")
    calls = []
    monkeypatch.setattr(providers.time, "sleep", lambda seconds: None)

    def send(method, url, headers, payload=None, **kwargs):
        calls.append((method, url, headers, payload))
        if method == "POST":
            assert payload["seed"] == 0 and payload["num_images"] == 1
            return encoded({"status_url": "https://queue.fal.run/requests/one/status",
                            "response_url": "https://queue.fal.run/requests/one"})
        if url.endswith("/status"):
            return encoded({"status": "IN_QUEUE" if len(calls) == 2 else "COMPLETED"})
        if "queue.fal.run" in url:
            return encoded({"images": [{"url": "https://v3.fal.media/output.png"}], "seed": 0})
        assert headers == {}
        return PNG

    result = providers.generate(providers.normalize_remote({"provider": "fal", "subject": "a rose", "seed": 0}), KEY, send=send)
    assert len(calls) == 5 and result.metadata["seed"] == 0
    assert result.metadata["seed_requested"] is True
    assert KEY not in json.dumps(result.metadata)


@pytest.mark.parametrize("url", ["http://queue.fal.run/a", "https://attacker.test/a", "https://queue.fal.run:8443/a",
                                  "https://queue.fal.run:0/a", "https://queue.fal.run:bad/a",
                                  "https://key@queue.fal.run/a", "https://@queue.fal.run/a",
                                  "https://queue.fal.run.attacker.test/a", "https://queue.fal.run/a\r\nX: 1",
                                  "https://queue.fal.run/\u2603.png", "https://queue.fal.run/a\x85b.png"])
def test_provider_urls_are_restricted(url):
    with pytest.raises(provider_http.ProviderError):
        provider_http.checked_url(url, ("queue.fal.run",))


@pytest.mark.parametrize("host", [".fal.media", "cdn..fal.media"])
def test_empty_subdomain_label_is_refused(host):
    with pytest.raises(provider_http.ProviderError):
        provider_http.checked_url(f"https://{host}/output.png", ("fal.media",), subdomains=True)


@pytest.mark.parametrize("host", [
    "127.0.0.1%00.fal.media",
    "evil.com%00.fal.media",
    "evil.com%2f.fal.media",
    "evil.com%23.fal.media",
])
def test_encoded_host_bytes_do_not_inherit_the_allowed_suffix(host):
    """The undecoded host ends with `.fal.media`, so the suffix check used to allow it.

    A `%00` in that host is a different machine: the resolver stops at the null and
    reads `127.0.0.1` or `evil.com`, not a host under fal.media.
    """
    with pytest.raises(provider_http.ProviderError):
        provider_http.checked_url(f"https://{host}/output.png", ("fal.media",), subdomains=True)


def test_incomplete_upstream_read_is_reported_as_provider_error(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, _limit):
            raise http.client.IncompleteRead(b"partial-secret", expected=64)

    class Opener:
        def open(self, request, timeout):
            return Response()

    monkeypatch.setattr(provider_http.urllib.request, "build_opener", lambda *args: Opener())
    with pytest.raises(provider_http.ProviderError) as error:
        provider_http.request("GET", "https://v3.fal.media/output.png", {})
    assert error.value.status == 504
    assert "partial-secret" not in str(error.value)


@pytest.mark.parametrize("payload", [
    {"provider": ["openai"], "subject": "a moth"},
    {"provider": "openai", "subject": "a moth", "model": False},
    {"provider": "openai", "subject": "a moth", "model": []},
])
def test_non_text_provider_or_model_is_refused_as_request_error(payload):
    with pytest.raises(RequestError):
        providers.normalize_remote(payload)


@pytest.mark.parametrize("status", [401, 402, 429])
def test_upstream_errors_are_sanitized_and_paid_posts_are_not_retried(monkeypatch, status):
    calls = []

    class Opener:
        def open(self, request, timeout):
            calls.append(request)
            raise urllib.error.HTTPError(request.full_url, status, KEY, {}, io.BytesIO(KEY.encode()))

    monkeypatch.setattr(provider_http.urllib.request, "build_opener", lambda *args: Opener())
    with pytest.raises(provider_http.ProviderError) as error:
        provider_http.request("POST", "https://api.openai.com/v1/images/generations", {"Authorization": KEY}, {})
    assert len(calls) == 1 and error.value.status == status
    assert KEY not in str(error.value)
    if status == 402:
        assert "credit balance" in str(error.value) and "payment status" in str(error.value)


def test_text_only_or_malformed_cloud_response_is_an_explicit_failure():
    request = providers.normalize_remote({"provider": "gemini", "subject": "a rose"})
    with pytest.raises(provider_http.ProviderError, match="no image"):
        providers.generate(request, KEY, send=lambda *args: encoded({"steps": []}))
    request = providers.normalize_remote({"provider": "openai", "subject": "a rose"})
    with pytest.raises(provider_http.ProviderError, match="incomplete"):
        providers.generate(request, KEY, send=lambda *args: encoded({"error": KEY}))


def test_original_jpeg_is_retained_when_png_preview_is_created():
    image = pytest.importorskip("PIL.Image")
    buffer = io.BytesIO()
    image.new("RGB", (24, 16), "white").save(buffer, format="JPEG")
    original = buffer.getvalue()
    request = providers.normalize_remote({"provider": "openai", "subject": "a rose"})
    result = providers.generate(request, KEY, send=lambda *args: encoded({"data": [{"b64_json": base64.b64encode(original).decode()}]}))
    assert result.original == original and result.png.startswith(b"\x89PNG")
    assert result.metadata["source_media_type"] == "image/jpeg"
    assert result.metadata["source_sha256"] != result.metadata["png_sha256"]


def test_preview_preserves_transparent_negative_space():
    image = pytest.importorskip("PIL.Image")
    buffer = io.BytesIO()
    image.new("RGBA", (16, 16), (0, 0, 0, 0)).save(buffer, format="WEBP", lossless=True)
    png, _, _ = providers._image(buffer.getvalue())
    with image.open(io.BytesIO(png)) as decoded:
        assert decoded.mode == "RGBA" and decoded.getpixel((0, 0))[3] == 0


@pytest.mark.parametrize("corrupt", [
    pytest.param(lambda data: data[:-12], id="missing-iend"),
    pytest.param(lambda data: data[:-20], id="truncated-idat"),
    pytest.param(lambda data: data[:-13] + bytes([data[-13] ^ 0xFF]) + data[-12:], id="bad-idat-crc"),
])
def test_truncated_or_corrupt_crc_png_is_refused(corrupt):
    image = pytest.importorskip("PIL.Image")
    buffer = io.BytesIO()
    image.new("RGB", (64, 64), (12, 34, 56)).save(buffer, format="PNG")
    with pytest.raises(provider_http.ProviderError, match="unreadable image"):
        providers._image(corrupt(buffer.getvalue()))


def test_upstream_http_error_closes_response_body(monkeypatch):
    body = io.BytesIO(b"upstream detail")

    class Opener:
        def open(self, request, timeout):
            raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, body)

    monkeypatch.setattr(provider_http.urllib.request, "build_opener", lambda *args: Opener())
    with pytest.raises(provider_http.ProviderError) as error:
        provider_http.request("POST", "https://api.openai.com/v1/images/generations", {}, {})
    assert error.value.status == 401
    assert body.closed


def test_usage_drops_non_finite_counters_so_metadata_stays_json_compliant():
    pytest.importorskip("PIL")
    raw = (
        '{"data": [{"b64_json": "' + ENCODED + '"}], '
        '"usage": {"input_tokens": 4, "output_tokens": NaN, "total_tokens": Infinity}}'
    ).encode()
    request = providers.normalize_remote({"provider": "openai", "subject": "a moth"})
    result = providers.generate(request, KEY, send=lambda *args, **kwargs: raw)
    assert result.metadata["usage"] == {"input_tokens": 4}
    json.dumps(result.metadata, allow_nan=False)
