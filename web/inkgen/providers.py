"""Paid image providers: generate, edit, decompose and skin preview.

Keys are arguments, never provenance. The local reproducible batch contract
stays in contracts.py. Cloud results use v2 because pinned revisions and seeds
are not available from every service.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import math
import time
from dataclasses import dataclass

import provider_http as http
from contracts import PRODUCER, PRODUCER_VERSION, RequestError, canonical_digest, normalize_request

MODELS = {
    "fal": ("fal-ai/flux/schnell", "fal-ai/flux-2-pro"),
    "gemini": ("gemini-3.1-flash-image", "gemini-3-pro-image", "gemini-nano-banana-3"),
    "openai": ("gpt-image-2.5-flare", "gpt-image-2.5-sunburst"),
}
TRANSPARENT_MODELS = frozenset({"gemini-nano-banana-3"})
EDIT_MODELS = frozenset({"gemini-nano-banana-3"})
ASPECT_RATIOS = frozenset({"1:1", "3:4", "4:3", "9:16", "16:9"})
EDIT_INSTRUCTION_MAX = 400
LABELS = {"inkgen": "Inkgen — no key", "fal": "fal", "gemini": "Google Gemini", "openai": "OpenAI"}
TIMEOUT_S = 180


@dataclass(frozen=True)
class RemoteRequest:
    provider: str
    model: str
    prompt: str
    seed: int | None
    seed_requested: bool
    transparent: bool = False
    aspect_ratio: str = "1:1"

    def parameters(self) -> dict:
        if self.provider == "fal":
            parameters = {"prompt": self.prompt, "seed": self.seed,
                          "image_size": {"width": 1024, "height": 1024}, "output_format": "png"}
            if self.model == "fal-ai/flux/schnell":
                parameters["num_images"] = 1
            return parameters
        if self.provider == "openai":
            return {"model": self.model, "prompt": self.prompt, "n": 1, "size": "1024x1024",
                    "quality": "medium", "output_format": "png"}
        response_format = {"type": "image", "mime_type": "image/jpeg",
                           "aspect_ratio": self.aspect_ratio, "image_size": "1K"}
        if self.transparent:
            response_format = {"type": "image", "mime_type": "image/png", "background": "transparent",
                               "aspect_ratio": self.aspect_ratio, "image_size": "1K"}
        return {"model": self.model, "input": [{"type": "text", "text": self.prompt}], "store": False,
                "response_format": response_format}

    @property
    def digest(self) -> str:
        return canonical_digest({"provider": self.provider, "model": self.model, "parameters": self.parameters()})


def _validate_aspect_ratio(raw: object, provider: str) -> str:
    ratio = "1:1" if raw is None else raw
    if not isinstance(ratio, str) or ratio not in ASPECT_RATIOS:
        raise RequestError(f"aspect_ratio must be one of {', '.join(sorted(ASPECT_RATIOS))}")
    if ratio != "1:1" and provider != "gemini":
        raise RequestError("non-square aspect_ratio is only supported on provider gemini")
    return ratio


def normalize_remote(payload: dict) -> RemoteRequest:
    provider = payload.get("provider")
    if not isinstance(provider, str) or provider not in MODELS:
        raise RequestError("provider must be inkgen, fal, gemini or openai")
    if set(payload) - {"provider", "model", "subject", "style", "seed", "transparent", "aspect_ratio", "turnstile"}:
        raise RequestError("unsupported cloud generation setting; use subject, style, model, transparent, aspect_ratio and an optional fal seed")
    model_raw = payload.get("model")
    if model_raw is not None and not isinstance(model_raw, str):
        raise RequestError("choose a supported model for this provider")
    model = model_raw or MODELS[provider][0]
    if model not in MODELS[provider]:
        raise RequestError("choose a supported model for this provider")
    if provider != "fal" and payload.get("seed") is not None:
        raise RequestError("this provider does not support a generation seed. Omit the seed field.")
    transparent_raw = payload.get("transparent", False)
    if not isinstance(transparent_raw, bool):
        raise RequestError("transparent must be true or false")
    if transparent_raw and model not in TRANSPARENT_MODELS:
        raise RequestError("transparent background is only supported on gemini-nano-banana-3")
    aspect_ratio = _validate_aspect_ratio(payload.get("aspect_ratio"), provider)
    request = normalize_request({key: payload[key] for key in ("subject", "style", "seed") if key in payload})
    prompt = request.prompt
    if transparent_raw:
        prompt = prompt.replace("isolated on a plain white background", "isolated on a fully transparent background")
    return RemoteRequest(provider, model, prompt, request.seed if provider == "fal" else None,
                         provider == "fal" and request.seed_requested, transparent_raw, aspect_ratio)


@dataclass(frozen=True)
class RemoteResult:
    png: bytes
    original: bytes
    metadata: dict


def _decode(value: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except (ValueError, TypeError, binascii.Error):
        raise http.ProviderError("provider returned invalid image data") from None


def _wait_for_fal(status_url: str, headers: dict[str, str], send) -> None:
    deadline = time.monotonic() + TIMEOUT_S
    while time.monotonic() < deadline:
        timeout = min(30, max(1, deadline - time.monotonic()))
        reply = http.document(send("GET", status_url, headers, timeout=timeout))
        status = reply.get("status")
        if status == "COMPLETED":
            return
        if status not in ("IN_QUEUE", "IN_PROGRESS"):
            raise http.ProviderError("fal did not complete this generation; check its request history")
        time.sleep(0.75)
    raise http.ProviderError("fal timed out; it may still finish and bill this request; check its request history", 504)


def _fal(request: RemoteRequest, key: str, send) -> tuple[bytes, dict]:
    headers = {"Authorization": f"Key {key}"}
    queued = http.document(send("POST", f"https://queue.fal.run/{request.model}", headers, request.parameters()))
    status_url = http.checked_url(queued["status_url"], ("queue.fal.run",))
    response_url = http.checked_url(queued["response_url"], ("queue.fal.run",))
    _wait_for_fal(status_url, headers, send)
    result = http.document(send("GET", response_url, headers))
    image_url = http.checked_url(result["images"][0]["url"], ("fal.media",), subdomains=True)
    return send("GET", image_url, {}), {"seed": result.get("seed")}


def _openai(request: RemoteRequest, key: str, send) -> tuple[bytes, dict]:
    result = http.document(send("POST", "https://api.openai.com/v1/images/generations",
                                {"Authorization": f"Bearer {key}"}, request.parameters()))
    return _decode(result["data"][0]["b64_json"]), {"usage": result.get("usage")}


def _gemini_images(request, key: str, send) -> tuple[list[bytes], dict]:
    result = http.document(send("POST", "https://generativelanguage.googleapis.com/v1beta/interactions",
                                {"x-goog-api-key": key, "Api-Revision": "2026-05-20"}, request.parameters()))
    images = [part for step in result.get("steps", []) if step.get("type") == "model_output"
              for part in step.get("content", []) if part.get("type") == "image" and part.get("data")]
    if not images:
        raise http.ProviderError("Gemini returned no image; the request may have been refused")
    return [_decode(part["data"]) for part in images], {"usage": result.get("usage")}


def _gemini(request, key: str, send) -> tuple[bytes, dict]:
    images, facts = _gemini_images(request, key, send)
    return images[-1], facts


def _image(data: bytes) -> tuple[bytes, str, tuple[int, int]]:
    from PIL import Image, UnidentifiedImageError

    if len(data) > http.MAX_RESPONSE_BYTES:
        raise http.ProviderError("provider image exceeds the size limit")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ("PNG", "JPEG", "WEBP") or image.width * image.height > 4096 * 4096:
                raise http.ProviderError("provider returned an unsupported image format or dimensions")
            media_type = Image.MIME[image.format]
            image.load()
            if image.format == "PNG":
                with Image.open(io.BytesIO(data)) as verified:
                    verified.verify()
                return data, media_type, image.size
            buffer = io.BytesIO()
            image.convert("RGBA" if "A" in image.getbands() else "RGB").save(buffer, format="PNG")
            return buffer.getvalue(), media_type, image.size
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise http.ProviderError("provider returned an unreadable image") from None


def _usage(value: object) -> dict:
    """Only numeric usage counters; never echo arbitrary upstream strings."""
    if not isinstance(value, dict):
        return {}
    names = ("input_tokens", "output_tokens", "total_tokens", "total_input_tokens", "total_output_tokens")
    return {
        name: value[name]
        for name in names
        if type(value.get(name)) in (int, float) and math.isfinite(value[name])
    }


def generate(request: RemoteRequest, key: str, *, send=None) -> RemoteResult:
    started = time.monotonic()
    try:
        original, facts = {"fal": _fal, "openai": _openai, "gemini": _gemini}[request.provider](
            request, key, send or http.request)
        png, media_type, size = _image(original)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        raise http.ProviderError("provider returned an incomplete generation response") from None
    seed = facts.get("seed") if type(facts.get("seed")) is int else None
    metadata = {
        "schema": "tatbot.inkgen-result/2", "provider": request.provider, "model": request.model,
        "model_revision": None, "prompt": request.prompt, "seed": seed, "seed_requested": request.seed_requested,
        "settings": {"model": request.model, "width": size[0], "height": size[1]},
        "parameters": request.parameters(), "request_sha256": request.digest,
        "png_sha256": hashlib.sha256(png).hexdigest(), "source_sha256": hashlib.sha256(original).hexdigest(),
        "source_media_type": media_type, "usage": _usage(facts.get("usage")),
        "seconds": round(time.monotonic() - started, 3), "device": "provider",
        "producer": PRODUCER, "producer_version": PRODUCER_VERSION,
    }
    return RemoteResult(png, original, metadata)


@dataclass(frozen=True)
class EditRequest:
    provider: str
    model: str
    image_png: bytes
    parent_sha256: str
    instruction: str
    transparent: bool = True
    aspect_ratio: str = "1:1"

    def parameters(self) -> dict:
        response_format = {"type": "image", "mime_type": "image/jpeg",
                           "aspect_ratio": self.aspect_ratio, "image_size": "1K"}
        if self.transparent:
            response_format = {"type": "image", "mime_type": "image/png", "background": "transparent",
                               "aspect_ratio": self.aspect_ratio, "image_size": "1K"}
        return {
            "model": self.model,
            "input": [
                {"type": "image", "mime_type": "image/png", "data": base64.b64encode(self.image_png).decode("ascii")},
                {"type": "text", "text": self.instruction},
            ],
            "store": False,
            "response_format": response_format,
        }

    @property
    def digest(self) -> str:
        return canonical_digest({
            "provider": self.provider, "model": self.model,
            "parent_sha256": self.parent_sha256, "instruction": self.instruction,
            "transparent": self.transparent, "aspect_ratio": self.aspect_ratio,
        })


def normalize_edit(payload: dict) -> EditRequest:
    if set(payload) - {"provider", "model", "image_base64", "instruction", "transparent", "aspect_ratio", "turnstile"}:
        raise RequestError("unsupported edit setting; use image_base64, instruction, model, transparent and aspect_ratio")
    provider = payload.get("provider") or "gemini"
    if provider != "gemini":
        raise RequestError("image editing is only supported on provider gemini")
    model = payload.get("model") or "gemini-nano-banana-3"
    if not isinstance(model, str) or model not in EDIT_MODELS:
        raise RequestError("image editing is only supported on gemini-nano-banana-3")
    instruction_raw = payload.get("instruction")
    if not isinstance(instruction_raw, str) or not instruction_raw.strip():
        raise RequestError("instruction must be a nonempty string")
    instruction = " ".join(instruction_raw.split())
    if len(instruction) > EDIT_INSTRUCTION_MAX:
        raise RequestError(f"instruction must be at most {EDIT_INSTRUCTION_MAX} characters")
    transparent = payload.get("transparent", True)
    if not isinstance(transparent, bool):
        raise RequestError("transparent must be true or false")
    aspect_ratio = _validate_aspect_ratio(payload.get("aspect_ratio"), provider)
    png = decode_input_png(payload.get("image_base64"))
    return EditRequest(provider, model, png, hashlib.sha256(png).hexdigest(), instruction, transparent, aspect_ratio)


def edit(request: EditRequest, key: str, *, send=None) -> RemoteResult:
    started = time.monotonic()
    try:
        original, facts = _gemini(request, key, send or http.request)
        png, media_type, size = _image(original)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        raise http.ProviderError("provider returned an incomplete edit response") from None
    metadata = {
        "schema": "tatbot.inkgen-result/2", "provider": request.provider, "model": request.model,
        "model_revision": None, "prompt": request.instruction, "edit_instruction": request.instruction,
        "parent_png_sha256": request.parent_sha256, "seed": None, "seed_requested": False,
        "settings": {"model": request.model, "width": size[0], "height": size[1], "transparent": request.transparent},
        "request_sha256": request.digest,
        "png_sha256": hashlib.sha256(png).hexdigest(), "source_sha256": hashlib.sha256(original).hexdigest(),
        "source_media_type": media_type, "usage": _usage(facts.get("usage")),
        "seconds": round(time.monotonic() - started, 3), "device": "provider",
        "producer": PRODUCER, "producer_version": PRODUCER_VERSION,
    }
    return RemoteResult(png, original, metadata)


@dataclass(frozen=True)
class DecomposeRequest:
    provider: str
    model: str
    image_png: bytes
    parent_sha256: str
    inks: tuple[dict[str, str], ...]

    def prompt(self) -> str:
        items = []
        for idx, ink in enumerate(self.inks, 1):
            label = ink["id"].replace("dynamic_", "").replace("_", " ")
            role = "outlines" if ink.get("role") == "outline" else "colour fills"
            hx = f" ({ink['hex']})" if ink.get("hex") else ""
            items.append(f"({idx}) ONLY the {label} {role}{hx} on a transparent background")
        return (
            f"Decompose this tattoo image into {len(self.inks)} separate full-canvas pixel-registered layers, "
            "keeping every stroke and fill at its EXACT original pixel coordinates and scale "
            "(do not re-center, resize, or crop any layer): " + ", ".join(items) + "."
        )

    def parameters(self) -> dict:
        return {
            "model": self.model,
            "input": [
                {"type": "image", "mime_type": "image/png", "data": base64.b64encode(self.image_png).decode("ascii")},
                {"type": "text", "text": self.prompt()},
            ],
            "store": False,
        }

    @property
    def digest(self) -> str:
        return canonical_digest({
            "provider": self.provider, "model": self.model,
            "parent_sha256": self.parent_sha256, "inks": list(self.inks),
        })


@dataclass(frozen=True)
class DecomposeResult:
    layers: tuple[tuple[str, bytes], ...]
    metadata: dict


def _normalize_ink(item: object) -> dict[str, str]:
    if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
        raise RequestError("each ink descriptor must have a nonempty string id")
    role = item.get("role", "fill")
    if role not in ("outline", "fill"):
        raise RequestError("ink role must be outline or fill")
    hx = item.get("hex", "")
    if not isinstance(hx, str):
        raise RequestError("ink hex must be a string")
    return {"id": item["id"].strip(), "hex": hx.strip(), "role": role}


def decode_input_png(raw_b64: object, field: str = "image_base64") -> bytes:
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise RequestError(f"{field} must be a base64-encoded image")
    try:
        png, _media, _size = _image(base64.b64decode(raw_b64, validate=True))
    except (ValueError, TypeError, binascii.Error, http.ProviderError):
        raise RequestError(f"{field} is not a valid image") from None
    return png


def normalize_decompose(payload: dict) -> DecomposeRequest:
    if set(payload) - {"provider", "model", "image_base64", "inks", "turnstile"}:
        raise RequestError("unsupported decompose setting; use image_base64, inks and model")
    provider = payload.get("provider") or "gemini"
    if provider != "gemini":
        raise RequestError("layer decomposition is only supported on provider gemini")
    model = payload.get("model") or "gemini-nano-banana-3"
    if not isinstance(model, str) or model not in EDIT_MODELS:
        raise RequestError("layer decomposition is only supported on gemini-nano-banana-3")
    raw_inks = payload.get("inks")
    if not isinstance(raw_inks, list) or not (2 <= len(raw_inks) <= 5):
        raise RequestError("inks must be a list of 2 to 5 ink descriptors")
    inks = tuple(_normalize_ink(item) for item in raw_inks)
    png = decode_input_png(payload.get("image_base64"))
    return DecomposeRequest(provider, model, png, hashlib.sha256(png).hexdigest(), inks)


def decompose(request: DecomposeRequest, key: str, *, send=None) -> DecomposeResult:
    started = time.monotonic()
    try:
        raw_layers, facts = _gemini_images(request, key, send or http.request)
        if len(raw_layers) < len(request.inks):
            raise http.ProviderError(f"Gemini returned {len(raw_layers)} layers; expected {len(request.inks)}")
        layers = []
        layer_meta = []
        for ink, raw in zip(request.inks, raw_layers[:len(request.inks)], strict=True):
            png, media_type, size = _image(raw)
            layers.append((ink["id"], png))
            layer_meta.append({
                "ink_id": ink["id"], "role": ink["role"], "hex": ink["hex"],
                "width": size[0], "height": size[1], "media_type": media_type,
                "png_sha256": hashlib.sha256(png).hexdigest(),
            })
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        raise http.ProviderError("provider returned an incomplete decompose response") from None
    metadata = {
        "schema": "tatbot.inkgen-decompose/1", "provider": request.provider, "model": request.model,
        "parent_png_sha256": request.parent_sha256, "request_sha256": request.digest,
        "layers": layer_meta, "usage": _usage(facts.get("usage")),
        "seconds": round(time.monotonic() - started, 3), "device": "provider",
        "producer": PRODUCER, "producer_version": PRODUCER_VERSION,
    }
    return DecomposeResult(tuple(layers), metadata)


PREVIEW_SIZES = frozenset({"1K", "2K"})


@dataclass(frozen=True)
class SkinPreviewRequest:
    provider: str
    model: str
    design_png: bytes
    design_sha256: str
    skin_png: bytes | None
    skin_sha256: str | None
    width_mm: float
    placement: str
    image_size: str = "1K"
    pose_context: str = ""
    soma_render: bool = False

    def prompt(self) -> str:
        cm = round(self.width_mm / 10.0, 1)
        pose_note = f" Studio setup: {self.pose_context}." if self.pose_context else ""
        if self.skin_png is not None and self.soma_render:
            return (
                "Transform the 3D mannequin/SOMA body pose render in the first image into a clean, realistic "
                "tattoo studio photograph of a real human body in the EXACT same resting pose, camera angle, "
                "body side, and support geometry. Apply the exact tattoo design from the second image onto the "
                f"{self.placement} at roughly {cm:g} cm wide, wrapped naturally to the skin curvature with realistic "
                f"tattoo ink, skin pores, and soft even studio daylight.{pose_note} Do not mirror the body or alter "
                "the tattoo artwork's shapes or colours."
            )
        if self.skin_png is not None:
            return (
                f"Place the exact tattoo design from the second image onto the {self.placement} in the first image, "
                f"sized roughly {cm:g} cm wide. Wrap it naturally along the curvature of the skin with realistic "
                f"tattoo ink appearance, subtle skin texture showing through, and matching natural lighting.{pose_note} "
                "Keep the photo background and the tattoo artwork's exact shapes and colours faithful."
            )
        return (
            f"Create a clean, realistic studio photograph of a bare human {self.placement} resting naturally in a "
            f"tattoo studio, with the exact tattoo design from the input image applied to the skin at roughly {cm:g} cm "
            f"wide.{pose_note} Include a clear anatomical landmark (such as the wrist/hand edge, elbow, knee, or "
            "shoulder contour) so left vs. right side and scale are unambiguous. Wrap the tattoo naturally with "
            "realistic ink, subtle skin pores, and soft even daylight, keeping the artwork's shapes and colours faithful."
        )

    def parameters(self) -> dict:
        items = []
        if self.skin_png is not None:
            items.append({"type": "image", "mime_type": "image/png",
                          "data": base64.b64encode(self.skin_png).decode("ascii")})
        items.append({"type": "image", "mime_type": "image/png",
                      "data": base64.b64encode(self.design_png).decode("ascii")})
        items.append({"type": "text", "text": self.prompt()})
        return {
            "model": self.model,
            "input": items,
            "store": False,
            "response_format": {"type": "image", "mime_type": "image/png",
                                "aspect_ratio": "1:1", "image_size": self.image_size},
        }

    @property
    def digest(self) -> str:
        return canonical_digest({
            "provider": self.provider, "model": self.model,
            "design_sha256": self.design_sha256, "skin_sha256": self.skin_sha256,
            "width_mm": self.width_mm, "placement": self.placement, "image_size": self.image_size,
            "pose_context": self.pose_context, "soma_render": self.soma_render,
        })


def _phrase(raw: object, name: str, default: str, limit: int) -> str:
    """Collapsed text, or `default` when it was left blank. A non-string or overlong phrase is refused."""
    if raw is None:
        text = default
    elif not isinstance(raw, str):
        raise RequestError(f"{name} must be text")
    else:
        text = " ".join(raw.split()) or default
    if len(text) > limit:
        raise RequestError(f"{name} must be at most {limit} characters")
    return text


def _validate_width_mm(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not (10 <= float(raw) <= 200):
        raise RequestError("width_mm must be a number between 10 and 200")
    return float(raw)


def _validate_soma_flag(raw: object, has_skin: bool) -> bool:
    if not isinstance(raw, bool):
        raise RequestError("soma_render must be true or false")
    if raw and not has_skin:
        raise RequestError("soma_render=true requires skin_image_base64")
    return raw


def normalize_skin_preview(payload: dict) -> SkinPreviewRequest:
    allowed = {"provider", "model", "design_image_base64", "skin_image_base64",
               "width_mm", "placement", "image_size", "pose_context", "soma_render", "turnstile"}
    if set(payload) - allowed:
        raise RequestError("unsupported preview-skin setting")
    if (payload.get("provider") or "gemini") != "gemini":
        raise RequestError("skin preview is only supported on provider gemini")
    model = payload.get("model") or "gemini-nano-banana-3"
    if not isinstance(model, str) or model not in EDIT_MODELS:
        raise RequestError("skin preview is only supported on gemini-nano-banana-3")
    width_mm = _validate_width_mm(payload.get("width_mm", 60.0))
    placement = _phrase(payload.get("placement"), "placement", "center of the inner forearm", 120)
    pose_context = _phrase(payload.get("pose_context"), "pose_context", "", 240)
    image_size = payload.get("image_size") or "1K"
    if image_size not in PREVIEW_SIZES:
        raise RequestError("image_size must be 1K or 2K")
    design_png = decode_input_png(payload.get("design_image_base64"), "design_image_base64")
    skin_b64 = payload.get("skin_image_base64")
    skin_png = decode_input_png(skin_b64, "skin_image_base64") if skin_b64 is not None else None
    soma_render = _validate_soma_flag(payload.get("soma_render", False), skin_png is not None)
    return SkinPreviewRequest(
        "gemini", model, design_png, hashlib.sha256(design_png).hexdigest(),
        skin_png, hashlib.sha256(skin_png).hexdigest() if skin_png is not None else None,
        width_mm, placement, image_size, pose_context, soma_render,
    )


def preview_skin(request: SkinPreviewRequest, key: str, *, send=None) -> RemoteResult:
    started = time.monotonic()
    try:
        original, facts = _gemini(request, key, send or http.request)
        png, media_type, size = _image(original)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        raise http.ProviderError("provider returned an incomplete skin preview response") from None
    metadata = {
        "schema": "tatbot.inkgen-preview-skin/1", "advisory_only": True,
        "provider": request.provider, "model": request.model,
        "design_png_sha256": request.design_sha256, "skin_png_sha256": request.skin_sha256,
        "width_mm": request.width_mm, "placement": request.placement,
        "settings": {"model": request.model, "width": size[0], "height": size[1], "image_size": request.image_size},
        "request_sha256": request.digest,
        "png_sha256": hashlib.sha256(png).hexdigest(), "source_sha256": hashlib.sha256(original).hexdigest(),
        "source_media_type": media_type, "usage": _usage(facts.get("usage")),
        "seconds": round(time.monotonic() - started, 3), "device": "provider",
        "producer": PRODUCER, "producer_version": PRODUCER_VERSION,
    }
    return RemoteResult(png, original, metadata)
