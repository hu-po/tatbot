"""FLUX.2 [klein] 4B on this machine, through stable-diffusion.cpp's `sd-cli`: provider `klein`.

No key and no network. Each request starts `sd-cli`, which loads the 4-bit model, its text encoder and the
VAE, draws one picture and exits. So the weights take memory only while a picture is drawn, which lets the
generator share a machine with a resident language model. klein also edits: given a picture as its reference
and an instruction, it redraws the picture with that change.

`INKGEN_KLEIN_CLI` names the `sd-cli` binary and `INKGEN_KLEIN_MODELS` the directory holding the three files
below. Without both, the provider is absent from this server. Results use the cloud providers' v2 schema:
the seed is honoured, but there is no Hub revision to pin.
"""
from __future__ import annotations

import hashlib
import subprocess
import tempfile
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

from contracts import (
    PRODUCER,
    PRODUCER_VERSION,
    RequestError,
    canonical_digest,
    normalize_request,
    normalize_seed,
)
from provider_http import ProviderError
from providers import EDIT_INSTRUCTION_MAX, decode_input_png

PROVIDER = "klein"
LABEL = "FLUX.2 klein — no key, this machine"
MODEL = "flux-2-klein-4b"
# FLUX.2 [klein] 4B at 4 bits, its Qwen3-4B text encoder at 4 bits and the FLUX.2 VAE, all Apache-2.0.
WEIGHTS = {
    "diffusion_model": "flux-2-klein-4b-Q4_0.gguf",
    "text_encoder": "Qwen3-4B-Q4_K_M.gguf",
    "vae": "flux2-vae.safetensors",
}
# The distilled model's schedule: four Euler steps without classifier-free guidance.
STEPS = 4
CFG_SCALE = 1.0
SAMPLER = "euler"
# Width and height per aspect ratio, multiples of 64 near a megapixel.
SIZES = {"1:1": (1024, 1024), "3:4": (896, 1152), "4:3": (1152, 896), "9:16": (768, 1344), "16:9": (1344, 768)}
TIMEOUT_S = 300
# klein draws the subject small in the frame unless asked: across the station's ten bench subjects its drawing
# spanned a median 0.60 of the frame (Gemini 0.72), so a design came out smaller than its stated size.
# With this phrase the same ten spanned a median 0.80 and traced at Gemini's line density.
FRAMING = "one large design filling most of the frame, "


def _settings(aspect_ratio: str, seed: int) -> dict:
    width, height = SIZES[aspect_ratio]
    return {"seed": seed, "width": width, "height": height,
            "steps": STEPS, "cfg_scale": CFG_SCALE, "sampling_method": SAMPLER}


def _aspect_ratio(payload: dict) -> str:
    aspect_ratio = payload.get("aspect_ratio") or "1:1"
    if aspect_ratio not in SIZES:
        raise RequestError(f"aspect_ratio must be one of {', '.join(sorted(SIZES))}")
    return aspect_ratio


def _check_fields(payload: dict, allowed: set[str]) -> None:
    extra = set(payload) - allowed - {"provider", "model", "turnstile"}
    if extra:
        raise RequestError(f"provider {PROVIDER} takes {', '.join(sorted(allowed))}, not {', '.join(sorted(extra))}")
    if payload.get("model") not in (None, MODEL):
        raise RequestError(f"provider {PROVIDER} draws with {MODEL}")


@dataclass(frozen=True)
class KleinRequest:
    """A new picture from words."""

    prompt: str
    seed: int
    seed_requested: bool
    aspect_ratio: str = "1:1"

    def parameters(self) -> dict:
        return {"prompt": self.prompt, **_settings(self.aspect_ratio, self.seed)}

    @property
    def digest(self) -> str:
        return canonical_digest({"provider": PROVIDER, "model": MODEL, "parameters": self.parameters()})


@dataclass(frozen=True)
class KleinEdit:
    """A picture redrawn with one change, the picture itself the reference."""

    instruction: str
    image_png: bytes
    parent_sha256: str
    seed: int
    seed_requested: bool
    aspect_ratio: str = "1:1"

    def parameters(self) -> dict:
        return {"instruction": self.instruction, "parent_png_sha256": self.parent_sha256,
                **_settings(self.aspect_ratio, self.seed)}

    @property
    def digest(self) -> str:
        return canonical_digest({"provider": PROVIDER, "model": MODEL, "parameters": self.parameters()})


def normalize(payload: dict) -> KleinRequest:
    """A caller's JSON to a klein request, refusing settings this model does not take."""
    _check_fields(payload, {"subject", "style", "seed", "aspect_ratio"})
    aspect_ratio = _aspect_ratio(payload)
    request = normalize_request({key: payload[key] for key in ("subject", "style", "seed") if key in payload})
    prompt = request.prompt.replace("isolated on a plain white background", FRAMING + "isolated on a plain white background")
    return KleinRequest(prompt, request.seed, request.seed_requested, aspect_ratio)


def normalize_edit(payload: dict) -> KleinEdit:
    """A caller's JSON to a klein edit: the picture as base64, the instruction, and optionally a seed."""
    _check_fields(payload, {"image_base64", "instruction", "seed", "aspect_ratio"})
    raw = payload.get("instruction")
    if not isinstance(raw, str) or not raw.strip():
        raise RequestError("instruction must be a nonempty string")
    instruction = " ".join(raw.split())
    if len(instruction) > EDIT_INSTRUCTION_MAX:
        raise RequestError(f"instruction must be at most {EDIT_INSTRUCTION_MAX} characters")
    aspect_ratio = _aspect_ratio(payload)
    png = decode_input_png(payload.get("image_base64"))
    seed_raw = payload.get("seed")
    seed_requested = seed_raw is not None and str(seed_raw).strip() != ""
    return KleinEdit(instruction, png, hashlib.sha256(png).hexdigest(), normalize_seed(seed_raw),
                     seed_requested, aspect_ratio)


@dataclass(frozen=True)
class Klein:
    """The `sd-cli` binary and the directory with the model's three files."""

    cli: Path
    models: Path

    @classmethod
    def from_env(cls, env: dict[str, str]) -> Klein | None:
        cli = (env.get("INKGEN_KLEIN_CLI") or "").strip()
        models = (env.get("INKGEN_KLEIN_MODELS") or "").strip()
        return cls(Path(cli).expanduser(), Path(models).expanduser()) if cli and models else None

    def missing(self) -> list[str]:
        """The files this machine lacks, by path; empty when it can draw."""
        wanted = [self.cli, *(self.models / name for name in WEIGHTS.values())]
        return [str(path) for path in wanted if not path.is_file()]

    def command(self, prompt: str, settings: dict, out: Path, reference: Path | None = None) -> list[str]:
        return [str(self.cli),
                "--diffusion-model", str(self.models / WEIGHTS["diffusion_model"]),
                "--llm", str(self.models / WEIGHTS["text_encoder"]),
                "--vae", str(self.models / WEIGHTS["vae"]),
                *(["-r", str(reference)] if reference is not None else []),
                "-p", prompt, "--seed", str(settings["seed"]),
                "-W", str(settings["width"]), "-H", str(settings["height"]),
                "--steps", str(STEPS), "--cfg-scale", str(CFG_SCALE), "--sampling-method", SAMPLER,
                "-o", str(out)]

    def generate(self, request: KleinRequest) -> tuple[bytes, dict]:
        """One new picture as PNG bytes and its v2 result document."""
        started = time.monotonic()
        png = self._draw(request.prompt, request.parameters())
        return png, _result(png, request, started, prompt=request.prompt)

    def edit(self, request: KleinEdit) -> tuple[bytes, dict]:
        """The edited picture as PNG bytes and its v2 result document."""
        started = time.monotonic()
        png = self._draw(request.instruction, request.parameters(), reference=request.image_png)
        return png, _result(png, request, started, prompt=request.instruction,
                            edit_instruction=request.instruction, parent_png_sha256=request.parent_sha256)

    def _draw(self, prompt: str, settings: dict, reference: bytes | None = None) -> bytes:
        with tempfile.TemporaryDirectory(prefix="inkgen-klein-") as scratch:
            out = Path(scratch) / "picture.png"
            reference_file = None
            if reference is not None:
                reference_file = Path(scratch) / "reference.png"
                reference_file.write_bytes(reference)
            try:
                # sd-cli writes its log as bytes; those bytes are not required to be UTF-8.
                done = subprocess.run(self.command(prompt, settings, out, reference_file),
                                      capture_output=True, text=True, encoding="utf-8", errors="replace",
                                      timeout=TIMEOUT_S)
            except subprocess.TimeoutExpired:
                raise ProviderError(f"{PROVIDER} did not finish a picture within {TIMEOUT_S} s") from None
            if done.returncode or not out.is_file():
                tail = " ".join((done.stderr or done.stdout).strip().splitlines()[-3:])
                raise ProviderError(f"{PROVIDER} failed (exit {done.returncode}): {tail[:300]}")
            return out.read_bytes()


def _result(png: bytes, request: KleinRequest | KleinEdit, started: float, **prompt_fields: str) -> dict:
    width, height = _png_size(png)
    return {
        "schema": "tatbot.inkgen-result/2", "provider": PROVIDER, "model": MODEL, "model_revision": None,
        **prompt_fields, "seed": request.seed, "seed_requested": request.seed_requested,
        "settings": {"model": MODEL, "width": width, "height": height, "weights": dict(WEIGHTS)},
        "parameters": request.parameters(), "request_sha256": request.digest,
        "png_sha256": hashlib.sha256(png).hexdigest(), "usage": {},
        "seconds": round(time.monotonic() - started, 3), "device": "local",
        "producer": PRODUCER, "producer_version": PRODUCER_VERSION,
    }


def _idat_inflates(idat: bytes) -> bool:
    try:
        zlib.decompress(idat)
    except zlib.error:
        return False
    return True


def _png_size(png: bytes) -> tuple[int, int]:
    """Width and height of a complete PNG. A header that merely says IHDR is not one."""
    pos = 8
    width = height = None
    idat = bytearray()
    if len(png) >= 33 and png[:8] == b"\x89PNG\r\n\x1a\n":
        while pos + 12 <= len(png):
            length = int.from_bytes(png[pos:pos + 4], "big")
            end = pos + 12 + length
            if end > len(png):
                break
            kind = png[pos + 4:pos + 8]
            payload = png[pos + 8:pos + 8 + length]
            crc = int.from_bytes(png[end - 4:end], "big")
            if zlib.crc32(kind + payload) & 0xFFFFFFFF != crc:
                break
            if width is None:
                if kind != b"IHDR" or length != 13:
                    break
                width = int.from_bytes(payload[0:4], "big")
                height = int.from_bytes(payload[4:8], "big")
                if width < 1 or height < 1:
                    break
            elif kind == b"IDAT":
                idat.extend(payload)
            elif kind == b"IEND" and idat and _idat_inflates(idat):
                return width, height
            pos = end
    raise ProviderError(f"{PROVIDER} wrote something other than a PNG")
