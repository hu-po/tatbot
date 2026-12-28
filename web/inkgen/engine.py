"""The model, and nothing else.

No Gradio, no FastAPI, no fleet routing, no quota policy, no simulator: those
belong to whoever is serving. This module owns one thing — the lifecycle of a
diffusion pipeline and one image per normalized request — so the Space, a local
worker and a batch job all draw the same picture from the same words.

Importing it loads no weights and touches no CUDA. `Engine.load()` is the only
step that does, and it is explicit because on ZeroGPU *when* the model is placed
on the device is part of the platform's contract, not an implementation detail.
"""
from __future__ import annotations

import hashlib
import io
import os
import threading
import time

from contracts import (
    GenerationRequest,
    GenerationSettings,
    RequestError,
    result_document,
)

__all__ = ["Engine", "EngineError", "check_request", "default_device", "hub_offline", "png_result",
           "resolve_revision", "zero_gpu_active"]

_OFFLINE_TRUE = frozenset({"1", "t", "true", "yes"})


class EngineError(RuntimeError):
    """The model could not be loaded or could not draw."""


def hub_offline(env: dict[str, str] | os._Environ | None = None) -> bool:
    """True when this process must not call Hugging Face Hub.

    `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and `TATBOT_STATION_OFFLINE` each
    count when set to 1/t/true/yes. The station launcher sets the first and last
    so a kiosk start never downloads weights at runtime.
    """
    environment = os.environ if env is None else env
    return any((environment.get(key) or "").strip().lower() in _OFFLINE_TRUE
               for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TATBOT_STATION_OFFLINE"))


def png_result(image, request: GenerationRequest, *, started: float, device: str) -> tuple[bytes, dict]:
    """Encode the rendered image and report the digest of the returned bytes."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    png = buffer.getvalue()
    meta = result_document(request, png_sha256=hashlib.sha256(png).hexdigest(),
                           seconds=time.time() - started, device=device)
    return png, meta


def check_request(loaded: GenerationSettings, request: GenerationRequest) -> None:
    """Refuse a request this engine cannot truthfully produce.

    A caller may name a model and a revision; the engine draws with the
    weights it has. Labelling the output as produced by something else would
    be a lie in every sidecar downstream, so a different model, or a pinned
    revision that differs from — or cannot be confirmed against — the loaded
    one, is refused before any GPU time is spent. Switching models is a
    deliberate restart with INKGEN_MODEL, never a per-request surprise.
    """
    wanted = request.settings
    if wanted.model != loaded.model:
        raise RequestError(f"this generator serves {loaded.model!r}, not {wanted.model!r}; "
                           "start one with INKGEN_MODEL set to that model")
    if wanted.model_revision and wanted.model_revision != loaded.model_revision:
        if loaded.model_revision is None:
            raise RequestError(f"this generator could not resolve the revision of {loaded.model!r}, so it "
                               f"cannot confirm the requested revision {wanted.model_revision}; "
                               "start it with INKGEN_MODEL_REVISION set to that commit")
        raise RequestError(f"this generator serves {loaded.model!r} at revision {loaded.model_revision}, "
                           f"not {wanted.model_revision}")


def resolve_revision(model: str, revision: str | None = None) -> str | None:
    """The immutable commit a moving model reference points at, right now.

    Resolved from the Hub's metadata, which is a small HTTP call and no
    download. `None` means it could not be determined — offline, a local path,
    or no Hub credentials — and a batch that requires a pin must refuse rather
    than record a name that will move underneath it.
    """
    if revision:
        return revision
    if os.path.isdir(model) or hub_offline():
        return None
    try:
        from huggingface_hub import model_info

        return str(model_info(model).sha or "") or None
    except Exception:
        return None


class Engine:
    """One model instance. One worker owns one of these."""

    def __init__(self, settings: GenerationSettings | None = None, *, device: str | None = None) -> None:
        self.settings = settings or GenerationSettings.from_env()
        self._device = device
        self._pipe = None
        self._lock = threading.Lock()

    # ---- identity, without loading anything -------------------------------
    @property
    def device(self) -> str:
        if self._device is None:
            self._device = default_device()
        return self._device

    @property
    def loaded(self) -> bool:
        return self._pipe is not None

    def pin(self) -> str | None:
        """Resolve and adopt an immutable revision before work starts."""
        revision = resolve_revision(self.settings.model, self.settings.model_revision)
        self.settings = self.settings.pinned(revision)
        return revision

    # ---- lifecycle --------------------------------------------------------
    def load(self):
        """Build the pipeline and place it on the device. Idempotent."""
        with self._lock:
            if self._pipe is not None:
                return self._pipe
            try:
                import torch
                from diffusers import ZImagePipeline
            except ImportError as exc:  # pragma: no cover - depends on the host
                raise EngineError(f"the generation dependencies are not installed: {exc}") from exc
            try:
                load_kw: dict = {"torch_dtype": torch.bfloat16}
                if self.settings.model_revision:
                    load_kw["revision"] = self.settings.model_revision
                if hub_offline():
                    load_kw["local_files_only"] = True
                pipe = ZImagePipeline.from_pretrained(self.settings.model, **load_kw)
                pipe.to(self.device)
            except Exception as exc:
                raise EngineError(f"could not load {self.settings.model}: {exc}") from exc
            pipe.set_progress_bar_config(disable=True)
            self._pipe = pipe
            return pipe

    # ---- drawing ----------------------------------------------------------
    def check_request(self, request: GenerationRequest) -> None:
        """Refuse a model or revision these weights are not."""
        check_request(self.settings, request)

    def render(self, request: GenerationRequest):
        """One PIL image for one normalized request, with the loaded weights only."""
        if not isinstance(request, GenerationRequest):
            raise RequestError("render takes a normalized GenerationRequest")
        self.check_request(request)
        pipe = self.load()
        import torch

        generator_device = self.device if self.device == "cuda" else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(int(request.seed))
        settings = request.settings
        try:
            return pipe(prompt=request.prompt, height=settings.height, width=settings.width,
                        num_inference_steps=settings.steps, guidance_scale=settings.guidance,
                        generator=generator).images[0]
        except Exception as exc:
            raise EngineError(f"generation failed: {exc}") from exc

    def generate(self, request: GenerationRequest) -> tuple[bytes, dict]:
        """PNG bytes and the metadata describing exactly what produced them."""
        started = time.time()
        # An unpinned request drawn by pinned weights is reported as what it
        # was: the loaded revision, never null, and never a caller's guess.
        if request.settings.model_revision is None and self.settings.model_revision:
            request = request.pinned(self.settings.model_revision)
        image = self.render(request)
        return png_result(image, request, started=started, device=self.device)


def zero_gpu_active(env: dict[str, str] | os._Environ | None = None) -> bool:
    """True only on a Space with the `spaces` SDK and ZeroGPU enabled.

    Matches the pinned `spaces` SDK (`spaces.config.Config.zero_gpu`), which
    reads `SPACES_ZERO_GPU` (1/t/true, case-insensitive). Having `spaces`
    installed on an ordinary Space does not activate ZeroGPU.
    """
    environment = os.environ if env is None else env
    if not environment.get("SPACE_ID"):
        return False
    raw = environment.get("SPACES_ZERO_GPU")
    if raw is None or raw.lower() not in ("1", "t", "true"):
        return False
    try:
        import spaces
    except ImportError:
        return False
    config = getattr(getattr(spaces, "config", None), "Config", None)
    if config is not None and env is None:
        return bool(getattr(config, "zero_gpu", False))
    return True


def default_device() -> str:
    """cuda when a card is actually visible; ZeroGPU emulates one at import."""
    if zero_gpu_active():
        return "cuda"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
