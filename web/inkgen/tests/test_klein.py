"""Provider klein: FLUX.2 [klein] through stable-diffusion.cpp's sd-cli, driven here by a stand-in sd-cli."""
from __future__ import annotations

import base64
import hashlib
import json
import struct
import zlib

import klein
import pytest
from contracts import RequestError
from provider_http import ProviderError


def test_a_klein_request_takes_subject_style_seed_and_aspect_ratio_only():
    request = klein.normalize({"provider": "klein", "subject": "a fox", "seed": 7, "aspect_ratio": "3:4"})
    assert (request.seed, request.seed_requested, request.aspect_ratio) == (7, True, "3:4")
    assert request.prompt.startswith("tattoo flash design of a fox")
    assert "one large design filling most of the frame, isolated on a plain white background" in request.prompt
    assert request.parameters()["width"] == 896 and request.parameters()["steps"] == 4
    unseeded = klein.normalize({"subject": "a fox", "model": klein.MODEL})
    assert unseeded.aspect_ratio == "1:1" and unseeded.seed_requested is False
    for refused in ({"subject": "a fox", "transparent": True}, {"subject": "a fox", "model": "gemini-3-pro-image"},
                    {"subject": "a fox", "aspect_ratio": "2:1"}, {"subject": ""}):
        with pytest.raises(RequestError):
            klein.normalize(refused)


def test_klein_is_set_up_only_by_both_settings_and_names_what_is_missing(tmp_path, klein_install):
    assert klein.Klein.from_env({}) is None
    assert klein.Klein.from_env({"INKGEN_KLEIN_CLI": "/opt/sd-cli"}) is None
    setup = klein.Klein.from_env({"INKGEN_KLEIN_CLI": str(tmp_path / "sd-cli"), "INKGEN_KLEIN_MODELS": str(tmp_path)})
    assert setup is not None
    assert setup.missing() == [str(tmp_path / "sd-cli"), *(str(tmp_path / name) for name in klein.WEIGHTS.values())]
    ready, _ = klein_install()
    assert ready.missing() == []


def test_one_picture_runs_sd_cli_with_the_model_files_and_reports_v2(klein_install):
    setup, record = klein_install()
    request = klein.normalize({"subject": "a swallow carrying a rose", "seed": 42, "aspect_ratio": "16:9"})
    png, meta = setup.generate(request)
    args = json.loads(record.read_text())["args"]
    assert "-r" not in args
    assert args[args.index("--diffusion-model") + 1] == str(setup.models / "flux-2-klein-4b-Q4_0.gguf")
    assert args[args.index("--llm") + 1] == str(setup.models / "Qwen3-4B-Q4_K_M.gguf")
    assert args[args.index("--vae") + 1] == str(setup.models / "flux2-vae.safetensors")
    assert args[args.index("-p") + 1] == request.prompt  # one argument, however many words
    assert [args[args.index(flag) + 1] for flag in ("--seed", "-W", "-H", "--steps", "--cfg-scale")] == \
        ["42", "1344", "768", "4", "1.0"]
    assert png.startswith(b"\x89PNG")
    assert meta["schema"] == "tatbot.inkgen-result/2" and meta["provider"] == "klein" and meta["model"] == klein.MODEL
    assert meta["seed"] == 42 and meta["seed_requested"] is True and meta["model_revision"] is None
    assert (meta["settings"]["width"], meta["settings"]["height"]) == (84, 48)  # the stand-in draws small
    assert meta["request_sha256"] == request.digest and meta["settings"]["weights"] == klein.WEIGHTS


def test_a_failed_sd_cli_is_a_provider_error_with_its_last_words(klein_install):
    setup, _ = klein_install(fail=True)
    with pytest.raises(ProviderError, match="exit 3.*out of memory"):
        setup.generate(klein.normalize({"subject": "a fox"}))


def test_a_non_utf8_sd_cli_log_does_not_drop_a_finished_picture_or_hide_a_failure(klein_install):
    """sd-cli's log is not a contract. A byte it cannot decode as UTF-8 must not discard the PNG,
    and must not turn a recorded failure into an uncaught decode error."""
    setup, _ = klein_install(stderr=b"\xff")
    png, meta = setup.generate(klein.normalize({"subject": "a fox", "seed": 3}))
    assert png.startswith(b"\x89PNG") and meta["seed"] == 3 and meta["png_sha256"]

    failed, _ = klein_install(fail=True, stderr=b"\xff")
    with pytest.raises(ProviderError, match="exit 3.*out of memory"):
        failed.generate(klein.normalize({"subject": "a fox"}))


def test_a_header_only_file_is_not_accepted_as_a_picture(klein_install):
    """Bytes 12:16 saying IHDR is not a picture. A zero-length header used to be returned as a 0x0 image."""
    header = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + b"\x00" * 13
    setup, _ = klein_install(png=header)
    with pytest.raises(ProviderError, match="PNG"):
        setup.generate(klein.normalize({"subject": "a fox", "seed": 1}))


def test_a_png_whose_idat_is_not_zlib_is_not_accepted_as_a_picture(klein_install):
    """Chunk CRCs can be valid while the image data is not. That file used to be returned as a picture."""
    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0))
    fake = b"\x89PNG\r\n\x1a\n" + ihdr + _chunk(b"IDAT", b"not-zlib") + _chunk(b"IEND", b"")
    setup, _ = klein_install(png=fake)
    with pytest.raises(ProviderError, match="PNG"):
        setup.generate(klein.normalize({"subject": "a fox", "seed": 1}))


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _png_base64() -> str:
    """A 2 x 2 white PNG, as base64."""
    rows = (b"\x00" + b"\xff" * 6) * 2
    png = (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
           + _chunk(b"IDAT", zlib.compress(rows)) + _chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def test_a_klein_edit_takes_the_picture_and_an_instruction():
    pytest.importorskip("PIL")  # the picture is checked the way every edit's is
    edit = klein.normalize_edit({"provider": "klein", "image_base64": _png_base64(),
                                 "instruction": "  add a   crown ", "seed": 5})
    assert (edit.instruction, edit.seed, edit.seed_requested) == ("add a crown", 5, True)
    assert edit.parent_sha256 == hashlib.sha256(edit.image_png).hexdigest()
    assert klein.normalize_edit({"image_base64": _png_base64(), "instruction": "x"}).seed_requested is False
    for refused in ({"image_base64": _png_base64(), "instruction": ""},
                    {"image_base64": _png_base64(), "instruction": "x" * 401},
                    {"image_base64": "not a picture", "instruction": "add a crown"},
                    {"image_base64": _png_base64(), "instruction": "add a crown", "transparent": True}):
        with pytest.raises(RequestError):
            klein.normalize_edit(refused)


def test_an_edit_hands_sd_cli_the_picture_as_its_reference(klein_install):
    pytest.importorskip("PIL")
    setup, record = klein_install()
    edit = klein.normalize_edit({"image_base64": _png_base64(), "instruction": "add a crown", "seed": 5})
    png, meta = setup.edit(edit)
    ran = json.loads(record.read_text())
    assert ran["reference_sha256"] == edit.parent_sha256
    assert ran["args"][ran["args"].index("-p") + 1] == "add a crown"
    assert png.startswith(b"\x89PNG")
    assert meta["edit_instruction"] == "add a crown" and meta["parent_png_sha256"] == edit.parent_sha256
    assert meta["seed"] == 5 and meta["request_sha256"] == edit.digest
