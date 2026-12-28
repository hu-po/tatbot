"""The station kiosk path makes no outbound non-loopback network call.

Listening, the assistant, pictures, designs, voice and scans each talk only to
this computer. A resolve or connect to any other host fails the test.
"""

from __future__ import annotations

import io
import ipaddress
import json
import re
import socket
import sys
import threading
import time
import types
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from tatbot_mcp.__main__ import build_parser
from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.sim2 import Sim2Backend
from tatbot_mcp.server import build_mcp_server
from tatbot_mcp.ui.app import create_ui_app
from tatbot_mcp.ui.history import THREE_CDN, THREE_HERE, HistoryShelf
from tatbot_mcp.ui.session import KioskSession
from tatbot_mcp.ui.voice import Synthesizer, Transcriber

REPO = Path(__file__).resolve().parents[3]
MCP_SRC = REPO / "python" / "tatbot_mcp" / "src" / "tatbot_mcp"
STATION_BIN = REPO / "station" / "bin"
KIOSK_WEB = REPO / "web" / "kiosk"
PROBE = "eagleview-dual-linear"
SCAN_ID = "20270101T000000Z-node-0001"
LOOPBACK_HOSTS = frozenset({"localhost", ""})
URL_RE = re.compile(r"https?://[^\s\"'`<>\\)]+", re.IGNORECASE)
SVG_NS = "http://www.w3.org/2000/svg"
MCP_HOST_TEMPLATE = "http://{args.host}:{args.mcp_port}/mcp"
SKIP_SRC = frozenset({MCP_SRC / "eval" / "adapters.py"})
KIOSK_SUFFIXES = frozenset({".html", ".ts", ".tsx", ".js", ".css"})


def _decode_host(host: object) -> str:
    if host is None:
        return ""
    if isinstance(host, bytes):
        return host.decode("ascii", "replace")
    return str(host)


def _host_of_address(address: object) -> str:
    if isinstance(address, tuple) and address:
        return _decode_host(address[0])
    if isinstance(address, (str, bytes)):
        return _decode_host(address)
    return _decode_host(address)


def _is_loopback_host(host: object) -> bool:
    name = _decode_host(host).strip("[]").lower()
    if name in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def _refuse(what: str, host: object) -> None:
    raise AssertionError(f"kiosk path tried to {what} non-loopback host {host!r}")


def _guard_host(host: object, what: str) -> None:
    if not _is_loopback_host(host):
        _refuse(what, host)


@pytest.fixture(autouse=True)
def no_internet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test the moment anything resolves or connects off this computer."""
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_create = socket.create_connection
    real_getaddrinfo = socket.getaddrinfo

    def connect(self: socket.socket, address: object) -> None:
        _guard_host(_host_of_address(address), "connect to")
        return real_connect(self, address)  # type: ignore[arg-type]

    def connect_ex(self: socket.socket, address: object) -> int:
        _guard_host(_host_of_address(address), "connect to")
        return real_connect_ex(self, address)  # type: ignore[arg-type]

    def create_connection(address: object, *args: Any, **kwargs: Any) -> socket.socket:
        _guard_host(_host_of_address(address), "connect to")
        return real_create(address, *args, **kwargs)  # type: ignore[arg-type]

    def getaddrinfo(host: object, port: object, *args: Any, **kwargs: Any) -> list[Any]:
        _guard_host(host, "resolve")
        return real_getaddrinfo(host, port, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def test_the_socket_guard_refuses_a_non_loopback_connect() -> None:
    with pytest.raises(AssertionError, match="non-loopback"):
        socket.create_connection(("1.1.1.1", 443), timeout=0.1)
    with pytest.raises(AssertionError, match="non-loopback"):
        socket.getaddrinfo("example.com", 443)
    for spoofed in ("127.example.com", "127.0.0.1.example.com", "{region}.example.com"):
        assert not _is_loopback_host(spoofed)
        with pytest.raises(AssertionError, match="non-loopback"):
            socket.getaddrinfo(spoofed, 443)


def _iter_files(root: Path, suffixes: frozenset[str] | None = None) -> Iterator[Path]:
    if root.is_file():
        yield root
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and (suffixes is None or path.suffix in suffixes or path.suffix == ""):
            yield path


def _audit_paths() -> list[Path]:
    paths = [p for p in _iter_files(MCP_SRC) if p not in SKIP_SRC and p.suffix in {".py", ".html"}]
    paths += list(_iter_files(STATION_BIN))
    paths += [KIOSK_WEB / "index.html", KIOSK_WEB / "vite.config.ts"]
    paths += list(_iter_files(KIOSK_WEB / "src", KIOSK_SUFFIXES))
    return paths


def _urls_in(text: str) -> list[str]:
    found: list[str] = []
    for match in URL_RE.finditer(text):
        url = match.group(0).rstrip(".,;")
        if url.lower() == SVG_NS:
            continue
        found.append(url)
    return found


def _url_host(url: str) -> str:
    parsed = urlparse(url)
    return (parsed.hostname or "").lower()


def test_static_url_audit_catches_case_data_svg_and_template_bypasses() -> None:
    samples = [
        "HTTPS://example.com/api",
        "data: something; see https://example.com/x",
        "https://example.com/?next=http://www.w3.org/2000/svg",
        "https://{region}.example.com/v1",
    ]
    for sample in samples:
        urls = _urls_in(sample)
        assert urls, f"missed external URL in {sample!r}"
        assert any(not _is_loopback_host(_url_host(u)) for u in urls), sample
    assert _urls_in(f'xmlns="{SVG_NS}"') == []


def test_runtime_urls_are_loopback_except_the_scan_cdn_rewrite_source() -> None:
    leaks: list[str] = []
    saw_cdn = False
    for path in _audit_paths():
        text = path.read_text(encoding="utf-8", errors="replace")
        for url in _urls_in(text):
            if url.startswith(THREE_CDN) or url == THREE_CDN.rstrip("/"):
                assert path == MCP_SRC / "ui" / "history.py", f"{path} holds the scan CDN {url}"
                saw_cdn = True
                continue
            if path == MCP_SRC / "__main__.py" and url == MCP_HOST_TEMPLATE:
                continue
            host = _url_host(url)
            if not _is_loopback_host(host):
                leaks.append(f"{path.relative_to(REPO)}: {url}")
    assert saw_cdn, "history.py must keep THREE_CDN as the rewrite source"
    assert leaks == [], "runtime kiosk assets must use loopback or relative URLs:\n" + "\n".join(leaks)


def test_eval_adapters_are_the_only_cloud_urls_and_are_excluded() -> None:
    text = (MCP_SRC / "eval" / "adapters.py").read_text(encoding="utf-8")
    hosts = {_url_host(url) for url in _urls_in(text)}
    assert "api.anthropic.com" in hosts
    assert MCP_SRC / "eval" / "adapters.py" in SKIP_SRC


def test_cli_defaults_bind_and_talk_loopback() -> None:
    parser = build_parser()
    ui = parser.parse_args(["ui"])
    serve = parser.parse_args(["serve"])
    assert ui.host == "127.0.0.1" and serve.host == "127.0.0.1"
    assert urlparse(ui.model_url).hostname == "127.0.0.1"
    session = KioskSession(mcp_url="http://127.0.0.1:9/mcp")
    assert urlparse(session.model_url).hostname == "127.0.0.1"


def test_scan_page_rewrites_the_cdn_before_serving(tmp_path: Path) -> None:
    (tmp_path / SCAN_ID).mkdir()
    (tmp_path / SCAN_ID / "report.html").write_text(
        f'<script type="importmap">{{"imports":{{"three":"{THREE_CDN}build/three.module.min.js"}}}}</script>',
        encoding="utf-8",
    )
    page = HistoryShelf(None, tmp_path).page(SCAN_ID)
    assert page is not None
    assert THREE_HERE + "build/three.module.min.js" in page
    assert "cdn.jsdelivr.net" not in page and "https://" not in page


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16_000)
        out.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _uvicorn(app: Any) -> Iterator[str]:
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def _last_text(messages: list[dict[str, Any]]) -> str:
    last = messages[-1] if messages else {}
    content = last.get("content")
    return content if isinstance(content, str) else json.dumps(content or "")


def _tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"call-{name}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def _model_message(messages: list[dict[str, Any]]) -> dict[str, Any]:
    last = messages[-1] if messages else {}
    if last.get("role") == "tool":
        return {"role": "assistant", "content": "Done."}
    text = _last_text(messages).lower()
    if "scan" in text:
        return _tool_call("ultrasound_scan", {"action": "start", "site_id": "forearm:right"})
    return _tool_call("designs", {"action": "list"})


def _model_app() -> Starlette:
    async def completions(request: Request) -> JSONResponse:
        body = await request.json()
        message = _model_message(list(body.get("messages") or []))
        return JSONResponse({"choices": [{"message": message}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    return Starlette(routes=[Route("/v1/chat/completions", completions, methods=["POST"])])


def _stt_app() -> Starlette:
    async def transcriptions(_request: Request) -> JSONResponse:
        return JSONResponse({"text": "list the designs"})

    return Starlette(routes=[Route("/v1/audio/transcriptions", transcriptions, methods=["POST"])])


def _tts_app() -> Starlette:
    async def speech(_request: Request) -> Response:
        return Response(_wav(), media_type="audio/wav")

    return Starlette(routes=[Route("/v1/audio/speech", speech, methods=["POST"])])


@contextmanager
def _mcp_server(backend: MockBackend) -> Iterator[str]:
    bundle = build_mcp_server(backend, profile="station", approval=ApprovalGate(mode="auto"))
    app = bundle.server.streamable_http_app(stateless_http=True, json_response=True)
    with _uvicorn(app) as base:
        yield f"{base}/mcp"


def _backend(kind: str) -> MockBackend:
    if kind == "sim2":
        return Sim2Backend(repo_root=REPO, fitted_tool=PROBE)
    return MockBackend(fitted_tool=PROBE)


def _save_scan(root: Path) -> None:
    (root / SCAN_ID).mkdir(parents=True, exist_ok=True)
    (root / SCAN_ID / "report.html").write_text(
        f'<script>import "{THREE_CDN}build/three.module.min.js"</script>', encoding="utf-8"
    )
    (root / SCAN_ID / "summary.json").write_text(json.dumps({"frames": 3}), encoding="utf-8")


async def _get_ok(client: httpx.AsyncClient, path: str) -> httpx.Response:
    response = await client.get(path)
    assert response.status_code == 200, f"{path} -> {response.status_code} {response.text[:200]}"
    return response


async def _chat(client: httpx.AsyncClient, message: str) -> dict[str, Any]:
    response = await client.post("/api/chat", json={"message": message})
    assert response.status_code == 200, response.text[:300]
    payload = response.json()
    assert payload.get("tool_calls"), payload
    return payload


async def _voice(client: httpx.AsyncClient) -> None:
    spoken = await client.post("/api/transcribe", content=_wav(), headers={"Content-Type": "audio/wav"})
    assert spoken.status_code == 200 and spoken.json()["text"] == "list the designs"
    audio = await client.post("/api/voice/speak", json={"text": "The design is ready."})
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"


async def _scans(client: httpx.AsyncClient) -> None:
    listed = await _get_ok(client, "/api/runs")
    assert any(run["run_id"] == SCAN_ID for run in listed.json()["runs"])
    page = await _get_ok(client, f"/api/scans/{SCAN_ID}")
    assert THREE_HERE in page.text and "cdn.jsdelivr.net" not in page.text


async def _exercise(client: httpx.AsyncClient) -> None:
    home = await _get_ok(client, "/")
    assert "Tatbot" in home.text
    await _get_ok(client, "/api/state")
    await _chat(client, "list the designs")
    await _chat(client, "start a right forearm scan")
    await _voice(client)
    await _scans(client)
    preview = await _get_ok(client, "/api/preview/lettering-top")
    assert preview.headers.get("content-type", "").startswith("image/png")
    assert preview.content[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("kind", ["mock", "sim2"])
async def test_kiosk_stack_makes_zero_non_loopback_calls(kind: str, tmp_path: Path) -> None:
    scans_root = tmp_path / "scans"
    _save_scan(scans_root)
    station = tmp_path / "station"
    (station / "demo" / "lettering-top").mkdir(parents=True)
    (station / "demo" / "lettering-top" / "source.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    backend = _backend(kind)
    with (
        _mcp_server(backend) as mcp_url,
        _uvicorn(_model_app()) as model_base,
        _uvicorn(_stt_app()) as stt_base,
        _uvicorn(_tts_app()) as tts_base,
    ):
        session = KioskSession(mcp_url=mcp_url, model_url=f"{model_base}/v1", model="loopback-fake")
        app = create_ui_app(
            session,
            station_dir=station,
            repo_root=REPO,
            backend_kind=kind,
            transcriber=Transcriber(base_url=f"{stt_base}/v1"),
            synthesizer=Synthesizer(base_url=f"{tts_base}/v1"),
            history=HistoryShelf(None, scans_root),
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://kiosk.local") as client:
            await _exercise(client)


def _inkgen_engine():
    inkgen = str(REPO / "web" / "inkgen")
    if inkgen not in sys.path:
        sys.path.insert(0, inkgen)
    import engine
    return engine


def test_station_start_never_selects_gemini() -> None:
    text = (STATION_BIN / "station-start").read_text(encoding="utf-8")
    launched = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    assert all("INKGEN_PROVIDER=gemini" not in line for line in launched)
    assert "INKGEN_PROVIDER=klein" in text
    assert "TATBOT_STATION_OFFLINE=1" in text


def test_inkgen_engine_respects_hf_hub_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _inkgen_engine()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert engine.hub_offline() is True
    hub_calls: list[str] = []

    def boom(*_a: object, **_k: object) -> None:
        hub_calls.append("hub")
        raise AssertionError("resolve_revision called Hugging Face Hub while offline")

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.model_info = boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    assert engine.resolve_revision("Tongyi-MAI/Z-Image-Turbo") is None
    assert hub_calls == []

    loaded: list[dict[str, Any]] = []

    class _Pipe:
        def to(self, _device: str) -> _Pipe:
            return self

        def set_progress_bar_config(self, **_k: object) -> None:
            return None

    class _Pipeline:
        @staticmethod
        def from_pretrained(model: str, **kwargs: Any) -> _Pipe:
            loaded.append({"model": model, **kwargs})
            return _Pipe()

    torch = types.ModuleType("torch")
    torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    diffusers = types.ModuleType("diffusers")
    diffusers.ZImagePipeline = _Pipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    engine.Engine(device="cpu").load()
    assert loaded and loaded[0].get("local_files_only") is True


def test_inkgen_serve_skips_online_install_when_offline() -> None:
    text = (REPO / "scripts" / "inkgen_serve.sh").read_text(encoding="utf-8")
    assert "--offline" in text
    assert "HF_HUB_OFFLINE=1" in text
    assert "offline and the generator packages are missing" in text
    engine = (REPO / "web" / "inkgen" / "engine.py").read_text(encoding="utf-8")
    assert "local_files_only" in engine
    assert "HF_HUB_OFFLINE" in engine
