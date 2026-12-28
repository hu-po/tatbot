"""Kiosk HTTP proxy for forearm ultrasound scan: start, narrate, stop, refusals."""

from __future__ import annotations

from pathlib import Path

import httpx
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.sim2 import Sim2Backend
from tatbot_mcp.eval.runner import ephemeral_mcp_http_server
from tatbot_mcp.ui.app import create_ui_app
from tatbot_mcp.ui.session import KioskSession

REPO_ROOT = Path(__file__).resolve().parents[3]
PROBE = "eagleview-dual-linear"


def _kiosk(mcp_url: str) -> httpx.AsyncClient:
    app = create_ui_app(KioskSession(mcp_url=mcp_url, model="mock"), repo_root=REPO_ROOT, backend_kind="mock")
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://kiosk.local")


async def _scan(client: httpx.AsyncClient, action: str, site_id: str | None = None) -> httpx.Response:
    body: dict[str, str] = {"action": action}
    if site_id is not None:
        body["site_id"] = site_id
    return await client.post("/api/ultrasound/scan", json=body)


def _plain(body: dict) -> str:
    return str(body.get("spoken") or body.get("narration") or body.get("message") or body.get("error") or "")


async def test_kiosk_scan_refuses_when_the_probe_is_not_fitted():
    for backend in (MockBackend(), Sim2Backend(repo_root=REPO_ROOT)):
        with ephemeral_mcp_http_server(backend, profile="station") as (mcp_url, _bundle):
            async with _kiosk(mcp_url) as client:
                refused = await _scan(client, "start")
                assert refused.status_code == 200
                body = refused.json()
                assert body["ok"] is False and body["status"] == "refused"
                assert body.get("reason") == "probe_not_fitted" or body.get("refusal_reason") == "probe_not_fitted"
                words = _plain(body)
                assert "ultrasound probe must be fitted" in words
                assert "Traceback" not in words
                assert backend.active_scan is None


async def test_kiosk_scan_refuses_when_the_probe_is_not_linked():
    mock = MockBackend(fitted_tool=PROBE, probe_link="not joined")
    sim = Sim2Backend(repo_root=REPO_ROOT, fitted_tool=PROBE, probe_link="connected", scan_phantom=False)
    for backend in (mock, sim):
        with ephemeral_mcp_http_server(backend, profile="station") as (mcp_url, _bundle):
            async with _kiosk(mcp_url) as client:
                body = (await _scan(client, "start")).json()
                assert body["ok"] is False and body["status"] == "refused"
                assert body.get("reason") == "probe_not_linked" or body.get("refusal_reason") == "probe_not_linked"
                assert "probe" in _plain(body).lower()
                assert backend.active_scan is None


async def test_kiosk_scan_refuses_when_the_probe_is_not_touching():
    mock = MockBackend(fitted_tool=PROBE, probe_contact=0.0)
    sim = Sim2Backend(repo_root=REPO_ROOT, fitted_tool=PROBE, probe_contact=0.01)
    for backend in (mock, sim):
        with ephemeral_mcp_http_server(backend, profile="station") as (mcp_url, _bundle):
            async with _kiosk(mcp_url) as client:
                body = (await _scan(client, "start")).json()
                assert body["ok"] is False
                assert body.get("reason") == "probe_not_touching" or body.get("refusal_reason") == "probe_not_touching"
                assert "not touching the skin" in _plain(body)
                assert backend.active_scan is None


async def test_kiosk_mock_start_narrate_and_stop():
    backend = MockBackend(fitted_tool=PROBE)
    with ephemeral_mcp_http_server(backend, profile="station") as (mcp_url, _bundle):
        async with _kiosk(mcp_url) as client:
            started = (await _scan(client, "start", "forearm:right")).json()
            assert started["ok"] is True and started["status"] == "started"
            assert started.get("active") is True
            assert "Probe ready" in _plain(started)
            assert "diagnos" not in _plain(started).lower()

            narrated = (await _scan(client, "status")).json()
            assert narrated["ok"] is True and narrated["status"] == "running"
            assert narrated.get("active") is True
            assert "pass 1 of 4" in _plain(narrated)
            assert "Face on skin" in _plain(narrated)

            stopped = (await _scan(client, "stop")).json()
            assert stopped["ok"] is True and stopped["status"] == "stopped"
            assert stopped.get("active") is False
            assert "Stopped the scan of the right forearm" in _plain(stopped)


async def test_kiosk_sim2_phantom_start_narrate_and_stop():
    backend = Sim2Backend(repo_root=REPO_ROOT, fitted_tool=PROBE)
    with ephemeral_mcp_http_server(backend, profile="station") as (mcp_url, _bundle):
        async with _kiosk(mcp_url) as client:
            started = (await _scan(client, "start")).json()
            assert started["ok"] is True and started["status"] == "started"
            assert started.get("source") == "phantom"
            narrated = (await _scan(client, "status")).json()
            assert narrated["status"] == "running" and narrated.get("source") == "phantom"
            assert "Face on skin" in _plain(narrated)
            assert "Bone line" in _plain(narrated)
            stopped = (await _scan(client, "stop")).json()
            assert stopped["status"] == "stopped"


async def test_kiosk_scan_rejects_a_bad_action_in_plain_words():
    backend = MockBackend(fitted_tool=PROBE)
    with ephemeral_mcp_http_server(backend, profile="station") as (mcp_url, _bundle):
        async with _kiosk(mcp_url) as client:
            bad = await client.post("/api/ultrasound/scan", json={"action": "pause"})
            assert bad.status_code == 400
            body = bad.json()
            assert body["ok"] is False
            assert "start, status, or stop" in _plain(body)
            assert "Traceback" not in str(body)
            empty = await client.post("/api/ultrasound/scan", content=b"not-json")
            assert empty.status_code == 400
            assert empty.json()["ok"] is False


async def test_kiosk_scan_hides_a_dead_scan_service():
    app = create_ui_app(
        KioskSession(mcp_url="http://127.0.0.1:9/mcp", model="mock"),
        repo_root=REPO_ROOT,
        backend_kind="mock",
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://kiosk.local") as client:
        resp = await client.post("/api/ultrasound/scan", json={"action": "start"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is False
        words = _plain(body)
        assert words
        assert "Traceback" not in words
        assert "HTTPError" not in words
        assert "ConnectError" not in words
