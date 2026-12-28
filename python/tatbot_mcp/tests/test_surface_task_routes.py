"""Tests for fast /operator/state polling and unified /api/surface-task routes."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from starlette.testclient import TestClient
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.server import build_mcp_server
from tatbot_mcp.ui.app import create_ui_app
from tatbot_mcp.ui.session import KioskSession

REPO = Path(__file__).resolve().parents[3]


def test_mcp_operator_state_and_surface_task_evaluate():
    bundle = build_mcp_server(MockBackend(profile="station"), profile="station")
    app = bundle.server.streamable_http_app(stateless_http=True, json_response=True)
    with TestClient(app) as client:
        st = client.get("/operator/state", params={"events_since": 0})
        assert st.status_code == 200
        body = st.json()
        assert body["live"]["backend"] == "mock"
        assert isinstance(body["events"], list)
        assert isinstance(body["pending_approvals"], list)

        # Evaluate an ultrasound_scan fill/cover task
        ev = client.post(
            "/api/surface-task/evaluate",
            json={
                "schema": "tatbot.surface-task/1",
                "task_id": "us-1",
                "name": "Left forearm ultrasound",
                "site_id": "forearm:left",
                "task_mode": "ultrasound_scan",
                "width_mm": 32.0,
                "height_mm": 40.0,
                "tool": "ultrasound_linear_20x5",
            },
        )
        assert ev.status_code == 200
        data = ev.json()
        assert data["site_id"] == "forearm.inner.left"
        assert data["overall_grade"] == "feasible"
        assert data["curvature"]["applicable"] is True
        assert data["curvature"]["within_max_gap"] is True
        assert data["coverage"]["scan_axis"] == "along_limb_lower_curvature"


def test_kiosk_ui_surface_task_load_from_inkmap_brief_updates_scene():
    session = KioskSession(mcp_url="http://127.0.0.1:1/mcp", model="mock")
    app = create_ui_app(session, repo_root=REPO, backend_kind="mock")
    brief = {
        "schema": "tatbot.inkmap-brief/1",
        "content_sha256": "deadbeef",
        "name": "Swallow on left forearm",
        "body": {"id": "mhr-soma-v1"},
        "art": {},
        "placements": [
            {
                "id": "p1",
                "art_id": "swallow",
                "width_mm": 36.0,
                "height_mm": 50.0,
                "rotation_rad": 0.0,
                "mirror": False,
                "anchor": {"face": 7753, "barycentric": [0.33, 0.33, 0.34]},
                "site": {"site_id": "forearm", "laterality": "left"},
                "sentence": "on the left forearm",
            }
        ],
    }
    with TestClient(app) as client:
        empty = client.get("/api/surface-task")
        assert empty.status_code == 200
        assert empty.json()["active"] is None

        origin = "http://127.0.0.1:4180"
        loaded = client.post("/api/surface-task/load", json=brief, headers={"Origin": origin})
        assert loaded.headers["access-control-allow-origin"] == origin
        assert loaded.status_code == 200
        payload = loaded.json()
        assert payload["ok"] is True
        assert payload["active"]["site_id"] == "forearm.inner.left"
        assert payload["active"]["kiosk_site_id"] == "forearm:left"
        assert payload["active"]["overall_grade"] == "feasible"

        current = client.get("/api/surface-task").json()["active"]
        assert current["task"]["source_brief_sha256"] == "deadbeef"
        plan = client.get("/api/scene/plan").json()
        assert plan["site"]["id"] == "forearm:left"


def test_surface_task_cors_preflight_is_scoped_to_loopback_and_task_routes():
    session = KioskSession(mcp_url="http://127.0.0.1:1/mcp", model="mock")
    app = create_ui_app(session, repo_root=REPO, backend_kind="mock")
    with TestClient(app) as client:
        origin = "http://localhost:4180"
        headers = {
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        }
        for suffix, method in [("", "GET"), ("/evaluate", "POST"), ("/load", "POST")]:
            res = client.options(
                f"/api/surface-task{suffix}", headers={**headers, "Access-Control-Request-Method": method}
            )
            assert res.status_code == 200
            assert res.headers["access-control-allow-origin"] == origin
            assert method in res.headers["access-control-allow-methods"]
            assert "content-type" in res.headers["access-control-allow-headers"].lower()
        assert client.get("/api/surface-task", headers={"Origin": origin}).headers["access-control-allow-origin"] == origin
        denied = client.options("/api/surface-task/load", headers={**headers, "Origin": "http://localhost.invalid"})
        assert denied.status_code == 400
        assert "access-control-allow-origin" not in denied.headers
        assert "access-control-allow-origin" not in client.options("/api/stop", headers=headers).headers


class _SlowBackend(MockBackend):
    """A rig whose state takes a moment to read, counting the reads."""

    reads = 0
    reading = threading.Event()

    def live_state(self, **kwargs):
        type(self).reads += 1
        self.reading.set()
        time.sleep(0.5)
        return super().live_state(**kwargs)


def test_pages_polling_a_slow_rig_share_a_read_and_leave_the_server_answering():
    bundle = build_mcp_server(_SlowBackend(profile="station"), profile="station")
    app = bundle.server.streamable_http_app(stateless_http=True, json_response=True)
    with TestClient(app) as client, ThreadPoolExecutor(6) as pool:
        polls = [pool.submit(client.get, "/operator/state") for _ in range(6)]
        assert _SlowBackend.reading.wait(5)
        started = time.monotonic()
        assert client.get("/health").status_code == 200
        assert time.monotonic() - started < 0.4   # answered while the read was still under way
        assert all(p.result().status_code == 200 for p in polls)
    assert _SlowBackend.reads <= 2


def test_a_poll_looks_at_the_runs_once_and_brings_the_events_that_look_found():
    """Reading the state and then the tasks looked through the run logs twice for every poll."""

    class Counting(MockBackend):
        def task_status(self, events_since: int = 0):
            raise AssertionError("the poll read the runs a second time")

    backend = Counting(profile="station")
    backend.emit_event("info", "hello")
    app = build_mcp_server(backend, profile="station").server.streamable_http_app(stateless_http=True, json_response=True)
    with TestClient(app) as client:
        first = client.get("/operator/state", params={"events_since": 0}).json()
        assert "hello" in [e["message"] for e in first["events"]]
        assert client.get("/operator/state", params={"events_since": first["event_cursor"]}).json()["events"] == []


async def test_a_slow_robot_is_not_asked_a_second_time(monkeypatch):
    """A poll that ran out of time then read the arm again by MCP, for 5 s more and with no better chance."""
    import httpx
    import pytest
    from tatbot_mcp.ui.session import KioskSession

    async def slow(*_args, **_kwargs):
        raise httpx.ReadTimeout("still reading the arm")

    monkeypatch.setattr(httpx.AsyncClient, "get", slow)
    monkeypatch.setattr("tatbot_mcp.ui.session.streamable_http_client",
                        lambda *_a, **_k: pytest.fail("asked again by MCP"))
    with pytest.raises(httpx.ReadTimeout):
        await KioskSession(mcp_url="http://127.0.0.1:9/mcp").fetch_state()
