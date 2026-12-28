"""Forearm ultrasound scan: start, narrate, stop, and plain-word refusals."""

from __future__ import annotations

import json
from pathlib import Path

from starlette.testclient import TestClient
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.real import CmdResult, RealBackend
from tatbot_mcp.backends.sim2 import Sim2Backend
from tatbot_mcp.server import build_mcp_server

REPO_ROOT = Path(__file__).resolve().parents[3]
PROBE = "eagleview-dual-linear"


def _ready_mock(**kwargs) -> MockBackend:
    return MockBackend(fitted_tool=PROBE, **kwargs)


def _ready_sim2(**kwargs) -> Sim2Backend:
    return Sim2Backend(repo_root=REPO_ROOT, fitted_tool=PROBE, **kwargs)


def _real_probe(tmp_path: Path, status: dict, tool_id: str = PROBE) -> RealBackend:
    def run(argv: list[str], _timeout: float) -> CmdResult:
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": tool_id}))
        return CmdResult(0, json.dumps({"status": "no_run"}))

    return RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run, ultrasound_status=status)


def test_scan_refuses_when_the_probe_is_not_fitted():
    for backend in (MockBackend(), Sim2Backend(repo_root=REPO_ROOT)):
        res = backend.ultrasound_scan("start")
        assert res.ok is False and res.refusal_reason == "probe_not_fitted"
        assert "ultrasound probe must be fitted" in res.message
        assert "lutin-7rl" in res.message
        assert backend.active_scan is None


def test_real_scan_refuses_when_the_probe_is_not_fitted(tmp_path: Path):
    backend = _real_probe(tmp_path, {"link": "streaming", "contact": 1.0}, tool_id="lutin-7rl")
    res = backend.ultrasound_scan("start")
    assert res.ok is False and res.refusal_reason == "probe_not_fitted"
    assert "lutin-7rl" in res.message
    assert backend.active_scan is None


def test_scan_refuses_when_the_probe_is_not_linked():
    mock = _ready_mock(probe_link="not joined")
    sim = _ready_sim2(probe_link="connected", scan_phantom=False)
    for backend in (mock, sim):
        res = backend.ultrasound_scan("start")
        assert res.ok is False and res.refusal_reason == "probe_not_linked"
        assert "probe" in res.message.lower()
        assert backend.active_scan is None
    frozen = _ready_mock(probe_link="connected").ultrasound_scan("start")
    assert frozen.refusal_reason == "probe_not_linked" and "frozen" in frozen.message


def test_real_scan_refuses_when_probe_status_is_missing(tmp_path: Path):
    backend = _real_probe(tmp_path, {})
    backend.ultrasound_status = None
    res = backend.ultrasound_scan("start")
    assert res.ok is False and res.refusal_reason == "probe_not_linked"
    assert backend.active_scan is None


def test_real_scan_refuses_when_the_probe_is_not_linked(tmp_path: Path):
    backend = _real_probe(tmp_path, {"link": "not joined", "contact": 1.0, "source": "probe"})
    res = backend.ultrasound_scan("start")
    assert res.ok is False and res.refusal_reason == "probe_not_linked"
    assert backend.active_scan is None


def test_scan_refuses_when_the_probe_is_not_touching():
    for backend in (_ready_mock(probe_contact=0.0), _ready_sim2(probe_contact=0.01)):
        res = backend.ultrasound_scan("start")
        assert res.ok is False and res.refusal_reason == "probe_not_touching"
        assert "not touching the skin" in res.message
        assert backend.active_scan is None


def test_mock_start_narrate_and_stop():
    backend = _ready_mock()
    started = backend.ultrasound_scan("start", site_id="forearm:right")
    assert started.ok and started.status == "started"
    assert started.site_id == "forearm:right"
    assert "Probe ready" in started.narration
    assert "diagnos" not in started.narration.lower()

    narrated = backend.ultrasound_scan("status")
    assert narrated.ok and narrated.status == "running"
    assert "pass 1 of 4" in narrated.narration
    assert "Face on skin" in narrated.narration
    events = backend.task_status(events_since=0).events
    assert any("Scanning" in e.message or "Probe ready" in e.message for e in events)

    backend.probe_contact = 0.0
    stopped = backend.ultrasound_scan("stop")
    assert stopped.ok and stopped.status == "stopped"
    assert "Stopped the scan of the right forearm" in stopped.narration
    idle = backend.ultrasound_scan("stop")
    assert idle.ok and idle.status == "idle"
    assert "No scan is running" in idle.message


def test_sim2_phantom_start_narrate_and_stop():
    backend = _ready_sim2()
    started = backend.ultrasound_scan("start")
    assert started.ok and started.status == "started"
    assert started.source == "phantom"
    narrated = backend.ultrasound_scan("status")
    assert narrated.ok and narrated.status == "running"
    assert narrated.source == "phantom"
    assert "Face on skin" in narrated.narration
    assert "Bone line" in narrated.narration
    stopped = backend.ultrasound_scan("stop")
    assert stopped.ok and stopped.status == "stopped"


def test_http_route_and_mcp_tool_share_the_scan_contract():
    backend = _ready_mock()
    bundle = build_mcp_server(backend, profile="station")
    app = bundle.server.streamable_http_app(stateless_http=True, json_response=True)
    with TestClient(app) as client:
        refused = client.post("/operator/ultrasound-scan", json={"action": "start"})
        # fitted probe is ready on this backend
        assert refused.status_code == 200
        body = refused.json()
        assert body["ok"] is True and body["status"] == "started"
        status = client.post("/operator/ultrasound-scan", json={"action": "status"}).json()
        assert status["status"] == "running" and "pass 1 of 4" in status["narration"]
        stopped = client.post("/operator/ultrasound-scan", json={"action": "stop"}).json()
        assert stopped["status"] == "stopped"

    names = {t.name for t in bundle.server._tool_manager.list_tools()}
    assert "ultrasound_scan" in names
    observe = build_mcp_server(MockBackend(), profile="observe")
    assert "ultrasound_scan" not in {t.name for t in observe.server._tool_manager.list_tools()}
    with TestClient(observe.server.streamable_http_app(stateless_http=True, json_response=True)) as obs_client:
        assert obs_client.post("/operator/ultrasound-scan", json={"action": "start"}).status_code == 404


def test_scan_safety_gates_and_stop_or_land():
    estop_backend = _ready_mock()
    estop_backend.disruptions.estop_pressed = True
    res = estop_backend.ultrasound_scan("start")
    assert res.ok is False and res.status == "refused" and res.exit_code == 3

    down_backend = _ready_mock(stack_up=False)
    res = down_backend.ultrasound_scan("start")
    assert res.ok is False and res.status == "refused" and res.exit_code == 5

    active = _ready_mock()
    assert active.ultrasound_scan("start").ok is True
    assert active.execute_calibrate().exit_code == 6
    early, needs_confirm, _ = active.prepare_stop_or_land()
    assert early is None and needs_confirm is False
    stopped = active.execute_stop_or_land(land=False)
    assert stopped.ok and stopped.status == "cancelled"
    assert active.landed is True and active.active_scan.status == "cancelled"


async def test_ultrasound_scan_over_mcp_protocol():
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from tatbot_mcp.eval.runner import ephemeral_mcp_http_server

    backend = _ready_mock()
    with ephemeral_mcp_http_server(backend, profile="station", approval_mode="auto") as (url, _bundle):
        async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert "ultrasound_scan" in {t.name for t in tools.tools}
            for site in [None, "right_forearm", "ear:right"]:
                blocked = await session.call_tool("ultrasound_scan", {"action": "start", "site_id": site})
                assert blocked.structured_content["status"] == "refused"
                assert backend.active_scan is None and not _bundle.approval.records
            started = await session.call_tool("ultrasound_scan", {"action": "start", "site_id": "forearm:right"})
            assert started.structured_content["ok"] is True
            narrated = await session.call_tool("ultrasound_scan", {"action": "status"})
            assert "pass 1 of 4" in narrated.structured_content["narration"]
            stopped = await session.call_tool("ultrasound_scan", {"action": "stop"})
            assert stopped.structured_content["status"] == "stopped"


def test_zenoh_ultrasound_status_reads_pubsub_topic(monkeypatch):
    import socket
    import threading
    import time

    import zenoh
    from tatbot_mcp.backends import real as real_mod

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"tcp/127.0.0.1:{port}"
    cfg = zenoh.Config()
    cfg.insert_json5("mode", json.dumps("peer"))
    cfg.insert_json5("listen/endpoints", json.dumps([endpoint]))
    cfg.insert_json5("scouting/multicast/enabled", json.dumps(False))
    peer = zenoh.open(cfg)
    pub = peer.declare_publisher("tatbot/display/kiosk/ultrasound_status")
    stop = threading.Event()
    payload = json.dumps({
        "schema": "tatbot.kiosk-ultrasound/1",
        "kind": "status",
        "link": "streaming",
        "contact": 0.92,
        "source": "probe",
    }).encode("utf-8")

    def _spam() -> None:
        while not stop.is_set():
            pub.put(payload)
            stop.wait(0.03)

    thread = threading.Thread(target=_spam, daemon=True)
    thread.start()
    try:
        monkeypatch.setattr(real_mod, "_bus_endpoint", lambda _root: (endpoint, None))
        time.sleep(0.05)
        got = real_mod._zenoh_ultrasound_status(REPO_ROOT)
    finally:
        stop.set()
        thread.join(timeout=1.0)
        pub.undeclare()
        peer.close()
    assert got.get("link") == "streaming"
    assert got.get("contact") == 0.92
