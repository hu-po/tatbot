"""The passive demo: an operator starts it, every arm cycle still asks for an OK, and a visitor, the red STOP, the
e-stop or a refusal pauses it at once and stops the demo's own arm work."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from starlette.testclient import TestClient
from tatbot_mcp.approval import ApprovalGate
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.real import CmdResult, RealBackend
from tatbot_mcp.demo_loop import PassiveDemo, SessionRobot, blocker
from tatbot_mcp.server import build_mcp_server
from tatbot_mcp.ui.app import create_ui_app
from tatbot_mcp.ui.session import KioskSession

REPO_ROOT = Path(__file__).resolve().parents[3]
UP = json.dumps({"arm": "xarm", "units": {"session": "active"}, "stack": {"safety": {"xarm": {"estop_ok": True, "landed": True}}}})


@contextmanager
def _mcp_server(backend: MockBackend | RealBackend, mode: str = "elicit"):
    bundle = build_mcp_server(backend, profile="station", approval=ApprovalGate(mode=mode))  # type: ignore[arg-type]
    app = bundle.server.streamable_http_app(stateless_http=False, json_response=False)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    deadline = time.time() + 10.0
    while not srv.started and time.time() < deadline:
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}/mcp", bundle
    finally:
        srv.should_exit = True
        th.join(timeout=5.0)


async def _hello(_messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
    return {"role": "assistant", "content": "Hello!"}


async def _until(client: httpx.AsyncClient, path: str, test, tries: int = 200) -> dict[str, Any]:
    for _ in range(tries):
        body = (await client.get(path)).json()
        if test(body):
            return body
        await asyncio.sleep(0.05)
    raise AssertionError(f"{path} never answered as expected: {body}")


async def test_the_demo_waits_for_the_operator_asks_each_ok_and_yields_to_a_visitor(tmp_path: Path):
    """Whole path: kiosk, MCP server and the mock arm. The demo never starts by itself; its drawing in the air waits
    for the operator's OK like any drawing; a visitor's message pauses it and stops its drawing."""
    backend = MockBackend()
    with _mcp_server(backend) as (mcp_url, bundle):
        session = KioskSession(mcp_url=mcp_url, model="mock-llm", completer=_hello)
        app = create_ui_app(session, station_dir=tmp_path)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://kiosk.local") as client:
            assert (await client.get("/api/demo")).json()["state"] == "idle"
            assert (await client.post("/api/demo", json={"action": "start", "preset": "anything"})).status_code == 409

            started = await client.post("/api/demo", json={"action": "start", "preset": "rehearse"})
            assert started.json()["state"] == "running"
            approval = (await _until(client, "/api/approvals", lambda b: b["pending"]))["pending"][0]
            assert backend.active_draw is None   # nothing moves before the OK
            await client.post(f"/api/approvals/{approval['id']}", json={"approve": True})
            await _until(client, "/api/state", lambda b: (b["live"].get("active_draw") or {}).get("status") == "running")
            assert backend.active_draw.rehearse is True and [r.approved for r in bundle.approval.records] == [True]

            reply = await client.post("/api/chat", json={"message": "hi robot"})
            assert reply.json()["reply"] == "Hello!"
            demo = (await client.get("/api/demo")).json()
            assert demo["state"] == "paused" and demo["reason"] == "visitor"
            assert backend.active_draw.status != "running"   # the demo's drawing stopped for the visitor
            assert (await client.post("/api/demo", json={"action": "stop"})).json()["state"] == "idle"


def _stack_down_real(tmp_path: Path, argvs: list[list[str]]) -> RealBackend:
    """The station between runs: a marker fitted, one short demo design ready, the arm's drawing stack stopped."""
    demo = tmp_path / "demo" / "demo-one"
    (demo / "jobs").mkdir(parents=True)
    (demo / "prepared").mkdir()
    (demo / "prepared" / "summary.json").write_text(json.dumps({"minutes": 2}))
    program = demo / "prepared" / "program.json"
    down = json.dumps({"arm": "xarm", "units": {"session": "inactive"}})

    def run(argv: list[str], _timeout: float) -> CmdResult:
        argvs.append(list(argv))
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "kasimir-felt-marker"}))
        if argv[0].endswith("station-demo"):
            return CmdResult(0, f"tatbot ros draw {program}\n" if "prepare" in argv else "demo-one: a demo\n")
        return CmdResult(0, down if argv[1:3] == ["ros", "status"] else json.dumps({"status": "no_run"}))

    return RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)


@pytest.mark.parametrize("mode", ["elicit", "operator"])
@pytest.mark.parametrize("arm", ["mock-awake", "real-stack-down"])
async def test_a_pause_while_the_demo_waits_for_its_ok_stops_and_never_asks_to_land(tmp_path: Path, arm: str, mode: str):
    """Review 2027-01-01: paused while its drawing waited for the operator's OK, the demo's stop asked to land an arm
    at rest (a stack that is down, or an awake arm): a landing OK popped up, the visitor waited 8 s, and the demo
    faulted as unsure the arm had stopped."""
    argvs: list[list[str]] = []
    backend: MockBackend | RealBackend
    if arm == "mock-awake":
        backend = MockBackend()
        backend.landed = False
    else:
        backend = _stack_down_real(tmp_path, argvs)
    with _mcp_server(backend, mode) as (mcp_url, bundle):
        session = KioskSession(mcp_url=mcp_url, model="mock-llm", completer=_hello)
        app = create_ui_app(session, station_dir=tmp_path)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://kiosk.local") as client:
            await client.post("/api/demo", json={"action": "start", "preset": "rehearse"})
            await _until(client, "/api/approvals", lambda b: b["pending"])
            assert getattr(backend, "_draw_pending", True)
            stops = getattr(backend, "_stops", 0)
            began = time.monotonic()
            demo = (await client.post("/api/demo", json={"action": "pause"})).json()
            assert time.monotonic() - began < 4.0
            assert demo["state"] == "paused" and demo["reason"] == "operator" and demo["message"] == ""
            await asyncio.sleep(0.2)
            assert "land" not in [r.action for r in bundle.approval.records]
            assert not (await client.get("/api/approvals")).json()["pending"]
            assert not any(a[1:4] == ["ros", "decide", "land"] for a in argvs)
            if isinstance(backend, RealBackend):
                assert backend._stops == stops + 1 and not backend._draw_pending
            else:
                assert backend.landed is False and backend.active_draw is None
            await client.post("/api/demo", json={"action": "stop"})


@pytest.mark.parametrize("arm", ["mock-awake", "real-stack-down"])
def test_the_demos_stop_with_no_drawing_pending_asks_nothing_and_lands_nothing(tmp_path: Path, arm: str):
    """Review 2027-01-01: once its OK was turned down, or before its drawing was prepared, the demo's stop found
    nothing to stop and asked to land an arm at rest: an OK popped up, or `ros decide land` ran unasked."""
    argvs: list[list[str]] = []
    backend = MockBackend() if arm == "mock-awake" else _stack_down_real(tmp_path, argvs)
    if isinstance(backend, MockBackend):
        backend.landed = False
    with _mcp_server(backend, "auto") as (mcp_url, bundle):
        robot = SessionRobot(KioskSession(mcp_url=mcp_url, model="mock-llm", completer=_hello),
                             show=lambda _place: None, place=lambda: None)
        stops = getattr(backend, "_stops", 0)
        said = asyncio.run(robot.stop_draw())
    assert said["ok"] is True and said["status"] == "cancelled"
    assert bundle.approval.records == [] and not any(a[1:3] == ["ros", "decide"] for a in argvs)
    if isinstance(backend, RealBackend):
        assert backend._stops == stops + 1 and not any(a[1:3] == ["ros", "status"] for a in argvs)
    else:
        assert backend.landed is False


def test_the_drawing_in_the_air_takes_turns_among_designs_it_may_draw_without_a_long_ok(tmp_path: Path):
    """Review 2027-01-01: the third turn chose a 22 min design, which the draw tool refuses without long_ok, and the
    demo stopped after two passes."""
    backend = MockBackend()
    with _mcp_server(backend) as (mcp_url, _bundle):
        session = KioskSession(mcp_url=mcp_url, model="mock-llm", completer=_hello)
        robot = SessionRobot(session, show=lambda _place: None, place=lambda: None)

        async def turns() -> list[str]:
            return [str((await robot.choose_design("silicone-arm", turn))["design"]) for turn in (1, 2, 3, 4)]

        chosen = asyncio.run(turns())
    assert len(set(chosen)) > 1
    for design in chosen:
        early, _, plan = backend.prepare_draw(design, in_air=True)
        assert early is None and plan is not None, (design, early)
        backend.discard_draw_plan(plan)


class FakeRobot:
    def __init__(self, scans: list[dict[str, Any]]) -> None:
        self.scans, self.calls = scans, []
        self.arm: dict[str, Any] = {"estop_ok": True, "latched": False}
        self.faults: list[str] = []
        self.reachable = True
        self.shown: list[str] = []
        self.busy_now = False
        self.stop_gate: asyncio.Event | None = None    # set: the scan's stop has answered
        self.draw_gate: asyncio.Event | None = None    # set: the server has answered the draw
        self.choose_gate: asyncio.Event | None = None  # set: a design is chosen

    async def live(self) -> dict[str, Any]:
        return {"arm": dict(self.arm), "faults": list(self.faults), "reachable": self.reachable}

    async def busy(self) -> bool:
        return self.busy_now

    async def scan(self, action: str, site: str | None = None) -> dict[str, Any]:
        self.calls.append((action, site))
        if action == "start":
            return {"ok": True, "status": "started", "narration": "Starting the scan."}
        if action == "stop":
            if self.stop_gate is not None:
                await self.stop_gate.wait()
            self.calls.append(("stopped", None))
            return {"ok": True, "status": "stopped"}
        return self.scans.pop(0) if self.scans else {"ok": True, "status": "running"}

    async def choose_design(self, place: str, turn: int) -> dict[str, Any]:
        self.calls.append(("choose", place))
        if self.choose_gate is not None:
            await self.choose_gate.wait()
        return {"ok": True, "design": "demo-one"}

    async def rehearse(self, design: str) -> dict[str, Any]:
        self.calls.append(("rehearse", design))
        if self.draw_gate is not None:
            await self.draw_gate.wait()
        return {"ok": True, "status": "started"}

    async def stop_draw(self) -> dict[str, Any]:
        self.calls.append(("stop_draw", None))
        return {"ok": True}

    async def turn_down_approvals(self) -> None:
        self.calls.append(("turn_down", None))

    def place(self) -> str | None:
        return "forearm-left"

    def show(self, place: str) -> None:
        self.shown.append(place)

    def pictures(self) -> list[str]:
        return []


async def _settle(demo: PassiveDemo, state: str) -> None:
    for _ in range(200):
        if demo.state == state:
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"demo is {demo.state}, not {state}")


async def test_an_estop_or_a_refusal_pauses_the_demo_and_stops_its_scan():
    robot = FakeRobot([{"ok": True, "status": "running"}] * 50)
    demo = PassiveDemo(robot, tick_s=0.01)
    await demo.start("scan")
    await asyncio.sleep(0.05)
    robot.arm["estop_ok"] = False
    await _settle(demo, "paused")
    assert demo.reason == "fault" and "emergency stop" in demo.message
    assert robot.calls[0] == ("start", "silicone-arm") and ("stop", None) in robot.calls
    await asyncio.sleep(0.05)
    assert demo.state == "paused"   # it never resumes an arm demo by itself

    robot = FakeRobot([{"ok": False, "status": "refused", "narration": "Fit the ultrasound probe first."}])
    demo = PassiveDemo(robot, tick_s=0.01)
    await demo.start("scan")
    await _settle(demo, "paused")
    assert demo.reason == "fault" and demo.message == "Fit the ultrasound probe first."
    assert [c[0] for c in robot.calls].count("start") == 1   # a refusal is not retried

    robot = FakeRobot([{"ok": True, "status": "running"}, {"ok": True, "status": "stopped"}])
    demo = PassiveDemo(robot, tick_s=0.01)
    await demo.start("scan")
    await _settle(demo, "paused")
    assert demo.reason == "fault" and "stopped" in demo.message
    assert [c[0] for c in robot.calls].count("start") == 1   # stopped elsewhere: it waits, and starts nothing more


async def test_a_visitor_resume_or_end_waits_for_a_faults_stop_of_the_scan():
    """Review 2027-01-01: the fault's stop ran outside the lock, so a visitor was told they had the arm, and Resume
    started a cycle, while the demo's scan was still being stopped."""
    robot = FakeRobot([{"ok": True, "status": "running"}] * 50)
    robot.stop_gate = asyncio.Event()
    demo = PassiveDemo(robot, tick_s=0.01)
    await demo.start("scan")
    await asyncio.sleep(0.05)
    robot.arm["latched"] = True
    while ("stop", None) not in robot.calls:
        await asyncio.sleep(0.005)
    visitor = asyncio.create_task(demo.heard())
    resumed = asyncio.create_task(demo.resume())
    await asyncio.sleep(0.05)
    assert not visitor.done() and not resumed.done() and robot.calls.count(("start", "silicone-arm")) == 1
    robot.arm["latched"] = False
    robot.stop_gate.set()
    await visitor
    assert (await resumed)["ok"] is True   # the operator's Resume: after the stop, not beside it
    await asyncio.sleep(0.03)
    starts = [i for i, call in enumerate(robot.calls) if call == ("start", "silicone-arm")]
    assert len(starts) == 2 and robot.calls.index(("stopped", None)) < starts[1]
    await demo.stop()


async def test_a_pause_while_its_drawing_is_being_started_tells_the_server_not_to_send_it():
    """Review 2027-01-01: paused while the server prepared or sent the drawing in the air, the demo saw no run and
    stopped nothing, and the arm began to draw after the visitor had the kiosk."""
    robot = FakeRobot([])
    robot.draw_gate = asyncio.Event()
    demo = PassiveDemo(robot, tick_s=0.01)
    await demo.start("rehearse")
    while ("rehearse", "demo-one") not in robot.calls:
        await asyncio.sleep(0.005)
    await demo.pause("visitor")
    assert ("turn_down", None) in robot.calls and ("stop_draw", None) in robot.calls

    robot = FakeRobot([])
    robot.choose_gate = asyncio.Event()
    demo = PassiveDemo(robot, tick_s=0.01)
    await demo.start("rehearse")
    while ("choose", "silicone-arm") not in robot.calls:
        await asyncio.sleep(0.005)
    await demo.pause("visitor")   # nothing asked of the arm yet: a stop would only ask to land it
    assert ("stop_draw", None) not in robot.calls and ("rehearse", "demo-one") not in robot.calls


def test_only_the_arms_own_stops_halt_the_demo():
    """Review 2027-01-01: a stack that is down, stickers out of view and an earlier visitor's failed run are in
    `faults`, and halted the showcase and the arm demos."""
    calm = {"arm": {"estop_ok": True, "latched": False}, "reachable": False,
            "faults": ["unreachable", "stack_down", "tracking_loss", "the page was never seen"]}
    assert blocker(calm, moves_arm=False) is None
    assert blocker({**calm, "reachable": True}, moves_arm=True) is None
    assert "does not answer" in (blocker(calm, moves_arm=True) or "")
    for arm in ({"estop_ok": False}, {"latched": True}, {"controller_error": True}, {"held_over_skin_reason": "x"}):
        assert blocker({"arm": arm, "reachable": True, "faults": []}, moves_arm=False) is not None


async def test_the_red_stop_pauses_the_demo_without_a_second_stop_of_its_work():
    robot = FakeRobot([])
    demo = PassiveDemo(robot, tick_s=0.01)
    await demo.start("rehearse")
    await asyncio.sleep(0.03)
    await demo.pause("stop")
    assert demo.state == "paused" and demo.reason == "stop"
    assert ("turn_down", None) in robot.calls and ("stop_draw", None) not in robot.calls
    await demo.stop()
    assert demo.state == "idle" and robot.shown[-1] == "forearm-left"   # the kiosk's place comes back

    robot = FakeRobot([{"ok": True, "status": "running"}] * 50)
    demo = PassiveDemo(robot, tick_s=0.01)
    await demo.start("scan")
    await asyncio.sleep(0.03)
    await demo.pause("stop")   # stop_or_land has stopped the scan: a second stop of it only races the first
    assert demo.reason == "stop" and ("stop", None) not in robot.calls
    await demo.stop()


async def test_the_showcase_moves_no_arm_and_comes_back_once_the_visitor_is_quiet():
    robot = FakeRobot([])
    now = [0.0]
    demo = PassiveDemo(robot, tick_s=0.01, quiet_s=60.0, clock=lambda: now[0])
    await demo.start("showcase")
    await asyncio.sleep(0.03)
    assert demo.doing and robot.shown == ["silicone-arm"]
    await demo.heard()
    assert demo.status()["state"] == "paused"
    now[0] = 61.0
    robot.busy_now = True   # the visitor's own drawing, scan or OK: the showcase does not cover it
    await demo.come_back()
    assert demo.state == "paused" and robot.shown == ["silicone-arm"]
    robot.busy_now = False
    await demo.come_back()
    assert demo.status()["state"] == "running"
    await demo.stop()
    assert not any(c[0] in ("start", "rehearse", "stop_draw") for c in robot.calls)


async def test_stop_or_pause_over_a_visitors_pause_keeps_the_showcase_paused():
    """Review 2027-01-01: the red STOP on a quiet, visitor-paused showcase started it again."""
    robot = FakeRobot([])
    now = [0.0]
    demo = PassiveDemo(robot, tick_s=0.01, quiet_s=60.0, clock=lambda: now[0])
    for reason in ("stop", "operator"):
        await demo.start("showcase")
        await asyncio.sleep(0.02)
        await demo.heard()
        now[0] += 61.0
        assert (await demo.pause(reason))["state"] == "paused"
        await demo.come_back()
        assert demo.state == "paused" and demo.reason == reason
        await demo.stop()


def test_a_fitted_marker_traces_a_demo_design_in_the_air_but_never_draws_it(tmp_path: Path):
    """Review 2027-01-01: with the station's marker on, the drawing in the air found no demo design, all of which are
    drawn in tattoo inks. In the air the marker dips and touches nothing; on the skin it is still refused."""
    demo = tmp_path / "demo" / "demo-one"
    (demo / "jobs").mkdir(parents=True)
    (demo / "prepared").mkdir()
    (demo / "prepared" / "summary.json").write_text(json.dumps({"minutes": 2}))
    program = demo / "prepared" / "program.json"

    def run(argv: list[str], _timeout: float) -> CmdResult:
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": "kasimir-felt-marker"}))
        if argv[0].endswith("station-demo"):
            return CmdResult(0, f"tatbot ros draw {program}\n" if "prepare" in argv else "demo-one: a demo\n")
        return CmdResult(0, UP if argv[1:3] == ["ros", "status"] else json.dumps({"status": "no_run"}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run)
    assert "demo-one" not in [d.name for d in real.designs().designs]   # a visitor is offered what it can draw
    assert [d.name for d in real.designs(in_air=True).designs if d.kind == "demo"] == ["demo-one"]
    early, _, plan = real.prepare_draw("demo-one", in_air=True)
    assert early is None and plan is not None
    early, _, plan = real.prepare_draw("demo-one")
    assert early is not None and "marker is fitted" in early.message and plan is None
    early, _, _ = real.prepare_draw("demo-one", in_air=True, dry_dips="M1")   # a dry dip goes into the ink caps
    assert early is not None and "marker is fitted" in early.message


def test_the_showcase_shows_the_stations_own_demo_pictures_only(tmp_path: Path):
    """Review 2027-01-01: a visitor's design of the same name, or a link out of the demo folder, was shown instead."""
    for root, words in (("demo", b"<svg>demo</svg>"), ("designs", b"<svg>visitor</svg>")):
        (tmp_path / root / "sun" / "acq").mkdir(parents=True)
        (tmp_path / root / "sun" / "acq" / "preview.svg").write_bytes(words)
    (tmp_path / "secret.svg").write_bytes(b"<svg>secret</svg>")
    (tmp_path / "demo" / "leak" / "acq").mkdir(parents=True)
    (tmp_path / "demo" / "leak" / "acq" / "preview.svg").symlink_to(tmp_path / "secret.svg")
    (tmp_path / "demo" / "notes.txt").write_text("not a design")
    app = create_ui_app(KioskSession(mcp_url="http://127.0.0.1:9/mcp", model="mock-llm", completer=_hello),
                        station_dir=tmp_path)
    handlers = next(r.endpoint.__self__ for r in app.routes if getattr(r, "path", "") == "/api/demo")
    assert handlers._demo_pictures() == ["sun"]
    with TestClient(app) as client:
        assert client.get("/api/preview/sun?from=demo").content == b"<svg>demo</svg>"
        assert client.get("/api/preview/sun").content == b"<svg>visitor</svg>"   # the chat's own pictures, as before
        assert client.get("/api/preview/leak?from=demo").status_code == 404
