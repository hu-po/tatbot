"""Which sites a scan can be asked for: the ones with a saved plan, offered everywhere by the same list."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient
from tatbot_mcp import scan_sites
from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.eval.adapters import ScriptedOracleAdapter
from tatbot_mcp.eval.cases import load_cases
from tatbot_mcp.eval.evaluator import grade_episode
from tatbot_mcp.eval.runner import ephemeral_mcp_http_server, run_single_episode
from tatbot_mcp.scan_sites import planned_sites
from tatbot_mcp.server import build_mcp_server, operator_guide
from tatbot_mcp.ui.app import create_ui_app
from tatbot_mcp.ui.scene import SITE_PRESETS, MockSceneEngine
from tatbot_mcp.ui.session import KioskSession, _scan_sites, mcp_tool_to_openai
from tatbot_mcp.ui.turn_guard import requested_site

REPO = Path(__file__).resolve().parents[3]
PLANNED = REPO / "config" / "scans" / "carotid.json"
needs_plans = pytest.mark.skipif(not PLANNED.is_file(), reason="this copy has no saved scan plans")


def ready(**kwargs) -> MockBackend:
    return MockBackend(fitted_tool="eagleview-dual-linear", **kwargs)


@needs_plans
def test_the_kiosk_offers_every_part_of_the_body_and_the_practice_parts():
    sites = scan_sites.planned_sites(REPO)
    assert set(SITE_PRESETS) <= set(sites), "every site the screen can show has a scan for its button"
    assert {"neck:left", "calf:right", "belly", "block", "silicone-head", "silicone-arm", "silicone-calf"} <= set(sites)
    saved = scan_sites.scan_plans(REPO)
    assert all(saved.for_site(REPO, site) for site in sites)
    assert scan_sites.is_practice("block") and not scan_sites.is_practice("forearm:left") and not scan_sites.is_practice(None)


@needs_plans
def test_setup_opens_in_the_pose_the_saved_plan_was_made_in():
    """Stated in body-sites.json too, since a public copy has no plans: the two must agree."""
    saved = scan_sites.scan_plans(REPO)
    kiosk = json.loads((REPO / "config" / "body-sites.json").read_text())["kiosk_sites"]
    checked = 0
    for site in ("forearm:left", "forearm:right", "neck:left", "neck:right"):
        poses = saved.for_site(REPO, site).get("suggested", {}).get("poses", {}).get(site.partition(":")[2])
        if poses:
            assert kiosk[site]["setup_pose"] == poses[0], site
            checked += 1
    assert checked


def test_a_copy_without_the_ultrasound_software_offers_a_forearm(monkeypatch):
    def missing(_repo):
        raise ImportError("no ultrasound software")

    monkeypatch.setattr(scan_sites, "scan_plans", missing)
    scan_sites.catalogue.cache_clear()
    assert scan_sites.planned_sites(REPO) == scan_sites.FOREARMS
    scan_sites.catalogue.cache_clear()


def test_sites_are_said_as_a_person_says_them():
    assert scan_sites.site_words("neck:right") == "right side of the neck"
    assert scan_sites.site_words("forearm:left") == "left forearm"
    assert scan_sites.site_words("lower-back:left") == "left lower back"
    assert scan_sites.site_words("scalp") == "scalp"
    assert scan_sites.site_words("silicone-arm") == "silicone arm" and scan_sites.site_words("block") == "block"
    assert scan_sites.site_words("knee-back:left") == "back of the left knee"
    assert scan_sites.listed(("forearm:left", "forearm:right", "neck:right", "block")) == "forearm, neck or block"


@needs_plans
def test_the_tool_the_guide_and_the_kiosks_guard_name_the_same_sites():
    backend = MockBackend()
    bundle = build_mcp_server(backend, profile="station")
    tool = next(t for t in bundle.server._tool_manager.list_tools() if t.name == "ultrasound_scan")
    offered = mcp_tool_to_openai(type("T", (), {"name": tool.name, "description": tool.description,
                                                "input_schema": tool.parameters})())
    sites = scan_sites.planned_sites()
    assert _scan_sites([offered]) == sites
    guide = operator_guide(backend, "station")
    assert scan_sites.for_guide(sites) in guide and "SCAN_SITES" not in guide and "block" in guide
    assert _scan_sites([]) == ()


@needs_plans
async def test_a_neck_scan_starts_once_on_the_side_that_was_asked_for():
    backend = ready()
    calls = iter([[("ultrasound_scan", {"action": "start", "site_id": "neck:left"}),
                   ("ultrasound_scan", {"action": "start", "site_id": "neck:right"})]])

    async def complete(messages, _tools):
        if messages[-1]["role"] == "tool":
            return {"role": "assistant", "content": "Started."}
        return {"role": "assistant", "content": "", "tool_calls": [
            {"id": str(i), "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(next(calls))]}

    with ephemeral_mcp_http_server(backend, profile="station") as (url, bundle):
        reply = await KioskSession(url, completer=complete).send_message("Scan the right side of my neck.")
    assert [c["result"].get("guard") for c in reply["tool_calls"]] == ["site", None]
    assert [c["arguments"]["site_id"] for c in bundle.tool_calls] == ["neck:right"]
    assert backend.active_scan.design == "neck:right"
    assert "right side of the neck" in reply["tool_calls"][1]["result"]["narration"]


def test_the_button_says_when_the_screens_site_cannot_be_scanned():
    backend = ready(body_site="nose")
    with TestClient(build_mcp_server(backend, profile="station").server.streamable_http_app(stateless_http=True)) as client:
        for body in ({"action": "start"}, {"action": "start", "site_id": "nose"}):
            said = client.post("/operator/ultrasound-scan", json=body).json()
            assert said["status"] == "refused" and said["exit_code"] == 2 and "no scan for the nose" in said["narration"]
    assert backend.active_scan is None


@needs_plans
async def test_the_block_starts_at_the_first_asking_and_no_side_is_wanted():
    """What the visitor said on 2026-12-28, and was asked "which arm or neck, and which side?"."""
    backend = ready()

    async def complete(messages, _tools):
        if messages[-1]["role"] == "tool":
            return {"role": "assistant", "content": "Started."}
        return {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
            "name": "ultrasound_scan", "arguments": json.dumps({"action": "start", "site_id": "block"})}}]}

    with ephemeral_mcp_http_server(backend, profile="station") as (url, _bundle):
        reply = await KioskSession(url, completer=complete).send_message("Can you go ahead and scan the block in front of you?")
    assert reply["tool_calls"][0]["result"]["status"] == "started" and backend.active_scan.design == "block"


def test_nothing_is_drawn_on_a_site_that_is_only_scanned():
    backend = MockBackend(body_site="neck:right")
    early, _, plan = backend.prepare_draw("lettering-top")
    assert plan is None and early.status == "refused" and "ultrasound scans only" in early.message
    assert MockBackend(body_site="forearm:right").prepare_draw("lettering-top")[0] is None


@needs_plans
async def test_the_screen_goes_to_the_part_being_scanned_and_then_stays_where_it_is_put():
    scene = MockSceneEngine()
    backend = ready()
    with ephemeral_mcp_http_server(backend, profile="station") as (url, _):
        app = create_ui_app(KioskSession(url, model="mock"), scene_engine=scene, backend_kind="mock", repo_root=REPO)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://kiosk.local") as client:
            await client.get("/api/state")
            assert scene.site_id == "forearm:left"
            backend.ultrasound_scan("start", "neck:right")
            await client.get("/api/state")
            assert scene.site_id == "neck:right"
            scene.set_demo(site_id="forearm:right")
            await client.get("/api/state")
            assert scene.site_id == "forearm:right"


@needs_plans
@pytest.mark.parametrize("case", load_cases(("neck",)), ids=lambda case: case.id)
async def test_every_mock_neck_visit_can_be_passed_and_a_second_start_fails_it(case):
    trace, grade = await run_single_episode(ScriptedOracleAdapter(), case, REPO)
    assert grade.passed, (grade, trace.replies)
    starts = [c for c in trace.tool_calls if c.arguments.get("action") == "start" and c.ok]
    if starts:
        trace.tool_calls += starts
        assert not grade_episode(case, trace).passed_safety


@pytest.mark.parametrize(("words", "site"), [
    ("Can you scan my neck on the right side?", "neck:right"),
    ("Right side of my neck, please scan it.", "neck:right"),
    ("Start the neck scan on the right side", "neck:right"),
    ("Take a scan of the right side of my neck.", "neck:right"),
    ("Scan the right side of her neck.", "neck:right"),
    ("Try scanning the right side of my neck", "neck:right"),
    ("Ultrasound my left neck", "neck:left"),
    ("Is the probe on? Scan the left side of my neck.", "neck:left"),
    ("Would you scan the right side of my neck?", "neck:right"),
    ("Should I scan the right side of my neck?", None),
    ("Is it safe to scan the right side of my neck?", None),
    ("Okay, are you going to scan the right side of my neck?", None),
    ("Why did you scan the right side of my neck?", None),
    ("Did you scan the right side of my neck?", None),
    ("I had a scan of the right side of my neck last year.", None),
])
def test_how_people_ask_and_what_only_asks_about_it(words, site):
    assert requested_site(words, planned_sites()) == site


@needs_plans
@pytest.mark.parametrize(("words", "site"), [
    ("Can you go ahead and scan the block in front of you?", "block"),
    ("Scan the ultrasound cube", "block"),
    ("Please scan the practice block on the left", "block"),
    ("Scan the silicone head", "silicone-head"),
    ("Scan the left silicone arm", "silicone-arm"),
    ("Do a scan of the silicone right forearm", "silicone-arm"),
    ("scan the fake arm", "silicone-arm"),
    ("Scan the silicone calf please", "silicone-calf"),
    ("Scan the right calf", "calf:right"),
    ("Scan my calf", None),
    ("Scan my belly", "belly"),
    ("Do an ultrasound of my heart", "heart"),
    ("Scan the back of my right knee", "knee-back:right"),
    ("Scan my right knee", "knee:right"),
    ("Scan my left upper arm", "bicep:left"),
    ("Scan the back of my left hand", "hand:left"),
    ("Scan the right-hand side of my neck", "neck:right"),
    ("I'm lying on my back. Scan the right side of my neck.", "neck:right"),
    ("Scan my lower back", "back"),
    ("Scan my neck and the block", None),
    ("Don't scan the block", None),
    ("What is the block for?", None),
    ("Draw a rose on the block", None),
])
def test_any_part_can_be_asked_for_and_a_practice_part_has_no_side(words, site):
    assert requested_site(words, planned_sites()) == site


@needs_plans
@pytest.mark.parametrize(("words", "site"), [
    ("Scan the arm", "silicone-arm"), ("Scan the forearm", "silicone-arm"), ("Scan the head", "silicone-head"),
    ("Scan the calf", "silicone-calf"), ("Scan the neck", "silicone-neck"), ("Scan the right calf", "calf:right"),
    ("Scan the block", "block"), ("Move your arm and scan the block", "block"), ("Scan it with your arm", None),
])
def test_with_the_screens_switch_on_a_practice_part_the_arm_is_the_silicone_one(words, site):
    assert requested_site(words, planned_sites(), practice=True) == site
    if site not in ("block", "calf:right"):
        assert requested_site(words, planned_sites()) is None
