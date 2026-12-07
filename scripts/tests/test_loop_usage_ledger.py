"""Tests for unified usage ledger, pause/drain wake gating, and 30% personal reserve floors."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/lib"))
sys.path.insert(0, str(REPO / "internal/loop"))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


LEDGER = _load("tatbot_usage_ledger_test", "internal/loop/usage_ledger.py")
COORD = _load("tatbot_coord_ctl_reserve_test", "internal/loop/coord_ctl.py")
AGENT = _load("tatbot_agent_pause_test", "scripts/lib/tatbot_agent.py")


def test_parse_stream_tokens_claude_codex_agy(tmp_path):
    claude_log = tmp_path / "claude.log"
    claude_log.write_text(
        json.dumps({"type": "result", "usage": {
            "input_tokens": 1000, "output_tokens": 200,
            "cache_read_input_tokens": 5000, "cache_creation_input_tokens": 400,
        }}) + "\n"
    )
    ct = LEDGER.parse_stream_tokens(claude_log, "claude")
    assert ct["input_tokens"] == 1000 and ct["output_tokens"] == 200
    assert LEDGER.weighted_tokens(**ct) == 1000 + 200 * 5 + 400 * 1.25 + 5000 * 0.1

    codex_log = tmp_path / "codex.log"
    codex_log.write_text(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 500, "output_tokens": 100, "cached_input_tokens": 200}}) + "\n")
    xt = LEDGER.parse_stream_tokens(codex_log, "codex")
    assert xt["input_tokens"] == 500 and xt["output_tokens"] == 100 and xt["cache_read_tokens"] == 200

    agy_log = tmp_path / "agy.log"
    agy_log.write_text(
        json.dumps({"event": "step_update", "step_update": {"step_index": 1, "state": "DONE", "usage": {
            "input_tokens": 800, "output_tokens": 150, "thinking_tokens": 50, "cache_read_tokens": 300,
        }}}) + "\n"
        + json.dumps({"event": "step_update", "step_update": {"step_index": 1, "state": "DONE", "usage": {
            "input_tokens": 800, "output_tokens": 150, "thinking_tokens": 50, "cache_read_tokens": 300,
        }}}) + "\n"
        + json.dumps({"event": "step_update", "step_update": {"step_index": 2, "state": "DONE", "usage": {
            "input_tokens": 200, "output_tokens": 100, "thinking_tokens": 0, "cache_read_tokens": 100,
        }}}) + "\n"
    )
    at = LEDGER.parse_stream_tokens(agy_log, "agy")
    assert at["input_tokens"] == 1000 and at["output_tokens"] == 300 and at["cache_read_tokens"] == 400


def test_concurrency_cap_trickle_clamps_budget():
    now = dt.datetime(2026, 12, 5, 12, 0, tzinfo=dt.UTC)
    far_reset = (now + dt.timedelta(hours=72)).isoformat().replace("+00:00", "Z")
    reading = {
        "codex": {"weekly_used_pct": 10.0, "resets_at": int((now + dt.timedelta(hours=72)).timestamp()), "reset_credits": []},
        "agy": {"gemini-5h": {"remaining": 0.99}, "gemini-weekly": {"remaining": 0.98, "resets": far_reset}},
        "claude": {"weekly_used_pct": 10.0, "status": "allowed", "resets_at": int((now + dt.timedelta(hours=72)).timestamp())},
    }
    adv = COORD.quota_advice(reading, now=now, concurrency_cap={"max_total": 2, "max_desk": 2})
    assert adv["concurrency"]["max_total"] == 2
    assert adv["concurrency"]["max_desk"] == 2
    assert adv["concurrency"]["capped_by_portfolio"] is True
    assert all(v <= 2 for v in adv["concurrency"]["by_provider"].values())


def test_portfolio_lead_cap_reached(tmp_path):
    leads_dir = tmp_path / "leads"
    leads_dir.mkdir()
    for i in range(16):
        (leads_dir / f"REM{i:02d}.md").write_text("<!-- tool=agy node=desk when=any after=none project=removal-tracing -->\n")
    leads = COORD.scan_leads(tmp_path)
    res = COORD.portfolio_status(tmp_path, leads, {"running": [], "finished": []}, compact=False)
    assert "removal-tracing" in res["lead_cap_reached"]
    assert res["projects"]["removal-tracing"]["at_cap"] is True
    assert "moving-skin" not in res["lead_cap_reached"]


def test_owner_note_and_priority_lead_sorting(tmp_path):
    leads_dir = tmp_path / "leads"
    leads_dir.mkdir()
    (leads_dir / "AAA-ROUTINE1.md").write_text("<!-- tool=agy node=desk when=any after=none project=moving-skin -->\n")
    created = COORD.add_owner_note(tmp_path, "dropped elbow to rest swings wide", project="moving-skin",
                                   priority="high", run_id="20261206T002545Z-node-78f1")
    assert created["id"].startswith("OWNER-")
    scanned = COORD.scan_leads(tmp_path)
    assert scanned["ready"][0]["id"] == created["id"]
    assert created["id"] in scanned["priority_ready"]
    assert "AAA-ROUTINE1" not in scanned["priority_ready"]


def test_classify_session_domains():
    assert LEDGER.classify_session("run tatbot-social-desk", cwd="/workspace/docs") == ("social", "social-desk")
    assert LEDGER.classify_session("update bd/sales/NOW.md") == ("sales", "bd")
    assert LEDGER.classify_session("experiments/2026-12-04-station-finetune-qwen4-inkling2") == (
        "experiments", "2026-12-04-station-finetune-qwen4-inkling2"
    )
    assert LEDGER.classify_session("work", branch="agent/n/cw-REM-WRIST-CAM2-1") == ("engineering", "removal-tracing")
    assert LEDGER.classify_session("debug random bug", cwd="/workspace/repo") == ("personal", "interactive")


def test_merge_entries_is_idempotent_and_keeps_larger_usage(tmp_path):
    p = tmp_path / "usage-ledger.jsonl"
    row1 = {"utc": "2026-12-05T10:00:00Z", "id": "s1", "source": "claude-transcript", "provider": "claude",
            "domain": "social", "project": "social-desk", "duration_s": 60, "weighted_tokens": 5000}
    assert LEDGER.merge_entries(p, [row1]) == 1
    assert LEDGER.merge_entries(p, [row1]) == 0
    row1_more = {**row1, "weighted_tokens": 12000}
    assert LEDGER.merge_entries(p, [row1_more]) == 1
    rows = LEDGER.load_ledger(p)
    assert len(rows) == 1 and rows[0]["weighted_tokens"] == 12000


def test_personal_reserve_floor_enforced_and_relaxed_within_24h():
    now = dt.datetime(2026, 12, 5, 12, 0, tzinfo=dt.UTC)
    far_reset = (now + dt.timedelta(hours=72)).isoformat().replace("+00:00", "Z")
    near_reset = (now + dt.timedelta(hours=12)).isoformat().replace("+00:00", "Z")
    reserve = {"floor_pct": 30.0, "relax_within_hours": 24.0}

    reading_far = {
        "codex": {"weekly_used_pct": 72.0, "resets_at": int((now + dt.timedelta(hours=72)).timestamp()), "reset_credits": []},
        "agy": {"gemini-5h": {"remaining": 0.9}, "gemini-weekly": {"remaining": 0.28, "resets": far_reset}},
        "claude": {"weekly_used_pct": 71.0, "status": "allowed", "resets_at": int((now + dt.timedelta(hours=72)).timestamp())},
    }
    adv_far = COORD.quota_advice(reading_far, now=now, personal_reserve=reserve)
    assert adv_far["codex_available"] is False
    assert adv_far["gemini_available"] is False
    assert adv_far["claude_available"] is False
    assert adv_far["pacing"]["claude"]["reserve_active"] is True

    reading_near = {
        "codex": {"weekly_used_pct": 72.0, "resets_at": int((now + dt.timedelta(hours=12)).timestamp()), "reset_credits": []},
        "agy": {"gemini-5h": {"remaining": 0.9}, "gemini-weekly": {"remaining": 0.28, "resets": near_reset}},
        "claude": {"weekly_used_pct": 71.0, "status": "allowed", "resets_at": int((now + dt.timedelta(hours=12)).timestamp())},
    }
    adv_near = COORD.quota_advice(reading_near, now=now, personal_reserve=reserve)
    assert adv_near["codex_available"] is True
    assert adv_near["gemini_available"] is True
    assert adv_near["claude_available"] is True
    assert adv_near["pacing"]["claude"]["reserve_active"] is False


def test_paused_coordinator_queues_completion_without_waking(tmp_path, monkeypatch):
    monkeypatch.setattr(AGENT, "PAUSED_DIR", tmp_path / "paused")
    monkeypatch.setattr(AGENT, "inbox_path", lambda: tmp_path / "inbox.json")
    monkeypatch.setattr(AGENT, "load_task", lambda name: {"prompt": "p", "mode": "auto"})
    fired = []
    monkeypatch.setattr(AGENT, "fire", lambda *args, **kwargs: fired.append(1) or {"started": True})
    AGENT._write_json(AGENT.pause_marker("coordinator"), {"paused_at": "2026-12-05T00:00:00+00:00"})

    args = SimpleNamespace(name="coordinator", completed="20261205T120000Z-node-abcd", retry=False)
    res = AGENT.dispatch(args)
    assert res["started"] is False
    assert "paused" in res["skipped"]
    assert fired == []
    inbox = json.loads((tmp_path / "inbox.json").read_text())
    assert "20261205T120000Z-node-abcd" in inbox["runs"]
