"""Coordinator control plane (internal/loop/coord_ctl.py): leads, quota advice, pre-land guard, telemetry."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("loop_coord_ctl", REPO / "internal/loop/coord_ctl.py")
ctl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ctl)


def test_scan_leads_classifies_ready_and_blocked_against_done_and_main(tmp_path):
    (tmp_path / "leads/done").mkdir(parents=True)
    (tmp_path / "leads/README.md").write_text("# leads\n")
    (tmp_path / "leads/done/L0.md").write_text("done\n")
    (tmp_path / "leads/L1.md").write_text("<!-- tool=agy node=ci-jetson when=any after=none -->\nBody\n")
    (tmp_path / "leads/L2.md").write_text("<!-- tool=codex node=none when=any after=L0 -->\nBody\n")
    (tmp_path / "leads/L3.md").write_text("<!-- tool=codex node=none when=any after=T2 -->\nBody\n")
    (tmp_path / "leads/L4.md").write_text("<!-- tool=agy node=ci-jetson when=any after=UNLANDED -->\nBody\n")

    res = ctl.scan_leads(tmp_path, landed_refs={"abc1234 feat(sim2): add sim2-core-fast (T2)"})
    assert [r["id"] for r in res["ready"]] == ["L1", "L2", "L3"]
    assert [r["id"] for r in res["blocked"]] == ["L4"]
    assert res["blocked"][0]["waiting_on"] == ["UNLANDED"]
    assert res["need_more"] is True


def test_quota_advice_flags_codex_reset_and_gemini_headroom():
    reading = {
        "codex": {"weekly_used_pct": 98, "reset_credits": [{"id": "c1", "expires_at": "2026-12-01"}]},
        "agy": {"gemini-5h": {"remaining": 0.65}, "gemini-weekly": {"remaining": 0.40}},
    }
    advice = ctl.quota_advice(reading)
    assert advice["codex_should_spend_reset"] is True
    assert advice["codex_available"] is True
    assert advice["gemini_available"] is True

    low = {
        "codex": {"weekly_used_pct": 99, "reset_credits": []},
        "agy": {"gemini-5h": {"remaining": 0.25}, "gemini-weekly": {"remaining": 0.40}},
    }
    low_advice = ctl.quota_advice(low)
    assert low_advice["codex_available"] is False
    assert low_advice["gemini_available"] is False


def test_quota_advice_balances_providers_by_weekly_pacing_and_expiry():
    now = dt.datetime(2026, 11, 28, 18, 0, tzinfo=dt.UTC)
    # 6 days left in week -> target ~26%. Claude at 55% is "hot", Codex at 10% is "under", Gemini at 25% is "on_pace".
    six_days = int((now + dt.timedelta(days=6)).timestamp())
    reading = {
        "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "codex": {"weekly_used_pct": 10, "resets_at": six_days, "reset_credits": []},
        "agy": {"gemini-5h": {"remaining": 0.90}, "gemini-weekly": {"remaining": 0.75, "resets": "2026-12-04T18:00:00Z"}},
        "claude": {"weekly_used_pct": 55, "resets_at": six_days, "status": "allowed"},
    }
    advice = ctl.quota_advice(reading, now=now)
    assert advice["pacing"]["codex"]["pace_status"] == "under"
    assert advice["pacing"]["agy"]["pace_status"] == "on_pace"
    assert advice["pacing"]["claude"]["pace_status"] == "hot"
    assert advice["preferred_order"] == ["codex", "agy", "claude"]
    assert advice["throttled"] == ["claude"]
    assert advice["recommended"]["default"] == "codex"
    assert advice["recommended"]["review_of"] == {"codex": "agy", "agy": "codex", "claude": "codex"}

    # Expiring quota (< 1 day left, >= 15% remaining) jumps to the front as use_it_or_lose_it.
    soon = int((now + dt.timedelta(hours=12)).timestamp())
    reading["claude"] = {"weekly_used_pct": 60, "resets_at": soon, "status": "allowed"}
    expiring = ctl.quota_advice(reading, now=now)
    assert expiring["pacing"]["claude"]["pace_status"] == "use_it_or_lose_it"
    assert expiring["preferred_order"][0] == "claude"


def test_quota_advice_and_check_launch_enforce_fable_cap_and_skip_hot_reviewers(tmp_path):
    now = dt.datetime(2026, 11, 28, 22, 0, tzinfo=dt.UTC)
    five_days = int((now + dt.timedelta(days=5.5)).timestamp())
    reading = {
        "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "codex": {"weekly_used_pct": 40, "resets_at": five_days, "reset_credits": []},
        "agy": {"gemini-5h": {"remaining": 0.85}, "gemini-weekly": {"remaining": 0.65, "resets": "2026-12-04T15:00:00Z"}},
        "claude": {"weekly_used_pct": 47.0, "resets_at": five_days, "status": "allowed",
                   "fable_used_pct": 94.0, "fable_resets_at": five_days, "fable_status": "allowed_warning"},
    }
    # When configured for Fable, 94% Fable caps Claude even though seven_day is 47%, so agy reviews route to codex.
    fable_adv = ctl.quota_advice(reading, now=now, claude_model="claude-fable-5-2")
    assert fable_adv["claude_available"] is False
    assert fable_adv["claude_fable_available"] is False
    assert fable_adv["pacing"]["claude"]["pace_status"] == "capped"
    assert fable_adv["recommended"]["review_of"]["agy"] == "codex"

    # Missing fable_used_pct must never authorize Fable blind.
    blind = {**reading, "claude": {"weekly_used_pct": 20.0, "resets_at": five_days, "status": "allowed"}}
    blind_adv = ctl.quota_advice(blind, now=now, claude_model="claude-fable-5-2")
    assert blind_adv["claude_available"] is False

    # Opus uses seven_day (47% < 75%) and remains available while Fable is at 94%.
    opus_adv = ctl.quota_advice(reading, now=now, claude_model="claude-opus-5-5")
    assert opus_adv["claude_available"] is True and opus_adv["claude_fable_available"] is False

    # review_of skips a hot provider whenever a non-hot vendor exists.
    hot_codex = {
        "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "codex": {"weekly_used_pct": 60, "resets_at": five_days, "reset_credits": [{"id": "c1", "expires_at": "2026-12-01"}]},
        "agy": {"gemini-5h": {"remaining": 0.90}, "gemini-weekly": {"remaining": 0.70, "resets": "2026-12-04T15:00:00Z"}},
        "claude": {"weekly_used_pct": 25.0, "resets_at": five_days, "status": "allowed"},
    }
    hot_adv = ctl.quota_advice(hot_codex, now=now, claude_model="claude-opus-5-5")
    assert hot_adv["pacing"]["codex"]["pace_status"] == "hot"
    assert hot_adv["recommended"]["review_of"]["agy"] == "claude"

    # Mechanical check_launch refuses Fable at 94% (or >=50%), allows Opus at 47%, refuses Opus at 76%.
    fable_gate = ctl.check_launch("claude", "claude-fable-5-2", state=tmp_path,
                                  read_claude_fn=lambda include_fable=False: reading["claude"])
    assert fable_gate["allowed"] is False and "fable" in fable_gate["reason"]
    opus_gate = ctl.check_launch("claude", "claude-opus-5-5", state=tmp_path,
                                 read_claude_fn=lambda include_fable=False: reading["claude"])
    assert opus_gate["allowed"] is True
    opus_over = ctl.check_launch("claude", "claude-opus-5-5", state=tmp_path,
                                 read_claude_fn=lambda include_fable=False: {"weekly_used_pct": 76.0, "status": "allowed"})
    assert opus_over["allowed"] is False and "seven_day" in opus_over["reason"]


def test_concurrency_scales_with_pacing_and_reserves_gemini_orchestrator_floor():
    now = dt.datetime(2026, 11, 28, 23, 0, tzinfo=dt.UTC)
    five_days = int((now + dt.timedelta(days=5.5)).timestamp())
    six_days = int((now + dt.timedelta(days=6.15)).timestamp())
    # Gemini ahead of pace (negative slack), Codex & Claude hot.
    ahead = {
        "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "codex": {"weekly_used_pct": 42, "resets_at": six_days, "reset_credits": []},
        "agy": {"gemini-5h": {"remaining": 0.75}, "gemini-weekly": {"remaining": 0.60, "resets": "2026-12-04T15:00:00Z"}},
        "claude": {"weekly_used_pct": 48.0, "resets_at": five_days, "status": "allowed"},
    }
    adv_ahead = ctl.quota_advice(ahead, now=now, claude_model="claude-opus-5-5", coordinator_provider="agy")
    assert adv_ahead["gemini_min_weekly"] == ctl.GEMINI_MIN_WEEKLY_ORCHESTRATOR
    assert adv_ahead["concurrency"] == {
        "max_total": 4, "max_desk": 2,
        "by_provider": {"agy": 2, "claude": 1, "codex": 1},
        "evergreen_allowed": False,
    }
    # All three hot -> max_total=3, max_desk=1, evergreen off.
    all_hot = {**ahead, "agy": {"gemini-5h": {"remaining": 0.75}, "gemini-weekly": {"remaining": 0.50, "resets": "2026-12-04T15:00:00Z"}}}
    adv_hot = ctl.quota_advice(all_hot, now=now, claude_model="claude-opus-5-5", coordinator_provider="agy")
    assert adv_hot["concurrency"] == {
        "max_total": 3, "max_desk": 1,
        "by_provider": {"agy": 1, "claude": 1, "codex": 1},
        "evergreen_allowed": False,
    }
    # When Gemini drops to 15% remaining while hosting coordinator, Gemini workers cap out (20% floor);
    # when coordinator runs on Claude, Gemini stays available (8% floor).
    low_gem = {**ahead, "agy": {"gemini-5h": {"remaining": 0.80}, "gemini-weekly": {"remaining": 0.15, "resets": "2026-12-04T15:00:00Z"}}}
    assert ctl.quota_advice(low_gem, now=now, coordinator_provider="agy")["gemini_available"] is False
    assert ctl.quota_advice(low_gem, now=now, coordinator_provider="claude")["gemini_available"] is True

    # Fresh week (under pace on all 3): full 12 total / 8 desk concurrency + evergreen allowed.
    fresh = {
        "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "codex": {"weekly_used_pct": 5, "resets_at": five_days, "reset_credits": []},
        "agy": {"gemini-5h": {"remaining": 0.95}, "gemini-weekly": {"remaining": 0.95, "resets": "2026-12-04T15:00:00Z"}},
        "claude": {"weekly_used_pct": 5.0, "resets_at": five_days, "status": "allowed"},
    }
    adv_fresh = ctl.quota_advice(fresh, now=now, claude_model="claude-opus-5-5", coordinator_provider="agy")
    assert adv_fresh["concurrency"]["max_total"] == 12
    assert adv_fresh["concurrency"]["max_desk"] == 8
    assert adv_fresh["concurrency"]["evergreen_allowed"] is True


def test_quota_advice_paces_agy_3p_and_enforces_cross_vendor_family():
    now = dt.datetime(2026, 12, 1, 18, 0, tzinfo=dt.UTC)
    three_days = int((now + dt.timedelta(days=3)).timestamp())
    reading = {
        "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "codex": {"weekly_used_pct": 91, "resets_at": three_days, "reset_credits": []},
        "agy": {
            "gemini-5h": {"remaining": 0.90, "resets": "2026-12-01T21:00:00Z"},
            "gemini-weekly": {"remaining": 0.82, "resets": "2026-12-08T06:00:00Z"},
            "3p-5h": {"remaining": 1.0, "resets": "1970-01-01T00:00:00Z"},
            "3p-weekly": {"remaining": 1.0, "resets": "1970-01-01T00:00:00Z"},
        },
        "claude": {"weekly_used_pct": 65.0, "resets_at": three_days, "status": "allowed"},
    }
    adv = ctl.quota_advice(reading, now=now, claude_model="claude-opus-5-5", coordinator_provider="agy",
                           agy_3p_model="claude-opus-5-5-high")
    # Epoch-0 reset on an untouched 3p window paces as a fresh 7-day week ("under", slack=15, not use_it_or_lose_it).
    assert adv["agy_3p_available"] is True
    assert adv["pacing"]["agy-3p"]["pace_status"] == "under"
    assert adv["pacing"]["agy-3p"]["days_left"] is None
    assert adv["pacing"]["agy-3p"]["slack_pct"] == ctl.PACE_START_PCT
    # Concurrency is capped at AGY_3P_MAX_CONCURRENCY (2) even when under pace.
    assert adv["concurrency"]["by_provider"]["agy-3p"] == ctl.AGY_3P_MAX_CONCURRENCY
    assert adv["preferred_order"][0] == "agy-3p"
    # Cross-vendor review: agy-3p (Anthropic) reviews agy & codex, but never self-reviews claude.
    assert adv["recommended"]["review_of"]["agy"] == "agy-3p"
    assert adv["recommended"]["review_of"]["codex"] == "agy-3p"
    assert adv["recommended"]["review_of"]["claude"] == "agy"
    assert adv["recommended"]["review_of"]["agy-3p"] == "agy"

    # Low 3p-5h (<0.30) or low 3p-weekly (<0.08) caps agy-3p cleanly.
    low_5h = {**reading, "agy": {**reading["agy"], "3p-5h": {"remaining": 0.20, "resets": "2026-12-01T21:00:00Z"}}}
    adv_low = ctl.quota_advice(low_5h, now=now, claude_model="claude-opus-5-5", agy_3p_model="claude-opus-5-5-high")
    assert adv_low["agy_3p_available"] is False
    assert adv_low["concurrency"]["by_provider"]["agy-3p"] == 0
    assert adv_low["recommended"]["review_of"]["agy"] == "claude"

    # Mechanical check_launch gates agy and agy-3p against 5h and weekly floors.
    ok_3p = ctl.check_launch("agy-3p", read_agy_fn=lambda: reading["agy"])
    assert ok_3p["allowed"] is True
    bad_3p = ctl.check_launch("agy-3p", read_agy_fn=lambda: low_5h["agy"])
    assert bad_3p["allowed"] is False and "3p-5h" in bad_3p["reason"]
    low_gw = {**reading["agy"], "gemini-weekly": {"remaining": 0.05}}
    bad_gem = ctl.check_launch("agy", read_agy_fn=lambda: low_gw)
    assert bad_gem["allowed"] is False and "gemini-weekly" in bad_gem["reason"]


def test_launch_worker_uses_systemd_run_and_enforces_lock_and_quota_gates(tmp_path, monkeypatch):
    import fcntl
    import subprocess

    wt = tmp_path / "cw-DEMO1"
    (wt / "internal/loop").mkdir(parents=True)
    (wt / "internal/loop/coordinator-worker.sh").write_text("#!/bin/sh\n")
    brief = tmp_path / "brief.md"
    brief.write_text("Do work.\n")
    state = tmp_path / "state"
    state.mkdir()

    # 1. Capped Fable refuses with EXIT_GATE before calling systemd-run.
    code, res = ctl.launch_worker(
        wt, "claude", brief, model="claude-fable-5-2", state=state,
        read_claude_fn=lambda include_fable=False: {"weekly_used_pct": 48.0, "status": "allowed",
                                                    "fable_used_pct": 96.0, "fable_status": "allowed_warning"},
    )
    assert code == ctl.EXIT_GATE and res["launched"] is False

    # 2. Held worktree lock refuses with EXIT_BUSY before spawning.
    lock_path = state / "locks" / f"{wt.name}.lock"
    lock_path.parent.mkdir(parents=True)
    with lock_path.open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code_busy, res_busy = ctl.launch_worker(wt, "codex", brief, state=state)
        assert code_busy == ctl.EXIT_BUSY and res_busy["launched"] is False

    # 3. Clean launch invokes systemd-run --user --collect with a tatbot-cw-* unit.
    seen = {}

    def fake_run(argv, **kwargs):
        if argv[:2] == ["git", "-C"]:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="")
        seen["argv"] = argv
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(ctl.subprocess, "run", fake_run)
    agy_ok = {"gemini-5h": {"remaining": 0.9}, "gemini-weekly": {"remaining": 0.8},
              "3p-5h": {"remaining": 0.2}, "3p-weekly": {"remaining": 0.8}}
    code_3p_gate, res_3p_gate = ctl.launch_worker(wt, "agy-3p", brief, state=state, read_agy_fn=lambda: agy_ok)
    assert code_3p_gate == ctl.EXIT_GATE and res_3p_gate["launched"] is False
    code_ok, res_ok = ctl.launch_worker(wt, "agy", brief, access="full", cap_h=2, name="DEMO1", state=state,
                                        read_agy_fn=lambda: agy_ok)
    assert code_ok == 0 and res_ok["launched"] is True and res_ok["mode"] == "systemd"
    assert res_ok["unit"].startswith("tatbot-cw-demo1-")
    assert seen["argv"][:4] == ["systemd-run", "--user", "--quiet", "--collect"]
    assert "--setenv=TATBOT_WORKER_ACCESS=full" in seen["argv"]


def test_preland_enforces_park_always_land_limits_and_review():
    cfg = ctl.load_config()
    ok = ctl.check_preland(["python/tatbot_sim2/src/foo.py"], 50, 10, cfg)
    assert ok["landable"] is True and ok["needs_cross_vendor_review"] is False

    always_ok = ctl.check_preland(["ros/tatbot_hardware/test/test_x.py"], 30, 0, cfg)
    assert always_ok["landable"] is True and always_ok["needs_cross_vendor_review"] is True

    parked = ctl.check_preland(["internal/loop/config.json"], 5, 0, cfg)
    assert parked["landable"] is False and "internal/loop/config.json" in parked["parked_files"]

    over_evergreen = ctl.check_preland(["scripts/lib/foo.py"], 450, 0, cfg, evergreen=True)
    assert over_evergreen["landable"] is False and "over limit 400" in over_evergreen["reasons"][0]

    over_files = ctl.check_preland([f"docs/f{i}.md" for i in range(13)], 13, 0, cfg)
    assert over_files["landable"] is False and "13 files changed" in over_files["reasons"][0]


def test_telemetry_append_and_summarize_filters_by_window(tmp_path):
    now = dt.datetime(2026, 11, 25, 16, 0, tzinfo=dt.UTC)
    ctl.append_telemetry({"kind": "worker", "provider": "codex", "exit_code": 0, "duration_s": 120.0,
                          "utc": "2026-11-25T15:00:00Z"}, tmp_path)
    ctl.append_telemetry({"kind": "worker", "provider": "agy", "exit_code": 1, "duration_s": 60.0,
                          "utc": "2026-11-24T15:00:00Z"}, tmp_path)
    ctl.append_telemetry({"kind": "panel", "ok": True, "duration_s": 200.0,
                          "utc": "2026-11-01T00:00:00Z"}, tmp_path)

    summary = ctl.summarize_telemetry(tmp_path, days=7, now=now)
    assert summary["total"] == 2
    assert summary["by_kind"]["worker"] == {"count": 2, "ok": 1, "failed": 1, "avg_duration_s": 90.0}
    assert summary["by_provider"] == {"agy": {"count": 1, "ok": 0, "failed": 1},
                                      "codex": {"count": 1, "ok": 1, "failed": 0}}


def test_hydrate_worker_reads_provider_branch_and_report_from_meta(tmp_path):
    run_dir = tmp_path / "coordinator-worker/20261125T160000Z-agent-1234"
    run_dir.mkdir(parents=True)
    (run_dir / "meta.json").write_text('{"key":{"provider":"codex","model":"gpt-6.2-astra","branch":"agent/a/cw-X"},"exit_code":0}')
    (run_dir / "report.md").write_text("done\n")
    item = ctl._hydrate_worker({"run_id": "20261125T160000Z-agent-1234", "ended_at": "2026-11-25T16:10:00Z"}, tmp_path)
    assert item["provider"] == "codex" and item["model"] == "gpt-6.2-astra" and item["branch"] == "agent/a/cw-X" and item["has_report"] is True


def test_gc_state_archives_evergreen_and_prunes_old_backups(tmp_path):
    import os

    header = "# evergreen\n\n"
    rows = [f"2026-11-24 | bugs | docs | codex | r{i} | dropped" for i in range(80)]
    (tmp_path / "evergreen.md").write_text(header + "\n".join(rows) + "\n")
    old_ts = 1_000_000.0
    now_ts = old_ts + 10 * 86400
    for i in range(12):
        p = tmp_path / f"current.prev-{i}.md"
        p.write_text("old")
        os.utime(p, (old_ts + i, old_ts + i))
    (tmp_path / "briefs").mkdir()
    b = tmp_path / "briefs/old.md"
    b.write_text("brief")
    os.utime(b, (old_ts, old_ts))

    scratch = [f"{prefix}-job.{ext}" for prefix in ("check", "land") for ext in ("log", "done")]
    protected = ["current.md", "check-job.sh", "land-job.json", "other.log", "check-recent.log"]
    for name in scratch + protected:
        path = tmp_path / name
        path.write_text(name)
        stamp = now_ts - (2 if name == "check-recent.log" else 4) * 86400
        os.utime(path, (stamp, stamp))

    preview = ctl.gc_state(tmp_path, now=now_ts, dry_run=True)
    assert preview["pruned_files"] == 7 and all((tmp_path / name).exists() for name in scratch)
    res = ctl.gc_state(tmp_path, now=now_ts)
    assert res["archived_evergreen_rows"] == 30 and res["pruned_files"] == 7
    assert all((tmp_path / name).is_file() for name in protected)
    assert not any((tmp_path / name).exists() for name in scratch)
    assert len((tmp_path / "evergreen-archive.md").read_text().splitlines()) == 30
    assert len((tmp_path / "evergreen.md").read_text().splitlines()) == 52
    assert not b.exists() and len(list(tmp_path.glob("current.prev-*.md"))) == 10


def test_next_evergreen_picks_unvisited_pair(tmp_path):
    repo_key = next(iter(ctl.load_config()["repos"]))
    cfg = {"repos": {repo_key: {"areas": ["docs", "scripts/lib"]}}}
    (tmp_path / "evergreen.md").write_text("2026-11-25 | bugs | docs | codex | r1 | ok\n")
    nxt = ctl.next_evergreen(tmp_path, cfg)
    assert nxt["next_lane"] == "bugs" and nxt["next_area"] == "scripts/lib"


def test_models_cli_sets_and_resets_overrides(tmp_path, monkeypatch, capsys):
    import json

    monkeypatch.setattr(ctl, "STATE", tmp_path)
    assert ctl.main(["models", "set", "coordinator", "agy", "gemini-4-neon-high"]) == 0
    assert json.loads(capsys.readouterr().out)["value"]["provider"] == "agy"
    assert ctl.main(["models", "set", "council", "fast", "codex:gpt-6.2-astra:high", "agy:gemini-4-neon-high:none"]) == 0
    assert len(json.loads(capsys.readouterr().out)["value"]) == 2
    assert ctl.main(["models", "reset"]) == 0
    assert json.loads(capsys.readouterr().out)["reset"] is True


def test_scan_workers_keeps_running_behind_many_finished_and_filters_stale(tmp_path, monkeypatch):
    import json
    import os
    import sys

    sys.path.insert(0, str(REPO / "scripts/lib"))
    import tatbot_runlog

    now = dt.datetime.now(dt.UTC).replace(microsecond=0)
    node = tatbot_runlog._node()

    def _iso(delta_h: float) -> str:
        return (now - dt.timedelta(hours=delta_h)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _rid(delta_h: float, suffix: str) -> str:
        return f"{(now - dt.timedelta(hours=delta_h)).strftime('%Y%m%dT%H%M%SZ')}-agent-{suffix}"

    ancient_dead = _rid(72.0, "dead")
    ancient_recycled = _rid(30.0, "old1")
    recent_crashed = _rid(1.0, "crsh")
    live_long = _rid(3.0, "long")

    live_dir = tmp_path / "coordinator-worker" / live_long
    live_dir.mkdir(parents=True)
    (live_dir / "meta.json").write_text(json.dumps({
        "status": "running",
        "started_at": _iso(3.0),
        "node": {"hostname": node, "pid": os.getpid()},
        "key": {"provider": "codex", "model": "gpt-6.2-astra", "branch": "agent/a/cw-LONG"},
    }))

    rows = [
        {"run_id": ancient_dead, "workflow": "coordinator-worker", "status": "running",
         "node": node, "pid": 999_999_999, "started_at": _iso(72.0), "ended_at": None},
        {"run_id": ancient_recycled, "workflow": "coordinator-worker", "status": "running",
         "node": node, "pid": os.getpid(), "started_at": _iso(30.0), "ended_at": None},
        {"run_id": live_long, "workflow": "coordinator-worker", "status": "running",
         "node": node, "pid": os.getpid(), "started_at": _iso(3.0), "ended_at": None},
        {"run_id": recent_crashed, "workflow": "coordinator-worker", "status": "running",
         "node": node, "pid": 999_999_999, "started_at": _iso(1.0), "ended_at": None},
    ]
    for i in range(25):
        age_h = 2.5 - i * 0.08
        rid = _rid(age_h, f"f{i:03x}")
        rows.append({
            "run_id": rid, "workflow": "coordinator-worker", "status": "ok",
            "node": node, "pid": 999_999_999, "started_at": _iso(age_h),
            "ended_at": _iso(max(age_h - 0.02, 0.0)), "exit_code": 0,
        })
    rows.sort(key=lambda r: r["started_at"])

    monkeypatch.setattr(tatbot_runlog, "index_runs", lambda workflow=None: list(rows) if workflow == "coordinator-worker" else [])
    monkeypatch.setattr(tatbot_runlog, "log_root", lambda cfg=None: tmp_path)
    monkeypatch.setattr(tatbot_runlog, "_boot_time", lambda: 0.0)

    res = ctl.scan_workers(limit=20, now=now)
    assert res["running_count"] == 1
    assert [w["run_id"] for w in res["running"]] == [live_long]
    assert res["running"][0]["provider"] == "codex"
    assert res["running"][0]["branch"] == "agent/a/cw-LONG"
    assert len(res["finished"]) == 20
    assert res["finished"][0]["run_id"].endswith("-f018")
    all_ids = {w["run_id"] for w in res["running"] + res["finished"]}
    assert not ({ancient_dead, ancient_recycled, recent_crashed} & all_ids)


def test_scan_checks_and_wake_snapshot_report_active_checks(tmp_path, monkeypatch):
    import json
    import os
    import sys

    sys.path.insert(0, str(REPO / "scripts/lib"))
    import tatbot_runlog

    now = dt.datetime.now(dt.UTC).replace(microsecond=0)
    node = tatbot_runlog._node()

    def _iso(delta_h: float) -> str:
        return (now - dt.timedelta(hours=delta_h)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _rid(delta_h: float, suffix: str) -> str:
        return f"{(now - dt.timedelta(hours=delta_h)).strftime('%Y%m%dT%H%M%SZ')}-agent-{suffix}"

    stale_chk = _rid(48.0, "oldc")
    live_chk = _rid(2.0, "live")
    live_dir = tmp_path / "coordinator-check" / live_chk
    live_dir.mkdir(parents=True)
    (live_dir / "meta.json").write_text(json.dumps({
        "status": "running",
        "started_at": _iso(2.0),
        "ended_at": None,
        "exit_code": None,
        "node": {"hostname": node, "pid": os.getpid()},
        "cmd": {"argv": ["bash", "/tmp/run-sim2core.sh"]},
        "git": {"branch": "agent/a/coordinator-test", "sha": "029729f1a90913b8", "short": "029729f"},
    }))

    check_rows = [
        {"run_id": stale_chk, "workflow": "coordinator-check", "status": "running",
         "node": node, "pid": 999_999_999, "started_at": _iso(48.0), "ended_at": None},
        {"run_id": live_chk, "workflow": "coordinator-check", "status": "running",
         "node": node, "pid": os.getpid(), "started_at": _iso(2.0), "ended_at": None},
    ]
    for i in range(12):
        age_h = 1.5 - i * 0.1
        rid = _rid(age_h, f"c{i:03x}")
        cdir = tmp_path / "coordinator-check" / rid
        cdir.mkdir(parents=True)
        (cdir / "meta.json").write_text(json.dumps({
            "status": "ok",
            "started_at": _iso(age_h),
            "ended_at": _iso(max(age_h - 0.05, 0.0)),
            "exit_code": 0,
            "cmd": {"argv": ["scripts/check", "lint-py"]},
            "git": {"branch": "agent/a/coordinator-test", "sha": f"aaaa{i:04x}", "short": f"aaaa{i:03x}"},
        }))
        check_rows.append({
            "run_id": rid, "workflow": "coordinator-check", "status": "ok",
            "node": node, "pid": 999_999_999, "started_at": _iso(age_h),
            "ended_at": _iso(max(age_h - 0.05, 0.0)), "exit_code": 0,
        })
    check_rows.sort(key=lambda r: r["started_at"])

    def _fake_index_runs(workflow=None):
        if workflow == "coordinator-check":
            return list(check_rows)
        return []

    monkeypatch.setattr(tatbot_runlog, "index_runs", _fake_index_runs)
    monkeypatch.setattr(tatbot_runlog, "log_root", lambda cfg=None: tmp_path)
    monkeypatch.setattr(tatbot_runlog, "_boot_time", lambda: 0.0)

    res = ctl.scan_checks(limit=10, now=now)
    assert res["running_count"] == 1
    assert len(res["finished"]) == 10
    active = res["running"][0]
    assert active["run_id"] == live_chk
    assert active["argv"] == ["bash", "/tmp/run-sim2core.sh"]
    assert active["command"] == "bash /tmp/run-sim2core.sh"
    assert active["branch"] == "agent/a/coordinator-test"
    assert active["sha"] == "029729f1a90913b8"
    assert active["exit_code"] is None and active["ended_at"] is None
    assert res["finished"][0]["exit_code"] == 0 and res["finished"][0]["ended_at"] is not None

    monkeypatch.setattr(ctl, "_recent_main_subjects", lambda repo: set())
    monkeypatch.setattr(ctl, "merged_agent_branches", lambda repo: [])
    monkeypatch.setattr(ctl.rig_queue, "status_report", lambda state, ts, *, compact: {})
    snap = ctl.wake_snapshot(tmp_path, REPO, include_quota=False)
    assert snap["checks"]["running_count"] == 1
    assert snap["checks"]["running"][0]["run_id"] == live_chk


def test_scan_workflow_handles_out_of_order_rows_corrupt_meta_and_prefix_workflows(tmp_path, monkeypatch):
    import json
    import os
    import sys

    sys.path.insert(0, str(REPO / "scripts/lib"))
    import tatbot_runlog

    now = dt.datetime(2026, 11, 27, 21, 0, tzinfo=dt.UTC)
    node = tatbot_runlog._node()

    def _iso(delta_h: float) -> str:
        return (now - dt.timedelta(hours=delta_h)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _rid(delta_h: float, suffix: str) -> str:
        return f"{(now - dt.timedelta(hours=delta_h)).strftime('%Y%m%dT%H%M%SZ')}-agent-{suffix}"

    live_after_legacy = _rid(2.0, "live")
    legacy_old = _rid(48.0, "leg1")
    recent_done = _rid(0.5, "done")
    old_meta_done = _rid(36.0, "mdon")
    meta_only_live = "no-date-live-meta"
    undatable_remote = "no-date-remote"
    malformed_stale = "no-date-stale"
    prefix_extra = _rid(1.0, "extr")
    list_meta = _rid(0.2, "list")

    # meta.json containing a JSON list instead of an object must not crash status.
    (tmp_path / "coordinator-check" / list_meta).mkdir(parents=True)
    (tmp_path / "coordinator-check" / list_meta / "meta.json").write_text("[]")

    # Old start missing terminal index row, with valid ended_at in meta.json.
    (tmp_path / "coordinator-check" / old_meta_done).mkdir(parents=True)
    (tmp_path / "coordinator-check" / old_meta_done / "meta.json").write_text(
        json.dumps({"started_at": _iso(36.0), "ended_at": _iso(35.0), "exit_code": 0})
    )

    # Live run whose started_at exists only in meta.json.
    (tmp_path / "coordinator-check" / meta_only_live).mkdir(parents=True)
    (tmp_path / "coordinator-check" / meta_only_live / "meta.json").write_text(
        json.dumps({"started_at": _iso(1.0), "node": {"hostname": node, "pid": os.getpid()}})
    )

    # Malformed index started_at must fall through to stale meta.json started_at (and exclude it).
    (tmp_path / "coordinator-check" / malformed_stale).mkdir(parents=True)
    (tmp_path / "coordinator-check" / malformed_stale / "meta.json").write_text(
        json.dumps({"started_at": _iso(30.0), "node": {"hostname": "other-node", "pid": 1234}})
    )

    # Unreadable run directory must not raise PermissionError.
    no_perm_dir = tmp_path / "coordinator-check" / recent_done
    no_perm_dir.mkdir(parents=True)
    (no_perm_dir / "meta.json").write_text(json.dumps({"exit_code": 0}))
    os.chmod(no_perm_dir, 0o000)

    # Ordered oldest->newest as index_runs() returns; reversed scan hits recent_done & legacy_old first.
    rows = [
        {"run_id": live_after_legacy, "workflow": "coordinator-check", "status": "running",
         "node": node, "pid": os.getpid(), "started_at": _iso(2.0), "ended_at": None},
        {"run_id": meta_only_live, "workflow": "coordinator-check", "status": "running",
         "node": node, "pid": os.getpid(), "started_at": None, "ended_at": None},
        {"run_id": undatable_remote, "workflow": "coordinator-check", "status": "running",
         "node": "other-node", "pid": 4321, "started_at": None, "ended_at": None},
        {"run_id": malformed_stale, "workflow": "coordinator-check", "status": "running",
         "node": "other-node", "pid": 1234, "started_at": "not-a-timestamp", "ended_at": None},
        {"run_id": prefix_extra, "workflow": "coordinator-check-extra", "status": "running",
         "node": node, "pid": os.getpid(), "started_at": _iso(1.0), "ended_at": None},
        {"run_id": old_meta_done, "workflow": "coordinator-check", "status": "running",
         "node": node, "pid": 999_999_999, "started_at": _iso(36.0), "ended_at": None},
        {"run_id": legacy_old, "workflow": "coordinator-check", "status": "ok",
         "node": node, "pid": 999_999_999, "started_at": _iso(48.0), "ended_at": _iso(0.3), "exit_code": 0},
        {"run_id": list_meta, "workflow": "coordinator-check", "status": "ok",
         "node": node, "pid": 999_999_999, "started_at": _iso(0.2), "ended_at": _iso(0.1), "exit_code": 0},
        {"run_id": recent_done, "workflow": "coordinator-check", "status": "ok",
         "node": node, "pid": 999_999_999, "started_at": _iso(0.5), "ended_at": _iso(0.4), "exit_code": 0},
    ]

    monkeypatch.setattr(tatbot_runlog, "index_runs", lambda workflow=None: list(rows))
    monkeypatch.setattr(tatbot_runlog, "log_root", lambda cfg=None: tmp_path)
    monkeypatch.setattr(tatbot_runlog, "_boot_time", lambda: 0.0)

    try:
        res_cap1 = ctl.scan_checks(limit=1, now=now)
        assert [r["run_id"] for r in res_cap1["running"]] == [meta_only_live, live_after_legacy]
        assert len(res_cap1["finished"]) == 1
        assert res_cap1["finished"][0]["run_id"] == recent_done

        res_cap5 = ctl.scan_checks(limit=5, now=now)
        assert [r["run_id"] for r in res_cap5["running"]] == [meta_only_live, live_after_legacy]
        assert old_meta_done in [r["run_id"] for r in res_cap5["finished"]]
        assert list_meta in [r["run_id"] for r in res_cap5["finished"]]
        seen_all = {r["run_id"] for r in res_cap5["running"] + res_cap5["finished"]}
        assert not ({undatable_remote, malformed_stale, prefix_extra} & seen_all)
    finally:
        os.chmod(no_perm_dir, 0o755)

def test_wake_snapshot_compact_stays_under_10kb_with_large_state(tmp_path, monkeypatch, capsys):
    import tatbot_runlog

    leads = tmp_path / "leads"
    leads.mkdir()
    for i in range(80):
        after = "MISSING,NEXT" if i % 2 else "none"
        (leads / f"LEAD{i:02}.md").write_text(f"<!-- tool=agy node=ci-general when=any after={after} -->")
    done = tmp_path / "rig/done"
    done.mkdir(parents=True)
    for i in range(10):
        (done / f"20261125T00{i:02}00Z-drop.md").write_text("case\n\ndropped by the panel (vote)\n- reason one\n\n" + "reason " * 80)

    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    workers = [{"run_id": f"worker-{i}", "started_at": now, "ended_at": now if i < 25 else None,
                "branch": f"agent/test/LEAD{i}", "provider": "agy", "model": "worker-model"} for i in range(30)]
    checks = [{"run_id": f"check-{i}", "ended_at": now, "argv": ["scripts/check", "docs"]} for i in range(10)]
    monkeypatch.setattr(tatbot_runlog, "index_runs", lambda workflow: workers if workflow.endswith("worker") else checks)
    monkeypatch.setattr(tatbot_runlog, "log_root", lambda: tmp_path / "logs")
    monkeypatch.setattr(ctl, "STATE", tmp_path)
    monkeypatch.setattr(ctl, "_recent_main_subjects", lambda repo: set())
    monkeypatch.setattr(ctl, "merged_agent_branches", lambda repo: [])
    monkeypatch.setattr(ctl.quota, "reading", lambda: {"codex": {"weekly_used_pct": 50}})

    assert ctl.main(["status"]) == 0
    wire = capsys.readouterr().out
    assert len(wire.encode()) < 10_000
    compact = json.loads(wire)
    assert compact["quota_advice"]["codex_available"] and "rank_needed" in compact["rig"]
    assert {r["run_id"] for r in compact["workers"]["running"]} == {f"worker-{i}" for i in range(25, 30)}
    assert len(compact["workers"]["finished"]) == 8
    assert len(compact["checks"]["finished"]) == 5 and "argv" not in compact["checks"]["finished"][0]
    assert compact["leads"]["ready_count"] == compact["leads"]["blocked_count"] == 40
    assert not compact["leads"]["need_more"] and compact["leads"]["ready"][0] == "LEAD00 (agy/ci-general/any)"
    assert compact["leads"]["blocked"][0] == "LEAD01 (wait:MISSING,NEXT)"
    assert compact["rig"]["past_drops"][0]["reason"] == "dropped by the panel (vote)"
    assert "//" not in compact["models"]

    assert ctl.main(["status", "--full"]) == 0
    full = json.loads(capsys.readouterr().out)
    assert full["checks"]["finished"] == ctl.scan_checks(limit=10)["finished"]
    assert full["workers"] == ctl.scan_workers(limit=25)
    assert full["leads"] == ctl.scan_leads(tmp_path)
    assert full["rig"]["past_drops"] == ctl.rig_queue.past_drops(tmp_path)
    assert ctl.main(["status", "--finished-limit", "12"]) == 0
    assert len(json.loads(capsys.readouterr().out)["workers"]["finished"]) == 12


def test_gc_needed_thresholds(tmp_path, monkeypatch):
    import os
    import time

    import tatbot_runlog

    monkeypatch.setattr(tatbot_runlog, "index_runs", lambda workflow: [])
    evergreen = tmp_path / "evergreen.md"
    evergreen.write_text("row\n" * 100)
    old = time.time() - 4 * 86400
    # Fresh backups (<3 days old) are retained by gc_state and must not keep gc_needed sticky.
    for i in range(60):
        (tmp_path / f"current.prev-fresh-{i:02d}.md").touch()
    assert not ctl.wake_snapshot(tmp_path, include_quota=False)["gc_needed"]
    # 50 prunable backups (>3 days old, beyond keep_prev=10) stay at the threshold; the 51st trips gc_needed.
    for i in range(50):
        path = tmp_path / f"current.prev-old-{i:02d}.md"
        path.touch()
        os.utime(path, (old, old))
    assert not ctl.wake_snapshot(tmp_path, include_quota=False)["gc_needed"]
    extra = tmp_path / "current.prev-old-extra.md"
    extra.touch()
    os.utime(extra, (old, old))
    assert ctl.wake_snapshot(tmp_path, include_quota=False)["gc_needed"]
    extra.unlink()
    evergreen.write_text("row\n" * 101)
    assert ctl.wake_snapshot(tmp_path, include_quota=False)["gc_needed"]


def test_portfolio_status_computes_deficits_next_project_and_need_leads(tmp_path):
    now = dt.datetime(2026, 11, 28, 17, 0, tzinfo=dt.UTC)
    leads_dir = tmp_path / "leads"
    done_dir = leads_dir / "done"
    done_dir.mkdir(parents=True)
    # Untagged lead defaults to moving-skin; tagged leads map to their declared projects.
    (leads_dir / "MS1.md").write_text("<!-- tool=agy node=ci-jetson when=any after=none -->\n")
    (leads_dir / "REM1.md").write_text("<!-- tool=agy node=desk when=any after=none project=removal-tracing -->\n")
    (leads_dir / "REM2.md").write_text("<!-- tool=codex node=desk when=any after=none project=removal-tracing -->\n")
    (leads_dir / "IPL1.md").write_text("<!-- tool=codex node=desk when=any after=none project=ipl-coverage -->\n")
    (done_dir / "MS0.md").write_text("<!-- tool=agy node=ci-jetson when=any after=none -->\n")
    (done_dir / "OLDREM.md").write_text("<!-- tool=agy node=desk when=any after=none project=removal-tracing -->\n")

    leads = ctl.scan_leads(tmp_path)
    assert {r["id"]: r["project"] for r in leads["ready"]} == {
        "MS1": "moving-skin",
        "REM1": "removal-tracing",
        "REM2": "removal-tracing",
        "IPL1": "ipl-coverage",
    }

    workers_window = {
        "running": [
            {"run_id": "20261128T163000Z-agent-1", "branch": "agent/a/cw-MS1",
             "started_at": "2026-11-28T16:30:00Z"},
        ],
        "finished": [
            {"run_id": "20261128T150000Z-agent-2", "branch": "agent/a/cw-MS0-fix2rev",
             "started_at": "2026-11-28T15:00:00Z"},
            {"run_id": "20261128T140000Z-agent-3", "branch": "agent/a/cw-MS0",
             "started_at": "2026-11-28T14:00:00Z"},
            # Evergreen, rig-queue and non-cw branches must NOT skew moving-skin share.
            {"run_id": "20261128T153000Z-agent-5", "branch": "agent/a/cw-EG426",
             "started_at": "2026-11-28T15:30:00Z"},
            {"run_id": "20261128T154500Z-agent-6", "branch": "agent/a/cw-RIGREQ-MARKED3",
             "started_at": "2026-11-28T15:45:00Z"},
            {"run_id": "20261128T155000Z-agent-7", "branch": "agent/a/coord-check",
             "started_at": "2026-11-28T15:50:00Z"},
            # Older than 7 days: must not count in runs_7d.
            {"run_id": "20261110T140000Z-agent-4", "branch": "agent/a/cw-OLDREM",
             "started_at": "2026-11-10T14:00:00Z"},
        ],
    }
    res = ctl.portfolio_status(tmp_path, leads, workers_window, compact=False, now=now)
    # moving-skin has 3/3 tracked runs (actual=1.0); the 3 evergreen/rigreq/coord runs go to untracked_7d.
    assert res["next_project"] in ("removal-tracing", "ipl-coverage")
    assert res["projects"]["moving-skin"]["runs_7d"] == 3
    assert res["untracked_7d"] == 3
    assert res["projects"]["moving-skin"]["actual"] == 1.0
    assert res["projects"]["removal-tracing"]["runs_7d"] == 0
    assert res["projects"]["removal-tracing"]["need_leads"] is False
    assert "ultrasound-control" in res["need_leads"]
    assert "anatomy-medical" in res["need_leads"]
    assert "sim-compute-render" in res["need_leads"]
    assert res["projects"]["ipl-coverage"]["need_leads"] is False  # 1 ready meets min_ready=1
    assert "moving-skin" in res["need_leads"]
    assert "removal-tracing" not in res["need_leads"]

    # Runtime override in $STATE/portfolio.json replaces defaults cleanly.
    (tmp_path / "portfolio.json").write_text(json.dumps({
        "default_project": "moving-skin",
        "window_days": 7,
        "projects": {
            "moving-skin": {"share": 0.5, "min_ready": 1, "plan": "p1"},
            "ipl-coverage": {"share": 0.5, "min_ready": 1, "plan": "p2"},
        },
    }))
    over = ctl.portfolio_status(tmp_path, leads, workers_window, compact=True, now=now)
    assert over["next_project"] == "ipl-coverage"
    assert over["need_leads"] == []
    assert set(over["projects"]) == {"moving-skin", "ipl-coverage"}
    assert "plan" not in over["projects"]["ipl-coverage"]
