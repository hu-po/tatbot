"""Tests for internal/loop/coord_health.py and its integration with coord_ctl.py."""

from __future__ import annotations

import datetime as dt
import importlib.util
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ctl = _load("loop_coord_ctl", "internal/loop/coord_ctl.py")
health = _load("loop_coord_health", "internal/loop/coord_health.py")


def test_load_backpressure_holds_desk_when_check_starved():
    now = dt.datetime(2026, 12, 4, 15, 0, tzinfo=dt.UTC)
    checks = [{"run_id": "20261204T142000Z-agent-abcd", "branch": "agent/a/chk"}]
    bp = health.evaluate_load_backpressure(checks, load_1m=12.5, cpus=16, now=now)
    assert bp["desk_held"] is True
    assert bp["longest_check_min"] == 40.0
    assert "waiting 40.0m" in bp["reason"]

    # Below load threshold -> not held
    bp_low = health.evaluate_load_backpressure(checks, load_1m=4.0, cpus=16, now=now)
    assert bp_low["desk_held"] is False

    # Recent check (< 20m) -> not held even under high load
    recent = [{"run_id": "20261204T145000Z-agent-abcd", "branch": "agent/a/chk"}]
    bp_new = health.evaluate_load_backpressure(recent, load_1m=14.0, cpus=16, now=now)
    assert bp_new["desk_held"] is False


def test_check_launch_respects_load_backpressure_for_desk_only(tmp_path):
    old_check = [{"run_id": "20200101T000000Z-agent-1111", "branch": "agent/a/chk"}]
    res_desk = ctl.check_launch(
        "codex", state=tmp_path, lane="desk", check_load=True,
        checks_running=old_check, load_1m=14.0, cpus=16,
    )
    assert res_desk["allowed"] is False
    assert res_desk["load_backpressure"]["desk_held"] is True

    # Non-desk lanes (review, ci-jetson, ci-general) are not held by local desk backpressure.
    res_review = ctl.check_launch(
        "codex", state=tmp_path, lane="review", check_load=True,
        checks_running=old_check, load_1m=14.0, cpus=16,
    )
    assert res_review["allowed"] is True


def test_disk_health_classification_and_df_parse():
    df_out = (
        "Filesystem     1024-blocks      Used Available Capacity Mounted on\n"
        "/dev/nvme0n1p1   981467136 932393779  10485760      99% /\n"
    )
    parsed = health._parse_df_pk(df_out)
    assert parsed is not None
    assert parsed["free_gb"] == 10.0
    assert parsed["status"] == "critical"

    snap = health.scan_disk_health(
        include_remote=True,
        local_fn=lambda: {"free_gb": 200.0, "total_gb": 900.0, "used_pct": 77.0, "status": "ok"},
        role_fn=lambda role: {"free_gb": 42.0, "total_gb": 936.0, "used_pct": 95.5, "status": "warn"},
    )
    assert snap["any_warn"] is True
    assert snap["any_critical"] is False
    assert snap["ci-jetson"]["status"] == "warn"


def test_resolve_role_target_finds_ci_jetson():
    owner, ssh_target, checkout, _ = health._resolve_role_target("ci-jetson")
    assert owner is not None
    assert ssh_target is not None
    assert checkout is not None


def test_branch_drift_detects_behind_and_file_overlap(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True)
    git("init", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (repo / "a.py").write_text("v1\n")
    (repo / "b.py").write_text("v1\n")
    git("add", ".")
    git("commit", "-m", "init")

    # Worker 1 modifies a.py; Worker 2 modifies b.py
    git("checkout", "-b", "agent/a/cw-OVERLAP")
    (repo / "a.py").write_text("worker1\n")
    git("commit", "-am", "w1")

    git("checkout", "main")
    git("checkout", "-b", "agent/a/cw-CLEAN")
    (repo / "b.py").write_text("worker2\n")
    git("commit", "-am", "w2")

    # main moves ahead modifying a.py
    git("checkout", "main")
    (repo / "a.py").write_text("main-refactor\n")
    git("commit", "-am", "refactor a.py")
    git("update-ref", "refs/remotes/origin/main", "HEAD")

    drift = health.scan_branch_drift(
        repo,
        [{"branch": "agent/a/cw-OVERLAP"}, {"branch": "agent/a/cw-CLEAN"}, {"branch": "agent/a/missing"}],
    )
    assert drift["by_branch"]["agent/a/cw-OVERLAP"] == {"behind_main": 1, "overlap_files": ["a.py"]}
    assert drift["by_branch"]["agent/a/cw-CLEAN"] == {"behind_main": 1, "overlap_files": []}
    assert "agent/a/missing" not in drift["by_branch"]
    assert drift["overlap_count"] == 1
    assert drift["overlap_branches"] == ["agent/a/cw-OVERLAP"]


def test_lead_staleness_flags_old_and_missing_paths(tmp_path):
    repo = tmp_path / "repo"
    (repo / "ros/tatbot_session").mkdir(parents=True)
    (repo / "ros/tatbot_session/track.py").write_text("# exists\n")

    state = tmp_path / "state"
    leads = state / "leads"
    leads.mkdir(parents=True)
    fresh = leads / "FRESH.md"
    fresh.write_text("See `ros/tatbot_session/track.py`.\n")
    missing = leads / "MISSING.md"
    missing.write_text("Refactor `ros/tatbot_session/deleted_file.py`.\n")
    old = leads / "OLD.md"
    old.write_text("Old lead with valid path `ros/tatbot_session/track.py`.\n")
    now_ts = 1_800_000_000.0
    os.utime(fresh, (now_ts, now_ts))
    os.utime(missing, (now_ts, now_ts))
    os.utime(old, (now_ts - 20 * 86400, now_ts - 20 * 86400))

    stale = health.scan_lead_staleness(state, repo, max_age_days=14.0, now=now_ts)
    by_id = {row["id"]: row for row in stale}
    assert "FRESH" not in by_id
    assert "MISSING" in by_id and any("deleted_file.py" in r for r in by_id["MISSING"]["reasons"])
    assert "OLD" in by_id and any("age 20d" in r for r in by_id["OLD"]["reasons"])


def test_parse_owner_sections_and_format_summary(tmp_path):
    (tmp_path / "current.md").write_text(
        "# Coordinator handoff\n"
        "updated: 2026-12-04T18:38Z, session test\n\n"
        "## NEEDS ATTENTION\n"
        "- **Disk low:** prune logs\n\n"
        "## FOR OWNER\n"
        "- Legacy standing note\n"
    )
    (tmp_path / "owner-backlog.md").write_text("# Owner backlog\n- Standing item 1\n- Standing item 2\n")
    owner = health.parse_owner_sections(tmp_path)
    assert owner["updated"] == "2026-12-04T18:38Z, session test"
    assert owner["urgent"] == ["**Disk low:** prune logs"]
    assert owner["backlog_count"] == 2

    snap = {
        "utc": "2026-12-04T18:40:00Z",
        "models": {"coordinator": {"provider": "agy", "model": "gemini-4-neon-high"}},
        "workers": {"running": [{"run_id": "r1", "provider": "claude", "branch": "agent/a/cw-X", "overlap_files": ["a.py"]}]},
        "checks": {"running": [{"run_id": "c1", "branch": "agent/a/chk"}]},
        "load_backpressure": {"load_1m": 14.0, "cpus": 16, "desk_held": True},
        "disk": {"local": {"free_gb": 200.0, "used_pct": 75.0, "status": "ok"},
                 "ci-jetson": {"free_gb": 46.0, "used_pct": 95.0, "status": "warn"}},
        "quota_advice": {"pacing": {"claude": {"used_pct": 4.0, "pace_status": "under"}}},
        "leads": {"ready_count": 10, "blocked_count": 2},
        "lead_staleness": {"count": 1, "items": ["OLD (age 20d > 14d)"]},
    }
    tel = {"days": 1.0, "total": 12, "by_kind": {"worker": {"count": 10, "ok": 10}, "panel": {"count": 2, "ok": 2}}}
    text = health.format_summary(snap, tel, owner)
    assert "[DESK HELD: check waiting on load]" in text
    assert "[OVERLAP: 1 file(s)]" in text
    assert "ci-jetson=46.0G free (95.0%, warn)" in text
    assert "Needs attention (1):" in text
    assert "Owner backlog: 2 standing item(s)" in text
