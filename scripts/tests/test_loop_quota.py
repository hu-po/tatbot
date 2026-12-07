"""The coordinator's quota reader (internal/loop/quota.py): both shapes Antigravity has answered /usage with."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("loop_quota", REPO / "internal/loop/quota.py")
quota = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quota)

TABLE = ("Gemini Models\tWeekly Limit Remaining\t94%\t2026-11-28T08:49:11Z\n"
         "Gemini Models\tFive Hour Limit Remaining\t91%\t2026-11-22T02:04:28Z\n"
         "Claude and GPT models\tWeekly Limit Remaining\t95%\t2026-11-27T22:52:23Z\n"
         "Claude and GPT models\tFive Hour Limit Remaining\t100%\t2026-11-22T03:00:00Z")


def test_the_table_antigravity_answers_with_reads_as_the_four_pools():
    pools = quota.parse_agy({"status": "SUCCESS", "response": TABLE})
    assert pools["gemini-weekly"] == {"remaining": 0.94, "resets": "2026-11-28T08:49:11Z"}
    assert {name: pool["remaining"] for name, pool in pools.items()} == {
        "gemini-weekly": 0.94, "gemini-5h": 0.91, "3p-weekly": 0.95, "3p-5h": 1.0}


def test_the_older_buckets_still_read():
    buckets = [{"id": "gemini-weekly", "remaining_fraction": 0.98141, "reset_time": "2026-11-28T08:49:11Z"}]
    pools = quota.parse_agy({"command": {"data": {"groups": [{"buckets": buckets}]}}})
    assert pools == {"gemini-weekly": {"remaining": 0.9814, "resets": "2026-11-28T08:49:11Z"}}


def test_a_refused_login_is_reported_in_antigravity_s_words_not_as_a_missing_key():
    with pytest.raises(RuntimeError, match="authentication failed"):
        quota.parse_agy({"status": "ERROR", "response": "", "error": "authentication failed or timed out"})


def test_a_pool_antigravity_renames_is_an_error_not_a_guess():
    with pytest.raises(KeyError):
        quota.parse_agy({"status": "SUCCESS", "response": "Mystery Models\tWeekly Limit Remaining\t50%\t-"})


def test_codex_rpc_times_out_when_server_hangs_without_newline(monkeypatch, tmp_path):
    import sys
    import time

    fake = tmp_path / "fake-codex"
    fake.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    fake.chmod(0o755)
    monkeypatch.setattr(quota, "CODEX", str(fake))
    started = time.monotonic()
    result = quota.codex_rpc(("account/rateLimits/read", {}), timeout_s=0.2)
    assert result == [None]
    assert time.monotonic() - started < 2.0


def test_parse_claude_stream_reads_seven_day_and_five_hour_windows():
    stream = (
        '{"type":"system","subtype":"init"}\n'
        '{"type":"rate_limit_event","rate_limit_info":{"status":"allowed","resetsAt":1796382000,'
        '"unifiedWindows":{"seven_day":{"utilization":0.12,"resetsAt":1796382000,"status":"allowed"},'
        '"five_hour":{"utilization":0.04,"resetsAt":1796000000,"status":"allowed"}}}}\n'
    )
    parsed = quota.parse_claude_stream(stream)
    assert parsed == {
        "weekly_used_pct": 12.0,
        "resets_at": 1796382000,
        "status": "allowed",
        "source": "stream-json",
        "five_hour_used_pct": 4.0,
        "five_hour_resets_at": 1796000000,
    }


def test_read_claude_uses_fresh_cache_without_spawning_cli(monkeypatch, tmp_path):
    import json
    import time

    cache = tmp_path / "claude-usage.json"
    cache.write_text(json.dumps({"weekly_used_pct": 14.5, "resets_at": 1796382000,
                                 "status": "allowed", "recorded_at": time.time()}))
    monkeypatch.setattr(quota, "CLAUDE_CACHE_PATH", cache)
    monkeypatch.setattr(quota, "CLAUDE_USAGE_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(quota, "CLAUDE", "/nonexistent/claude")
    got = quota.read_claude(include_fable=False)
    assert got["weekly_used_pct"] == 14.5 and got["status"] == "allowed" and got["source"] == "cache"


def test_parse_claude_stream_reads_fable_overage_included_window():
    stream = (
        '{"type":"rate_limit_event","rate_limit_info":{"status":"allowed_warning","resetsAt":1796382000,'
        '"rateLimitType":"seven_day_overage_included","utilization":0.94,'
        '"unifiedWindows":{"seven_day":{"utilization":0.47,"resetsAt":1796382000,"status":"allowed"},'
        '"seven_day_overage_included":{"utilization":0.94,"resetsAt":1796382000,"status":"allowed_warning"}}}}\n'
    )
    parsed = quota.parse_claude_stream(stream)
    assert parsed["weekly_used_pct"] == 47.0
    assert parsed["status"] == "allowed"
    assert parsed["fable_used_pct"] == 94.0
    assert parsed["fable_resets_at"] == 1796382000
    assert parsed["fable_status"] == "allowed_warning"


def test_record_claude_stream_preserves_active_fable_across_opus_updates_and_drops_after_reset(monkeypatch, tmp_path):
    cache = tmp_path / "claude-usage.json"
    monkeypatch.setattr(quota, "CLAUDE_CACHE_PATH", cache)
    monkeypatch.setattr(quota, "CLAUDE_USAGE_PATH", tmp_path / "missing.json")
    t0 = 1_795_900_000.0
    reset_ts = int(t0 + 3600)
    fable_stream = (
        f'{{"type":"rate_limit_event","rate_limit_info":{{"status":"allowed_warning","resetsAt":{reset_ts},'
        f'"unifiedWindows":{{"seven_day":{{"utilization":0.47,"resetsAt":{reset_ts},"status":"allowed"}},'
        f'"seven_day_overage_included":{{"utilization":0.94,"resetsAt":{reset_ts},"status":"allowed_warning"}}}}}}}}\n'
    )
    opus_stream = (
        f'{{"type":"rate_limit_event","rate_limit_info":{{"status":"allowed","resetsAt":{reset_ts},'
        f'"unifiedWindows":{{"seven_day":{{"utilization":0.49,"resetsAt":{reset_ts},"status":"allowed"}}}}}}}}\n'
    )
    first = quota.record_claude_stream(fable_stream, now=t0)
    assert first["fable_used_pct"] == 94.0
    second = quota.record_claude_stream(opus_stream, now=t0 + 60)
    assert second["weekly_used_pct"] == 49.0 and second["fable_used_pct"] == 94.0
    after_reset = quota.record_claude_stream(opus_stream, now=reset_ts + 10)
    assert after_reset["weekly_used_pct"] == 49.0 and "fable_used_pct" not in after_reset


def test_read_claude_probes_fable_minimally_when_requested_and_cache_lacks_fable(monkeypatch, tmp_path):
    import json
    import subprocess
    import time

    cache = tmp_path / "claude-usage.json"
    now = time.time()
    cache.write_text(json.dumps({"weekly_used_pct": 47.0, "resets_at": int(now + 86400),
                                 "status": "allowed", "recorded_at": now}))
    monkeypatch.setattr(quota, "CLAUDE_CACHE_PATH", cache)
    monkeypatch.setattr(quota, "CLAUDE_USAGE_PATH", tmp_path / "missing.json")
    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        out = (
            f'{{"type":"rate_limit_event","rate_limit_info":{{"status":"allowed_warning","resetsAt":{int(now + 86400)},'
            f'"unifiedWindows":{{"seven_day":{{"utilization":0.47,"resetsAt":{int(now + 86400)},"status":"allowed"}},'
            f'"seven_day_overage_included":{{"utilization":0.94,"resetsAt":{int(now + 86400)},"status":"allowed_warning"}}}}}}}}\n'
        )
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    monkeypatch.setattr(quota.subprocess, "run", fake_run)
    got = quota.read_claude(include_fable=True)
    assert got["fable_used_pct"] == 94.0
    assert quota.CLAUDE_FABLE_PROBE_MODEL in seen["argv"]
    assert "--tools" in seen["argv"] and "--disable-slash-commands" in seen["argv"]
    # Second call uses cached Fable reading without re-probing.
    seen.clear()
    cached = quota.read_claude(include_fable=True)
    assert cached["fable_used_pct"] == 94.0 and cached["source"] == "cache" and not seen
