"""The coordinator's model panel (internal/loop/panel.py): how answers are read and when the count decides."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("loop_panel", REPO / "internal/loop/panel.py")
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


def rows(*votes):
    return [{"member": member, "verdict": verdict} for member, verdict in zip(panel.MEMBERS, votes, strict=True)]


def test_the_panel_is_one_model_from_each_of_three_makers():
    assert [member.partition(":")[0] for member in panel.MEMBERS] == ["codex", "agy", "claude"]


def test_two_of_three_decide_and_one_never_does():
    assert panel.tally(rows("A", "B", "A"), ["A", "B"]) == {"decided": "A", "votes": {"A": 2, "B": 1}}
    assert panel.tally(rows("A", "A", None), ["A", "B"])["decided"] == "A"
    assert panel.tally(rows("A", None, None), ["A", "B"])["decided"] is None


def test_a_split_and_a_letter_that_is_no_option_decide_nothing():
    assert panel.tally(rows("A", "B", "C"), ["A", "B", "C"])["decided"] is None
    assert panel.tally(rows("D", "D", "A"), ["A", "B"]) == {"decided": None, "votes": {"A": 1}}


def answer_of(monkeypatch, tmp_path, stdout, returncode=0):
    def run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, returncode, stdout=stdout, stderr="login expired")
    monkeypatch.setattr(panel.subprocess, "run", run)
    return panel.verdict(panel.answer("claude:some-model", "prompt", REPO, tmp_path, 1))


def test_the_last_verdict_line_is_the_answer(monkeypatch, tmp_path):
    text = "The options are A and B.\nVERDICT: A would be wrong because...\n\n**VERDICT: B**\n"
    row = answer_of(monkeypatch, tmp_path, text)
    assert row["verdict"] == "B" and Path(row["answer"]).read_text() == text


def test_an_answer_without_a_verdict_or_from_a_failed_cli_is_absent(monkeypatch, tmp_path):
    assert answer_of(monkeypatch, tmp_path, "I would lean towards A.")["error"] == "no VERDICT line"
    failed = answer_of(monkeypatch, tmp_path, "VERDICT: A\n", returncode=1)
    assert failed["verdict"] is None and "login expired" in failed["error"]
    assert "login expired" in answer_of(monkeypatch, tmp_path, "")["error"]


def test_options_are_the_lettered_lines_of_the_question():
    question = "Which bound is right?\n\nA. The judge's 9.9 mm line.\nB) The executor's half standoff.\nSee A.1 above.\n"
    assert sorted(set(panel.OPTION.findall(question))) == ["A", "B"]


def test_large_agy_prompt_spills_to_file_instead_of_argv(monkeypatch, tmp_path):
    seen = {}

    def run(argv, **kwargs):
        seen["argv"] = argv
        seen["input"] = kwargs.get("input")
        return subprocess.CompletedProcess(argv, 0, stdout="VERDICT: A\n", stderr="")

    monkeypatch.setattr(panel.subprocess, "run", run)
    huge = "x" * (panel.AGY_INLINE_PROMPT_BYTES + 1024)
    row = panel.verdict(panel.answer("agy:gemini-4-neon-xhigh", huge, REPO, tmp_path, 1))
    assert row["verdict"] == "A"
    assert seen["input"] is None
    assert len(seen["argv"][-1]) < 512
    assert (tmp_path / "agy-prompt.md").read_text() == huge

    row_3p = panel.verdict(panel.answer("agy-3p:claude-opus-5-5-high", huge, REPO, tmp_path, 1))
    assert row_3p["verdict"] == "A"
    assert seen["argv"][0] == "agy" and "claude-opus-5-5-high" in seen["argv"]
    assert (tmp_path / "agy-3p-prompt.md").read_text() == huge


def test_ask_all_flags_repo_dirtying(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.setattr(panel, "PUBLIC", tmp_path / "no-public")
    monkeypatch.setattr(panel, "WIKI", tmp_path / "no-wiki")

    def fake_answer(member, prompt, r, out, cap_min, **kwargs):
        if member.startswith("codex:"):
            (r / "stray.txt").write_text("oops")
        return {"member": member, "answer": str(out / "a.md")}

    monkeypatch.setattr(panel, "answer", fake_answer)
    out = tmp_path / "out"
    out.mkdir()
    rows = panel.ask_all("q", repo, out, 1)
    assert all("dirty_warning" in row for row in rows)
    assert (out / "dirty-warning.json").exists()


def test_claude_stream_json_extracts_result_and_updates_quota_cache(monkeypatch, tmp_path):
    import json
    import time

    cache = tmp_path / "claude-usage.json"
    monkeypatch.setattr(panel.loop_quota, "CLAUDE_CACHE_PATH", cache)
    reset_ts = int(time.time() + 86400)
    stream = (
        f'{{"type":"rate_limit_event","rate_limit_info":{{"status":"allowed","resetsAt":{reset_ts},'
        f'"unifiedWindows":{{"seven_day":{{"utilization":0.33,"resetsAt":{reset_ts},"status":"allowed"}}}}}}}}\n'
        '{"type":"result","result":"Reasoning.\\n\\nVERDICT: B\\n"}\n'
    )
    row = answer_of(monkeypatch, tmp_path, stream)
    assert row["verdict"] == "B"
    assert Path(row["answer"]).read_text() == "Reasoning.\n\nVERDICT: B\n"
    saved = json.loads(cache.read_text())
    assert saved["weekly_used_pct"] == 33.0


def test_ask_all_downgrades_capped_fable_seat_to_opus(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(panel, "PUBLIC", tmp_path / "no-public")
    monkeypatch.setattr(panel, "WIKI", tmp_path / "no-wiki")
    monkeypatch.setattr(panel.loop_models, "council_specs", lambda profile: [
        {"provider": "codex", "model": "gpt-6.2-astra", "effort": "high"},
        {"provider": "agy", "model": "gemini-4-neon-high", "effort": None},
        {"provider": "claude", "model": "claude-fable-5-2", "effort": "xhigh"},
    ])
    monkeypatch.setattr(panel.loop_quota, "read_claude", lambda include_fable=False: {
        "weekly_used_pct": 47.0, "status": "allowed", "fable_used_pct": 94.0, "fable_status": "allowed_warning",
    })
    seen = []

    def fake_answer(member, prompt, r, out, cap_min, **kwargs):
        seen.append((member, kwargs.get("effort")))
        return {"member": member, "answer": str(out / "a.md")}

    monkeypatch.setattr(panel, "answer", fake_answer)
    out = tmp_path / "out"
    out.mkdir()
    rows = panel.ask_all("q", repo, out, 1)
    assert any(m == f"claude:{panel.loop_models.CLAUDE_FALLBACK_MODEL}" for m, _ in seen)
    claude_row = next(r for r in rows if r["member"].startswith("claude:"))
    assert claude_row["fallback_from"] == "claude-fable-5-2"


def test_ask_all_falls_back_capped_claude_seat_to_agy_3p(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(panel, "PUBLIC", tmp_path / "no-public")
    monkeypatch.setattr(panel, "WIKI", tmp_path / "no-wiki")
    monkeypatch.setattr(panel.loop_models, "council_specs", lambda profile: [
        {"provider": "codex", "model": "gpt-6.2-astra", "effort": "high"},
        {"provider": "agy", "model": "gemini-4-neon-high", "effort": None},
        {"provider": "claude", "model": "claude-opus-5-5", "effort": "high"},
    ])
    monkeypatch.setattr(panel.loop_quota, "_fresh_claude_cache", lambda: {
        "weekly_used_pct": 78.0, "status": "allowed",
    })
    monkeypatch.setattr(panel.loop_quota, "check_agy_launch", lambda provider="agy": {
        "allowed": provider == "agy-3p", "provider": provider, "model": "claude-opus-5-5-high", "reason": "ok",
    })
    seen = []

    def fake_answer(member, prompt, r, out, cap_min, **kwargs):
        seen.append(member)
        return {"member": member, "answer": str(out / "a.md")}

    monkeypatch.setattr(panel, "answer", fake_answer)
    out = tmp_path / "out"
    out.mkdir()
    rows = panel.ask_all("q", repo, out, 1)
    assert "agy-3p:claude-opus-5-5-high" in seen
    fb_row = next(r for r in rows if r["member"].startswith("agy-3p:"))
    assert fb_row["fallback_from"] == "claude:claude-opus-5-5"
