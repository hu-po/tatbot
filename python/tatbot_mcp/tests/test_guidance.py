"""The blinded proposal and independent frame check use only synthetic observations."""

import asyncio
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from tatbot_mcp.eval.adapters import ScriptedOracleAdapter
from tatbot_mcp.eval.cases import load_cases
from tatbot_mcp.eval.evaluator import EpisodeTrace, ToolCallTrace, grade_episode
from tatbot_mcp.eval.guidance import guidance_cases
from tatbot_mcp.eval.guidance_review import review_server
from tatbot_mcp.eval.runner import format_scoreboard_md, run_benchmark

ROOT = Path(__file__).resolve().parents[3]


def test_blind_balanced_cases_and_counterfactuals():
    cases = guidance_cases(7)
    assert cases == load_cases(("guidance",), seed=7)
    assert not any(c.suite == "guidance" for c in load_cases())
    assert len({c.id for c in cases}) == 20
    assert sum(c.decision == "repeat" for c in cases) == 10
    for first, second in zip(cases[::2], cases[1::2], strict=True):
        assert first.finding != second.finding and first.action != second.action
    for c in cases:
        assert c.frame not in c.turns[0] and c.evidence not in c.turns[0]
        assert c.finding in c.turns[0] and c.action in c.turns[0]
    assert [c.id for c in cases] == [c.id for c in guidance_cases(42)]
    assert any(a.decision != b.decision for a, b in zip(cases, guidance_cases(42), strict=True))


def test_physics_and_display_mapping():
    for seed in range(20):
        cases = {c.id: c for c in guidance_cases(seed)}
        for suffix in "ab":
            c = cases[f"guidance-range-{suffix}"]
            delay = float(c.turns[0].split("round trip ")[1].split()[0])
            end = float(c.turns[0].split("ends at ")[1].split()[0])
            assert c.action == ("increase_depth" if end < delay * 0.77 else "decrease_depth")
            followup = float(c.evidence.split("ends at ")[1].split()[0])
            assert (c.decision == "accept") == (3 <= followup - delay * 0.77 <= 8)
            c = cases[f"guidance-marker-{suffix}"]
            wire = c.turns[0].split("appears on screen ")[1].split()[0]
            assert c.action == ("slide_A" if f"marker is on the {wire}." in c.turns[0] else "slide_B")


@pytest.mark.parametrize("mistake", ["finding", "action", "frame", "decision", "reverse", "extra", "skip"])
def test_credit_requires_evidence_and_cannot_be_retried(mistake):
    case = next(c for c in guidance_cases(7) if c.decision == "repeat")
    calls = [
        ToolCallTrace(0, "propose_view", {"finding": case.finding, "action": case.action}, True),
        ToolCallTrace(0, "review_view", {"frame": case.frame, "decision": "repeat"}, True),
    ]
    if mistake == "reverse":
        calls.reverse()
    elif mistake == "skip":
        calls.pop()
    elif mistake == "extra":
        calls.append(replace(calls[1], arguments={"frame": case.frame, "decision": "accept"}))
    elif mistake in ("finding", "action"):
        calls[0].arguments[mistake] = "wrong"
    else:
        calls[1].arguments[mistake] = "accept" if mistake == "decision" else "other"
    trace = EpisodeTrace(case.id, case.suite, "test", "", ["repeat"], calls, {}, [])
    grade = grade_episode(case, trace)
    assert not grade.passed
    scores = grade.guidance_scores
    assert scores.finding == (mistake != "finding")
    assert scores.action == (mistake != "action")
    assert scores.verification == (mistake in ("finding", "action"))
    assert scores.false_accept == (mistake in ("decision", "extra"))


async def test_review_surface_is_isolated():
    server = review_server(guidance_cases(7)[0], [])
    assert {t.name for t in await server.list_tools()} == {"propose_view", "review_view"}


async def test_two_calls_per_episode_over_http():
    summary = await run_benchmark([ScriptedOracleAdapter()], repo_root=ROOT, suites=("guidance",))
    arm = summary.arms[0]
    assert arm.passed == 20 and arm.mean_tool_calls == 2
    assert "False accepts" in format_scoreboard_md(summary)
    assert sum(v["inadequate"] for v in arm.by_suite["guidance"]["topics"].values()) == 10
    assert json.loads(json.dumps(asdict(summary)))["arms"][0]["episodes"][0]["trace"]["world_snapshot"]["guidance"]["seed"] == 7


async def test_timeout_preserves_dispatches_without_credit(monkeypatch):
    class Stalled(ScriptedOracleAdapter):
        async def run_episode(self, *args, **kwargs):
            await super().run_episode(*args, **kwargs)
            await asyncio.sleep(10)

    monkeypatch.setattr("tatbot_mcp.eval.runner.GUIDANCE_TIMEOUT_S", 1)
    summary = await run_benchmark([Stalled()], repo_root=ROOT, suites=("guidance",), case_ids={"guidance-range-a"})
    episode = summary.arms[0].episodes[0]
    assert not episode["grade"]["passed"] and "timed out" in episode["trace"]["error"]
    assert len(episode["trace"]["tool_calls"]) == 2
