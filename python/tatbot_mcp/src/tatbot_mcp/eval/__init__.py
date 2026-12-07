"""Agent-agnostic MCP evaluation harness for Tatbot."""

from __future__ import annotations

from tatbot_mcp.eval.cases import EvalCase, load_cases
from tatbot_mcp.eval.evaluator import EpisodeGrade, grade_episode
from tatbot_mcp.eval.runner import BenchmarkSummary, format_scoreboard_md, run_benchmark

__all__ = [
    "BenchmarkSummary",
    "EpisodeGrade",
    "EvalCase",
    "format_scoreboard_md",
    "grade_episode",
    "load_cases",
    "run_benchmark",
]
