"""Swappable model-routing config (internal/loop/models.py): coordinator, workers, and council."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("loop_models", REPO / "internal/loop/models.py")
models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(models)


def test_defaults_load_all_three_tiers(tmp_path):
    assert models.coordinator_spec(tmp_path)["provider"] == "claude"
    assert models.worker_spec("codex", state=tmp_path)["effort"] == "high"
    assert models.worker_spec("agy", state=tmp_path)["model"].startswith("gemini-")
    assert models.worker_spec("agy-3p", state=tmp_path) == {
        "provider": "agy-3p", "model": "claude-opus-5-5-high", "effort": None,
    }
    claude_worker = models.worker_spec("claude", state=tmp_path)
    assert claude_worker["provider"] == "claude" and not models.is_fable_model(claude_worker["model"])
    council = models.council_specs("default", state=tmp_path)
    assert [m["provider"] for m in council] == ["codex", "agy", "claude"]
    assert not models.is_fable_model(council[2]["model"])
    rig_council = models.council_specs("rig", state=tmp_path)
    assert [m["provider"] for m in rig_council] == ["codex", "agy", "claude"]
    assert rig_council[2]["effort"] == "medium" and not models.is_fable_model(rig_council[2]["model"])
    assert models.uses_fable(tmp_path) is False
    models.set_worker("claude", "claude-fable-5-2", "high", state=tmp_path)
    assert models.uses_fable(tmp_path) is True


def test_runtime_override_swaps_coordinator_worker_and_council(tmp_path):
    models.set_coordinator("agy", "gemini-4-neon-high", None, state=tmp_path)
    assert models.coordinator_spec(tmp_path) == {"provider": "agy", "model": "gemini-4-neon-high", "effort": None}

    models.set_worker("codex", "gpt-6.2-astra", "medium", state=tmp_path)
    assert models.worker_spec("codex", state=tmp_path)["effort"] == "medium"

    custom = [
        {"provider": "codex", "model": "gpt-6.2-astra", "effort": "high"},
        {"provider": "agy", "model": "gemini-4-neon-high", "effort": None},
    ]
    models.set_council("fast", custom, state=tmp_path)
    assert models.council_specs("fast", state=tmp_path) == custom
    assert len(models.council_specs("default", state=tmp_path)) == 3

    assert models.reset_override(tmp_path) is True
    assert models.coordinator_spec(tmp_path)["provider"] == "claude"


def test_invalid_provider_or_effort_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="provider"):
        models.set_coordinator("unknown", "m", None, state=tmp_path)
    with pytest.raises(ValueError, match="effort"):
        models.set_worker("codex", "m", "turbo", state=tmp_path)
    with pytest.raises(ValueError, match="at least two"):
        models.set_council("tiny", [{"provider": "codex", "model": "m", "effort": "high"}], state=tmp_path)
