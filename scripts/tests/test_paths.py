"""tatbot_paths: one precedence order for every root. Stdlib only.

CLI > env > user config > repo config > XDG default, and a missing required
root raises PathConfigError naming the fix — never a silent CWD or /tmp write
(plan Phase 1 exit gate).
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

import tatbot_paths as tp  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("TATBOT_REPO", "TATBOT_CONFIG_DIR", "TATBOT_LOG_ROOT",
                "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(var, raising=False)


def test_repo_root_is_file_relative_not_home():
    assert tp.repo_root() == REPO  # works from any clone location


def test_repo_root_env_wins_and_validates(monkeypatch, tmp_path):
    monkeypatch.setenv("TATBOT_REPO", str(tmp_path))
    with pytest.raises(tp.PathConfigError):
        tp.repo_root()  # not a checkout: no config/
    (tmp_path / "config").mkdir()
    assert tp.repo_root() == tmp_path


def test_log_root_precedence(monkeypatch, tmp_path):
    # env beats configured beats XDG default
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path / "env"))
    assert tp.log_root("~/rig-logs") == tmp_path / "env"
    monkeypatch.delenv("TATBOT_LOG_ROOT")
    assert tp.log_root(str(tmp_path / "cfg")) == tmp_path / "cfg"
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    assert tp.log_root(None) == tmp_path / "xdg" / "tatbot" / "logs"


def test_log_root_default_never_tatbot_logs(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert "tatbot-logs" not in str(tp.log_root(None))
