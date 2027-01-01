"""The unattended simulator profile is never served on the real arm."""

from __future__ import annotations

from pathlib import Path

import pytest
from tatbot_mcp.backends.real import RealBackend
from tatbot_mcp.server import build_mcp_server

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_sim_profile_forbidden_on_real_backend():
    real = RealBackend(repo_root=REPO_ROOT)
    with pytest.raises(ValueError, match="forbidden on the real hardware backend"):
        build_mcp_server(real, profile="sim")
