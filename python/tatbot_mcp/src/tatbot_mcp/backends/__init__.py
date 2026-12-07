"""Swappable world backends for Tatbot MCP (mock, real, sim2)."""

from __future__ import annotations

from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.real import RealBackend
from tatbot_mcp.backends.sim2 import Sim2Backend

__all__ = ["MockBackend", "RealBackend", "Sim2Backend"]
