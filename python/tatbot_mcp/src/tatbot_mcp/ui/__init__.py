"""Minimal OpenCode-free web kiosk UI driving ``tatbot-mcp`` with native MCP Elicitation."""

from __future__ import annotations

from tatbot_mcp.ui.app import create_ui_app
from tatbot_mcp.ui.live_scene import LiveSceneBridge
from tatbot_mcp.ui.scene import MockSceneEngine
from tatbot_mcp.ui.session import KioskSession

__all__ = ["KioskSession", "LiveSceneBridge", "MockSceneEngine", "create_ui_app"]
