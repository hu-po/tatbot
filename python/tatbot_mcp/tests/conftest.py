"""Tests marked ``needs_sim2`` run the simulator's own scenario files."""

from __future__ import annotations

from pathlib import Path

import pytest

SIM2_SCENARIOS = Path(__file__).resolve().parents[3] / "config" / "sim2" / "scenarios"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if SIM2_SCENARIOS.is_dir():
        return
    skip = pytest.mark.skip(reason="the simulator's scenarios are not in this checkout")
    for item in items:
        if item.get_closest_marker("needs_sim2"):
            item.add_marker(skip)
