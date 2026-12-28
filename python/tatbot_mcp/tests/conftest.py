"""Tests marked ``needs_sim2`` run the simulator's own scenario files; private-tree tests skip in a public checkout."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SIM2_SCENARIOS = REPO / "config" / "sim2" / "scenarios"

_PRIVATE_DIR_TESTS: dict[str, tuple[str, ...]] = {
    "test_real_palette_words_load_the_same_inks_as_station_inks": ("station",),
    "test_the_scan_page_the_server_and_the_build_name_the_same_3d_library": ("web/kiosk",),
    "test_runtime_urls_are_loopback_except_the_scan_cdn_rewrite_source": ("station", "web/kiosk"),
    "test_station_start_never_selects_gemini": ("station",),
    "test_how_people_ask_and_what_only_asks_about_it": ("config/scans",),
    "test_sonobench_fixtures_match_the_resting_poses": ("config/scans",),
    "test_a_stop_turns_down_a_start_that_waits_for_approval": ("config/scans",),
    "test_site_is_explicit_and_unambiguous": ("config/scans",),
    "test_the_kiosk_starts_on_right_and_a_reset_or_a_stop_forgets_the_question": ("config/scans",),
    "test_sim2_live_cli_multiline_json_and_safety_breach_parsing": ("config/sim2/scenarios",),
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if not SIM2_SCENARIOS.is_dir():
        skip = pytest.mark.skip(reason="the simulator's scenarios are not in this checkout")
        for item in items:
            if item.get_closest_marker("needs_sim2"):
                item.add_marker(skip)
    for item in items:
        base = item.name.split("[", 1)[0]
        needed = _PRIVATE_DIR_TESTS.get(base)
        if not needed:
            continue
        missing = next((rel for rel in needed if not (REPO / rel).is_dir()), None)
        if missing:
            item.add_marker(pytest.mark.skip(reason=f"needs private directory omitted in public checkout ({missing})"))
