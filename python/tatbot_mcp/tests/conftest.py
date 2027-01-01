"""Tests that read a private file or directory skip in a public checkout."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

_PRIVATE_PATH_TESTS: dict[str, tuple[str, ...]] = {
    "test_runtime_urls_are_loopback_except_the_scan_cdn_rewrite_source": ("station", "web/kiosk"),
    "test_station_start_never_selects_gemini": ("station",),
    "test_a_stop_turns_down_a_start_that_waits_for_approval": ("config/scans",),
    "test_a_change_of_tool_and_a_dip_are_no_strokes": ("station",),
    # the scans themselves, and the practice parts, which config/scan-sites.json names
    "test_a_scan_stopped_by_the_emergency_stop_never_says_the_probe_is_off_the_skin_or_over_it": ("python/tatbot_ultrasound",),
    "test_a_scan_the_session_refused_to_start_says_why_in_plain_words": ("python/tatbot_ultrasound",),
    "test_the_practice_block_is_never_said_to_show_bone": ("config/scan-sites.json",),
    "test_a_scan_presses_at_the_spot_and_shows_the_skin_its_probe_covers": ("config/scan-sites.json",),
    "test_the_demo_waits_for_the_operator_asks_each_ok_and_yields_to_a_visitor": ("config/scan-sites.json",),
    "test_a_pause_while_the_demo_waits_for_its_ok_stops_and_never_asks_to_land": ("config/scan-sites.json",),
    "test_the_drawing_in_the_air_takes_turns_among_designs_it_may_draw_without_a_long_ok": ("config/scan-sites.json",),
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        base = item.name.split("[", 1)[0]
        needed = _PRIVATE_PATH_TESTS.get(base)
        if not needed:
            continue
        missing = next((rel for rel in needed if not (REPO / rel).exists()), None)
        if missing:
            item.add_marker(pytest.mark.skip(reason=f"needs a private path omitted in a public checkout ({missing})"))
