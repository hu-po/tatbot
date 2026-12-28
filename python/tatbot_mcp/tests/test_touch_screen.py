"""The kiosk server knows whether the visitor's touch screen shows the page, and when it was last touched."""

from __future__ import annotations

import httpx
from test_voice import _kiosk

PAGE = {"width": 1280, "height": 800, "dpr": 2, "fullscreen": True, "awake": True, "microphone": "granted"}


async def _screen(kiosk: httpx.AsyncClient) -> dict:
    return (await kiosk.get("/api/screen")).json()


async def test_the_page_reports_its_screen_and_last_touch():
    async with _kiosk(None) as kiosk:
        before = await _screen(kiosk)
        assert before["seen_s"] is None and before["screen"] is None
        assert before["touch_s"] < 5   # counted from the server's start until a page says otherwise

        assert (await kiosk.post("/api/screen", json={**PAGE, "idle_s": 0, "extra": "x" * 999})).status_code == 200
        seen = await _screen(kiosk)
        assert seen["seen_s"] < 5 and seen["touch_s"] < 5
        assert seen["screen"] == PAGE   # only the fields it knows


async def test_a_reopened_page_does_not_make_the_last_touch_older():
    async with _kiosk(None) as kiosk:
        await kiosk.post("/api/screen", json={**PAGE, "idle_s": 1})
        await kiosk.post("/api/screen", json={**PAGE, "idle_s": 9000})
        assert (await _screen(kiosk))["touch_s"] < 5


async def test_a_malformed_report_is_refused():
    async with _kiosk(None) as kiosk:
        for body in (b"no json", b"[]", b"{}", b'{"idle_s": "soon"}', b'{"idle_s": null}'):
            assert (await kiosk.post("/api/screen", content=body)).status_code == 400
        assert (await _screen(kiosk))["seen_s"] is None
