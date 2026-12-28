"""Which of an arm's calibrations are due, and why (`tatbot ros setup --due`), so a request to calibrate runs those alone.

Three parts are measured on request, each resting on the one before: where the overhead camera stands from the arm,
where each wrist camera sits on the tool mount, and the fitted tool. The palette's own place is no part of it: every
run measures that as it starts, and a drawing finds its stickers itself.
"""

from __future__ import annotations

import datetime as dt
import statistics

PARTS = ("overhead", "wrist", "tool")
MAX_AGE_DAYS = 7   # past this a part is due although nothing shows that it changed
MINUTES = {"overhead": 8, "wrist": 7, "tool": 6}
PROBE_MINUTES = 10   # both wrist cameras look at the touch probe first
TOOL_WORDS = {"ultrasound_probe": "ultrasound probe", "marker": "marker"}
MEASURED = ("measured", "restored")   # cartridge_fit.tip_state: the others are a drawing's or an earlier cartridge's tip


def age(utc: str, now: dt.datetime) -> dt.timedelta:
    return now - dt.datetime.fromisoformat(utc.replace("Z", "+00:00"))


def ago(utc: str, now: dt.datetime) -> str:
    hours = age(utc, now).total_seconds() / 3600
    if hours < 1:
        return "less than an hour ago"
    count, unit = (int(hours), "hour") if hours < 48 else (int(hours / 24), "day")
    return f"{count} {unit}{'' if count == 1 else 's'} ago"


def _by_age(utc: str | None, now: dt.datetime) -> tuple[str, str]:
    if not utc:
        return "due", "it was never measured"
    old = age(utc, now) > dt.timedelta(days=MAX_AGE_DAYS)
    return ("due", f"it was last measured {ago(utc, now)}") if old else ("current", f"it was measured {ago(utc, now)}")


def overhead(read: dict | None, now: dt.datetime) -> dict:
    """Due when the wrist's stickers, wherever the overhead camera has seen them since, are off where it puts them."""
    seen, limit = (read or {}).get("sightings_px") or [], (read or {}).get("limit_px")
    utc = (read or {}).get("utc")
    state, why = _by_age(utc, now)
    if not (seen and limit):
        return {"state": state, "utc": utc, "why": why}
    off = statistics.median(seen)
    if off > limit:
        state, why = "due", f"the camera or the arm has moved a little since it was measured {ago(utc, now)}"
    return {"state": state, "utc": utc, "why": why, "detail": f"{off:.2f} px off, limit {limit:g}"}


def wrist(read: dict, cameras: list[dict], kind: str, now: dt.datetime) -> dict:
    """The older of the arm's wrist cameras speaks for both: they are measured in one go."""
    records = read["hand_eye" if kind == "ultrasound_probe" else "gauge"]
    mounted = [(records.get(camera["role"]) or {}, camera["serial"]) for camera in cameras]
    dates = [record.get("utc") for record, _ in mounted]
    if any(record.get("serial") not in (None, serial) for record, serial in mounted):
        return {"state": "due", "utc": min(filter(None, dates), default=None), "why": "a camera was replaced since"}
    utc = min(dates) if dates and all(dates) else None
    state, why = _by_age(utc, now)
    return {"state": state, "utc": utc, "why": why.replace("it was", "they were")}


def tool(cartridge: dict, kind: str, blocked: str, now: dt.datetime) -> dict:
    """`blocked`: why the fitted tool cannot be measured here now, or ""."""
    tip = cartridge.get("tip") or {}
    # the station touch a marker's `next` lines may ask for is another tool's: a marker is never touched there
    asked = [line for line in cartridge.get("next") or [] if kind != "marker" or "--station-only" not in line]
    if kind == "ultrasound_probe":
        fresh = tip.get("state") in MEASURED
        if not fresh and cartridge.get("contact_model") == "convex_lens":
            blocked = "a curved probe's first measurement is the operator's to run"
    else:
        fresh = not asked
    utc = tip.get("utc") if fresh else None
    if fresh and (not utc or cartridge.get("contact_model") == "convex_lens"):   # a check of a lens dates nothing anew
        state, why = "current", f"it was measured {ago(utc, now)}" if utc else "it was measured, nobody noted when"
    else:
        state, why = _by_age(utc, now)
    if not fresh:
        why = "it has not been measured since it was fitted"
    if state == "due" and blocked:
        state, why = "blocked", blocked
    return {"state": state, "utc": utc, "why": why}


def overview(read: dict, cartridge: dict, kind: str, cameras: list[dict], blocked: str, now: dt.datetime) -> list[dict]:
    """A row for each part, in the order they are measured: its name, state (due, current or blocked), why, when it was
    measured and the minutes it takes."""
    word = TOOL_WORDS.get(kind, "pen")
    rows = {"overhead": ("overhead camera", overhead(read.get("overhead"), now)),
            "wrist": ("wrist cameras", wrist(read["wrist"], cameras, kind, now)),
            "tool": (word, tool(cartridge, kind, blocked, now))}
    minutes = {**MINUTES, **({"tool": PROBE_MINUTES} if kind == "ultrasound_probe" else {})}
    return [{"part": part, "name": rows[part][0], "minutes": minutes[part], **rows[part][1]} for part in PARTS]
