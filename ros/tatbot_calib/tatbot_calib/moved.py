"""Whether the overhead camera or the palette has moved since a run's opening fix.

A touch is aimed by where the overhead saw the palette, so once either has moved it feels for a probe that is not there.
On 2026-12-28 the arm's elbow had pushed the camera's boom, the watch had raised its alert 73 s before the fix, and the
lens felt at one empty spot for two minutes. The stack's registration watch looks at every overhead picture as it is
(registration_watch), so this reads what it wrote and opens no camera.
"""
from __future__ import annotations

import json
import math
import time

LIMIT_PX = 4.0    # the watch's own limit at 1280 px across: 3 to 5 mm at the palette
FRESH_S = 5.0     # a row a second while the stack runs: an older one says nothing about now
CONFIRM = 2       # pictures in a row
STANDS_S = 15.0   # an alert that clears by itself within this stops nothing (2026-12-28: 4.6 px, for 10 s)


class MovedError(RuntimeError):
    """What the touches were aimed by is no longer where it was."""


def path():
    from tatbot_description import repo_root

    return repo_root().parent / "registration-watch.json"


def reading(source=None, now_s=None) -> dict:
    """The watch's newest row, or {} when it is not running."""
    now_s = time.time() if now_s is None else now_s
    try:
        row = json.loads((source or path()).read_text())
        return row if abs(now_s - row["updated_ns"] / 1e9) <= FRESH_S else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def camera(row: dict, registration: str | None) -> str | None:
    """Why the overhead camera cannot place anything by this registration, or None. A sticker reads off for as long as
    the arm swings, so only the watch's alert counts, which takes three still pictures."""
    if not row.get("wrist_alert") or not registration or row.get("registration") != registration:
        return None
    last = row.get("last") or {}
    if not last.get("high"):
        return None
    return (f"the overhead camera has moved since it was calibrated ({last['median_px']:.0f} px off, limit "
            f"{last['limit_px']:g}): measure where it stands again (tatbot ros register)")


def camera_moved(registration: str | None) -> str | None:
    """`camera` as a run begins, once its alert has stood for STANDS_S."""
    until = time.monotonic() + STANDS_S
    while (why := camera(reading(), registration)) is not None and time.monotonic() < until:
        time.sleep(1.0)
    return why


def palette_seen(detections, ids, stamp_ns: int, width: int) -> dict | None:
    """Where the palette's own tag stands in one overhead picture, for the watch's row."""
    corners = next((d.corners_px for d in detections if d.tag_id in ids), None)
    if corners is None:
        return None
    centre = [sum(float(c[axis]) for c in corners) / len(corners) for axis in (0, 1)]
    return {"stamp_ns": int(stamp_ns), "centre_px": centre, "limit_px": LIMIT_PX * width / 1280}


class Since:
    """Called between and during touches: why they must stop, or None. The palette is compared with where the opening
    fix saw it, else with the first picture; one that is covered says nothing."""

    def __init__(self, fix, source=None):
        self.registration = fix.detail.get("registration_sha256")
        self.centre = fix.detail.get("tag_px")
        self.source, self.stamp, self.off, self.alert_s = source, 0, 0, None

    def __call__(self) -> str | None:
        row = reading(self.source)
        if (why := camera(row, self.registration)) is None:
            self.alert_s = None
        else:
            now_s = time.monotonic()
            self.alert_s = now_s if self.alert_s is None else self.alert_s
            if now_s - self.alert_s >= STANDS_S:
                return why
        seen = row.get("palette")
        if not seen or seen["stamp_ns"] <= self.stamp:
            return None
        self.stamp = seen["stamp_ns"]
        if self.centre is None:
            self.centre = seen["centre_px"]
        shift = math.dist(seen["centre_px"], self.centre)
        self.off = self.off + 1 if shift > seen["limit_px"] else 0
        if self.off < CONFIRM:
            return None
        return (f"the palette or the overhead camera moved during the touches ({shift:.0f} px in its picture, limit "
                f"{seen['limit_px']:g})")
