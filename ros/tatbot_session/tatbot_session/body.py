"""Whether the body observer says a person's arm is still and back where it was, beside a wait's own verdict
(ArmExecutor._settled_moves): a log (docs/vision.md "Body observer"), and, with page.body.mode shorten, the end of a
run's wait for the sheet to be still (Watch.back). Never a stop, a plan, or the page itself.

On 2026-11-24 an arm's wrist and hand joints stood within 5 mm for 130 s with the arm clear while the stack waited for
the sheet, whose two-marker overhead readings wandered; with the robot over the arm they were seen in 2% of turns."""
from __future__ import annotations

import json

import numpy as np

WINDOW_S = 5.0      # the newest turns the steadiness is read over
MIN_TURNS = 6       # ... this many of them at least
STEADY_M = 0.012    # the median joint's spread over the window: a still wrist stood at 4-5 mm a side, its p95 12 mm
BACK_M = 0.020      # and its median distance from where it stood before: back where it was
REF_AGE_S = 20.0    # "before" is a steady reading at least this much older than the wait's start
NEAR_M = 0.45       # the hand read is the one whose wrist stands this near the page


def turns(support_json: str) -> list[tuple[int, float, dict]]:
    """(stamp_ns, age in s when the bridge sent it, joints in the world, m) of a page message's body turns, or []."""
    try:
        rows = (json.loads(support_json or "{}").get("body") or {}).get("turns") or []
        return [(int(r["stamp_ns"]), float(r["age_s"]), {n: np.asarray(v, float) / 1000.0 for n, v in r["joints"].items()})
                for r in rows]
    except (ValueError, TypeError, KeyError, AttributeError):
        return []


class Watch:
    """The body turns a session received (world frame) and the steady arm readings among them."""

    def __init__(self):
        self.history: list[tuple[float, dict]] = []
        self.steady: list[tuple[float, str, dict]] = []   # (time, side, joint -> place) of the steady readings
        self.seen: set[int] = set()

    def add(self, now: float, support_json: str, near_m=None) -> None:
        for stamp, age, joints in turns(support_json):
            if stamp not in self.seen:
                self.seen.add(stamp)
                self.history.append((now - age, joints))
        self.history = [(t, j) for t, j in self.history if now - t <= 600.0]
        self.seen = set(sorted(self.seen)[-2000:])
        due = not self.steady or now - self.steady[-1][0] >= 2.0
        if near_m is not None and due and (read := self.read(now, near_m)) is not None and read["steady"]:
            self.steady = [*self.steady, (now, read["side"], read["at"])][-200:]

    def read(self, now: float, near) -> dict | None:
        """The hand near `near` (world, m) over the newest WINDOW_S: its side, joints, steadiness and places; or None."""
        window = [(t, j) for t, j in self.history if 0.0 <= now - t <= WINDOW_S]
        near = np.asarray(near, float)
        best = None
        for side in ("Left", "Right"):
            wrists = [j[f"{side}Hand"] for _, j in window if f"{side}Hand" in j]
            if len(wrists) >= max(MIN_TURNS, len(window) // 2):
                off = float(np.linalg.norm(np.median(wrists, 0) - near))
                if off <= NEAR_M and (best is None or off < best[0]):
                    best = (off, side)
        if best is None:
            return None
        side = best[1]
        rows = [{n: p for n, p in j.items() if n.startswith(side)} for _, j in window]
        counts = {n: sum(n in r for r in rows) for n in {n for r in rows for n in r}}
        names = sorted(n for n, c in counts.items() if c >= 0.7 * len(rows))
        if not names:
            return None
        stack = {n: np.array([r[n] for r in rows if n in r]) for n in names}
        spread = float(np.median([np.linalg.norm(p.std(0)) for p in stack.values()]))
        return {"side": side, "turns": len(rows), "joints": len(names), "spread_m": spread, "near_m": best[0],
                "steady": len(rows) >= MIN_TURNS and spread <= STEADY_M, "at": {n: np.median(p, 0) for n, p in stack.items()}}

    def back(self, now: float, began: float, near) -> str | None:
        """Why the hand near `near` counts as still and back where it stood before a wait that began at `began`
        (read steady, its joints' median distance from the steady reading `before` at most BACK_M), or None."""
        read = self.read(now, near)
        ref = None if read is None or not read["steady"] else self.before(began, read["side"])
        common = [] if ref is None else [n for n in read["at"] if n in ref[1]]
        if not common:
            return None
        moved = float(np.median([np.linalg.norm(read["at"][n] - ref[1][n]) for n in common]))
        return None if moved > BACK_M else (f"the {read['side'].lower()} arm still, {moved * 1e3:.0f} mm from where it "
                                            f"stood {now - ref[0]:.0f} s ago")

    def before(self, began: float, side: str) -> tuple[float, dict] | None:
        """The newest steady reading of `side`'s joints older than `began` by REF_AGE_S: where the arm stood before."""
        rows = [(t, at) for t, s, at in self.steady if s == side and began - t >= REF_AGE_S]
        return rows[-1] if rows else None


def describe(watch: Watch, now: float, began: float, near) -> str:
    """One line on the arm near `near` (world, m) during a wait that began at `began`, for a log."""
    read = watch.read(now, near)
    if read is None:
        return f"no arm by the page in the last {WINDOW_S:.0f} s"
    line = (f"{read['side'].lower()} arm, {read['joints']} joints over {read['turns']} turns, the median joint spread "
            f"{read['spread_m'] * 1e3:.0f} mm in {WINDOW_S:.0f} s: {'still' if read['steady'] else 'moving or unsure'}")
    ref = watch.before(began, read["side"])
    common = [] if ref is None else [n for n in read["at"] if n in ref[1]]
    if not common:
        return line + "; nothing steady seen of it before the wait"
    moved = float(np.median([np.linalg.norm(read["at"][n] - ref[1][n]) for n in common]))
    return line + (f"; {moved * 1e3:.0f} mm from where it stood {now - ref[0]:.0f} s ago "
                   f"({'back there' if moved <= BACK_M else 'elsewhere'})")
