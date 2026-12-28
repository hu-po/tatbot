"""What the body observer says of the person under the arm (docs/vision.md "Body observer"): whether their arm is
still and back where it was, beside a wait's own verdict (ArmExecutor._settled_moves), and, with page.body.mode shorten,
the end of a run's wait for the sheet to be still (Watch.back); and where the whole of them lies (Watch.bones, shapes),
for the executor to pick, of the ways it could go, one that keeps clear of them. Never a stop, a refusal, or the page
itself. None of it is read for a program that does not work on a person
(tatbot_contracts.ros_program.works_on_person): over a practice part the person it sees is whoever stands behind the
bench.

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


BONES_S = 2.0        # where the person lies is the middle of the turns this near the newest one that saw them
BONES_KEPT_S = 180.0 # and stands this long after it: with the arm over them the camera sees little of them
SHAPES = (           # (from, to, radius): the skin of the reference body lies about this far from the line between
    ("Hips", "Chest", 0.14), ("Chest", "Neck1", 0.11), ("Neck1", "Head", 0.065), ("Head", "HeadEnd", 0.09),
    ("LeftArm", "RightArm", 0.07),
    *((side + a, side + b, radius) for side in ("Left", "Right") for a, b, radius in (
        ("Leg", "Arm", 0.09), ("Arm", "ForeArm", 0.05), ("ForeArm", "Hand", 0.037), ("Hand", "HandMiddle4", 0.035),
        ("Leg", "Shin", 0.08), ("Shin", "Foot", 0.052), ("Foot", "ToeBase", 0.045))))


# What the posts leave out: the reference body's chest stood 60 mm outside them, its thighs, calves and buttocks 40, its
# nose and chin 30, and a wrist camera's mount touched a chin the arm took to be clear (simulation, 2026-12-27).
FLESH = (            # (frame, along it, toward their left, forward, radius); a leg's and the trunk's stand on both sides
    ("Head", 0.020, 0.0, 0.058, 0.052), ("Head", -0.045, 0.0, 0.058, 0.040), ("Head", 0.085, 0.0, 0.050, 0.050),
    ("Shin", 0.124, 0.0, -0.039, 0.060), ("Shin", 0.201, 0.0, -0.029, 0.054),
    ("Leg", 0.052, 0.029, -0.009, 0.114), ("Leg", 0.174, 0.014, 0.014, 0.090),
    ("Trunk", 0.258, 0.046, 0.050, 0.120), ("Trunk", 0.096, 0.007, 0.054, 0.120), ("Trunk", 0.361, 0.073, 0.0, 0.108),
    ("Trunk", -0.022, 0.061, -0.017, 0.120), ("Trunk", 0.169, 0.020, 0.045, 0.120))


def _square(v: np.ndarray, to: np.ndarray) -> np.ndarray:
    """The unit vector along `v`'s part at right angles to the unit vector `to`; zeros where it has next to none."""
    v = v - (v @ to) * to
    size = float(np.linalg.norm(v))
    return v / size if size > 5e-3 else np.zeros(3)


def _frames(at: dict):
    """(name, start, along, toward their left, forward) of each part of the body whose joints say which way it faces:
    the trunk by its shoulders, the head by its eyes, a lower leg by its foot, a thigh by the trunk."""
    def frame(name, start, end, left=None, front=None):
        along = _square(at[end] - at[start], np.zeros(3))
        left = _square(left, along) if front is None else np.cross(_square(front, along), -along)
        if along.any() and left.any():
            yield name, at[start], along, left, np.cross(left, along) if front is None else _square(front, along)

    trunk = list(frame("Trunk", "Hips", "Neck1", left=at["LeftArm"] - at["RightArm"])
                 if {"Hips", "Neck1", "LeftArm", "RightArm"} <= set(at) else ())
    yield from trunk
    if {"Head", "HeadEnd", "LeftEye", "RightEye"} <= set(at):
        yield from frame("Head", "Head", "HeadEnd", left=at["LeftEye"] - at["RightEye"])
    for side in ("Left", "Right"):
        hip, knee, foot, toe = (side + part for part in ("Leg", "Shin", "Foot", "ToeBase"))
        if {knee, foot, toe} <= set(at):
            yield from frame("Shin", knee, foot, front=at[toe] - at[foot])
        if trunk and {hip, knee} <= set(at):
            yield from ((side + "Leg", *rest) for _, *rest in frame("Leg", hip, knee, front=trunk[0][4]))


def _flesh(at: dict) -> list:
    """FLESH where this person has it, in the coordinates of their joints `at`."""
    parts = []
    for name, start, along, left, front in _frames(at):
        part, ways = name.removeprefix("Left").removeprefix("Right"), {"LeftLeg": (1,), "RightLeg": (-1,)}.get(name, (1, -1))
        parts += [(f"{name} flesh", "sphere", start + a * along + way * b * left + c * front, radius)
                  for frame, a, b, c, radius in FLESH if frame == part for way in (ways if b else (1,))]
    return parts


def shapes(bones: dict, base_from_world: np.ndarray) -> list:
    """The person as round posts and balls in the arm's base (tatbot_motion.collision parts), from their joints in the
    world. A bone with an end missing is left out."""
    at = {n: (base_from_world @ np.r_[p, 1.0])[:3] for n, p in bones.items()}
    parts, balls = [], {}
    for a, b, radius in SHAPES:
        if a not in at or b not in at or (length := float(np.linalg.norm(at[b] - at[a]))) < 1e-3:
            continue
        parts.append((f"{a} to {b}", "post", at[b], radius, length, (at[b] - at[a]) / length))
        for end in (a, b):
            balls[end] = min(radius, balls.get(end, radius))
    return parts + [(n, "sphere", at[n], radius) for n, radius in balls.items()] + _flesh(at)


def turns(support_json: str) -> list[tuple[int, float, dict, dict]]:
    """(stamp_ns, age in s when the bridge sent it, arm and hand joints seen, bones {name: (place, seen)}) of a page
    message's body turns, places in the world (m), or []."""
    try:
        rows = (json.loads(support_json or "{}").get("body") or {}).get("turns") or []
        return [(int(r["stamp_ns"]), float(r["age_s"]), {n: np.asarray(v, float) / 1000.0 for n, v in r["joints"].items()},
                 {n: (np.asarray(v[:3], float) / 1000.0, bool(v[3])) for n, v in (r.get("bones") or {}).items()})
                for r in rows]
    except (ValueError, TypeError, KeyError, AttributeError):
        return []


class Watch:
    """The body turns a session received (world frame) and the steady arm readings among them."""

    def __init__(self):
        self.history: list[tuple[float, dict]] = []
        self.bodies: list[tuple[float, dict]] = []        # (time, bone -> (place, seen)) of the newest turns
        self.steady: list[tuple[float, str, dict]] = []   # (time, side, joint -> place) of the steady readings
        self.seen: set[int] = set()
        self.kept_s = BONES_KEPT_S

    def add(self, now: float, support_json: str, near_m=None) -> None:
        for stamp, age, joints, bones in turns(support_json):
            if stamp not in self.seen:
                self.seen.add(stamp)
                if joints:
                    self.history.append((now - age, joints))
                if bones:
                    self.bodies = [*self.bodies, (now - age, bones)][-40:]
        self.history = [(t, j) for t, j in self.history if now - t <= 600.0]
        self.seen = set(sorted(self.seen)[-2000:])
        due = not self.steady or now - self.steady[-1][0] >= 2.0
        if near_m is not None and due and (read := self.read(now, near_m)) is not None and read["steady"]:
            self.steady = [*self.steady, (now, read["side"], read["at"])][-200:]

    def bones(self, now: float) -> dict:
        """Where the person's joints are (world, m): the middle of the newest turns, those that saw a joint alone where
        any did, else the model's guesses at it; {} with nobody seen in the last `kept_s`."""
        if not self.bodies or now - (newest := max(t for t, _ in self.bodies)) > self.kept_s:
            return {}
        rows = [bones for t, bones in self.bodies if newest - t <= BONES_S]
        out = {}
        for name in {n for bones in rows for n in bones}:
            places = [bones[name] for bones in rows if name in bones]
            out[name] = np.median([at for at, seen in places if seen] or [at for at, _ in places], 0)
        return {name: at for name, at in out.items() if np.isfinite(at).all()}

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
